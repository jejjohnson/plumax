"""Emission-inventory prior mean: a gridded inventory's area-mean flux per T-cell.

Inventories (EDGAR, GFEI, EPA) are lat/lon rasters in their own units and
resolution; they differ by about 2× in well-studied basins, so the file is
always an explicit choice of the caller. The reader converts to kg m⁻² s⁻¹.
"""

from __future__ import annotations

from pathlib import Path

import einx
import jax
import jax.numpy as jnp
import numpy as np
from functax.exceptions import OutsideDomainError
from functax.geometry import Axis, CurvilinearGrid, RectilinearGrid
from functax.interp import Conservative, Policies
from jaxtyping import Array, Float
from pipekit_ops import import_optional

from plumax._src.domain import unwrap_longitudes
from plumax._src.errors import DomainError, MissingExtraError
from plumax.les_fvm.grid import PlumeGrid3D
from plumax.met._src.frames import LocalFrame


#: Relative deviation of a latitude or longitude step from the median step taken
#: as a gap.
GAP_TOLERANCE: float = 1e-2


def load_inventory(
    path: str | Path,
    *,
    frame: LocalFrame,
    grid: PlumeGrid3D,
    variable: str | None = None,
    units: str | None = None,
    time_index: int = 0,
) -> Float[Array, "y x"]:
    """Area-mean inventory flux over each analysis T-cell, as a prior mean.

    F̄_c = Σⱼ wⱼ Fⱼ,  wⱼ = |cⱼ ∩ c| / |c|,

    with ``cⱼ`` the inventory cells that overlap the analysis cell ``c`` and ``|·|`` the
    area on the sphere. The weights keep the area integral, so the total emission of
    the analysis domain is the raster's. The sides of the analysis cells are taken as
    great circles between corners averaged from the neighbouring centres, which is
    second order in the cell size over the Earth's radius.

    Algorithm:
        1. Read the inventory with :func:`geoproducts.local.open_ch4_inventory`, which
           converts to kg m⁻² s⁻¹ with ascending lat and lon in [-180, 180).
        2. Unwrap the raster's longitudes to start after their widest gap, and map
           the analysis cell centres to lat/lon.
        3. Clip the cells of the two grids against each other and average, with
           functax's :class:`~functax.interp.Conservative` on the sphere.

    Args:
        path: Inventory NetCDF (one sector or a total).
        frame: Frame the analysis grid is laid out in.
        grid: Analysis grid, in ``frame`` metres.
        variable: Flux variable name; inferred by the reader when ``None``.
        units: Override of the file's units attribute.
        time_index: Time step to use when the file has a ``time`` axis.

    Returns:
        F̄ [kg m⁻² s⁻¹] on the horizontal T-cells, in the grid's dtype.

    Raises:
        MissingExtraError: If the ``io`` extra (geoproducts) is not installed.
        DomainError: If an analysis cell reaches outside the inventory raster,
            or the raster's latitudes or longitudes are unevenly spaced (a
            missing row or column among them).
    """
    openers = import_optional(
        "geoproducts.local",
        install="plumax[io]",
        needed_by="load_inventory",
        error=MissingExtraError,
    )

    # --- read ---
    dataset = openers.open_ch4_inventory(path, variable=variable, units=units)
    flux = dataset["ch4_emission_flux"]
    if "time" in flux.dims:
        flux = flux.isel(time=time_index)
    flux = flux.transpose("lat", "lon")
    lat_centres = flux["lat"].values
    _require_even(np.diff(lat_centres), "latitudes")
    lat_edges = _edges(lat_centres)
    lon_centres, flux_values = _unwrap_longitudes(flux["lon"].values, flux.values)
    lon_edges = _edges(lon_centres)

    # --- cells of both grids, in degrees ---
    easting, northing = np.meshgrid(
        np.asarray(grid.x, dtype=float), np.asarray(grid.y, dtype=float)
    )
    cell_lat, cell_lon = frame.to_latlon(easting, northing)
    source_values = einx.id("lat lon -> (lon lat)", flux_values)

    # --- average ---
    # in float64 whatever the run's precision: a float32 longitude is off by up to
    # 1 m on the ground, much of a small cell
    with jax.enable_x64(True):
        source = RectilinearGrid(
            (Axis(lon_centres, edges=lon_edges), Axis(lat_centres, edges=lat_edges))
        )
        target = CurvilinearGrid(x=cell_lon, y=cell_lat)
        # wᵢⱼ = |cⱼ ∩ Cᵢ| / |Cᵢ|
        try:
            plan = Conservative(sphere=True, unit="degrees").plan(
                source, target, policies=Policies(outside="raise")
            )
        except OutsideDomainError as error:
            raise DomainError(
                "load_inventory: the analysis grid extends beyond the inventory raster"
            ) from error
        # F̄ᵢ = Σⱼ wᵢⱼ Fⱼ
        flat_mean = np.asarray(plan(jnp.asarray(source_values)))
    cell_mean = einx.id("(y x) -> y x", flat_mean, x=easting.shape[1])
    return jnp.asarray(cell_mean, dtype=grid.x.dtype)


def _unwrap_longitudes(
    centres: Float[np.ndarray, " lon"], values: Float[np.ndarray, "lat lon"]
) -> tuple[Float[np.ndarray, " lon"], Float[np.ndarray, "lat lon"]]:
    """Start the longitude axis after its widest gap and make it increase.

    The reader sorts longitudes in [-180, 180), which splits a regional raster
    crossing the antimeridian (centres 179, 180, 181 become -180, -179, 179)
    and leaves a false gap that edges built from the centres would cover
    (:func:`~plumax._src.domain.unwrap_longitudes`); a global raster is left
    as is.

    Raises:
        DomainError: If the unwrapped axis is not evenly spaced.
    """
    unwrapped, order = unwrap_longitudes(centres)
    _require_even(np.diff(unwrapped), "longitudes")
    reordered = einx.get_at("lat [lon], k -> lat k", values, order)
    return unwrapped, reordered


def _require_even(steps: Float[np.ndarray, " n_steps"], axis: str) -> None:
    """Refuse an axis whose steps are not all its median step.

    The edges are built from one step, so an uneven axis, or a missing row or
    column (which doubles a step), would be read from the wrong cells.

    Raises:
        DomainError: If a step differs from the median by more than 1 %.
    """
    if steps.size == 0:
        return
    # a missing cell doubles a step; 1 % absorbs float32 coordinate roundoff
    # (≈ 1e-5° at 180°, 1e-3 of a 0.01° step) and still catches it
    if not np.allclose(steps, np.median(steps), rtol=GAP_TOLERANCE, atol=0.0):
        raise DomainError(
            f"load_inventory: the inventory's {axis} are not evenly spaced "
            "(a gap inside the raster)"
        )


def _edges(centres: Float[np.ndarray, " n"]) -> Float[np.ndarray, " n_edges"]:
    """Cell edges of a regular ascending axis from its centres."""
    # Δ = c₁ − c₀
    step = float(centres[1] - centres[0]) if centres.size > 1 else 1.0
    # e_k = c_k − Δ/2, plus the last edge c_{n−1} + Δ/2
    lower = centres - 0.5 * step
    last = centres[-1:] + 0.5 * step
    return einx.id("n, last -> (n + last)", lower, last)
