"""Methane source terms for the Eulerian dispersion solver.

The source enters the tracer equation as

    ∂C/∂t ⊇  S(x, t) = q(t) · ρ_s(x) / (Δx Δy Δz)

where ``q(t) [kg/s]`` is the instantaneous emission rate and ``ρ_s`` is a
unit-mass spatial profile (integrates to 1 over the interior volume).  We
use a Gaussian profile centred at the release point, half a cell
wide (one σ) along each axis unless the caller gives a radius: wide enough to keep
a release between two centres where it is, and too narrow to lift a ground release
off the ground.

A source is a :class:`sesmax_core.ForcingTerm`: a forcing, the field in time, and
a placement, which writes that field into the padded tendency. An emission rate
times a profile is a :class:`sesmax_param.BasisForcing`, whose ``coeffs`` are the
rates and so the control of an inversion. :func:`make_surface_flux_source` is the
distributed alternative, a per-cell surface flux map, which is the control of the
spatial 4D-Var inversion.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import einx
import equinox as eqx
import jax.numpy as jnp
import sesmax_core as sx
from jax.typing import ArrayLike
from jaxtyping import Array, Float
from pipekit_array.arrays import check_positive
from sesmax_core.forcing import ConstantForcing, ForcingProtocol, ForcingTerm
from sesmax_param import (
    BasisForcing,
    ConstantInTime,
    HatInTime,
    SpatialBasis,
    TemporalBasis,
)

from plumax._src.errors import ParameterError
from plumax.les_fvm.grid import PlumeGrid3D, coord_arrays_from_grid


class _RateInTime(TemporalBasis):
    """One temporal weight, a caller's function b(t) = q(t)."""

    rate: Callable[[Float[Array, ""]], Float[ArrayLike, ""]]

    def weights(self, t: Float[ArrayLike, ""]) -> Float[Array, 1]:
        return jnp.asarray([self.rate(t)])


class _FluxInTime(ForcingProtocol):
    """A caller's function t -> q(·, t) as a forcing."""

    flux: Callable[[Float[Array, ""]], Float[Array, "ny nx"]]

    def __call__(
        self, t: Float[ArrayLike, ""], grid: eqx.Module | None = None
    ) -> Float[Array, "ny nx"]:
        del grid
        return self.flux(t)


def _add_to_interior(
    zeros: Float[Array, "Nz Ny Nx"], field: Float[Array, "nz ny nx"]
) -> Float[Array, "Nz Ny Nx"]:
    return zeros.at[1:-1, 1:-1, 1:-1].add(field)


@dataclass(frozen=True)
class _AddToLowestLayer:
    """∂c/∂t ⊇ q / Δz in the lowest layer; equal Δz compare equal, for jit's cache."""

    layer_thickness: float

    def __call__(
        self, zeros: Float[Array, "Nz Ny Nx"], flux: Float[Array, "ny nx"]
    ) -> Float[Array, "Nz Ny Nx"]:
        return zeros.at[1, 1:-1, 1:-1].add(flux / self.layer_thickness)


def make_surface_flux_source(
    plume_grid: PlumeGrid3D,
    flux: Float[Array, "ny nx"]
    | Callable[[Float[Array, ""]], Float[Array, "ny nx"]]
    | ForcingProtocol,
) -> sx.Term:
    """A per-cell surface flux injected into the lowest interior layer.

    ∂C/∂t ⊇ q(s, t) / Δz in the lowest layer and 0 above it, so the tendency
    integrated over the cell volume Δx Δy Δz is the flux through the cell's
    base area, q Δx Δy [kg/s], whatever the layer thickness.

    Args:
        plume_grid: The grid.
        flux: The surface flux [kg m⁻² s⁻¹] on the interior T-cells, shape
            ``(ny, nx)``: an array, a pure function of time returning one, or a
            sesmax forcing such as ``InterpolatedForcing``.

    Returns:
        A ``ForcingTerm``: ``source(t, state)`` is the tendency on the padded grid.

    Examples:
        The tendency sits in the lowest layer, scaled by the thickness:

        >>> import jax.numpy as jnp
        >>> from plumax.les_fvm.grid import make_grid
        >>> grid = make_grid((0.0, 40.0, 4), (0.0, 40.0, 4), (0.0, 16.0, 4))
        >>> source = make_surface_flux_source(grid, 2.0 * jnp.ones((4, 4)))
        >>> tendency = source(0.0, jnp.zeros(grid.shape))
        >>> tendency.shape
        (6, 6, 6)
        >>> float(tendency[1, 1, 1]), float(tendency[2, 1, 1])
        (0.5, 0.0)
    """
    if isinstance(flux, ForcingProtocol):
        forcing = flux
    elif callable(flux):
        forcing = _FluxInTime(flux)
    else:
        forcing = ConstantForcing(jnp.asarray(flux))
    return ForcingTerm(forcing, place=_AddToLowestLayer(float(plume_grid.dz)))


def make_gaussian_source(
    plume_grid: PlumeGrid3D,
    emission_rate: float | Callable[[Float[Array, ""]], Float[Array, ""]],
    source_location: tuple[float, float, float],
    source_radius: float | None = None,
) -> ForcingTerm:
    """A Gaussian point source on ``plume_grid``, with emission rate q(t).

    ∂C/∂t ⊇ q(t) ρ_s(x) on the interior, with ρ_s of unit mass. The forcing is a
    ``sesmax_param.BasisForcing`` whose one pattern is ρ_s. A constant rate is its
    ``coeffs``; a callable rate is its temporal basis, with ``coeffs`` of 1 as a
    scale.

    Parameters
    ----------
    plume_grid : PlumeGrid3D
    emission_rate : float or callable
        Either a constant rate [kg/s], or a pure function ``t -> q(t)``
        that returns an instantaneous rate as a scalar JAX array.
    source_location : tuple (x, y, z)
        Release point [m].  Must lie inside the interior domain.
    source_radius : float, optional
        Isotropic Gaussian radius [m].  By default each axis has a radius of
        half its own spacing, so the gas starts in the cell of the release and
        the ones that touch it, and its mean stays at the release.

    Returns
    -------
    ForcingTerm
        ``source(t, state)`` is the tendency on the padded grid.

    Raises
    ------
    ValueError
        If ``emission_rate`` is a constant that is negative, or if the
        source location lies outside the interior domain.
    """
    source_x, source_y, source_z = (float(coord) for coord in source_location)
    lower_x, upper_x = float(plume_grid.x[0]), float(plume_grid.x[-1])
    lower_y, upper_y = float(plume_grid.y[0]), float(plume_grid.y[-1])
    lower_z, upper_z = float(plume_grid.z[0]), float(plume_grid.z[-1])
    x_inside = lower_x <= source_x <= upper_x
    y_inside = lower_y <= source_y <= upper_y
    z_inside = lower_z <= source_z <= upper_z
    if not (x_inside and y_inside and z_inside):
        raise ValueError(
            "make_gaussian_source: source_location "
            f"{source_location!r} lies outside the interior domain "
            f"x∈[{lower_x}, {upper_x}], y∈[{lower_y}, {upper_y}], "
            f"z∈[{lower_z}, {upper_z}]"
        )

    if callable(emission_rate):
        rate, temporal = 1.0, _RateInTime(emission_rate)
    else:
        rate, temporal = float(emission_rate), ConstantInTime(1)
        if rate < 0.0:
            raise ValueError(
                "make_gaussian_source: constant `emission_rate` must be "
                f"≥ 0 (got {emission_rate!r})"
            )

    spacing = (plume_grid.dx, plume_grid.dy, plume_grid.dz)
    if source_radius is None:
        # half of each side: cells are often flat, and a radius that fits the long
        # side would lift a ground release over many layers
        radius_x, radius_y, radius_z = (0.5 * side for side in spacing)
    else:
        check_positive(float(source_radius), "source_radius", error=ParameterError)
        radius_x = radius_y = radius_z = float(source_radius)

    X, Y, Z = coord_arrays_from_grid(plume_grid)
    # r² = ((x − x_s) / σ_x)² + ((y − y_s) / σ_y)² + ((z − z_s) / σ_z)²
    squared_distance = (
        ((X - source_x) / radius_x) ** 2
        + ((Y - source_y) / radius_y) ** 2
        + ((Z - source_z) / radius_z) ** 2
    )
    # ρ ∝ exp(−r² / 2)
    profile = jnp.exp(-0.5 * squared_distance)
    # Normalise so ∫ density dV = 1 over the interior (discrete sum × Δx Δy Δz).
    cell_volume = math.prod(spacing)
    total = jnp.sum(profile) * cell_volume
    density = profile / total
    # S = q ρ_s, one pattern over the flattened interior
    forcing = BasisForcing(
        coeffs=jnp.asarray([rate], dtype=density.dtype),
        spatial=SpatialBasis.from_array(einx.id("z y x -> (z y x) 1", density)),
        temporal=temporal,
        grid_shape=density.shape,
    )
    return ForcingTerm(forcing, place=_add_to_interior)


def with_emission_series(
    source: ForcingTerm, emission: Float[Array, " time"], times: Float[Array, " time"]
) -> ForcingTerm:
    """A :func:`make_gaussian_source` source with its rate given at knots in time.

    q(t) = ∑ₖ qₖ bₖ(t) with bₖ the hat on knot k: linear between the knots and held
    past the ends. The rates are the ``coeffs`` of the forcing, which
    ``sesmax_param.control_filter`` selects.
    """
    forcing = BasisForcing(
        # one spatial pattern, so c is (K, 1)
        coeffs=einx.id("time -> time 1", emission),
        spatial=source.forcing.spatial,
        temporal=HatInTime(times),
        grid_shape=source.forcing.grid_shape,
    )
    return ForcingTerm(forcing, place=source.place)
