"""The EMIT methane chain v1 on one gridded scene: plumes kept, a look per area, hashes.

`EmitPlumes` wires operators that already exist, in order (#503): radtrax's unit
absorption target and matched filter on ln L, plumax's threshold mask and
components, plume vetting, the column-to-mass conversion, the effective wind
speed, the IME flux and the footprints. It adds no numerics of its own: it
chooses the order, holds the settings κ, and hashes the computation as
h_chain = SHA-256(h_pre ‖ h_model ‖ h_post ‖ h(κ)).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
from radtrax import ParameterError, ShapeError

from plumax.errors import MissingExtraError


try:
    import pyproj
    import shapely.geometry
    from geoops import PolygonMask
    from geoops.carrier import require_geoarray, valid_pixels
    from pipekit_ops import Operator, model_digest, pipeline_hash
    from pipekit_ops.saving import sha256_hex, stable_json
    from radtrax.geo import MatchedFilter, UnitAbsorptionTarget
    from radtrax.surface import Lambertian

    from plumax.geo import (
        ColumnToMass,
        EffectiveWindSpeed,
        IMEEstimate,
        PlumeContours,
        PlumeFootprint,
        PlumeMask,
        PlumeVetting,
    )
except ModuleNotFoundError as err:  # pragma: no cover - the base-install gate
    raise MissingExtraError(
        "plumax.pipelines.emit_plumes needs the [geo] extra: pip install 'plumax[geo]'"
    ) from err

if TYPE_CHECKING:
    import xarray as xr
    from geoarray import GeoArray
    from radtrax import ForwardModel
    from radtrax.atmosphere import AtmosphericState, ViewingGeometry


__all__ = ["ChainHashes", "EmitPlumes", "EmitPlumesResult"]

#: 1.4826 MAD is σ for Gaussian noise
_MAD_TO_SIGMA = 1.4826
#: what the threshold detector is, for h_model; a learned detector (#143)
#: replaces it with its registry hash
_THRESHOLD_DETECTOR = {
    "kind": "threshold",
    "rule": "alpha > tau * 1.4826 * MAD(alpha), components of min_area_px pixels",
    "stages": ["plumax.geo.PlumeMask", "plumax.geo.PlumeContours"],
}
_POST_STAGES = [
    "plumax.geo.PlumeVetting",
    "plumax.geo.ColumnToMass",
    "plumax.geo.EffectiveWindSpeed",
    "plumax.geo.IMEEstimate",
    "plumax.geo.PlumeFootprint",
]
_LONLAT = "EPSG:4326"
_SECONDS_PER_HOUR = 3600.0


class ChainHashes(NamedTuple):
    """The hashes that identify one configured chain, each 64 hex characters.

    Attributes:
        h_pre: The enhancement stage: the matched filter's settings and the
            forward model and atmosphere its target comes from.
        h_model: The detector (the threshold rule in v1).
        h_post: Vetting (its window, table, grid and key) and the stages after it.
        h_kappa: The settings κ, `EmitPlumes.get_config`.
        h_chain: SHA-256(h_pre ‖ h_model ‖ h_post ‖ h_kappa).
    """

    h_pre: str
    h_model: str
    h_post: str
    h_kappa: str
    h_chain: str


@dataclass(frozen=True)
class EmitPlumesResult:
    """What one run returns: the recipe, a look per area, the plumes kept, evidence.

    ``recipe``, ``looks`` and ``candidates`` are plain JSON values in the form
    geoapps records (its ``RecipeRef``, ``Look`` and ``Candidate``); the scene's
    id, time and snapshots are the caller's to add.

    Attributes:
        recipe: ``content_hash`` (h_chain), ``definition`` (the parts' hashes
            and stage names), ``params`` (κ), ``model_kind`` and ``model_hash``.
        looks: One per area: ``location_id``, ``valid_fraction``,
            ``invalid_reason``, ``detection_limit`` (``None`` in v1),
            ``pixel_size_m`` and ``conditions`` (the wind).
        candidates: One per plume kept: ``geometry`` (a GeoJSON polygon in lon
            and lat), ``origin`` (a GeoJSON point at the pixel of largest α),
            ``marks`` (flux, its σ, p, wind), ``location_id`` (the area holding
            the origin, or ``None``), ``pixel_size_m`` and ``attrs`` (the
            vetting scores, the IME and the label).
        enhancement: α, the matched-filter column enhancement [mol/m²], ``(H, W)``.
        labels: The components, ``(H, W)`` int32, 0 for background.
        scores: `PlumeVetting`'s Dataset over every component, or ``None``
            when vetting is off or nothing was found.
    """

    recipe: dict[str, Any]
    looks: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    enhancement: GeoArray
    labels: GeoArray
    scores: xr.Dataset | None


class EmitPlumes(Operator):
    """The EMIT methane chain v1 on one gridded radiance scene.

    Called as ``EmitPlumes(model=..., atmosphere=..., ...)(cube, geometry=...,
    areas=..., wind_u_m_s=..., wind_v_m_s=...)`` on a radiance GeoArray
    ``(B, H, W)`` in a projected CRS in metres, with its band centres in nm in
    ``attrs["wavelengths"]``. The stages, each an existing operator:

    1. the bands inside ``window_nm`` (the forward model's bands, in order),
       and their logarithm ln L;
    2. the unit absorption target t = ∂ ln y / ∂ΔX from ``model`` and
       ``atmosphere`` at the scene's ``geometry`` (`UnitAbsorptionTarget`), and
       the matched filter α = (x − μ)ᵀ Σ⁻¹ t / tᵀ Σ⁻¹ t with μ and Σ from this
       scene (`MatchedFilter`), so α is the column enhancement in mol/m²;
    3. the mask α > τ σ̂, with σ̂ = 1.4826 MAD(α) over the valid pixels, and
       its components of at least ``min_area_px`` pixels (`PlumeMask`,
       `PlumeContours`);
    4. when ``vetting_table`` is given, `PlumeVetting` on every component
       against the whole cube; a component is kept when p_null ≤ ``max_p_null``
       (a ``NaN`` p_null, with ``n_null = 0``, keeps it);
    5. for each plume kept, α in kg/m² (`ColumnToMass`), U_eff from the 10 m
       wind (`EffectiveWindSpeed` with ``wind_calibration``) and
       Q̂ = U_eff · IME / L with σ_Q (`IMEEstimate`), in kg/h;
    6. its outline (`PlumeFootprint`) and origin, the pixel of largest α, in
       lon and lat;
    7. a look at every area: the share of its pixels with a finite α
       (`PolygonMask`), and why it is unusable when it is.

    The marks' ``p`` is 1 − p_null, the vetting's evidence that the absorption
    is methane's; it is not a calibrated probability, and is 0.5 when the
    plume was not vetted.

    Args:
        model: The forward model; its instrument's bands are the cube's bands
            inside ``window_nm``, in order.
        atmosphere: The background atmospheric state.
        vetting_window: The gas's ``AbsorptionWindow`` for vetting.
        vetting_table: E(λ; ΔX_d) on the window's fitting bands ``(D, Bf)``;
            ``None`` turns vetting off.
        vetting_delta_grid: ΔX_d [mol/m²] ``(D,)`` of the table's rows.
        vetting_key: The ``jax.random`` key of the vetting null.
        wind_calibration: `EffectiveWindSpeed`'s arguments (``form``,
            ``slope``, ``intercept``, ``source`` and optionally
            ``min_wind_m_s``).
        gas: The plume's gas. Default ``"CH4"``.
        window_nm: The bands of the matched filter, (low, high) in nm.
        mean_method: The matched filter's mean estimator.
        cov_method: The matched filter's covariance estimator.
        tau: The threshold τ, in units of σ̂.
        min_area_px: The smallest component, in pixels.
        connectivity: 4 or 8, for the components.
        n_null: Null copies per component when vetting.
        vetting_box: The margin, in pixels, of the vetting's background pool.
        max_p_null: The largest p_null a kept plume may have.
        length_method: `IMEEstimate`'s plume length.
        uncertainty_fraction: `IMEEstimate`'s σ_Q / Q̂.
        simplify_tolerance: `PlumeFootprint`'s Douglas–Peucker tolerance [m].
        min_valid_fraction: A look below this share of valid pixels is
            unusable.

    Raises:
        ParameterError: If ``tau`` is not positive, ``window_nm`` is not
            increasing, ``max_p_null`` or ``min_valid_fraction`` is outside
            [0, 1], or vetting is on without its window and grid.
        ShapeError: If the cube is not ``(B, H, W)`` with ``attrs["wavelengths"]``,
            or no band lies inside ``window_nm``.

    Examples:
        A daily run, with the forward model built for the scene's bands::

            from plumax.pipelines import EmitPlumes

            chain = EmitPlumes(
                model=model,
                atmosphere=afgl_us_standard(gases=["CH4", "H2O"]),
                wind_calibration={
                    "form": "linear", "slope": 0.33, "intercept": 0.45,
                    "source": "...",
                },
            )
            result = chain(
                cube, geometry=geometry, areas={7: polygon_lonlat},
                wind_u_m_s=2.0, wind_v_m_s=-1.0,
            )
            result.recipe["content_hash"], result.looks, result.candidates
    """

    backends: ClassVar[tuple[str, ...] | None] = ("numpy",)
    forbid_in_yaml: ClassVar[bool] = True
    _terminal: ClassVar[bool] = True

    def __init__(
        self,
        *,
        model: ForwardModel,
        atmosphere: AtmosphericState,
        wind_calibration: Mapping[str, Any],
        vetting_window: Any = None,
        vetting_table: Any = None,
        vetting_delta_grid: Any = None,
        vetting_key: Any = None,
        gas: str = "CH4",
        window_nm: tuple[float, float] = (2100.0, 2450.0),
        mean_method: str = "median",
        cov_method: str = "ledoit_wolf",
        tau: float = 3.0,
        min_area_px: int = 20,
        connectivity: int = 8,
        n_null: int = 100,
        vetting_box: int = 200,
        max_p_null: float = 0.05,
        length_method: str = "max_axis",
        uncertainty_fraction: float = 0.5,
        simplify_tolerance: float | None = 15.0,
        min_valid_fraction: float = 0.5,
    ) -> None:
        if not tau > 0:
            raise ParameterError(f"EmitPlumes: tau must be positive, got {tau}")
        low, high = window_nm
        if not low < high:
            raise ParameterError(
                f"EmitPlumes: window_nm must be (low, high), got {window_nm}"
            )
        for name, value in (
            ("max_p_null", max_p_null),
            ("min_valid_fraction", min_valid_fraction),
        ):
            if not 0.0 <= value <= 1.0:
                raise ParameterError(f"EmitPlumes: {name} must be in [0, 1]")
        self.model = model
        self.atmosphere = atmosphere
        self.wind_calibration = dict(wind_calibration)
        self.gas = gas
        self.window_nm = (float(low), float(high))
        self.mean_method = mean_method
        self.cov_method = cov_method
        self.tau = float(tau)
        self.min_area_px = int(min_area_px)
        self.connectivity = int(connectivity)
        self.n_null = int(n_null)
        self.vetting_box = int(vetting_box)
        self.max_p_null = float(max_p_null)
        self.length_method = length_method
        self.uncertainty_fraction = float(uncertainty_fraction)
        self.simplify_tolerance = simplify_tolerance
        self.min_valid_fraction = float(min_valid_fraction)
        # every stage that holds no scene data is built once, here
        self._wind = EffectiveWindSpeed(**self.wind_calibration)
        self._matched_filter = MatchedFilter(
            fit_on_call=True, mean_method=mean_method, cov_method=cov_method
        )
        self._to_mass = ColumnToMass(gas=gas, units_in="mol_m2", units_out="kg_m2")
        self._contours = PlumeContours(
            min_area_px=self.min_area_px,
            return_labels=True,
            connectivity=self.connectivity,
        )
        self._footprint = PlumeFootprint(
            min_area_m2=0.0, simplify_tolerance=simplify_tolerance
        )
        self._vetting = None
        if vetting_table is not None:
            if vetting_window is None or vetting_delta_grid is None:
                raise ParameterError(
                    "EmitPlumes: vetting needs vetting_window and "
                    "vetting_delta_grid beside vetting_table"
                )
            self._vetting = PlumeVetting(
                window=vetting_window,
                table=vetting_table,
                delta_grid=vetting_delta_grid,
                n_null=self.n_null,
                key=vetting_key,
                box=self.vetting_box,
            )

    def get_config(self) -> dict[str, Any]:
        """κ: every setting, without the model, the atmosphere and vetting's arrays."""
        return {
            "gas": self.gas,
            "window_nm": list(self.window_nm),
            "mean_method": self.mean_method,
            "cov_method": self.cov_method,
            "tau": self.tau,
            "min_area_px": self.min_area_px,
            "connectivity": self.connectivity,
            "n_null": self.n_null,
            "vetting_box": self.vetting_box,
            "max_p_null": self.max_p_null,
            "wind_calibration": self.wind_calibration,
            "length_method": self.length_method,
            "uncertainty_fraction": self.uncertainty_fraction,
            "simplify_tolerance": self.simplify_tolerance,
            "min_valid_fraction": self.min_valid_fraction,
        }

    def fingerprint(self) -> dict[str, str]:
        """Digests of what `get_config` leaves out: the model, atmosphere, vetting."""
        hashes = self.hashes()
        return {"pre": hashes.h_pre, "model": hashes.h_model, "post": hashes.h_post}

    def hashes(self) -> ChainHashes:
        """h_pre, h_model, h_post, h(κ) and h_chain of this configured chain.

        They do not depend on the scene: a scene's geometry and wind are data,
        so two scenes run by one chain share a recipe.
        """
        # h_pre = H(hash(MF settings) ‖ digest(model) ‖ digest(atmosphere))
        h_pre = sha256_hex(
            pipeline_hash(self._matched_filter),
            model_digest(self.model),
            model_digest(self.atmosphere),
        )
        h_model = sha256_hex(stable_json(_THRESHOLD_DETECTOR))
        vetting = "off" if self._vetting is None else pipeline_hash(self._vetting)
        h_post = sha256_hex(stable_json(_POST_STAGES), vetting)
        h_kappa = sha256_hex(stable_json(self.get_config()))
        h_chain = sha256_hex(h_pre, h_model, h_post, h_kappa)
        return ChainHashes(h_pre, h_model, h_post, h_kappa, h_chain)

    def recipe(self) -> dict[str, Any]:
        """The recipe as geoapps records it (its ``RecipeRef``)."""
        hashes = self.hashes()
        return {
            "content_hash": hashes.h_chain,
            "definition": {
                "name": "plumax.pipelines.emit_plumes",
                "version": 1,
                "h_pre": hashes.h_pre,
                "h_model": hashes.h_model,
                "h_post": hashes.h_post,
                "h_kappa": hashes.h_kappa,
                "detector": _THRESHOLD_DETECTOR,
                "post": _POST_STAGES if self._vetting else _POST_STAGES[1:],
            },
            "params": self.get_config(),
            "model_kind": _THRESHOLD_DETECTOR["kind"],
            "model_hash": hashes.h_model,
        }

    def _apply(
        self,
        cube: GeoArray,
        *,
        geometry: ViewingGeometry,
        areas: Mapping[int, Any],
        wind_u_m_s: float,
        wind_v_m_s: float,
    ) -> EmitPlumesResult:
        require_geoarray(cube, "EmitPlumes")
        if np.ndim(cube) != 3:
            raise ShapeError(
                f"EmitPlumes: the cube must be (B, H, W), got {np.shape(cube)}"
            )
        # --- enhancement: α on ln L of the window's bands ---
        bands = self._window_bands(cube)
        window = cube.isel(band=bands)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_radiance = np.log(np.asarray(window.data, dtype=float))
        log_window = window.with_data(log_radiance)
        target = UnitAbsorptionTarget(
            model=self.model,
            atmosphere=self.atmosphere,
            surface=Lambertian(1.0),
            geometry=geometry,
            gas=self.gas,
            log_cube=True,
            mean_method=self.mean_method,
        )(log_window)
        # α = (x − μ)ᵀ Σ⁻¹ t / tᵀ Σ⁻¹ t  [mol/m²]  (H, W)
        enhancement = MatchedFilter(
            target=target,
            fit_on_call=True,
            mean_method=self.mean_method,
            cov_method=self.cov_method,
        )(log_window)
        alpha = np.asarray(enhancement.data, dtype=float)
        valid = np.isfinite(alpha) & np.asarray(valid_pixels(window))
        # --- detector: α > τ σ̂, components ---
        # σ̂ = 1.4826 median |α − median α| over the valid pixels
        alpha_valid = alpha[valid]
        sigma = _MAD_TO_SIGMA * np.median(np.abs(alpha_valid - np.median(alpha_valid)))
        mask = PlumeMask(
            threshold=self.tau * float(sigma),
            min_area_px=self.min_area_px,
            connectivity=self.connectivity,
        )(enhancement)
        labels = self._contours(mask)
        label_image = np.asarray(labels.data)
        label_ids = [int(k) for k in np.unique(label_image) if k > 0]
        # --- vetting: p_null per component ---
        scores = None
        p_null = [float("nan")] * len(label_ids)
        if self._vetting is not None and label_ids:
            component_masks = np.stack([label_image == k for k in label_ids])
            scores = self._vetting(cube, enhancement, component_masks)
            p_null = [float(p) for p in scores["p_null"].values]
        kept = [
            (index, k)
            for index, k in enumerate(label_ids)
            if not p_null[index] > self.max_p_null
        ]
        # --- flux and outline of each plume kept ---
        wind = self._wind(wind_u_m_s, wind_v_m_s)
        u_eff = float(wind["u_eff_m_s"])
        wind_speed = float(np.hypot(wind_u_m_s, wind_v_m_s))
        mass = self._to_mass(enhancement)
        to_lonlat = pyproj.Transformer.from_crs(cube.crs, _LONLAT, always_xy=True)
        pixel_size_m = _pixel_size_m(cube.transform)
        outlines = self._outlines(labels, enhancement, [k for _, k in kept])
        area_shapes = {
            int(location_id): shapely.geometry.shape(area)
            if isinstance(area, Mapping)
            else area
            for location_id, area in areas.items()
        }
        candidates = []
        for index, k in kept:
            component = label_image == k
            ime = IMEEstimate(
                wind_speed=u_eff,
                length_method=self.length_method,
                uncertainty_fraction=self.uncertainty_fraction,
            )(mass, component)
            origin = _origin_lonlat(alpha, component, cube.transform, to_lonlat)
            vetted = scores is not None and not np.isnan(p_null[index])
            candidates.append(
                {
                    "geometry": outlines[k],
                    "origin": shapely.geometry.mapping(origin),
                    "marks": {
                        "q_kg_h": ime["emission_rate_kg_s"] * _SECONDS_PER_HOUR,
                        "q_sigma_kg_h": ime["emission_rate_uncertainty_kg_s"]
                        * _SECONDS_PER_HOUR,
                        "p": 1.0 - p_null[index] if vetted else 0.5,
                        "wind_u_m_s": float(wind_u_m_s),
                        "wind_v_m_s": float(wind_v_m_s),
                        "wind_speed_m_s": wind_speed,
                    },
                    "location_id": _area_holding(origin, area_shapes),
                    "pixel_size_m": pixel_size_m,
                    "attrs": {
                        "label": k,
                        "n_pixels": int(component.sum()),
                        "max_enhancement_mol_m2": float(alpha[component].max()),
                        "ime_kg": ime["ime_kg"],
                        "length_m": ime["length_m"],
                        "u_eff_m_s": u_eff,
                        "vetted": vetted,
                        "p_null": p_null[index] if vetted else None,
                        "d_norm": float(scores["d_norm"].values[index])
                        if scores is not None
                        else None,
                    },
                }
            )
        # --- a look at every area ---
        conditions = {
            "wind_u_m_s": float(wind_u_m_s),
            "wind_v_m_s": float(wind_v_m_s),
            "u_eff_m_s": u_eff,
        }
        looks = [
            self._look(location_id, shape, enhancement, valid, pixel_size_m, conditions)
            for location_id, shape in area_shapes.items()
        ]
        return EmitPlumesResult(
            recipe=self.recipe(),
            looks=looks,
            candidates=candidates,
            enhancement=enhancement,
            labels=labels,
            scores=scores,
        )

    def _window_bands(self, cube: GeoArray) -> np.ndarray:
        wavelengths = (getattr(cube, "attrs", None) or {}).get("wavelengths")
        if wavelengths is None or len(wavelengths) != np.shape(cube)[0]:
            raise ShapeError(
                "EmitPlumes: the cube needs attrs['wavelengths'], one per band"
            )
        wavelength_nm = np.asarray(wavelengths, dtype=float)
        low, high = self.window_nm
        bands = np.flatnonzero((wavelength_nm >= low) & (wavelength_nm <= high))
        if bands.size == 0:
            raise ShapeError(
                f"EmitPlumes: no band of the cube lies in {self.window_nm}"
            )
        return bands

    def _outlines(
        self, labels: GeoArray, enhancement: GeoArray, keep: list[int]
    ) -> dict[int, dict[str, Any]]:
        """GeoJSON polygons in lon and lat, one per kept label."""
        if not keep:
            return {}
        kept_labels = labels.with_data(
            np.where(np.isin(labels.data, keep), labels.data, 0).astype(np.int32)
        )
        footprints = self._footprint(kept_labels, enhancement=enhancement)
        footprints = footprints.to_crs(_LONLAT)
        return {
            int(label): shapely.geometry.mapping(group.geometry.union_all())
            for label, group in footprints.groupby("label_id")
        }

    def _look(
        self,
        location_id: int,
        shape: Any,
        enhancement: GeoArray,
        valid: np.ndarray,
        pixel_size_m: float,
        conditions: dict[str, float],
    ) -> dict[str, Any]:
        """One area's look: the share of its pixels with a usable α, and why not."""
        # PolygonMask is True outside the area
        inside = ~np.asarray(
            PolygonMask(geometry=shape, crs=_LONLAT)(enhancement).data, dtype=bool
        )
        n_inside = int(inside.sum())
        valid_fraction = float((inside & valid).sum() / n_inside) if n_inside else 0.0
        invalid_reason = None
        if n_inside == 0:
            invalid_reason = "outside the scene"
        elif valid_fraction < self.min_valid_fraction:
            invalid_reason = "too few valid pixels"
        return {
            "location_id": location_id,
            "valid_fraction": valid_fraction,
            "invalid_reason": invalid_reason,
            # TODO(plumax#503): the smallest Q̂ this look could see
            "detection_limit": None,
            "pixel_size_m": pixel_size_m,
            "conditions": conditions,
        }


def _pixel_size_m(transform: Any) -> float:
    """√|a e − b d|: the side of a square pixel of the same area [m].

    ``transform`` is the affine (a, b, c, d, e, f) of a GeoArray.
    """
    a, b, _, d, e, _ = (float(v) for v in np.asarray(transform)[:6])
    return float(np.sqrt(abs(a * e - b * d)))


def _origin_lonlat(
    alpha: np.ndarray, component: np.ndarray, transform: Any, to_lonlat: Any
) -> Any:
    """The centre of the component's pixel of largest α, as a lon-lat point."""
    masked = np.where(component, alpha, -np.inf)
    row, col = np.unravel_index(np.argmax(masked), masked.shape)
    a, b, c, d, e, f = (float(v) for v in np.asarray(transform)[:6])
    # (x, y) = A (col + ½, row + ½) + (c, f), the pixel's centre
    x = a * (col + 0.5) + b * (row + 0.5) + c
    y = d * (col + 0.5) + e * (row + 0.5) + f
    lon, lat = to_lonlat.transform(x, y)
    return shapely.geometry.Point(lon, lat)


def _area_holding(point: Any, areas: Mapping[int, Any]) -> int | None:
    """The first area that holds the point, or ``None``."""
    for location_id, shape in areas.items():
        if shape.covers(point):
            return location_id
    return None
