"""EmitPlumes, the EMIT methane chain v1 (#503).

A hand-built 9-band cube on a 10 m UTM grid with a methane plume implanted
through the unit absorption target (ln L = ln L₀ + t ΔX) runs the chain without
vetting in the fast tier: one plume in the right area, a look at every area
(one outside the scene, one masked), hashes that move with τ and the model and
not with a rerun, and output that validates against geoapps' ``SceneResult``
(``scene_result.schema.json``, exported from geoapps' pydantic models at
geoapps 6a3fa5f). The plume-vetting notebook's scene runs it with vetting in
the slow tier: the confounder is a component and vetting drops it.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import jax
import numpy as np
import pytest
import radtrax
from radtrax import ParameterError, ShapeError
from radtrax.atmosphere import ViewingGeometry, afgl_us_standard
from radtrax.instrument import GaussianInstrument
from radtrax.solvers import BeerLambert
from radtrax.spectroscopy import TableOpacity
from radtrax.spectroscopy.synthetic import NU_CM, synthetic_table
from radtrax.surface import Lambertian

from plumax.pipelines import EmitPlumes
from tests.geo._carriers import DEFAULT_CRS, DEFAULT_TRANSFORM, GeoArray


pyproj = pytest.importorskip("pyproj")
shapely_geometry = pytest.importorskip("shapely.geometry")

SCHEMA = Path(__file__).with_name("scene_result.schema.json")
CENTERS_NM = np.arange(2296.0, 2357.0, 7.5)  # (9,)
WIND = {"form": "linear", "slope": 0.33, "intercept": 0.45, "source": "test"}
GEOMETRY = ViewingGeometry.from_angles(35.0, 10.0)
HEIGHT = WIDTH = 48
PLUME_ROW, PLUME_COL = 24, 12


@functools.cache
def _model() -> radtrax.ForwardModel:
    opacity = TableOpacity.from_datasets(
        {"CH4": synthetic_table(seed=0), "H2O": synthetic_table(seed=1)}
    )
    instrument = GaussianInstrument(NU_CM, CENTERS_NM, np.full(CENTERS_NM.size, 8.5))
    return radtrax.ForwardModel(opacity, BeerLambert(), instrument)


@functools.cache
def _atmosphere():
    return afgl_us_standard(z_top_km=20.0, gases=["CH4", "H2O"])


def _chain(**kwargs) -> EmitPlumes:
    kwargs.setdefault("model", _model())
    kwargs.setdefault("atmosphere", _atmosphere())
    kwargs.setdefault("wind_calibration", WIND)
    return EmitPlumes(**kwargs)


@functools.cache
def _cube() -> GeoArray:
    """2 bands outside the window, 9 inside it; a 0.3 mol/m² plume at (24, 12)."""
    rng = np.random.default_rng(0)
    y0 = np.asarray(_model()(_atmosphere(), Lambertian(1.0), GEOMETRY))  # (9,)
    t = np.asarray(
        radtrax.unit_absorption_target(
            _model(), _atmosphere(), Lambertian(1.0), GEOMETRY
        )
    )  # ∂ ln y / ∂ΔX (9,)
    ii, jj = np.mgrid[:HEIGHT, :WIDTH]
    along = np.clip(jj - PLUME_COL, 0, None)
    sigma = 1.5 + 0.2 * along
    delta_x = 0.3 * np.exp(-((ii - PLUME_ROW) ** 2) / (2 * sigma**2)) * 1.5 / sigma
    delta_x = np.where(jj >= PLUME_COL, delta_x, 0.0)  # ΔX [mol/m²] (H, W)
    albedo = 0.25 + 0.05 * rng.standard_normal((HEIGHT, WIDTH))
    log_window = np.log(albedo[None] * y0[:, None, None])
    log_window += t[:, None, None] * delta_x[None]
    window = np.exp(log_window) * (1 + rng.standard_normal(log_window.shape) / 300)
    outside = albedo[None] * y0.mean() * np.ones((2, 1, 1))
    radiance = np.concatenate([outside, window])  # (11, H, W)
    # a cloud: no valid radiance in the bottom-right corner
    radiance[:, 36:, 36:] = np.nan
    return GeoArray(
        radiance,
        transform=DEFAULT_TRANSFORM,
        crs=DEFAULT_CRS,
        fill_value=None,
        attrs={"wavelengths": [1600.0, 1700.0, *CENTERS_NM.tolist()]},
        dims=("band", "y", "x"),
    )


def _lonlat_box(row0: int, row1: int, col0: int, col1: int) -> dict:
    """A GeoJSON box over pixel rows and columns of the test grid, in lon and lat."""
    to_lonlat = pyproj.Transformer.from_crs(DEFAULT_CRS, "EPSG:4326", always_xy=True)
    a, b, c0, d, e, f = tuple(DEFAULT_TRANSFORM)[:6]
    corners = [
        (a * c + b * r + c0, d * c + e * r + f)
        for r, c in ((row0, col0), (row0, col1), (row1, col1), (row1, col0))
    ]
    ring = [to_lonlat.transform(x, y) for x, y in corners]
    return shapely_geometry.mapping(shapely_geometry.Polygon(ring))


AREAS = {
    1: _lonlat_box(16, 32, 8, 30),  # over the plume's source
    2: _lonlat_box(2, 12, 2, 12),  # clear
    3: _lonlat_box(38, 46, 38, 46),  # under the cloud
    4: _lonlat_box(200, 210, 200, 210),  # outside the scene
}


@pytest.fixture(scope="module")
def result():
    return _chain(tau=3.0)(
        _cube(), geometry=GEOMETRY, areas=AREAS, wind_u_m_s=3.0, wind_v_m_s=0.0
    )


def test_one_plume_in_the_right_area(result) -> None:
    assert len(result.candidates) == 1
    plume = result.candidates[0]
    assert plume["location_id"] == 1
    # pixels that touch only at a corner make a MultiPolygon
    assert plume["geometry"]["type"] in {"Polygon", "MultiPolygon"}
    assert plume["marks"]["q_kg_h"] > 0
    # not vetted: the marks say so with p = 0.5
    assert plume["marks"]["p"] == 0.5
    assert plume["attrs"]["vetted"] is False
    origin = shapely_geometry.shape(plume["origin"])
    assert shapely_geometry.shape(AREAS[1]).covers(origin)


def test_a_look_at_every_area(result) -> None:
    looks = {look["location_id"]: look for look in result.looks}
    assert set(looks) == set(AREAS)
    assert looks[1]["valid_fraction"] == 1.0 and looks[1]["invalid_reason"] is None
    assert looks[2]["invalid_reason"] is None
    assert looks[3]["valid_fraction"] == 0.0
    assert looks[3]["invalid_reason"] == "too few valid pixels"
    assert looks[4]["invalid_reason"] == "outside the scene"
    assert looks[1]["pixel_size_m"] == 10.0
    assert looks[1]["conditions"]["wind_u_m_s"] == 3.0


def test_output_validates_against_geoapps_scene_result(result) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    scene = {
        "scene_id": "EMIT_L1B_RAD_001_20260901T170512_test",
        "observed_at": "2026-09-01T17:05:12Z",
        "recipe": result.recipe,
        "scene": {"repo": "memory://scenes", "snapshot_id": "s0", "group": "g"},
        "looks": result.looks,
        "candidates": result.candidates,
    }
    # through JSON, as geoapps reads it
    scene = json.loads(json.dumps(scene))
    jsonschema.validate(scene, json.loads(SCHEMA.read_text()))


def test_hashes_move_with_settings_and_model_not_with_a_rerun() -> None:
    chain = _chain()
    hashes = chain.hashes()
    assert hashes == _chain().hashes()
    assert all(len(h) == 64 for h in hashes)
    lower_tau = _chain(tau=2.5).hashes()
    assert lower_tau.h_chain != hashes.h_chain
    assert lower_tau.h_kappa != hashes.h_kappa
    assert lower_tau.h_pre == hashes.h_pre
    other_atmosphere = _chain(
        atmosphere=afgl_us_standard(z_top_km=30.0, gases=["CH4", "H2O"])
    ).hashes()
    assert other_atmosphere.h_pre != hashes.h_pre
    assert other_atmosphere.h_chain != hashes.h_chain
    recipe = chain.recipe()
    assert recipe["content_hash"] == hashes.h_chain
    assert recipe["model_hash"] == hashes.h_model
    assert recipe["params"]["tau"] == 3.0


def test_a_rerun_returns_the_same_candidates(result) -> None:
    again = _chain(tau=3.0)(
        _cube(), geometry=GEOMETRY, areas=AREAS, wind_u_m_s=3.0, wind_v_m_s=0.0
    )
    assert again.recipe == result.recipe
    assert again.candidates == result.candidates
    assert again.looks == result.looks


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tau": 0.0}, "tau"),
        ({"window_nm": (2400.0, 2100.0)}, "window_nm"),
        ({"max_p_null": 1.5}, "max_p_null"),
        ({"vetting_table": np.zeros((3, 9))}, "vetting_window"),
    ],
)
def test_bad_settings_raise(kwargs, match) -> None:
    with pytest.raises(ParameterError, match=match):
        _chain(**kwargs)


def test_a_cube_without_window_bands_raises() -> None:
    with pytest.raises(ShapeError, match="no band"):
        _chain(window_nm=(500.0, 600.0))(
            _cube(), geometry=GEOMETRY, areas={}, wind_u_m_s=1.0, wind_v_m_s=0.0
        )


@pytest.mark.slow
def test_vetting_drops_the_confounder() -> None:
    """The notebook's scene at τ = 1: A and the confounder B are components."""
    from tests.vetting._vetting_scene import notebook_scene

    scene = notebook_scene()
    cube = GeoArray(
        np.moveaxis(scene.radiance, -1, 0),
        transform=DEFAULT_TRANSFORM,
        crs=DEFAULT_CRS,
        fill_value=None,
        attrs={"wavelengths": scene.wavelength_nm.tolist()},
        dims=("band", "y", "x"),
    )
    chain = _chain(
        window_nm=(2290.0, 2360.0),
        tau=1.0,
        vetting_window=scene.window,
        vetting_table=scene.table,
        vetting_delta_grid=scene.delta_grid,
        vetting_key=jax.random.key(0),
        n_null=50,
        vetting_box=16,
    )
    out = chain(
        cube,
        geometry=ViewingGeometry.from_angles(35.0, 10.0),
        areas={1: _lonlat_box(30, 50, 10, 60), 2: _lonlat_box(5, 28, 30, 60)},
        wind_u_m_s=3.0,
        wind_v_m_s=0.0,
    )
    labels = np.asarray(out.labels.data)
    components = [k for k in np.unique(labels) if k > 0]
    on_a = [k for k in components if (scene.masks[0] & (labels == k)).any()]
    on_b = [k for k in components if (scene.masks[1] & (labels == k)).any()]
    assert on_a and on_b
    kept = {plume["attrs"]["label"] for plume in out.candidates}
    assert kept == set(on_a)
    assert out.scores is not None
    assert [plume["location_id"] for plume in out.candidates] == [1]
    assert out.candidates[0]["marks"]["p"] == 1.0
    # the vetting's window, table, grid and key are in h_post
    assert chain.hashes().h_post != _chain(window_nm=(2290.0, 2360.0)).hashes().h_post
