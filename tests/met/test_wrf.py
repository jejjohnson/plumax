"""Tests for the ``wrfout`` loader and the ``MetField`` wind adapter."""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from plumax.errors import DomainError, MissingVariableError
from plumax.les_fvm import simulate_eulerian_dispersion, wind_field_from_callable
from plumax.les_fvm.grid import make_grid
from plumax.met import MetField, load_wrf, to_prescribed_wind
from plumax.met.field import interpolate_in_time


DOMAIN_X = (0.0, 300.0, 6)
DOMAIN_Y = (0.0, 200.0, 4)
DOMAIN_Z = (0.0, 80.0, 4)
ORIGIN = (100.0, 100.0)


@pytest.fixture(scope="module")
def loaded(synthetic_wrf):
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    return grid, load_wrf(synthetic_wrf.path, plume_grid=grid, origin=ORIGIN)


@pytest.fixture(scope="module")
def loaded_f32(synthetic_wrf):
    """Same field on the float32 grid ``simulate_eulerian_dispersion`` builds."""
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z)
    return grid, load_wrf(synthetic_wrf.path, plume_grid=grid, origin=ORIGIN)


def test_shapes_times_and_stamp(loaded, synthetic_wrf):
    grid, field = loaded
    assert isinstance(field, MetField)
    nz, ny, nx = grid.interior_shape
    assert field.u.shape == (3, nz, ny, nx)
    assert field.pbl_height.shape == (3, ny, nx)
    np.testing.assert_allclose(np.asarray(field.times), synthetic_wrf.seconds)
    assert field.t0 == "2024-06-01_00:00:00"


def test_wind_lands_on_les_fvm_stagger_points(loaded, synthetic_wrf):
    """Loaded wind equals the analytic wind sampled the way les_fvm samples it.

    ``wind_field_from_callable`` evaluates ``u`` at U-points and ``v`` at
    V-points; the loader must put the destaggered, regridded WRF wind on the
    same points. The analytic wind is linear, so agreement is to round-off.
    """
    grid, field = loaded
    spec = synthetic_wrf

    def analytic(t, X, Y, Z):
        return (
            spec.u(X + ORIGIN[0], Y + ORIGIN[1], Z, 0),
            spec.v(X + ORIGIN[0], Y + ORIGIN[1], Z, 0),
            spec.w(X + ORIGIN[0], Y + ORIGIN[1], Z, 0),
        )

    expected = wind_field_from_callable(grid, analytic)(0.0)
    got = to_prescribed_wind(field)(0.0)
    for name, e, g in zip("uvw", expected, got, strict=True):
        np.testing.assert_allclose(
            np.asarray(g), np.asarray(e), rtol=0, atol=1e-9, err_msg=name
        )


def test_time_interpolation_is_piecewise_linear_and_clamped(loaded):
    _grid, field = loaded
    u0, u1 = field.u[0], field.u[1]
    mid = interpolate_in_time(field.times, field.u, 1800.0)
    np.testing.assert_allclose(np.asarray(mid), np.asarray(0.5 * (u0 + u1)), atol=1e-12)
    before = interpolate_in_time(field.times, field.u, -500.0)
    after = interpolate_in_time(field.times, field.u, 1.0e6)
    np.testing.assert_array_equal(np.asarray(before), np.asarray(u0))
    np.testing.assert_array_equal(np.asarray(after), np.asarray(field.u[-1]))


def _interp_oracle(times, values, t):
    """``jnp.interp`` on each channel: linear, end values held."""
    channels = einx.id("time ... -> (...) time", values)
    held = jax.vmap(lambda channel: jnp.interp(t, times, channel))(channels)
    return held.reshape(values.shape[1:])


def _time_samples(seed):
    """Uneven met times far from their epoch, and queries past both ends."""
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.uniform(600.0, 3600.0, 8)) + rng.uniform(0.0, 1e5)
    values = 10.0 * rng.normal(size=(8, 3, 4))
    queries = np.linspace(times[0] - 5000.0, times[-1] + 5000.0, 97)
    return times, values, np.concatenate([queries, times])


@pytest.mark.parametrize("seed", range(3))
def test_time_interpolation_matches_jnp_interp(seed):
    """The functax plan equals ``jnp.interp`` (end values held) to rounding.

    Bounds, float64 then float32: 1e-12 relative is #245's bar (measured
    2e-15); in float32 the plan reads λ from the index position u = k + λ,
    so δλ ≤ ε (n_time − 1) and the read is within ε (2 (n_time − 1) + 2)
    max |v| (measured 3.2 ε max |v|, against 0.7 ε for the clip it replaced).
    """
    times, values, queries = _time_samples(seed)
    read = jax.jit(jax.vmap(interpolate_in_time, in_axes=(None, None, 0)))
    expected = jax.vmap(
        lambda t: _interp_oracle(jnp.asarray(times), jnp.asarray(values), t)
    )(jnp.asarray(queries))
    got = read(jnp.asarray(times), jnp.asarray(values), jnp.asarray(queries))
    np.testing.assert_allclose(
        np.asarray(got),
        np.asarray(expected),
        rtol=1e-12,
        atol=1e-12 * np.abs(values).max(),
    )

    times_32 = jnp.asarray(times, jnp.float32)
    values_32 = jnp.asarray(values, jnp.float32)
    queries_32 = jnp.asarray(queries, jnp.float32)
    expected_32 = jax.vmap(
        lambda t: _interp_oracle(
            times_32.astype(jnp.float64), values_32.astype(jnp.float64), t
        )
    )(queries_32.astype(jnp.float64))
    got_32 = read(times_32, values_32, queries_32)
    assert got_32.dtype == jnp.float32
    eps = float(jnp.finfo(jnp.float32).eps)
    bound = eps * (2 * (times.size - 1) + 2) * np.abs(values).max()
    np.testing.assert_allclose(
        np.asarray(got_32, dtype=np.float64), np.asarray(expected_32), atol=bound
    )


def test_time_interpolation_gradient_matches_jnp_interp():
    """∂f/∂t is the segment slope, one-sided at the end nodes as ``jnp.interp``.

    At the first and last met time the gradient is that of the end segment or
    zero (``jnp.interp``'s rule); the clip it replaced gave half of it there
    (#245). Everywhere else, interior nodes included, it is unchanged.
    """
    times, values, queries = _time_samples(0)
    times, values = jnp.asarray(times), jnp.asarray(values)
    grad_plan = jax.jit(
        jax.vmap(jax.grad(lambda t: interpolate_in_time(times, values, t).sum()))
    )(jnp.asarray(queries))
    grad_oracle = jax.vmap(jax.grad(lambda t: _interp_oracle(times, values, t).sum()))(
        jnp.asarray(queries)
    )
    np.testing.assert_allclose(
        np.asarray(grad_plan), np.asarray(grad_oracle), rtol=1e-10, atol=1e-14
    )
    # the gradient reaches the samples, two taps per query
    grad_values = jax.grad(lambda v: interpolate_in_time(times, v, queries[3]).sum())(
        values
    )
    np.testing.assert_allclose(float(grad_values.sum()), values[0].size, rtol=1e-12)


def test_time_interpolation_of_one_time_is_that_time():
    values = jnp.arange(6.0).reshape(1, 2, 3)
    got = interpolate_in_time(jnp.array([30.0]), values, 1.0e4)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(values[0]))


def test_pressure_column_integral_matches_analytic(loaded, synthetic_wrf):
    """Column integral of the loaded pressure equals the exact analytic integral.

    Pressure is linear in height in the fixture, so the vertical regrid is
    exact and the discrete column sum over the analysis levels equals the
    analytic ∫ p dz over [0, z_top] to round-off.
    """
    grid, field = loaded
    z_top = DOMAIN_Z[1]
    got = (field.pressure[0] * grid.dz).sum(axis=0)  # (ny, nx)
    p = synthetic_wrf.pressure
    exact = 0.5 * (p(0.0) + p(z_top)) * z_top  # trapezoid is exact for linear p
    np.testing.assert_allclose(np.asarray(got), exact, rtol=1e-12)


def test_temperature_and_pbl_are_physical(loaded, synthetic_wrf):
    grid, field = loaded
    temp = np.asarray(field.temperature)
    assert np.all(np.isfinite(temp))
    assert temp.min() > 250.0 and temp.max() < 310.0
    x_t = np.asarray(grid.x) + ORIGIN[0]
    expected = np.broadcast_to(
        synthetic_wrf.pbl_height(x_t, 0.0), field.pbl_height[0].shape
    )
    np.testing.assert_allclose(np.asarray(field.pbl_height[0]), expected, atol=1e-9)


def test_time_slice(synthetic_wrf):
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    field = load_wrf(
        synthetic_wrf.path, plume_grid=grid, origin=ORIGIN, times=slice(1, 3)
    )
    assert field.n_time == 2
    np.testing.assert_allclose(np.asarray(field.times), [0.0, 3600.0])
    with pytest.raises(ValueError, match="selects no time steps"):
        load_wrf(synthetic_wrf.path, plume_grid=grid, origin=ORIGIN, times=slice(5, 6))


def test_times_only_file_keeps_hourly_cadence(tmp_path):
    from tests.met.conftest import write_synthetic_wrfout

    spec = write_synthetic_wrfout(tmp_path / "wrfout_no_xtime.nc", with_xtime=False)
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    field = load_wrf(spec.path, plume_grid=grid, origin=ORIGIN)
    np.testing.assert_allclose(np.asarray(field.times), spec.seconds)
    assert field.t0 == "2024-06-01_00:00:00"


def test_vertical_targets_are_relative_to_grid_surface(loaded, synthetic_wrf):
    """A grid whose surface sits at z_min != 0 sees the same heights above ground."""
    _grid_ref, field_ref = loaded
    z_min, z_max, nz = DOMAIN_Z
    lifted = make_grid(
        DOMAIN_X, DOMAIN_Y, (z_min + 50.0, z_max + 50.0, nz), dtype=jnp.float64
    )
    field = load_wrf(synthetic_wrf.path, plume_grid=lifted, origin=ORIGIN)
    np.testing.assert_allclose(np.asarray(field.u), np.asarray(field_ref.u), atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(field.pressure), np.asarray(field_ref.pressure), rtol=1e-12
    )


def test_grid_outside_wrf_domain_raises(synthetic_wrf):
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    too_far = (synthetic_wrf.x_max - 100.0, 100.0)
    with pytest.raises(DomainError, match="does not extrapolate horizontally"):
        load_wrf(synthetic_wrf.path, plume_grid=grid, origin=too_far)


@pytest.mark.slow
def test_simulate_eulerian_dispersion_runs_on_loaded_met(loaded_f32):
    _grid, field = loaded_f32
    ds = simulate_eulerian_dispersion(
        domain_x=DOMAIN_X,
        domain_y=DOMAIN_Y,
        domain_z=DOMAIN_Z,
        t_start=0.0,
        t_end=10.0,
        save_interval=5.0,
        emission_rate=0.1,
        source_location=(50.0, 100.0, 20.0),
        wind_field=to_prescribed_wind(field),
        # "pg" needs a scalar wind speed the runner cannot derive from a
        # prescribed field; use explicit (K_h, K_z) instead.
        eddy_diffusivity=(2.0, 0.5),
        solver="tsit5",
        dt0=0.5,
    )
    c = ds["concentration"].values
    assert np.all(np.isfinite(c))
    assert c[-1].max() > 0.0


def test_rotated_file_keeps_grid_relative_wind(tmp_path, loaded):
    """COSALPHA / SINALPHA in the file must not rotate the grid-frame wind."""
    from tests.met.conftest import write_synthetic_wrfout

    _grid_ref, field_ref = loaded
    spec = write_synthetic_wrfout(tmp_path / "wrfout_rotated.nc", alpha_deg=12.0)
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    field = load_wrf(spec.path, plume_grid=grid, origin=ORIGIN)
    np.testing.assert_allclose(np.asarray(field.u), np.asarray(field_ref.u), atol=1e-9)
    np.testing.assert_allclose(np.asarray(field.v), np.asarray(field_ref.v), atol=1e-9)


def test_missing_io_extra_names_it(synthetic_wrf, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "xrops.atm", None)
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    with pytest.raises(ImportError, match=r"plumax\[io\]"):
        load_wrf(synthetic_wrf.path, plume_grid=grid, origin=ORIGIN)


# A Permian Basin site; the synthetic WRF grid is laid out in its UTM zone.
_SITE = (31.95, -102.15)
_SW = (-2000.0, -1500.0)  # frame metres of the WRF south-west mass point


@pytest.fixture(scope="module")
def latlon_wrf(tmp_path_factory):
    from plumax.met import LocalFrame
    from tests.met.conftest import write_synthetic_wrfout

    pytest.importorskip("pyproj")
    frame = LocalFrame.at(*_SITE)
    path = tmp_path_factory.mktemp("met") / "wrfout_latlon.nc"
    return frame, write_synthetic_wrfout(path, latlon=(frame, *_SW))


def test_frame_placement_matches_wrf_metres(latlon_wrf):
    """A LocalFrame on the WRF grid's own axes reproduces placement by metres.

    The analysis frame shares the WRF grid's UTM zone, so it differs from the
    WRF grid only by a shift: frame-axis winds equal WRF's grid-relative ones,
    and every field must match the metre-offset load. The wind path goes
    through COSALPHA (earth-relative) and back through the frame's east/north
    axes, so this checks both rotations.
    """
    from plumax.met import LocalFrame

    frame, spec = latlon_wrf
    lat0, lon0 = frame.to_latlon(_SW[0] + ORIGIN[0], _SW[1] + ORIGIN[1])
    analysis = LocalFrame(float(lat0), float(lon0), frame.epsg)
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)

    by_metres = load_wrf(spec.path, plume_grid=grid, origin=ORIGIN)
    by_frame = load_wrf(spec.path, plume_grid=grid, origin=analysis)
    for name in ("u", "v", "w", "temperature", "pressure", "pbl_height"):
        np.testing.assert_allclose(
            np.asarray(getattr(by_frame, name)),
            np.asarray(getattr(by_metres, name)),
            atol=1e-5,
            rtol=1e-9,
            err_msg=name,
        )
    assert by_frame.t0 == by_metres.t0


def test_frame_placement_needs_latlon_and_rotation(synthetic_wrf, tmp_path):
    from plumax.met import LocalFrame
    from tests.met.conftest import write_synthetic_wrfout

    pytest.importorskip("pyproj")
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    frame = LocalFrame.at(*_SITE)
    rotated_only = write_synthetic_wrfout(tmp_path / "rot.nc", alpha_deg=0.0)
    with pytest.raises(MissingVariableError, match="XLAT / XLONG"):
        load_wrf(rotated_only.path, plume_grid=grid, origin=frame)
    with pytest.raises(MissingVariableError, match="COSALPHA / SINALPHA"):
        load_wrf(synthetic_wrf.path, plume_grid=grid, origin=frame)


def test_frame_outside_wrf_domain_raises(latlon_wrf):
    from plumax.met import LocalFrame

    _frame, spec = latlon_wrf
    far = LocalFrame.at(_SITE[0] + 1.0, _SITE[1])  # ~110 km north
    grid = make_grid(DOMAIN_X, DOMAIN_Y, DOMAIN_Z, dtype=jnp.float64)
    with pytest.raises(ValueError, match="outside the source domain"):
        load_wrf(spec.path, plume_grid=grid, origin=far)


@pytest.mark.slow
def test_the_index_map_refuses_the_hull_sliver_outside_a_lambert_grid():
    """Points a quarter cell outside the mass points have no index.

    A Delaunay interpolant of the mass points filled their convex hull, so on a
    Lambert grid, whose southern row bows in the frame, it gave such points
    row 0 instead of NaN.
    """
    pyproj = pytest.importorskip("pyproj")
    from plumax.met import LocalFrame
    from plumax.met._src.wrf import _wrf_index_map

    lambert = pyproj.Proj(
        proj="lcc", lat_1=30, lat_2=60, lat_0=40, lon_0=-98, R=6_370_000
    )
    n, spacing = 200, 3000.0
    offsets = (np.arange(n) - n / 2) * spacing
    mass_x, mass_y = np.meshgrid(offsets, offsets)
    lon, lat = lambert(mass_x, mass_y, inverse=True)
    frame = LocalFrame.at(float(lat[n // 2, n // 2]), float(lon[n // 2, n // 2]))
    to_index = _wrf_index_map(lat, lon, frame)

    # 20 points a quarter cell south of the southern row
    cols = np.linspace(60, 140, 20)
    south_lon, south_lat = lambert(
        mass_x[0, 0] + cols * spacing,
        np.full(20, mass_y[0, 0] - 0.25 * spacing),
        inverse=True,
    )
    x, y = frame.to_xy(south_lat, south_lon)
    index_x, index_y = to_index(x[None], y[None])
    assert np.isnan(index_x).all() and np.isnan(index_y).all()

    # the mass points themselves, the edge rows and columns among them, are inside
    edge = np.concatenate([np.arange(n), np.full(n, n - 1), np.zeros(n, int)])
    rows = np.concatenate([np.zeros(n, int), np.arange(n), np.arange(n)])
    edge_x, edge_y = frame.to_xy(lat[rows, edge], lon[rows, edge])
    index_x, index_y = to_index(edge_x[None], edge_y[None])
    np.testing.assert_allclose(index_x[0], edge, atol=1e-6)
    np.testing.assert_allclose(index_y[0], rows, atol=1e-6)

    # inside, the index is the projection's own
    inner = np.linspace(-2e4, 2e4, 8)
    query_x, query_y = np.meshgrid(inner, inner)
    query_lat, query_lon = frame.to_latlon(query_x, query_y)
    proj_x, proj_y = lambert(query_lon, query_lat)
    index_x, index_y = to_index(query_x, query_y)
    np.testing.assert_allclose(index_x, (proj_x - mass_x[0, 0]) / spacing, atol=1e-4)
    np.testing.assert_allclose(index_y, (proj_y - mass_y[0, 0]) / spacing, atol=1e-4)
