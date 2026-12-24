"""Tests for Monin–Obukhov similarity, the PBL diagnostic and the Hanna factory."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from plumax.les_fvm.grid import make_grid
from plumax.met import (
    MetField,
    MoninObukhov,
    hanna_turbulence_from,
    pbl_height_bulk_richardson,
)
from plumax.met.surface_layer import (
    CP_DRY,
    GRAVITY,
    KARMAN,
    R_DRY,
    friction_velocity,
    phi_h,
    phi_m,
    psi_h,
    psi_m,
)


GRID = make_grid((0.0, 400.0, 4), (0.0, 300.0, 4), (0.0, 1000.0, 20), dtype=jnp.float64)
Z0 = 0.1  # m
PBLH = 800.0  # m


def heights() -> np.ndarray:
    z = np.asarray(GRID.z)
    return z - (z[0] - 0.5 * GRID.dz)


def make_field(
    *, u_of_z, temperature_of_z, pressure: float = 1.0e5, n_time: int = 2
) -> MetField:
    z = heights()
    nz, ny, nx = z.size, GRID.y.size, GRID.x.size
    shape = (n_time, nz, ny, nx)
    column = lambda f: np.broadcast_to(f(z)[None, :, None, None], shape)
    return MetField(
        plume_grid=GRID,
        times=jnp.arange(n_time, dtype=jnp.float64) * 3600.0,
        u=jnp.asarray(column(u_of_z)),
        v=jnp.zeros(shape),
        w=jnp.zeros(shape),
        temperature=jnp.asarray(column(temperature_of_z)),
        pressure=jnp.full(shape, pressure),
        pbl_height=jnp.full((n_time, ny, nx), PBLH),
    )


WIND = make_field(
    u_of_z=lambda z: 5.0 + 0.0 * z, temperature_of_z=lambda z: 300.0 + 0.0 * z
)


# ---- stability functions --------------------------------------------------


def test_neutral_limits_and_continuity():
    for fn, at_zero in ((phi_m, 1.0), (phi_h, 1.0), (psi_m, 0.0), (psi_h, 0.0)):
        for zeta in (-1e-9, 0.0, 1e-9):
            assert float(fn(jnp.asarray(zeta))) == pytest.approx(at_zero, abs=1e-7)


# ---- u*, L, w* ------------------------------------------------------------


@pytest.mark.slow
def test_neutral_is_the_log_law():
    layer = MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=0.0)
    z_ref = 0.5 * GRID.dz
    np.testing.assert_allclose(
        layer.u_star, KARMAN * 5.0 / np.log(z_ref / Z0), rtol=1e-12
    )
    assert np.all(np.asarray(layer.inverse_obukhov_length) == 0.0)
    assert np.all(np.asarray(layer.w_star) == 0.0)


@pytest.mark.slow
@pytest.mark.parametrize("heat", [200.0, -20.0])
def test_fixed_point_satisfies_both_similarity_equations(heat):
    layer = MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=heat)
    u_star = np.asarray(layer.u_star)
    inv_l = np.asarray(layer.inverse_obukhov_length)
    rho = 1.0e5 / (R_DRY * 300.0)
    # 1/L = −κ g H / (ρ c_p T u*³)
    np.testing.assert_allclose(
        inv_l, -KARMAN * GRAVITY * heat / (rho * CP_DRY * 300.0 * u_star**3), rtol=1e-6
    )
    np.testing.assert_allclose(
        u_star,
        friction_velocity(jnp.asarray(5.0), 0.5 * GRID.dz, Z0, jnp.asarray(inv_l)),
        rtol=1e-6,
    )
    assert np.all(np.sign(inv_l) == -np.sign(heat))  # heating → unstable


def test_light_wind_night_gives_the_state_at_the_stable_limit():
    """No solution exists for H = −20 W m⁻² at 2 m s⁻¹: u* and 1/L stop at the limit."""
    night = make_field(
        u_of_z=lambda z: 2.0 + 0.0 * z, temperature_of_z=lambda z: 290.0 + 0.0 * z
    )
    layer = MoninObukhov()(night, z0=Z0, sensible_heat_flux=-20.0)
    z_ref = 0.5 * GRID.dz
    log_ratio = np.log(z_ref / Z0)
    np.testing.assert_allclose(
        layer.u_star, KARMAN * 2.0 / (1.5 * log_ratio), rtol=1e-12
    )
    np.testing.assert_allclose(
        layer.inverse_obukhov_length, log_ratio / (10.0 * (z_ref - Z0)), rtol=1e-12
    )


@pytest.mark.slow
def test_convective_velocity_scale():
    heat = 200.0
    layer = MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=heat)
    rho = 1.0e5 / (R_DRY * 300.0)
    expected = (GRAVITY * heat * PBLH / (rho * CP_DRY * 300.0)) ** (1.0 / 3.0)
    np.testing.assert_allclose(layer.w_star, expected, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("heat", [0.0, -20.0, 200.0])
def test_gradients_are_finite(heat):
    def total(h):
        layer = MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=h)
        return jnp.sum(layer.u_star + layer.inverse_obukhov_length + layer.w_star)

    assert np.isfinite(float(jax.grad(total)(jnp.asarray(heat))))


# ---- Hanna factory ----------------------------------------------------------


@pytest.mark.slow
def test_hanna_factory_regimes():
    neutral = MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=0.0)
    turb = hanna_turbulence_from(WIND, neutral, it=0, iy=1, ix=2)
    assert turb.obukhov_length == 0.0  # Hanna's neutral branch
    assert turb.pbl_height == PBLH

    convective = MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=200.0)
    turb = hanna_turbulence_from(WIND, convective, it=1, iy=0, ix=0)
    assert turb.obukhov_length < 0.0 and turb.w_star > 0.0
    sigma, tau = turb.at(jnp.array([10.0, 200.0, 600.0]))
    assert np.all(np.isfinite(np.asarray(sigma))) and np.all(np.asarray(tau) > 0.0)


# ---- bulk Richardson PBL height --------------------------------------------

#: Compiled once for the module: eagerly, every operation compiles on its own.
boundary_layer_height = eqx.filter_jit(pbl_height_bulk_richardson)


def test_bulk_richardson_matches_direct_profile():
    inversion = 400.0

    def theta(z):
        return 300.0 + 0.01 * np.maximum(z - inversion, 0.0)

    def u(z):
        return 2.0 + 0.005 * z

    field = make_field(u_of_z=u, temperature_of_z=theta)  # p = p_ref, so θ = T
    h = boundary_layer_height(field, ri_crit=0.25)

    # Ri_b(z) = g (θ(z) − θ_s)(z − z_s) / (θ_s (u(z) − u_s)²), first crossing
    z = heights()
    ri = np.zeros_like(z)
    ri[1:] = GRAVITY * (theta(z[1:]) - theta(z[0])) * (z[1:] - z[0])
    ri[1:] /= theta(z[0]) * (u(z[1:]) - u(z[0])) ** 2
    k = int(np.argmax(ri >= 0.25))
    frac = (0.25 - ri[k - 1]) / (ri[k] - ri[k - 1])
    expected = z[k - 1] + frac * (z[k] - z[k - 1])
    # the crossing is interpolated from the last level below the inversion
    assert inversion - GRID.dz < expected < z[-1]
    np.testing.assert_allclose(h, expected, rtol=1e-9)


def inversion_field(
    top: float, *, shear: float = 0.005, calm: bool = False
) -> MetField:
    """A neutral layer under an inversion that starts at `top` (m)."""
    return make_field(
        u_of_z=lambda z: 2.0 + (0.0 if calm else shear) * z,
        temperature_of_z=lambda z: 300.0 + 0.01 * np.maximum(z - top, 0.0),
    )


def test_bulk_richardson_equals_the_xrops_diagnostic():
    """The function it replaces, on columns of different winds and times."""
    xrops_atm = pytest.importorskip("xrops.atm")
    import xarray as xr

    field = inversion_field(400.0)
    rng = np.random.default_rng(0)
    noise = 0.3 * rng.standard_normal(field.u.shape)
    field = eqx.tree_at(lambda f: (f.u, f.v), field, (field.u + noise, field.v + noise))
    u, v = np.asarray(field.u), np.asarray(field.v)
    west = np.concatenate([u[..., :1], u[..., :-1]], axis=-1)
    south = np.concatenate([v[..., :1, :], v[..., :-1, :]], axis=-2)
    dims = ("time", "level", "y", "x")
    profiles = xr.Dataset(
        {
            "theta_v": (dims, np.asarray(field.temperature)),  # p = p_ref
            "u": (dims, 0.5 * (u + west)),
            "v": (dims, 0.5 * (v + south)),
        },
        coords={"z_agl": ("level", heights())},
    )
    expected = xrops_atm.pbl_height_bulk_richardson(profiles, theta_v="theta_v")
    np.testing.assert_allclose(
        boundary_layer_height(field), expected["pbl_height"], rtol=1e-12
    )


def test_bulk_richardson_is_nan_where_no_level_is_critical():
    neutral = make_field(
        u_of_z=lambda z: 2.0 + 0.005 * z, temperature_of_z=lambda z: 300.0 + 0.0 * z
    )
    assert np.isnan(boundary_layer_height(neutral)).all()


def test_bulk_richardson_of_calm_air_is_the_level_under_the_inversion():
    """No shear: Ri_b is +∞ at the first stable level."""
    h = boundary_layer_height(inversion_field(400.0, calm=True))
    below = heights()[heights() <= 400.0].max()
    np.testing.assert_allclose(h, below)


def test_bulk_richardson_gradient():
    field = inversion_field(400.0)

    @jax.jit
    def mean_height(shift):
        warmer = field.temperature + shift * jnp.linspace(0.0, 1.0, 20)[:, None, None]
        return jnp.mean(
            pbl_height_bulk_richardson(
                eqx.tree_at(lambda f: f.temperature, field, warmer)
            )
        )

    slope = float(jax.jit(jax.grad(mean_height))(0.05))
    step = 1e-5
    centred = (mean_height(0.05 + step) - mean_height(0.05 - step)) / (2 * step)
    assert slope < 0.0  # a more stable column has a lower boundary layer
    np.testing.assert_allclose(slope, centred, rtol=1e-6)


@pytest.mark.slow
def test_buoyancy_uses_actual_temperature_off_reference_pressure():
    """At p ≠ p_ref the θ/T factor must cancel: 1/L and w* carry T, not θ."""
    p, t, heat = 85_000.0, 290.0, 150.0
    field = make_field(
        u_of_z=lambda z: 5.0 + 0.0 * z,
        temperature_of_z=lambda z: t + 0.0 * z,
        pressure=p,
    )
    layer = MoninObukhov()(field, z0=Z0, sensible_heat_flux=heat)
    rho = p / (R_DRY * t)
    u_star = np.asarray(layer.u_star)
    np.testing.assert_allclose(
        layer.inverse_obukhov_length,
        -KARMAN * GRAVITY * heat / (rho * CP_DRY * t * u_star**3),
        rtol=1e-6,
    )
    expected_w = (GRAVITY * heat * PBLH / (rho * CP_DRY * t)) ** (1.0 / 3.0)
    np.testing.assert_allclose(layer.w_star, expected_w, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("heat", [0.0, 100.0, -20.0])
def test_calm_columns_stay_finite(heat):
    calm = make_field(
        u_of_z=lambda z: 0.0 * z, temperature_of_z=lambda z: 300.0 + 0.0 * z
    )
    layer = MoninObukhov()(calm, z0=Z0, sensible_heat_flux=heat)
    for value in (layer.u_star, layer.inverse_obukhov_length, layer.w_star):
        assert np.all(np.isfinite(np.asarray(value)))
    np.testing.assert_array_equal(layer.u_star, 0.0)
    if heat == 0.0:  # calm and neutral: the neutral limit
        np.testing.assert_array_equal(layer.inverse_obukhov_length, 0.0)
        turb = hanna_turbulence_from(calm, layer, it=0, iy=0, ix=0)
        sigma, tau = turb.at(jnp.array([10.0, 100.0]))
        assert np.all(np.isfinite(np.asarray(sigma))) and np.all(
            np.isfinite(np.asarray(tau))
        )


@pytest.mark.slow
@pytest.mark.parametrize("heat", [0.0, 100.0, -20.0])
def test_calm_columns_have_finite_wind_gradients(heat):
    calm = make_field(
        u_of_z=lambda z: 0.0 * z, temperature_of_z=lambda z: 300.0 + 0.0 * z
    )

    def total_u_star(u, v):
        field = eqx.tree_at(lambda f: (f.u, f.v), calm, (u, v))
        return jnp.sum(MoninObukhov()(field, z0=Z0, sensible_heat_flux=heat).u_star)

    grad_u, grad_v = jax.grad(total_u_star, argnums=(0, 1))(calm.u, calm.v)
    assert np.all(np.isfinite(np.asarray(grad_u)))
    assert np.all(np.isfinite(np.asarray(grad_v)))


# ---- house-style quartet for the forward: property, gradient, transforms ----


@pytest.mark.slow
@settings(max_examples=100, deadline=None)
@given(zeta=st.floats(-10.0, 5.0).filter(lambda z: abs(z) > 1e-6))
def test_phi_identity_property(zeta):
    for phi, psi in ((phi_m, psi_m), (phi_h, psi_h)):
        z = jnp.asarray(zeta)
        dpsi = jax.grad(psi)(z)
        np.testing.assert_allclose(phi(z), 1.0 - z * dpsi, rtol=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("heat", [-20.0, 50.0, 200.0])
def test_gradient_matches_central_differences(heat):
    def friction(h):
        layer = MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=h)
        return layer.u_star[0, 1, 1]

    step = 1e-3
    analytic = jax.jacrev(friction)(jnp.asarray(heat))
    numeric = (friction(heat + step) - friction(heat - step)) / (2.0 * step)
    np.testing.assert_allclose(analytic, numeric, rtol=1e-6)


@pytest.mark.slow
def test_eager_jit_and_vmap_agree_with_a_loop():
    heats = jnp.array([-20.0, 0.0, 50.0, 200.0])
    diagnose = lambda h: MoninObukhov()(WIND, z0=Z0, sensible_heat_flux=h).u_star
    looped = jnp.stack([diagnose(h) for h in heats])
    np.testing.assert_allclose(jax.jit(diagnose)(heats[2]), looped[2], rtol=1e-12)
    np.testing.assert_allclose(jax.vmap(diagnose)(heats), looped, rtol=1e-12)


def test_iteration_count_is_validated():
    from plumax.errors import PlumaxError

    with pytest.raises(PlumaxError, match="n_iterations"):
        MoninObukhov(n_iterations=0)
    assert MoninObukhov().with_n_iterations(5).n_iterations == 5
