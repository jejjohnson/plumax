"""The transport model as sesmax terms gives the numbers of the class it replaced.

``reference/dispersion_rhs.npz`` holds the output of ``EulerianDispersionRHS`` at
plumax 290d969 (2026-12-22), the last commit where that class computed the
tendency in one ``__call__``: for each case of :func:`_case`, the tendency of one
state at two times, and that state after a fixed-step Heun run. The class is a
wrapper around the terms now, so the file cannot be regenerated from this tree.
"""

from __future__ import annotations

from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sesmax_core as sx

from plumax.les_fvm.boundary import build_default_concentration_bc
from plumax.les_fvm.diffusion import EddyDiffusivity
from plumax.les_fvm.dynamics import (
    Advect,
    Diffuse,
    EulerianDispersionRHS,
    dispersion_model,
)
from plumax.les_fvm.grid import make_grid
from plumax.les_fvm.source import make_gaussian_source, make_surface_flux_source
from plumax.les_fvm.wind import uniform_wind_field, wind_field_from_callable


REFERENCE = Path(__file__).parent / "reference" / "dispersion_rhs.npz"
CASES = ("default", "dirichlet", "periodic")
#: evaluation times of the stored tendencies [s]; the source and wind vary in time
TIMES = (0.0, 37.0)
#: the stored Heun run: end time and step [s]
END_TIME, STEP = 200.0, 2.0


def _gusting_shear(t, x, y, z):
    """A wind that grows with height, veers along x and gusts in time."""
    gust = 1.0 + 0.3 * jnp.sin(2.0 * jnp.pi * t / 60.0)
    u = gust * (1.0 + 0.05 * z)
    v = 0.4 * jnp.cos(2.0 * jnp.pi * x / 120.0)
    w = 0.02 * jnp.sin(2.0 * jnp.pi * y / 80.0) * jnp.ones_like(z)
    return u, v, w


def _case(name):
    """``(model arguments, initial state)`` of one stored configuration.

    default: constant wind and K, the runner's boundaries, WENO5, a time-varying
    point source. dirichlet: a gusting sheared wind, field K, prescribed inflow on
    three faces, a TVD limiter. periodic: field K_h across two seams, first-order
    upwind, a surface flux.
    """
    grid = make_grid((0.0, 120.0, 12), (0.0, 80.0, 8), (0.0, 30.0, 6), dtype=float)
    rng = np.random.default_rng(232)
    state = (
        jnp.zeros(grid.shape)
        .at[1:-1, 1:-1, 1:-1]
        .set(rng.uniform(0.0, 1e-6, grid.interior_shape))
    )
    puffing = make_gaussian_source(
        grid, lambda t: 0.1 * (1.0 + jnp.sin(t / 30.0)), (25.0, 45.0, 7.5), 12.0
    )
    if name == "default":
        wind = uniform_wind_field(grid, u=2.0, v=0.5, w=0.0)
        eddy = EddyDiffusivity(horizontal=2.0, vertical=0.5)
        conditions = build_default_concentration_bc()
        return (grid, wind, eddy, puffing, *conditions, "weno5"), state
    field_k = EddyDiffusivity(
        horizontal=jnp.asarray(rng.uniform(0.5, 3.0, grid.interior_shape)),
        vertical=jnp.asarray(rng.uniform(0.1, 0.8, grid.interior_shape)),
    )
    if name == "dirichlet":
        wind = wind_field_from_callable(grid, _gusting_shear)
        conditions = build_default_concentration_bc(
            bc_x=(("dirichlet", 3e-7), "outflow"),
            bc_y=(("dirichlet", 1e-7), "neumann"),
            bc_z=(("dirichlet", 2e-7), "neumann"),
        )
        return (grid, wind, field_k, puffing, *conditions, "van_leer"), state
    flux = jnp.asarray(rng.uniform(0.0, 1e-7, grid.interior_shape[1:]))
    surface = make_surface_flux_source(grid, lambda t: flux * (1.0 + t / 100.0))
    wind = uniform_wind_field(grid, u=1.5, v=-1.0, w=0.0)
    conditions = build_default_concentration_bc(bc_x="periodic", bc_y="periodic")
    return (grid, wind, field_k, surface, *conditions, "upwind1"), state


@pytest.fixture(scope="module")
def stored():
    with np.load(REFERENCE) as archive:
        return dict(archive)


@pytest.mark.parametrize("time", TIMES)
@pytest.mark.parametrize("name", CASES)
def test_tendency_matches_the_stored_rhs(stored, name, time):
    arguments, state = _case(name)
    tendency = dispersion_model(*arguments).vector_field(jnp.asarray(time), state)
    expected = stored[f"{name}_tendency_{time:g}"]
    # round-off of the same operations, regrouped by the compiler
    np.testing.assert_allclose(
        tendency, expected, rtol=0, atol=1e-13 * np.abs(expected).max()
    )


@pytest.mark.parametrize("name", CASES)
def test_heun_run_matches_the_stored_rhs(stored, name):
    arguments, state = _case(name)
    solution = dispersion_model(*arguments).integrate(
        state, t0=0.0, t1=END_TIME, dt=STEP, solver=diffrax.Heun()
    )
    expected = stored[f"{name}_final"]
    # 100 steps of that round-off
    np.testing.assert_allclose(
        solution.ys[-1], expected, rtol=0, atol=1e-11 * np.abs(expected).max()
    )


def test_the_deprecated_rhs_is_the_model(stored):
    arguments, state = _case("dirichlet")
    with pytest.warns(DeprecationWarning, match="dispersion_model"):
        rhs = EulerianDispersionRHS(*arguments)
    expected = stored["dirichlet_tendency_37"]
    np.testing.assert_allclose(
        rhs(jnp.asarray(37.0), state),
        expected,
        rtol=0,
        atol=1e-13 * np.abs(expected).max(),
    )


def test_every_term_leaves_the_ghost_ring_alone():
    arguments, state = _case("dirichlet")
    for term in dispersion_model(*arguments).terms.terms:
        tendency = np.array(term(jnp.asarray(37.0), state))
        assert np.abs(tendency).max() > 0.0
        tendency[1:-1, 1:-1, 1:-1] = 0.0
        assert not tendency.any()


@pytest.mark.slow
def test_mass_gradient_through_the_solver():
    """d(mass)/d(source scale) by reverse mode agrees with a central difference."""
    (grid, wind, eddy, source, *rest), state = _case("dirichlet")

    def mass(scale):
        scaled = eqx.tree_at(
            lambda s: s.forcing.coeffs, source, scale * source.forcing.coeffs
        )
        model = dispersion_model(grid, wind, eddy, scaled, *rest)
        solution = model.integrate(
            state, t0=0.0, t1=40.0, dt=STEP, solver=diffrax.Heun()
        )
        return grid.dx * grid.dy * grid.dz * solution.ys[-1].sum()

    step = 1e-3
    difference = (mass(1.0 + step) - mass(1.0 - step)) / (2.0 * step)
    # the limiter's kinks leave the difference O(step) from the derivative
    np.testing.assert_allclose(jax.grad(mass)(1.0), difference, rtol=1e-3)


def test_implicit_diffusion_splits_the_model():
    """Tagging diffusion implicit gives an IMEX pair that sums to the model."""
    (grid, wind, eddy, source, horizontal, vertical, scheme), state = _case("default")
    model = sx.TermModel(
        terms=Advect(grid, wind, horizontal, vertical, scheme)
        + sx.implicit(Diffuse(grid, eddy, horizontal, vertical))
        + source
    )
    split = model.build_terms()
    assert isinstance(split, diffrax.MultiTerm)
    time = jnp.asarray(37.0)
    explicit, implicit = (term.vf(time, state, None) for term in split.terms)
    np.testing.assert_allclose(
        implicit, Diffuse(grid, eddy, horizontal, vertical)(time, state), rtol=1e-12
    )
    whole = model.vector_field(time, state)
    np.testing.assert_allclose(
        explicit + implicit, whole, rtol=0, atol=1e-13 * np.abs(whole).max()
    )


@pytest.mark.parametrize("bottom, closed", [("neumann", True), ("outflow", False)])
def test_rising_wind_brings_no_tracer_through_the_ground(bottom, closed):
    # u = -a x, w = a z keeps even air even: what blows in from the sides rises,
    # and nothing comes through the ground at z = 0
    rate = 0.01
    grid = make_grid((-80.0, 80.0, 8), (0.0, 80.0, 4), (0.0, 80.0, 8))
    wind = wind_field_from_callable(
        grid, lambda t, x, y, z: (-rate * x, 0 * x, rate * z)
    )
    conditions = build_default_concentration_bc(
        bc_x=("outflow", "outflow"), bc_z=(bottom, "outflow")
    )
    for scheme in ("upwind1", "weno5"):
        advect = Advect(grid, wind, *conditions, scheme=scheme)
        tendency = advect(0.0, jnp.ones(grid.shape))[1:-1, 1:-1, 1:-1]
        ground = np.asarray(tendency[0, :, 1:-1])
        # an open bottom lets w = a dz / 2 of the lowest centre in
        expected = 0.0 if closed else rate / 2
        np.testing.assert_allclose(ground, expected, atol=1e-7)
