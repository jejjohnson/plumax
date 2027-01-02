"""Tests for les_fvm.source — Gaussian point-source and surface-flux terms."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from sesmax_core.forcing import ConstantForcing
from sesmax_param import control_filter

from plumax.les_fvm._src.source import with_emission_series
from plumax.les_fvm.grid import make_grid
from plumax.les_fvm.source import (
    make_gaussian_source,
    make_surface_flux_source,
)


def _build_grid():
    return make_grid(
        domain_x=(0.0, 400.0, 16),
        domain_y=(0.0, 200.0, 8),
        domain_z=(0.0, 80.0, 8),
    )


@pytest.mark.slow
def test_constant_source_integrates_to_emission_rate():
    g = _build_grid()
    q = 0.07
    source = make_gaussian_source(
        plume_grid=g,
        emission_rate=q,
        source_location=(50.0, 100.0, 20.0),
    )
    # Integrate the source tendency ∫ S dV.  Only interior cells carry mass,
    # so we sum the interior slice and multiply by the cell volume.
    s = source(jnp.asarray(0.0), jnp.zeros(g.shape))
    interior = s[1:-1, 1:-1, 1:-1]
    total = float(interior.sum()) * (g.dx * g.dy * g.dz)
    # The Gaussian density is normalised to integrate to 1, so the result
    # must be exactly ``q`` up to floating-point noise.
    np.testing.assert_allclose(total, q, rtol=1e-5)


def _density(grid, location, **kwargs):
    source = make_gaussian_source(grid, 1.0, location, **kwargs)
    tendency = source(0.0, jnp.zeros(grid.shape))[1:-1, 1:-1, 1:-1]
    return np.asarray(tendency) * grid.dx * grid.dy * grid.dz


def test_default_source_keeps_a_ground_release_on_the_ground():
    # cells of 100 x 100 x 10 m: a radius of 2 max(dx, dy, dz) spread a ground
    # release over the whole depth
    grid = make_grid((0.0, 800.0, 8), (0.0, 800.0, 8), (0.0, 200.0, 20))
    share = _density(grid, (350.0, 350.0, 5.0))
    assert share[0].sum() > 0.85
    assert share[:2, 2:5, 2:5].sum() > 0.99
    # a wider one is the caller's choice
    assert _density(grid, (350.0, 350.0, 5.0), source_radius=200.0)[0].sum() < 0.1


@pytest.mark.parametrize("offset", [0.0, 0.3, 0.5])
def test_default_source_has_its_mean_at_the_release(offset):
    # flat cells of 1000 x 1000 x 10 m, and a release between the centres
    grid = make_grid((0.0, 8000.0, 8), (0.0, 8000.0, 8), (0.0, 80.0, 8))
    release = (3500.0 + 1000.0 * offset, 3500.0, 35.0 + 10.0 * offset)
    share = _density(grid, release)
    np.testing.assert_allclose(share.sum(), 1.0, rtol=1e-5)
    mean_x = (share.sum((0, 1)) * np.asarray(grid.x)).sum()
    mean_z = (share.sum((1, 2)) * np.asarray(grid.z)).sum()
    assert abs(mean_x - release[0]) < 0.05 * grid.dx
    assert abs(mean_z - release[2]) < 0.05 * grid.dz


def test_time_varying_emission_reflects_rate_function():
    g = _build_grid()
    # q(t) = 0.01 * t → linearly ramping emission.
    rate = lambda t: 0.01 * t
    source = make_gaussian_source(
        plume_grid=g,
        emission_rate=rate,
        source_location=(100.0, 100.0, 20.0),
    )
    for t_query in (0.0, 5.0, 10.0):
        s = source(jnp.asarray(t_query, dtype=jnp.float32), jnp.zeros(g.shape))
        interior = s[1:-1, 1:-1, 1:-1]
        total = float(interior.sum()) * (g.dx * g.dy * g.dz)
        np.testing.assert_allclose(total, rate(t_query), rtol=1e-5)


def test_zero_rate_accepted_and_yields_zero_source():
    g = _build_grid()
    source = make_gaussian_source(
        plume_grid=g,
        emission_rate=0.0,
        source_location=(100.0, 100.0, 20.0),
    )
    s = source(jnp.asarray(0.0), jnp.zeros(g.shape))
    np.testing.assert_allclose(np.asarray(s), 0.0, atol=1e-10)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        pytest.param(
            {"emission_rate": -0.1, "source_location": (100.0, 100.0, 20.0)},
            r"`emission_rate` must be",
            id="constant_negative_rate",
        ),
        pytest.param(
            {"emission_rate": 0.1, "source_location": (-10.0, 100.0, 20.0)},
            r"outside the interior domain",
            id="source_outside_domain",
        ),
        pytest.param(
            {
                "emission_rate": 0.1,
                "source_location": (100.0, 100.0, 20.0),
                "source_radius": -1.0,
            },
            r"'source_radius' must be > 0",
            id="negative_radius",
        ),
    ],
)
def test_make_gaussian_source_rejects_invalid_inputs(kwargs, match):
    g = _build_grid()
    with pytest.raises(ValueError, match=match):
        make_gaussian_source(plume_grid=g, **kwargs)


def test_surface_flux_tendency_closes_the_mass_budget():
    # Σ ∂C/∂t Δx Δy Δz = Σ q Δx Δy, in the lowest layer only
    grid = make_grid((0.0, 100.0, 5), (0.0, 80.0, 4), (0.0, 40.0, 4))
    flux = jnp.arange(1.0, 21.0).reshape(4, 5)
    source = make_surface_flux_source(grid, lambda t: flux)
    tendency = source(jnp.asarray(0.0), jnp.zeros(grid.shape))
    assert tendency.shape == grid.shape
    assert float(jnp.abs(tendency[2:]).max()) == 0.0
    injected = jnp.sum(tendency) * grid.dx * grid.dy * grid.dz
    expected = jnp.sum(flux) * grid.dx * grid.dy
    assert float(jnp.abs(injected - expected)) < 1e-10 * float(expected)


def test_emission_series_is_the_linear_interpolant_and_the_control():
    """q(t) is linear between the knots, held past them, and what an optimiser moves."""
    grid = _build_grid()
    source = make_gaussian_source(grid, 1.0, (100.0, 100.0, 20.0))
    knots = jnp.array([0.0, 10.0, 40.0])
    rates = jnp.array([0.2, 1.0, 0.4])
    series = with_emission_series(source, rates, knots)
    zeros = jnp.zeros(grid.shape)
    unit = source(jnp.asarray(0.0), zeros)
    for time in (-5.0, 0.0, 4.0, 10.0, 25.0, 60.0):
        np.testing.assert_allclose(
            series(jnp.asarray(time), zeros),
            np.interp(time, knots, rates) * unit,
            rtol=1e-6,
        )
    selected = eqx.filter(series.forcing, control_filter(series.forcing))
    (coefficients,) = jax.tree.leaves(selected)
    np.testing.assert_array_equal(coefficients[:, 0], rates)


def test_surface_flux_takes_an_array_a_function_or_a_forcing():
    grid = _build_grid()
    flux = jnp.ones(grid.interior_shape[1:])
    zeros = jnp.zeros(grid.shape)
    time = jnp.asarray(3.0)
    expected = make_surface_flux_source(grid, flux)(time, zeros)
    for other in (lambda t: flux, ConstantForcing(flux)):
        tendency = make_surface_flux_source(grid, other)(time, zeros)
        np.testing.assert_array_equal(tendency, expected)
