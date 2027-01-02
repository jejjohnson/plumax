"""Integration tests for the high-level ``simulate_eulerian_dispersion`` runner."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from plumax.gauss_puff.wind import WindSchedule
from plumax.les_fvm import (
    pg_eddy_diffusivity,
    simulate_eulerian_dispersion,
    uniform_wind_field,
)
from plumax.les_fvm.grid import make_grid


def _common_kwargs(**overrides):
    base = dict(
        domain_x=(0.0, 400.0, 16),
        domain_y=(0.0, 200.0, 8),
        domain_z=(0.0, 80.0, 8),
        t_start=0.0,
        t_end=20.0,
        save_interval=10.0,
        emission_rate=0.1,
        source_location=(50.0, 100.0, 20.0),
        uniform_wind=(5.0, 0.0, 0.0),
        eddy_diffusivity="pg",
        stability_class="C",
        solver="tsit5",
        dt0=0.5,
    )
    base.update(overrides)
    return base


@pytest.mark.slow
def test_simulate_returns_xarray_dataset_with_expected_vars():
    ds = simulate_eulerian_dispersion(**_common_kwargs())
    assert isinstance(ds, xr.Dataset)
    assert "concentration" in ds.data_vars
    assert "column_concentration" in ds.data_vars
    # Coords match the requested domain.
    assert ds.sizes == {"time": 3, "z": 8, "y": 8, "x": 16}


@pytest.mark.slow
def test_simulate_zero_emission_yields_zero_concentration():
    ds = simulate_eulerian_dispersion(**_common_kwargs(emission_rate=0.0))
    np.testing.assert_allclose(ds["concentration"].values, 0.0, atol=1e-10)


@pytest.mark.slow
def test_simulate_positive_emission_produces_downwind_plume():
    ds = simulate_eulerian_dispersion(**_common_kwargs())
    c = ds["concentration"].values  # (time, z, y, x)
    # At the last save, there must be non-trivial concentration somewhere
    # downwind of the source (x > 50.0).
    last = c[-1]
    x_coord = ds["x"].values
    downwind_mask = x_coord > 60.0
    max_downwind = last[..., downwind_mask].max()
    assert max_downwind > 0.0


@pytest.mark.slow
def test_simulate_mass_grows_with_time_under_constant_emission():
    # Total mass under a constant emission rate ``q`` should grow roughly as
    # ``q * t`` minus outflow.  With an open downstream BC and a weak
    # transient, the monotonicity in ``t`` is what we really care about here.
    ds = simulate_eulerian_dispersion(**_common_kwargs(t_end=30.0, save_interval=5.0))
    mass = (
        ds["concentration"].sum(dim=("x", "y", "z"))
        * (400.0 / 16)
        * (200.0 / 8)
        * (80.0 / 8)
    ).values
    # Mass is non-decreasing across the early saves (before much outflow).
    assert np.all(np.diff(mass[:4]) >= -1e-6)


def test_simulate_rejects_missing_wind_spec():
    with pytest.raises(ValueError, match=r"exactly one of"):
        simulate_eulerian_dispersion(
            domain_x=(0.0, 100.0, 8),
            domain_y=(0.0, 100.0, 8),
            domain_z=(0.0, 40.0, 4),
            t_start=0.0,
            t_end=5.0,
            save_interval=1.0,
            emission_rate=0.01,
            source_location=(20.0, 50.0, 10.0),
            eddy_diffusivity=1.0,
            # (No wind supplied.)
        )


def test_simulate_rejects_multiple_wind_specs():
    schedule = WindSchedule.from_speed_direction(
        times=jnp.linspace(0.0, 5.0, 3),
        wind_speed=jnp.full(3, 5.0),
        wind_direction=jnp.full(3, 270.0),
    )
    with pytest.raises(ValueError, match=r"exactly one of"):
        simulate_eulerian_dispersion(
            domain_x=(0.0, 100.0, 8),
            domain_y=(0.0, 100.0, 8),
            domain_z=(0.0, 40.0, 4),
            t_start=0.0,
            t_end=5.0,
            save_interval=1.0,
            emission_rate=0.01,
            source_location=(20.0, 50.0, 10.0),
            eddy_diffusivity=1.0,
            uniform_wind=(5.0, 0.0, 0.0),
            wind_schedule=schedule,
        )


def test_simulate_pg_diffusivity_requires_nonzero_wind():
    # 'pg' + uniform_wind=(0,0,0) → no meaningful K-theory calibration.
    with pytest.raises(ValueError, match=r"non-zero mean wind"):
        simulate_eulerian_dispersion(
            domain_x=(0.0, 100.0, 8),
            domain_y=(0.0, 100.0, 8),
            domain_z=(0.0, 40.0, 4),
            t_start=0.0,
            t_end=5.0,
            save_interval=1.0,
            emission_rate=0.01,
            source_location=(20.0, 50.0, 10.0),
            uniform_wind=(0.0, 0.0, 0.0),
            eddy_diffusivity="pg",
            stability_class="C",
        )


@pytest.mark.slow
def test_simulate_pg_accepts_calm_start_then_windy_schedule():
    # Regression test for PR #16: the PG calibration used to take the
    # first schedule knot only, which rejected a calm-start-then-windy
    # schedule.  The time-mean speed across all knots must be used
    # instead, so this schedule now runs successfully.
    n = 7
    times = jnp.linspace(0.0, 60.0, n)
    speed = jnp.concatenate(
        [jnp.zeros(2), jnp.linspace(2.0, 7.0, n - 2)]  # calm then ramp
    )
    schedule = WindSchedule.from_speed_direction(
        times=times,
        wind_speed=speed,
        wind_direction=jnp.full(n, 270.0),
    )
    ds = simulate_eulerian_dispersion(
        domain_x=(0.0, 400.0, 16),
        domain_y=(0.0, 200.0, 8),
        domain_z=(0.0, 80.0, 8),
        t_start=0.0,
        t_end=30.0,
        save_interval=15.0,
        emission_rate=0.05,
        source_location=(50.0, 100.0, 20.0),
        wind_schedule=schedule,
        eddy_diffusivity="pg",
        stability_class="C",
        solver="tsit5",
        dt0=0.5,
    )
    assert float(ds["concentration"].max()) >= 0.0  # no NaNs + valid dataset


@pytest.mark.slow
def test_simulate_save_interval_not_dividing_window_does_not_overshoot():
    # Regression test for PR #16 (second round): save_interval=6 and
    # window 0..10 used to build save_times=[0, 6, 12], and 12 > t_end
    # was rejected by diffrax.SaveAt.  The clipped / endpoint-snapped
    # build must keep every save time inside [t_start, t_end].
    ds = simulate_eulerian_dispersion(
        domain_x=(0.0, 200.0, 8),
        domain_y=(0.0, 100.0, 4),
        domain_z=(0.0, 40.0, 4),
        t_start=0.0,
        t_end=10.0,
        save_interval=6.0,
        emission_rate=0.01,
        source_location=(20.0, 50.0, 10.0),
        uniform_wind=(5.0, 0.0, 0.0),
        eddy_diffusivity=1.0,
        solver="tsit5",
        dt0=0.5,
    )
    times = ds["time"].values
    assert times[0] == 0.0
    assert times[-1] <= 10.0 + 1e-6
    # Also verify we still got at least two save points (start and end).
    assert times.size >= 2


@pytest.mark.slow
def test_simulate_pg_calibration_uses_simulation_window_only():
    # Regression test for PR #16 (second round): the PG calibration mean
    # speed must depend only on the simulated window, not on schedule knot
    # density nor on knots outside [t_start, t_end].  Two schedules that
    # agree over the run window but differ outside it must produce the
    # same concentration field.
    times_short = jnp.asarray([0.0, 5.0, 10.0])
    speed_short = jnp.asarray([5.0, 5.0, 5.0])
    direction = jnp.asarray([270.0, 270.0, 270.0])
    schedule_short = WindSchedule.from_speed_direction(
        times=times_short, wind_speed=speed_short, wind_direction=direction
    )

    # A longer schedule that agrees with `schedule_short` on [0, 10] but
    # has a wild calm period before and after — the calibration *must*
    # ignore those out-of-window knots.
    times_long = jnp.asarray([-20.0, -10.0, 0.0, 5.0, 10.0, 20.0, 30.0])
    speed_long = jnp.asarray([0.0, 0.0, 5.0, 5.0, 5.0, 0.0, 0.0])
    direction_long = jnp.full(7, 270.0)
    schedule_long = WindSchedule.from_speed_direction(
        times=times_long, wind_speed=speed_long, wind_direction=direction_long
    )

    common_kwargs = dict(
        domain_x=(0.0, 400.0, 16),
        domain_y=(0.0, 200.0, 8),
        domain_z=(0.0, 80.0, 8),
        t_start=0.0,
        t_end=10.0,
        save_interval=5.0,
        emission_rate=0.05,
        source_location=(50.0, 100.0, 20.0),
        eddy_diffusivity="pg",
        stability_class="C",
        solver="tsit5",
        dt0=0.5,
    )
    ds_short = simulate_eulerian_dispersion(
        **common_kwargs, wind_schedule=schedule_short
    )
    ds_long = simulate_eulerian_dispersion(**common_kwargs, wind_schedule=schedule_long)
    np.testing.assert_allclose(
        ds_short["concentration"].values,
        ds_long["concentration"].values,
        rtol=1e-4,
        atol=1e-10,
    )


def test_simulate_pg_rejects_all_zero_schedule():
    # The guard must still fire when the entire schedule is calm — no
    # physically meaningful PG calibration exists in that case.
    n = 5
    times = jnp.linspace(0.0, 20.0, n)
    schedule = WindSchedule.from_speed_direction(
        times=times,
        wind_speed=jnp.zeros(n),
        wind_direction=jnp.full(n, 270.0),
    )
    with pytest.raises(ValueError, match=r"non-zero mean wind"):
        simulate_eulerian_dispersion(
            domain_x=(0.0, 100.0, 8),
            domain_y=(0.0, 100.0, 8),
            domain_z=(0.0, 40.0, 4),
            t_start=0.0,
            t_end=5.0,
            save_interval=1.0,
            emission_rate=0.01,
            source_location=(20.0, 50.0, 10.0),
            wind_schedule=schedule,
            eddy_diffusivity="pg",
            stability_class="C",
        )


@pytest.mark.slow
def test_simulate_accepts_explicit_wind_field():
    # Passing a pre-built PrescribedWindField should skip both the uniform
    # and schedule branches and work identically to uniform_wind=(5, 0, 0).
    g = make_grid(
        domain_x=(0.0, 400.0, 16),
        domain_y=(0.0, 200.0, 8),
        domain_z=(0.0, 80.0, 8),
    )
    wf = uniform_wind_field(g, u=5.0, v=0.0, w=0.0)
    eddy = pg_eddy_diffusivity(stability_class="C", wind_speed=5.0)
    ds = simulate_eulerian_dispersion(
        domain_x=(0.0, 400.0, 16),
        domain_y=(0.0, 200.0, 8),
        domain_z=(0.0, 80.0, 8),
        t_start=0.0,
        t_end=10.0,
        save_interval=5.0,
        emission_rate=0.1,
        source_location=(50.0, 100.0, 20.0),
        wind_field=wf,
        eddy_diffusivity=eddy,
        solver="tsit5",
        dt0=0.5,
    )
    assert float(ds["concentration"].max()) > 0.0


def test_stable_step_bound_formula():
    # Regression for #29: pin the advective-CFL / explicit-diffusion formula.
    from plumax.les_fvm import stable_step_bound

    # Pure advection: dt = 1 / (|u|/dx) = 1 / (2/10) = 5.
    adv = stable_step_bound(
        dx=10.0, dy=10.0, dz=10.0, max_u=2.0, max_v=0.0, max_w=0.0, k_h=0.0, k_z=0.0
    )
    np.testing.assert_allclose(adv, 5.0)
    # Pure diffusion: dt = 1 / (2·(k_h/dx² + k_h/dy² + k_z/dz²)).
    diff = stable_step_bound(
        dx=10.0, dy=10.0, dz=10.0, max_u=0.0, max_v=0.0, max_w=0.0, k_h=1.0, k_z=1.0
    )
    np.testing.assert_allclose(diff, 1.0 / (2.0 * (0.01 + 0.01 + 0.01)))
    # Combined: the advective and diffusive rates *add* (same explicit step),
    # so the bound is 1/(adv_rate + diff_rate) = 1/(0.2 + 0.06), strictly
    # tighter than the looser min() of the two individual bounds.
    combined = stable_step_bound(
        dx=10.0, dy=10.0, dz=10.0, max_u=2.0, max_v=0.0, max_w=0.0, k_h=1.0, k_z=1.0
    )
    np.testing.assert_allclose(combined, 1.0 / (0.2 + 0.06))
    assert combined < min(5.0, 1.0 / 0.06)
    # Motionless and diffusion-free → no constraint.
    assert stable_step_bound(
        dx=1.0, dy=1.0, dz=1.0, max_u=0.0, max_v=0.0, max_w=0.0, k_h=0.0, k_z=0.0
    ) == float("inf")


def test_stable_step_bound_ignores_the_sign_of_a_speed():
    from plumax.les_fvm import stable_step_bound

    common = dict(dx=1.0, dy=1.0, dz=1.0, max_v=0.0, max_w=0.0, k_h=0.1, k_z=0.0)
    # 1 / (3/1 + 2·(0.1 + 0.1)) for either sign of u
    expected = 1.0 / (3.0 + 0.4)
    np.testing.assert_allclose(stable_step_bound(max_u=-3.0, **common), expected)
    np.testing.assert_allclose(stable_step_bound(max_u=3.0, **common), expected)


@pytest.mark.parametrize(
    "bad",
    [{"dx": -1.0}, {"k_h": float("nan")}, {"k_z": -0.5}, {"max_u": float("inf")}],
    ids=["negative spacing", "NaN diffusivity", "negative diffusivity", "inf speed"],
)
def test_stable_step_bound_refuses_what_has_no_bound(bad):
    from plumax.les_fvm import stable_step_bound

    kwargs = dict(dx=1.0, dy=1.0, dz=1.0, max_u=3.0, max_v=0.0, max_w=0.0)
    kwargs |= dict(k_h=0.1, k_z=0.0) | bad
    with pytest.raises(ValueError):
        stable_step_bound(**kwargs)


@pytest.mark.slow
def test_fixed_step_solver_runs_within_stability_bound():
    # A bound-compliant dt0 on a fixed-step solver integrates normally.
    ds = simulate_eulerian_dispersion(**_common_kwargs(solver="heun", dt0=0.5))
    assert isinstance(ds, xr.Dataset)
    assert float(ds["concentration"].max()) > 0.0


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["tsit5", "dopri5"])
def test_adaptive_solver_is_linear_in_the_emission_rate(solver):
    # atol is in kg/m³: a plume below it has no error to control, and only the
    # cap on the step keeps the solve stable
    def concentration(rate: float):
        ds = simulate_eulerian_dispersion(
            **_common_kwargs(
                solver=solver,
                emission_rate=rate,
                t_end=100.0,
                save_interval=50.0,
                source_radius=50.0,
            )
        )
        return ds["concentration"].values / rate

    strong, weak = concentration(0.1), concentration(1e-5)
    peak = strong.max()
    np.testing.assert_allclose(weak, strong, rtol=0.0, atol=1e-3 * peak)
    assert strong.min() > -1e-6 * peak
    assert weak.min() > -1e-6 * peak


@pytest.mark.slow
def test_adaptive_solver_skips_stability_guard():
    # The guard only applies to fixed-step solvers; an adaptive solver with a
    # large dt0 (used only as the initial step) is not rejected.
    ds = simulate_eulerian_dispersion(**_common_kwargs(solver="tsit5", dt0=1000.0))
    assert isinstance(ds, xr.Dataset)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        # Initial tracer shape must match the interior grid shape (no ghost ring).
        pytest.param(
            {"initial_concentration": jnp.zeros((4, 4, 4))},
            r"does not match interior shape",
            id="mismatched_initial_concentration",
        ),
        # Regression for #29: a fixed-step solver with dt0 far above the CFL limit
        # must raise before integration, not blow up mid-solve.
        pytest.param(
            {"solver": "heun", "dt0": 1000.0},
            "stable step",
            id="fixed_step_solver_unstable_dt0",
        ),
        # Anti-diffusion (negative K) is unconditionally unstable; taking |K| would
        # let the guard approve a step the real tendency then blows up on, so the
        # guard must reject a negative diffusivity outright.
        pytest.param(
            {"solver": "heun", "dt0": 0.1, "eddy_diffusivity": (-1.0, 1.0)},
            "non-negative",
            id="stability_guard_negative_diffusivity",
        ),
        # A caller-supplied conservative peak overrides the sampled estimate: a huge
        # max_wind_speed tightens the advective CFL bound and rejects dt0 even
        # though the actual (uniform 5 m/s) wind would be fine.
        pytest.param(
            {"solver": "heun", "dt0": 0.5, "max_wind_speed": 1.0e6},
            "stable step",
            id="stability_guard_max_wind_speed_override",
        ),
        # Anti-diffusion is invalid regardless of solver; validation is unconditional
        # (not gated behind the fixed-step guard), so an adaptive run also rejects it.
        pytest.param(
            {"solver": "tsit5", "eddy_diffusivity": (-1.0, 1.0)},
            "non-negative",
            id="negative_diffusivity_adaptive_solver",
        ),
        # A NaN K makes every dt0 > bound comparison false, silently disabling the
        # guard — so a non-finite diffusivity must be rejected outright.
        pytest.param(
            {"solver": "heun", "dt0": 0.5, "eddy_diffusivity": (float("nan"), 1.0)},
            "finite",
            id="nonfinite_diffusivity",
        ),
        # A negative or non-finite override would zero/NaN the bound and disable the
        # guard; it must be rejected at the entry point (before any solve).
        pytest.param(
            {"max_wind_speed": -1.0},
            "max_wind_speed",
            id="invalid_max_wind_speed_negative",
        ),
        pytest.param(
            {"max_wind_speed": float("nan")},
            "max_wind_speed",
            id="invalid_max_wind_speed_nan",
        ),
        pytest.param(
            {"max_wind_speed": float("inf")},
            "max_wind_speed",
            id="invalid_max_wind_speed_inf",
        ),
        # A NaN uniform-wind component would make the CFL bound NaN; reject it at
        # wind-field construction, regardless of solver.
        pytest.param(
            {"uniform_wind": (float("nan"), 0.0, 0.0)},
            "finite",
            id="nonfinite_uniform_wind",
        ),
    ],
)
def test_simulate_rejects_invalid_config_before_integrating(overrides, match):
    with pytest.raises(ValueError, match=match):
        simulate_eulerian_dispersion(**_common_kwargs(**overrides))


@pytest.mark.parametrize(
    "extra_kwargs",
    [
        # A NaN wind component reads as calm through max(prev, nan), so the guard
        # would approve a step the RHS then corrupts; the sampler must reject it.
        pytest.param({}, id="stability_guard"),
        # The override supplies the maxima but must not bypass finiteness: the field
        # is still sampled, so a NaN callable wind is rejected even with an override.
        pytest.param({"max_wind_speed": 10.0}, id="max_wind_speed_override"),
    ],
)
def test_stability_guard_rejects_nonfinite_wind(extra_kwargs):
    from plumax.les_fvm.wind import wind_field_from_callable

    g = make_grid((0.0, 400.0, 16), (0.0, 200.0, 8), (0.0, 80.0, 8))

    def nan_wind(t, X, Y, Z):
        del t, Y, Z
        return jnp.full_like(X, jnp.nan), jnp.zeros_like(X), jnp.zeros_like(X)

    wf = wind_field_from_callable(g, nan_wind)
    with pytest.raises(ValueError, match="non-finite"):
        simulate_eulerian_dispersion(
            domain_x=(0.0, 400.0, 16),
            domain_y=(0.0, 200.0, 8),
            domain_z=(0.0, 80.0, 8),
            t_start=0.0,
            t_end=20.0,
            save_interval=10.0,
            emission_rate=0.1,
            source_location=(50.0, 100.0, 20.0),
            wind_field=wf,
            eddy_diffusivity=(1.0, 1.0),
            solver="heun",
            dt0=0.5,
            **extra_kwargs,
        )


def test_stability_guard_includes_schedule_knots():
    # A narrow high-speed knot at t=0.9 sits between the guard's dense samples
    # and is bracketed by calm knots at 0.8 and 1.0, so the uniform grid alone
    # would miss it. Including the in-window schedule knots must catch the spike
    # and reject the step.
    schedule = WindSchedule.from_speed_direction(
        times=jnp.asarray([0.0, 0.8, 0.9, 1.0, 20.0]),
        wind_speed=jnp.asarray([0.01, 0.01, 1.0e4, 0.01, 0.01]),
        wind_direction=jnp.full(5, 270.0),
    )
    with pytest.raises(ValueError, match="stable step"):
        simulate_eulerian_dispersion(
            domain_x=(0.0, 400.0, 16),
            domain_y=(0.0, 200.0, 8),
            domain_z=(0.0, 80.0, 8),
            t_start=0.0,
            t_end=20.0,
            save_interval=10.0,
            emission_rate=0.1,
            source_location=(50.0, 100.0, 20.0),
            wind_schedule=schedule,
            eddy_diffusivity=(1.0, 1.0),
            solver="heun",
            dt0=0.5,
        )


@pytest.mark.slow
def test_simulate_with_time_varying_wind_schedule():
    schedule = WindSchedule.from_speed_direction(
        times=jnp.linspace(0.0, 30.0, 7),
        wind_speed=jnp.linspace(3.0, 7.0, 7),
        wind_direction=jnp.full(7, 270.0),
    )
    ds = simulate_eulerian_dispersion(
        domain_x=(0.0, 400.0, 16),
        domain_y=(0.0, 200.0, 8),
        domain_z=(0.0, 80.0, 8),
        t_start=0.0,
        t_end=20.0,
        save_interval=10.0,
        emission_rate=0.05,
        source_location=(50.0, 100.0, 20.0),
        wind_schedule=schedule,
        eddy_diffusivity="pg",
        stability_class="C",
        solver="tsit5",
        dt0=0.5,
    )
    assert float(ds["concentration"].max()) > 0.0
