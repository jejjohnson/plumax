"""Gauss–Newton (#93) and PSAS (#246) 4D-Var on vardax's CG analyses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import pytest

from plumax.lagrangian.inversion import matern32_covariance
from plumax.les_fvm import (
    BackgroundControl,
    SpatialControl,
    build_forward,
    build_problem,
    posterior_covariance,
    solve_4dvar,
)
from plumax.les_fvm._src.gauss_newton import IncrementalGaussNewton
from tests._type_check import raises_checked


pytest.importorskip("vardax")


def _relative(estimate: jax.Array, reference: jax.Array) -> float:
    return float(jnp.linalg.norm(estimate - reference) / jnp.linalg.norm(reference))


def _time_series_problem(n_t: int = 3):
    save_times = jnp.linspace(0.0, 30.0, n_t)
    forward = build_forward(
        domain_x=(0.0, 120.0, 6),
        domain_y=(0.0, 80.0, 4),
        domain_z=(0.0, 80.0, 4),
        save_times=save_times,
        source_location=(40.0, 40.0, 20.0),
        uniform_wind=(4.0, 0.0, 0.0),
        eddy_diffusivity=1.0,
        advection_scheme="upwind1",
    )
    observations = forward.predict(jnp.linspace(0.3, 0.9, n_t))
    return build_problem(
        forward=forward,
        observations=observations,
        prior_mean=jnp.full(n_t, 0.5),
        prior_covariance=matern32_covariance(
            save_times, variance=0.25, length_scale=20.0
        ),
        obs_variance=(1e-2 * float(observations.max())) ** 2,
    )


def _dense_solution(problem) -> tuple[jax.Array, jax.Array]:
    """MAP and covariance of the flat control, from the dense Jacobian."""
    predict = problem.forward.predict
    mean = problem.prior_mean
    covariance = problem.prior_chol @ problem.prior_chol.T
    obs_variance = problem.obs_variance.ravel()

    def flat(control: jax.Array) -> jax.Array:
        return predict(control).ravel()

    jacobian = jax.jacrev(flat)(mean)
    # μ + B Jᵀ (J B Jᵀ + R)⁻¹ (y − 𝒢(μ))
    obs_covariance = jacobian @ covariance @ jacobian.T + jnp.diag(obs_variance)
    gain = jnp.linalg.solve(obs_covariance, jacobian @ covariance).T
    dense_map = mean + gain @ (problem.observations.values.ravel() - flat(mean))
    return dense_map, covariance - gain @ jacobian @ covariance


@pytest.fixture(scope="module")
def linear_problem():
    return _time_series_problem()


@pytest.fixture(scope="module")
def linear_lbfgs(linear_problem):
    return solve_4dvar(linear_problem, rtol=1e-10, atol=1e-12, max_steps=500)


@pytest.fixture(scope="module")
def linear_newton(linear_problem):
    # one outer iteration with a converged CG solve is the MAP of an affine forward
    return solve_4dvar(
        linear_problem,
        method="gauss_newton",
        rtol=1e-10,
        atol=1e-12,
        outer_iters=1,
        compute_posterior=True,
    )


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_gauss_newton_uses_no_deprecated_vardax_setting(linear_problem):
    # vardax removes IncrementalConfig's n_outer, n_inner and CG tolerances in its
    # next release; the budget goes to IncrementalFourDVar as argminax's solver
    method = IncrementalGaussNewton(
        outer_iters=3, inner_iters=7, rtol=1e-10, atol=1e-12
    )
    model, _ = method.analysis(linear_problem)
    assert model.n_outer == 3
    cg = model.solver.descent.linear_solver.inner.inner_solver
    assert (cg.max_steps, cg.rtol, cg.atol) == (7, 1e-10, 1e-12)


@pytest.mark.slow
def test_methods_agree_linear(linear_problem, linear_lbfgs, linear_newton):
    # the forward is affine, so the linearised cost is the cost itself: one outer
    # iteration of Gauss–Newton must reach the dense linear Gaussian MAP
    problem = linear_problem
    lbfgs = linear_lbfgs
    dense_map, dense_covariance = _dense_solution(problem)
    newton = linear_newton
    assert _relative(newton.source, lbfgs.source) < 1e-6
    assert _relative(newton.source, dense_map) < 1e-6
    assert newton.n_steps == 1
    assert newton.converged
    # the result carries the same whitened control and cost as the direct formulas
    np.testing.assert_allclose(
        problem.source_from_whitened(newton.whitened), newton.source, rtol=1e-12
    )
    np.testing.assert_allclose(
        newton.cost, float(problem.cost(newton.whitened)), rtol=1e-12
    )
    assert newton.posterior is not None
    np.testing.assert_allclose(
        newton.posterior.source_covariance, dense_covariance, rtol=1e-6, atol=1e-12
    )


@pytest.mark.slow
def test_whitened_covariance_matches_dense_inverse(linear_problem, linear_lbfgs):
    # P_χ is read from argminax's Laplace, not backed out of P_S, so it must
    # equal L⁻¹ P_S L⁻ᵀ of the dense linear-Gaussian posterior
    problem = linear_problem
    _, dense_covariance = _dense_solution(problem)
    chol = problem.prior_chol
    half = jax.scipy.linalg.solve_triangular(chol, dense_covariance, lower=True)
    dense_whitened = jax.scipy.linalg.solve_triangular(chol, half.T, lower=True)
    posterior = posterior_covariance(problem, linear_lbfgs.whitened)
    np.testing.assert_allclose(
        posterior.whitened_covariance, dense_whitened, rtol=1e-6, atol=1e-12
    )


@pytest.mark.slow
def test_gauss_newton_relinearising_stays_at_the_map(linear_problem, linear_lbfgs):
    # the second outer iteration re-linearises at the first's MAP and must stay there;
    # test_gauss_newton_outer_iters repeats this on the larger twin problem, nightly
    newton = solve_4dvar(
        linear_problem, method="gauss_newton", rtol=1e-10, atol=1e-12, outer_iters=2
    )
    assert newton.n_steps == 2
    assert _relative(newton.source, linear_lbfgs.source) < 1e-6


@pytest.mark.validation
def test_gauss_newton_outer_iters():
    # the twin problem of tests/les_fvm: same MAP as L-BFGS within 5 outer steps
    save_times = jnp.linspace(0.0, 40.0, 5)
    forward = build_forward(
        domain_x=(0.0, 400.0, 20),
        domain_y=(-100.0, 100.0, 10),
        domain_z=(0.0, 80.0, 4),
        save_times=save_times,
        source_location=(50.0, 0.0, 20.0),
        uniform_wind=(4.0, 0.0, 0.0),
        eddy_diffusivity=2.0,
        advection_scheme="upwind1",
    )
    observations = forward.predict(jnp.array([0.0, 1.0, 1.0, 0.5, 0.5]))
    problem = build_problem(
        forward=forward,
        observations=observations,
        prior_mean=jnp.full(5, 0.5),
        prior_covariance=matern32_covariance(
            save_times, variance=1.0, length_scale=20.0
        ),
        obs_variance=(float(observations.max()) * 1e-3) ** 2 + 1e-12,
    )
    lbfgs = solve_4dvar(problem, rtol=1e-10, atol=1e-12, max_steps=500)
    newton = solve_4dvar(
        problem, method="gauss_newton", rtol=1e-10, atol=1e-12, outer_iters=5
    )
    assert newton.n_steps <= 5
    assert _relative(newton.source, lbfgs.source) < 1e-6


@pytest.mark.slow
def test_psas_agrees_with_gauss_newton_and_the_dense_map(
    linear_problem, linear_lbfgs, linear_newton
):
    # the dual solve of the materialised affine map is the same Gauss–Newton step;
    # measured on this problem in float64 (#246): 5e-15 from Gauss–Newton and 2e-15
    # from the dense MAP, so 1e-6 is the issue's bound with room for the CG
    # tolerance
    problem = linear_problem
    dense_map, dense_covariance = _dense_solution(problem)
    newton = linear_newton
    psas = solve_4dvar(
        problem, method="psas", rtol=1e-10, atol=1e-12, compute_posterior=True
    )
    assert _relative(psas.source, newton.source) < 1e-6
    assert _relative(psas.source, dense_map) < 1e-6
    assert _relative(psas.source, linear_lbfgs.source) < 1e-6
    assert psas.converged
    # CG on J B Jᵀ + I, whose spectrum is 1 plus n_state other values
    assert 0 < psas.n_steps <= problem.prior_mean.shape[0] + 1
    np.testing.assert_allclose(
        problem.source_from_whitened(psas.whitened), psas.source, rtol=1e-12
    )
    np.testing.assert_allclose(psas.cost, float(problem.cost(psas.whitened)))
    assert psas.posterior is not None
    np.testing.assert_allclose(
        psas.posterior.source_covariance, dense_covariance, rtol=1e-6, atol=1e-12
    )


@pytest.mark.slow
@pytest.mark.parametrize("method", ["gauss_newton", "psas"])
def test_cg_methods_on_a_kronecker_prior_with_a_block_diagonal_background(method):
    # gaussx_linalg.Kronecker inside gaussx_linalg.BlockDiag as the vardax square root; PSAS
    # measured 4e-12 from Gauss–Newton on a SpatialControl and 2e-15 on a
    # BackgroundControl problem in float64 (#246), inside the 1e-6 bound below
    ny, nx, nz = 4, 5, 4
    control = SpatialControl(
        mask=jnp.ones((ny, nx), dtype=bool),
        prior_mean=1e-3 * jnp.ones((ny, nx)),
        length_scale_m=30.0,
        prior_std=2e-3 * jnp.ones((ny, nx)),
    )
    forward = build_forward(
        domain_x=(0.0, 100.0, nx),
        domain_y=(0.0, 80.0, ny),
        domain_z=(0.0, 40.0, nz),
        save_times=jnp.array([0.0, 20.0, 40.0]),
        uniform_wind=(2.0, 0.0, 0.0),
        control=control,
        eddy_diffusivity=1.0,
        bc_x=(("dirichlet", 1e-3), "outflow"),
    )
    n_cells = nz * ny * nx
    background = BackgroundControl(
        jnp.zeros((nz, ny, nx)),
        lx.DiagonalLinearOperator(jnp.full(n_cells, (1e-4) ** 2)),
    )
    truth = jnp.concatenate(
        [
            control.flat_prior_mean() * 1.5,
            jnp.zeros(n_cells),
            jnp.array([1.1, 1.0, 1.0, 1.0]),
        ]
    )
    observations = forward.with_background(background).predict(truth)
    problem = build_problem(
        forward=forward,
        observations=observations,
        obs_variance=(1e-2 * float(observations.max())) ** 2,
        control=control,
        background=background,
    )
    dense_map, _ = _dense_solution(problem)
    result = solve_4dvar(
        problem,
        method=method,
        rtol=1e-10,
        atol=1e-12,
        outer_iters=1,
        inner_iters=200,
    )
    assert result.background is not None
    assert _relative(result.source, dense_map[: problem.n_source]) < 1e-6
    assert _relative(result.background.bc_scale, dense_map[-4:]) < 1e-6
    assert result.source_field.shape == (1, ny, nx)


def _unsolved_problem():
    save_times = jnp.linspace(0.0, 20.0, 2)
    forward = build_forward(
        domain_x=(0.0, 120.0, 6),
        domain_y=(0.0, 80.0, 4),
        domain_z=(0.0, 80.0, 4),
        save_times=save_times,
        source_location=(40.0, 40.0, 20.0),
        uniform_wind=(1.0, 0.0, 0.0),
    )
    return build_problem(
        forward=forward,
        observations=jnp.zeros((2, 24)),
        prior_mean=jnp.zeros(2),
        prior_covariance=jnp.eye(2),
        obs_variance=1.0,
    )


def test_psas_refuses_a_nonlinear_advection_scheme():
    # WENO's reconstruction is nonlinear, so one materialised linearisation is not
    # the forward; the refusal comes before any VJP
    save_times = jnp.linspace(0.0, 20.0, 2)
    forward = build_forward(
        domain_x=(0.0, 120.0, 6),
        domain_y=(0.0, 80.0, 4),
        domain_z=(0.0, 80.0, 4),
        save_times=save_times,
        source_location=(40.0, 40.0, 20.0),
        uniform_wind=(1.0, 0.0, 0.0),
        advection_scheme="weno5",
    )
    problem = build_problem(
        forward=forward,
        observations=jnp.zeros((2, 24)),
        prior_mean=jnp.zeros(2),
        prior_covariance=jnp.eye(2),
        obs_variance=1.0,
    )
    with pytest.raises(ValueError, match="'weno5'"):
        solve_4dvar(problem, method="psas")


def test_psas_refuses_an_adaptive_step_controller():
    # an adaptive controller picks its steps from the state, so the forward is
    # affine only up to its tolerance; the refusal comes before any VJP
    import diffrax

    forward = build_forward(
        domain_x=(0.0, 120.0, 6),
        domain_y=(0.0, 80.0, 4),
        domain_z=(0.0, 80.0, 4),
        save_times=jnp.linspace(0.0, 20.0, 2),
        source_location=(40.0, 40.0, 20.0),
        uniform_wind=(1.0, 0.0, 0.0),
        advection_scheme="upwind1",
        solver_kwargs={
            "solver": diffrax.Tsit5(),
            "stepsize_controller": diffrax.PIDController(rtol=1e-3, atol=1e-6),
        },
    )
    problem = build_problem(
        forward=forward,
        observations=jnp.zeros((2, 24)),
        prior_mean=jnp.zeros(2),
        prior_covariance=jnp.eye(2),
        obs_variance=1.0,
    )
    with pytest.raises(ValueError, match="PIDController"):
        solve_4dvar(problem, method="psas")


@pytest.mark.slow
def test_unknown_method_is_rejected():
    with raises_checked(ValueError, "unknown method", parameter="method"):
        solve_4dvar(_unsolved_problem(), method="newton")


@pytest.mark.slow
@pytest.mark.parametrize("method", ["gauss_newton", "psas"])
@pytest.mark.parametrize(
    "options", [{"initial_source": jnp.zeros(2)}, {"solver": optx.BFGS(1e-6, 1e-8)}]
)
def test_cg_methods_reject_options_they_cannot_honour(method, options):
    with pytest.raises(ValueError, match="L-BFGS only"):
        solve_4dvar(_unsolved_problem(), method=method, **options)
