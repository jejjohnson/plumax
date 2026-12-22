"""Gauss–Newton methods for a sesmax ``Problem`` whose solve is reverse mode only.

The transport's diffrax solve defines a VJP and no JVP, and
``sesmax_experiment.problem.LeastSquares`` takes forward-mode products. The two
methods and the Laplace posterior here form the Jacobian of the misfit with one
VJP per observation instead. Nothing in them is about plumes: they see the
whitened control χ and the misfit

    r(χ) = (y − 𝒢(χ)) / σ,   𝒥(χ) = ½‖χ‖² + ½‖r(χ)‖²,

so the prior and the observation error are both the identity.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from sesmax_experiment.problem import EstimateResult, Problem

from plumax._src.vardax import PSD_TAGS, require_argminax, require_vardax


if TYPE_CHECKING:
    import argminax.curvature
    import vardax


class _StaticForward:
    """Identity dynamics: the control does not evolve over the window."""

    dt = 1.0

    def step(self, state: jax.Array, time_step: float) -> jax.Array:
        del time_step
        return state


def _identity(size: int, dtype: jnp.dtype) -> lx.IdentityLinearOperator:
    return lx.IdentityLinearOperator(jax.ShapeDtypeStruct((size,), dtype))


def _estimate(
    problem: Problem, white: jax.Array, *, converged: jax.Array, num_steps: int
) -> EstimateResult:
    """The ``EstimateResult`` of a method that stopped at ``white``."""
    start = jnp.zeros_like(white)
    innovation = problem.misfit(start)
    residual = problem.misfit(white)
    return EstimateResult(
        estimate=problem.decode(white),
        white=white,
        covariance=None,
        dof_signal=None,
        # 𝒥(0) = ½‖r(0)‖²
        cost_start=0.5 * jnp.sum(innovation**2),
        # 𝒥(χ) = ½‖χ‖² + ½‖r(χ)‖²
        cost_end=0.5 * jnp.sum(white**2) + 0.5 * jnp.sum(residual**2),
        expected_cost=jnp.asarray(0.5 * problem.count),
        converged=converged,
        n_evaluations=num_steps,
        innovation=innovation,
        analysis_residual=residual,
    )


class IncrementalGaussNewton(eqx.Module):
    """Gauss–Newton outer and CG inner iterations, ``vardax.IncrementalFourDVar``.

    A ``sesmax_experiment.problem.EstimationMethod``. Each outer iteration forms
    the Jacobian J̃ of the misfit with one VJP per observation and solves
    I + J̃ᵀ J̃ by CG. vardax reports no convergence, so ``converged`` is
    ‖∇𝒥(χ*)‖ ≤ atol + rtol ‖∇𝒥(0)‖.

    Attributes:
        outer_iters: Gauss–Newton outer iterations, all of them run.
        inner_iters: Most CG iterations per outer iteration.
        rtol: Relative tolerance of the CG solves.
        atol: Absolute tolerance of the CG solves.
    """

    outer_iters: int = 5
    inner_iters: int = 50
    rtol: float = 1e-6
    atol: float = 1e-8

    def analysis(
        self, problem: Problem
    ) -> tuple[vardax.IncrementalFourDVar, vardax.Batch1D]:
        """The vardax analysis and its one-window batch: ``model(batch)[0]`` is χ*.

        Raises:
            ImportError: Without the ``assim`` extra.
        """
        vdx = require_vardax("IncrementalGaussNewton")
        amx = require_argminax("IncrementalGaussNewton")
        start = jnp.zeros(problem.size)
        obs_size = jax.eval_shape(problem.misfit, start).size
        identity = _identity(start.size, start.dtype)
        model = vdx.IncrementalFourDVar(
            forward=_StaticForward(),
            # the data −r(χ) is fitted to zero
            obs_op=lambda white: -problem.misfit(white),
            prior_mean=start,
            prior_cov_op=identity,
            obs_cov_op=_identity(obs_size, start.dtype),
            prior_sqrt_op=identity,
            config=vdx.IncrementalConfig(covariance_tol=self.atol, jac="bwd"),
            # exactly n_outer linearisations, each a CG of at most n_inner steps:
            # zero tolerances never stop the outer loop early
            n_outer=self.outer_iters,
            solver=amx.solve.GaussNewtonCG(
                rtol=0.0,
                atol=0.0,
                max_cg_steps=self.inner_iters,
                cg_rtol=self.rtol,
                cg_atol=self.atol,
            ),
        )
        observed = jnp.zeros((1, 1, obs_size), dtype=start.dtype)
        return model, vdx.Batch1D(input=observed, mask=jnp.ones_like(observed))

    def __call__(self, problem: Problem) -> EstimateResult:
        """Solve the problem."""
        model, batch = self.analysis(problem)
        white = model(batch)[0]
        gradient = jax.grad(problem.cost)
        # ‖∇𝒥(χ*)‖ ≤ atol + rtol ‖∇𝒥(0)‖
        initial_norm = jnp.linalg.norm(gradient(jnp.zeros_like(white)))
        threshold = self.atol + self.rtol * initial_norm
        converged = jnp.linalg.norm(gradient(white)) <= threshold
        return _estimate(
            problem, white, converged=converged, num_steps=self.outer_iters
        )


class DualGaussNewton(eqx.Module):
    """One Gauss–Newton step solved over the observations, ``vardax.DualThreeDVar``.

    A ``sesmax_experiment.problem.EstimationMethod``, known as PSAS. CG solves
    (J̃ J̃ᵀ + I) λ = r(0) and χ* = −J̃ᵀ λ with J̃ = ∂r/∂χ at χ = 0, formed by one
    VJP per observation because ``DualThreeDVar`` linearises in forward mode.
    It is the minimum when the misfit is affine in the control, so the caller
    checks that. ``converged`` is the CG solve's verdict.

    Attributes:
        max_steps: Most CG iterations.
        rtol: Relative tolerance of the CG solve.
        atol: Absolute tolerance of the CG solve.
    """

    max_steps: int = 50
    rtol: float = 1e-6
    atol: float = 1e-8

    def __call__(self, problem: Problem) -> EstimateResult:
        """Solve the problem.

        Raises:
            ImportError: Without the ``assim`` extra.
        """
        vdx = require_vardax("DualGaussNewton")
        start = jnp.zeros(problem.size)
        innovation = problem.misfit(start)
        obs_size = innovation.size
        # J̃ = ∂r/∂χ at χ = 0, one VJP per observation
        jacobian = jax.jacrev(problem.misfit)(start)

        def affine_prediction(white: jax.Array) -> jax.Array:
            # r(0) − r(χ) = −J̃ χ
            return -einx.dot("obs state, state -> obs", jacobian, white)

        model = vdx.DualThreeDVar(
            obs_op=affine_prediction,
            prior_mean=start,
            prior_cov_op=_identity(start.size, start.dtype),
            obs_cov_op=_identity(obs_size, start.dtype),
            solver=lx.CG(rtol=self.rtol, atol=self.atol, max_steps=self.max_steps),
        )
        observed = einx.id("obs -> 1 obs", innovation)
        batch = vdx.Batch1D(input=observed, mask=jnp.ones_like(observed))
        analysis, solution = model.analyse(batch)
        return _estimate(
            problem,
            analysis[0],
            converged=jnp.all(solution.result == lx.RESULTS.successful),
            num_steps=int(solution.num_steps[0]),
        )


def whitened_laplace(problem: Problem, white: jax.Array) -> argminax.curvature.Laplace:
    """argminax's Gauss–Newton Laplace posterior of the whitened control at ``χ``.

    ``N(χ, Ĥ_χ⁻¹)`` with ``Ĥ_χ = I + J̃ᵀ J̃`` and ``J̃ = ∂r/∂χ``. The prior adds
    the identity without a pass through the forward, which the stacked residual
    ``(χ, r)`` of ``Minimise(posterior=True)`` costs per control.

    Args:
        problem: The problem.
        white: The whitened control χ, shape ``(D_z,)``.

    Raises:
        ImportError: Without the ``assim`` extra.
    """
    amx = require_argminax("posterior_covariance")
    # J̃ = ∂r/∂χ
    jacobian = jax.jacrev(problem.misfit)(white)
    identity = jnp.eye(white.shape[0], dtype=white.dtype)
    # J̃ᵀ J̃
    gauss_newton = einx.dot("obs row, obs col -> row col", jacobian, jacobian)
    # Ĥ_χ = I + J̃ᵀ J̃, symmetrised so the PSD tag is exact
    precision = gaussx_linalg.symmetrize(identity + gauss_newton)
    return amx.curvature.Laplace(white, lx.MatrixLinearOperator(precision, PSD_TAGS))


__all__ = [
    "DualGaussNewton",
    "IncrementalGaussNewton",
    "whitened_laplace",
]
