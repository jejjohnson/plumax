"""Tier II — model-based inversion of the source vector from observations.

Given a source–receptor sensitivity (footprint) matrix ``F`` — the linear map
from a discretised emission field ``q`` to predicted observations
``y_pred = F q`` (see :func:`plumax.lagrangian.compute_footprint`) — this module
recovers a Bayesian posterior over ``q`` from observed column enhancements.

Units follow ``F``'s flux-sensitivity convention (s·m²·kg⁻¹, see
:func:`plumax.lagrangian.compute_footprint`): ``q`` is a per-cell surface
**flux** in kg·m⁻²·s⁻¹, and the prior mean / covariance are expressed in those
same flux units. The estimators are unit-agnostic — they only require ``q`` and
``F`` to be mutually consistent so that ``F q`` lands in the observation units.

Two estimators, both following the Tier II design note
([design](https://github.com/jejjohnson/plumax/blob/main/docs/design/02_tier2_lagrangian.md#tier2-inference)):

- :func:`linear_gaussian_inversion` — the closed-form Gaussian–Gaussian
  (BLUE / Kalman) update for a Gaussian prior ``q ~ N(q_a, B)`` and Gaussian
  likelihood ``y = F q + ε``, ``ε ~ N(0, R)``::

      q* = q_a + B Fᵀ (F B Fᵀ + R)⁻¹ (y − F q_a)
      P* = B − B Fᵀ (F B Fᵀ + R)⁻¹ F B

- :func:`lognormal_inversion` — the sign-constrained ``log q ~ N(log q_a,
  B_log)`` variant, linearised about ``log q_a`` (the design's recommended v1
  prior). With the tangent-linear Jacobian ``F̃ = F · diag(q_a)`` the log-space
  increment is the same BLUE update and ``q* = q_a · exp(δ*) ≥ 0``. That is one
  step; for a source well above its prior, ``method="map"`` iterates to the
  maximum a posteriori estimate (MAP).

The spatial prior is built with :func:`matern32_covariance` — a Matérn-3/2
kernel with a real correlation length, as the design note insists (a diagonal
``B`` produces single-cell-spike posteriors). The likelihood covariance is
assembled by :func:`observation_covariance`, which adds the **representation
error** to the retrieval error rather than using the retrieval error alone.

Both estimators are vardax analyses (the ``assim`` extra,
``pip install 'plumax[assim]'``): :func:`footprint_operator` wraps
``q ↦ F q`` as a ``vardax.CallableObs``, ``vardax.OptimalInterpolation`` with a
Cholesky solve of the ``(n_obs × n_obs)`` innovation system gives the mean (the
efficient ordering when ``n_obs ≪ n_grid``, the usual overpass regime), and
``vardax.LaplaceCovariance`` the covariance. They are pure JAX, so they compose
under ``jit`` / ``vmap`` and are differentiable through the posterior mean
(e.g. for hyperparameter tuning of ``ℓ`` or ``σ``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import einx
import gaussx_linalg
import jax
import jax.core
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
from jax.typing import ArrayLike
from jaxtyping import Float
from kernellib.functional import matern_kernel
from pipekit_array.arrays import check_positive

from plumax._src.errors import ParameterError
from plumax._src.scalar_emission import (
    GaussianEmission,
    gaussian_total,
    lognormal_total,
    require_prior,
    sample_lognormal_total,
)
from plumax._src.vardax import PSD_TAGS, require_vardax, row_operator


if TYPE_CHECKING:
    import vardax


@dataclass(frozen=True)
class GaussianPosterior:
    """Closed-form Gaussian posterior over the source vector.

    It also carries the Tier V per-event payload
    (``population.PerEventPosterior``) for the event total Q = 1ᵀq, whose
    posterior N(1ᵀq*, 1ᵀP*1) and prior N(1ᵀq_a, 1ᵀB1) are exact.

    Attributes:
        mean: Posterior mean emission field ``q*`` [same units as the prior
            mean], shape ``(n_grid,)``.
        covariance: Posterior covariance ``P*`` [units²], shape
            ``(n_grid, n_grid)``.
        prior_mean: Prior mean ``q_a`` the inversion used, shape ``(n_grid,)``
            (``None`` when built by hand).
        prior_covariance: Prior covariance ``B``, shape ``(n_grid, n_grid)``
            (``None`` when built by hand).
    """

    mean: jax.Array
    covariance: jax.Array
    prior_mean: jax.Array | None = None
    prior_covariance: jax.Array | None = None

    @property
    def std(self) -> jax.Array:
        """Posterior per-cell standard deviation ``sqrt(diag(P*))``."""
        return jnp.sqrt(jnp.clip(jnp.diag(self.covariance), 0.0, None))

    @property
    def emission_rate(self) -> jax.Array:
        """Posterior mean of the event total Q = 1ᵀq*."""
        return self._total_posterior().mean

    @property
    def emission_std(self) -> jax.Array:
        """Posterior standard deviation of Q, √(1ᵀP*1)."""
        return self._total_posterior().std

    def samples(self, key: jax.Array, n: int) -> jax.Array:
        """n exact draws of Q from N(1ᵀq*, 1ᵀP*1)."""
        return self._total_posterior().sample(key, n)

    def prior_logpdf(self, q: Float[ArrayLike, "*draw"]) -> jax.Array:
        """log π(Q) of the prior on the total, N(1ᵀq_a, 1ᵀB1).

        Raises:
            PayloadError: If the posterior was built without its prior.
        """
        require_prior(
            "GaussianPosterior.prior_logpdf",
            built_with="linear_gaussian_inversion",
            prior_mean=self.prior_mean,
            prior_covariance=self.prior_covariance,
        )
        weights = jnp.ones_like(self.prior_mean)
        prior = gaussian_total(self.prior_mean, self.prior_covariance, weights)
        return prior.log_prob(q)

    def _total_posterior(self) -> GaussianEmission:
        return gaussian_total(self.mean, self.covariance, jnp.ones_like(self.mean))


def matern32_covariance(
    coordinates: ArrayLike,
    *,
    variance: Float[ArrayLike, ""],
    length_scale: Float[ArrayLike, ""],
) -> jax.Array:
    """Build a Matérn-3/2 prior covariance over grid-cell coordinates.

    The Matérn-3/2 kernel

        k(r) = σ² (1 + √3 r / ℓ) exp(−√3 r / ℓ),   r = ‖xᵢ − xⱼ‖

    gives a once-differentiable random field — smoother than the exponential
    (AR(1) / Matérn-1/2) kernel but far less rigid than a squared-exponential.
    It is the design note's recommended spatial prior for regional emission
    inversions: a real correlation length ``ℓ`` regularises the posterior so
    unresolved structure spreads over neighbouring cells instead of collapsing
    into single-cell spikes.

    Args:
        coordinates: Cell-centre coordinates [m], shape ``(n_grid, n_dim)``
            (1-D coordinates of shape ``(n_grid,)`` are accepted and promoted).
        variance: Marginal prior variance ``σ²`` (per cell), ``> 0``.
        length_scale: Correlation length ``ℓ`` [m], ``> 0``.

    Returns:
        The ``(n_grid, n_grid)`` covariance matrix, symmetric positive-definite.
    """
    # Validate eagerly for concrete inputs; skip under jit/grad/vmap (the doc
    # advertises gradient-based tuning of variance / length_scale, where these
    # would be tracers and a Python ``<=`` test would raise).
    check_positive(variance, "variance", error=ParameterError)
    check_positive(length_scale, "length_scale", error=ParameterError)
    coords = jnp.asarray(coordinates, dtype=float)
    if coords.shape[0] == 0:
        # einx rejects empty axes; no points have an empty covariance
        dtype = jnp.result_type(coords, variance, length_scale)
        return jnp.zeros((0, 0), dtype=dtype)
    if coords.ndim == 1:
        coords = einx.id("point -> point 1", coords)
    # k_ij = σ² (1 + √3 r_ij / ℓ) exp(−√3 r_ij / ℓ),  r_ij = ‖x_i − x_j‖
    return matern_kernel(
        coords, coords, jnp.asarray(variance), jnp.asarray(length_scale), 1.5
    )


def observation_covariance(
    retrieval_variance: ArrayLike,
    *,
    representation_variance: ArrayLike = 0.0,
) -> jax.Array:
    """Assemble the diagonal observation-error covariance ``R``.

    ``R = R_retr + R_repr``: the per-pixel L2 **retrieval** error plus a
    **representation** error that accounts for model-vs-observation footprint
    mismatch. The design note is explicit that omitting ``R_repr`` (using the
    retrieval error alone) overweights the observations and yields overconfident
    posteriors, so the representation term is a first-class argument here.

    Args:
        retrieval_variance: Per-observation retrieval variance ``σ²_retr``,
            shape ``(n_obs,)``. Must be ``> 0``.
        representation_variance: Representation variance ``σ²_repr`` added to
            every observation — a scalar or a ``(n_obs,)`` array. Default ``0``.

    Returns:
        The diagonal of ``R``, shape ``(n_obs,)``.
    """
    retr = jnp.asarray(retrieval_variance, dtype=float)
    if jnp.ndim(retr) != 1:
        raise ValueError("observation_covariance: `retrieval_variance` must be 1-D.")
    repr_ = jnp.asarray(representation_variance, dtype=float)
    return retr + repr_


def footprint_operator(footprint: jax.Array) -> vardax.CallableObs:
    """The Tier II source–receptor map ``𝒢(q) = F q`` as a vardax operator.

    ``vardax`` analyses carry the control as a ``(T, N)`` state; for a source
    inversion ``T = 1``. The operator maps that ``(1, n_grid)`` row to the
    ``(1, n_obs)`` predicted observations, and vardax linearises it by
    autodiff.

    Args:
        footprint: Source–receptor matrix ``F``, shape ``(n_obs, n_grid)``.

    Returns:
        A ``vardax.CallableObs`` ``(1, n_grid) → (1, n_obs)``.

    Raises:
        ImportError: Without the ``assim`` extra.
    """
    vdx = require_vardax("footprint_operator")
    footprint_matrix = jnp.asarray(footprint, dtype=float)
    # 𝒢(q) = F q
    return vdx.CallableObs(
        fn=lambda source: einx.dot("t n, m n -> t m", source, footprint_matrix)
    )


def _blue_update(
    jacobian: jax.Array,
    innovation: jax.Array,
    prior_cov: jax.Array,
    obs_var: jax.Array,
    *,
    caller: str,
) -> tuple[jax.Array, jax.Array]:
    """BLUE increment and posterior covariance as a vardax OI analysis.

    ``OptimalInterpolation`` on ``𝒢(δ) = J δ`` with prior ``N(0, B)`` gives
    ``δ* = B Jᵀ (J B Jᵀ + R)⁻¹ d`` (Cholesky solve of the innovation
    system), and its ``LaplaceCovariance`` the posterior covariance
    ``(B⁻¹ + Jᵀ R⁻¹ J)⁻¹``, materialised and symmetrised. ``obs_var`` is the
    diagonal of ``R`` ``(n_obs,)``, or the full ``R`` ``(n_obs, n_obs)`` (the
    met-ensemble inversion adds a correlated transport error).

    Returns:
        ``(increment, posterior_cov)``, shapes ``(n_grid,)`` and
        ``(n_grid, n_grid)``.
    """
    vdx = require_vardax(caller)
    num_grid = prior_cov.shape[0]
    obs_size = obs_var.shape[0]
    if obs_var.ndim == 2:
        obs_cov = lx.MatrixLinearOperator(obs_var, PSD_TAGS)
    else:
        obs_cov = lx.DiagonalLinearOperator(obs_var)

    analysis = vdx.OptimalInterpolation(
        obs_op=footprint_operator(jacobian),
        prior_mean=jnp.zeros((1, num_grid), dtype=prior_cov.dtype),
        prior_cov_op=row_operator(
            lx.MatrixLinearOperator(prior_cov, PSD_TAGS), num_grid, prior_cov.dtype
        ),
        obs_cov_op=row_operator(obs_cov, obs_size, prior_cov.dtype),
        solver=lx.Cholesky(),
    )
    batch = vdx.Batch1D(
        input=einx.id("obs -> 1 1 obs", innovation),
        mask=jnp.ones((1, 1, obs_size), dtype=innovation.dtype),
    )
    # P* = (B⁻¹ + Jᵀ R⁻¹ J)⁻¹, named explicitly: since vardax 0.2 the
    # observation-form default is B − B Jᵀ (J B Jᵀ + R)⁻¹ J B, which cancels
    # badly when the observations are much more precise than the prior
    posterior = analysis.posterior(batch, vdx.LaplaceCovariance(solver=lx.Cholesky()))

    covariance = gaussx_linalg.symmetrize(posterior.cov.as_matrix())
    return posterior.mean[0], covariance


def linear_gaussian_inversion(
    footprint: ArrayLike,
    observation: ArrayLike,
    *,
    prior_mean: ArrayLike,
    prior_cov: ArrayLike,
    obs_variance: ArrayLike,
) -> GaussianPosterior:
    """Closed-form Gaussian–Gaussian (BLUE) inversion of the source vector.

    For a Gaussian prior ``q ~ N(q_a, B)`` and Gaussian likelihood
    ``y = F q + ε``, ``ε ~ N(0, R)`` (``R`` diagonal), returns the exact
    posterior ``N(q*, P*)`` with::

        q* = q_a + B Fᵀ (F B Fᵀ + R)⁻¹ (y − F q_a)
        P* = B − B Fᵀ (F B Fᵀ + R)⁻¹ F B

    Args:
        footprint: Source–receptor matrix ``F``, shape ``(n_obs, n_grid)``.
        observation: Observed values ``y``, shape ``(n_obs,)``.
        prior_mean: Prior mean ``q_a``, shape ``(n_grid,)``.
        prior_cov: Prior covariance ``B``, shape ``(n_grid, n_grid)`` (e.g. from
            :func:`matern32_covariance`).
        obs_variance: Diagonal of ``R``, shape ``(n_obs,)`` (e.g. from
            :func:`observation_covariance`).

    Returns:
        The :class:`GaussianPosterior` over ``q``.

    Raises:
        ImportError: Without the ``assim`` extra (``pip install
            'plumax[assim]'``): the update is a ``vardax.OptimalInterpolation``
            analysis over :func:`footprint_operator`.
    """
    footprint_matrix = jnp.asarray(footprint, dtype=float)
    obs = jnp.asarray(observation, dtype=float)
    prior_emission_rate = jnp.asarray(prior_mean, dtype=float)
    prior_covariance = jnp.asarray(prior_cov, dtype=float)
    obs_noise_variance = jnp.asarray(obs_variance, dtype=float)
    _check_inversion_shapes(
        footprint_matrix,
        obs,
        prior_emission_rate,
        prior_covariance,
        obs_noise_variance,
    )

    # d = y − F q_a
    innovation = obs - footprint_matrix @ prior_emission_rate
    increment, posterior_cov = _blue_update(
        footprint_matrix,
        innovation,
        prior_covariance,
        obs_noise_variance,
        caller="linear_gaussian_inversion",
    )
    # q* = q_a + δ*
    return GaussianPosterior(
        mean=prior_emission_rate + increment,
        covariance=posterior_cov,
        prior_mean=prior_emission_rate,
        prior_covariance=prior_covariance,
    )


@dataclass(frozen=True)
class LognormalPosterior:
    """Linearised lognormal posterior over a non-negative source vector.

    It also carries the Tier V per-event payload
    (``population.PerEventPosterior``) for the event total
    Q = Σᵢ q_a,i exp(δᵢ): draws are exact (δ ~ N(δ*, P*_log)); the prior
    density of Q under δ ~ N(0, B_log) is the moment-matched lognormal, exact
    for one cell.

    Attributes:
        mean: Posterior mean emission field ``q* = q_a · exp(δ*) ≥ 0``, shape
            ``(n_grid,)``.
        log_increment: Log-space MAP increment ``δ* = log(q*/q_a)``, shape
            ``(n_grid,)``.
        log_covariance: Posterior covariance in log-space ``P*_log``, shape
            ``(n_grid, n_grid)``.
        prior_mean: Prior median field ``q_a``, shape ``(n_grid,)`` (``None``
            when built by hand).
        prior_log_covariance: Log-space prior covariance ``B_log``, shape
            ``(n_grid, n_grid)`` (``None`` when built by hand).
        converged: Whether the iteration of ``method="map"`` met its tolerance,
            a scalar boolean (``None`` for the closed-form single step).
    """

    mean: jax.Array
    log_increment: jax.Array
    log_covariance: jax.Array
    prior_mean: jax.Array | None = None
    prior_log_covariance: jax.Array | None = None
    converged: jax.Array | None = None

    @property
    def emission_rate(self) -> jax.Array:
        """The event total Σᵢ q*ᵢ, as ``population.event_from_posterior`` reads it."""
        return jnp.sum(self.mean)

    @property
    def emission_std(self) -> jax.Array:
        """Delta-method sd of the total, √(q*ᵀ(exp(P*_log) − 1)q*)."""
        # Cov[qᵢ, qⱼ] ≈ qᵢ qⱼ (exp(P*_log,ij) − 1)
        covariance = jnp.outer(self.mean, self.mean) * jnp.expm1(self.log_covariance)
        return jnp.sqrt(jnp.clip(jnp.sum(covariance), 0.0, None))

    def samples(self, key: jax.Array, n: int) -> jax.Array:
        """n exact draws of Q = Σᵢ q*ᵢ exp(εᵢ), ε ~ N(0, P*_log)."""
        zeros = jnp.zeros_like(self.mean)
        return sample_lognormal_total(key, n, zeros, self.log_covariance, self.mean)

    def prior_logpdf(self, q: Float[ArrayLike, "*draw"]) -> jax.Array:
        """log π(Q) for the prior total Σᵢ q_a,i exp(δᵢ), δ ~ N(0, B_log).

        Raises:
            PayloadError: If the posterior was built without its prior.
        """
        require_prior(
            "LognormalPosterior.prior_logpdf",
            built_with="lognormal_inversion",
            prior_mean=self.prior_mean,
            prior_log_covariance=self.prior_log_covariance,
        )
        zeros = jnp.zeros_like(self.prior_mean)
        prior = lognormal_total(zeros, self.prior_log_covariance, self.prior_mean)
        return prior.log_prob(q)


def lognormal_inversion(
    footprint: ArrayLike,
    observation: ArrayLike,
    *,
    prior_mean: ArrayLike,
    prior_log_cov: ArrayLike,
    obs_variance: ArrayLike,
    method: Literal["one_step", "map"] = "one_step",
    tol: float = 1e-4,
    max_steps: int = 200,
) -> LognormalPosterior:
    """Sign-constrained inversion via a lognormal prior linearised in log-space.

    With ``log q ~ N(log q_a, B_log)`` and the forward linearised about the
    prior mean, the tangent-linear Jacobian is ``F̃ = F · diag(q_a)`` and the
    log-space increment ``δ = log(q / q_a)`` follows the same BLUE update::

        δ* = B_log F̃ᵀ (F̃ B_log F̃ᵀ + R)⁻¹ (y − F q_a)
        q* = q_a · exp(δ*)          (≥ 0 by construction)

    This is the design note's recommended v1 prior: it enforces non-negative
    emissions while keeping the update closed-form (no projected-gradient or
    NNLS inner loop). The innovation ``y − F q_a`` is the observation minus the
    forward evaluated at the prior mean (``δ = 0 ⇒ q = q_a``).

    The single step holds for moderate enhancements. For a source several times
    its prior, the line drawn at ``q_a`` is too flat and ``exp(δ*)`` overshoots
    by orders of magnitude. ``method="map"`` minimises the full cost instead::

        𝒥(δ) = ½ ‖y − F q_a exp(δ)‖²_{R⁻¹} + ½ δᵀ B_log⁻¹ δ

    with Levenberg–Marquardt from ``δ = 0``, in the whitened control
    ``δ = L χ``, ``B_log = L Lᵀ``. The covariance is then the same update
    linearised at the answer, ``F̃ = F · diag(q*)``. 𝒥 is not convex, so the
    answer is the minimum reached from the prior.

    Args:
        footprint: Source–receptor matrix ``F``, shape ``(n_obs, n_grid)``.
        observation: Observed values ``y``, shape ``(n_obs,)``.
        prior_mean: Prior median emission field ``q_a > 0``, shape
            ``(n_grid,)``.
        prior_log_cov: Log-space prior covariance ``B_log``, shape
            ``(n_grid, n_grid)``.
        obs_variance: Diagonal of ``R``, shape ``(n_obs,)``.
        method: ``"one_step"`` for the closed form, ``"map"`` to iterate.
        tol: Relative and absolute tolerance of the iteration, on ``χ`` and on
            the residuals. ``"map"`` only.
        max_steps: Iteration cap. ``"map"`` only; a solve that reaches it
            returns its last iterate with ``converged`` false.

    Returns:
        The :class:`LognormalPosterior` over ``q``.

    Raises:
        ParameterError: If a concrete ``prior_mean`` is not positive, or for an
            unknown ``method``.
        ImportError: Without the ``assim`` extra: the log-space update is a
            ``vardax.OptimalInterpolation`` analysis over ``δ ↦ F̃ δ``.
    """
    if method not in ("one_step", "map"):
        raise ParameterError(
            f"lognormal_inversion: `method` must be 'one_step' or 'map', "
            f"got {method!r}."
        )
    footprint_matrix = jnp.asarray(footprint, dtype=float)
    obs = jnp.asarray(observation, dtype=float)
    prior_emission_rate = jnp.asarray(prior_mean, dtype=float)
    prior_log_covariance = jnp.asarray(prior_log_cov, dtype=float)
    obs_noise_variance = jnp.asarray(obs_variance, dtype=float)
    _check_inversion_shapes(
        footprint_matrix,
        obs,
        prior_emission_rate,
        prior_log_covariance,
        obs_noise_variance,
    )
    # Eager positivity check; skipped under jit/vmap over `prior_mean` (where a
    # host-bool conversion would raise). The lognormal form q = q_a·exp(δ)
    # implicitly assumes q_a > 0; a non-positive concrete q_a is a usage error.
    check_positive(prior_emission_rate, "prior_mean", error=ParameterError)

    if method == "map":
        map_increment, converged = _lognormal_map(
            footprint_matrix,
            obs,
            prior_emission_rate,
            prior_log_covariance,
            obs_noise_variance,
            tol=tol,
            max_steps=max_steps,
        )
        # q* = q_a exp(δ*)
        map_mean = prior_emission_rate * jnp.exp(map_increment)
        # P*_log at F̃ = F diag(q*); the increment of this update is not used
        _, map_log_cov = _blue_update(
            einx.multiply("obs grid, grid -> obs grid", footprint_matrix, map_mean),
            jnp.zeros_like(obs),
            prior_log_covariance,
            obs_noise_variance,
            caller="lognormal_inversion",
        )
        return LognormalPosterior(
            mean=map_mean,
            log_increment=map_increment,
            log_covariance=map_log_cov,
            prior_mean=prior_emission_rate,
            prior_log_covariance=prior_log_covariance,
            converged=converged,
        )

    # F̃ = F diag(q_a)
    log_jacobian = einx.multiply(
        "obs grid, grid -> obs grid", footprint_matrix, prior_emission_rate
    )
    # d = y − F q_a
    innovation = obs - footprint_matrix @ prior_emission_rate
    log_increment, log_cov = _blue_update(
        log_jacobian,
        innovation,
        prior_log_covariance,
        obs_noise_variance,
        caller="lognormal_inversion",
    )
    # q* = q_a exp(δ*)
    mean = prior_emission_rate * jnp.exp(log_increment)
    return LognormalPosterior(
        mean=mean,
        log_increment=log_increment,
        log_covariance=log_cov,
        prior_mean=prior_emission_rate,
        prior_log_covariance=prior_log_covariance,
    )


def _lognormal_map(
    footprint: jax.Array,
    observation: jax.Array,
    prior_mean: jax.Array,
    prior_log_cov: jax.Array,
    obs_variance: jax.Array,
    *,
    tol: float,
    max_steps: int,
) -> tuple[jax.Array, jax.Array]:
    """The minimiser δ* of the lognormal cost, and whether it converged."""
    # B_log = L Lᵀ
    cholesky = jnp.linalg.cholesky(prior_log_cov)
    noise_std = jnp.sqrt(obs_variance)

    def residuals(whitened: jax.Array, args: None) -> tuple[jax.Array, jax.Array]:
        # 𝒥 = ½ ‖R^{−1/2} (y − F q_a exp(L χ))‖² + ½ ‖χ‖²
        predicted = footprint @ (prior_mean * jnp.exp(cholesky @ whitened))
        return (observation - predicted) / noise_std, whitened

    solution = optx.least_squares(
        residuals,
        optx.LevenbergMarquardt(rtol=tol, atol=tol),
        jnp.zeros_like(prior_mean),
        max_steps=max_steps,
        throw=False,
    )
    return cholesky @ solution.value, solution.result == optx.RESULTS.successful


def _check_inversion_shapes(
    footprint: jax.Array,
    observation: jax.Array,
    prior_mean: jax.Array,
    prior_cov: jax.Array,
    obs_variance: jax.Array,
) -> None:
    if footprint.ndim != 2:
        raise ValueError("inversion: `footprint` must be 2-D (n_obs, n_grid).")
    obs_size, num_grid = footprint.shape
    if observation.shape != (obs_size,):
        raise ValueError(
            f"inversion: `observation` must have shape ({obs_size},), "
            f"got {observation.shape}."
        )
    if prior_mean.shape != (num_grid,):
        raise ValueError(
            f"inversion: `prior_mean` must have shape ({num_grid},), "
            f"got {prior_mean.shape}."
        )
    if prior_cov.shape != (num_grid, num_grid):
        raise ValueError(
            f"inversion: prior covariance must have shape ({num_grid}, {num_grid}), "
            f"got {prior_cov.shape}."
        )
    if obs_variance.shape != (obs_size,):
        raise ValueError(
            f"inversion: `obs_variance` must have shape ({obs_size},), "
            f"got {obs_variance.shape}."
        )


__all__ = [
    "GaussianPosterior",
    "LognormalPosterior",
    "footprint_operator",
    "linear_gaussian_inversion",
    "lognormal_inversion",
    "matern32_covariance",
    "observation_covariance",
]
