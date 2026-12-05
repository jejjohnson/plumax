"""Persistency metrics of a fitted intensity, and their posterior versions.

The operational layer of Tier V (06c): from λ(t), the expected wait until the next
event, the probability of an event in a horizon and the expected count, each as a
point value of one kernel or as posterior samples through :func:`posterior_metric`.
All three rest on one compensator, Λ(a, b) = ∫ₐᵇ λ(t) dt, from
:class:`~plumax.population.processes.LogIntensity`: the kernel's closed form when it
has one, Simpson quadrature through pyrox-xtreme otherwise.

Time is in days and λ in events day⁻¹, as in
:mod:`plumax.population.intensity`.

The metrics hold for Poisson-family intensities, whose future does not depend on
the past, and they refuse a Hawkes process or a renewal hazard. For those,
:func:`conditional_occurrence_probability` and :func:`conditional_wait_time` give the
two metrics in closed form given the complete event history H_t, through the
no-new-event intensity λ*(s | H_t); the expected count stays unconditional, since
events after the first excite or reset the intensity and only simulation follows
them. H_t must be every event so far: under satellite thinning an undetected event
still excites a Hawkes intensity or resets a renewal age, so detection times cannot
stand in for it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from functax import quad as functax_quad
from integrix import rule as integrix_rule
from jaxtyping import Array, ArrayLike, Bool, Float, PRNGKeyArray

from plumax.population._src._pyrox_xtreme import require_pyrox_xtreme
from plumax.population._src.fitting_iw import TMTPPPosterior
from plumax.population._src.processes import (
    NODES_PER_DAY,
    _quadrature_points,
    expected_events,
    poisson_kernel,
)
from plumax.population.intensity import (
    INTENSITY_REGISTRY,
    ConstantIntensity,
    WeibullRenewalIntensity,
)
from plumax.population.point_process import (
    InhomogeneousIntensityPosterior,
    PoissonRatePosterior,
)


#: Shortest and longest wait the log-spaced survival grid spans directly [days].
MIN_WAIT = 1e-6
MAX_WAIT = 1e4


class _LogLinearIntensity(eqx.Module):
    # the log-linear fit's intensity as a kernel: λ(t) = c exp(β₀ + z(t) · β)
    beta0: Float[Array, ""]
    beta: Float[Array, " covariate"]
    covariates: Callable[[Array], Array]
    rate_scale: float

    def __call__(self, time: Array) -> Array:
        # z(t) · β
        linear = einx.dot(
            "... covariate, covariate -> ...", self.covariates(time), self.beta
        )
        # c exp(β₀ + z(t) · β)
        return self.rate_scale * jnp.exp(self.beta0 + linear)


#: The processes the conditional metrics accept, for the error messages.
_CONDITIONAL_PROCESSES = (
    "a pyrox-xtreme ExponentialHawkes, a GeneralHawkesProcess with an "
    "ExponentialKernel, a RenewalProcess, or a WeibullRenewalIntensity"
)


def _is_history_process(kernel: Any) -> bool:
    # a pyrox-xtreme Hawkes or renewal operator, checked without importing the extra
    if not type(kernel).__module__.startswith("pyrox_xtreme."):
        return False
    operators = require_pyrox_xtreme("plumax.population.persistency").operators
    history_processes = (
        operators.ExponentialHawkes,
        operators.GeneralHawkesProcess,
        operators.RenewalProcess,
    )
    return isinstance(kernel, history_processes)


def _metric_kernel(
    intensity: str | eqx.Module, theta: dict[str, Any], *, caller: str
) -> Any:
    # GS-O6: the unconditional metrics keep refusing history-dependent intensities
    if isinstance(intensity, str):
        renewal = INTENSITY_REGISTRY.get(intensity) is WeibullRenewalIntensity
    else:
        renewal = isinstance(intensity, WeibullRenewalIntensity)
    if renewal or _is_history_process(intensity):
        raise ValueError(
            f"{caller}: a renewal process or a Hawkes process depends on its event "
            "history, so its persistency is conditional on that history. "
            "conditional_occurrence_probability and conditional_wait_time take "
            f"{_CONDITIONAL_PROCESSES}, with the complete event history."
        )
    return poisson_kernel(intensity, theta, caller=caller)


def _renewal_cumulative_hazard(inter_event: Any, age: Array) -> Array:
    # H(a) = −log S(a), the gap law's cumulative hazard
    import numpyro.distributions as dist

    # exact where 1 − F(a) would round to 0
    if isinstance(inter_event, dist.Weibull):
        # H(a) = (a / η)^k
        return (age / inter_event.scale) ** inter_event.concentration
    if isinstance(inter_event, dist.Exponential):
        # H(a) = r a
        return inter_event.rate * age
    point_processes = require_pyrox_xtreme("conditional persistency")
    return point_processes.primitives.renewal_cumulative_hazard(age, inter_event)


class _HawkesNoEventIntensity(eqx.Module):
    # λ*(s | H_t) = μ + Σ_{tᵢ ≤ t} α e^(−β(s − tᵢ)) for s > t, no event in (t, s]
    mu: Float[Array, ""]
    kernel: Any
    event_times: Float[Array, " event"]
    past: Bool[Array, " event"]

    def __call__(self, time: Array) -> Array:
        # α e^(−β(s − tᵢ)) per past event, s on the leading axes
        lags = einx.subtract("..., event -> ... event", time, self.event_times)
        excitation = jnp.where(self.past, self.kernel.kernel(lags), 0.0)
        return self.mu + einx.sum("... [event]", excitation)

    def integrate(self, start: Array, stop: Array) -> Array:
        # ∫ₐᵇ α e^(−β(s − tᵢ)) ds per past event, without the cancellation of Λ(b) − Λ(a)
        excitation = self.kernel.kernel_integral(
            start - self.event_times, stop - self.event_times
        )
        # μ (b − a) + Σ_{tᵢ ≤ t} (α / β)(e^(−β(a − tᵢ)) − e^(−β(b − tᵢ)))
        return self.mu * (stop - start) + jnp.sum(jnp.where(self.past, excitation, 0.0))


class _RenewalNoEventIntensity(eqx.Module):
    # λ*(s | H_t) = h(s − t_last) for s > t, no event in (t, s]
    inter_event: Any
    last_event: Float[Array, ""]

    def __call__(self, time: Array) -> Array:
        point_processes = require_pyrox_xtreme("conditional persistency")
        return point_processes.primitives.renewal_hazard(
            time - self.last_event, self.inter_event
        )

    def integrate(self, start: Array, stop: Array) -> Array:
        # H(b − t_last) − H(a − t_last) = −log[S(b − t_last) / S(a − t_last)]
        return _renewal_cumulative_hazard(
            self.inter_event, stop - self.last_event
        ) - _renewal_cumulative_hazard(self.inter_event, start - self.last_event)


def _no_event_intensity(
    process: Any,
    event_times: ArrayLike,
    mask: ArrayLike,
    t: ArrayLike,
    *,
    caller: str,
) -> _HawkesNoEventIntensity | _RenewalNoEventIntensity:
    # λ*(s | H_t), the intensity after t if no event happens in (t, s]
    operators = require_pyrox_xtreme(caller).operators
    times = jnp.asarray(event_times, dtype=float)
    start = jnp.asarray(t, dtype=times.dtype)
    # H_t: the events at or before t
    past = jnp.asarray(mask, dtype=bool) & (times <= start)
    if isinstance(process, operators.ExponentialHawkes):
        kernel = operators.ExponentialKernel(process.alpha, process.beta)
        return _HawkesNoEventIntensity(process.mu, kernel, times, past)
    if isinstance(process, operators.GeneralHawkesProcess) and isinstance(
        process.kernel, operators.ExponentialKernel
    ):
        return _HawkesNoEventIntensity(process.mu, process.kernel, times, past)
    if isinstance(process, WeibullRenewalIntensity):
        import numpyro.distributions as dist

        inter_event = dist.Weibull(
            jnp.asarray(process.scale, dtype=times.dtype),
            jnp.asarray(process.shape, dtype=times.dtype),
        )
    elif isinstance(process, operators.RenewalProcess):
        inter_event = process.inter_event_dist
    else:
        raise TypeError(
            f"{caller}: expected {_CONDITIONAL_PROCESSES}, "
            f"got {type(process).__name__}."
        )
    # t_last, or the time origin with no event yet, where the first gap starts
    last_event = jnp.max(jnp.where(past, times, 0.0), initial=0.0)
    return _RenewalNoEventIntensity(inter_event, last_event)


def _is_weibull(inter_event: Any) -> bool:
    import numpyro.distributions as dist

    return isinstance(inter_event, dist.Weibull)


#: Above this x = (a/η)^k the residual mean switches to its asymptotic series.
_WEIBULL_ASYMPTOTIC_X = 500.0


def _weibull_residual_mean(inter_event: Any, age: Array) -> Float[Array, ""]:
    # E[G − a | G > a] = η Γ(1 + 1/k) Q(1/k, x) eˣ, x = (a/η)^k
    scale, shape = inter_event.scale, inter_event.concentration
    order = 1.0 / shape
    x = (age / scale) ** shape
    # exact branch, with x kept where Q(1/k, x) eˣ neither underflows nor overflows
    x_exact = jnp.minimum(x, _WEIBULL_ASYMPTOTIC_X)
    log_q = jnp.log(jax.scipy.special.gammaincc(order, x_exact))
    exact = scale * jnp.exp(jax.scipy.special.gammaln(1.0 + order) + log_q + x_exact)
    # Γ(s, x) eˣ ≈ x^(s − 1)(1 + (s − 1)/x + (s − 1)(s − 2)/x²) for large x
    x_large = jnp.maximum(x, _WEIBULL_ASYMPTOTIC_X)
    series = 1.0 + (order - 1.0) / x_large + (order - 1.0) * (order - 2.0) / x_large**2
    asymptotic = scale * order * x_large ** (order - 1.0) * series
    return jnp.where(x < _WEIBULL_ASYMPTOTIC_X, exact, asymptotic)


def _survival_wait(
    kernel: Any, start: Array, *, n_cells: int, nodes_per_cell: int
) -> Float[Array, ""]:
    # E[Δt | t] = ∫₀^∞ exp(−Λ(t, t + s)) ds on the log-spaced survival grid
    # --- survival grid ---
    log_spaced = jnp.geomspace(MIN_WAIT, MAX_WAIT, n_cells, dtype=start.dtype)
    lags = einx.id("first, rest -> (first + rest)", jnp.zeros(1), log_spaced)

    # --- compensator ---
    # ΔΛₖ = ∫ λ(t + s) ds over cell k
    increments = jax.vmap(
        lambda low, high: expected_events(
            kernel, start + low, start + high, num_points=nodes_per_cell
        )
    )(lags[:-1], lags[1:])
    # Λ(t, t + sₖ) = Σ_{j ≤ k} ΔΛⱼ
    cumulative = einx.id(
        "first, rest -> (first + rest)", jnp.zeros(1), jnp.cumsum(increments)
    )

    # --- survival ---
    # S(sₖ) = exp(−Λ(t, t + sₖ))
    survival = jnp.exp(-cumulative)
    # ∫₀^{s_max} S(s) ds, trapezoid weights on the lags sₖ
    lag_rule = functax_quad.trapezoid(lags)
    body = integrix_rule.integrate(lag_rule, survival).value
    # λ̄ over the last decade [s_max / 10, s_max]
    last_decade = lags >= 0.1 * MAX_WAIT
    decade_start = jnp.argmax(last_decade)
    mean_rate = (cumulative[-1] - cumulative[decade_start]) / (
        lags[-1] - lags[decade_start]
    )
    # ∫_{s_max}^∞ S ds ≈ S(s_max) / λ̄
    tail = survival[-1] / mean_rate
    return body + tail


def expected_count(
    intensity: str | eqx.Module,
    t: ArrayLike,
    horizon: float,
    *,
    nodes_per_day: int = NODES_PER_DAY,
    **theta: Any,
) -> Float[Array, ""]:
    """Expected number of events in the horizon, E[N(t, t + h)] = Λ(t, t + h).

    Args:
        intensity: A registry name or a kernel instance.
        t: Start time t [days].
        horizon: Horizon h > 0 [days], a concrete number since it sets the node count.
        nodes_per_day: Quadrature density for kernels without a closed form.
        **theta: Kernel parameters, when ``intensity`` is a name.

    Returns:
        The expected count.

    Raises:
        ValueError: For a renewal or Hawkes process (see the ``conditional_``
            functions), or parameters with an instance.

    Examples:
        >>> import jax.numpy as jnp
        >>> count = expected_count("constant", 3.0, 2.0, lambda_0=1.5)
        >>> bool(jnp.allclose(count, 3.0))
        True

        A diurnal cycle integrates to its mean over a whole day:

        >>> count = expected_count(
        ...     "diurnal", 0.0, 1.0, lambda_0=2.0, amplitude=0.5, phase_hours=14.0
        ... )
        >>> bool(jnp.allclose(count, 2.0))
        True
    """
    kernel = _metric_kernel(intensity, theta, caller="expected_count")
    num_points = _quadrature_points(float(horizon), nodes_per_day)
    start = jnp.asarray(t, dtype=float)
    return expected_events(kernel, start, start + horizon, num_points=num_points)


def occurrence_probability(
    intensity: str | eqx.Module,
    t: ArrayLike,
    horizon: float,
    *,
    nodes_per_day: int = NODES_PER_DAY,
    **theta: Any,
) -> Float[Array, ""]:
    """Probability of at least one event, P(N(t, t + h) ≥ 1) = 1 − exp(−Λ(t, t + h)).

    Args:
        intensity: A registry name or a kernel instance.
        t: Start time t [days].
        horizon: Horizon h > 0 [days], a concrete number since it sets the node count.
        nodes_per_day: Quadrature density for kernels without a closed form.
        **theta: Kernel parameters, when ``intensity`` is a name.

    Returns:
        The probability.

    Raises:
        ValueError: For a renewal or Hawkes process (see the ``conditional_``
            functions), or parameters with an instance.

    Examples:
        >>> import jax.numpy as jnp
        >>> probability = occurrence_probability("constant", 0.0, 2.0, lambda_0=0.5)
        >>> bool(jnp.allclose(probability, 1.0 - jnp.exp(-1.0)))
        True
    """
    count = expected_count(intensity, t, horizon, nodes_per_day=nodes_per_day, **theta)
    # 1 − exp(−Λ), accurate for small Λ
    return -jnp.expm1(-count)


def expected_wait_time(
    intensity: str | eqx.Module,
    t: ArrayLike,
    *,
    n_cells: int = 2048,
    nodes_per_cell: int = 9,
    **theta: Any,
) -> Float[Array, ""]:
    """Expected wait until the next event, E[Δt | t] = ∫₀^∞ exp(−Λ(t, t + s)) ds.

    Exactly 1/λ₀ for :class:`~plumax.population.intensity.ConstantIntensity`, whatever
    t is.

    Algorithm:
        1. Lay out a survival grid: s = 0, then ``n_cells`` log-spaced cells up to
           ``MAX_WAIT``, so the first cells resolve short waits and the last ones long
           waits at a fixed cost.
        2. Accumulate Λ(t, t + s) cell by cell with Simpson's rule.
        3. Trapezoid the survival function S(s) = exp(−Λ(t, t + s)) over the grid.
        4. Close the tail beyond s_max with the mean rate λ̄ of the last decade,
           ∫ S ds ≈ S(s_max) / λ̄, which is exact for a constant rate.

    Late cells outgrow a diurnal cycle, which is safe because S only has weight out
    there when λ is small enough that the ripple in Λ is small too.

    Args:
        intensity: A registry name or a kernel instance.
        t: Start time t [days].
        n_cells: Log-spaced cells of the survival grid.
        nodes_per_cell: Simpson nodes of Λ inside one cell (odd).
        **theta: Kernel parameters, when ``intensity`` is a name.

    Returns:
        The expected wait [days]; infinite for λ ≡ 0.

    Raises:
        ValueError: For a renewal or Hawkes process (see the ``conditional_``
            functions), or parameters with an instance.

    Examples:
        The memoryless wait of a constant rate:

        >>> import jax.numpy as jnp
        >>> wait = expected_wait_time("constant", 7.0, lambda_0=4.0)
        >>> bool(jnp.allclose(wait, 0.25))
        True

        A diurnal source is quicker to emit near its 14:00 peak than at 02:00:

        >>> diurnal = dict(lambda_0=4.0, amplitude=3.6, phase_hours=14.0)
        >>> at_peak = expected_wait_time("diurnal", 14.0 / 24.0, **diurnal)
        >>> at_trough = expected_wait_time("diurnal", 2.0 / 24.0, **diurnal)
        >>> bool(at_peak < at_trough)
        True
    """
    kernel = _metric_kernel(intensity, theta, caller="expected_wait_time")
    start = jnp.asarray(t, dtype=float)
    if isinstance(kernel, ConstantIntensity):
        # E[Δt] = 1 / λ₀
        return 1.0 / jnp.asarray(kernel.lambda_0, dtype=start.dtype)
    return _survival_wait(kernel, start, n_cells=n_cells, nodes_per_cell=nodes_per_cell)


def conditional_occurrence_probability(
    process: eqx.Module,
    event_times: Float[ArrayLike, " event"],
    mask: Bool[ArrayLike, " event"],
    t: ArrayLike,
    horizon: ArrayLike,
) -> Float[Array, ""]:
    """Probability of an event in the horizon given the event history.

    P(N(t, t + h] ≥ 1 | H_t) = 1 − exp(−∫ₜ^(t+h) λ*(s | H_t) ds), with λ*(s | H_t)
    the intensity at s > t if no event happens in (t, s]. Until the next event λ* is
    a deterministic function of s, so the first event after t has hazard λ* and the
    integral is closed-form:

    * exponential Hawkes, λ*(s | H_t) = μ + Σ_{tᵢ ≤ t} α e^(−β(s − tᵢ)), gives
      μh + Σ_{tᵢ ≤ t} (α/β)(e^(−β(t − tᵢ)) − e^(−β(t + h − tᵢ)));
    * a renewal process with gap survival S and last event t_last gives
      1 − S(t + h − t_last) / S(t − t_last).

    ``event_times`` must be the complete history H_t, every event up to t, not
    thinned detections: an undetected event still excites a Hawkes intensity or
    resets a renewal age, so detection times give the wrong λ*. Events after t in
    the buffer are ignored. A renewal process with no event before t takes its age
    from the time origin 0, where pyrox-xtreme starts the first gap.

    Args:
        process: A pyrox-xtreme ``ExponentialHawkes`` or ``RenewalProcess``, or a
            :class:`~plumax.population.intensity.WeibullRenewalIntensity` (a
            renewal process with Weibull gaps).
        event_times: Event times tᵢ, padded, on the process's time axis [days].
        mask: True for the real events of the buffer.
        t: Time t of the outlook [days].
        horizon: Horizon h ≥ 0 [days].

    Returns:
        The probability.

    Raises:
        TypeError: For any other process.
        ImportError: Without the ``population`` extra.

    Examples:
        A Hawkes process with α = 0 is a Poisson process of rate μ:

        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.point_processes.operators import ExponentialHawkes
        >>> process = ExponentialHawkes(mu=0.5, alpha=0.0, beta=1.0, observation_window=10.0)
        >>> times, mask = jnp.array([1.0, 3.0]), jnp.array([True, True])
        >>> probability = conditional_occurrence_probability(process, times, mask, 4.0, 2.0)
        >>> bool(jnp.allclose(probability, 1.0 - jnp.exp(-1.0)))
        True

        A recharging Weibull source (k > 1) is likelier to vent the longer it waits:

        >>> from plumax.population.intensity import WeibullRenewalIntensity
        >>> source = WeibullRenewalIntensity(scale=1.0, shape=3.0)
        >>> soon = conditional_occurrence_probability(source, times, mask, 3.1, 0.1)
        >>> late = conditional_occurrence_probability(source, times, mask, 4.0, 0.1)
        >>> bool(soon < late)
        True
    """
    intensity = _no_event_intensity(
        process, event_times, mask, t, caller="conditional_occurrence_probability"
    )
    start = jnp.asarray(t, dtype=float)
    # ∫ₜ^(t+h) λ*(s | H_t) ds
    count = intensity.integrate(start, start + horizon)
    # 1 − exp(−Λ*), accurate for small Λ*
    return -jnp.expm1(-count)


def conditional_wait_time(
    process: eqx.Module,
    event_times: Float[ArrayLike, " event"],
    mask: Bool[ArrayLike, " event"],
    t: ArrayLike,
    *,
    n_cells: int = 2048,
) -> Float[Array, ""]:
    """Expected wait until the next event given the event history.

    E[Δt | H_t] = ∫₀^∞ exp(−∫ₜ^(t+u) λ*(s | H_t) ds) du, with λ*(s | H_t) the
    intensity at s > t if no event happens in (t, s] (see
    :func:`conditional_occurrence_probability` for its closed-form integral). For
    Weibull gaps it is closed-form too, E[G − a | G > a] = η Γ(1 + 1/k) Q(1/k, x) eˣ
    with age a = t − t_last and x = (a/η)^k; otherwise the outer integral runs on
    the log-spaced survival grid of :func:`expected_wait_time`, with each cell's
    compensator exact.

    ``event_times`` must be the complete history H_t, every event up to t, not
    thinned detections: an undetected event still excites a Hawkes intensity or
    resets a renewal age, so detection times give the wrong λ*.

    Args:
        process: A pyrox-xtreme ``ExponentialHawkes`` or ``RenewalProcess``, or a
            :class:`~plumax.population.intensity.WeibullRenewalIntensity`.
        event_times: Event times tᵢ, padded, on the process's time axis [days].
        mask: True for the real events of the buffer.
        t: Time t of the outlook [days].
        n_cells: Log-spaced cells of the survival grid (unused for Weibull gaps).

    Returns:
        The expected wait [days].

    Raises:
        TypeError: For any other process.
        ImportError: Without the ``population`` extra.

    Notes:
        Weibull and exponential gap laws use their exact cumulative hazard, and
        Weibull gaps their exact residual mean. Any other
        gap law of a ``RenewalProcess`` goes through pyrox-xtreme's −log(1 − F), which
        saturates where S falls below 1e-30; if that happens within the grid's
        ``MAX_WAIT`` the tail estimate divides by a zero rate and the wait comes out
        infinite.

    Examples:
        Right after an event a Hawkes source is excited, so the wait is shorter
        than its baseline 1/μ:

        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.point_processes.operators import ExponentialHawkes
        >>> process = ExponentialHawkes(mu=0.5, alpha=1.0, beta=2.0, observation_window=10.0)
        >>> times, mask = jnp.array([3.0]), jnp.array([True])
        >>> wait = conditional_wait_time(process, times, mask, 3.0)
        >>> bool(wait < 2.0)
        True
    """
    intensity = _no_event_intensity(
        process, event_times, mask, t, caller="conditional_wait_time"
    )
    start = jnp.asarray(t, dtype=float)
    if isinstance(intensity, _RenewalNoEventIntensity) and _is_weibull(
        intensity.inter_event
    ):
        return _weibull_residual_mean(
            intensity.inter_event, start - intensity.last_event
        )
    # each cell's compensator is closed-form, so one node per cell end is enough
    return _survival_wait(intensity, start, n_cells=n_cells, nodes_per_cell=3)


def _is_none(leaf: Any) -> bool:
    return leaf is None


def _poisson_draws(
    posterior: PoissonRatePosterior,
    *,
    key: PRNGKeyArray | None,
    num_samples: int,
    rate_scale: float,
) -> Float[Array, " member"]:
    if key is None:
        raise ValueError("posterior_metric: a Gamma posterior needs a key to draw.")
    # λ⁽ᵉ⁾ ~ Gamma(α, β), per unit of exposure
    shape = jnp.asarray(posterior.alpha, dtype=float)
    draws = jax.random.gamma(key, shape, (num_samples,), dtype=shape.dtype)
    return rate_scale * draws / posterior.beta


def posterior_metric(
    metric: Callable[..., Array],
    posterior: PoissonRatePosterior
    | InhomogeneousIntensityPosterior
    | TMTPPPosterior
    | eqx.Module,
    *args: Any,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
    rate_scale: float = 1.0,
    covariates: Callable[[Array], Array] | None = None,
    num_samples: int = 1000,
    key: PRNGKeyArray | None = None,
    **metric_kwargs: Any,
) -> dict[str, Array]:
    """Posterior samples of a persistency metric, and their quantiles.

    m⁽ᵉ⁾ = m(λ⁽ᵉ⁾, …) for each draw λ⁽ᵉ⁾ of the intensity, vmapped over the draws.

    The two rate posteriors of :mod:`~plumax.population.point_process` are per unit of
    their exposure, and their time and area units are the caller's, so ``rate_scale``
    turns them into events day⁻¹ (the area, times the time unit per day, when the
    exposure was area × duration).

    A process posterior, for the ``conditional_`` metrics, is the process itself with
    a leading draw axis on its parameters (``ExponentialHawkes(mu=μ⁽ᵉ⁾, …)``); its
    scalar leaves, such as the observation window, are shared by every draw.

    Args:
        metric: ``metric(kernel, *args, **metric_kwargs)``, such as
            :func:`expected_wait_time`.
        posterior: The fitted posterior, or a process with a leading draw axis on
            its parameters.
        *args: The metric's positional arguments after the intensity.
        quantiles: Quantile levels to report.
        rate_scale: Multiplier from the posterior's rate to events day⁻¹, for
            :class:`~plumax.population.point_process.PoissonRatePosterior` and
            :class:`~plumax.population.point_process.InhomogeneousIntensityPosterior`.
        covariates: z(t), the covariates of an
            :class:`~plumax.population.point_process.InhomogeneousIntensityPosterior`
            at time t, with a trailing covariate axis.
        num_samples: Draws from a Gamma posterior (the others carry their draws, so
            they ignore it).
        key: PRNG key of a Gamma posterior.
        **metric_kwargs: The metric's keyword arguments.

    Returns:
        ``{"samples": m⁽ᵉ⁾, "levels": the quantile levels, "quantiles": their values}``.

    Raises:
        ValueError: Without ``key`` for a Gamma posterior, without ``covariates``
            for a log-linear one, or for a process posterior given ``key``,
            ``covariates`` or ``rate_scale``, or with no draw axis.

    Examples:
        Wait time under a Gamma posterior on a constant rate:

        >>> import jax
        >>> from plumax.population.point_process import PoissonRatePosterior
        >>> posterior = PoissonRatePosterior(
        ...     alpha=201.0, beta=100.0, n_events=200, exposure=100.0
        ... )
        >>> result = posterior_metric(
        ...     expected_wait_time, posterior, 0.0, key=jax.random.PRNGKey(0)
        ... )
        >>> result["samples"].shape
        (1000,)
        >>> bool(result["quantiles"][0] < 0.5 < result["quantiles"][2])
        True
    """
    in_axes: Any = 0
    if isinstance(posterior, PoissonRatePosterior):
        draws = _poisson_draws(
            posterior, key=key, num_samples=num_samples, rate_scale=rate_scale
        )

        def member(draw: Array) -> Array:
            kernel = ConstantIntensity(lambda_0=draw)
            return metric(kernel, *args, **metric_kwargs)

    elif isinstance(posterior, InhomogeneousIntensityPosterior):
        if covariates is None:
            raise ValueError(
                "posterior_metric: a log-linear posterior needs covariates z(t)."
            )
        draws = (
            jnp.asarray(posterior.beta0_samples),
            jnp.asarray(posterior.beta_samples),
        )

        def member(draw: Any) -> Array:
            intercept, coefficients = draw
            kernel = _LogLinearIntensity(
                intercept, coefficients, covariates, rate_scale
            )
            return metric(kernel, *args, **metric_kwargs)

    elif isinstance(posterior, TMTPPPosterior):
        draws = {name: jnp.asarray(value) for name, value in posterior.samples.items()}

        def member(draw: Any) -> Array:
            return metric(posterior.kernel(draw), *args, **metric_kwargs)

    else:
        if key is not None or covariates is not None or rate_scale != 1.0:
            raise ValueError(
                "posterior_metric: a process posterior carries its own draws, so it "
                "takes no key, covariates or rate_scale."
            )
        draws = posterior
        # the draw axis leads every non-scalar leaf; scalar leaves are shared
        in_axes = jax.tree.map(lambda leaf: 0 if jnp.ndim(leaf) > 0 else None, draws)
        if all(axis is None for axis in jax.tree.leaves(in_axes, is_leaf=_is_none)):
            raise ValueError(
                "posterior_metric: a process posterior needs a leading draw axis on "
                "its parameters; every leaf of this one is a scalar."
            )

        def member(draw: Any) -> Array:
            return metric(draw, *args, **metric_kwargs)

    samples = jax.vmap(member, in_axes=(in_axes,))(draws)
    levels = jnp.asarray(quantiles, dtype=samples.dtype)
    return {
        "samples": samples,
        "levels": levels,
        "quantiles": jnp.quantile(samples, levels),
    }


def posterior_conditional_occurrence_probability(
    posterior: eqx.Module,
    event_times: Float[ArrayLike, " event"],
    mask: Bool[ArrayLike, " event"],
    t: ArrayLike,
    horizon: ArrayLike,
    *,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
) -> dict[str, Array]:
    """Posterior samples of :func:`conditional_occurrence_probability`.

    m⁽ᵉ⁾ = P(N(t, t + h] ≥ 1 | H_t, θ⁽ᵉ⁾) for each draw θ⁽ᵉ⁾ of the process, through
    :func:`posterior_metric`. ``event_times`` must be the complete history H_t, not
    thinned detections.

    Args:
        posterior: A process whose parameters carry a leading draw axis, such as
            ``ExponentialHawkes(mu=μ⁽ᵉ⁾, alpha=α⁽ᵉ⁾, beta=β⁽ᵉ⁾, observation_window=T)``.
        event_times: Event times tᵢ, padded [days].
        mask: True for the real events of the buffer.
        t: Time t of the outlook [days].
        horizon: Horizon h ≥ 0 [days].
        quantiles: Quantile levels to report.

    Returns:
        ``{"samples": m⁽ᵉ⁾, "levels": the quantile levels, "quantiles": their values}``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.point_processes.operators import ExponentialHawkes
        >>> draws = ExponentialHawkes(
        ...     mu=jnp.array([0.4, 0.5, 0.6]), alpha=0.5, beta=2.0, observation_window=10.0
        ... )
        >>> times, mask = jnp.array([3.0]), jnp.array([True])
        >>> result = posterior_conditional_occurrence_probability(
        ...     draws, times, mask, 3.5, 1.0
        ... )
        >>> result["samples"].shape
        (3,)
    """
    return posterior_metric(
        conditional_occurrence_probability,
        posterior,
        event_times,
        mask,
        t,
        horizon,
        quantiles=quantiles,
    )


def posterior_conditional_wait_time(
    posterior: eqx.Module,
    event_times: Float[ArrayLike, " event"],
    mask: Bool[ArrayLike, " event"],
    t: ArrayLike,
    *,
    quantiles: Sequence[float] = (0.05, 0.5, 0.95),
    n_cells: int = 2048,
) -> dict[str, Array]:
    """Posterior samples of :func:`conditional_wait_time`.

    m⁽ᵉ⁾ = E[Δt | H_t, θ⁽ᵉ⁾] for each draw θ⁽ᵉ⁾ of the process, through
    :func:`posterior_metric`. ``event_times`` must be the complete history H_t, not
    thinned detections.

    Args:
        posterior: A process whose parameters carry a leading draw axis, such as
            ``RenewalProcess(Weibull(η⁽ᵉ⁾, k⁽ᵉ⁾), observation_window=T)``.
        event_times: Event times tᵢ, padded [days].
        mask: True for the real events of the buffer.
        t: Time t of the outlook [days].
        quantiles: Quantile levels to report.
        n_cells: Log-spaced cells of the survival grid.

    Returns:
        ``{"samples": m⁽ᵉ⁾, "levels": the quantile levels, "quantiles": their values}``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro.distributions as dist
        >>> from pyrox_xtreme.point_processes.operators import RenewalProcess
        >>> gaps = dist.Weibull(jnp.array([0.8, 1.0, 1.2]), jnp.full(3, 2.0))
        >>> draws = RenewalProcess(gaps, observation_window=10.0)
        >>> times, mask = jnp.array([3.0]), jnp.array([True])
        >>> result = posterior_conditional_wait_time(draws, times, mask, 3.2)
        >>> bool(jnp.all(jnp.diff(result["samples"]) > 0))
        True
    """
    return posterior_metric(
        conditional_wait_time,
        posterior,
        event_times,
        mask,
        t,
        quantiles=quantiles,
        n_cells=n_cells,
    )
