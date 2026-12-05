"""Conditional persistency given the event history: closed forms against simulation."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import special


pytest.importorskip("pyrox_xtreme")
dist = pytest.importorskip("numpyro.distributions")

from pyrox_xtreme.point_processes.operators import (
    ExponentialHawkes,
    RenewalProcess,
)

from plumax.population.intensity import (
    ConstantIntensity,
    WeibullRenewalIntensity,
)
from plumax.population.persistency import (
    conditional_occurrence_probability,
    conditional_wait_time,
    expected_wait_time,
    occurrence_probability,
    posterior_conditional_occurrence_probability,
    posterior_conditional_wait_time,
)


# a sub-critical Hawkes source (α/β = 0.6) with four past events, and one after t
HAWKES = {"mu": 0.4, "alpha": 0.9, "beta": 1.5}
TIMES = np.array([0.5, 1.7, 2.6, 2.9, 3.4, 10.0])
MASK = np.array([True, True, True, True, True, False])
T_NOW = 3.0
HORIZON = 0.75
# a recharging Weibull source: η = 1 day, k = 2.5, age 0.1 day at t
WEIBULL = {"scale": 1.0, "shape": 2.5}
NUM_PATHS = 200_000


def _hawkes(**params: float) -> ExponentialHawkes:
    return ExponentialHawkes(observation_window=10.0, **params)


def _simulate_hawkes_first_event(seed: int) -> np.ndarray:
    # Ogata thinning of the first event after t: λ*(s | H_t) only decays until the
    # next event, so λ*(s) itself bounds the intensity ahead of s
    rng = np.random.default_rng(seed)
    past = TIMES[MASK & (TIMES <= T_NOW)]
    mu, alpha, beta = HAWKES["mu"], HAWKES["alpha"], HAWKES["beta"]

    def rate(s: np.ndarray) -> np.ndarray:
        return mu + alpha * np.exp(-beta * (s[:, None] - past)).sum(axis=1)

    current = np.full(NUM_PATHS, T_NOW)
    first = np.full(NUM_PATHS, np.nan)
    pending = np.ones(NUM_PATHS, dtype=bool)
    while pending.any():
        envelope = rate(current[pending])
        proposal = current[pending] + rng.exponential(1.0 / envelope)
        accept = rng.uniform(size=proposal.size) * envelope <= rate(proposal)
        index = np.flatnonzero(pending)
        first[index[accept]] = proposal[accept]
        current[index] = proposal
        pending[index[accept]] = False
    return first - T_NOW


def _simulate_weibull_wait(seed: int, age: float) -> np.ndarray:
    # the next gap G ~ Weibull(η, k) given G > age, by rejection; the wait is G − age
    rng = np.random.default_rng(seed)
    gaps = np.full(NUM_PATHS, -1.0)
    pending = np.ones(NUM_PATHS, dtype=bool)
    while pending.any():
        draws = WEIBULL["scale"] * rng.weibull(WEIBULL["shape"], size=pending.sum())
        index = np.flatnonzero(pending)
        kept = draws > age
        gaps[index[kept]] = draws[kept]
        pending[index[kept]] = False
    return gaps - age


def _assert_within_standard_error(closed_form, samples, *, z: float = 4.0) -> None:
    error = samples.std(ddof=1) / math.sqrt(samples.size)
    assert abs(float(closed_form) - samples.mean()) < z * error


def test_hawkes_matches_forward_simulation():
    process = _hawkes(**HAWKES)
    waits = _simulate_hawkes_first_event(seed=0)
    probability = conditional_occurrence_probability(
        process, TIMES, MASK, T_NOW, HORIZON
    )
    wait = conditional_wait_time(process, TIMES, MASK, T_NOW)
    _assert_within_standard_error(probability, (waits <= HORIZON).astype(float))
    _assert_within_standard_error(wait, waits)


def test_weibull_renewal_matches_forward_simulation():
    source = WeibullRenewalIntensity(**WEIBULL)
    age = T_NOW - 2.9
    waits = _simulate_weibull_wait(seed=1, age=age)
    probability = conditional_occurrence_probability(
        source, TIMES, MASK, T_NOW, HORIZON
    )
    wait = conditional_wait_time(source, TIMES, MASK, T_NOW)
    _assert_within_standard_error(probability, (waits <= HORIZON).astype(float))
    _assert_within_standard_error(wait, waits)


def test_weibull_wait_matches_incomplete_gamma():
    # E[G − a | G > a] = η Γ(1 + 1/k) Q(1/k, x) eˣ, x = (a/η)^k
    eta, k = WEIBULL["scale"], WEIBULL["shape"]
    age = 0.4
    x = (age / eta) ** k
    exact = eta * math.gamma(1 + 1 / k) * special.gammaincc(1 / k, x) * math.exp(x)
    wait = conditional_wait_time(
        WeibullRenewalIntensity(**WEIBULL), np.array([1.0]), np.array([True]), 1.0 + age
    )
    np.testing.assert_allclose(wait, exact, rtol=1e-4)


def test_weibull_probability_is_the_survival_ratio():
    # 1 − S(a + h) / S(a), S(a) = exp(−(a/η)^k)
    eta, k = WEIBULL["scale"], WEIBULL["shape"]
    age = T_NOW - 2.9
    exact = 1.0 - math.exp(-(((age + HORIZON) / eta) ** k) + (age / eta) ** k)
    for process in (
        WeibullRenewalIntensity(**WEIBULL),
        RenewalProcess(dist.Weibull(eta, k), observation_window=10.0),
    ):
        probability = conditional_occurrence_probability(
            process, TIMES, MASK, T_NOW, HORIZON
        )
        np.testing.assert_allclose(probability, exact, rtol=1e-12)


def test_hawkes_without_excitation_is_the_poisson_metric():
    process = _hawkes(mu=HAWKES["mu"], alpha=0.0, beta=HAWKES["beta"])
    probability = conditional_occurrence_probability(
        process, TIMES, MASK, T_NOW, HORIZON
    )
    poisson = occurrence_probability("constant", T_NOW, HORIZON, lambda_0=HAWKES["mu"])
    np.testing.assert_allclose(probability, poisson, rtol=1e-12)
    wait = conditional_wait_time(process, TIMES, MASK, T_NOW)
    poisson_wait = expected_wait_time("constant", T_NOW, lambda_0=HAWKES["mu"])
    np.testing.assert_allclose(wait, poisson_wait, rtol=1e-4)


def test_exponential_renewal_is_memoryless():
    rate = 0.8
    process = RenewalProcess(dist.Exponential(rate), observation_window=10.0)
    probability = conditional_occurrence_probability(
        process, TIMES, MASK, T_NOW, HORIZON
    )
    np.testing.assert_allclose(probability, -math.expm1(-rate * HORIZON), rtol=1e-10)
    wait = conditional_wait_time(process, TIMES, MASK, T_NOW)
    np.testing.assert_allclose(wait, 1.0 / rate, rtol=1e-4)


def test_events_after_t_are_ignored():
    process = _hawkes(**HAWKES)
    past_only = MASK & (TIMES <= T_NOW)
    for source in (process, WeibullRenewalIntensity(**WEIBULL)):
        with_future = conditional_occurrence_probability(
            source, TIMES, MASK, T_NOW, HORIZON
        )
        without = conditional_occurrence_probability(
            source, TIMES, past_only, T_NOW, HORIZON
        )
        np.testing.assert_array_equal(with_future, without)


def test_posterior_occurrence_probability_maps_over_the_draws():
    mu = jnp.array([0.3, 0.4, 0.5])
    draws = _hawkes(mu=mu, alpha=HAWKES["alpha"], beta=HAWKES["beta"])
    result = posterior_conditional_occurrence_probability(
        draws, TIMES, MASK, T_NOW, HORIZON
    )
    each = [
        conditional_occurrence_probability(
            _hawkes(mu=value, alpha=HAWKES["alpha"], beta=HAWKES["beta"]),
            TIMES,
            MASK,
            T_NOW,
            HORIZON,
        )
        for value in mu
    ]
    np.testing.assert_allclose(result["samples"], each, rtol=1e-12)


@pytest.mark.slow
def test_posterior_wait_time_maps_over_the_draws():
    scale = jnp.array([0.8, 1.0])
    gaps = dist.Weibull(scale, jnp.full(2, 2.5))
    sources = RenewalProcess(gaps, observation_window=10.0)
    waits = posterior_conditional_wait_time(sources, TIMES, MASK, T_NOW)["samples"]
    each = [
        conditional_wait_time(
            WeibullRenewalIntensity(scale=value, shape=2.5), TIMES, MASK, T_NOW
        )
        for value in scale
    ]
    np.testing.assert_allclose(waits, each, rtol=1e-12)


def test_unconditional_metrics_point_to_the_conditional_ones():
    with pytest.raises(ValueError, match="conditional_occurrence_probability"):
        occurrence_probability(_hawkes(**HAWKES), T_NOW, HORIZON)
    with pytest.raises(ValueError, match="conditional_wait_time"):
        expected_wait_time("weibull_renewal", 0.0, scale=1.0, shape=1.5)


def test_other_processes_are_rejected():
    with pytest.raises(TypeError, match="ExponentialHawkes or RenewalProcess"):
        conditional_wait_time(ConstantIntensity(1.0), TIMES, MASK, T_NOW)
