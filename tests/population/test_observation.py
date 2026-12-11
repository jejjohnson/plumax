"""OverpassObservation: p(observation at an overpass | hidden state of an on–off source).

The oracles are the definition of the outcome probabilities (rows of a valid
overpass sum to one over detection and non-detection), the normalisation of the
detected-rate density f(Q̂ | i) by quadrature, and a simulation of the
generative story (a false positive or a real detection) against P(d = 1 | i).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from plumax.population import (
    LogLogisticPOD,
    OverpassObservation,
    record_log_obs_probs,
    record_obs_probs,
)
from plumax.population.marks import LognormalMark
from plumax.population.pod import ConcentrationProxyPOD


LEVELS_KG_H = jnp.array([500.0, 1500.0, 4000.0])
FP_MU, FP_SIGMA = jnp.log(800.0), 1.2


def rate_density(q):
    """g, a lognormal population rate density (the documented example)."""
    return jnp.exp(LognormalMark().log_prob(q, mu=FP_MU, sigma=FP_SIGMA))


def make_observation(alpha=0.02, sigma_r=0.55, pod=None):
    pod = LogLogisticPOD(beta_0=-9.7, beta_1=1.6) if pod is None else pod
    return OverpassObservation(
        pod=pod,
        false_positive_rate=alpha,
        retrieval_log_sd=sigma_r,
        false_positive_rate_density=rate_density,
    )


class _CertainPOD:
    """p_d ≡ 1, whatever the flux."""

    def __call__(self, Q):
        return jnp.ones_like(Q)


def test_invalid_overpasses_give_rows_of_ones():
    emit = make_observation()
    valid = jnp.array([False, False, True])
    detected = jnp.array([True, False, True])
    rate = jnp.array([900.0, jnp.nan, 2100.0])
    obs = emit.obs_probs(LEVELS_KG_H, valid, detected, rate)
    assert obs.shape == (3, 4)
    np.testing.assert_array_equal(np.asarray(obs[:2]), 1.0)
    assert np.all(np.isfinite(np.asarray(obs)))


def test_no_false_positives_and_certain_pod_rule_out_states():
    """α = 0, p_d ≡ 1: a detection rules out off, a miss rules out every on state."""
    emit = make_observation(alpha=0.0, pod=_CertainPOD())
    valid = jnp.array([True, True])
    detected = jnp.array([True, False])
    obs = np.asarray(
        emit.obs_probs(LEVELS_KG_H, valid, detected, jnp.array([1000.0, 0.0]))
    )
    # 0 before the clip at 1e-12 (times g(Q̂) ≲ 1e-3 for the detection)
    assert obs[0, 0] <= 1e-12
    np.testing.assert_array_less(obs[1, 1:], 1.1e-12)
    # the other outcomes keep their probability
    assert obs[1, 0] == pytest.approx(1.0)
    assert np.all(obs[0, 1:] > 1e-6)
    log_obs = emit.log_obs_probs(LEVELS_KG_H, valid, detected, jnp.array([1000.0, 0.0]))
    assert np.all(np.isfinite(np.asarray(log_obs)))


def test_detection_and_miss_sum_to_one_in_every_state():
    pod = ConcentrationProxyPOD(beta_0=-3.0, beta_1=1.5)
    emit = make_observation(pod=pod)
    n = 6
    covariates = {"U": jnp.linspace(1.0, 8.0, n), "p": jnp.full(n, 30.0)}
    p_hit = emit.detection_probs(LEVELS_KG_H, n, covariates)
    miss = emit.obs_probs(
        LEVELS_KG_H, jnp.ones(n, bool), jnp.zeros(n, bool), jnp.zeros(n), covariates
    )
    np.testing.assert_allclose(np.asarray(p_hit + miss), 1.0, rtol=0, atol=1e-14)
    # off: α alone; on: α + (1 − α) p_d
    alpha = float(emit.false_positive_rate)
    np.testing.assert_allclose(np.asarray(p_hit[:, 0]), alpha)
    q = np.asarray(LEVELS_KG_H)[None]
    p_d = np.asarray(
        pod(jnp.asarray(q), covariates["U"][:, None], covariates["p"][:, None])
    )
    np.testing.assert_allclose(
        np.asarray(p_hit[:, 1:]), alpha + (1 - alpha) * p_d, rtol=1e-12
    )


def test_detected_rate_density_integrates_to_one():
    """∫ f(Q̂ | i) dQ̂ = 1 in each state, by the trapezoid rule in log Q̂."""
    emit = make_observation()
    log_q = jnp.linspace(jnp.log(1e-2), jnp.log(1e7), 40001)
    q = jnp.exp(log_q)
    n = q.shape[0]
    hit = emit.obs_probs(LEVELS_KG_H, jnp.ones(n, bool), jnp.ones(n, bool), q)
    p_hit = emit.detection_probs(LEVELS_KG_H, n)
    f = hit / p_hit  # f(Q̂ | i), (n, S+1)
    integrand = np.asarray(f) * np.asarray(q)[:, None]  # dQ̂ = Q̂ d ln Q̂
    total = np.trapezoid(integrand, np.asarray(log_q), axis=0)
    np.testing.assert_allclose(total, 1.0, atol=1e-6)


def test_simulated_detection_frequency_matches_the_model():
    """10⁵ overpasses per state: a false positive or a real detection, within 3σ."""
    pod = LogLogisticPOD(beta_0=-9.7, beta_1=1.6)
    emit = make_observation(alpha=0.05, pod=pod)
    n = 100_000
    p_hit = np.asarray(emit.detection_probs(LEVELS_KG_H, 1))[0]
    k_fp, k_real = jr.split(jr.key(0))
    false_positive = jr.bernoulli(k_fp, 0.05, (n, 4))
    q_tot = jnp.concatenate([jnp.zeros(1), LEVELS_KG_H])
    p_real = jnp.where(q_tot > 0, pod(jnp.where(q_tot > 0, q_tot, 1.0)), 0.0)
    real = jr.uniform(k_real, (n, 4)) < p_real
    frequency = np.asarray(jnp.mean(false_positive | real, axis=0))
    sd = np.sqrt(p_hit * (1 - p_hit) / n)
    np.testing.assert_array_less(np.abs(frequency - p_hit), 3 * sd)


def test_nan_rates_of_undetected_overpasses_keep_gradients_finite():
    emit = make_observation()
    valid = jnp.array([True, True, False, True])
    detected = jnp.array([True, False, True, False])
    rate = jnp.array([1200.0, jnp.nan, jnp.nan, jnp.nan])

    def total(alpha, sigma_r):
        model = make_observation(alpha=alpha, sigma_r=sigma_r)
        return jnp.sum(model.log_obs_probs(LEVELS_KG_H, valid, detected, rate))

    grads = jax.jit(jax.grad(total, argnums=(0, 1)))(0.02, 0.55)
    assert all(np.isfinite(float(g)) for g in grads)
    assert np.all(
        np.isfinite(np.asarray(emit.obs_probs(LEVELS_KG_H, valid, detected, rate)))
    )


def test_jit_vmap_and_grad():
    """jit and vmap over sources match a loop; grad in α and σ_r matches finite differences."""
    n_sources, n = 3, 5
    keys = jr.split(jr.key(1), n_sources)
    valid = jax.vmap(lambda k: jr.bernoulli(k, 0.7, (n,)))(keys)
    detected = jax.vmap(lambda k: jr.bernoulli(jr.fold_in(k, 1), 0.5, (n,)))(keys)
    rate = jax.vmap(lambda k: jnp.exp(6.5 + jr.normal(jr.fold_in(k, 2), (n,))))(keys)
    emit = make_observation()

    batched = jax.jit(
        jax.vmap(lambda v, d, q: emit.log_obs_probs(LEVELS_KG_H, v, d, q))
    )(valid, detected, rate)
    looped = jnp.stack(
        [
            emit.log_obs_probs(LEVELS_KG_H, valid[i], detected[i], rate[i])
            for i in range(n_sources)
        ]
    )
    np.testing.assert_allclose(np.asarray(batched), np.asarray(looped), rtol=1e-12)

    @jax.jit
    def total(params):
        alpha, sigma_r = params
        model = make_observation(alpha=alpha, sigma_r=sigma_r)
        return jnp.sum(model.log_obs_probs(LEVELS_KG_H, valid[0], detected[0], rate[0]))

    params = jnp.array([0.02, 0.55])
    grad = np.asarray(jax.grad(total)(params))
    step = 1e-6
    for i in range(2):
        shift = jnp.zeros(2).at[i].set(step)
        fd = (total(params + shift) - total(params - shift)) / (2 * step)
        np.testing.assert_allclose(grad[i], float(fd), rtol=1e-6, atol=1e-8)


def test_record_obs_probs_takes_each_rows_sensor():
    pod = LogLogisticPOD(beta_0=-9.7, beta_1=1.6)
    proxy = ConcentrationProxyPOD(beta_0=-3.0, beta_1=1.5)
    fine = make_observation(alpha=0.01, sigma_r=0.3, pod=pod)
    coarse = make_observation(alpha=0.05, sigma_r=0.6, pod=proxy)
    sensor_of = ["fine", "coarse", "coarse", "fine"]
    valid = jnp.array([True, True, False, True])
    detected = jnp.array([True, True, False, False])
    rate = jnp.array([900.0, 2100.0, jnp.nan, jnp.nan])
    covariates = {"coarse": {"U": jnp.full(4, 3.0), "p": jnp.full(4, 300.0)}}
    obs = record_obs_probs(
        {"fine": fine, "coarse": coarse},
        sensor_of,
        LEVELS_KG_H,
        valid,
        detected,
        rate,
        covariates,
    )
    by_fine = fine.obs_probs(LEVELS_KG_H, valid, detected, rate)
    by_coarse = coarse.obs_probs(
        LEVELS_KG_H, valid, detected, rate, covariates["coarse"]
    )
    expected = jnp.stack([by_fine[0], by_coarse[1], by_coarse[2], by_fine[3]])
    np.testing.assert_allclose(np.asarray(obs), np.asarray(expected), rtol=1e-12)
    log_obs = record_log_obs_probs(
        {"fine": fine, "coarse": coarse},
        sensor_of,
        LEVELS_KG_H,
        valid,
        detected,
        rate,
        covariates,
    )
    np.testing.assert_allclose(
        np.asarray(jnp.exp(log_obs)), np.asarray(obs), rtol=1e-12
    )


@pytest.mark.parametrize(
    ("sensor_of", "match"),
    [(["fine", "radar"], "not in sensors"), (["fine"], "2 overpasses")],
)
def test_record_obs_probs_rejects_bad_sensor_lists(sensor_of, match):
    with pytest.raises(ValueError, match=match):
        record_obs_probs(
            {"fine": make_observation()},
            sensor_of,
            LEVELS_KG_H,
            jnp.ones(2, bool),
            jnp.zeros(2, bool),
            jnp.zeros(2),
        )
