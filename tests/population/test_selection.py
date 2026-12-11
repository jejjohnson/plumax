"""Selection-corrected likelihoods of an overpass record of an on–off source.

The oracles are the brute-force sum over every hidden path of a short record
(3⁴ paths, in float64), the definition of each conditional probability as a
ratio of two such sums, and two statistical checks (validation tier): the
coverage of the duty cycle by NUTS on records each conditioned on its
discovery (Gate P of jejjohnson/geostack#426, decided in #490), and the bias
of a naive fit against the corrected one on a catalogue of sources detected at
least once.
"""

from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.linalg import expm


pytest.importorskip("pyrox_xtreme")

from pyrox_xtreme.point_processes import OnOffRateSource

from plumax.population import (
    LogLogisticPOD,
    OverpassObservation,
    log_prob_given_detected,
    log_prob_given_discovery,
)
from plumax.population.marks import LognormalMark


# ------------------------------------------------------------------
# Shared model: three held levels, a log-logistic POD, 1 % false positives
# ------------------------------------------------------------------

LEVEL_PROBS = (0.5, 0.3, 0.2)
LEVELS_KG_H = (500.0, 1500.0, 4000.0)
# logit p_d = β₀ + β₁ ln Q: p_d ≈ 0.60, 0.90, 0.98 at the three levels
POD = LogLogisticPOD(beta_0=-9.73, beta_1=1.631)
FALSE_POSITIVE_RATE = 0.01
RETRIEVAL_LOG_SD = 0.55
FP_MU, FP_SIGMA = float(np.log(800.0)), 1.2
REVISIT_DAYS, VALID_FRACTION = 2.5, 0.6


def rate_density(q):
    """g, a lognormal population rate density (the documented example)."""
    return jnp.exp(LognormalMark().log_prob(q, mu=FP_MU, sigma=FP_SIGMA))


EMIT = OverpassObservation(POD, FALSE_POSITIVE_RATE, RETRIEVAL_LOG_SD, rate_density)


def make_source(a, b, w=LEVEL_PROBS, q=LEVELS_KG_H) -> OnOffRateSource:
    return OnOffRateSource(a, b, jnp.asarray(w), jnp.asarray(q))


def simulate_record(key, source, times):
    """One unselected record: hidden states, then each overpass's outcome.

    A valid overpass reports a false positive with probability α (rate drawn
    from g); otherwise an on source is detected with probability p_d(Q_s) and
    its rate retrieved with log-normal error σ_r.
    """
    k_state, k_valid, k_fp, k_real, k_err, k_fp_rate = jr.split(key, 6)
    n = times.shape[0]
    levels = source.levels_kg_h
    states = source.simulate(k_state, times)
    on = states > 0
    level = levels[jnp.maximum(states - 1, 0)]
    valid = jr.bernoulli(k_valid, VALID_FRACTION, (n,))
    false_positive = jr.bernoulli(k_fp, FALSE_POSITIVE_RATE, (n,))
    real = on & (jr.uniform(k_real, (n,)) < POD(level))
    detected = valid & (false_positive | real)
    real_rate = level * jnp.exp(RETRIEVAL_LOG_SD * jr.normal(k_err, (n,)))
    fp_rate = jnp.exp(FP_MU + FP_SIGMA * jr.normal(k_fp_rate, (n,)))
    rate = jnp.where(false_positive, fp_rate, real_rate)
    return valid, detected, rate


# Compiled once per shape: eager dispatch of the filter costs seconds.
given_discovery = jax.jit(log_prob_given_discovery)
given_detected = jax.jit(log_prob_given_detected)


# ------------------------------------------------------------------
# Brute force over hidden paths
# ------------------------------------------------------------------


def numpy_generator(a, b, w) -> np.ndarray:
    w = np.asarray(w, dtype=np.float64)
    g = np.zeros((w.size + 1, w.size + 1))
    g[0, 1:] = a * w
    g[1:, 0] = b
    return g - np.diag(g.sum(axis=1))


def brute_force_prob(a, b, w, times, obs) -> float:
    """Σ over every hidden path of π[z₁] e₁[z₁] ∏ P(Δt)[z, z'] e_k[z_k], in float64."""
    g = numpy_generator(a, b, w)
    pi = np.concatenate([[b], a * np.asarray(w)]) / (a + b)
    steps = [expm(g * dt) for dt in np.diff(np.asarray(times, dtype=np.float64))]
    obs = np.asarray(obs, dtype=np.float64)
    n, m = obs.shape
    total = 0.0
    for path in itertools.product(range(m), repeat=n):
        p = pi[path[0]] * obs[0, path[0]]
        for k in range(1, n):
            p *= steps[k - 1][path[k - 1], path[k]] * obs[k, path[k]]
        total += p
    return total


A2, B2, W2 = 1 / 6, 1 / 2, (0.6, 0.4)
LEVELS2 = (600.0, 2500.0)


@jax.jit
def short_record(seed):
    """n = 4 overpasses, S = 2: detections, a miss and a cloudy look."""
    gaps = 2.5 * jr.uniform(jr.key(seed), (4,), minval=0.2, maxval=1.8)
    times = jnp.cumsum(gaps)
    valid = jnp.array([True, True, False, True])
    detected = jnp.array([True, False, False, True])
    rate = jnp.array([700.0, jnp.nan, jnp.nan, 1900.0 + 100.0 * seed])
    obs = EMIT.obs_probs(jnp.asarray(LEVELS2), valid, detected, rate)
    miss = EMIT.obs_probs(jnp.asarray(LEVELS2), valid, jnp.zeros(4, bool), rate)
    return times, valid, detected, obs, miss


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("discovery", [0, 3])
def test_given_discovery_matches_brute_force(seed, discovery):
    """p(obs) / p(obs_d), both summed over all 3⁴ paths, to 1e-10 in float64."""
    assert jnp.zeros(()).dtype == jnp.float64
    source = make_source(A2, B2, W2, LEVELS2)
    times, _, detected, obs, _ = short_record(seed)
    mask = jnp.ones(4, bool)
    got = float(
        given_discovery(
            source, times, obs, mask, discovery_index=discovery, detected=detected
        )
    )
    only_discovery = np.ones_like(np.asarray(obs))
    only_discovery[discovery] = np.asarray(obs[discovery])
    ref = np.log(brute_force_prob(A2, B2, W2, times, obs)) - np.log(
        brute_force_prob(A2, B2, W2, times, only_discovery)
    )
    assert abs(got - ref) <= 1e-10 * abs(ref)


def test_first_look_discovery_starts_the_filter_at_the_discovery_state():
    """At d = 0 it is Σ_{k ≥ 1} log c_k from φ₀ = π diag(e₀) / (π e₀)."""
    source = make_source(A2, B2, W2, LEVELS2)
    times, _, _, obs, _ = short_record(0)
    mask = jnp.ones(4, bool)
    pi = source.stationary_state_probs()
    phi0 = pi * obs[0] / jnp.sum(pi * obs[0])
    rest = jax.jit(lambda s: s.log_prob(times, obs.at[0].set(1.0), mask, initial=phi0))(
        source
    )
    got = given_discovery(source, times, obs, mask, discovery_index=0)
    np.testing.assert_allclose(float(got), float(rest), rtol=1e-12)


@pytest.mark.parametrize("seed", range(3))
def test_given_detected_matches_brute_force(seed):
    """p(obs) / (1 − P(no detection)), both summed over all 3⁴ paths, to 1e-10."""
    source = make_source(A2, B2, W2, LEVELS2)
    times, _, _, obs, miss = short_record(seed)
    mask = jnp.ones(4, bool)
    got = float(given_detected(source, times, obs, miss, mask))
    p_none = brute_force_prob(A2, B2, W2, times, miss)
    ref = np.log(brute_force_prob(A2, B2, W2, times, obs)) - np.log1p(-p_none)
    assert abs(got - ref) <= 1e-10 * abs(ref)


@pytest.mark.parametrize(
    ("discovery", "use_flags"),
    [(2, False), (1, True), (-1, False), (4, False), (5, False)],
    ids=["invalid", "not-detected", "negative", "masked", "out-of-range"],
)
def test_discovery_must_be_a_valid_detected_overpass(discovery, use_flags):
    """Moving the discovery to the cloudy look (2), a miss, padding or out of range is refused."""
    source = make_source(A2, B2, W2, LEVELS2)
    times, _, detected, obs, _ = short_record(0)
    # pad to 5 with a masked slot
    times = jnp.append(times, times[-1] + 2.5)
    obs = jnp.concatenate([obs, jnp.ones((1, 3))])
    detected = jnp.append(detected, True)
    mask = jnp.array([True, True, True, True, False])
    with pytest.raises(ValueError, match="discovery_index"):
        log_prob_given_discovery(
            source,
            times,
            obs,
            mask,
            discovery_index=discovery,
            detected=detected if use_flags else None,
        )


def test_discovery_check_runs_under_jit():
    source = make_source(A2, B2, W2, LEVELS2)
    times, _, _, obs, _ = short_record(0)
    mask = jnp.ones(4, bool)

    @jax.jit
    def conditional(index):
        return log_prob_given_discovery(source, times, obs, mask, discovery_index=index)

    assert np.isfinite(float(conditional(3)))
    with pytest.raises(Exception, match="discovery_index"):
        jax.block_until_ready(conditional(2))


def test_record_of_only_the_discovery_gives_zero():
    source = make_source(A2, B2, W2, LEVELS2)
    times, _, _, obs, _ = short_record(0)
    mask = jnp.array([False, False, False, True])
    got = given_discovery(source, times, obs, mask, discovery_index=3)
    assert float(got) == pytest.approx(0.0, abs=1e-14)


def test_selection_hardly_matters_for_a_persistent_visible_source():
    """POD ≈ 1 and π_on ≈ 1: P(≥ 1 detection) ≈ 1, so the correction tends to 0."""
    certain = OverpassObservation(
        LogLogisticPOD(beta_0=-20.0, beta_1=10.0), 1e-6, 0.3, rate_density
    )
    source = make_source(100.0, 0.01)
    n = 12
    times = jnp.arange(n) * 2.5
    valid = jnp.ones(n, bool)
    rate = jnp.full(n, 1500.0)
    mask = jnp.ones(n, bool)

    @jax.jit
    def correction(source):
        obs = certain.obs_probs(source.levels_kg_h, valid, valid, rate)
        miss = certain.obs_probs(source.levels_kg_h, valid, ~valid, rate)
        corrected = log_prob_given_detected(source, times, obs, miss, mask)
        return corrected - source.log_prob(times, obs, mask)

    correction = correction(source)
    assert abs(float(correction)) < 1e-10


def test_undetectable_record_is_minus_inf():
    source = make_source(A2, B2, W2, LEVELS2)
    times, _, _, _, _ = short_record(0)
    ones = jnp.ones((4, 3))
    got = given_detected(source, times, ones, ones, jnp.ones(4, bool))
    assert float(got) == -np.inf


def test_vmap_over_padded_records_matches_a_loop():
    source = make_source(A2, B2, W2, LEVELS2)
    records = [short_record(seed) for seed in range(3)]
    times = jnp.stack([r[0] for r in records])
    obs = jnp.stack([r[3] for r in records])
    miss = jnp.stack([r[4] for r in records])
    mask = jnp.array([[True] * 4, [True] * 3 + [False], [True] * 2 + [False] * 2])
    index = jnp.array([3, 0, 1])
    # record 2 keeps looks 0 and 1; its look 1 is a miss, so discover at 0 there
    index = index.at[2].set(0)

    discovery = jax.jit(
        jax.vmap(
            lambda t, e, m, d: log_prob_given_discovery(
                source, t, e, m, discovery_index=d
            )
        )
    )(times, obs, mask, index)
    detected = jax.jit(
        jax.vmap(lambda t, e, e0, m: log_prob_given_detected(source, t, e, e0, m))
    )(times, obs, miss, mask)
    for i in range(3):
        np.testing.assert_allclose(
            float(discovery[i]),
            float(
                log_prob_given_discovery(
                    source, times[i], obs[i], mask[i], discovery_index=int(index[i])
                )
            ),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            float(detected[i]),
            float(log_prob_given_detected(source, times[i], obs[i], miss[i], mask[i])),
            rtol=1e-12,
        )


# ------------------------------------------------------------------
# Gate P (jejjohnson/geostack#426, decided in #490): coverage of π_on by NUTS
# ------------------------------------------------------------------

A, B = 1 / 18, 1 / 2
N_RECORDS, N_WARMUP, N_SAMPLES = 60, 400, 400
YEAR_LOOKS = 146  # 365 days at a 2.5-day revisit
MAX_BACKFILL = 36  # the discovery falls in the first 90 days of the record


def discovered_records(key, source, times, n_records, n_candidates):
    """Records each conditioned on its discovery, by rejection.

    Each candidate record gets a discovery look d drawn uniformly from the
    first ``MAX_BACKFILL`` overpasses, independently of the data; a candidate is
    kept when look d is a valid detection. The kept records are draws from
    p(record | detection at d), and the looks before d are a backfill.
    """
    k_index, k_record = jr.split(key)
    index = jr.randint(k_index, (n_candidates,), 0, MAX_BACKFILL)
    valid, detected, rate = jax.vmap(lambda k: simulate_record(k, source, times))(
        jr.split(k_record, n_candidates)
    )
    kept = np.flatnonzero(
        np.asarray(jnp.take_along_axis(detected, index[:, None], axis=1))[:, 0]
    )
    assert kept.size >= n_records, "too few discovered records; draw more candidates"
    kept = kept[:n_records]
    obs = jax.vmap(lambda v, d, q: EMIT.obs_probs(source.levels_kg_h, v, d, q))(
        valid[kept], detected[kept], rate[kept]
    )
    return obs, detected[kept], index[kept]


def fit_duty_cycle(model, times, obs, mask, extra, n_warmup, n_samples, seed=1):
    """π_on draws of each record: NumPyro's functional NUTS, vmap-ed over the records."""
    from numpyro.infer import init_to_median
    from numpyro.infer.hmc import hmc
    from numpyro.infer.util import initialize_model

    first = jax.tree.map(lambda x: x[0], (obs, mask, extra))
    init, potential_gen, postprocess_gen, _ = initialize_model(
        jr.key(0),
        model,
        model_args=(times, *first),
        dynamic_args=True,
        init_strategy=init_to_median,
    )
    init_kernel, sample_kernel = hmc(potential_fn_gen=potential_gen, algo="NUTS")

    def fit(key, record_obs, record_mask, record_extra):
        args = (times, record_obs, record_mask, record_extra)
        state = init_kernel(
            init.z, n_warmup, dense_mass=True, model_args=args, rng_key=key
        )

        def step(state, _):
            state = sample_kernel(state, model_args=args)
            return state, state.z

        _, draws = jax.lax.scan(step, state, None, length=n_warmup + n_samples)
        draws = jax.tree.map(lambda x: x[n_warmup:], draws)
        values = jax.vmap(postprocess_gen(*args))(draws)
        return values["a"] / (values["a"] + values["b"])

    keys = jr.split(jr.key(seed), obs.shape[0])
    return jax.jit(jax.vmap(fit))(keys, obs, mask, extra)


def onoff_priors():
    import numpyro
    import numpyro.distributions as dist

    a = numpyro.sample("a", dist.LogNormal(jnp.log(A), 1.0))
    b = numpyro.sample("b", dist.LogNormal(jnp.log(B), 1.0))
    w = numpyro.sample("w", dist.Dirichlet(jnp.ones(len(LEVEL_PROBS))))
    return make_source(a, b, w)


def discovery_model(times, obs, mask, discovery):
    import numpyro

    source = onoff_priors()
    index, detected = discovery
    numpyro.factor(
        "log_lik",
        log_prob_given_discovery(
            source, times, obs, mask, discovery_index=index, detected=detected
        ),
    )


@pytest.mark.validation
def test_gate_p_coverage_of_the_duty_cycle_given_discovery():
    """90 % intervals on π_on cover the truth in at least 50 of 60 discovered records.

    Each record is a year of overpasses every 2.5 days, 60 % valid, kept only
    when its discovery look (in the first 90 days) is a valid detection, and
    fitted with the likelihood conditioned on that discovery. At nominal
    coverage the count is Binomial(60, 0.9), mean 54, sd 2.3. The first run
    (seed 2026) covered 51 of 60.
    """
    truth = make_source(A, B)
    times = jnp.arange(YEAR_LOOKS) * REVISIT_DAYS
    obs, detected, index = discovered_records(
        jr.key(2026), truth, times, N_RECORDS, 2000
    )
    mask = jnp.ones((N_RECORDS, YEAR_LOOKS), dtype=bool)
    pi_on = fit_duty_cycle(
        discovery_model, times, obs, mask, (index, detected), N_WARMUP, N_SAMPLES
    )
    lo, hi = jnp.quantile(pi_on, jnp.array([0.05, 0.95]), axis=1)
    truth_on = A / (A + B)
    covered = int(jnp.sum((lo <= truth_on) & (hi >= truth_on)))
    print(
        f"Gate P: 90 % intervals on π_on cover {truth_on:.3f} in {covered} of {N_RECORDS}"
    )
    assert covered >= 50, f"90 % intervals covered π_on in {covered} of {N_RECORDS}"


# ------------------------------------------------------------------
# Bias of a naive fit on a catalogue of sources detected at least once
# ------------------------------------------------------------------

N_SOURCES = 200
BIAS_ON = 0.3
BIAS_A, BIAS_B = BIAS_ON / (1 - BIAS_ON) * 0.5, 0.5
BIAS_LOOKS = 4  # 10 days of overpasses: short enough that selection matters


def _pooled_posterior(log_lik_fn, times, obs, miss, mask, seed):
    """Posterior mean and 90 % interval of π_on from one NUTS chain over every source."""
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    def model():
        a = numpyro.sample("a", dist.LogNormal(jnp.log(BIAS_A), 1.0))
        b = numpyro.sample("b", dist.LogNormal(jnp.log(BIAS_B), 1.0))
        w = numpyro.sample("w", dist.Dirichlet(jnp.ones(len(LEVEL_PROBS))))
        source = make_source(a, b, w)
        per_source = jax.vmap(lambda e, e0, m: log_lik_fn(source, times, e, e0, m))(
            obs, miss, mask
        )
        numpyro.factor("log_lik", jnp.sum(per_source))

    mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=1000, progress_bar=False)
    mcmc.run(jr.key(seed))
    draws = mcmc.get_samples()
    pi_on = draws["a"] / (draws["a"] + draws["b"])
    lo, hi = jnp.quantile(pi_on, jnp.array([0.05, 0.95]))
    return float(jnp.mean(pi_on)), float(lo), float(hi)


@pytest.mark.validation
def test_corrected_fit_removes_the_selection_bias_of_a_catalogue():
    """200 sources, π_on = 0.3, kept when detected at least once: naive vs corrected.

    Each source has 4 overpasses (10 days), so selection matters. #490 set the
    thresholds as estimates to adjust after the first run: the corrected
    posterior mean within 0.03 of 0.3, the naive one not. The first run
    (seed 7) kept 84 sources and gave naive 0.631 (posterior sd 0.045) and
    corrected 0.341 (posterior sd 0.073): the corrected mean misses 0.03, but
    0.03 is under half a posterior sd of 84 four-look records, so one data set
    cannot meet it reliably. The check is therefore on the 90 % intervals: the
    corrected one covers 0.3 and the naive one does not.
    """
    truth = make_source(BIAS_A, BIAS_B)
    times = jnp.arange(BIAS_LOOKS) * REVISIT_DAYS
    valid, detected, rate = jax.vmap(lambda k: simulate_record(k, truth, times))(
        jr.split(jr.key(7), N_SOURCES)
    )
    kept = np.flatnonzero(np.asarray(jnp.any(detected, axis=1)))
    levels = truth.levels_kg_h
    obs = jax.vmap(lambda v, d, q: EMIT.obs_probs(levels, v, d, q))(
        valid[kept], detected[kept], rate[kept]
    )
    miss = jax.vmap(lambda v, q: EMIT.obs_probs(levels, v, jnp.zeros_like(v), q))(
        valid[kept], rate[kept]
    )
    mask = jnp.ones((kept.size, BIAS_LOOKS), dtype=bool)

    def naive(source, t, e, e0, m):
        del e0
        return source.log_prob(t, e, m)

    naive_mean, naive_lo, naive_hi = _pooled_posterior(naive, times, obs, miss, mask, 3)
    corrected_mean, corrected_lo, corrected_hi = _pooled_posterior(
        log_prob_given_detected, times, obs, miss, mask, 3
    )
    print(
        f"bias check: kept {kept.size} of {N_SOURCES}; posterior mean of π_on "
        f"naive {naive_mean:.3f} [{naive_lo:.3f}, {naive_hi:.3f}], corrected "
        f"{corrected_mean:.3f} [{corrected_lo:.3f}, {corrected_hi:.3f}] (truth {BIAS_ON})"
    )
    assert corrected_lo <= BIAS_ON <= corrected_hi
    assert not naive_lo <= BIAS_ON <= naive_hi
    assert abs(corrected_mean - BIAS_ON) < abs(naive_mean - BIAS_ON)
