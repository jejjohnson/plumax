"""fit_persistence: π_on of an on–off source from its overpass records (jejjohnson/plumax#504).

The coverage of its intervals on simulated records is Gate P, in
``test_selection.py`` (validation tier). Here: the argument checks (fast), and
two small fits (slow): a record that holds only its discovery among invalid
looks, whose interval is the prior's, and a one-level record against a grid
posterior. jaxtyping checks the shapes of the arrays against each other.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest


pytest.importorskip("pyrox_xtreme")
pytest.importorskip("numpyro")

from plumax.population import PersistencePrior, fit_persistence


LEVELS = jnp.array([500.0, 1500.0, 4000.0])
N = 6


def toy_record(n_records: int = 1):
    """N looks of R records: the discovery at look 0, every later look invalid."""
    times = jnp.broadcast_to(jnp.arange(N) * 2.5, (n_records, N))
    obs = jnp.ones((n_records, N, LEVELS.shape[0] + 1))
    # the discovery: a valid detection, likelier the higher the level
    obs = obs.at[:, 0].set(jnp.array([1e-3, 0.3, 0.5, 0.6]))
    mask = jnp.ones((n_records, N), dtype=bool)
    detected = mask.at[:, 1:].set(False)
    return times, obs, mask, detected, jnp.zeros(n_records, dtype=int)


def test_prior_must_be_positive():
    with pytest.raises(ValueError, match="switch_off_log_sd"):
        PersistencePrior(switch_off_log_sd=0.0)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"level": 1.0}, "level"),
        ({"obs_probs": jnp.ones((1, N, 3))}, "obs_probs"),
    ],
)
def test_arguments_are_checked_before_any_sampling(change, match):
    times, obs, mask, detected, discovery = toy_record()
    args = {
        "obs_probs": obs,
        "mask": mask,
        "discovery_index": discovery,
    } | {k: v for k, v in change.items() if k != "level"}
    with pytest.raises(ValueError, match=match):
        fit_persistence(
            times,
            args["obs_probs"],
            args["mask"],
            detected,
            args["discovery_index"],
            levels_kg_h=LEVELS,
            level=change.get("level", 0.9),
            key=jr.key(0),
        )


@pytest.mark.slow
def test_a_record_of_only_its_discovery_gives_the_prior():
    """One detection, then nothing valid: the discovery adds no evidence, so π_on stays the prior's.

    Under the prior, ln a ~ N(ln 1/18, 1) and ln b ~ N(ln 1/2, 1); π_on's 90 %
    interval from 20 000 prior draws is the oracle. The posterior's is within
    the Monte Carlo error of 400 draws per end (a few hundredths here).
    """
    times, obs, mask, detected, discovery = toy_record(2)
    fit = fit_persistence(
        times, obs, mask, detected, discovery, levels_kg_h=LEVELS, key=jr.key(3)
    )
    rng = np.random.default_rng(0)
    a = np.exp(rng.normal(np.log(1 / 18), 1.0, 20_000))
    b = np.exp(rng.normal(np.log(1 / 2), 1.0, 20_000))
    lo, median, hi = np.quantile(a / (a + b), [0.05, 0.5, 0.95])
    np.testing.assert_allclose(fit.pi_on, median, atol=0.03)
    np.testing.assert_allclose(fit.pi_on_lo, lo, atol=0.02)
    np.testing.assert_allclose(fit.pi_on_hi, hi, atol=0.12)
    assert (fit.n_looks.tolist(), fit.n_valid.tolist(), fit.n_detected.tolist()) == (
        [N, N],
        [1, 1],
        [1, 1],
    )
    assert fit.draws.shape == (2, 400) and fit.level == 0.9


@pytest.mark.slow
def test_matches_a_grid_posterior():
    """One held level, so the posterior is over (a, b) only: NUTS against a 160 × 160 grid.

    The record: the discovery, then clear, invalid, detected, clear, clear,
    invalid, clear looks. The grid posterior (prior × log_prob_given_discovery,
    on ln a and ln b over ± 4.5 prior sd) gives π_on's 5 %, 50 % and 95 %
    quantiles. 2 000 NUTS draws estimate each within about 0.01 at the median
    and 0.02 in the tails (the binomial sd of a quantile over the density
    there, with a factor of 2 for autocorrelation).
    """
    from pyrox_xtreme.point_processes import OnOffRateSource

    from plumax.population import log_prob_given_discovery

    level = jnp.array([1500.0])
    detect, clear, blank = [0.01, 0.9], [0.99, 0.1], [1.0, 1.0]
    rows = [detect, clear, blank, detect, clear, clear, blank, clear]
    obs = jnp.array([rows])
    n = obs.shape[1]
    times = jnp.arange(n)[None] * 2.5
    mask = jnp.ones((1, n), dtype=bool)
    detected = jnp.array([[r == detect for r in rows]])
    fit = fit_persistence(
        times,
        obs,
        mask,
        detected,
        jnp.array([0]),
        levels_kg_h=level,
        num_warmup=500,
        num_samples=2000,
        key=jr.key(7),
    )

    prior = PersistencePrior()
    centre_a, centre_b = (
        jnp.log(prior.switch_on_median),
        jnp.log(prior.switch_off_median),
    )
    ln_a = centre_a + jnp.linspace(-4.5, 4.5, 160)
    ln_b = centre_b + jnp.linspace(-4.5, 4.5, 160)

    def log_post(la, lb):
        source = OnOffRateSource(jnp.exp(la), jnp.exp(lb), jnp.ones(1), level)
        log_lik = log_prob_given_discovery(
            source, times[0], obs[0], mask[0], discovery_index=0, detected=detected[0]
        )
        # log-normal priors on a and b, as densities in ln a and ln b (a uniform grid there)
        return log_lik - 0.5 * ((la - centre_a) ** 2 + (lb - centre_b) ** 2)

    grid = jax.vmap(lambda la: jax.vmap(lambda lb: log_post(la, lb))(ln_b))(ln_a)
    weights = np.exp(np.asarray(grid) - np.max(np.asarray(grid))).ravel()
    pi = np.asarray(
        jnp.exp(ln_a)[:, None] / (jnp.exp(ln_a)[:, None] + jnp.exp(ln_b)[None, :])
    ).ravel()
    order = np.argsort(pi)
    cdf = np.cumsum(weights[order]) / weights.sum()
    lo, median, hi = np.interp([0.05, 0.5, 0.95], cdf, pi[order])
    np.testing.assert_allclose(float(fit.pi_on[0]), median, atol=0.01)
    np.testing.assert_allclose(float(fit.pi_on_lo[0]), lo, atol=0.02)
    np.testing.assert_allclose(float(fit.pi_on_hi[0]), hi, atol=0.02)
    assert (int(fit.n_valid[0]), int(fit.n_detected[0])) == (6, 2)
