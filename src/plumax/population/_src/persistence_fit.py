"""The persistence of an on–off source from its overpass records, conditioned on each one's discovery.

A monitored source was put under watch because of one detection, its discovery
overpass d. Its persistence is the stationary fraction of time it emits,

    π_on = a / (a + b),

with a the switch-on rate and b the switch-off rate (per day) of pyrox-xtreme's
``OnOffRateSource``. The posterior over (a, b) and the level probabilities w,

    p(a, b, w | obs, obs_d) ∝ p(obs | obs_d; a, b, w) p(a) p(b) p(w),

uses the prospective likelihood of :func:`~plumax.population.selection.log_prob_given_discovery`,
so the discovery fixes where the hidden chain starts and adds no evidence of its
own; counting it as an ordinary detection biases π_on upward. The priors are
log-normal on a and b and a flat Dirichlet on w (``PersistencePrior``); the
held levels Q are fixed, as are the observation terms e_{k,i}, which the caller
builds with :class:`~plumax.population.observation.OverpassObservation`, so a
different observation model (a false-alarm channel, jejjohnson/plumax#497)
needs no change here.

Each record runs its own NUTS chain, and the records of one call run together
under ``jax.vmap``, padded to a common length with ``mask``. NumPyro is imported
inside :func:`fit_persistence`, so importing this module stays light.

Units: times in days, rates a and b per day, levels Q in kg/h.
"""

from __future__ import annotations

from typing import NamedTuple

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, ArrayLike, Bool, Float, Int

from plumax.population._src.selection import log_prob_given_discovery


__all__ = ["PersistenceFit", "PersistencePrior", "fit_persistence"]


class PersistencePrior(eqx.Module):
    """Priors of the on–off source: log-normal on a and b, flat Dirichlet on the level probabilities.

    The defaults centre a on one switch-on every 18 days and b on one switch-off
    every 2 days (π_on ≈ 0.1, the MARS monitoring sketches' typical intermittent
    source), each with a log-scale sd of 1, so a factor of e either way is one
    sd: weakly informative, and recorded with every fit.

    Attributes:
        switch_on_median: Median of a, per day.
        switch_on_log_sd: sd of ln a.
        switch_off_median: Median of b, per day.
        switch_off_log_sd: sd of ln b.

    Examples:
        >>> prior = PersistencePrior()
        >>> round(float(prior.switch_on_median / (prior.switch_on_median + prior.switch_off_median)), 3)
        0.1
    """

    switch_on_median: float = 1 / 18
    switch_on_log_sd: float = 1.0
    switch_off_median: float = 1 / 2
    switch_off_log_sd: float = 1.0

    def __check_init__(self) -> None:
        for name in (
            "switch_on_median",
            "switch_on_log_sd",
            "switch_off_median",
            "switch_off_log_sd",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"PersistencePrior.{name} must be positive")


class PersistenceFit(NamedTuple):
    """π_on per record: its posterior median and central interval, the rates, and the record's counts.

    Attributes:
        pi_on: Posterior median of π_on = a / (a + b), ``(R,)``.
        pi_on_lo: Lower end of the central ``level`` interval, ``(R,)``.
        pi_on_hi: Upper end, ``(R,)``.
        switch_on_rate: Posterior median of a, per day, ``(R,)``.
        switch_off_rate: Posterior median of b, per day, ``(R,)``.
        n_looks: Overpasses in each record, ``(R,)``.
        n_valid: Valid overpasses (an observation row that is not all ones), ``(R,)``.
        n_detected: Detections, the discovery included, ``(R,)``.
        level: The interval's probability.
        draws: The π_on draws, ``(R, D)``.
    """

    pi_on: Float[Array, " R"]
    pi_on_lo: Float[Array, " R"]
    pi_on_hi: Float[Array, " R"]
    switch_on_rate: Float[Array, " R"]
    switch_off_rate: Float[Array, " R"]
    n_looks: Int[Array, " R"]
    n_valid: Int[Array, " R"]
    n_detected: Int[Array, " R"]
    level: float
    draws: Float[Array, "R D"]


def fit_persistence(
    times: Float[ArrayLike, "R N"],
    obs_probs: Float[ArrayLike, "R N M"],
    mask: Bool[ArrayLike, "R N"],
    detected: Bool[ArrayLike, "R N"],
    discovery_index: Int[ArrayLike, " R"],
    *,
    levels_kg_h: Float[ArrayLike, " S"],
    prior: PersistencePrior | None = None,
    level: float = 0.9,
    num_warmup: int = 400,
    num_samples: int = 400,
    key: Array,
) -> PersistenceFit:
    """Fit π_on of each record by NUTS on the likelihood conditioned on its discovery.

    Algorithm: one NUTS chain per record (dense mass matrix, initialised at the
    prior medians), all records under one ``jax.vmap``, compiled once per call;
    π_on = a / (a + b) for every draw, then its median and central interval.

    Args:
        times: Overpass times in days, sorted within each record, ``(R, N)``.
        obs_probs: e_{k,i}, the observation terms of every overpass and state,
            from ``OverpassObservation.obs_probs`` (or ``record_obs_probs``) on
            ``levels_kg_h``, ``(R, N, M)`` with M = S + 1; a row of ones is an
            invalid overpass.
        mask: ``True`` for real overpasses, ``False`` for padding, ``(R, N)``.
        detected: The detection flags d_k, ``(R, N)``.
        discovery_index: d, each record's discovery overpass, a valid detection, ``(R,)``.
        levels_kg_h: Q, the held emission levels in kg/h, ``(S,)``.
        prior: The priors; ``PersistencePrior()`` when ``None``.
        level: Probability of the central interval, in (0, 1).
        num_warmup: NUTS warm-up steps per chain.
        num_samples: Draws kept per chain.
        key: The PRNG key, split one per record.

    Returns:
        A ``PersistenceFit``; a record that says little (one detection among
        invalid looks) gives an interval close to the prior's.

    Raises:
        ValueError: If the shapes disagree, ``level`` is not in (0, 1), or a
            discovery is not a valid detection of its record.

    Examples:
        >>> fit = fit_persistence(times, obs, mask, detected, discovery,  # doctest: +SKIP
        ...                       levels_kg_h=levels, key=jr.key(0))
        >>> fit.pi_on, fit.pi_on_lo, fit.pi_on_hi  # doctest: +SKIP
    """
    from numpyro import distributions as dist, factor, sample
    from numpyro.infer import init_to_median
    from numpyro.infer.hmc import hmc
    from numpyro.infer.util import initialize_model
    from pyrox_xtreme.point_processes import OnOffRateSource

    prior = PersistencePrior() if prior is None else prior
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), not {level}")
    times = jnp.asarray(times, dtype=float)
    obs_probs = jnp.asarray(obs_probs, dtype=float)
    mask = jnp.asarray(mask, dtype=bool)
    detected = jnp.asarray(detected, dtype=bool)
    discovery_index = jnp.asarray(discovery_index)
    levels = jnp.asarray(levels_kg_h, dtype=float)
    n_records, n_looks = times.shape
    if obs_probs.shape != (n_records, n_looks, levels.shape[0] + 1):
        raise ValueError(
            f"obs_probs has shape {obs_probs.shape}; expected "
            f"{(n_records, n_looks, levels.shape[0] + 1)} for {levels.shape[0]} levels"
        )
    if mask.shape != times.shape or detected.shape != times.shape:
        raise ValueError("times, mask and detected must share the shape (R, N)")
    if discovery_index.shape != (n_records,):
        raise ValueError(f"discovery_index must have shape ({n_records},)")

    def model(record_times, record_obs, record_mask, record_detected, record_discovery):
        switch_on = sample(
            "a", dist.LogNormal(jnp.log(prior.switch_on_median), prior.switch_on_log_sd)
        )
        switch_off = sample(
            "b",
            dist.LogNormal(jnp.log(prior.switch_off_median), prior.switch_off_log_sd),
        )
        level_probs = sample("w", dist.Dirichlet(jnp.ones(levels.shape[0])))
        source = OnOffRateSource(switch_on, switch_off, level_probs, levels)
        # log p(obs | obs_d) = log p(obs) − log(π e_d): the discovery adds no evidence
        log_lik = log_prob_given_discovery(
            source,
            record_times,
            record_obs,
            record_mask,
            discovery_index=record_discovery,
            detected=record_detected,
        )
        factor("log_lik", log_lik)

    records = (times, obs_probs, mask, detected, discovery_index)
    first = jax.tree.map(lambda x: x[0], records)
    init, potential_gen, postprocess_gen, _ = initialize_model(
        jr.key(0),
        model,
        model_args=first,
        dynamic_args=True,
        init_strategy=init_to_median,
    )
    init_kernel, sample_kernel = hmc(potential_fn_gen=potential_gen, algo="NUTS")

    def chain(record_key, *record):
        state = init_kernel(
            init.z, num_warmup, dense_mass=True, model_args=record, rng_key=record_key
        )

        def step(state, _):
            state = sample_kernel(state, model_args=record)
            return state, state.z

        _, draws = jax.lax.scan(step, state, None, length=num_warmup + num_samples)
        kept = jax.tree.map(lambda x: x[num_warmup:], draws)
        values = jax.vmap(postprocess_gen(*record))(kept)
        return values["a"], values["b"]

    keys = jr.split(key, n_records)
    # the one compilation of a call: NUTS for every record together (AGENTS.md, Compilation)
    switch_on, switch_off = jax.jit(jax.vmap(chain))(keys, *records)
    # π_on = a / (a + b), per draw
    pi_on = switch_on / (switch_on + switch_off)
    tail = (1.0 - level) / 2.0
    probs = jnp.array([tail, 0.5, 1.0 - tail])
    pi_lo, pi_median, pi_hi = einx.id(
        "r q -> q r", jax.vmap(lambda d: jnp.quantile(d, probs))(pi_on)
    )
    valid = ~einx.all("r n [m]", obs_probs == 1.0) & mask
    return PersistenceFit(
        pi_on=pi_median,
        pi_on_lo=pi_lo,
        pi_on_hi=pi_hi,
        switch_on_rate=jax.vmap(jnp.median)(switch_on),
        switch_off_rate=jax.vmap(jnp.median)(switch_off),
        n_looks=einx.sum("r [n]", mask.astype(int)),
        n_valid=einx.sum("r [n]", valid.astype(int)),
        n_detected=einx.sum("r [n]", (detected & mask).astype(int)),
        level=level,
        draws=pi_on,
    )
