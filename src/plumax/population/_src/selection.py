"""Selection-corrected likelihoods of an overpass record of an on–off source.

A source enters a monitoring watchlist because it was detected once, and a
retrospective catalogue holds only sources detected at least once. Counting
the selecting detection as an ordinary draw biases the duty cycle upward, so
each likelihood here conditions on the selection event. Both wrap
``OnOffRateSource.log_prob`` of pyrox-xtreme (the forward filter, with the
stationary distribution π at the first overpass) and the observation terms of
:class:`~plumax.population.observation.OverpassObservation`.

Prospective (condition on the discovery look d, a valid detected overpass):

    log p(obs | obs_d) = log p(obs) − log(π e_d),

the full record, including any overpasses before the discovery (a backfill),
given the discovery observation. When the discovery is the first overpass it
equals Σ_{k ≥ 1} log c_k of the filter started at φ₀ = π diag(e_d) / (π e_d):
the discovery sets the starting state and adds no likelihood. π e_d is the
probability of the discovery observation at any one overpass, since the chain
is stationary.

Retrospective (condition on at least one detection), with e⁰_k the observation
vector of a non-detection at overpass k (1 where invalid):

    log p(obs | ≥ 1 detection) = log p(obs) − log(1 − P(no detection)),

with P(no detection) = exp(log p(obs⁰)), the forward pass on e⁰.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import einx
import equinox as eqx
import jax.numpy as jnp
from jax.core import Tracer
from jaxtyping import Array, ArrayLike, Bool, Float, Int


if TYPE_CHECKING:
    from pyrox_xtreme.point_processes import OnOffRateSource


__all__ = ["log_prob_given_detected", "log_prob_given_discovery"]


def _log1mexp(log_p: Float[Array, ""]) -> Float[Array, ""]:
    """log(1 − exp(x)) for x ≤ 0, accurate near 0 and near −∞ (Mächler's switch at −ln 2)."""
    near_zero = log_p > -jnp.log(2.0)
    # each branch sees an argument it is accurate on, so no NaN leaks into the gradient
    small = jnp.log(-jnp.expm1(jnp.where(near_zero, log_p, -1.0)))
    large = jnp.log1p(-jnp.exp(jnp.where(near_zero, -1.0, log_p)))
    return jnp.where(near_zero, small, large)


def _is_traced(*values: object) -> bool:
    return any(isinstance(value, Tracer) for value in values)


def _discovery_problem(
    obs_probs: Float[Array, "N M"],
    mask: Bool[Array, " N"],
    discovery_index: Int[Array, ""],
    detected: Bool[Array, " N"] | None,
) -> Bool[Array, ""]:
    """True when ``discovery_index`` is not a valid detected overpass of the record."""
    n_overpasses = obs_probs.shape[0]
    in_range = (discovery_index >= 0) & (discovery_index < n_overpasses)
    index = jnp.clip(discovery_index, 0, n_overpasses - 1)
    # an invalid overpass has e = 1 in every state
    invalid = einx.all("[m]", obs_probs[index] == 1.0)
    bad = ~in_range | ~mask[index] | invalid
    if detected is not None:
        bad = bad | ~detected[index]
    return bad


_DISCOVERY_MESSAGE = (
    "log_prob_given_discovery: discovery_index must name a valid, unmasked, "
    "detected overpass of the record."
)


def log_prob_given_discovery(
    source: OnOffRateSource,
    times: Float[ArrayLike, " N"],
    obs_probs: Float[ArrayLike, "N M"],
    mask: Bool[ArrayLike, " N"],
    *,
    discovery_index: Int[ArrayLike, ""],
    detected: Bool[ArrayLike, " N"] | None = None,
) -> Float[Array, ""]:
    """log p(obs | discovery observation) = log p(obs) − log(π e_d), for prospective monitoring.

    The record of a source that was put under watch because of the detection
    at overpass d, conditioned on that detection: the discovery fixes where
    the chain starts but contributes no likelihood, which removes the upward
    bias of counting it as an ordinary draw. Overpasses before the discovery
    (a backfill) count as ordinary data.

    Args:
        source: The ``OnOffRateSource`` (pyrox-xtreme), with M = S + 1 states.
        times: Sorted overpass times in days, ``(N,)``.
        obs_probs: e_{k,i}, ``(N, M)``, from
            :meth:`~plumax.population.observation.OverpassObservation.obs_probs`;
            a row of ones for an invalid overpass.
        mask: ``True`` for real overpasses, ``False`` for padding, ``(N,)``.
        discovery_index: d, the index of the discovery overpass.
        detected: The detection flags d_k, ``(N,)``; when given, the discovery
            must be one of them. Without it the check is that the discovery
            is unmasked and valid (its row is not all ones).

    Returns:
        The scalar conditional log-likelihood; 0 for a record that holds only
        the discovery.

    Raises:
        ValueError: If ``discovery_index`` is out of range, masked, invalid or
            (with ``detected``) not a detection. Under ``jit`` or ``vmap`` the
            same check runs through ``eqx.error_if`` and raises at run time.
    """
    obs_probs = jnp.asarray(obs_probs)
    mask = jnp.asarray(mask, dtype=bool)
    index = jnp.asarray(discovery_index)
    flags = None if detected is None else jnp.asarray(detected, dtype=bool)
    bad = _discovery_problem(obs_probs, mask, index, flags)
    if not _is_traced(bad) and bool(bad):
        raise ValueError(_DISCOVERY_MESSAGE)

    log_all = source.log_prob(times, obs_probs, mask)
    safe_index = jnp.clip(index, 0, obs_probs.shape[0] - 1)
    # π e_d, the probability of the discovery observation at a stationary look
    discovery_prob = einx.dot(
        "m, m ->", source.stationary_state_probs(), obs_probs[safe_index]
    )
    log_prob = log_all - jnp.log(discovery_prob)
    if _is_traced(bad):
        log_prob = eqx.error_if(log_prob, bad, _DISCOVERY_MESSAGE)
    return log_prob


def log_prob_given_detected(
    source: OnOffRateSource,
    times: Float[ArrayLike, " N"],
    obs_probs: Float[ArrayLike, "N M"],
    nondetection_probs: Float[ArrayLike, "N M"],
    mask: Bool[ArrayLike, " N"],
) -> Float[Array, ""]:
    """log p(obs | ≥ 1 detection) = log p(obs) − log(1 − P(no detection)), for catalogues.

    The record of a source in a retrospective catalogue, which holds only
    sources detected at least once, divided by the probability of that
    selection. P(no detection) is the forward pass on ``nondetection_probs``.

    Args:
        source: The ``OnOffRateSource`` (pyrox-xtreme), with M = S + 1 states.
        times: Sorted overpass times in days, ``(N,)``.
        obs_probs: e_{k,i} of the record as observed, ``(N, M)``.
        nondetection_probs: e⁰_{k,i}, the observation terms of a
            non-detection at every valid overpass (a row of ones where
            invalid), ``(N, M)``: ``OverpassObservation.obs_probs`` with
            ``detected`` all ``False``.
        mask: ``True`` for real overpasses, ``False`` for padding, ``(N,)``.

    Returns:
        The scalar conditional log-likelihood; −inf for a record that cannot
        be detected (no valid overpass), which a catalogue cannot hold.
    """
    log_all = source.log_prob(times, obs_probs, mask)
    log_none = source.log_prob(times, nondetection_probs, mask)
    # log(1 − P(no detection)), stable for persistent (P ≈ 0) and faint (P ≈ 1) sources
    detectable = log_none < 0.0
    log_selected = _log1mexp(jnp.where(detectable, log_none, -1.0))
    # a record that cannot be detected cannot have been selected
    return jnp.where(detectable, log_all - log_selected, -jnp.inf)
