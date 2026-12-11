"""The overpass observation model of an on–off source seen by a satellite.

A monitoring pipeline keeps one row per overpass k of a known source: whether
the overpass was valid (v_k), whether a confirmed plume was detected (d_k), the
reported rate Q̂_k in kg/h when it was, and the scene covariates u_k that the
probability-of-detection (POD) model takes. pyrox-xtreme's ``OnOffRateSource``
has hidden states i ∈ {0, 1, …, S}: off (Q_tot = 0), or on at level Q_i. This
module turns the rows into the observation terms
e_{k,i} = p(observation k | Z(t_k) = i), the ``(N, S+1)`` array that
``OnOffRateSource.log_prob`` takes.

With a false-positive rate α per valid overpass and a POD p_d(Q, u), with
p_d = 0 in the off state (no plume, so no real detection),

    P(d_k = 1 | i) = α + (1 − α) p_d(Q_i, u_k),

a detected rate has multiplicative log-normal error σ_r around the true rate
when the detection is real, and density g(Q̂) when it is a false positive,

    P(d_k = 1 | i) f(Q̂_k | i) = (1 − α) p_d(Q_i, u_k) LN(Q̂_k; ln Q_i, σ_r) + α g(Q̂_k),

and

    e_{k,i} = 1                            if v_k = 0,
    e_{k,i} = 1 − P(d_k = 1 | i)           if v_k = 1 and d_k = 0,
    e_{k,i} = P(d_k = 1 | i) f(Q̂_k | i)    if v_k = 1 and d_k = 1.

α and p_d are clipped to [1e-12, 1 − 1e-12], so every e_{k,i} is positive and
the log-likelihood stays finite and differentiable (a POD of exactly 0 or 1
would otherwise rule a state out). The false-positive rate density g has no
default: the population rate density of :mod:`plumax.population.marks` is one
choice, documented in the theory page, not a built-in.

Units: Q and Q̂ in kg/h; u as the POD model documents.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import einx
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Bool, Float

from plumax._src.scalar_emission import lognormal_log_prob


__all__ = ["OverpassObservation", "record_log_obs_probs", "record_obs_probs"]

#: The clip on α and on p_d that keeps every observation term positive.
PROB_FLOOR = 1e-12


def _clip_prob(prob: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    """``prob`` clipped to [1e-12, 1 − 1e-12]."""
    return jnp.clip(prob, PROB_FLOOR, 1.0 - PROB_FLOOR)


class OverpassObservation(eqx.Module):
    """p(observation at overpass k | hidden state i) for one sensor.

    The observation term of a panel record of pyrox-xtreme's
    ``OnOffRateSource``: one row per overpass, one column per state
    (off, level 1, …, level S).

    Attributes:
        pod: A probability-of-detection model from
            :mod:`plumax.population.pod`, called as ``pod(Q, **covariates)``
            with Q in kg/h.
        false_positive_rate: α, the probability that a valid overpass reports
            a plume that is not there.
        retrieval_log_sd: σ_r, the standard deviation of ln Q̂ around ln Q for
            a real detection.
        false_positive_rate_density: g, the density in (kg/h)⁻¹ of the rate
            reported by a false positive, called on an array of rates in kg/h.
            It is required: :mod:`plumax.population.marks` gives one choice
            (the population rate density), not a default.

    Examples:
        >>> import jax.numpy as jnp
        >>> from plumax.population.marks import LognormalMark
        >>> from plumax.population.pod import LogLogisticPOD
        >>> def rate_density(q):
        ...     return jnp.exp(LognormalMark().log_prob(q, mu=jnp.log(800.0), sigma=1.2))
        >>> emit = OverpassObservation(
        ...     pod=LogLogisticPOD(beta_0=-9.7, beta_1=1.6),
        ...     false_positive_rate=0.01,
        ...     retrieval_log_sd=0.55,
        ...     false_positive_rate_density=rate_density,
        ... )
        >>> levels = jnp.array([500.0, 1500.0, 4000.0])
        >>> valid = jnp.array([True, True, False])
        >>> detected = jnp.array([True, False, False])
        >>> rate = jnp.array([1200.0, jnp.nan, jnp.nan])  # NaN where not detected
        >>> emit.obs_probs(levels, valid, detected, rate).shape
        (3, 4)
    """

    pod: Callable[..., Array]
    false_positive_rate: Float[Array, ""]
    retrieval_log_sd: Float[Array, ""]
    false_positive_rate_density: Callable[[Array], Array]

    def __init__(
        self,
        pod: Callable[..., Array],
        false_positive_rate: ArrayLike,
        retrieval_log_sd: ArrayLike,
        false_positive_rate_density: Callable[[Array], Array],
    ) -> None:
        self.pod = pod
        self.false_positive_rate = jnp.asarray(false_positive_rate, dtype=float)
        self.retrieval_log_sd = jnp.asarray(retrieval_log_sd, dtype=float)
        self.false_positive_rate_density = false_positive_rate_density

    def _on_pod(
        self,
        levels_kg_h: Float[Array, " S"],
        n_overpasses: int,
        covariates: Mapping[str, ArrayLike] | None,
    ) -> Float[Array, "N S"]:
        """p_d(Q_s, u_k), clipped, for every overpass and level."""
        n_levels = levels_kg_h.shape[0]
        flux = einx.id("s -> n s", levels_kg_h, n=n_overpasses)
        scene = {
            name: einx.id("n -> n s", jnp.asarray(value, dtype=float), s=n_levels)
            for name, value in (covariates or {}).items()
        }
        return _clip_prob(self.pod(flux, **scene))

    def detection_probs(
        self,
        levels_kg_h: Float[ArrayLike, " S"],
        n_overpasses: int,
        covariates: Mapping[str, ArrayLike] | None = None,
    ) -> Float[Array, "N S+1"]:
        """P(d_k = 1 | i) = α + (1 − α) p_d(Q_i, u_k), with p_d = 0 when off.

        Args:
            levels_kg_h: Q, the rate of each on level in kg/h, ``(S,)``.
            n_overpasses: N, the number of overpasses.
            covariates: The POD's covariates beyond the flux, by its argument
                names, each ``(N,)``; ``None`` for a POD of the flux alone.

        Returns:
            The probability of a detection at each valid overpass in each
            state, ``(N, S+1)``.
        """
        levels = jnp.asarray(levels_kg_h, dtype=float)
        alpha = _clip_prob(self.false_positive_rate)
        on_pod = self._on_pod(levels, n_overpasses, covariates)
        # α + (1 − α) p_d per on level; α alone when off
        on = alpha + (1.0 - alpha) * on_pod
        off = jnp.full((n_overpasses,), alpha)
        return einx.id("n, n s -> n (1 + s)", off, on)

    def log_obs_probs(
        self,
        levels_kg_h: Float[ArrayLike, " S"],
        valid: Bool[ArrayLike, " N"],
        detected: Bool[ArrayLike, " N"],
        rate_kg_h: Float[ArrayLike, " N"],
        covariates: Mapping[str, ArrayLike] | None = None,
    ) -> Float[Array, "N S+1"]:
        """log e_{k,i}, the log-probability of each overpass's outcome in each state.

        Args:
            levels_kg_h: Q, the rate of each on level in kg/h, ``(S,)``; the
                ``levels_kg_h`` of the ``OnOffRateSource``.
            valid: v_k, ``True`` for a valid overpass (clear enough to see a
                plume), ``(N,)``.
            detected: d_k, ``True`` where a confirmed plume was detected,
                ``(N,)``; ignored where ``valid`` is ``False``.
            rate_kg_h: Q̂_k, the reported rate in kg/h, ``(N,)``; read only
                where ``valid & detected``, so other entries may be NaN.
            covariates: The POD's covariates beyond the flux, by its argument
                names, each ``(N,)``; ``None`` for a POD of the flux alone.

        Returns:
            ``(N, S+1)``: 0 on a row of an invalid overpass, log(1 − P(d=1 | i))
            on a non-detection, log(P(d=1 | i) f(Q̂ | i)) on a detection.
        """
        levels = jnp.asarray(levels_kg_h, dtype=float)
        valid = jnp.asarray(valid, dtype=bool)
        hit = valid & jnp.asarray(detected, dtype=bool)
        n_overpasses = valid.shape[0]
        alpha = _clip_prob(self.false_positive_rate)
        on_pod = self._on_pod(levels, n_overpasses, covariates)

        # Q̂ only where it was reported; a placeholder elsewhere keeps NaN out
        # of the unused branch and its gradient.
        rate = jnp.where(hit, jnp.asarray(rate_kg_h, dtype=float), 1.0)
        # log α g(Q̂), the false-positive term, (N,)
        log_false = jnp.log(alpha) + jnp.log(self.false_positive_rate_density(rate))
        # log LN(Q̂; ln Q_s, σ_r), (N, S)
        log_retrieval = lognormal_log_prob(
            einx.id("n -> n 1", rate), jnp.log(levels), self.retrieval_log_sd
        )
        # log[(1 − α) p_d LN + α g] on each level, (N, S)
        log_real = jnp.log1p(-alpha) + jnp.log(on_pod) + log_retrieval
        log_hit_on = jnp.logaddexp(
            log_real, einx.id("n -> n s", log_false, s=levels.shape[0])
        )
        log_hit = einx.id("n, n s -> n (1 + s)", log_false, log_hit_on)
        # log(1 − α − (1 − α) p_d) = log(1 − α) + log(1 − p_d); log(1 − α) when off
        log_miss_on = jnp.log1p(-alpha) + jnp.log1p(-on_pod)
        log_miss_off = jnp.full((n_overpasses,), jnp.log1p(-alpha))
        log_miss = einx.id("n, n s -> n (1 + s)", log_miss_off, log_miss_on)

        log_seen = jnp.where(einx.id("n -> n 1", hit), log_hit, log_miss)
        return jnp.where(einx.id("n -> n 1", valid), log_seen, 0.0)

    def obs_probs(
        self,
        levels_kg_h: Float[ArrayLike, " S"],
        valid: Bool[ArrayLike, " N"],
        detected: Bool[ArrayLike, " N"],
        rate_kg_h: Float[ArrayLike, " N"],
        covariates: Mapping[str, ArrayLike] | None = None,
    ) -> Float[Array, "N S+1"]:
        """e_{k,i} = p(observation k | Z(t_k) = i), the exponential of :meth:`log_obs_probs`.

        Args:
            levels_kg_h: As in :meth:`log_obs_probs`.
            valid: As in :meth:`log_obs_probs`.
            detected: As in :meth:`log_obs_probs`.
            rate_kg_h: As in :meth:`log_obs_probs`.
            covariates: As in :meth:`log_obs_probs`.

        Returns:
            ``(N, S+1)``, the ``obs_probs`` of ``OnOffRateSource.log_prob``;
            a row of ones for an invalid overpass.
        """
        return jnp.exp(
            self.log_obs_probs(levels_kg_h, valid, detected, rate_kg_h, covariates)
        )


def record_log_obs_probs(
    sensors: Mapping[str, OverpassObservation],
    sensor_of: Sequence[str],
    levels_kg_h: Float[ArrayLike, " S"],
    valid: Bool[ArrayLike, " N"],
    detected: Bool[ArrayLike, " N"],
    rate_kg_h: Float[ArrayLike, " N"],
    covariates: Mapping[str, Mapping[str, ArrayLike]] | None = None,
) -> Float[Array, "N S+1"]:
    """log e_{k,i} of a record whose overpasses come from several sensors.

    Each row takes the observation model of the sensor that made it. Every
    sensor's model runs on the whole record and the rows are then picked by
    sensor, so the cost is one pass per sensor, not one per overpass.

    Args:
        sensors: One :class:`OverpassObservation` per sensor name.
        sensor_of: The sensor of each overpass, a sequence of N names from
            ``sensors`` (static: it is read on the host).
        levels_kg_h: Q, the rate of each on level in kg/h, ``(S,)``.
        valid: v_k, ``(N,)``.
        detected: d_k, ``(N,)``.
        rate_kg_h: Q̂_k in kg/h, ``(N,)``; read only where valid and detected.
        covariates: Each sensor's POD covariates by name, each ``(N,)``; a
            sensor missing from the mapping takes none. Entries on rows of
            other sensors are evaluated and discarded, so they must be finite
            (any positive filler works).

    Returns:
        ``(N, S+1)``, the log observation terms of the whole record.

    Raises:
        ValueError: If ``sensor_of`` names a sensor not in ``sensors``, or its
            length is not N.
    """
    names = list(sensor_of)
    n_overpasses = jnp.shape(valid)[0]
    if len(names) != n_overpasses:
        raise ValueError(
            f"record_obs_probs: sensor_of has {len(names)} entries for "
            f"{n_overpasses} overpasses."
        )
    unknown = sorted(set(names) - set(sensors))
    if unknown:
        raise ValueError(
            f"record_obs_probs: sensor_of names {unknown}, which are not in "
            f"sensors ({sorted(sensors)})."
        )
    covariates = covariates or {}
    log_obs = jnp.zeros((n_overpasses, jnp.shape(levels_kg_h)[0] + 1))
    for name, sensor in sensors.items():
        rows = np.asarray([row == name for row in names])
        if not rows.any():
            continue
        sensor_log_obs = sensor.log_obs_probs(
            levels_kg_h, valid, detected, rate_kg_h, covariates.get(name)
        )
        log_obs = jnp.where(
            einx.id("n -> n 1", jnp.asarray(rows)), sensor_log_obs, log_obs
        )
    return log_obs


def record_obs_probs(
    sensors: Mapping[str, OverpassObservation],
    sensor_of: Sequence[str],
    levels_kg_h: Float[ArrayLike, " S"],
    valid: Bool[ArrayLike, " N"],
    detected: Bool[ArrayLike, " N"],
    rate_kg_h: Float[ArrayLike, " N"],
    covariates: Mapping[str, Mapping[str, ArrayLike]] | None = None,
) -> Float[Array, "N S+1"]:
    """e_{k,i} of a record from several sensors, the exponential of :func:`record_log_obs_probs`.

    Args:
        sensors: As in :func:`record_log_obs_probs`.
        sensor_of: As in :func:`record_log_obs_probs`.
        levels_kg_h: As in :func:`record_log_obs_probs`.
        valid: As in :func:`record_log_obs_probs`.
        detected: As in :func:`record_log_obs_probs`.
        rate_kg_h: As in :func:`record_log_obs_probs`.
        covariates: As in :func:`record_log_obs_probs`.

    Returns:
        ``(N, S+1)``, the ``obs_probs`` of ``OnOffRateSource.log_prob``.

    Raises:
        ValueError: As in :func:`record_log_obs_probs`.

    Examples:
        >>> import jax.numpy as jnp
        >>> from plumax.population.pod import LogLogisticPOD
        >>> def flat(q):
        ...     return jnp.full_like(q, 1e-4)
        >>> pod = LogLogisticPOD(beta_0=-9.7, beta_1=1.6)
        >>> sensors = {
        ...     "fine": OverpassObservation(pod, 0.01, 0.3, flat),
        ...     "coarse": OverpassObservation(pod, 0.05, 0.6, flat),
        ... }
        >>> obs = record_obs_probs(
        ...     sensors,
        ...     ["fine", "coarse"],
        ...     jnp.array([500.0, 2000.0]),
        ...     valid=jnp.array([True, True]),
        ...     detected=jnp.array([False, False]),
        ...     rate_kg_h=jnp.zeros(2),
        ... )
        >>> [round(float(p), 2) for p in obs[:, 0]]  # 1 − α when off
        [0.99, 0.95]
    """
    return jnp.exp(
        record_log_obs_probs(
            sensors, sensor_of, levels_kg_h, valid, detected, rate_kg_h, covariates
        )
    )
