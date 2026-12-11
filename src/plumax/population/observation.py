"""The overpass observation model of an on–off source (implementation in ``plumax.population._src.observation``)."""

from __future__ import annotations

from plumax.population._src.observation import (
    OverpassObservation,
    record_log_obs_probs,
    record_obs_probs,
)


__all__ = ["OverpassObservation", "record_log_obs_probs", "record_obs_probs"]
