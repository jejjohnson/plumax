"""Selection-corrected likelihoods of an overpass record (implementation in ``plumax.population._src.selection``)."""

from __future__ import annotations

from plumax.population._src.selection import (
    log_prob_given_detected,
    log_prob_given_discovery,
)


__all__ = ["log_prob_given_detected", "log_prob_given_discovery"]
