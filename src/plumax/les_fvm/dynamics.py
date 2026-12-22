"""The Eulerian dispersion model as a sum of sesmax terms.

The tendency ``∂c/∂t = −∇·(u c) + ∇·(K ∇c) + S`` is one
:class:`sesmax_core.Term` per process, :class:`Advect`, :class:`Diffuse` and a
source of :mod:`plumax.les_fvm.source`, and :func:`dispersion_model` adds the
three into a :class:`sesmax_core.TermModel`.
"""

from __future__ import annotations

from plumax.les_fvm._src.dynamics import (
    Advect,
    Diffuse,
    EulerianDispersionRHS,
    dispersion_model,
)


__all__ = [
    "Advect",
    "Diffuse",
    "EulerianDispersionRHS",
    "dispersion_model",
]
