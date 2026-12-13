"""Packaged chains of operators, behind the ``[geo]`` extra.

- :mod:`plumax.pipelines.emit_plumes`: `EmitPlumes`, the EMIT methane chain
  v1 (#503) from one gridded radiance scene to the plumes it keeps, a look at
  every watch area, and the hashes that identify the computation.

Importing this subpackage does not need the extra; the chains load on first
use, and a missing extra raises an ``ImportError`` naming it.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any


_LAZY = {
    "ChainHashes": "emit_plumes",
    "EmitPlumes": "emit_plumes",
    "EmitPlumesResult": "emit_plumes",
}


def __getattr__(name: str) -> Any:  # PEP 562: the chains need [geo]
    module = _LAZY.get(name)
    if module is not None:
        value = getattr(importlib.import_module(f"plumax.pipelines.{module}"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'plumax.pipelines' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))


if TYPE_CHECKING:
    from plumax.pipelines.emit_plumes import ChainHashes, EmitPlumes, EmitPlumesResult


__all__ = [
    "ChainHashes",
    "EmitPlumes",
    "EmitPlumesResult",
]
