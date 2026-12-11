"""Digests of what an operator's config leaves out, for its ``fingerprint()``.

pipekit's ``pipeline_hash`` folds in each operator's ``Operator.fingerprint()``
(pipekit-ops 0.4.3, jejjohnson/pipekit#432). `value_digest` picks pipekit's
digest for one value: ``array_digest`` for an array or a PRNG key,
``model_digest`` for an ``Operator``, an Equinox module or a callable, and the
sha256 of the JSON text for a plain number, string or ``None``. Containers are
digested item by item.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pipekit_ops import array_digest, model_digest
from pipekit_ops.saving import sha256_hex, stable_json


__all__ = ["value_digest"]


def value_digest(value: Any) -> str:
    """The digest of one value an operator holds outside its config.

    - An array or a JAX PRNG key: ``array_digest`` (dtype, shape and bytes).
    - ``None``, a bool, a number or a string: ``sha256(json(value))``.
    - A list, a tuple or a mapping: the digest of its items' digests, so an
      array inside a tuple is seen by its bytes.
    - Anything else (an ``Operator``, an Equinox module, a callable):
      ``model_digest``, which gives ``"unhashable:<name>"`` for a bare
      callable; ``pipeline_hash`` then warns ``UnhashableStateWarning``.

    Args:
        value: The value.

    Returns:
        A 64-character hex digest, or ``"unhashable:<name>"``.

    Examples:
        >>> import numpy as np
        >>> value_digest(np.ones(3)) == value_digest(np.ones(3))
        True
        >>> value_digest((1.0, np.ones(3))) == value_digest((1.0, np.zeros(3)))
        False
        >>> value_digest(len)
        'unhashable:len'
    """
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return array_digest(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return sha256_hex(stable_json(value))
    if isinstance(value, (list, tuple)):
        items = [value_digest(item) for item in value]
        return _combined(type(value).__name__, items)
    if isinstance(value, Mapping):
        items = {str(key): value_digest(item) for key, item in value.items()}
        return _combined("mapping", items)
    return model_digest(value)


def _combined(kind: str, items: Any) -> str:
    """One digest of a container's item digests, or the first unhashable one."""
    flat = items.values() if isinstance(items, dict) else items
    for digest in flat:
        if digest.startswith("unhashable:"):
            return digest
    return sha256_hex(kind, b"\x00", stable_json(items))
