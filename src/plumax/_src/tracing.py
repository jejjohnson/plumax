"""Whether a value is traced, for the checks that only run on concrete input."""

from __future__ import annotations

from pipekit_ops import is_traced


def _is_traced(*values: object) -> bool:
    """Return ``True`` if any value is, or holds, a JAX tracer.

    Used to skip the eager value-validation ``if`` checks under ``jit`` / ``grad``
    / ``vmap``, where converting a traced scalar to a Python ``bool`` would raise
    ``TracerBoolConversionError``. A tuple, list or dict counts as traced when
    any of its leaves is (:func:`pipekit_ops.is_traced`). Validation still runs
    for concrete inputs, so ordinary callers keep the helpful error messages.
    """
    return any(is_traced(value) for value in values)
