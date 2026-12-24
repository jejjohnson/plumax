"""The shared helper in ``plumax._src.tracing``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from plumax._src.tracing import _is_traced


@pytest.mark.parametrize(
    "pack",
    [lambda v: v, lambda v: (v, 2.0), lambda v: [1.0, v], lambda v: {"x": v}],
    ids=["scalar", "tuple", "list", "dict"],
)
def test_is_traced_sees_a_tracer_inside_a_container(pack) -> None:
    seen = []

    @jax.jit
    def record(value: jax.Array) -> jax.Array:
        seen.append(_is_traced(pack(value)))
        return value

    record(jnp.asarray(1.0))
    assert seen == [True]
    assert not _is_traced(pack(1.0))
