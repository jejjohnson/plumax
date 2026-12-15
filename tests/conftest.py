"""Top-level pytest configuration for ``plumax``.

Enables JAX 64-bit math at the earliest possible point: ``JAX_ENABLE_X64=1``
is set in the env *before* JAX has a chance to import (pytest plugins like
``pytest-jaxtyping`` can pull JAX in during plugin discovery, which happens
before this module is even loaded — but env-var reads still pick up the
value because JAX checks ``JAX_ENABLE_X64`` on first config access). We
also call ``jax.config.update`` as a belt-and-braces fallback.

The adjoint / round-trip invariants in the radtran and assimilation suites
assert agreements at ~1e-12 — well below float32 precision (~1e-7) — so a
silent regression to float32 turns multiple tests into mysteriously-failing
phantoms.
"""

from __future__ import annotations

import os


os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import pytest


jax.config.update("jax_enable_x64", True)

# Runtime shape and dtype checks for the packages written to the house style
# (jaxtyping annotations checked by beartype). Installed before anything
# imports them; the older subpackages are not covered yet.
from jaxtyping import install_import_hook


_TYPED_PACKAGES = (
    "plumax.coupled._src",
    "plumax.gauss_plume._src",
    "plumax.gauss_puff._src",
    "plumax.geo._src",
    "plumax.lagrangian._src",
    "plumax.les_fvm._src",
    "plumax.met._src",
    "plumax.obs._src",
    "plumax.population._src",
    "plumax.priors._src",
    "plumax.vetting._src",
)
# beartype configured with PEP 484's numeric tower (int passes for float)


_type_check_hook = install_import_hook(
    _TYPED_PACKAGES, "tests._type_check.pep484_beartype"
)


@pytest.fixture(autouse=True, scope="module")
def _release_compiled_code():
    """Free JAX's compiled code after each module.

    Compiled functions stay mapped for the life of the process, so without this
    a worker grows to 5–6 GiB over the full suite and XLA can fail with
    ``LLVM compilation error: Cannot allocate memory``.
    """
    yield
    jax.clear_caches()
    # a test that switches x64 off and leaves it off turns every later test in
    # this worker into a float32 run
    assert jax.config.jax_enable_x64, "a test in this module left x64 switched off"
