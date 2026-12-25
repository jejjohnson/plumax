---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Compilation

Library code is not jitted inside: a function or module stays un-jitted, and the caller jits once at the top, around a whole step, loss or solve. The exception is an entry point that no caller can trace through, because it reads NumPy arrays or loops over a Python sequence; it may compile its JAX core once. Each such jit is listed here:

- `lagrangian.FootprintSimulator` compiles its case map (`_receptor_footprints` of the case's wind) with `jax.jit` at construction, since `step` hashes the NumPy context into the particle seed.
- `geo.CrossSectionalFlux` compiles its transect core (`_transect_table`, the rules, trace plans, fluxes and read pixels of all transects under one `jax.vmap`) with `jax.jit`, since it reads GeoArrays and NumPy masks; it compiles once per scene shape and node count.
- `population.fit_persistence` compiles its NUTS chains (one per record, under `jax.vmap`) with `jax.jit` once per call, since NumPyro's `initialize_model` traces the model eagerly on the first record and the chains then run as one `lax.scan`.
- `lagrangian.ensemble_footprints` maps every member wind through one module-level `eqx.filter_jit` of `_receptor_footprints`, since it reads the receptors with NumPy and loops over a Python list of winds; members of one wind structure share one compilation.

The `@jit` and `eqx.filter_jit` decorators in `gauss_plume`, `gauss_puff` and `les_fvm` predate this rule and are not a pattern to copy.

## pipekit integration

- Forward models are pure JAX functions; `plumax.operators` wraps them as
  `pipekit_ops.Operator` subclasses (config round-trip via `ConfigMixin`).
- `plumax.adapters` provides a class that **structurally** satisfies
  `pipekit_cycle.protocols.ObservationOperator` (the `ForwardModel` is
  integrix's `DiffraxForwardModel`) —
  `plumax` does not import `pipekit_cycle` at runtime.

## Optional and lazy dependencies

- NumPyro inference submodules are imported lazily (PEP 562) — importing a
  forward model never pulls in NumPyro.
- The Tier II (`lagrangian.inversion`) and Tier III (`les_fvm.fourdvar`)
  source inversions are vardax analyses behind the `assim` extra
  (`pip install 'plumax[assim]'`); `plumax._src.vardax.require_vardax` imports it
  when they run, so `import plumax` never needs it.
- Radiative transfer, the matched filter and the 3D-Var retrieval are in `radtrax` (a base dependency); `plumax.radtran`, `plumax.hapi_lut`, `plumax.matched_filter` and `plumax.assimilation` raise `ImportError` naming their new home.
- Readers (`met.load_wrf`, and the Tier 0 loaders as they land) go through
  `xrops` / `geoproducts` behind the `io` extra (`pip install 'plumax[io]'`)
  and import it lazily, so `import plumax` never needs it.
- `gaussx-linalg`, `gaussx-infer` and `pipekit` resolve from git (`[tool.uv.sources]`); they are
  not yet on PyPI.

## Coding conventions

- `from __future__ import annotations` at the top of every module.
- Google-style docstrings; type hints on all public functions and methods.
- `dataclasses` for plain data carriers; keep scientific computation pure
  and isolate IO / CLI side effects.
