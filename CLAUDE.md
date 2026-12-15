# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`plumax` is a differentiable, probabilistic library of plume transport
forward models and source inversions for any passive tracer, built on JAX
(JIT / vmap / autodiff) with NumPyro for Bayesian inference. It follows
the carrier-agnostic `Operator` primitives from
[`pipekit`](https://github.com/jejjohnson/pipekit) and plugs into data
assimilation via the `pipekit_cycle` protocols. Built with Python 3.12+,
uv, pytest, mystmd, and Zensical.

The architecture is organised as a five-tier **data-driven modeling
cycle** (simple model → model-based inference → emulator → emulator-based
inference → amortized predictor). The full roadmap lives in
[`docs/design/`](docs/design/).

## Common Commands

```bash
uv run poe install              # Install all deps (uv sync --all-groups) + pre-commit hooks
uv run poe test                 # The unit tier: unmarked tests, no coverage
uv run poe test-docs            # The tests that read a README, a page or a notebook
uv run poe test-extended        # The slow and integration tests (CI runs them after the merge)
uv run poe test-validation      # Only the tests marked validation (weekly in CI, 2 workers)
uv run poe test-all             # Every tier
uv run poe test-cov             # Every test but validation, with the 80 % coverage gate
uv run poe format               # Auto-fix: ruff format . && ruff check --fix .
uv run poe lint                 # Lint code: ruff check .
uv run poe typecheck            # Type check: ty check src/plumax
uv run poe precommit            # Run pre-commit on all files
uv run poe docs                 # Build both doc halves, assemble into public/, verify links
uv run poe docs-serve           # Build, then serve the assembled site at :8000
```

### Running a single test

```bash
uv run pytest tests/gauss_plume/test_plume.py::test_name -v
uv run pytest tests/gauss_plume/test_plume.py -v   # every test of the file, slow ones included
uv run pytest tests/population/test_validation.py -m validation -v    # only validation tests
```

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s. Make it smaller first.
- **`@pytest.mark.integration`:** an end-to-end workflow, or several stack libraries together.
- **`@pytest.mark.validation`:** statistical validation or a comparison with a reference outside the repository. Mark it `validation` alone, not `slow` as well, so `-m slow` stays free of it.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, validation included, on the lowest and the newest Python |

Plain `pytest` runs every test, because the default carries no marker filter; `uv run poe test` selects the unit tier the way CI does. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

### Pre-commit checklist (all four must pass)

```bash
uv run pytest -n 4 --dist loadfile --durations=15             # Fast tests (every PR)
uv run pytest -n 4 --dist loadfile -m "not validation" --cov=src/plumax      # Fast and slow with coverage (CI runs this in shards on PRs into main and pushes to main)
uv run --group lint ruff check .              # Lint — ENTIRE repo, not just src/plumax/
uv run --group lint ruff format --check .     # Format — ENTIRE repo
uv run --group typecheck ty check src/plumax  # Typecheck — package only
```

**Critical**: Always lint/format with `.` (repo root), not `src/plumax/`. CI runs `ruff check .` which includes `tests/` and `scripts/`.

## Architecture

### Package structure

All implementation lives in `src/plumax/`. Each dispersion / retrieval
model is its own sub-package so new ports can be added as siblings. The
public API is re-exported through `src/plumax/__init__.py`.

| Sub-package        | Purpose |
|--------------------|---------|
| `gauss_plume`      | Steady-state Gaussian plume (Briggs dispersion) + NumPyro emission-rate inference. **Tier I.** |
| `gauss_puff`       | Time-resolved Gaussian puff (Pasquill–Gifford), diffrax wind integration, OU sub-grid turbulence. **Tier I.** |
| `les_fvm`          | Eulerian 3-D advection–diffusion on an Arakawa C-grid via `gridax`. **Tier III.** |
| `met`              | `MetField` gridded meteorology on the `les_fvm` analysis grid + `wrfout` / ERA5 loaders (`load_wrf`, `load_era5`), `LocalFrame` / `TimeAxis` + `to_prescribed_wind` adapter. **Tier 0.** |
| `obs`              | L2 methane products (TROPOMI, EMIT, GHGSat) → `coupled.Instrument` + observed column-mass enhancement, via xrproducts. **Tier 0.** |
| `priors`           | Inventory prior mean (area-mean flux on the analysis T-cells, via xrproducts) and the per-tile observation background. **Tier 0.** |
| `operators`        | `pipekit_ops.Operator` wrappers over the forward models. |
| `adapters`         | `pipekit_cycle` `ObservationOperator` adapter; the forward model is `integrix.march.DiffraxForwardModel`. |

### pipekit integration

- Forward models are pure JAX functions; `plumax.operators` wraps them as
  `pipekit_ops.Operator` subclasses (config round-trip via `ConfigMixin`).
- `plumax.adapters` provides a class that **structurally** satisfies
  `pipekit_cycle.protocols.ObservationOperator` (the `ForwardModel` is
  integrix's `DiffraxForwardModel`) —
  `plumax` does not import `pipekit_cycle` at runtime.

### Optional / lazy dependencies

- NumPyro inference submodules are imported lazily (PEP 562) — importing a
  forward model never pulls in NumPyro.
- The Tier II (`lagrangian.inversion`) and Tier III (`les_fvm.fourdvar`)
  source inversions are vardax analyses behind the `assim` extra
  (`pip install 'plumax[assim]'`); `plumax._src.vardax.require_vardax` imports it
  when they run, so `import plumax` never needs it.
- Radiative transfer, the matched filter and the 3D-Var retrieval are in `radtrax` (a base dependency); `plumax.radtran`, `plumax.hapi_lut`, `plumax.matched_filter` and `plumax.assimilation` raise `ImportError` naming their new home.
- Readers (`met.load_wrf`, and the Tier 0 loaders as they land) go through
  `xrops` / `xrproducts` behind the `io` extra (`pip install 'plumax[io]'`)
  and import it lazily, so `import plumax` never needs it.
- `gaussx-linalg`, `gaussx-infer` and `pipekit` resolve from git (`[tool.uv.sources]`); they are
  not yet on PyPI.

## Documentation

The docs are built by **two tools** and deployed as one site — see
`docs/README.md` for the full rationale.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, design roadmap, theory | mystmd | `docs/*.md`, `docs/design/`, `docs/theory/` (toc in `docs/myst.yml`) | `/` |
| API reference | Zensical + mkdocstrings | `docs/api/` | `/reference/` |

`scripts/build_docs.py` (`uv run poe docs`) serves the freshly built `site/` on
port 8910 so mystmd can read its `objects.inv`, rewrites those localhost
URLs to `/reference/`, and fails if any internal link in the assembled site
— including across the two halves — does not resolve. Its pure functions
are covered by `tests/test_build_docs.py`. mystmd is a Node CLI:
`npm install -g mystmd`.

- **Prose is MyST Markdown**, not MkDocs-Material syntax: `:::{note}` /
  `::::{tab-set}` / `:::{dropdown}` directives, `(label)=` before a heading
  for anchors, and `[text](#label)` to link to it from any page (labels are
  project-global, so keep them unique).
- **Link to the API** with the `xref:` protocol:
  ``[`simulate_plume`](xref:api#plumax.gauss_plume.simulate_plume)``.
  A target missing from the inventory fails `myst build --strict`.
- **URLs are flat**: mystmd derives a page's URL from its basename, minus
  any leading `NN_` prefix, so keep basenames unique across the prose tree.
- A new public sub-package needs a page in `docs/api/` and an entry in the
  `nav` of `mkdocs.yml`.
- Example notebooks are executed `.ipynb` files in `docs/notebooks/`, listed
  in the `toc` of `docs/myst.yml`; see
  `.github/instructions/docs-examples.instructions.md`.

## Coding Conventions

- `from __future__ import annotations` at the top of every module.
- Google-style docstrings; type hints on all public functions and methods.
- `dataclasses` for plain data carriers; keep scientific computation pure
  and isolate IO / CLI side effects.
- Surgical changes only — don't refactor adjacent code or add docstrings to
  unchanged code.

## Plans

Plans and scratch implementation docs go in `.plans/` (gitignored, never
committed). Track work via GitHub issues instead. (The committed
`docs/design/` roadmap is product design, distinct from scratch plans.)

## PR Review Comments

When addressing PR review comments, always resolve each review thread after fixing it via the GitHub GraphQL API (`resolveReviewThread` mutation). Do not leave addressed comments unresolved. To obtain the required `threadId`, first list the pull request's review threads via the GitHub GraphQL API (see the "Pull Request Review Comments" section in `AGENTS.md` for a minimal query and end-to-end workflow).

## Code Review

Follow the guidance in `/CODE_REVIEW.md` for all code review tasks.
