# Copilot Instructions

## Project Overview

- **Python**: 3.12+
- **Package Manager**: uv
- **Core stack**: JAX, NumPyro, diffrax/equinox, xarray
- **Layout**: `src/` layout (`src/plumax/`)
- **Testing**: pytest
- **Docs**: mystmd (prose) + Zensical/mkdocstrings (API reference), assembled by `scripts/build_docs.py`

## Build & Test Commands

```bash
uv run poe install     # Install all dependencies (uv sync --all-groups)
uv run poe test        # Run the unit tier (uv run --script .github/scripts/ci.py run unit)
uv run poe test-docs   # Run the tests that read docs
uv run poe test-validation  # Run the statistical validation tier (weekly in CI)
uv run poe lint        # Lint code (ruff check)
uv run poe format      # Format code (ruff format + ruff check --fix)
uv run poe typecheck   # Type check (ty check)
uv run poe precommit   # Run pre-commit on all files
uv run poe docs-serve  # Build + serve the docs site locally
```

## Before Every Commit — Mandatory Checklist

**All four checks must pass before any commit.** CI runs them on the entire repo (`ruff check .`), not just `src/plumax/`, so always run the commands below from the repo root.

```bash
# 1. Tests — zero failures required
uv run pytest -n 4 --dist loadfile

# 2. Lint — run on the ENTIRE repo (includes tests/ and scripts/)
uv run --group lint ruff check .

# 3. Format check — run on the ENTIRE repo
uv run --group lint ruff format --check .

# 4. Type check — on the package only
uv run --group typecheck ty check src/plumax
```

> **Common pitfall**: Running `ruff check src/plumax/` instead of `ruff check .` misses import-sorting errors in `tests/` and `scripts/`. The CI workflow runs `ruff check .`. Always use `.` (repo root), not a subdirectory.

## Key Directories

| Path | Purpose |
|------|---------|
| `src/plumax/` | Main package source code |
| `tests/` | Test suite |
| `docs/` | Documentation (mystmd prose + Zensical API in `docs/api/`) |
| `notebooks/` | Jupyter notebooks |
| `scripts/` | Example scripts |

## Behavioral Guidelines

### Do Not Nitpick
- Ignore style issues that linters/formatters catch (formatting, import order, quote style)
- Don't suggest changes to code you weren't asked to modify
- Match existing patterns even if you'd do it differently

### Always Propose Tests
When implementing features or fixing bugs:
1. Write a test that verifies the expected behavior
2. Implement the change
3. Verify the test passes

### Never Suggest Without a Proposal
Bad: "You should add validation here"
Good: "Add validation here. Proposed implementation:"
```python
if value < 0:
    raise ValueError("Value must be non-negative")
```

### Simplicity First
- No abstractions for single-use code
- No speculative features beyond what was asked
- If 200 lines could be 50, propose the simpler version

### Surgical Changes
- Only modify lines directly related to the request
- Don't refactor adjacent code
- Don't add docstrings/comments to code you didn't change
- Remove only imports/functions that YOUR changes made unused

## Plans

Plans and design documents go in `.plans/` (gitignored, never committed). Track work via GitHub issues, not committed plan files.

## PR Review Comments

When addressing PR review comments, always resolve each review thread after fixing it via the GitHub GraphQL API (`resolveReviewThread` mutation). Do not leave addressed comments unresolved. See the "Pull Request Review Comments" section in `AGENTS.md` for the exact GraphQL queries and workflow.

## Code Review

For all code review tasks, follow the guidance in `/CODE_REVIEW.md`.
