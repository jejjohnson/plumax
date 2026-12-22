---
paths:
  - "tests/**"
---

# Tests

## Test tiers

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
