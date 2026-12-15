# Agent Guidelines

This file contains standing instructions for **all** coding agents working on this repository (Copilot, Claude, Gemini, etc.).

---

## Karpathy Coding Principles

Four behavioral principles to reduce the most common LLM coding mistakes. These bias toward caution over speed — for trivial tasks, use judgment.

### 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:

- State assumptions explicitly. If uncertain, ask before writing code.
- If multiple interpretations exist, present them — don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If 200 lines could be 50, rewrite it.

Test: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:

- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it — don't delete it.

When your changes create orphans:

- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

Test: Every changed line should trace directly to the user's request.

### 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform imperative tasks into declarative goals with verification:

- "Add validation" → Write tests for invalid inputs, then make them pass
- "Fix the bug" → Write a test that reproduces it, then make it pass
- "Optimize X" → Write the naive correct version first, then optimize while preserving correctness

For multi-step tasks, state a brief plan:

```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

## Before Every Commit

**All agents must** verify that every one of the following passes before creating a commit or reporting progress. No exceptions.

1. **Tests** – `uv run poe test` and `uv run poe test-docs` (the unit and docs tiers) must have 0 failures. A pull request runs only those two tiers; the tests marked `slow` or `integration` run after the merge, or on a pull request with the `ci:full` label, and `uv run poe test-extended` runs them locally. Tests marked `validation` run weekly: `uv run poe test-validation` runs them, and `uv run poe test-all` runs every tier.
2. **Lint** – `uv run --group lint ruff check .` (or `uv run poe lint`) must report no issues.
3. **Format** – `uv run --group lint ruff format --check .` must report no files to reformat.
4. **Type checks** – `uv run --group typecheck ty check src/plumax` (or `uv run poe typecheck`) must report no errors in changed files.

> **Common pitfall**: Running `ruff check src/plumax/` instead of `ruff check .` misses lint errors in `tests/` and `scripts/`. CI runs `ruff check .` on the entire repo — always use `.` (repo root), not a subdirectory.

## Development Environment

**IMPORTANT**: Always use `uv run` when running Python tools or scripts (e.g., `pytest`, `python`, `ruff`, `ty`, `zensical`, `pre-commit`) so they run in the project environment. You do **not** need `uv run` for non-Python shell commands (e.g., `git`, `ls`, `cat`). Do NOT use the system Python directly.

## Compilation

Library code is not jitted inside: a function or module stays un-jitted, and the caller jits once at the top, around a whole step, loss or solve. The exception is an entry point that no caller can trace through, because it reads NumPy arrays or loops over a Python sequence; it may compile its JAX core once. Each such jit is listed here:

- `lagrangian.FootprintSimulator` compiles its case map (`_receptor_footprints` of the case's wind) with `jax.jit` at construction, since `step` hashes the NumPy context into the particle seed.
- `geo.CrossSectionalFlux` compiles its transect core (`_transect_table`, the rules, trace plans, fluxes and read pixels of all transects under one `jax.vmap`) with `jax.jit`, since it reads GeoArrays and NumPy masks; it compiles once per scene shape and node count.
- `population.fit_persistence` compiles its NUTS chains (one per record, under `jax.vmap`) with `jax.jit` once per call, since NumPyro's `initialize_model` traces the model eagerly on the first record and the chains then run as one `lax.scan`.
- `lagrangian.ensemble_footprints` maps every member wind through one module-level `eqx.filter_jit` of `_receptor_footprints`, since it reads the receptors with NumPy and loops over a Python list of winds; members of one wind structure share one compilation.

The `@jit` and `eqx.filter_jit` decorators in `gauss_plume`, `gauss_puff` and `les_fvm` predate this rule and are not a pattern to copy.

## Pull Request Descriptions

**Never replace or remove an existing PR title or description.** When reporting progress on a PR that already has a title and description, only append new checklist items or update the status of existing ones. The original content must be preserved in full.

This is a common failure mode: an agent called to make a small follow-up change will supply a fresh description scoped only to its own work, silently discarding all prior context. Always read the existing description first and treat it as the base.

## PR Title & Description Rules

**Do not change** the PR title or description between sessions except to:
- Correct a conventional-commits format violation in the title.
- Append new items to the description checklist.

Never rewrite the existing description; only add to it.

## Pull Request Review Comments

When addressing PR review comments, **resolve each review thread** after fixing it. Use the GitHub GraphQL API to list threads and resolve them:

```bash
# 1. List all review threads and their IDs for a PR
gh api graphql -f query='
  query($owner: String!, $repo: String!, $pr: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100) {
          nodes {
            id
            isResolved
            comments(first: 1) {
              nodes { body path line }
            }
          }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 2. Resolve a review thread by its node ID
gh api graphql -f query='mutation($threadId: ID!) { resolveReviewThread(input: {threadId: $threadId}) { thread { isResolved } } }' -f threadId=THREAD_ID
```

Workflow:
1. List review threads via the GraphQL query above to get thread node IDs
2. Address each thread with code changes
3. After pushing the fix, resolve each addressed review thread via the `resolveReviewThread` mutation
4. Do **not** resolve threads you haven't addressed

## Plans

Plans and design documents go in `.plans/` (gitignored, never committed). If a plan needs to be tracked long-term, create a GitHub issue with the same detail instead. **Never commit plan files to the repository.**

## GIT Safety Rules

- **NEVER** push to `main` or merge into `main` unless the user explicitly says "push to main" or "merge to main".
- **NEVER** push to any remote branch or run `git push` unless the user explicitly asks you to push. Only commit locally.
- Always work on feature branches.
- When the user says "merge the changes" or "merge the branch", they mean push the local branch to the remote — NOT merge into main.
- Always confirm before any action that affects shared branches (main, production, etc.).

## Documentation

The docs are built by **two tools** and deployed as one site (see `docs/README.md`):
**mystmd** builds the prose (home page, design roadmap, theory) from `docs/myst.yml`,
and **Zensical + mkdocstrings** builds the API reference from `docs/api/`, mounted at `/reference/`.

- **Build + verify**: `uv run poe docs` (runs `scripts/build_docs.py`: both builds, assembly into `public/`, and a link check across both halves)
- **Preview**: `uv run poe docs-serve` (build, then serve `public/` at :8000)
- **Validate only**: `uv run poe docs-check` (no themed HTML; no network needed for the theme)
- **API only**: `uv run poe docs-api`
- **Auto-deploy**: the `pages.yml` workflow deploys on every push to `main`; `docs.yml` builds and link-checks every PR

mystmd is a Node CLI: `npm install -g mystmd`. Prose pages are **MyST Markdown** (`:::{note}`, `::::{tab-set}`, `(label)=`), not MkDocs-Material syntax.

When writing docstrings, use **Google style** (enforced by `mkdocstrings` config).

Example notebooks are executed `.ipynb` files listed in the `toc` of `docs/myst.yml`; see `.github/instructions/docs-examples.instructions.md`.

## Commit Messages

All commit messages **must** follow the [Conventional Commits](https://www.conventionalcommits.org/) specification:

```
<type>[optional scope]: <description>

[optional body]

[optional footer(s)]
```

Valid types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.

Examples:
- `feat: add new data loading utility`
- `fix: correct off-by-one error in slice computation`
- `docs: update installation instructions`
- `chore: bump ruff to 0.9.7`
