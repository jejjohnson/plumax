---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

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
  in the `toc` of `docs/myst.yml` under the part and chapter they cover in
  `docs/notebooks/tutorials.md`; see
  `.github/instructions/docs-examples.instructions.md`.
