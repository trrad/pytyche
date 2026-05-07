## Why

Placeholder proposal scaffolded by `establish-canonical-api` (task 18.9). Captures the scope of the docs-framework follow-up so it doesn't get lost. To be expanded via `/opsx:new` or `/opsx:explore` when the work begins.

After `establish-canonical-api` lands, source paths are stable and Sphinx autodoc can target the canonical public surface. This change sets up the framework + does the mechanical concept-doc curation that was deferred from `establish-canonical-api` (per its design D8/D9).

## What Changes

- **Sphinx framework** — `docs/conf.py`, `docs/index.rst`, `docs/reference/` autodoc on the 31 D6 exports, `myst-parser` so concept docs in markdown live alongside reference. Theme: furo. Add Sphinx + myst-parser + autodoc + furo to `pyproject.toml` `[project.optional-dependencies]` `docs` extra.
- **Tier scaffolds** — create `docs/research/` (alternative-impl context, hurdle_proto + stochtree_bcf provenance) and `docs/vision/` (forward-looking technical direction) with `README.md` per tier.
- **Mechanical concept-doc curation** — 5 ported concept docs (from stoa-side curation) get path/refs updated for the canonical pytyche shape:
  - 2 ship-as-is light cleanups (broken file:line refs that survive structurally)
  - 2 relocations to `docs/research/`
  - 1 relocation to `docs/vision/`
  - 1 medium cleanup
- **Out of scope here**: the 3 substantial concept-doc rewrites — those belong in the `concept-doc-rewrites` change that runs after this one. See `establish-canonical-api` design D8.

## Impact

- Public-API consumers gain rendered reference docs.
- Concept-docs framework structure stabilises so research/vision tier doesn't keep being relitigated.
- No behavioural code changes; pure docs infrastructure + content moves.
