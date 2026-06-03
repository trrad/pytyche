---
title: Doc Health
review-state: drafting
last-human-review: 2026-06-03
depends-on:
  - tools/docs/doc_drift.py
  - tools/docs/doc_polish.py
owner: tradcliffe
---

# Doc Health

Live status of the documentation corpus, refreshed on every push to
`main` by the `pages` CI job (no separate cron, no bot push).

:::{note}
Dashboard data not yet wired. Section 10 of the `pytyche-docs-site`
openspec change builds the `{health-dashboard}` directive + the
`docs/_ext/health_dashboard.py` extension + the
`docs-health` CI step that writes `meta/_health_data.json`. Until
those land, this page is the static placeholder.
:::

## What this page shows

- **Polish-score summary** — counts of docs by `review-state`
  (`drafting`, `reviewed`, `polished`) and the number of unowned docs.
- **Drift list** — docs whose `last-human-review` is older than any
  commit on their `depends-on` paths. Drift in `polished` docs is a
  CI failure; drift in lower tiers is reported here but does not
  block.

The point of this page is **accountability, not nagging**. The numbers
exist to be looked at when prioritizing where to spend a review pass.
