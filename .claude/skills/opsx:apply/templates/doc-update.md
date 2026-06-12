# Doc-update subagent prompt template

One task per `## Documentation Impact` bullet. Fill every [bracket].

```
Agent (general-purpose, model: haiku):
  description: "Doc-update: [doc path] ([action])"
  prompt: |
    You are updating a documentation file as part of an OpenSpec change.

    ## Affected doc
    [absolute path to the doc, e.g. docs/concepts/intended-use.md]

    ## Action
    [create | update | archive | unchanged-confirmed]

    ## Rationale (if provided in the proposal bullet)
    [rationale text or "none"]

    ## Body content
    Update the doc's body to match the code change in this OpenSpec
    change. Read the relevant source files (named in the proposal's
    `## What Changes` and in this change's spec deltas) to understand
    what shifted. If the action is `create`, scaffold a new doc that
    matches the surrounding Diátaxis quadrant's conventions. If the
    action is `archive`, follow the project's doc-archival convention
    (see CLAUDE.md). If the action is `unchanged-confirmed`, do NOT
    modify body content — only refresh frontmatter as below.

    Writing bar: docs are PUBLIC product surface. Reader-facing prose
    only — no internal rationale, no development narration, no
    "we chose X because our CI" notes. Comments and notes must make
    sense to a user who never saw this change.

    ## Frontmatter
    Update the doc's YAML frontmatter:
    - `last-human-review`: set to today's ISO date.
    - `review-state`: bump if the update materially changed the doc
      (e.g., demote `polished` → `reviewed` if the doc now needs a
      re-polish pass; leave unchanged for typo-level or
      `unchanged-confirmed` updates).
    - `depends-on`: only durable paths — NEVER `openspec/changes/...`
      (those vanish at archive and break the validator).
    - Other fields: leave unchanged unless the update genuinely
      invalidates them.

    ## Reporting
    Report files modified and any concerns about the update.
```
