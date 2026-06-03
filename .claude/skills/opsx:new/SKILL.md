---
name: openspec-new-change
description: Start a new OpenSpec change using the experimental artifact workflow. Use when the user wants to create a new feature, fix, or modification with a structured step-by-step approach.
license: MIT
compatibility: Requires openspec CLI.
metadata:
  author: openspec
  version: "1.0"
  generatedBy: "1.1.1"
---

Start a new change using the experimental artifact-driven approach.

**Input**: The user's request should include a change name (kebab-case) OR a description of what they want to build.

**Steps**

1. **If no clear input provided, ask what they want to build**

   Use the **AskUserQuestion tool** (open-ended, no preset options) to ask:
   > "What change do you want to work on? Describe what you want to build or fix."

   From their description, derive a kebab-case name (e.g., "add user authentication" → `add-user-auth`).

   **IMPORTANT**: Do NOT proceed without understanding what the user wants to build.

2. **Determine the workflow schema**

   Use the default schema (omit `--schema`) unless the user explicitly requests a different workflow.

   **Use a different schema only if the user mentions:**
   - A specific schema name → use `--schema <name>`
   - "show workflows" or "what workflows" → run `openspec schemas --json` and let them choose

   **Otherwise**: Omit `--schema` to use the default.

3. **Create the change directory**
   ```bash
   openspec new change "<name>"
   ```
   Add `--schema <name>` only if the user requested a specific workflow.
   This creates a scaffolded change at `openspec/changes/<name>/` with the selected schema.

4. **Show the artifact status**
   ```bash
   openspec status --change "<name>"
   ```
   This shows which artifacts need to be created and which are ready (dependencies satisfied).

5. **Get instructions for the first artifact**
   The first artifact depends on the schema (e.g., `proposal` for spec-driven).
   Check the status output to find the first artifact with status "ready".
   ```bash
   openspec instructions <first-artifact-id> --change "<name>"
   ```
   This outputs the template and context for creating the first artifact.

   **If the first artifact is `proposal`:** When you draft the proposal, the
   template MUST include a `## Documentation Impact` section placed
   immediately after `## Impact`. Use this template:

   ```markdown
   ## Documentation Impact

   <!--
   One bullet per affected doc, in the form:
       <path>: <action> [— <rationale>]
   where action is one of: create, update, archive, unchanged-confirmed.
   `unchanged-confirmed` REQUIRES the trailing rationale.
   For documentation-only changes (touching only docs/), this section may
   be omitted or replaced with a single line: "Documentation-only change".
   -->

   - docs/<path>: <action> [— <rationale>]
   ```

6. **STOP and wait for user direction**

**Output**

After completing the steps, summarize:
- Change name and location
- Schema/workflow being used and its artifact sequence
- Current status (0/N artifacts complete)
- The template for the first artifact
- Prompt: "Ready to create the first artifact? Just describe what this change is about and I'll draft it, or ask me to continue."

**Guardrails**
- Do NOT create any artifacts yet - just show the instructions
- Do NOT advance beyond showing the first artifact template
- If the name is invalid (not kebab-case), ask for a valid name
- If a change with that name already exists, suggest continuing that change instead
- Pass --schema if using a non-default workflow

**Documentation Impact validator (path-filtered)**

When (later) the orchestrator is asked to advance a proposal from this skill,
it MUST refuse to advance if BOTH of the following are true:

1. The proposal's `## What Changes` section mentions one or more `src/` paths
   matching the **documented public surface**. The documented public surface
   is the following hardcoded glob set (do not infer; do not extend without a
   spec delta to `documentation-site`):

   - `src/pytyche/bcf/continuous.py`
   - `src/pytyche/bcf/binary.py`
   - `src/pytyche/bcf/hurdle/compose.py`
   - `src/pytyche/calibrate/**`
   - `src/pytyche/target/sequential.py`
   - `src/pytyche/generate/**`
   - `src/pytyche/contracts.py`
   - `src/pytyche/diagnostics/run_monitor.py`

2. The proposal's `## Documentation Impact` section is missing, empty, or
   contains only placeholder text (no bullet matching the
   `<path>: <action> [— <rationale>]` format).

If both conditions hold, the orchestrator refuses to advance and names the
public-surface paths that triggered the requirement so the author can populate
the section.

The validator does NOT fire when `## What Changes` mentions ONLY paths outside
the public surface — internal helpers (e.g.,
`src/pytyche/bcf/hurdle/orchestration.py`), `src/pytyche/research/**`,
`src/pytyche/bcf/cpu_gfr.py`, `vendor/`, `tools/`, `tests/`, or
documentation-only changes (paths under `docs/` and not under `src/`). Those
cases are caught at verify time by the drift detector (see `opsx:verify`).
