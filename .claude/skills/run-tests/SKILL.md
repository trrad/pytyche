---
name: run-tests
description: Run tests for a project area. Detects area from CWD or accepts explicit area/tier arguments.
user_invocable: true
---

Run tests with automatic area detection and tier selection. Delegates to `./scripts/run-tests.sh`.

**Usage:**
```
/run-tests                → detect area from CWD, standard tier
/run-tests fast           → detect area from CWD, fast tier
/run-tests full           → detect area from CWD, full tier
/run-tests pytyche        → pytyche, standard tier
/run-tests pytyche fast   → pytyche, fast tier
/run-tests all            → all areas, standard tier, parallel background agents
/run-tests all full       → all areas, full tier, parallel background agents
```

**Steps:**

1. **Parse arguments**

   Parse the input into `area` (optional) and `tier` (optional, default: `standard`).
   - Valid areas: `pytyche`, `storefront`, `dbt`
   - Valid tiers: `fast`, `standard`, `full`
   - If only one word and it matches a tier name, treat as tier (area from CWD)
   - If only one word and it matches an area name, treat as area (standard tier)
   - `all` is a special area that dispatches all areas in parallel

2. **Detect area from CWD (if not specified)**

   Check which project subdirectory the user is in:
   - CWD contains `pytyche/` or is under `pytyche/` → `pytyche`
   - CWD contains `storefront/` or is under `storefront/` → `storefront`
   - CWD contains `dbt/` or is under `dbt/` → `dbt`
   - At repo root → ask user which area to test
   - Cannot determine → ask user

3. **Run tests**

   Invoke the script:
   ```bash
   ./scripts/run-tests.sh <area> <tier> [-- extra args]
   ```

   The script handles all area/tier command mapping, directory changes, and container checks.
   Extra args after tier (or `--`) are passed through to the underlying test runner (pytest/vitest/dbt test).

4. **Dispatch mode**

   - **Inline (blocking):** Single area, `fast` or `standard` tier. Run the script directly with the Bash tool and show output.
   - **Background agent:** Any of these conditions:
     - `full` tier on `pytyche` (calibration tests take minutes)
     - `all` area (multiple areas)

   For background dispatch, use the Task tool:
   ```
   Task (subagent_type: general-purpose, model: haiku, run_in_background: true):
     description: "Run <area> tests (<tier>)"
     prompt: |
       Run this test command and report the results:
       ```bash
       ./scripts/run-tests.sh <area> <tier>
       ```
       Report: pass/fail count, any failures with names, total runtime.
   ```

   For `all`, dispatch one background agent per area in parallel (in a single message with multiple Task tool calls). After all complete, aggregate results.

5. **Report results**

   ```
   ## Test Results: <area> (<tier>)
   <pass/fail summary>
   <failure details if any>
   ```

   For `all`, show results per area.

**Guardrails:**
- Never modify test files — this skill only runs tests
- The script handles directory changes, container checks, and error messages
