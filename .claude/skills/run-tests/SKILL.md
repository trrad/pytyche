---
name: run-tests
description: Run pytyche tests at a chosen tier. Delegates to ./scripts/run-tests.sh.
user_invocable: true
---

Run pytyche tests at a chosen tier. Delegates to `./scripts/run-tests.sh`.

**Usage:**
```
/run-tests                → standard tier
/run-tests fast           → fast tier (unit logic only, parallel, ~20s)
/run-tests lint           → ruff check, the exact CI lint invocation
/run-tests docs           → sphinx -W html build, the exact CI docs gate
/run-tests full           → everything incl. slow + calibration
/run-tests calibration    → calibration scorecard tests only
/run-tests gpu            → GPU tier (see caveat below)
/run-tests <tier> -- -k pattern   → extra args pass through to pytest
```

**Steps:**

1. **Parse arguments** — `tier` (default `standard`) plus optional
   pass-through args after `--`. Valid tiers: `lint`, `docs`, `fast`,
   `standard`, `full`, `calibration`, `gpu`.

2. **Choose dispatch mode**
   - **Inline (blocking):** `lint`, `docs`, `fast`.
   - **Background (`run_in_background=True` on the Bash call):**
     `standard`, `full`, `calibration` — these run minutes; read the
     output file to monitor (never `| tail` an in-flight command).
   - **GPU tier:** the script's `gpu` tier wraps the pytyche-gpu
     container, which is STALE relative to current practice — prefer
     running GPU tests directly in the dev environment:
     `uv run pytest tests/test_bcf/test_contract.py -m gpu`.
     NEVER run GPU-tier tests concurrently with any other JAX process
     (fingerprints and wall-clock both degrade).

3. **Run**
   ```bash
   ./scripts/run-tests.sh <tier> [-- extra args]
   ```

4. **Report** — pass/fail counts, failure names, total runtime.

**Guardrails:**
- Never modify test files — this skill only runs tests.
- Respect CLAUDE.md test cadence: targeted files during iteration;
  full tiers only at logical checkpoints, not per-edit.
