# Claude Estimate Calibration Log

Tracks Claude's a-priori **software-development effort / duration** estimates against actual outcomes. Aim: derive an empirical scale factor and apply it to future dev estimates.

## Scope

**In scope:** how long *human-Claude collaborative engineering work* takes. Implementation of a feature, debugging effort, refactor scope, time to land a change.

**Out of scope:** program runtime, GPU wallclock, sweep duration. Those are calculable from bench data (e.g. `bench/results/wallclock_grid_*.csv`) and are not "estimation" in the sense this doc tracks. Don't log those here.

## How to use

When Claude volunteers a dev-effort estimate (or gives one when asked), log a row:

| Date | Task | Claude's estimate | Actual | Scale factor (actual / est) | Notes |
|------|------|-------------------|--------|-----------------------------|-------|

After 5-10 entries, compute the rolling median scale factor and apply it to any new estimate. Always show the user the raw estimate **and** the calibrated estimate when the calibration sample is non-empty.

## Operating rules (mirrored from `CLAUDE.md`)

- Don't volunteer estimates unprompted.
- When asked: give a range, caveat as a guess, log the prediction here at the time of estimation, log the actual when the work completes.
- The scale factor is observation, not punishment.

## Log

| Date | Task | Estimate | Actual | Scale | Notes |
|------|------|----------|--------|-------|-------|
| 2026-05-12 | Perturb-CV kernel implementation (parallel to rotation/PGBART exploration) | "~3 days" (echoed from independent-review subagent) | not implemented yet | TBD | Caveat: this is a subagent number Claude repeated. To be re-logged with Claude's own pre-work estimate, then with actual after implementation. |

## Observed pattern

Insufficient entries; no scale factor yet.

## Estimation method note

When asked to estimate dev work, prefer:
1. Identify the closest comparable past entry in this log; quote its scale factor.
2. If no comparable, give a wide range and label as "uncalibrated guess."
3. Decompose into named subtasks where possible — each subtask is its own log entry once executed.
