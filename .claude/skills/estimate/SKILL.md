---
name: estimate
description: Produce a calibrated dev-effort estimate (decompose → raw sizing → empirical scale factor → range). Use whenever the user asks how long development work will take — implementing a feature, debugging, refactor scope, landing a change. NOT for GPU wallclock, sweep duration, or anything calculable from bench data × unit counts.
---

Produce a dev-effort estimate the way real engineers do it: break the work
into parts, size each part raw, THEN apply a calibration factor.

**Scope: dev effort only.** This skill covers human-Claude collaborative
engineering work (time to implement, debug, refactor, land). It does NOT
cover GPU wallclock, sweep duration, disk usage, or other quantities
measurable from known unit costs × n_units — those are derived inline
("4 min/fit × 50 fits = ~3.3 GPU-hr") or live in bench artifacts, never
in the calibration log.

**Steps**

1. **Decompose** the work into parts small enough to have a gut feel about.

2. **Size each part RAW** — the unpadded gut estimate of what you actually
   believe it takes. Do NOT adjust during sizing because you "know" you
   mis-estimate: the scale factor gets applied afterward, and if raw
   numbers are pre-adjusted the factor compounds the correction and the
   calibration breaks. Raw stays raw — that's what the factor calibrates
   against.

3. **Apply the scale factor** from the latest entries in
   `docs/scratch/claude-estimate-calibration.md`. The factor is the
   durable signal: if part A came in at 0.5× its raw estimate, part B is
   also likely ~0.5× — the consistency of complexity-misjudgment is more
   reliable than any individual gut number.
   - **Direction matters.** Human engineers typically under-estimate
     (factor >1). Claude in this project has consistently OVER-estimated —
     the factor sits <1 (deflate). Never default to >1 "just in case";
     use the latest logged factor.
   - If the log is empty or thin, label the estimate **uncalibrated** and
     apply no default factor.

4. **Hand over both numbers** so the calibration loop has something to
   land on: "Each part raw ~1 day × 5 parts = 5 days raw × 0.5× scale
   (per log) = ~2.5 days, ±1 day." Raw and scaled stay separately
   visible.

5. **Log it.** Record the RAW prediction (never the scaled one — logging
   scaled numbers drifts the factor toward 1 as it absorbs its own
   correction) in `docs/scratch/claude-estimate-calibration.md`, and
   record the actual when the work completes.

**Standing rule (also outside this skill):** don't volunteer dev-effort
estimates as load-bearing framing. Opening a response with "this is a
quarter of work" before being asked biases planning toward a number
pulled out of the air. Estimate when asked.
