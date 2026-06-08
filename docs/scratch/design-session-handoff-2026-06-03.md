# Design session handoff — 2026-06-03

Compact-survivable summary of the multi-turn design session on
pytyche docs structure, framing, and the prospective high-level API.
Pick up from here in the next session.

## State of play

### Merged to main
- MR 3 / 4 / 5 / 6 / 7 — docs-site stand-up, pages-CI fixes, README
  rewrite, research-history cleanup.
- Site live at https://tradcliffe2.gitlab.io/tyche/ (visibility
  still needs flipping to Everyone in Project Settings → Pages).

### Open
- **MR 8** — `docs/restructure-overview-and-getting-started`. Contains
  the intended-use → overview rename, Getting Started section,
  universal orphan check, landing-page rewrite, re-ranked
  public.rst. **Has known framing bugs** (see "MR 8 follow-up patch"
  below) — do not merge as-is.

### Closed without merge
- MR 7 (research-history move) — consolidated into MR 8.

## Decisions locked in this session

### Install architecture (locked)
- `pip install pytyche` / `uv add pytyche` gives a **fully functional
  CPU library** — base deps include `jax` (CPU wheel) + `bartz` +
  `numpyro`. No broken-out-of-the-box state.
- `uv add 'pytyche[gpu]'` upgrades JAX to `jax[cuda12]`. This is the
  canonical install command in docs.
- `uv` is the preferred install tool throughout docs; `pip` is the
  documented alternative but never the lead command.
- **No `[gpu]` bundling-into-base** — keep install lean for CPU-only
  users. The `[gpu]` extra is one flag away.

### Runtime detection (locked)
- `pytyche.check_setup()` — **top-level**, not under `diagnostics`.
  Returns structured dict + prints human-readable summary. Public
  helper.
- **Auto-warn once per process** on first call to any public fit
  entry (`fit_hurdle_bcf`, `fit_continuous_bcf`, `fit_binary_bcf`)
  if `jax.devices()` shows no CUDA device. `UserWarning`,
  `stacklevel=2`. Suppressible via `PYTYCHE_SUPPRESS_GPU_WARNING=1`
  or `warnings.filterwarnings`. No size-gate heuristic.

### Framing (locked)
- BATTLE / I-SPY 2 reference is **OUT** — every appearance in any
  user-facing doc. I keep reintroducing this; the next session
  should grep for it and check before committing anything.
- Cross-ref pattern (`*Context: see [intended-use]...*` on every
  concept doc) is **dead**. Already removed in MR 8 from 8 concept
  docs.
- Universal orphan-check test replaces the "every concept doc
  references intended-use" test. **Fail mode, not warn-only.**
- The new entry doc is `docs/concepts/overview.md` (was
  `intended-use.md`).

### API design preferences (locked)
- **Class-style API**, not fluent-builder. (`pytyche.experiment(...)`
  or similar — final name still open.)
- Layer 0 / Layer 1 API redesign is its own future openspec change
  (Thread C); the E2E tutorial below is the forcing function for
  its design.

### Threads
- **A. Framing validation** — converged. Replacement framing
  snippet is in MR 8's overview.md but with bugs (see follow-up).
- **B. Docs structural changes** — shipped as MR 8, follow-up
  patch owed.
- **C. Layers 0/1 API redesign** — deferred to own openspec change.
  E2E tutorial drives the design.
- **D. questions.json + admin UI** — **dropped**. The maintainer's
  opsx:apply doc-drift flow covers this.

## Subagent reports — key findings (preserve these)

Two background subagents finished in this session with substantive
reports. The full reports are in this conversation's transcript;
load-bearing distillations:

### From the old-tyche corpus + blog post

- **"Make principled Bayesian inference accessible to anyone who is
  capable of using Excel"** is the mission statement (CoreVision.md).
  Pytyche has no equivalent positioning statement.
- **Layer 1 returns prose, not numbers**: `insights.summary`,
  `insights.confidence`, `insights.recommendation`. The summary is
  formatted natural-language ("Treatment increases revenue by 18%
  [80% CI: 5%, 32%]. Driven by conversion (+22%). Recommendation:
  Focus on conversion optimization, not pricing."). Treated as
  foundational, not polish.
- **"Constraints are features"** is the explicit framing:
  - max depth 3 (interpretable)
  - min segment 10% of population (targetable)
  - min effect 2% (meaningful)
  - bootstrap validation required (stable)
  - target: 80%+ patterns persist after 3 months
- **Four-step progressive analysis journey**:
  Simple A/B → Compound Models → Segment Analysis → HTE Discovery.
  Pytyche should have an analogous on-ramp with a named demo flow.
- **Hypothesis-driven analysis is the typical starting point**;
  pattern-driven discovery is secondary. Both go through the same
  pipeline. Old-tyche allowed `device type, time of week, value
  range` as hypothesized segments with AND/OR composition; causal
  trees discover additional ones constrained to hypothesis-relevant
  features only.
- **Explicit comparison section** (vs cloud A/B / vs R-Python / vs
  black-box ML) — pytyche should have an analogous vs-section.
- **Probabilistic language house style**: "95% probability of
  improvement" not "p < 0.05"; "increased by" not "Δ ="; "likely"
  vs "possibly" depending on confidence level.
- **"Negative results matter — upper bounds are insights"** as a
  user-facing value prop, not just an internal honesty position.
- **Runtime capability detection on the result object** —
  `result.has_decomposition()`, `result.has_mixture_components()`
  are the "graduation signals" that tell the user to go deeper into
  Layer 2.
- **AI-agents blog**: "Design in types, implement with AI. Write your
  contracts first..." → contracts.py + ClaimLevel is the statistical
  analogue of this stance and the docs should say so explicitly.

### From pytyche's own concept docs

- **The two-gardens framing** (statistical-honesty.md) is the
  deepest claim in the corpus: algorithmic honesty (overfit search)
  vs operator honesty (cherry-picking from valid outputs) are
  **distinct problems with distinct mechanisms**. Calibration
  handles Garden 1; ClaimLevel + contracts.py handle Garden 2.
  Vanilla A/B doesn't confront Garden 2 because it has no
  segmentation surface to cherry-pick from.
- **The honesty paradox**: stronger CATE estimators produce
  more-credible-looking results, so ops trust them more —
  *including the spurious ones*. Governance scales with estimator
  power.
- **Hitsch 2024 / 5-segments-recover-99.5%**: in
  sequential-targeting.md. Five discrete segments capture ~99.5%
  of the value of full per-visitor personalization. THIS is the
  load-bearing interpretability argument; overview.md doesn't cite
  it.
- **Four-reason rejection of per-visitor propensities**
  (sequential-targeting.md lines 83–105):
  1. Instability — small estimate changes → large propensity swings
  2. Operational opacity — "a 50k-row propensity table is impossible
     for a merchandising team to act on"
  3. Statistical complexity — IPW issues, variance inflation
  4. Cross-channel scope — segments drive decisions, propensities
     don't
- **Empirical miscalibration numbers**: coverage degrades from 0.91
  at 30k to 0.60 at 1.2M without recalibration
  (bcf-calibration-at-scale.md). Cite this number; don't say
  "systematically overconfident" abstractly.
- **ε-clip controls retention** is the structural mechanism that
  lets you detect when you were wrong, NOT primarily an
  "interpretability surface."
- **"Speed isn't the contribution — speed is what unlocks the
  contribution"** is in README and ROADMAP, not in overview.md.
- **Multi-arm hypothesis-driven evolution is thin in the corpus**.
  The mechanic exists; the design intent of round-by-round
  hypothesis refinement (treatments start simple, get more complex
  as you learn) is in the maintainer's head but the docs don't
  defend it. Roadmap territory.

## MR 8 follow-up patch — owed corrections

Specific edits before MR 8 is mergeable:

1. **Drop the BATTLE / I-SPY 2 closing paragraph in overview.md.**
   I keep reintroducing this; next session: grep for "BATTLE" and
   "I-SPY" across all docs before any commit.
2. **Add "speed isn't the contribution" framing** somewhere visible
   in overview.md (it's in README + ROADMAP, not overview).
3. **Rewrite the "vanilla A/B testing" contrast** around:
   - Two-gardens framing
   - Hitsch 99.5% interpretability argument
   - Four-reason rejection of per-visitor
4. **Cite the empirical miscalibration numbers** (0.91 → 0.60
   coverage at 30k → 1.2M).
5. **Reframe ε-clip / controls retention** as "the structural
   mechanism that lets you detect when you were wrong" — not as
   "interpretability surface."
6. **Quickstart.md fix**: the `# ... unpack X / Z / Y_rev /
   propensity from bundle.observed ...` comment makes the snippet
   non-runnable. Either expand to the full ~12-line block (matches
   what Tutorial 1 actually does) or rewrite as a working minimum.
7. **Tutorial 1 install + JAX_PLATFORMS line**: lead with the GPU
   install per the locked decision; CPU pin should be hidden or
   tucked into a less jarring spot. Investigate making the testcode
   parser accept MyST `:hide:` so the CI-only env var doesn't appear
   in reader-visible code.

## E2E adaptive-enrichment tutorial — outline (work-in-progress)

This is the forcing function for the Layer 0/1 API design.
**Outline only**; the API names and shapes here are starter
strawmen, not commitments.

### What the tutorial proves out
- Hypothesis-driven (declared segments) + pattern-driven
  (discovered segments) through the same pipeline.
- Multi-arm with graduation as a first-class workflow.
- Per-round natural-language summaries you can brief stakeholders on.
- Calibration is baked into the canonical flow, not a separate step.
- Constraint defaults are visible and named.
- ε-clip + controls retention surfaced as the "detect drift"
  mechanism.
- Geometric visitor schedule (NOT a flat `n_per_round` — see notes).

### Round structure
3 rounds:
- Round 1: uniform allocation, declare hypothesized segments,
  discover additional ones.
- Round 2: narrow toward responders, add a second treatment arm.
- Round 3: mature segmentation, graduate winners, drop
  non-responders.

### Open API design questions (resolve in fresh session)

1. **Top-level class name.** `experiment` is better than `study` (per
   maintainer); still hunting for something better. Candidates worth
   considering: `Trial`, `Program`, `Campaign`, `Cycle`, `Loop`. Or
   a verb form (`pytyche.enrich(...)`, `pytyche.discover(...)`).
   Don't ship as `Study`.

2. **Geometric visitor schedule must be first-class.**
   `sequential.py:197-201` has `_round_n_visitors` with `fixed` or
   `geometric` (visitors double each round). The maintainer stated
   "sample size is geometric optimally" earlier in the session. Do
   NOT design the API around a flat `n_per_round`. Better shape
   probably:
   ```python
   experiment = pytyche.experiment(
       schedule=pytyche.GeometricSchedule(initial=10_000, growth=2.0),
       # or: schedule=pytyche.FixedSchedule(per_round=50_000),
       n_rounds=3,
       ...
   )
   ```
   Read sequential.py end to end before drafting; reference
   `TargetingSimConfig.visitor_schedule` field for terminology.

3. **Hypothesized segments shape.** Features (`["device_type",
   "is_returning"]`) or predicates (lambda v: ...)? Old-tyche
   supported both via builder helpers. Features are more PM-friendly.

4. **Prose summary mechanism.** Template strings vs LLM call vs
   both. Old-tyche `phase-2-revised.md` was template-based with
   confidence-aware word selection. LLM call introduces a runtime
   dep; templates are deterministic and PR-reviewable. Default:
   templates first; LLM as an optional escape hatch.

5. **Result object capability-detection** — mirror old-tyche's
   `CompoundPosterior → getDecomposition()` pattern:
   `insights.has_credible_segments()`, `insights.has_hte_signal()`,
   `insights.upper_bound_only()` as the graduation signals to
   reach into Layer 2.

6. **Mode bimodality** — same Study object accepts simulated rounds
   (with truth) or real rounds (truth = None). Don't bake template
   provenance into the config object the way
   `TargetingSimConfig.template_name` currently does.

### What to NOT carry forward from the draft I sketched

- The `n_per_round=50_000, n_rounds=3` shape (geometric scaling
  must be first-class)
- `Study(...)` as the class name (use `experiment` or better)
- `study.power()` / `study.recommendations()` method names (fine
  starter names but design from sequential.py mechanics outward)

## Repo-state pointers for the fresh session

- Branch `docs/restructure-overview-and-getting-started` has MR 8
  (open, needs the follow-up corrections above)
- Latest main: 2bdc81d (after MR 5 merge)
- Concept docs corpus is at `docs/concepts/` (9 docs); research
  history moved to `docs/scratch/` in the previous MR
- Sequential targeting loop: `src/pytyche/target/sequential.py`.
  **Read it end-to-end** before drafting the API.
- **Old-tyche (predecessor project, browser-native) cloned locally**
  at `/var/home/tim/projects/tyche-old/`. Has more material than
  the 4 docs I originally fetched — also includes:
  - `docs/ImplementationRoadmap.md`
  - `docs/issues.md`
  - `docs/phase-{0,1,2,3,4}-context.md` (+ `phase-2-revised.md`)
  - `src/` implementation: `core`, `inference`, `samplers`,
    `domain`, `analysis`, `causal`, `hooks`, `optimizers`, `ui`,
    `workers`, `types`, `tests`
  - `examples/` and `readme.md`

  Read end-to-end before drafting the E2E tutorial / API. The
  earlier subagent didn't have the full corpus.
- Docs-writer agent (the maintainer's separate project):
  `/var/home/tim/projects/nemotron-docs-agent/`

## Action sequencing recommended for the fresh session

1. **MR 8 follow-up patch** — small, mechanical. Grep for BATTLE
   first. Apply the 7 corrections above. Push to the same branch
   (or a new branch off main).
2. **Install + runtime detection MR** — pyproject change + install
   copy updates + `pytyche.check_setup()` + auto-warn. Small, self-
   contained.
3. **E2E adaptive-enrichment tutorial draft** — the big one. Read
   sequential.py end-to-end FIRST. Confirm naming (experiment vs
   other) and geometric-schedule shape with maintainer before
   drafting in full.

If running short on context after (1) and (2), defer (3) to its own
session entirely so it gets the depth it needs.
