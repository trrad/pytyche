# Pytyche

Bayesian causal inference library for zero-inflated outcomes — GPU-accelerated joint hurdle BCF, simulation-based calibration, sequential targeting.

**Stack:** JAX (bartz) + NumPy + SciPy + scikit-learn + arviz. Optional: StochTree (CPU BCF backend), pyyaml (config).

**Target:** Pip-installable Python library (3.11+). Optional GPU container for SBC sweeps. Open-source under MIT.

## Development Principles

- **Start with WHY.** Before any change, articulate why it's needed. Surfaces alternatives, catches shortcuts, prevents rabbit-holing.
- **When in doubt, ask.** Don't guess at requirements or invent behavior.
- **One correct path.** No fallback chains, no "try A then B then C". If the correct path fails, surface the error — don't silently degrade. Multiple code paths require explicit spec justification.
- **Errors must be visible.** Never swallow exceptions. Especially during research and sweep work, failures should be loud.
- **Types are contracts.** No `cast(Any, x)` to dodge the type checker. If types don't fit, the design needs to change — not the type checker.
- **YAGNI.** Don't build until you need it. Three uses before you refactor or standardize.
- **SOLID / DRY / KISS.** Simplicity wins.
- **Use battle-tested libraries.** Prefer JAX/NumPy/SciPy idioms. Build on bartz for BART/BCF kernels rather than reimplementing.
- **Read the docs first.** Before using a library, framework, or API — check the actual documentation. Don't guess at API shapes, CLI flags, or behavior.
- **Write maintainable software.** Readable code, minimum-needed abstraction, good docstrings on public symbols.
- **Estimate first, THEN scale.** Software estimation works the way real engineers do it: break the work into parts, give a rough sizing for each part (the *raw* gut estimate — what you actually believe each part will take, no padding for known bias), THEN multiply by a scale factor that absorbs your systematic mis-estimation. The order matters: if you adjust during sizing because you "know" you mis-estimate, the scale factor gets applied to an already-adjusted number and the calibration breaks. Raw estimates must stay raw — that's what the factor calibrates against. The scale factor is the durable signal — if part A came in at 0.5× the raw estimate (i.e. half the time), part B is also likely 0.5× the raw estimate, because the *consistency* of complexity-misjudgment is more reliable than any individual gut number. **Log raw-predicted vs actual** to `docs/scratch/claude-estimate-calibration.md` (log the raw number, not the scaled one — otherwise the factor drifts toward 1 over time as you absorb your own correction).
  - **Direction matters.** Real human engineers typically under-estimate, so their scale factor sits >1 (they need to inflate). Claude in this project has consistently OVER-estimated dev work — predicted durations have come in substantially longer than reality — so the scale factor sits <1 (deflate). Don't default to a >1 factor "just in case"; use the latest factor from the calibration log. If the log is empty / insufficient, label the estimate as **uncalibrated** and don't apply a default factor at all.
  - **Scope: dev effort only.** This rule applies to human-Claude collaborative engineering work (time to implement a feature, debug something, refactor scope). It does NOT apply to GPU wallclock, sweep duration, disk usage, or other quantities that are measurable / calculable from known unit costs × n_units. Those go in concrete bench artifacts or are derived inline ("4 min/fit × 50 fits = ~3.3 GPU-hr"), not the calibration log.
  - Don't volunteer dev-effort estimates as load-bearing framing — opening a response with "this is a quarter of work" or "~3 weeks" before the user asked biases their planning toward whatever number you pulled out of your ass.
  - When the user asks: give the decomposed raw estimate, then apply the scale factor explicitly, then hand them a range. "Each part is raw ~1 day × 5 parts = 5 days raw × 0.5× scale (per log entries) = ~2.5 days, ±1 day." The two numbers stay separately visible so the calibration loop has something to land on next time.
- **Refer to work descriptively, not by opaque IDs.** Bare "C.7", "B.6", "Z.13", "D.2", "Q11" require the reader to cross-reference tasks.md / design.md and produce no signal on hover. Say "write the pilot result doc (tasks.md 4.7)" instead — the descriptive phrase carries meaning, the parenthetical lets the reader locate the source if they want. Same for spec scenarios, design decisions, open questions, and section-roman-numeral references inside any artifact.
- **`uv sync --extra X` removes packages from extras you don't list.** This is uv's documented behavior, not a bug, but it's a footgun in this repo because the project has editable `[tool.uv.sources]` for bartz + stochtree (and several heavy optional groups like `gpu` / `cpu-bcf` / `tracking`). Running `uv sync --extra dev` will silently remove the editable forks and GPU deps. **Always use `uv sync --all-extras`** for environment work in this repo, OR explicitly name every extra you need. For ad-hoc editable installs, prefer `uv pip install -e <path>` over `uv sync` so the rest of the env is left alone.

## Documentation

Documentation is a first-class output of the development process, not an afterthought. Pytyche is open-source — its docs are part of its product surface. **Documentation is a first-class SDLC artifact: code changes surface their doc impact at proposal time; doc updates ship in the same change as the code they describe.**

- **Design-target anchor:** Every concept doc inherits its framing from `docs/concepts/intended-use.md`, which identifies adaptive-enrichment RCTs (BATTLE / I-SPY 2 family) as pytyche's primary design target. CI (`tests/test_docs/test_concept_cross_refs.py`) enforces that every other concept doc cross-references it.
- **Diátaxis framework:** Separate tutorials, how-to guides, reference, and explanation. Don't mix.
- **Reference (auto-generated):** Sphinx + sphinx-autodoc + myst-parser from docstrings on every public symbol.
- **Concept docs (`docs/concepts/`):** Why BCF for hurdle outcomes, what SBC is, the contracts.py honest-uncertainty system, the GPU/CPU backend split rationale.
- **Tutorials & how-to guides — written alongside use, not upfront.** "How to run an SBC sweep" gets written WHILE we design and run the first sweep. Captures what actually worked, not what was planned.
- **Specs vs concepts:** If it has testable scenarios → OpenSpec spec. If it explains *why* and *how things relate* → concept doc.
- **Runnable examples:** Code samples in docs should just work. If an example can be tested, it should be.

### Documentation as SDLC artifact

Every doc under `docs/` (except auto-generated reference, `_build/`, and `meta/health.md`) carries YAML frontmatter conforming to `docs/_schemas/frontmatter.schema.json`. Required fields: `title`, `review-state`, `last-human-review`, `depends-on`, `owner`. Optional: `quadrant`, `tags`, `sources`.

- **Three review states:** `drafting` (initial state for migrated and new docs), `reviewed` (second human has confirmed technical accuracy; drift here warns but doesn't fail CI), `polished` (third pass has confirmed prose quality and example correctness; drift here fails CI).
- **Drift detector** (`tools/docs/doc_drift.py`) compares each doc's `last-human-review` against `git log` of its `depends-on` paths. A doc is "drifted" when any depended-on source has commits dated after `last-human-review`. Polished-tier drift is a CI failure; lower tiers are reported on the doc-health dashboard but don't block.
- **Polish-score reporter** (`tools/docs/doc_polish.py`) aggregates `review-state` counts plus the count of `owner: unowned` docs. Output feeds the doc-health dashboard.
- **Doc coverage tests** (`tests/test_docs/`) run on every MR touching `docs/` or `src/`: public-symbol docstring coverage stable-or-increasing vs `docs/coverage-baseline.json`; executable `{testcode}` blocks run cleanly; intra-site `:doc:`/`:ref:` cross-references resolve; every non-anchor concept doc cross-references `intended-use.md`; frontmatter schema valid on every doc.

### opsx integration

Documentation is wired into the change workflow itself:

- **`opsx:new`** — the proposal template includes a `## Documentation Impact` section. The validator refuses proposals that lack a populated section when `## What Changes` mentions paths under the documented public surface (the eight modules curated in `Reference > Public API`). Changes touching only internal helpers, `pytyche.research.*`, `pytyche.bcf.cpu_gfr`, `vendor/`, `tools/`, or `tests/` do not trigger the requirement at proposal time.
- **`opsx:apply`** — reads the proposal's `## Documentation Impact` section and dispatches a doc-update task per bullet alongside the code tasks in the same batch. Doc-update tasks update body content and bump `last-human-review` to today's date.
- **`opsx:verify`** — runs the frontmatter validator against any doc the change modified, and runs the drift detector pre-vs-post on the polished tier for any change that touches `src/` (regardless of whether the proposal-time validator fired — this is the empirical backstop).

## OpenSpec

Spec-driven changes to library behavior go through OpenSpec.

- **Standing specs** (`openspec/specs/`): Source of truth for what the library does.
- **Changes** (`openspec/changes/`): Proposal → specs → design → tasks → apply → verify → sync → archive.
- **When to use:** New capabilities (a new generator template, a new MCMC proposal type), behavior changes, public API additions, anything needing design decisions.
- **When to skip:** Trivial fixes, internal refactors, doc tweaks, performance work without behavior change.
- **Commands:** `/opsx:new <name>`, `/opsx:ff <name>`, `/opsx:apply <name>`, `/opsx:verify <name>`, `/opsx:sync <name>`, `/opsx:archive <name>`.

### Mandatory gates

```
/opsx:ff → /opsx:apply → openspec validate → /opsx:verify → /opsx:sync → openspec validate → /opsx:archive
```

- Never archive without verifying.
- Never sync without validating.
- If `openspec validate` fails, fix it before proceeding.

### Spec format

- Requirements: `### Requirement: Descriptive Name`
- Scenarios: `#### Scenario: Name` under their requirement
- Delta specs use `## ADDED/MODIFIED/REMOVED Requirements`
- Standing specs use `## Requirements`

## Project Structure

```
src/pytyche/
├── bcf/                  # Hurdle BCF inference
│   ├── kernels.py        # GPU primitives (fused scatter-add, dual-forest evaluation)
│   ├── lml.py            # Sufficient statistics, log-marginals, gamma prior
│   ├── config.py         # GPUBCFConfig + result dataclasses
│   ├── preprocess.py     # Covariate quantilization, basis encoding
│   ├── diagnostics.py    # BCF-specific (between-chunk, tau quantiles)
│   ├── continuous.py     # Phase 1 — continuous BCF
│   ├── binary.py         # Phase 2 — binary/probit BCF
│   ├── cpu_gfr.py        # StochTree CPU GFR fallback
│   ├── gfr.py            # GPU GFR warm-start
│   └── hurdle/           # Joint hurdle BCF (Phase 4)
│       ├── compose.py        # fit_hurdle_bcf, _compose_hurdle_cates
│       ├── correction.py     # compute_channel_correction
│       ├── model.py          # fit_joint_hurdle_bcf, single-chain step
│       ├── orchestration.py  # Chunk machinery, multi-chain dispatch
│       ├── proposals.py      # Hurdle grow/prune, init_hurdle_forest
│       └── step.py           # _hurdle_step_forest
├── generate/             # Programmatic DGP generators
├── calibrate/            # SBC + isotonic R(p) recalibration
├── target/               # Sequential targeting (Thompson allocation)
├── compare/              # Variant comparison + monitoring
├── diagnostics/          # General convergence diagnostics (R-hat, ESS)
│   └── run_monitor.py    # Operational resource monitoring (RunLog, HWMonitor, ResourceSummary)
├── research/             # Alternative implementations kept for comparison/diagnostic value (not public API)
├── contracts.py          # ClaimLevel + observed-vs-truth types
└── ...
```

Tests in `tests/` matching source structure. Contract suite for the BCF public API at `tests/test_bcf/test_contract.py`.

## Experiment tracking — use `dvc repro`, not raw script invocations

Calibration SBC sweeps and downstream stages run through DVC, not via direct
`python scripts/...` invocations. The pipeline (`dvc.yaml` at repo root +
`params.yaml`) defines four stages: `train_sweep`, `test_sweep`,
`fit_corrections`, `evaluate_layered`. Run via:

```bash
dvc repro train_sweep         # full train sweep (~5 GPU-hr at n_configs=50)
dvc repro test_sweep          # test sweep (~1 GPU-hr at n_configs=10)
dvc repro fit_corrections     # fit R(p) + scale-family on train sweep
dvc repro evaluate_layered    # apply correction to test sweep, score
```

`dvc repro` wires up the manifest writer + dvclive metrics in
`scripts/calibration_sweep_v2.py` and runs with `params.yaml`-driven sweep
IDs so the output paths are stable. Direct `python scripts/calibration_sweep_v2.py`
invocations still work (the script reads `--output-dir` + `--master-seed`
etc.) but skip the canonical pipeline shape and may produce un-tracked
sweep dirs. Use direct invocation only for one-off exploratory runs
(e.g., `--n-configs 3 --dry-run` for argparse smoke), not for pilot or
production sweeps. See `docs/concepts/experiment-tracking.md` for the
manifest schema + dvclive integration rationale.

## Type checking — `uv run pyright` is canonical

CI invokes pyright via `uv run pyright`, which uses the version pinned in the `dev` extra and runs inside the `.venv` where JAX, scipy stubs, etc. are resolvable. A bare `pyright` on PATH (e.g., one installed at the system level by an IDE / language-server integration) does NOT have JAX in its import graph and reports false-positive errors on `src/pytyche/bcf/hurdle/{model,step,orchestration}.py` (the type checker can't resolve `jnp.split()` cleanly without JAX type stubs). Ignore those reports; the CI gate is `uv run pyright`.

If an IDE shows pyright errors that don't appear under `uv run pyright`, the IDE is using the wrong binary. Fix the IDE's interpreter / pyright config to point at `.venv/bin/pyright` (or equivalent), not the system install.

## Testing

- **Fast tier:** Layer 0/1 contract tests + unit tests (CPU-only, no MCMC).
- **Standard tier:** Statistical tests (MCMC, ML model fits, CPU JAX). Default for CI.
- **GPU tier:** Layer 2/3 contract tests + end-to-end (requires CUDA-capable JAX). `@pytest.mark.gpu`.
- **Calibration tier:** SBC sweep regression checks. On-demand.

Entry point: `./scripts/run-tests.sh [tier]`. GPU tier wraps `podman run` against the pytyche-gpu container.

### Running tests during development — DON'T run the full suite per small change

The bartz mcmcstep regression alone takes 4–7 minutes. Running it after every small edit destroys iteration speed and burns user time. Default behaviour:

- **After a small targeted change:** run only the directly-affected test file(s) (`pytest path/to/test_specific.py`). This usually completes in <60s.
- **At a logical checkpoint** (e.g., done with a stage, about to commit): run the focused subset that was actually modified, and rely on CI for the full regression.
- **Before commit at a section boundary:** run the full bartz regression once. Not per-edit.
- **Profile per-test cost** before deciding to run a suite: `pytest --collect-only -q` + `pytest --durations=10` give you the time budget. If a test is >10s, treat each run as expensive.

### Never tail piped output for in-flight commands

A long bash command piped to `| tail -N` BUFFERS — `tail` can only emit after the upstream finishes. So during execution there's nothing to read; the command appears hung even when it's making progress. This breaks both interactive monitoring and the harness's mid-execution check via `Read` on the output file.

Instead:
- For long commands, use `run_in_background=True` so the harness writes stdout/stderr to a file you can `Read` mid-execution.
- If you must tee for both inline display and later parsing, use `2>&1 | tee /tmp/output.log` (writes to file as it goes) — never `2>&1 | tail -N` as the only sink.
- For "show me the last N lines after this completes," use the file: `Read` it with the appropriate offset, don't pre-truncate via `tail`.

## SBC as a Regression Metric

Treat SBC sweeps as something you check after every significant change, not as a one-shot publication artifact. The cheap-sweep cadence:

- **100 seeds × 3-4 well-chosen DGPs**, runs in ~1-2 hours on a single GPU
- After every BCF / calibration / methodology change
- Compares against prior R(p) calibration curves to catch regression
- The 1000-seed publication sweep is the *final commit*, not the gating one

## Git

- Repo: GitLab — `tradcliffe2/tyche` (the package is `pytyche` on PyPI; the GitLab project is `tyche` for URL brevity)
- License: MIT — chosen to match bartz's license (the GPU BART implementation pytyche builds on)
- Commits read as if written by the human developer
- No Co-Authored-By lines, no AI signatures
- Branch protection on `main` — all changes via merge request
- Pre-push hook: `.githooks/pre-push` blocks direct push to main. Set up with `git config core.hooksPath .githooks`
- One MR per change. Commit during implementation (orchestrator commits after each batch), not at the end.

## Subagent Context

`CLAUDE-AGENT.md` — implementation subagent guide (TDD methodology, JAX/JIT testing patterns, reporting format, dispatch-flow `---QUESTION---` sentinel). Referenced by `/opsx:apply` when dispatching implementers. Companion: `docs/concepts/testing-philosophy.md` (the "why" behind the testing practices).

Worktree isolation supported — subagents can run with `isolation: "worktree"` for parallel dispatch.

## CI / Publishing

GitLab CI:
- On push to any branch: fast + standard tier tests
- On MR: full test suite (CPU); GPU tier on self-hosted runner if available
- On tag (e.g. `v0.1.0`): build sdist + wheel, build GPU container, publish to PyPI + GitLab container registry

GPU container at `containers/Containerfile.gpu`. Published as `registry.gitlab.com/tradcliffe2/tyche:gpu-<tag>`.
