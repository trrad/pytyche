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
- **Comments read in the context of the code, not the development effort.** No "pre-migration" / "renamed from" / "stays" narration, no restating what the adjacent line visibly does. State only constraints the code can't show; the change story lives in commit messages and task notes.
- **Dev-effort estimates go through the `estimate` skill** (decompose → raw sizing → empirical scale factor → range; logs to `docs/scratch/claude-estimate-calibration.md`). Standing rule: don't volunteer estimates as load-bearing framing — estimate when asked.
- **Refer to work descriptively, not by opaque IDs.** Bare "C.7", "B.6", "Q11" require the reader to cross-reference tasks.md / design.md and produce no signal on hover. Say "write the pilot result doc (tasks.md 4.7)" — the descriptive phrase carries meaning, the parenthetical locates the source. Same for spec scenarios, design decisions, and open questions in any artifact.
- **`uv sync --extra X` removes packages from extras you don't list.** Documented uv behavior, but a footgun here: the project has editable `[tool.uv.sources]` for bartz + stochtree and heavy optional groups (`gpu` / `cpu-bcf` / `tracking`). `uv sync --extra dev` silently removes the editable forks and GPU deps. **Always `uv sync --all-extras`**, or name every extra you need. For ad-hoc editable installs prefer `uv pip install -e <path>` so the rest of the env is left alone.

## Documentation

Pytyche is open-source — docs are product surface, and a first-class SDLC artifact: code changes surface their doc impact at proposal time, and doc updates ship in the same change as the code they describe.

- **Diátaxis framework:** Separate tutorials, how-to guides, reference, and explanation. Don't mix.
- **Concepts** (`docs/concepts/`, entry point `overview.md`): the *why* — BCF for hurdle outcomes, SBC, the contracts.py honest-uncertainty system, backend split rationale.
- **Reference:** auto-generated (Sphinx autodoc/autosummary) from docstrings; the curated public surface lives in `docs/reference/public.rst` and is mirrored by the coverage test's module list.
- **Tutorials & how-to guides are written alongside use, not upfront** — capture what actually worked.
- **Specs vs concepts:** testable scenarios → OpenSpec spec; why-and-how-things-relate → concept doc.
- **Runnable examples:** code samples in docs must work. `{testcode}` blocks are executed by the docs test suite; tutorial `{code-cell}` notebooks execute at build time (`nb_execution_mode = "cache"` — re-runs only when cells change).
- **Executed-tutorial conventions:** real fit budgets (never shrink a tutorial to uselessness for CI speed — the canonical adaptive tutorial fits 350k visitors on the dev GPU, ~15 min when its cells change); reader-facing prose only (runtime notes describe what the reader experiences, never internal rationale); cells end in bare expressions so reprs render. The canonical tutorial executes on GPU at semi-real sizes (owner ruling 2026-06-12: realistic-scale fits on consumer hardware ARE the product demo — never design around a forced-CPU constraint); the older single-fit tutorials still pin `JAX_PLATFORMS=cpu` in-cell. **Building the docs site therefore requires a CUDA-capable machine**; the CI `docs-build`/`pages` jobs are ruled off until this machine is registered as the GPU GitLab CI runner (plan of record, now as-needed rather than post-L1). Colab companion carries the reader-executable path.
- **Owner review of docs:** serve the built HTML over tailscale (`python3 -m http.server <port> --bind 0.0.0.0 --directory docs/_build/html`) and hand off. `last-human-review` records the review date; the OWNER decides review-state transitions — hold-at-drafting is a valid outcome.

Every doc under `docs/` (except generated reference, `_build/`, `meta/health.md`) carries YAML frontmatter per `docs/_schemas/frontmatter.schema.json` (`title`, `review-state`, `last-human-review`, `depends-on`, `owner` required). Review states: `drafting` → `reviewed` (technical accuracy confirmed; drift warns) → `polished` (prose + examples confirmed; drift **fails CI**). The drift detector (`tools/docs/doc_drift.py`) flags any doc whose `depends-on` paths have commits newer than `last-human-review`; `tools/docs/doc_polish.py` feeds the doc-health dashboard. Doc coverage tests (`tests/test_docs/`) gate every MR touching `docs/` or `src/`: docstring coverage vs `docs/coverage-baseline.json` (stable-or-increasing), executable blocks, cross-references, frontmatter schema. NOTE: doc `depends-on` must reference durable paths — never `openspec/changes/...` (those vanish at archive and break the validator).

The opsx workflow enforces the doc loop: proposals touching the curated public surface require a populated `## Documentation Impact` section (`opsx:new`), apply dispatches a doc task per bullet alongside code (`opsx:apply`), and verify re-runs the frontmatter + drift checks as the empirical backstop (`opsx:verify`). Details live in the skills themselves.

## OpenSpec

Spec-driven changes to library behavior go through OpenSpec.

- **Standing specs** (`openspec/specs/`): Source of truth for what the library does.
- **Changes** (`openspec/changes/`): Proposal → specs → design → tasks → apply → verify → sync → archive.
- **When to use:** New capabilities, behavior changes, public API additions, anything needing design decisions.
- **When to skip:** Trivial fixes, internal refactors, doc tweaks, performance work without behavior change.
- **Commands:** `/opsx:new <name>`, `/opsx:ff <name>`, `/opsx:apply <name>`, `/opsx:verify <name>`, `/opsx:sync <name>`, `/opsx:archive <name>`.

### Mandatory gates

```
/opsx:ff → /opsx:apply → openspec validate → /opsx:verify → /opsx:sync → openspec validate → /opsx:archive
```

- Never archive without verifying.
- Never sync without validating.
- If `openspec validate` fails, fix it before proceeding.
- Every `MODIFIED` requirement in a delta needs a standing-spec counterpart — if none exists, it's `ADDED` (a mismatch validates locally but fails at sync).

### Spec format

- Requirements: `### Requirement: Descriptive Name`
- Scenarios: `#### Scenario: Name` under their requirement
- Delta specs use `## ADDED/MODIFIED/REMOVED Requirements`
- Standing specs use `## Requirements`

## Project Structure

```
src/pytyche/
├── bcf/                  # BCF inference
│   ├── dispatch.py       # pt.fit — auto-selects the entry point from observed data
│   ├── config.py         # GPUBCFConfig + the three result dataclasses (+ analysis methods)
│   ├── kernels.py        # GPU primitives (fused scatter-add, dual-forest evaluation)
│   ├── lml.py            # Sufficient statistics, log-marginals, gamma prior
│   ├── preprocess.py     # Covariate quantilization, basis encoding
│   ├── diagnostics.py    # BCF-specific (between-chunk, tau quantiles)
│   ├── continuous.py     # Continuous BCF (observed-based wrapper + private core)
│   ├── binary.py         # Binary/probit BCF (observed-based wrapper + private core)
│   ├── cpu_gfr.py        # StochTree CPU GFR fallback
│   ├── gfr.py            # GPU GFR warm-start
│   └── hurdle/           # Joint hurdle BCF; public fit_hurdle_bcf(pooling=...) in __init__.py
│       ├── compose.py        # _fit_independent_hurdle_bcf (private two-stage core)
│       ├── model.py          # _fit_joint_hurdle_bcf (private joint core)
│       ├── orchestration.py  # Chunk machinery, multi-chain dispatch
│       ├── proposals.py      # Hurdle grow/prune, init_hurdle_forest
│       └── step.py           # _hurdle_step_forest
├── analysis/             # L2 analysis surface: analyze, fit_policy_tree, thompson_allocation,
│                         #   apply_calibration, recommendation_summary, evaluate_against_truth
├── viz/                  # Static matplotlib primitives (PEP 562 lazy import)
├── generators/           # Programmatic DGP generators
├── calibrate/            # SBC + layered R(p) recalibration + Calibration artifact
├── target/               # Pre-L1 sequential research loop (superseded by sequential-experiment-api)
├── compare/              # Legacy comparison path (DecisionThresholds; pre-analysis-surface)
├── diagnostics/          # Convergence diagnostics (R-hat, ESS) + run_monitor.py (RunLog, HWMonitor)
├── research/             # Alternative implementations kept for comparison value (not public API)
├── _internal/            # Fit-boundary extraction adapter, observed-stash freeze
├── contracts.py          # ClaimLevel + observed-vs-truth contract types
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
IDs so the output paths are stable. Use direct invocation only for one-off
exploratory runs (e.g., `--n-configs 3 --dry-run` for argparse smoke), not
for pilot or production sweeps. See `docs/concepts/experiment-tracking.md`
for the manifest schema + dvclive rationale.

## Testing

- **Fast tier:** Layer 0/1 contract tests + unit tests (CPU-only, no MCMC). Runs parallel (`-n auto`, xdist) with `JAX_PLATFORMS=cpu` — ~20s; statistical/GPU tiers stay sequential (GPU concurrency rule below).
- **Standard tier:** Statistical tests (MCMC, ML model fits, CPU JAX). Default for CI.
- **GPU tier:** Layer 2/3 contract tests + end-to-end (requires CUDA-capable JAX). `@pytest.mark.gpu`.
- **Calibration tier:** SBC sweep regression checks. On-demand.

**Tier markers ARE the contract — mark every MCMC/fit-running test.** The fast tier's "no MCMC" is enforced only by `@pytest.mark.statistical` (or `slow`/`gpu`), and fit work enters through three doors: test functions, module-scope **fixtures** (cost hides in setup time), and **executed doc code blocks** (the fit lives in the `.md`, not the test file). `integration` implies `statistical` (enforced mechanically in `tests/conftest.py`), and a conftest **tripwire fails any unmarked test exceeding `PYTYCHE_TIER_TRIPWIRE_SECONDS`** (default 20s/phase) — if it fires, mark the test; raise the env var only for legitimately slow environments. History: 2026-06-11, ~620s of unmarked MCMC had accumulated in the fast tier (681s → 20s once marked).

Entry point: `./scripts/run-tests.sh [tier]`. GPU-tier tests run directly in the dev environment (dev image with GPU passthrough): `uv run pytest tests/test_bcf/test_contract.py -m gpu`. The `run-tests.sh gpu` tier still wraps the pytyche-gpu container — stale relative to current practice; intended for hosts without passthrough. **Never run GPU-tier tests (or any GPU fit) concurrently with other JAX processes** — fingerprints and wall-clock both degrade. **GPU fingerprint cadence:** re-run at numerics-adjacent section boundaries only — name-surface, docs, and wiring changes provably can't move numerics (bridge tests carry the guarantee to the public surface); state which case applies when ticking the task.

### Running tests during development — DON'T run the full suite per small change

The bartz mcmcstep regression alone takes 4–7 minutes. Running it after every small edit destroys iteration speed and burns user time. Default behaviour:

- **After a small targeted change:** run only the directly-affected test file(s) (`pytest path/to/test_specific.py`). This usually completes in <60s.
- **At a logical checkpoint** (e.g., done with a stage, about to commit): run the focused subset that was actually modified, and rely on CI for the full regression.
- **Before commit at a section boundary:** run the full bartz regression once. Not per-edit.
- **Profile per-test cost** before deciding to run a suite: `pytest --collect-only -q` + `pytest --durations=10` give you the time budget. If a test is >10s, treat each run as expensive.
- **When a suite is unexpectedly slow: profile ONCE, fix everything, confirm ONCE.** Add `--durations=50` to the first slow run (the harness scripts pass extra args through: `./scripts/run-tests.sh fast -- --durations=50`), fix every offender it names, then re-run once. Never bisect by repeated full-suite runs — each "confirm the partial fix" run burns the full suite cost (lesson recorded 2026-06-11: three consecutive 7–11 min runs that one instrumented run would have replaced).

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
