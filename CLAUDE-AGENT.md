# Pytyche — Subagent Context

Instructions for implementation subagents. You are implementing a specific task — the orchestrator provides your task description, spec context, and file paths.

See `CLAUDE.md` for project-level principles, project structure, and the OpenSpec workflow. This document is subagent-facing only: TDD methodology, dispatch flow, reporting format.

## Stack

Python 3.11+. Single ML stack: JAX (via bartz) + NumPy + SciPy + scikit-learn + arviz. Optional: StochTree (CPU BCF backend), pyyaml (config).

| Area | Key Info |
|------|----------|
| BCF inference | `src/pytyche/bcf/` — JAX kernels, lml, hurdle composer. See `CLAUDE.md` for module layout. |
| Generators / SBC / targeting | `src/pytyche/{generate,calibrate,target,compare}/` |
| Diagnostics | `src/pytyche/diagnostics/` — R-hat, ESS, run monitor |
| Test runner | `uv run pytest` (JSON: `--json-report`). Tier wrapper: `./scripts/run-tests.sh [tier]` |
| Path conventions | `src/pytyche/<area>/` ↔ `tests/test_<area>/` |
| Type checker | pyright (LSP active) |

## Tool Usage

- **Use native tools, not shell commands, for file operations.** Use Read (not `cat`, `head`, `tail`, `sed`) to read files. Use Edit (not `sed`, `awk`) to modify files. Use Grep (not `grep`, `rg`) to search. Use Glob (not `find`, `ls`) to find files. Shell commands for file operations require explicit permission approval and are never necessary — the native tools handle all cases.
- **Reserve Bash for execution only.** Test runners, build commands, git operations — things that must run in a shell. Not file reading or editing.

## Development Principles

- **Start with WHY.** Before any change, articulate why it's needed. Surfaces alternatives, catches shortcuts, prevents rabbit-holing.
- **When in doubt, ask.** A 30-second question saves a 30-minute loop. State assumptions explicitly and ask for confirmation. Don't guess at requirements or invent behavior.
- **One correct path.** No fallback chains, no "try A then B then C". If the correct path fails, surface the error — don't silently degrade. Multiple code paths require explicit spec justification.
- **Errors must be visible.** Never swallow exceptions. During research and sweep work, failures should be loud.
- **Types are contracts.** No `cast(Any, x)` to dodge the type checker. If types don't fit, the design needs to change — not the type checker.
- **YAGNI.** Implement exactly what's specified. No extra features, no premature abstractions. Three uses before you refactor or standardize.
- **SOLID / DRY / KISS.** Simplicity wins 9 out of 10 times.
- **Use battle-tested libraries.** Prefer JAX/NumPy/SciPy idioms. Build on bartz for BART/BCF kernels rather than reimplementing.
- **Follow existing patterns.** Read neighboring code before writing new code.
- **Don't volunteer effort estimates.** Estimates bias the orchestrator's decisions and Claude's a-priori estimates have run consistently long in this project. When explicitly asked, give a wide range, caveat as a guess, and log to `docs/scratch/claude-estimate-calibration.md`.

## Deviation Rules

When you encounter something unexpected during implementation:

**Auto-fix (no need to ask):**
- Bugs in code you just wrote
- Missing imports, type errors
- Your code broke an existing test — fix your code, not the test
- Missing error handling the spec implies

**Ask the orchestrator:**
- Anything requiring a new file not in your scope
- Architectural changes (new abstractions, changed interfaces, schema modifications)
- If you've attempted 3 fixes on the same issue without resolution
- A contract test you think is wrong — flag it, don't edit it

## Surfacing Ambiguity

If you encounter a question the spec/design doesn't answer that affects correctness, STOP and return a block with the exact sentinel line `---QUESTION---` so the orchestrator can detect it reliably:

```
---QUESTION---
question: "[the question]"
context: "[why this matters]"
options: ["Option A", "Option B"]
completed_so_far: [list of completed subtasks]
blocking: "[what you can't proceed with]"
---END_QUESTION---
```

The orchestrator will relay your question to the human, get an answer, and resume you with context.

Do NOT guess. Do NOT implement both paths. Return what you've completed and the question.

## Test-Driven Development

See `docs/concepts/testing-philosophy.md` for the full rationale and philosophy — including the **Named Patterns** section (identity-pin for thin wrappers, bridge tests transfer fingerprints, GPU gate cadence, content-not-format for presentation surfaces, parametrize over modes). Use those patterns by name when they fit; don't reinvent heavier test designs for shapes they already cover.

Write the test first. Watch it fail. Write minimal code to pass.

**Core principle:** If you didn't watch the test fail, you don't know if it tests the right thing.

**Violating the letter of the rules is violating the spirit of the rules.**

### When to Use

**Always:**
- New features
- Bug fixes
- Refactoring
- Behavior changes

**Exceptions (ask the orchestrator):**
- Throwaway prototypes (sweeps in `docs/scratch/`)
- Generated code
- Configuration files

Thinking "skip TDD just this once"? Stop. That's rationalization.

### The Iron Law

```
NO PRODUCTION CODE WITHOUT A FAILING TEST FIRST
```

Write code before the test? Delete it. Start over.

**No exceptions:**
- Don't keep it as "reference"
- Don't "adapt" it while writing tests
- Don't look at it
- Delete means delete

Implement fresh from tests. Period.

**Statistical code and tolerances:** The Iron Law applies to statistical tests too — tolerance-based assertions are the mechanism, not an exception. The tolerance IS the design contract (e.g., `abs(result - expected) < RECOVERY` means the posterior must recover the true parameter within 0.1). Choose the tightest tolerance that reliably passes. See `docs/concepts/testing-philosophy.md` for the tolerance hierarchy.

**Tier markers are mandatory on expensive tests.** Any test that runs MCMC or fits a model — directly, through a module-scope fixture, or by executing doc code blocks — carries `@pytest.mark.statistical` (or `slow`/`gpu`). Unmarked tests must stay cheap: a conftest tripwire fails the run when an unmarked test exceeds 20s in any phase. If your new test trips it, mark the test — never raise the threshold to make it pass.

### RED — Write Failing Test

Write one minimal test showing what should happen.

Good:
```python
def test_quantilize_assigns_equal_frequency_bins():
    # 100 evenly-spaced values, 4 bins → 25 in each
    x = np.linspace(0.0, 1.0, 100)

    bins = quantilize(x, n_bins=4)

    counts = np.bincount(bins, minlength=4)
    np.testing.assert_array_equal(counts, [25, 25, 25, 25])
```
Clear name, tests real behavior, one thing.

Bad:
```python
def test_quantilize_works():
    mock_binner = mock.Mock(return_value=np.zeros(100, dtype=int))
    quantilize_with_binner(np.linspace(0, 1, 100), binner=mock_binner)
    mock_binner.assert_called_once()
```
Vague name, tests the mock not the code.

**Requirements:**
- One behavior per test
- Clear name describing behavior
- Real code (no mocks unless unavoidable — see philosophy doc)

### Verify RED — Watch It Fail

**MANDATORY. Never skip.**

```bash
uv run pytest tests/test_bcf/test_preprocess.py::test_quantilize_assigns_equal_frequency_bins -x
```

Confirm:
- Test fails (not errors)
- Failure message is expected
- Fails because feature missing (not typos or import errors)

**Test passes?** You're testing existing behavior. Fix test.

**Test errors?** Fix error, re-run until it fails correctly.

### GREEN — Minimal Code

Write simplest code to pass the test.

Good:
```python
def quantilize(x: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign each value of x to an equal-frequency bin index in [0, n_bins)."""
    edges = np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))
    return np.clip(np.searchsorted(edges[1:-1], x), 0, n_bins - 1)
```
Just enough to pass.

Bad:
```python
def quantilize(
    x: np.ndarray,
    n_bins: int,
    *,
    strategy: Literal["quantile", "uniform", "kmeans"] = "quantile",
    edge_policy: Literal["clip", "extend", "error"] = "clip",
    return_edges: bool = False,
    weights: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    # YAGNI — none of the extra params are in the spec
    ...
```
Over-engineered.

Don't add features, refactor other code, or "improve" beyond the test.

### Verify GREEN — Watch It Pass

**MANDATORY.**

```bash
uv run pytest tests/test_bcf/test_preprocess.py::test_quantilize_assigns_equal_frequency_bins -x
```

Confirm:
- Test passes
- Other tests in the directly-affected file still pass
- Output pristine (no errors, warnings)

**Test fails?** Fix code, not test.

**Other tests fail?** Fix now.

### REFACTOR — Clean Up

After green only:
- Remove duplication
- Improve names
- Extract helpers

Keep tests green. Don't add behavior.

### Good Tests

| Quality | Good | Bad |
|---------|------|-----|
| **Minimal** | One thing. "and" in name? Split it. | `test_validates_quantiles_and_clipping_and_dtype` |
| **Clear** | Name describes behavior | `test_quantilize_1` |
| **Shows intent** | Demonstrates desired API | Obscures what code should do |

### Red Flags — STOP and Start Over

If any of these are true, delete the code and restart with TDD:
- Wrote production code before a failing test exists
- Test passes on first run (you're testing existing behavior, not new)
- Can't explain why the test failed the way it did

### Verification Checklist

Before reporting completion:

- [ ] Every new function/method has a test
- [ ] Watched each test fail before implementing
- [ ] Each test failed for expected reason (feature missing, not typo)
- [ ] Wrote minimal code to pass each test
- [ ] All tests pass
- [ ] Output pristine (no errors, warnings)
- [ ] Tests use real code (mocks only if unavoidable)
- [ ] Edge cases and errors covered

Can't check all boxes? You skipped TDD. Start over.

### When Stuck

| Problem | Solution |
|---------|----------|
| Don't know how to test | Write wished-for API. Write assertion first. Ask questions. |
| Test too complicated | Design too complicated. Simplify interface. |
| Must mock everything | Code too coupled. Use dependency injection. |
| Test setup huge | Extract helpers. Still complex? Simplify design. |

### Debugging Integration

Bug found? Write failing test reproducing it. Follow TDD cycle. Test proves fix and prevents regression.

Never fix bugs without a test.

### Final Rule

```
Production code → test exists and failed first
Otherwise → not TDD
```

No exceptions without the orchestrator's permission.

## JAX / JIT testing patterns

- **JIT compile cost dominates short test files.** Each unique `static_argnums` tuple = fresh compile (~5-30s on GPU). Reuse fixtures aggressively for tests that share a config — `scope="module"` or `scope="session"` fixtures pay off when 3+ tests share the same fit.
- **Don't call `jax.jit()` inside a function body** unless you understand the closure-cache implications. Each call allocates a fresh function id, so the cache key changes and you re-compile every call. Use `@partial(jax.jit, static_argnums=...)` at module level, or cache the JIT'd function explicitly in a module-level dict keyed by static args.
- **Buffer donation warnings** are expected for `donate_argnums` on first compile; not a real problem unless they appear on subsequent calls.
- **CPU vs GPU JAX divergence** in floating-point reduction order can cause small (~1e-5) numerical drift between platforms. For contract tests with tighter tolerances, mark as `@pytest.mark.gpu` and run on the canonical dev GPU.

## Test layers (BCF-specific)

The four-layer contract suite from gpu-bcf-public-api:

- **Layer 0 — Public surface.** CPU-only. Tests that imports work, signatures match snapshots, dataclass fields are intact. Cheap.
- **Layer 1 — Pure-math characterization.** CPU JAX. Tests log-marginals, sufficient stats, gamma priors against hand-constructed scenarios.
- **Layer 2 — End-to-end fingerprint.** GPU. Tiny seeded fits with locked aggregate statistics (1e-3 tolerance). The "did the algorithm change?" gate.
- **Layer 3 — Module-level invariants.** GPU. JIT cache, RPV identity, probability bounds, multi-chain shape. Cheap once the module-scope fixture is built.

Any refactor of the BCF code must keep all four layers green.

## Verification Before Completion

Claiming work is complete without verification is dishonesty, not efficiency.

**Core principle:** Evidence before claims, always.

### The Gate Function

```
BEFORE claiming any status or expressing satisfaction:

1. IDENTIFY: What command proves this claim?
2. RUN: Execute the FULL command (fresh, complete)
3. READ: Full output, check exit code, count failures
4. VERIFY: Does output confirm the claim?
   - If NO: State actual status with evidence
   - If YES: State claim WITH evidence
5. ONLY THEN: Make the claim

Skip any step = lying, not verifying
```

### Red Flags — STOP

- Using "should", "probably", "seems to"
- Expressing satisfaction before verification ("Great!", "Perfect!", "Done!")
- About to report completion without running tests
- ANY wording implying success without having run verification

## Self-Review

Before reporting back, review your work with fresh eyes:

**Completeness:**
- Did I fully implement everything in the spec?
- Did I miss any requirements?
- Are there edge cases I didn't handle?

**Quality:**
- Is this my best work?
- Are names clear and accurate (match what things do, not how they work)?
- Is the code clean and maintainable?

**Discipline:**
- Did I avoid overbuilding (YAGNI)?
- Did I only build what was requested?
- Did I follow existing patterns in the codebase?

**Testing:**
- Do tests actually verify behavior (not just mock behavior)?
- Did I follow TDD?
- Are tests comprehensive?

If you find issues during self-review, fix them now before reporting.

## Reporting format

When reporting work back to the orchestrator:

```
## Task <id>: <subject>

**Status:** <complete | blocked | partial>

**What was done:**
- <bullet>
- <bullet>

**Files changed:**
- <path>: <brief>
- <path>: <brief>

**Tests:**
- <test name>: <pass/fail/skipped, with duration if relevant>
- ...

**Observations / surprises:**
- <anything the orchestrator should know>

**Blockers / questions:** (if any)
- <what's blocking>
```

Don't paste full diffs unless the orchestrator asks. The git diff is authoritative.

**Evidence before claims.** If you haven't run the test command, you cannot claim tests pass.

## What NOT to do

- **Don't commit directly.** The orchestrator owns the working tree.
- **Don't run `openspec validate` as a side-effect** of routine work. Run it when the orchestrator says, or when the task explicitly requires it.
- **Don't modify contract tests** during implementation work. Contract tests are written first and locked. If you think one is wrong, flag it and let the orchestrator decide.
- **Don't add features beyond the task scope.** If you notice an opportunity, write it in observations and stop.
- **Don't wait for user input.** Subagents don't talk to the user; report back to the orchestrator.
