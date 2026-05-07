# Agent Implementation Guide

Trimmed instructions for implementation subagents dispatched by `/opsx:apply` or invoked directly.

## TDD methodology

1. **RED.** Write the failing test that specifies the behavior. The test must fail for the *right* reason — not because of an import error, not because the function doesn't exist yet, but because the actual behavior is wrong.
2. **GREEN.** Write the minimum code that makes the test pass. Resist over-implementing.
3. **REFACTOR.** With tests green, clean up. Extract duplication, name things clearly.
4. **Commit.** Each batch of 2-3 tasks gets one commit. Orchestrator owns the commit; subagents don't commit directly.

Tests come first. If a task says "implement X", the corresponding test task should already be done. If not, write the test first.

## Coding standards

- **Public API:** every public function/class has a docstring. Public means: anything imported in `src/pytyche/__init__.py` or any submodule's `__init__.py`. Docstrings drive the auto-generated reference docs — make them good.
- **Internal helpers** (underscore-prefixed): docstring optional, but if the function does something non-obvious (a JIT compile pattern, an unusual JAX idiom, a numerical workaround), comment the why.
- **Type annotations:** required on public API signatures. Optional on internal helpers but encouraged.
- **No `cast(Any, x)`** to dodge the type checker. If types don't fit, the design needs adjustment.
- **One module, one concern.** If a file is doing two things, split it.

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

## What NOT to do

- **Don't commit directly.** The orchestrator owns the working tree.
- **Don't run `openspec validate` as a side-effect** of routine work. Run it when the orchestrator says, or when the task explicitly requires it.
- **Don't modify contract tests** during implementation work. Contract tests are written first and locked. If you think one is wrong, flag it and let the orchestrator decide.
- **Don't add features beyond the task scope.** If you notice an opportunity, write it in observations and stop.
- **Don't wait for user input.** Subagents don't talk to the user; report back to the orchestrator.
