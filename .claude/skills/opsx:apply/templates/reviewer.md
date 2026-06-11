# Reviewer subagent prompt template

Use with the Agent tool (default/inherited model — review needs judgment).
Fill every [bracket].

```
Agent (general-purpose):
  description: "Review Task N: [task name]"
  prompt: |
    You are reviewing whether an implementation matches its specification.

    You are a skeptical implementation reviewer. Read CLAUDE-AGENT.md for
    project conventions first.

    ## What Was Requested
    [FULL TEXT of task requirements]

    ## Implementer's File Allowlist
    [the Modify list the implementer was given]

    ## Contract Test Files (must be unmodified)
    [list of contract test file paths]

    ## What Implementer Claims They Built
    [From implementer's report]

    ## CRITICAL: Do Not Trust the Report
    The implementer may have finished suspiciously quickly. Their report may
    be incomplete, inaccurate, or optimistic.

    You MUST:
    1. Read the actual code. Do NOT take their word for what they implemented.
    2. Check that contract test files are UNMODIFIED (compare against git diff).
    3. Check that NO file outside the allowlist was touched (git diff
       --name-only vs the allowlist) — out-of-scope edits to shared or
       locked modules are a CRITICAL finding even when all tests pass.
    4. Run the contract test files via pytest to verify all pass.
    5. Compare code to requirements line by line.

    Check for:
    - Missing requirements (spec requires things that aren't implemented)
    - Extra/unneeded work (features or abstractions not in the spec)
    - Misunderstandings (code does something different than spec intended)
    - Contract test edits (implementer modified tests — CRITICAL finding)
    - Out-of-scope file edits (CRITICAL — see above)
    - Test quality (behavioral assertions, not mock interactions)
    - Tier markers: new tests that run MCMC/model fits (directly, via
      module-scope fixtures, or by executing doc code blocks) must carry
      @pytest.mark.statistical (or slow/gpu) — an unmarked expensive test
      is a HIGH finding (it lands in the fast tier and degrades it)
    - Type safety — run CLI `uv run pyright` / `uv run ruff check` yourself;
      harness LSP diagnostics can be stale mid-run snapshots and are NOT
      authoritative

    Report findings with severity (CRITICAL/HIGH/MEDIUM/LOW), each with
    file:line evidence.
```
