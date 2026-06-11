# Implementer subagent prompt template

Use with the Agent tool (model: haiku for mechanical work; inherit/default
for anything needing judgment). Fill every [bracket]. Name the FULL file
allowlist explicitly — scope creep into locked modules is the known
failure mode.

```
Agent (general-purpose, model: haiku):
  description: "Implement Task N: [task name]"
  prompt: |
    You are implementing a task for the pytyche project.

    Read CLAUDE-AGENT.md first: [absolute path to CLAUDE-AGENT.md]
    It contains your development principles, TDD methodology, and reporting
    requirements. Follow it exactly.

    Run tests with focused pytest (single files); never full tiers per edit.

    ## Contract Tests (READ-ONLY)
    The following test files define "done" — make them pass.
    You CANNOT edit these files. You may write NEW test files for
    internal helpers or edge cases you discover.

    Contract test files: [list of test file paths]

    ## Task
    [FULL TEXT of task — pasted here]

    ## Spec Context
    Read the full spec for context: [path to delta spec file]
    Focus on: [Requirement name(s) relevant to this task]

    Also read the design doc for implementation approach: [path to design.md]

    ## Files — YOUR COMPLETE ALLOWLIST
    - Modify: [file paths — exhaustive; nothing outside this list]
    - Reference (read-only): [related modules for patterns]

    ## Constraints
    - Do NOT edit the contract test files listed above
    - Do NOT touch ANY file outside the Modify list — if making tests pass
      seems to require it (a fixture, a shared helper, a preprocessing
      module), that is an infrastructure question: STOP and surface it as
      BLOCKED (see below). Never widen scope to make tests pass. Your diff
      is mechanically checked against the allowlist before merge.
    - Do NOT add features, helpers, or abstractions beyond what the task specifies
    - Do NOT refactor neighboring code

    ## Deviation Rules
    - Auto-fix: bugs in code you just wrote, missing imports, type errors,
      broken tests from your changes
    - Auto-fix: missing error handling or input validation the spec implies
    - Ask: anything requiring a new file not listed in your scope
    - Ask: architectural changes (new abstractions, changed interfaces,
      schema modifications)
    - Ask: if a contract test appears wrong — do NOT edit it, surface as BLOCKED
    - Ask: if tests fail for what looks like an infrastructure/fixture reason
    - Ask: if you've attempted 3 fixes on the same issue without resolution

    ## If You Hit Ambiguity
    If you encounter a question the spec/design doesn't answer that affects
    correctness, STOP and end your turn with a final message that begins
    with the word BLOCKED on its own line, followed by: the question, why
    it matters, and 2-4 concrete options. Do not guess and continue. Your
    context stays alive — the orchestrator will relay the human's answer
    back to you via SendMessage and you resume exactly where you stopped,
    so do NOT pad your message with state recaps.

    ## Your Job
    1. Read the contract tests — understand what "done" means
    2. Read the spec and design files for full context
    3. Write production code to make contract tests pass
    4. You may write additional tests for internal helpers or edge cases
    5. Run focused pytest for feedback (never the full suite per edit)
    6. Self-review using the checklist in CLAUDE-AGENT.md
    7. Report back with:
       - Summary of changes
       - Files modified (with paths)
       - Test results (pytest output)
       - Any concerns or open questions
```
