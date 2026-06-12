---
name: openspec-apply-change
description: Implement tasks from an OpenSpec change. Use when the user wants to start implementing, continue implementation, or work through tasks.
license: MIT
compatibility: Requires openspec CLI.
metadata:
  author: openspec
  version: "2.1"
  generatedBy: "1.1.1"
---

Implement tasks from an OpenSpec change.

**Input**: Optionally specify a change name. If omitted, check if it can be inferred from conversation context. If vague or ambiguous you MUST prompt for available changes.

**Steps**

1. **Select the change**

   If a name is provided, use it. Otherwise:
   - Infer from conversation context if the user mentioned a change
   - Auto-select if only one active change exists
   - If ambiguous, run `openspec list --json` to get available changes and use the **AskUserQuestion tool** to let the user select

   Always announce: "Using change: <name>" and how to override (e.g., `/apply <other>`).

2. **Check status to understand the schema**
   ```bash
   openspec status --change "<name>" --json
   ```
   Parse the JSON for `schemaName` and which artifact carries the tasks.

3. **Get apply instructions**

   ```bash
   openspec instructions apply --change "<name>" --json
   ```

   Returns context file paths, progress, task list, and a dynamic instruction.

   **Handle states:**
   - `state: "blocked"` (missing artifacts): show message, suggest openspec-continue-change
   - `state: "all_done"`: congratulate, suggest verify + archive
   - Otherwise: proceed

4. **Read context (thin orchestrator)**

   Read **only** the lightweight context needed for batch decisions:
   - `openspec/changes/<name>/context-brief.md` — purpose, decisions,
     learnings, constraints (written by `/ff`, curated during apply)
   - `openspec/changes/<name>/progress.md` — batch ledger + `NEXT:` line
     (created at first batch; see step 6's batch-close protocol)
   - `tasks.md` — checkboxes and task descriptions
   - `proposal.md` — JUST the `## Documentation Impact` section, for
     constructing doc-update tasks. If missing/empty, no doc tasks.

   **Do NOT read full proposal, specs, or design files into the orchestrator
   context.** Subagents read those from disk in their own fresh windows;
   main-thread batches read only the specific requirement/design sections
   the batch implements.

   **If context-brief.md doesn't exist:** fall back to the CLI's
   contextFiles; suggest re-running `/ff` or writing the brief afterward.

5. **Show current progress**

   Schema, "N/M tasks complete", remaining tasks overview, dynamic
   instruction, and progress.md's `NEXT:` line if present.

6. **Implement in batches (loop until done or blocked)**

   ### The sizing decision comes FIRST

   For each batch (1–3 related tasks), pick the execution mode before
   anything else:

   - **MAIN-THREAD (the default).** Batch is ~≤150 production LOC, OR
     single-module, OR judgment-heavy (design-adjacent calls, spec
     amendments, docs/polish, gate runs). Same discipline, no dispatch:
     design tests with the human → write them red-first → implement →
     focused gates → batch-close protocol. Three subagents around a
     hundred lines is process for its own sake (owner-established;
     most of pytyche-l2-power-user-api's second half ran main-thread).
   - **THREE-PHASE DISPATCH** (test-writer → implementer → reviewer).
     Batch is mechanical-but-large, parallelizable across modules, or
     context-heavy enough that fresh subagent windows beat holding it
     all in the orchestrator. Prompt templates live in this skill's
     `templates/` directory (`test-writer.md`, `implementer.md`,
     `reviewer.md`, `doc-update.md`) — read the relevant template at
     dispatch time and fill its brackets. Hard cap: 3 tasks per
     subagent; batch test+impl pairs for the SAME module only; when in
     doubt, split.

   Both modes share the contract-test discipline (Phase A below) and the
   batch-close protocol. Review differs: dispatched work gets a reviewer
   subagent (mandatory); main-thread work gets orchestrator self-review +
   the human's eyes on the diff at batch close.

   ### Parallel dispatch decision tree

   Subagents can run with `isolation: "worktree"` — isolated repo copy,
   eliminates file-conflict risk.

   Without worktree isolation: different files/subsystems → parallel OK;
   same module or same contract-test file → sequential; dependent outputs
   → sequential; shared fixtures → sequential.
   With worktree isolation: independent requirements → parallel OK even
   touching shared files; dependent outputs or shared external state →
   still sequential.
   MCMC-fitting tasks: ALWAYS sequential (module-scope fixtures + process
   overhead make parallel MCMC unreliable), and never concurrent with any
   other JAX/GPU process.

   ### Doc-update tasks (from proposal.md `## Documentation Impact`)

   Construct one doc-update task per bullet and run them alongside the
   code tasks (template: `templates/doc-update.md`; parallel where
   isolation allows, sequential when bullets share a doc). Doc-task
   failures are RECORDED but DO NOT BLOCK the code apply — they surface
   in the apply summary and verify's drift/frontmatter gates catch
   stragglers.

   ### Phase A: Contract test design (orchestrator + human, BOTH modes)

   - Map spec scenarios to test cases; make the implied type contracts
     explicit ("Requirement X implies interface Y with these
     inputs/outputs") so the implementer can't smuggle in architecture.
   - Assert observable behavior, not implementation.
   - **Assert the smallest sufficient set.** When a scenario is true by
     construction (a re-export, a delegate to the same function object),
     pin it by IDENTITY plus one behavioral smoke — never N
     output-equality suites comparing a function's result with itself.
   - Present the design to the human: scenarios → tests, type contracts,
     assertions, expected failure modes. Human approves or refines.
   - Write the tests (main-thread or `templates/test-writer.md` dispatch),
     then run focused pytest to confirm they fail FOR THE RIGHT REASON
     before any implementation.

   ### Phase B: Implementation

   - Main-thread: implement directly against the red tests.
   - Dispatch: fill `templates/implementer.md`, with
     `isolation: "worktree"` as the DEFAULT for implementer dispatches —
     the worktree diff is the allowlist's structural enforcement (see
     Phase C merge gate). Name the COMPLETE file allowlist; the template
     routes infrastructure-looking failures to the BLOCKED convention.
   - **On a subagent return starting with `BLOCKED`:** present the
     question via AskUserQuestion, then send the human's answer back to
     the SAME agent via SendMessage (the agent result carries its
     `agentId` + continuation instructions; context survives intact —
     no state re-injection needed). Never answer on the human's behalf;
     never skip the relay. Subagents cannot reach AskUserQuestion
     themselves (verified 2026-06-11) — the relay is the orchestrator's
     job.

   ### Phase C: Review

   - **Mechanical merge gate FIRST (worktree dispatches):** before any
     judgment review, check `git diff --name-only` in the worktree
     against the allowlist and the contract-test list. Out-of-scope or
     contract-test edits → reject the diff outright (relay why via
     SendMessage or re-dispatch); don't merge and patch. This catches
     scope creep structurally — review judgment is for what the gate
     can't see.
   - Dispatch: fill `templates/reviewer.md` (mandatory for dispatched
     work; re-checks allowlist conformance as defense-in-depth plus the
     judgment dimensions).
   - Severity handling: CRITICAL (contract tests modified, out-of-scope
     edits, spec violations) → fix subagent or resume implementer; HIGH
     → fix and re-review; MEDIUM/LOW → note for the human, proceed unless
     they object. The orchestrator may fix few-line findings directly;
     dispatch a fix subagent for anything larger.
   - Main-thread: orchestrator self-review against the same checklist +
     CLI `uv run pyright` / `uv run ruff check` (harness LSP diagnostics
     are mid-edit snapshots — CLI is authoritative).

   ### Gate cadence (pytyche)

   - Focused pytest during iteration; affected suites per batch;
     `./scripts/run-tests.sh standard` at section boundaries — never the
     full suite per edit (CLAUDE.md testing section).
   - GPU fingerprint gate (`uv run pytest tests/test_bcf/test_contract.py -m gpu`)
     at NUMERICS-ADJACENT section boundaries only — never per-batch,
     never concurrent with other JAX processes. Pure name-surface /
     docs / wiring changes don't need it; say so in the task tick.
   - Tolerance constants are the design contract for statistical tests.

   ### Batch-close protocol (after every batch, BOTH modes)

   1. Tick tasks: `- [ ]` → `- [x]` (with a bracketed evidence note for
      anything non-obvious: what ran, what was decided, what deviates).
   2. Update `progress.md` (create on first batch):
      - Append this batch's entry: what landed, evidence, carry-forwards.
      - **Rolling window**: keep FULL detail for the last ~2 batches;
        compress older entries to one-liners (the detail lives in commit
        messages and ticked tasks).
      - End the file with a `NEXT:` line naming the immediate next
        action — a resumed session starts there.
   3. Update `context-brief.md` ONLY when there's something durable:
      owner decisions with their rationale in the owner's terms (the
      hardest thing to reconstruct post-compaction), new constraints,
      implementation learnings that future batches/dispatches must know.
      The brief is curated dispatch-context, not a chronological log —
      learnings accumulate here as a feature; batch narration does not.
   4. Commit the batch: `git add` the specific files +
      tasks/progress/brief; message `<change-name>: <what landed>`.
      No push until session end or user request. Subagents never commit;
      the orchestrator owns commits.

   ### Pause if

   - Task unclear → ask. Implementation reveals a design issue → propose
     artifact updates (amend deltas PRE-sync; that's cheap now and
     expensive later). Errors/blockers → report and wait. User interrupts.

7. **On completion or pause, show status**

   Tasks completed this session (with review outcomes), overall progress,
   doc-update outcomes (failures listed inline). If all done: run the
   standard tier once, then suggest `/opsx:verify` → sync → archive.

**Guardrails**

- Keep going through batches until done or blocked
- Orchestrator context = brief + progress + tasks (+ targeted spec/design
  sections for main-thread batches); subagents read full artifacts from disk
- Contract tests: human-approved design, verified red for the right
  reason, then implementation; implementer can NEVER edit them
- Dispatched work always gets a reviewer; main-thread work gets
  self-review + human diff review at batch close
- Evidence before claims: cite the actual runs (suite, scope, result) in
  task ticks and progress entries — verify will evidence-map against them
- Comments in landed code follow CLAUDE.md comment discipline (code-context
  only; the change story lives in commits and progress.md)
- Doc-update failures never block code tasks; verify's doc gates are the
  definitive backstop

**Fluid Workflow Integration**

- Can be invoked anytime: before all artifacts are done (if tasks exist),
  after partial implementation, interleaved with other actions
- Allows artifact updates: if implementation reveals design issues,
  suggest updating artifacts — not phase-locked, work fluidly
