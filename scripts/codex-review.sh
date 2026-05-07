#!/usr/bin/env bash
# Run a non-interactive code review using Codex CLI.
#
# Usage:
#   ./scripts/codex-review.sh <change-name> [stage]
#
# Stages:
#   proposal        Review artifacts only (specs, design, tasks)
#   implementation  Review code changes against specs
#   (auto-detect)   If omitted, checks whether non-openspec files appear in the diff
#
# Output: openspec/changes/<name>/review-<timestamp>.md
# Uses `codex exec` (non-interactive, stdout output) rather than `codex review`
# (which can't combine --base with custom prompts and doesn't write to stdout).
# Model config comes from ~/.codex/config.toml (no flags needed).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

info()  { printf '\033[1;34m==> %s\033[0m\n' "$1"; }
ok()    { printf '\033[1;32m  ✓ %s\033[0m\n' "$1"; }
fail()  { printf '\033[1;31m  ✗ %s\033[0m\n' "$1"; exit 1; }

usage() {
  cat <<EOF
Usage: $(basename "$0") <change-name> [stage]

Stages:
  proposal        Review change artifacts (specs, design, tasks)
  implementation  Review code changes against specs
  (omit)          Auto-detect from diff content

Output: openspec/changes/<name>/review-<timestamp>.md
EOF
  exit 1
}

# ── Parse arguments ────────────────────────────────────────────────────
[[ $# -lt 1 ]] && usage

CHANGE_NAME="$1"
STAGE="${2:-}"

# Support both active changes and archived changes
CHANGE_DIR="$REPO_ROOT/openspec/changes/$CHANGE_NAME"
if [[ ! -d "$CHANGE_DIR" ]]; then
  # Try archived changes (date-prefixed directories)
  ARCHIVE_MATCH=$(find "$REPO_ROOT/openspec/changes/archive" -maxdepth 1 -type d -name "*-$CHANGE_NAME" 2>/dev/null | head -1)
  if [[ -n "$ARCHIVE_MATCH" ]]; then
    CHANGE_DIR="$ARCHIVE_MATCH"
    info "Using archived change: $(basename "$ARCHIVE_MATCH")"
  else
    fail "Change directory not found: openspec/changes/$CHANGE_NAME"
  fi
fi

# ── Detect stage ───────────────────────────────────────────────────────
if [[ -z "$STAGE" ]]; then
  # Check tasks.md for completed tasks — if any are checked, implementation has started
  if [[ -f "$CHANGE_DIR/tasks.md" ]] && grep -q '^\- \[x\]' "$CHANGE_DIR/tasks.md"; then
    STAGE="implementation"
  else
    STAGE="proposal"
  fi
  info "Auto-detected stage: $STAGE"
fi

case "$STAGE" in
  proposal|implementation) ;;
  *) fail "Unknown stage: $STAGE. Valid stages: proposal, implementation" ;;
esac

# ── Collect change context ─────────────────────────────────────────────
CONTEXT_BRIEF=""
if [[ -f "$CHANGE_DIR/context-brief.md" ]]; then
  CONTEXT_BRIEF=$(cat "$CHANGE_DIR/context-brief.md")
fi

SPEC_FILES=""
if [[ -d "$CHANGE_DIR/specs" ]]; then
  SPEC_FILES=$(find "$CHANGE_DIR/specs" -name 'spec.md' -type f 2>/dev/null | sort)
fi

ARTIFACT_LIST=""
for artifact in proposal.md design.md tasks.md; do
  if [[ -f "$CHANGE_DIR/$artifact" ]]; then
    ARTIFACT_LIST="$ARTIFACT_LIST $CHANGE_DIR/$artifact"
  fi
done

# ── Assemble prompt ───────────────────────────────────────────────────
PROMPT_FILE=$(mktemp /tmp/codex-review-prompt.XXXXXX)
trap 'rm -f "$PROMPT_FILE"' EXIT

cat > "$PROMPT_FILE" <<PROMPT_EOF
# Code Review: $CHANGE_NAME ($STAGE stage)

## Project Context

Read these files for project conventions and standards:
- CLAUDE.md — project principles, stack description, dev conventions
- CLAUDE-AGENT.md — implementation standards (TDD, verification, coding patterns)

Key principles: Start with WHY, one correct path, errors must be visible, types are contracts, YAGNI, SOLID/DRY/KISS.

Stack: Medusa v2 (commerce API) + Odoo 17 (ERP) + React Router 7 (storefront, SSR) + Umami (analytics) + dbt (transforms), all on PostgreSQL + Redis.

## Change Context
PROMPT_EOF

if [[ -n "$CONTEXT_BRIEF" ]]; then
  cat >> "$PROMPT_FILE" <<BRIEF_EOF

### Context Brief
$CONTEXT_BRIEF
BRIEF_EOF
fi

if [[ -n "$SPEC_FILES" ]]; then
  {
    echo ""
    echo "### Delta Specs"
    echo "Review these spec files for behavioral contracts:"
    for spec in $SPEC_FILES; do
      echo "- $(realpath --relative-to="$REPO_ROOT" "$spec")"
    done
  } >> "$PROMPT_FILE"
fi

if [[ -n "$ARTIFACT_LIST" ]]; then
  {
    echo ""
    echo "### Change Artifacts"
    echo "Review these artifact files:"
    for artifact in $ARTIFACT_LIST; do
      echo "- $(realpath --relative-to="$REPO_ROOT" "$artifact")"
    done
  } >> "$PROMPT_FILE"
fi

# Stage-specific review focus
if [[ "$STAGE" == "proposal" ]]; then
  cat >> "$PROMPT_FILE" <<'FOCUS_EOF'

## Review Focus: Proposal Stage

Review the change artifacts (proposal, specs, design, tasks) for:

1. **Coherence** — Do the artifacts tell a consistent story? Does the design follow from the proposal? Do tasks implement the design? Do specs cover the requirements?
2. **Completeness** — Are there gaps? Missing requirements? Unaddressed edge cases? Tasks that don't map to spec requirements?
3. **Scope** — Is the change well-scoped? Too broad? Too narrow? Are there hidden dependencies?
4. **Spec Quality** — Are requirements testable? Are scenarios specific enough? Do they follow Given/When/Then or equivalent structure?

## Output Format

Structure your review as:

### Summary
[1-2 sentence overall assessment]

### Findings

For each finding, use:
- **[CRITICAL]** — Must fix before implementation
- **[WARNING]** — Should fix, may cause problems
- **[SUGGESTION]** — Nice to have, improves quality

Format: `[LEVEL] <artifact>: <finding>` with a brief explanation.

### Verdict
[READY / NEEDS WORK — with summary of blocking issues if any]
FOCUS_EOF

else
  # For implementation, extract relevant file paths from context-brief and tasks
  IMPL_FILES=$(grep -hEo '[a-zA-Z0-9_/.-]+\.(py|ts|tsx|sql|yaml|yml)' \
    "$CHANGE_DIR/context-brief.md" "$CHANGE_DIR/tasks.md" 2>/dev/null \
    | sort -u | head -20 || true)
  IMPL_FILES_LIST=""
  if [[ -n "$IMPL_FILES" ]]; then
    IMPL_FILES_LIST=$(echo "$IMPL_FILES" | sed 's/^/- /')
  fi

  cat >> "$PROMPT_FILE" <<FOCUS_EOF

## Implementation Files
Read these files to review the implementation:
$IMPL_FILES_LIST

## Review Focus: Implementation Stage

Review the implementation files listed above for compliance with the specs and artifacts. Focus on:

1. **Spec Compliance** — Does the implementation satisfy each requirement and scenario in the delta specs?
2. **Test Coverage** — Are there tests for each requirement? Do tests cover edge cases from scenarios?
3. **Type Safety** — Are types used correctly? Any `as any`, untyped escape hatches, or type assertions that bypass safety?
4. **Wiring** — Are new components actually connected? Imported where needed? Registered in routes/configs?
5. **Error Handling** — Are errors visible (not swallowed)? Appropriate error types?
6. **Code Quality** — Follows project patterns? Readable? No over-engineering?

## Output Format

Structure your review as:

### Summary
[1-2 sentence overall assessment]

### Spec Compliance
[For each requirement: covered / partially covered / not covered, with file references]

### Findings

For each finding, use:
- **[CRITICAL]** — Must fix, spec violation or correctness issue
- **[WARNING]** — Should fix, may cause problems
- **[SUGGESTION]** — Nice to have, improves quality

Format: `[LEVEL] <file:line>: <finding>` with a brief explanation.

### Verdict
[PASS / NEEDS WORK — with summary of blocking issues if any]
FOCUS_EOF
fi

# ── Run Codex review ──────────────────────────────────────────────────
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
OUTPUT_FILE="$CHANGE_DIR/review-$TIMESTAMP.md"

info "Running Codex review ($STAGE stage)..."
info "Change: $CHANGE_NAME"
info "Output: $(realpath --relative-to="$REPO_ROOT" "$OUTPUT_FILE")"

codex exec - < "$PROMPT_FILE" > "$OUTPUT_FILE"

ok "Review complete: $(realpath --relative-to="$REPO_ROOT" "$OUTPUT_FILE")"
