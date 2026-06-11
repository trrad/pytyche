# Test-writer subagent prompt template

Use with the Agent tool (model: haiku for mechanical work; inherit/default
for anything needing judgment). Fill every [bracket].

```
Agent (general-purpose, model: haiku):
  description: "Write contract tests for Task N: [task name]"
  prompt: |
    You are writing contract tests for a task. These tests define "done" —
    the implementer will make them pass.

    Read docs/concepts/testing-philosophy.md for testing principles.

    ## Test Design (from orchestrator)
    [THE TEST DESIGN — scenarios, assertions, expected failures]

    ## Spec Context
    Read the full spec for context: [path to delta spec file]
    Focus on: [Requirement name(s) relevant to this task]

    ## Files
    - Create test file: [test file path]
    - Reference: [related modules for patterns]

    ## Rules
    - Assert on OBSERVABLE BEHAVIOR, not implementation details
    - Mock only external boundaries (network, time, randomness)
    - One behavior per test
    - Tests must fail for the right reason BEFORE implementation
    - Follow existing test patterns in the project (pytest)

    ## Output
    Write the test file(s). Report:
    - Files created
    - Test names and what each verifies
    - Any ambiguities discovered while writing tests
```
