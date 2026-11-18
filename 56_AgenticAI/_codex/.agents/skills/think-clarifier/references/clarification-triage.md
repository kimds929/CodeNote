# Clarification Triage

## Goal

Reduce user burden without weakening requirement clarification.

Do not ask fewer necessary questions. Instead, ask only the questions that still need user confirmation and let the agent recommend or decide safe low-risk items.

## Classification Axes

Classify every candidate blocker with these axes:

- `Planning Impact`
  - `0 = low`
  - `1 = medium`
  - `2 = high`
- `Execution Blocker Severity`
  - `0 = low`
  - `1 = medium`
  - `2 = high`
- `Inference Safety`
  - `0 = safe`
  - `1 = caution`
  - `2 = unsafe`

Then apply `delegation-policy.md`.

## Final Buckets

Map each blocker into one of:

- `User Decision Required`
- `User Confirmation Needed`
- `Agent Recommended`
- `Agent Decided`
- `Internal Review Only`

## Bucket Rules

### `User Decision Required`

Use when:

- planning impact is high
- inference safety is low
- or the blocker can materially change user intent, scope, acceptance, or approval posture

### `User Confirmation Needed`

Use when:

- the blocker does not change core direction
- but it still changes brief quality, task shape, validation, or implementation safety enough to require explicit user confirmation

### `Agent Recommended`

Use when:

- a good default can be proposed safely
- immediate user confirmation is not yet necessary
- but the recommendation still needs to stay visible because it may affect closure later

### `Agent Decided`

Use only when:

- the blocker is non-critical
- the execution blocker severity is low, or tightly bounded
- inference safety is high
- and the selected stage route permits direct low-risk decisioning

### `Internal Review Only`

Use for hidden quality checks with little user-facing value, such as:

- wording harmonization
- duplication checks
- low-value checklist hygiene
- recommendation consistency checks

## Guardrails

Never allow `Agent Decided` when:

- the component is critical
- a contradiction is present
- the validation signal is weak or non-observable
- the blocker touches policy, approval, privacy, security, or legal boundaries
- the blocker changes user intent or scope

## Reopen Rules

Reopen any recommended or decided item when:

- the user corrects it
- a contradiction appears
- a new dependency changes it
- new research materially changes the meaning
- the item becomes critical because of a downstream decision

## Escalation By Exception

Default toward efficient delegation, but escalate back to user-facing confirmation when any of these occur:

- critical component
- contradiction
- weak validation signal
- policy edge
- low inference safety
- explicit user correction
