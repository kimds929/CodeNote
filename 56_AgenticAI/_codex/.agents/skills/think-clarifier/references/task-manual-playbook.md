# Task Manual Playbook

Use this document whenever Stage 2 needs to create, load, compare, or update a persisted output manual.

## Purpose

- keep reusable output-structure knowledge inside the skill package
- reduce repeated discovery for similar artifact types
- keep manual burden proportional to the active Stage 2 route

## Storage Location

- Directory: `references/task_manual/`
- File name pattern: `{task_manual_key}_elements.md`

## Route-Aware Manual Rules

### Stage 2 `light`

- prefer manual reuse over refresh
- refresh only when a critical delta appears
- do not let manual work become a larger burden than the output blocker it is trying to reduce

### Stage 2 `standard`

- seed, reuse, or refresh the manual when it materially improves the next question set
- keep only the highest-priority unresolved output blockers user-facing

### Stage 2 `deep`

- keep the manual live during the interview
- record explicit `added`, `removed`, and `retained` deltas when refresh happens
- use the manual to strengthen closure evidence, not to bypass confirmation

## Stage 2 Start Rule

When Stage 2 becomes active:

1. confirm `output_archetype`
2. confirm or revise `stage2_route_active`
3. derive `task_manual_key`
4. load the closest manual or create a seed manual
5. record `task_manual_status = seed | reused | refreshed`

## Update Rules

- keep manuals in English
- keep file names and keys in ASCII
- do not let the manual override explicit user context
- keep unconfirmed items visible as hypotheses until the user confirms them
- if Stage 2 is active and no manual exists yet, create the seed before the second Stage 2 question set
