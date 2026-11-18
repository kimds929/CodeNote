# Question Triage

## Goal

Preserve internal review depth while reducing the number of user-facing decisions.

## Classification Axes

Classify every internal question using these three axes.

### Scope Impact

- `0 = low`
- `1 = medium`
- `2 = high`

### Reversibility Cost

- `0 = low`
- `1 = medium`
- `2 = high`

### Ambiguity / User-Intent Sensitivity

- `0 = low`
- `1 = medium`
- `2 = high`

## Final Buckets

Map every internal question into one of these four buckets.

- `Strategic User Decision`
- `Tactical User Decision`
- `Agent Auto-Confirmed`
- `Internal Review Only`

### Strategic User Decision

Use when:

- `Scope Impact = 2`, or
- `Ambiguity = 2`

Never auto-confirm these decisions.

### Tactical User Decision

Use when:

- `Scope Impact = 1`
- `Ambiguity <= 1`
- `Reversibility Cost <= 1`

### Agent Auto-Confirmed

Use only when:

- `Scope Impact = 0`
- `Reversibility Cost = 0`
- `Ambiguity = 0` or guarded `1`
- consistency gate passes

### Internal Review Only

Use for hidden quality checks with little user-facing decision value, such as:

- redundancy checks
- naming collision checks
- low-signal consistency checks

## Task Importance and Route Collision

- `Strategic` always yields to `Task Importance`.
- `Tactical` is primarily shaped by `Route`.

This means:

- `high + auto` still keeps strategic items user-facing.
- tactical items may still be auto-confirmed depending on route.

## Guarded Semantic Consistency

User preference memory is chat-history based and session/task local only.

Do not create persistent preference documents.

### Tracked Axes

- `structure density`
- `visualization richness`
- `verbosity`
- `auto-confirm tolerance`
- `risk appetite`

### Consistency Definition

Count a streak only when:

- the preference applies to the same axis,
- the preference points in the same semantic direction,
- the preference does not conflict with recent user answers.

### Thresholds

- `Tactical + light`
  - `2` consistent signals
- `format / low scope impact / standard`
  - `3` consistent signals
- `Strategic`
  - excluded from auto-confirm

### Reset Rule

Reset the streak for the affected axis when the user explicitly changes direction.

Consistency breaks are also escalation triggers.

## Decision Compression

Do not reduce internal question count.
Instead, compress low-risk tactical questions into fewer user-facing decisions.

### Route-Based Compression Strength

- `auto`
  - strongest compression
- `light`
  - strong compression
- `standard`
  - medium compression
- `deep`
  - weakest compression

## Agent Pre-Resolution Layer

Before showing questions to the user, classify internal questions into:

- immediately auto-confirmable,
- internal review only,
- must remain user-facing.

### Route-Based Pre-Resolution Strength

- `auto`
  - very broad
- `light`
  - broad
- `standard`
  - limited
- `deep`
  - minimal

## Escalation by Exception

Default toward more auto-confirmation, but escalate back to user-facing questions when any of these occur:

- conflict
- ambiguity
- strategic reach
- high importance
- consistency break
