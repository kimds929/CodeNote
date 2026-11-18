# Startup Decision Policy

## Goal

Set the interaction mode before the first substantial expansion turn.

## Startup Decisions

If the user did not explicitly provide them in the request, ask these three decisions separately and in this order:

1. `Task Importance`
2. `Route`
3. `Sub-Agent`

## Task Importance

The user chooses the final value, but the agent must provide a recommendation first.

### Allowed Values

- `low`
- `medium`
- `high`

### User-Facing Format

```md
Task Importance Recommendation
- Recommended: `medium` (why: reusable structure matters, but reversibility remains moderate)
```

### Meaning

- `low`
  - small correction cost
  - exploratory or low-risk work
- `medium`
  - reusable structure matters
  - downstream effects exist but remain reversible
- `high`
  - incorrect closure can significantly affect downstream work
  - standards, policies, reusable systems, or high-cost design decisions

## Route

Route is the interaction-intensity mode.

### Allowed Values

- `auto`
- `light`
- `standard`
- `deep`

### Recommendation Inputs

Compute `Recommended Route` using:

- `Task Importance`
- `Ambiguity`
- `Expected User Burden`
- `Auto-Confirm Allowance`

### User-Facing Format

Show all four routes inline.

```md
Route Recommendation
- Recommended Route: `standard` (why: task importance=medium, ambiguity=medium, balanced user burden, tactical auto-confirm available)

Route Options
- `auto`: maximum automation. (low) 95%LB 1 - 95%UB 3, (medium) 95%LB 2 - 95%UB 4, (high) 95%LB 3 - 95%UB 6
- `light`: core questions only. (low) 95%LB 2 - 95%UB 4, (medium) 95%LB 3 - 95%UB 6, (high) 95%LB 5 - 95%UB 8
- `standard`: balanced default. (low) 95%LB 4 - 95%UB 7, (medium) 95%LB 6 - 95%UB 10, (high) 95%LB 8 - 95%UB 13
- `deep`: quality-first. (low) 95%LB 6 - 95%UB 10, (medium) 95%LB 9 - 95%UB 14, (high) 95%LB 12 - 95%UB 18

Note
- These values are estimated user-facing decision counts from route selection until `stop_candidate`.
- Treat them as guidance only. They may increase if scope expands, corrections happen, or new conflicts appear.
```

## Sub-Agent

Ask sub-agent use separately after `Task Importance` and `Route`.

If the user already supplied a clear instruction for sub-agent use, do not ask again.
