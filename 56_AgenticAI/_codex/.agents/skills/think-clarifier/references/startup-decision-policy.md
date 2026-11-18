# Startup Decision Policy

## Goal

Reduce early user burden without hiding critical planning choices.

Startup should set enough structure for a strong clarification run while using `Prefill + Confirm` to keep the experience efficient.

## User-Facing Startup Decisions

Use these startup decisions when they were not already explicit in the same session:

1. `Task Importance`
2. `Stage 1 Route`
3. `Stage 2 Provisional Route`
4. `Sub-Agent`

If a required runtime role is expected, permission handling outranks every other non-contradiction startup card.

## Task Importance

### Allowed Values

- `low`
- `medium`
- `high`

### Render Rule

Show one recommendation first, then ask for confirmation.

```md
Task Importance Recommendation
- Recommended: `medium` (why: downstream structure matters, but most gaps remain reversible)
```

## Stage 1 Route

### Allowed Values

- `light`
- `standard`
- `deep`

### Recommendation Inputs

Compute the recommendation from:

- `Task Importance`
- task-direction ambiguity
- stakeholder and validation complexity
- expected planning burden

### Render Rule

Ask `Stage 1 Route` as its own `Prefill + Confirm` card.

- The card must show one compact `Agent Recommended` line.
- The user may confirm or revise it.
- Do not merge this card with the Stage 2 route card.

## Stage 2 Provisional Route

### Allowed Values

- `not_required`
- `light`
- `standard`
- `deep`

### Meaning

`Stage 2 Provisional Route` is an early estimate of how much output-shape clarification rigor will likely be needed if Stage 2 activates.

It does not replace `stage2_route_active`.

### Recommendation Inputs

Compute the recommendation from:

- output structure sensitivity
- visual or interactive complexity
- preview need
- likely manual burden
- expected user burden

### Render Rule

Ask `Stage 2 Provisional Route` as its own `Prefill + Confirm` card.

- Keep it separate from the `Stage 1 Route` card.
- If `Stage 2` is clearly `not_required`, still record the provisional value as `not_required`.
- Reconfirm the route when Stage 2 actually activates.

## Sub-Agent

- If permission was already granted or denied, do not re-ask.
- If either stage route implies spawned required roles, permission must be asked before other startup cards.
- If all active routes can run safely without spawned roles, record `subagent_permission_state = not_required`.

## Startup Defaults

Use these defaults unless user input or safety rules override them:

- `Task Importance`
  - default recommendation: `medium`
- `Stage 1 Route`
  - default recommendation: `standard`
- `Stage 2 Provisional Route`
  - default recommendation:
    - `not_required` for non-artifact tasks
    - `light` for narrow artifacts
    - `standard` for most output-shape tasks
    - `deep` for visual, interactive, or high-risk output refinement
