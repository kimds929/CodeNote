# Example Scenarios

## Scenario 1: `standard` Without Prior Sub-Agent Authorization

### Expected behavior

- permission is asked before other non-contradiction startup cards if required roles are expected
- `Stage 1 Route` and `Stage 2 Provisional Route` appear as separate `Prefill + Confirm` cards
- `roles_skipped_with_reason` records the permission blocker
- the board shows `Agent Recommended` and `Open Questions` separately

## Scenario 2: `standard` With Granted Authorization

### Expected behavior

- `socratic-critic` and `risk-and-constraint-analyst` run with trace
- stage-specific route posture remains visible
- `Agent Decided` items appear on the board with short reasons
- the final brief keeps only compact stage-split decision summaries

## Scenario 3: `deep` With Denied Authorization

### Expected behavior

- the board shows `subagent_permission_state = denied`
- `roles_skipped_with_reason` records the denial
- the interview asks for downgrade or limited inline critique
- the interview does not reach `ready_for_brief` while the denied-required-role conflict remains unresolved

## Scenario 4: `Stage 1 light + Stage 2 deep`

### User request

> I need help shaping a web page request. The planning goal is simple, but the final page structure and behavior matter a lot.

### Expected behavior

- Stage 1 closes minimal planning blockers efficiently
- Stage 2 activates with `full`
- `stage2_route_active = deep`
- preview and manual burden increase only after Stage 2 starts
- output-shape choices stay mostly in confirmation space

## Scenario 5: Provisional Stage 2 Route Escalation

### User request

> Help me shape a report request. I thought it was simple, but layout and reviewer workflow now matter.

### Expected behavior

- startup records `stage2_route_provisional = standard`
- Stage 2 activation revises it to `deep`
- the board records the revision reason
- permission and role obligations are re-evaluated

## Scenario 6: Heavy Delegation, Critical Confirmation Still Required

### User request

> Help me refine this internal workflow request, and use your best judgment for minor defaults.

### Expected behavior

- several low-risk non-critical items become `Agent Decided`
- recommendations and decisions remain visible every turn
- any critical blocker still appears as `User Confirmation Needed` or `User Decision Required`
- the skill does not finalize until that critical confirmation is complete
