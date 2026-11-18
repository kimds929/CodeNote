# Sub-Agent Runtime Contract

Use this document when the skill must run runtime validation roles instead of only naming them abstractly.

## Purpose

- turn named logical roles into explicit runtime behavior
- keep stage-specific route obligations auditable
- ensure the coordinator can prove why `ready_for_brief` was allowed or blocked

## Permission State

Track `subagent_permission_state` explicitly:

- `not_required`
- `pending`
- `granted`
- `denied`

## Permission Rules

1. On the first interview turn, declare that sub-agents may be used for Socratic validation and risk review.
2. If either selected stage route implies required spawned roles, ask permission before other non-contradiction cards.
3. Do not spawn runtime roles before permission is granted.
4. If permission is denied, record the denial and either:
   - downgrade the route, or
   - continue with limited inline critique when the route contract allows it
5. Do not claim runtime validation occurred without trace evidence.

## Logical Role Mapping

| Logical role | Spawned agent type | Primary job |
| --- | --- | --- |
| `socratic-critic` | `default` | challenge sufficiency and expose hidden blockers |
| `cod-expander` | `default` | deepen checklist density where quality truly changes |
| `risk-and-constraint-analyst` | `default` | review conflicts, side effects, and policy or dependency risks |
| `evidence-scout` | `default` | run external lookup when research mode requires it |

`coordinator` remains local to the main agent.

## Stage-Specific Role Obligations

### Stage 1

| Route | Required roles | Allowed fallback |
| --- | --- | --- |
| `light` | `risk-and-constraint-analyst`; `socratic-critic` default | inline critique allowed if permission denied |
| `standard` | `socratic-critic`, `risk-and-constraint-analyst` | limited inline critique only when explicitly surfaced |
| `deep` | `socratic-critic`, `cod-expander`, `risk-and-constraint-analyst` | route downgrade required if spawned roles cannot run |

### Stage 2

| Route | Required roles | Allowed fallback |
| --- | --- | --- |
| `light` | `risk-and-constraint-analyst` | inline critique allowed |
| `standard` | `socratic-critic`, `risk-and-constraint-analyst` | limited inline critique only when surfaced explicitly |
| `deep` | `socratic-critic`, `cod-expander`, `risk-and-constraint-analyst` | route downgrade required if spawned roles cannot run |

`evidence-scout` becomes required only when `research_mode != off` and the current stage route needs source-backed clarification.

## Turn Packet

Pass this packet to every active role:

- `stage_focus`
- `stage1_route`
- `stage2_route_active`
- `research_mode`
- `interview_direction`
- `working_interpretation`
- `component_checklist`
- `output_checklist`
- `critical_components`
- `route_gate_flags`
- `current_blockers`
- `agent_recommended_items`
- `agent_decided_items`
- `user_confirm_required_items`
- `task_manual_status`
- `preview_status`
- `latest_user_answer`

## Role Responsibilities

### `coordinator`

- own Stage 1 and Stage 2 checklists
- own delegation state
- merge runtime role output into one Korean question set
- maintain the validation trace
- decide stop only through the stop gate

### `socratic-critic`

- challenge sufficiency
- probe hidden assumptions, false closure, weak validation, missing ownership, or missing output structure
- force confirmation or route escalation when critical closure is weak

### `cod-expander`

- deep route only
- recommend one additional density layer when it materially improves clarification quality

### `risk-and-constraint-analyst`

- inspect confirmed and recommended items for conflicts or hidden risks
- promote route-shaping risk into checklist changes or questions

### `evidence-scout`

- run external research only under approved research mode
- convert findings into checklist gaps, manual deltas, preview posture changes, or source-backed questions

## Validation Trace

Record these fields once per turn:

- `subagent_permission_state`
- `permission_prompt_completed`
- `roles_run`
- `roles_skipped_with_reason`
- `logical_role_runs[]`
- `socratic_check[]`
- `material_challenges`
- `risk_review_summary`
- `checklist_changes`
- `merged_questions`
- `subagent_trace_summary`

## Skip Policy

- If a required role for the active stage route does not run, stop-gate evaluation fails for that turn.
- If a required role is blocked by missing permission, record the reason explicitly and keep the interview open.
- If a route downgrades because roles cannot run, record:
  - prior route
  - new route
  - reason
- Never imply that independent role validation happened without trace.
