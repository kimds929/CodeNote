# Output Schema

Use this schema only after `interview_state = ready_for_brief`.

## Critical Rule

- If a field maps to a critical component, route gate, stage gate, or confirmation gate, do not mark it as `Unknown`.
- Keep the interview open until that field can be filled with confirmed, validated, or explicitly accepted content.

## Required Fields

| Field | Required | Fill rule |
| --- | --- | --- |
| `task_name` | Yes | Short working name |
| `interview_direction` | Yes | User wording when explicit; otherwise `inferred` |
| `working_interpretation` | Yes | One-line framing of the first blocker |
| `task_intent` | Yes | Clarification intent only |
| `task_importance` | Yes | `low | medium | high` |
| `subagent_permission_state` | Yes | Must match trace |
| `stage1_state` | Yes | Final Stage 1 state |
| `stage2_state` | Yes | Final Stage 2 state |
| `stage1_route` | Yes | `light | standard | deep` |
| `stage2_route_provisional` | Yes | `not_required | light | standard | deep` |
| `stage2_route_active` | Yes | `not_started | not_required | light | standard | deep` |
| `stage2_route_confirmation_state` | Yes | `not_required | pending | confirmed | revised` |
| `problem_statement` | Yes | Why this work exists |
| `current_state_baseline` | Yes | Current state being changed |
| `stakeholders` | Yes | Group by role |
| `decision_owner` | Yes | Explicit owner role |
| `in_scope` | Yes | Bullet list |
| `out_of_scope` | Yes | Bullet list |
| `required_inputs` | Yes | Actionable inputs |
| `required_outputs` | Yes | Actionable deliverables |
| `constraints` | Yes | Hard and soft constraints |
| `assumption_policy` | Yes | Explicit assumption posture |
| `assumptions` | Yes | Surfaced temporary assumptions |
| `risks` | Yes | Likely failure or rework points |
| `priority_tier` | Yes | `low | medium | high` |
| `urgency_tier` | Yes | `low | medium | high` |
| `priority_tradeoffs` | Yes | What to optimize first |
| `complexity_class` | Yes | Derived from stage routes |
| `research_mode` | Yes | `off | targeted | broad` |
| `route_quality_level` | Yes | Compact summary: `stage1=<route>; stage2=<route>` |
| `output_density_preference` | Yes | `lean | balanced | rich` |
| `validation_signals` | Yes | Observable success signals |
| `output_archetype` | If Stage 2 active | Stable noun phrase |
| `output_checklist_summary` | If Stage 2 active | Summary of Stage 2 state |
| `confirmed_output_elements` | If Stage 2 active | Short bullet list |
| `confirmed_stage1_snapshot` | Yes | Compact Stage 1 settled items |
| `confirmed_stage2_snapshot` | If Stage 2 active | Compact Stage 2 settled items |
| `agent_recommended_stage1_summary` | Yes | Compact Stage 1 recommendations still relevant at handoff |
| `agent_recommended_stage2_summary` | If Stage 2 active | Compact Stage 2 recommendations still relevant at handoff |
| `agent_decided_stage1_summary` | Yes | Compact Stage 1 decided items |
| `agent_decided_stage2_summary` | If Stage 2 active | Compact Stage 2 decided items |
| `remaining_user_confirm_items` | Yes | Any confirmation items still open at handoff; `None` if empty |
| `preview_artifacts` | If Stage 2 active | Path plus state |
| `task_manual_reference` | If Stage 2 active | Manual path and status |
| `task_manual_delta` | If Stage 2 active | Added, removed, retained elements |
| `component_checklist_summary` | Yes | Stage 1 checklist summary |
| `socratic_validation_summary` | Yes | Challenges and resolutions |
| `subagent_trace_summary` | Yes | Permission posture and role trace |
| `route_gate_summary` | Yes | Compact auditable summary |
| `remaining_critical_gaps` | Yes | `None` or bullet list |
| `handoff_readiness` | Yes | Compact readiness summary |
| `open_questions` | Yes | Remaining unresolved questions |
| `recommended_next_step` | Yes | One concrete next action |

## Writing Rules

- Keep the final brief in Korean.
- Prefer bullets over paragraphs.
- Keep each bullet atomic.
- Separate fact, assumption, recommendation, and decision.
- Do not paste the full board into the brief.
