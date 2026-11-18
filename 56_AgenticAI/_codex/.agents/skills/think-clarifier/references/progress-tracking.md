# Progress Tracking

Use this document to keep a compact multi-turn board for both interview stages.

## Purpose

- show which Stage 1 and Stage 2 components are still missing, assumed, confirmed, or validated
- show whether the stage-route gates and permission gate are close to passing
- show what the agent has recommended or decided already
- reduce user burden by making delegated content visible instead of re-asking it

## Board Language Rule

- Keep user-facing board text in Korean.
- Keep internal field names in English when they are needed for traceability.

## Update Rules

1. Build the first board before the first substantive question card.
2. Recompute the board after each user turn or after a research finding materially changes the checklist.
3. Set `stage1_state`, `stage2_state`, and `interview_state` only after route validators, validation trace update, manual status update, and stop-gate evaluation.
4. If blockers remain, show a short summary of:
   - stage coverage
   - stage routes
   - key blockers
   - confirmed snapshots
   - recommended and decided items
   - risk review status
   - next `1-3` questions
5. If `interview_state != ready_for_brief`, do not emit a final brief as a substitute for the missing turn.

## Trace Fields

Track these per turn:

- `task_importance`
- `stage_focus`
- `stage1_route`
- `stage2_route_provisional`
- `stage2_route_active`
- `stage2_route_confirmation_state`
- `stage1_turn_count`
- `stage2_turn_count`
- `stage1_discovery_completed`
- `stage1_closure_completed`
- `stage2_discovery_completed`
- `stage2_closure_completed`
- `subagent_permission_state`
- `agent_stop_recommendation`
- `user_stop_choice`
- `roles_run`
- `roles_skipped_with_reason`
- `material_challenges`
- `risk_review_summary`
- `checklist_changes`
- `merged_questions`
- `task_manual_status`
- `preview_status`
- `confirmed_stage1_snapshot`
- `confirmed_stage2_snapshot`
- `agent_recommended_items`
- `agent_decided_items`
- `user_confirm_required_items`
- `delegation_decision_log`

## Required Board Sections

Always show:

- `Turn Status Summary`
- `Decision Status`
- `Confirmed Snapshot`
- `Stage 1 Board`
- `Stage 2 Board` when active
- `Current Blockers`
- next question cards when needed

## Turn Status Summary

Summarize:

- `task_importance`
- `stage_focus`
- `stage1_route`
- `stage2_route_provisional`
- `stage2_route_active`
- `subagent_permission_state`
- `agent_stop_recommendation`
- `user_stop_choice`
- `audit_coverage`

## Decision Status

Always show these sections:

- `User Confirmed`
- `Agent Recommended`
- `Agent Decided`
- `Open Questions`

Rules:

- `Agent Recommended` should include a short reason.
- `Agent Decided` should include a short reason and remain visible until finalized or reopened.
- `Open Questions` should list only unresolved items that still need user input or stronger validation.

## Question Card Contract

When questions are shown, each card must use `Prefill + Confirm`.

Recommended shape:

```md
---
#### [질문 1] {question}
**Why Important?** {why_important}
**Agent Recommended** {prefill_value} - {short_rationale}

**Option A** {label} ({short_rationale}) \star
    (장점) {short_upside}
    (단점) {short_downside}

**Option B** {label} ({short_rationale})
    (장점) {short_upside}
    (단점) {short_downside}

**Option C** {label} ({short_rationale})
    (장점) {short_upside}
    (단점) {short_downside}
---
```

## Final Brief Mapping

Do not paste the full board into the final brief.

Convert the board into:

- `confirmed_stage1_snapshot`
- `confirmed_stage2_snapshot`
- `agent_recommended_stage1_summary`
- `agent_recommended_stage2_summary`
- `agent_decided_stage1_summary`
- `agent_decided_stage2_summary`
- `remaining_user_confirm_items`
- `route_gate_summary`
- `handoff_readiness`
- `subagent_trace_summary`
