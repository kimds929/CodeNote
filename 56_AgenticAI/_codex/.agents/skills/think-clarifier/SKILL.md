---
name: think-clarifier
description: "Clarify underspecified user requirements into a planning-ready brief through a stronger two-stage clarification system with stage-specific route control, delegation-aware questioning, prefill-plus-confirm question cards, route-aware Stage 2 burden control, and auditable runtime validation. Use when Codex must turn ambiguous project, feature, workflow, webpage, document, or skill requests into a controllable planning handoff while reducing user burden without weakening critical confirmation."
---

# Purpose

Clarify underspecified user requirements into a planning-ready brief without letting the model guess either task direction or output structure.

Keep the package strong in two ways at the same time:

- improve clarification quality for critical planning and output blockers
- reduce user burden by letting the agent recommend or decide safe low-risk items before asking the user

Use:

- `Stage 1. Task Direction Refinement`
  - close planning blockers
- `Stage 2. Task Output Refinement`
  - close output-shape blockers when artifact structure materially affects quality

Only allow `ready_for_brief` after:

- required stage gates pass
- required route gates pass
- permission gates pass
- critical confirmation rules pass
- and the user explicitly chooses to stop

# Workflow

Follow these steps in order.

1. Read the user's request and list known context before asking anything.
2. Detect explicit interview direction. If absent, write a one-line provisional `working_interpretation`.
3. Build the Stage 1 checklist with [references/component-checklist-framework.md](references/component-checklist-framework.md).
4. Decide whether `Stage 2` is `not_required | condensed | full` with [references/interview-routing.md](references/interview-routing.md) and [references/output-checklist-framework.md](references/output-checklist-framework.md).
5. Initialize:
   - `stage1_route`
   - `stage2_route_provisional`
   - `stage2_route_active = not_started`
   - `stage2_route_confirmation_state = pending | not_required`
6. Apply [references/startup-decision-policy.md](references/startup-decision-policy.md).
   - Ask `Task Importance`.
   - Ask `Stage 1 Route` with its own prefilled recommendation card.
   - Ask `Stage 2 Provisional Route` with its own prefilled recommendation card when `Stage 2` may be active.
   - Ask `Sub-Agent` only after the permission gate is satisfied or marked `not_required`.
7. Before any other non-contradiction question, declare that sub-agents may be used for Socratic validation and risk review. Apply [references/sub-agent-runtime-contract.md](references/sub-agent-runtime-contract.md).
8. If either selected stage route implies spawned runtime roles, ask one explicit permission question first and record `subagent_permission_state = pending | granted | denied | not_required`.
9. Apply [references/delegation-policy.md](references/delegation-policy.md) and [references/clarification-triage.md](references/clarification-triage.md).
   - Classify each blocker into:
     - `User Decision Required`
     - `User Confirmation Needed`
     - `Agent Recommended`
     - `Agent Decided`
     - `Internal Review Only`
10. Never let `critical` or `intent-changing` blockers leave `User Decision Required` or `User Confirmation Needed`.
11. Record:
    - `agent_recommended_items`
    - `agent_decided_items`
    - `user_confirm_required_items`
    - `delegation_decision_log`
12. Score blockers with [references/question-priority-engine.md](references/question-priority-engine.md).
13. Ask only the next `1-3` user-facing questions after:
    - permission blockers
    - contradictions
    - stage-transition blockers
    - stage-route confirmation blockers
    - and critical confirmation blockers
14. Render every user-facing question in `Prefill + Confirm` form.
    - Keep the existing `3` recommended answer options.
    - Add one compact `Agent Recommended` line with a short rationale before the options.
15. Show a compact Korean board with [references/progress-tracking.md](references/progress-tracking.md) whenever blockers remain or stop choice is still pending.
16. When `Stage 2` activates:
    - confirm `output_archetype`
    - set `stage2_route_active`
    - update `stage2_route_confirmation_state`
    - derive `task_manual_key`
    - initialize `task_manual_status`
    - initialize `preview_status`
17. Use [references/task-manual-playbook.md](references/task-manual-playbook.md) and [references/preview-protocol.md](references/preview-protocol.md) with route-aware burden rules.
18. Run Socratic validation with [references/socratic-validation-loop.md](references/socratic-validation-loop.md) and [references/sub-agent-runtime-contract.md](references/sub-agent-runtime-contract.md).
19. Update route flags, stage states, trace fields, recommendations, decisions, and open confirmations after every user turn.
20. Evaluate stop with [references/safety-and-stop-rules.md](references/safety-and-stop-rules.md).
21. Produce the final Korean brief only after `interview_state = ready_for_brief`.
22. Fill the final brief with [references/output-schema.md](references/output-schema.md) and [assets/templates/interview-brief-template.md](assets/templates/interview-brief-template.md).
23. Validate the final result with [references/validation-checklist.md](references/validation-checklist.md).

# Interaction Contract

- Treat the skill as multi-turn by default when critical components are still `Missing`, risky `Assumed`, or waiting for explicit confirmation.
- Keep Stage 1 as the primary focus until remaining Stage 1 gaps are explicit and cannot silently reopen task direction.
- Treat `route` as a delegation baseline, not as the only decision rule.
- Determine actual delegation with:
  - `route`
  - `blocker class`
  - `criticality`
  - `inference safety`
  - `permission state`
  - `stage context`
  - `user waiver`
- `critical` or `intent-changing` items always require user confirmation.
- User-facing questions must use `Prefill + Confirm`.
- Every turn must visibly separate:
  - `User Confirmed`
  - `Agent Recommended`
  - `Agent Decided`
  - `Open Questions`
- `Agent Decided` items must stay visible on the board every turn until absorbed into the final brief summary or reopened by the user.
- Startup must use two separate route cards when `Stage 2` may matter:
  - `Stage 1 Route`
  - `Stage 2 Provisional Route`
- Stage 2 cannot close on the same turn that only:
  - confirms the Stage 2 route for the first time
  - seeds the first manual
  - produces the first preview draft
  - or proposes the first element list
- Keep user-facing boards, questions, and briefs in Korean unless the user requests another language.
- Keep manuals in English with ASCII keys and file names.

# Conditional Reference Loading

Load only the references needed for the current turn.

- Read [references/startup-decision-policy.md](references/startup-decision-policy.md) on startup or whenever startup decisions are missing.
- Read [references/interview-routing.md](references/interview-routing.md) on every turn.
- Read [references/delegation-policy.md](references/delegation-policy.md) whenever deciding whether the agent should ask, recommend, or decide.
- Read [references/clarification-triage.md](references/clarification-triage.md) whenever gaps are bucketed into user-facing vs delegated states.
- Read [references/question-priority-engine.md](references/question-priority-engine.md) whenever you rank blockers.
- Read [references/progress-tracking.md](references/progress-tracking.md) whenever a board or decision summary is shown.
- Read [references/output-checklist-framework.md](references/output-checklist-framework.md) whenever `Stage 2` is active.
- Read [references/task-manual-playbook.md](references/task-manual-playbook.md) whenever `Stage 2` needs manual creation, reuse, refresh, or delta review.
- Read [references/preview-protocol.md](references/preview-protocol.md) whenever `Stage 2` needs a preview or preview posture decision.
- Read [references/sub-agent-runtime-contract.md](references/sub-agent-runtime-contract.md) when runtime role mapping or permission matters.
- Read [references/socratic-validation-loop.md](references/socratic-validation-loop.md) whenever sufficiency must be pressure-tested.
- Read [references/web-research-playbook.md](references/web-research-playbook.md) when external terminology, standards, or output norms materially affect question quality.
- Read [references/output-schema.md](references/output-schema.md) before final brief generation.
- Read [references/safety-and-stop-rules.md](references/safety-and-stop-rules.md) whenever stop posture is evaluated.
- Read [references/final-brief-shaping.md](references/final-brief-shaping.md) near final brief handoff.

# Rules

## Positive Triggers

- The user wants to clarify an ambiguous request before planning or implementation.
- The user provides a project, feature, workflow, webpage, document, or skill idea with missing planning or output-shape detail.
- The user wants stronger requirement discovery while keeping the interview efficient.
- The user wants the agent to shoulder more low-risk clarification burden without losing critical confirmation.

## Negative Triggers

- The user only wants translation or summarization.
- The user already gives a complete specification and wants direct implementation.
- The user wants open-ended ideation without a planning handoff.

## Boundaries

- Do not let `Agent Decided` bypass critical confirmation.
- Do not silently replace the user's goal, scope, or acceptance boundary.
- Do not present inferred or recommended items as user-confirmed facts.
- Do not claim runtime roles ran without trace evidence.
- Do not let manuals or previews override explicit user context.
- Treat `_internal/` as docs-only.

# Completion Check

Do not finalize until all conditions below are true:

- `stage1_route`, `stage2_route_provisional`, and `stage2_route_active` are all captured or explicitly `not_required`.
- `stage2_route_confirmation_state` is explicit whenever `Stage 2` is active.
- The package records `Agent Recommended`, `Agent Decided`, and `User Confirm Required` items separately.
- Every user-facing question is rendered in `Prefill + Confirm` form with `3` recommended answer options.
- Critical or intent-changing blockers were not delegated.
- The progress board surfaces Stage 1 and Stage 2 route posture.
- The final brief includes stage-split decision summaries.
- `ready_for_brief` is reached only after stage gates, route gates, permission gates, confirmation rules, and explicit user stop choice all pass.
- The package can pass [references/validation-checklist.md](references/validation-checklist.md) without inventing missing rules.
