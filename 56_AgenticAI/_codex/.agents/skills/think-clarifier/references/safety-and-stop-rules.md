# Safety And Stop Rules

## Safety Boundary

- Respect any project-specific policy or filesystem boundary already given by the user.
- Treat internal documents, user constraints, and explicitly named standards as higher priority than generic web advice.
- Mark uncertain assumptions as assumptions. Do not present them as facts.
- Do not let `Agent Decided` bypass critical confirmation.
- Keep low-confidence interpretations in `Assumed` state until confirmed.
- Keep user-facing boards, questions, previews, and briefs in Korean unless the user explicitly asks otherwise.

## Known Context First

Before asking a new question:

1. list what is already known
2. reconfirm the current stage routes and which critical blockers still block stop eligibility
3. reconfirm `stage1_state`, `stage2_state`, `interview_state`, and `subagent_permission_state`
4. check whether a confirmation prompt is enough to close the target blocker
5. ask only if the answer changes checklist state, delegation posture, permission posture, preview posture, or stop eligibility

## Interaction Gate

- If any required critical component remains `Missing` or risky `Assumed`, ask the user before drafting a final brief.
- If a required runtime role is blocked by missing permission, ask for permission before any other non-contradiction question on that turn.
- Do not replace a missing interview turn with a polished artifact.
- Keep Stage 1 as the primary focus until Stage 1 blockers can no longer silently change the task direction.
- Do not treat the first Stage 2 route confirmation, first manual seed, first preview proposal, or first element list as closure evidence.

## Confirmation Rule

- Critical or intent-changing blockers always require user confirmation.
- If ambiguity or assumptions remain in any critical component, ask at least one user-facing confirmation prompt before finalizing.
- Do not finalize a component as `Confirmed` when it was only inferred.
- If Stage 2 is active, require confirmation for any material output element, layout choice, or preview interpretation that still changes quality.

## Stop Conditions

Use the stop gate as the only authority allowed to evaluate readiness for `ready_for_brief`.

Interpret the states as:

- `needs_user_input`
- `stop_candidate`
- `ready_for_brief`

Set `ready_for_brief` only when:

- Stage 1 route gate passes
- Stage 2 route gate passes or Stage 2 is not required
- `stage2_route_active` is explicit when Stage 2 is active
- stage interaction floors passed or were explicitly waived
- Socratic validation no longer produces a material unresolved challenge
- required runtime roles ran or were skipped with an allowed reason
- permission gate passed
- preview and manual posture are explicit when required
- remaining gaps are explicit `open_questions`
- `Agent Recommended` and `Agent Decided` are visibly summarized
- any remaining critical confirmation item is empty
- the agent recommended closure
- the user explicitly chose to finalize

## Stop-Candidate Rules

Keep `stop_candidate` instead of `ready_for_brief` when:

- coverage is close but one route flag still fails
- a required role trace is missing
- `subagent_permission_state = pending`
- `subagent_permission_state = denied` for an active route that still requires the role
- one synthesized confirmation prompt is still needed
- `stage2_route_active` is still pending
- a preview exists but the user has not confirmed, revised, or waived it when preview confirmation still matters
- a required manual is missing or stale
- the current turn only seeded the first route confirm, first manual, first preview, or first output-element proposal for Stage 2

## Out Of Scope

Use a different approach instead of this skill when the request is:

- pure translation
- pure summarization
- direct implementation of an already-clear specification
- casual ideation without a planning handoff
