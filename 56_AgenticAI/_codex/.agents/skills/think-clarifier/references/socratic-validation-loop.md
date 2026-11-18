# Socratic Validation Loop

Use this document after every user turn to challenge whether the current Stage 1 and Stage 2 checklists are truly sufficient.

## Purpose

- pressure-test the current understanding instead of accepting the first plausible summary
- expose hidden assumptions, shallow validation criteria, missing planning components, and weak output structure
- ensure stop decisions are based on real coverage, stage-route evidence, permission gates, runtime validation, and preview/manual evidence

## Core Roles

- `coordinator`
  - owns the current checklists
  - owns stage-route gate evaluation
  - emits one merged Korean question set
- `socratic-critic`
  - challenges sufficiency on every route where the runtime contract requires it
  - looks for missing components, weak success criteria, hidden constraints, false closure, missing output elements, vague placement, weak behaviors, and fake preview completion
- `risk-and-constraint-analyst`
  - reviews the already confirmed, recommended, or decided checklist rows and snapshots on every user turn
  - looks for cross-feature conflicts, new route-shaping risks, policy collisions, dependency regressions, and items that no longer fit together
- `cod-expander`
  - deep route only
  - checks whether either checklist is too coarse and proposes denser component decomposition

## Turn Loop

1. Update the Stage 1 and Stage 2 checklists with the latest user answer.
2. Recompute `task_manual_status` and `preview_status` if Stage 2 is active.
3. Evaluate whether required logical roles are blocked by `subagent_permission_state`.
4. Run the mandatory logical roles for the current stage route using [sub-agent-runtime-contract.md](sub-agent-runtime-contract.md), but only after explicit permission is granted when tool policy requires it.
5. Record the trace fields `subagent_permission_state`, `roles_run`, `roles_skipped_with_reason`, `socratic_check[]`, `material_challenges`, `risk_review_summary`, `checklist_changes`, `merged_questions`, and `subagent_trace_summary`.
6. Ask `socratic-critic` to challenge the current stop judgment, checklist states, and output-shape states.
7. Ask `risk-and-constraint-analyst` whether any confirmed, recommended, or decided item now conflicts with other commitments, policies, dependencies, or adjacent functionality.
8. On `deep`, ask `cod-expander` whether any weak component needs finer decomposition.
9. Convert material challenges into:
   - checklist changes
   - delegation downgrades
   - permission blockers
   - confirmation prompts
   - new discovery questions
   - `task_manual` deltas
   - or preview revisions
10. Merge everything into one user-facing Korean question set, and attach three recommended options to each question with one exploration option.
11. Recompute whether the stage-route quality gate is now satisfied.
12. Set `ready_for_brief` only through the stop gate and explicit user stop choice.

## Socratic Challenge Categories

The critic should actively probe these failure modes:

- missing success criteria
- missing stakeholder or decision owner
- hidden scope expansion or hidden scope omission
- unconfirmed assumption presented as settled
- dependency or policy edge that still changes planning
- hidden priority, urgency, or optimization-order signal
- route mismatch, where the current density is too shallow for the task
- false stop, where remaining uncertainty still changes planning shape
- missing output elements
- vague layout or placement
- weak per-element responsibilities
- missing behavior or state handling
- fake preview completion, where a preview exists but does not validate the intended result
- stale or missing `task_manual`

Use these material challenge classes when deciding whether stop must remain blocked:

- `competing_interpretation`
- `missing_decision_owner_or_stakeholder`
- `non_observable_validation`
- `policy_or_dependency_edge`
- `confirmed_result_conflict`
- `route_mismatch`
- `hidden_priority_tradeoff`
- `missing_output_structure`
- `vague_layout_or_placement`
- `weak_element_behavior`
- `fake_preview_completion`
- `manual_staleness`

## Merge Rules

- Treat sub-agent output as a challenge, not as fact.
- Prefer one confirmation prompt over multiple discovery prompts when a short recap can resolve the issue.
- If a challenge falls into a material challenge class at `medium` or `high` confidence, do not clear stop without either:
  - one merged question
  - an explicit critical gap
  - a route upgrade
  - a preview revision
  - or a manual delta
- If a challenge does not materially change planning or output shape, record it as a note and do not widen the interview.
- If the same challenge persists across turns, ask the user directly.
- If a challenge reveals that an `Agent Recommended` or `Agent Decided` item is no longer safe, demote it back to `User Confirmation Needed` or `User Decision Required`.

## Stop Pressure Test

Before stopping, confirm all of the following:

- no critical Stage 1 component remains `Missing`
- no critical Stage 1 component remains `Assumed` for routes that disallow it
- required Stage 2 components are explicit for the active stage mode
- current validation signals are strong enough to guide implementation
- preview status is explicit when Stage 2 requires a preview
- `task_manual_status` is explicit when Stage 2 uses a manual
- remaining `open_questions` affect execution detail only
- the required runtime roles ran or were skipped with an allowed reason
- the critic cannot produce a material unresolved challenge
- any unresolved material challenge is explicitly reflected in `remaining_critical_gaps`
- the per-turn risk review cannot produce a material unresolved conflict or unaddressed new risk
