# Parallel Orchestration

Use this document when runtime logical-role validation is active.

## Identity Boundary

- Parallel analysis exists to improve checklist coverage, question quality, manual quality, and sufficiency validation.
- It must not turn the skill into ideation, solution design, or multiple competing final answers.
- One local `coordinator` always owns the checklists, the merged user-facing Korean question set, and the final brief.

## Activation Gate

- `light`
  - Run `socratic-critic` and `risk-and-constraint-analyst` by default on every user turn after permission.
- `standard`
  - Require `socratic-critic` on every user turn.
  - Require `risk-and-constraint-analyst` on every user turn.
  - Add other roles when checklist gaps span multiple concern types.
- `deep`
  - Require `socratic-critic` and `cod-expander` on every user turn.
  - Require `risk-and-constraint-analyst` on every user turn.
  - Add risk or research roles whenever policy, external knowledge, dependency ambiguity, or manual refresh matters.

Before any spawned role runs:

1. Check whether the logical role is required.
2. Check whether tool policy demands explicit user permission.
3. If permission is still missing, ask the user first and keep the interview open.
4. Spawn only generic `default` agents, then map them back to logical roles in the trace.

## Roles

| Role | Primary responsibility | Default use |
| --- | --- | --- |
| `coordinator` | Own both checklists, merge runtime role output, compress questions, manage preview/manual state, and produce the final brief | Always |
| `socratic-critic` | Challenge current sufficiency, expose hidden assumptions, missing output elements, vague placement, weak behaviors, and identify new missing components | Every route, every user turn after permission |
| `cod-expander` | Suggest finer component decomposition when a checklist is too coarse for the selected route or output stage | Deep only |
| `risk-and-constraint-analyst` | Review confirmed results for conflicts, risks, policy edges, dependencies, and trade-offs | Every route, every user turn |
| `evidence-scout` | Run external lookup under `research_mode` and convert findings into checklist gaps, source-backed questions, or manual deltas | Add when `research_mode != off` |

## Output Contract

Each runtime role should receive the turn packet and return the structured fields defined in [sub-agent-runtime-contract.md](sub-agent-runtime-contract.md).

Minimum trace fields to preserve per turn:

- `subagent_permission_state`
- `roles_run`
- `roles_skipped_with_reason`
- `material_challenges`
- `checklist_changes`
- `merged_questions`
- `socratic_check[]`
- `subagent_trace_summary`

## Merge Procedure

1. `coordinator` updates the current checklists and manual/preview status before reading runtime role output.
2. Merge duplicate challenges and map them to Stage 1 or Stage 2 components, route gate flags, and permission gates.
3. Convert conflicts into confirmation questions instead of internal majority-vote decisions.
4. Promote only material new components into the checklists.
5. Score the resulting blockers with [question-priority-engine.md](question-priority-engine.md).
6. Compress the merged result to at most `3` user-facing Korean questions.
7. Attach exactly `3` recommended answer options to each user-facing question, with one exploration option and short rationale plus pros and cons guidance. Render each question as a visibly separated card using `---`, `#### [질문 n] {question}`, a `**Why Important?** {why_important}` line, `Option A/B/C` blocks, `({rationale})` on the same line as the option label, exactly one \star marker after the most-recommended option's rationale, and indented `(장점)` / `(단점)` lines on separate lines.
8. Record `subagent_permission_state`, `roles_run`, `roles_skipped_with_reason`, `socratic_check[]`, `material_challenges`, `risk_review_summary`, `checklist_changes`, `merged_questions`, and `subagent_trace_summary` before updating the board.
9. Update the board once after merging.
10. Draft the final brief from the merged checklist view only after the user chooses to finalize.

## Conflict Rules

- Never show raw runtime role disagreement as settled fact.
- Keep low-confidence interpretations in `Assumed` state until resolved.
- `cod-expander` may add density, but it must not create open-ended brainstorm branches.
- `evidence-scout` may strengthen or weaken a question set, but it must not override explicit user context.
- If a required runtime role is skipped without an allowed reason, route validation fails for that turn.
- If the same blocker survives multiple loops, ask the user directly instead of widening the orchestration graph.

## User-Facing Rule

- The user should see one merged Korean question set, one compact Korean board, and one final Korean brief.
- The user should never have to reconcile multiple internal voices.
