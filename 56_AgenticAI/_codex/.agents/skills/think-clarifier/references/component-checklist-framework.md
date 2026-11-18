# Component Checklist Framework

Use this framework to derive the Stage 1 planning components that must be filled during the interview.

## Stage Binding

- Stage 1 uses this file for planning direction and execution blockers.
- Stage 2 uses [output-checklist-framework.md](output-checklist-framework.md) for output-shape blockers.

## Base Component Set

Always start with these components:

- `Goal`
- `Deliverable`
- `Problem`
- `In-Scope`
- `Out-of-Scope`
- `Constraints`
- `Stakeholders`
- `Decision Owner`
- `Inputs`
- `Outputs`
- `Validation`
- `Priority / Urgency / Trade-offs`
- `Risks`
- `Dependencies`
- `Assumption Policy`
- `Assumptions`
- `Open Questions`

## State Definitions

| State | Meaning |
| --- | --- |
| `Missing` | The component is absent or too vague for planning |
| `Assumed` | The component is inferred but not yet confirmed by the user or trusted artifact |
| `Confirmed` | The component is explicit enough for planning |
| `Validated` | The component is confirmed and additionally cross-checked where higher confidence is needed |

Operational distinction:

- `Assumed`
  - component state for unconfirmed inference
  - internal status only until the assumption is surfaced or cleared
- `Assumptions`
  - explicit temporary planning assumptions the user accepted or the brief exposes as provisional
  - never use this field to hide unresolved critical blockers

## Confirmed Summary Rule

Every `Confirmed` or `Validated` component must also store a short `summary` string.

- Keep the summary to a compact phrase, usually `4-12` words.
- Use the summary on the board and in final checklist summaries.
- Example:
  - `Goal: Confirmed - internal request brief ready for planning`

## Extraction Rules

1. Build the Stage 1 checklist before asking the first user-facing question.
2. Populate each component from the user's wording and trusted internal artifacts first.
3. Mark inferred content as `Assumed`, not `Confirmed`.
4. Surface planning-relevant inferences through `Assumptions` or `Open Questions` before finalizing.
5. Add notes only when they change planning, validation, ownership, or risk posture.
6. Keep the checklist compact enough to inspect per turn.

## Chain-of-Density Rules

Use CoD to refine components, not to create unrelated brainstorming branches.

1. Start with the base component label.
2. Expand a component only when its current granularity is too coarse for the selected route.
3. Add subcomponents only if they materially affect:
   - planning shape,
   - validation quality,
   - stop-gate eligibility,
   - risk handling,
   - or stakeholder alignment.
4. Preserve traceability from each subcomponent back to its parent component.
5. Stop expanding when the next layer would only change execution detail.

## Typical Refinement Patterns

- `Goal`
  - business outcome
  - local task objective
- `Deliverable`
  - artifact type
  - completion boundary
- `Problem`
  - current-state baseline
  - pain or friction
  - desired change
- `Constraints`
  - tool boundary
  - policy boundary
  - deadline
  - format requirement
  - access boundary
- `Stakeholders`
  - direct user
  - approver
  - impacted group
- `Decision Owner`
  - final approver
  - day-to-day owner
  - escalation owner
- `Inputs`
  - source
  - availability
  - access or quality condition
- `Outputs`
  - artifact
  - consumer
  - completion boundary
- `Validation`
  - acceptance signal
  - reviewer
  - measurable threshold
  - failure condition
- `Priority / Urgency / Trade-offs`
  - business importance
  - time pressure
  - optimization order
- `Risks`
  - misunderstanding risk
  - dependency risk
  - trade-off
  - policy edge
- `Dependencies`
  - owner
  - lead time
  - blocker type
- `Assumption Policy`
  - assumption tolerance
  - confirmation expectation
  - one-shot allowance
- `Assumptions`
  - approved temporary assumption
  - unapproved inference to surface
- `Open Questions`
  - blocker
  - execution-detail unknown

## Closure Rules

Do not mark a component `Confirmed` or `Validated` unless its minimum closure evidence exists.

- `Problem`
  - For ambiguous requests, require `current-state baseline` plus the change or pain being addressed.
- `In-Scope`
  - Require explicit positive boundary for the current step.
- `Out-of-Scope`
  - Require at least one explicit negative boundary when scope could otherwise expand.
- `Decision Owner`
  - Require a named role or an explicit statement that no separate approver exists.
- `Inputs`
  - Require source and availability when missing access or quality could change the plan.
- `Outputs`
  - Require artifact type and completion boundary.
- `Validation`
  - Require an observable acceptance signal.
  - When quality, approval, or review matters, require a reviewer or measurable threshold as well.
- `Priority / Urgency / Trade-offs`
  - Require at least one explicit priority signal when optimization order could change planning.
- `Assumption Policy`
  - Require whether assumptions are acceptable, and under what confirmation rule.

## Criticality Guidance

Treat the following as critical on every route unless the task shape clearly removes them:

- `Goal`
- `Deliverable`
- `In-Scope`
- `Constraints`
- `Inputs`
- `Outputs`
- `Validation`

Treat the following as critical on `standard` and `deep`:

- `Problem`
- `Out-of-Scope`
- `Stakeholders`
- `Decision Owner`
- `Risks`

Treat these as conditionally critical when they can change plan shape, stop posture, or optimization order:

- `Priority / Urgency / Trade-offs`
- `Dependencies`
- `Assumption Policy`
- refined subcomponents added through CoD
