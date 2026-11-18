# Output Checklist Framework

Use this framework to derive the Stage 2 output components that must be filled when artifact structure materially affects quality.

## Purpose

- Prevent the model from guessing the internal shape of a deliverable.
- Turn output quality into explicit, user-confirmed structure.
- Support `task_manual` creation, refresh, and preview review.

## Activation Rule

Use this file only when `stage2_state != not_required`.

- `condensed`
  - for simple artifacts with a small number of structural decisions
- `full`
  - for visual, interactive, or multi-section artifacts where elements, placement, or behavior materially affect quality

## Component Set

Always start with these components:

- `Output Archetype`
- `Target Consumer`
- `Canonical Sections/Elements`
- `Layout/Placement`
- `Per-Element Responsibilities`
- `Interactions/Behaviors`
- `States/Edge Cases`
- `Quality Bar`
- `Preview`
- `Task Manual Status`
- `Open Output Questions`

## State Definitions

| State | Meaning |
| --- | --- |
| `Missing` | The output component is absent or too vague to guide creation |
| `Assumed` | The output component is inferred but not yet confirmed by the user |
| `Confirmed` | The output component is explicit enough to guide the result |
| `Validated` | The output component is confirmed and also cross-checked by preview, manual, policy, or trusted research when needed |

## Confirmed Summary Rule

Every `Confirmed` or `Validated` component must carry a short summary.

- Preferred length: `4-12` words
- Example:
  - `Layout / Placement: Confirmed - hero top, CTA right, proof below`

## Manual Sync Rule

Whenever `Stage 2` is active:

- mirror the current `Canonical Sections/Elements` hypothesis into the active `task_manual`
- mirror explicit optional elements into `optional_elements`
- mirror unresolved blockers into `questions_to_confirm`
- update the manual after every meaningful Stage 2 turn, preview review, or research refresh

Do not treat the manual as final truth. It is a persisted working model that must keep evolving until the user confirms the output shape.

## CoD Ladder

Use the fixed Stage 2 Chain-of-Density ladder.

1. `CoD-1 output family`
   - confirm the output archetype and consumer
2. `CoD-2 canonical elements`
   - list required sections, blocks, or interface elements
3. `CoD-3 per-element roles/behaviors`
   - define what each element must do
4. `CoD-4 layout/states/edge cases`
   - define placement, order, responsiveness, empty states, and failure cases
5. `CoD-5 acceptance/preview cues`
   - define the quality bar, preview path, and review focus

Stop densifying when the next layer would only change implementation detail, not result quality.

## Closure Rules

Do not mark a component `Confirmed` or `Validated` unless its minimum closure evidence exists.

- `Output Archetype`
  - Require a named output family and a completion boundary.
- `Target Consumer`
  - Require the primary reader, viewer, or operator when audience changes structure, tone, or behavior.
- `Canonical Sections/Elements`
  - Require the must-have elements, not just an artifact label.
- `Layout/Placement`
  - Require region, order, or emphasis when the output is visual or order-sensitive.
- `Per-Element Responsibilities`
  - Require the job of each material element when output quality depends on function, not just presence.
- `Interactions/Behaviors`
  - Require explicit actions when the artifact is interactive, dynamic, or stateful.
- `States/Edge Cases`
  - Require explicit coverage when loading, empty, error, mobile, responsive, or approval states can change quality.
- `Quality Bar`
  - Require observable acceptance signals such as clarity, responsiveness, accessibility, persuasion, completeness, or review threshold.
- `Preview`
  - Require a preview path, preview format, and current preview status when Stage 2 needs user-visible inspection.
- `Task Manual Status`
  - Require whether a manual is missing, reused, refreshed, or newly created, plus whether the latest Stage 2 checklist was synced into it.
- `Open Output Questions`
  - Require explicit remaining blockers; do not hide them inside summaries.

## Criticality Guidance

Treat the following as critical whenever Stage 2 is active:

- `Output Archetype`
- `Canonical Sections/Elements`
- `Quality Bar`
- `Preview`

Treat the following as additionally critical when the artifact is visual, interactive, or order-sensitive:

- `Target Consumer`
- `Layout/Placement`
- `Per-Element Responsibilities`

Treat these as conditionally critical when they change user experience or acceptance:

- `Interactions/Behaviors`
- `States/Edge Cases`
- `Task Manual Status`
