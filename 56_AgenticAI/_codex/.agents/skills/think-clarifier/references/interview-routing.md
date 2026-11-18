# Route Quality Gates

Use this document to activate the right interview stages, choose stage-specific route strength, and decide when stop is allowed.

## Stage Model

- `stage1_state`
  - `needs_user_input | stop_candidate | ready_for_brief`
- `stage2_state`
  - `not_required | needs_user_input | stop_candidate | ready_for_brief`
- `interview_state`
  - `needs_user_input | stop_candidate | ready_for_brief`
- `stage1_route`
  - `light | standard | deep`
- `stage2_route_provisional`
  - `not_required | light | standard | deep`
- `stage2_route_active`
  - `not_started | light | standard | deep | not_required`
- `stage2_route_confirmation_state`
  - `not_required | pending | confirmed | revised`
- `agent_stop_recommendation`
  - `continue_interview | ready_for_brief`
- `user_stop_choice`
  - `pending | continue | finalize`

## Stage Intent

- `Stage 1. Task Direction Refinement`
  - clarify objective, scope, constraints, ownership, risks, validation, and planning blockers
- `Stage 2. Task Output Refinement`
  - clarify output shape, elements, layout, behavior, preview posture, and acceptance cues

## Stage Progression Rules

- Start with `stage_focus = stage1` unless the initial request already closes Stage 1.
- Keep Stage 1 as the primary questioning focus while unresolved Stage 1 blockers can still change task direction.
- Shift to `stage_focus = transition` only when one compact question set can close the last material Stage 1 blocker and safely open Stage 2.
- Shift to `stage_focus = stage2` only after:
  - Stage 1 is at least `stop_candidate`
  - remaining Stage 1 gaps are narrow
  - and `stage2_route_active` is confirmed or revised
- If a contradiction or correction reopens task direction, move back to `stage1`.

## Stage Interaction Floor

Track:

- `stage1_turn_count`
- `stage2_turn_count`
- `stage1_discovery_completed`
- `stage1_closure_completed`
- `stage2_discovery_completed`
- `stage2_closure_completed`

Rules:

- If a stage begins with required blockers, that stage cannot become `ready_for_brief` until both discovery and closure are complete unless the user explicitly waives the extra turn.
- A turn that only confirms `stage2_route_active`, creates the first manual, proposes the first preview, or seeds the first element list counts as discovery, not closure.
- `Stage 2 = full` requires at least two distinct Stage 2 question sets after activation unless the initial request already contains materially complete output structure.

## Stage 2 Activation

Decide whether `Stage 2` is `not_required | condensed | full` before the first user-facing question.

- `not_required`
  - output structure does not materially affect quality
- `condensed`
  - limited artifact shape can be closed with a smaller output checklist
- `full`
  - sections, layout, behavior, states, or preview materially affect quality

If Stage 2 activates:

1. confirm `output_archetype`
2. reconfirm `stage2_route_active`
3. update `stage2_route_confirmation_state = confirmed | revised`
4. initialize manual and preview posture

## Stage Route Selection Logic

Choose the lightest route that still produces a safe clarification handoff.

### Stage 1 Routes

- `light`
  - narrow planning surface, low stakeholder complexity
- `standard`
  - multiple planning axes interact and need stronger clarification
- `deep`
  - ambiguity, policy sensitivity, or validation demands require denser clarification

### Stage 2 Routes

- `light`
  - small output-shape clarification surface
  - reuse defaults aggressively when safe
- `standard`
  - several output elements interact and need visible confirmation
- `deep`
  - visual, interactive, or high-stakes outputs require strong output clarification and dense closure evidence

## Route Baselines And Delegation

Route does not decide delegation by itself.

Use `delegation-policy.md` with:

- blocker class
- criticality
- inference safety
- permission state
- stage context
- user waiver

## Common Route Flags

Every interview must compute these before stop is allowed:

- `critical_coverage_passed`
- `assumption_tolerance_passed`
- `socratic_challenge_cleared`
- `remaining_gaps_are_execution_detail_only`
- `no_material_skipped_question`
- `open_questions_are_explicit`
- `subagent_permission_gate_passed`
- `priority_engine_applied`
- `stage_progression_respected`
- `stage_interaction_floor_passed`
- `decision_visibility_passed`

## Stage 1 Required Coverage

Use [component-checklist-framework.md](component-checklist-framework.md).

### `light`

Required critical coverage:

- `Goal`
- `Deliverable`
- `In-Scope`
- `Constraints`
- `Inputs`
- `Outputs`
- `Validation`

### `standard`

Required critical coverage:

- all base Stage 1 components exist in the checklist
- critical components:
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
  - `Risks`

### `deep`

Required critical coverage:

- all base Stage 1 components exist in the checklist
- critical components and their material subcomponents are resolved
- `Dependencies` and policy-sensitive subcomponents are explicit when they matter

## Stage 2 Required Coverage

Use [output-checklist-framework.md](output-checklist-framework.md).

### `light`

- confirm `Output Archetype`
- confirm or recommend `Canonical Sections/Elements`
- keep `Open Output Questions` explicit
- preview only when visual, interactive, or still materially helpful
- manual reuse preferred; refresh only when critical deltas appear

### `standard`

- require `Output Archetype`
- require `Target Consumer` when it changes structure or tone
- require `Canonical Sections/Elements`
- require `Quality Bar`
- require `Preview` posture
- require explicit `Open Output Questions`
- require layout evidence when layout still changes quality

### `deep`

- require the `full` Stage 2 checklist
- require preview posture with stronger closure evidence
- require manual delta posture when manual reuse or refresh happens
- require explicit `Interactions/Behaviors` and `States/Edge Cases` when they materially affect quality

## Stage Route Quality Gates

### Stage 1 `light`

- critical components are `Confirmed` or `Validated`
- non-critical unresolved items affect execution detail only
- at least one confirmation prompt closes ambiguity before final handoff

### Stage 1 `standard`

- critical components are `Confirmed` or `Validated`
- remaining `Assumed` items do not sit inside Stage 1 critical components
- weak components receive one level of clarification densification
- critical components have closure evidence, not broad summaries only

### Stage 1 `deep`

- critical components and material subcomponents are `Confirmed` or `Validated`
- policy-sensitive blockers are explicit
- remaining gaps are visible `open_questions` only

### Stage 2 `light`

- no unresolved output blocker can silently reshape the artifact
- remaining output defaults are visible through `Agent Recommended` or `Agent Decided`
- preview and manual burden stay proportional

### Stage 2 `standard`

- output-shape blockers have closure evidence
- layout, section, or quality-bar blockers are not left hidden in recommendations only
- preview or manual posture is explicit

### Stage 2 `deep`

- full output checklist has closure evidence
- required runtime roles ran or were explicitly downgraded
- remaining output gaps are explicit `open_questions` only

## Transition Rules

- Ask only when the answer changes:
  - checklist state
  - stage-route posture
  - permission posture
  - preview posture
  - or stop eligibility
- While `stage1_state != ready_for_brief`, prefer Stage 1 blockers over Stage 2 blockers unless Stage 2 triage is needed to classify the output or confirm the provisional route.
- Score blockers with [question-priority-engine.md](question-priority-engine.md) before selecting the next `1-3` questions.
- Prefer confirmation prompts over new discovery prompts when a short confirmation can close a blocker.

## Stop Gate

Evaluate stop only after:

1. checklist update
2. stage-route update
3. runtime validation update
4. manual/preview update
5. decision visibility update

Set `ready_for_brief` only when:

- Stage 1 route gate passes
- Stage 2 route gate passes or Stage 2 is not required
- `stage2_route_active` is explicit when Stage 2 is active
- stage interaction floors passed or were explicitly waived
- Socratic validation no longer produces a material unresolved challenge
- required runtime roles ran or were skipped with an allowed reason
- permission gate passed
- preview and manual posture are explicit when required
- decision summaries are visible
- the user explicitly chose to finalize
