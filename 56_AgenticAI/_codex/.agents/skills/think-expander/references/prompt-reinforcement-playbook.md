# Prompt Reinforcement Playbook

## Goal

Turn user-adopted ideas into a stronger working prompt without losing traceability, compatibility, or scope control.

## State Fields

Maintain at minimum:

- `adopted_ideas[]`
- `rejected_or_deferred_ideas[]`
- `reinforced_prompt_snapshot.compact`
- `reinforced_prompt_snapshot.expanded`
- `risk_flags[]`
- `open_questions[]`

## Reinforcement Steps

1. Record which option labels or freeform responses the user adopted.
2. Convert each adopted item into a normalized statement:
   - what changed,
   - why it was adopted,
   - what prompt dimension it affects.
3. Merge compatible adopted items into `reinforced_prompt_snapshot.compact`.
4. Expand the same merged state into `reinforced_prompt_snapshot.expanded`.
5. Move explicitly rejected or postponed items into `rejected_or_deferred_ideas[]`.
6. Pass the merged result through the risk loop before finalizing the next turn.

## Merge Priorities

Use this priority order when ideas compete:

1. Preserved core
2. Explicit user overrides
3. Previously adopted compatible ideas
4. Newly adopted ideas
5. Exploration hypotheses

## Conflict Types

- `scope_collision`
  - Two adopted ideas pull the task into incompatible scope levels.
- `tone_collision`
  - Desired output voice or audience framing conflicts.
- `deliverable_collision`
  - The user wants incompatible output shapes in the same prompt.
- `validation_collision`
  - One adopted idea favors speed while another requires deep evidence or caution.
- `complexity_bloat`
  - The reinforced prompt becomes too broad or overloaded to execute cleanly.

## Conflict Handling

- Do not silently discard a user-adopted idea.
- If one item clearly overrides another, record that explicitly.
- If the collision is unresolved, keep both items visible and promote the issue into `open_questions[]`.
- Move the next turn to `conflict_resolution` when the collision materially weakens execution quality.

## Compact Snapshot Rules

`reinforced_prompt_snapshot.compact` should be:

- one short paragraph or a few dense lines,
- user-facing,
- enough to show the current strengthened direction quickly.

Include:

- the core task,
- the adopted direction or emphasis,
- any important constraints,
- any live ambiguity that still matters.

## Expanded Snapshot Rules

`reinforced_prompt_snapshot.expanded` should be:

- a reusable working prompt,
- more explicit than the compact version,
- still shorter than a full implementation spec.

Include:

- objective,
- audience or target context if known,
- desired output shape if known,
- desired depth or evidence posture,
- adopted creative or scope posture,
- unresolved tradeoffs if they still matter.

## Output Reminder

Every turn after the first must show:

- which ideas were adopted,
- how the prompt changed,
- the current compact reinforced prompt summary.
