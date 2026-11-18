# Sub-Agent Runtime Contract

## Goal

Define when logical roles are used, how permission is handled, and how lower-audit fallback works.

## Logical Roles

- `idea-expander`
  - Generates diverse candidate question-card angles and stronger option contrast.
- `socratic-critic`
  - Pressure-tests the reinforced prompt, adopted ideas, and hidden assumptions.
  - Identifies question-worthy risks, weak assumptions, and missing constraints that should become user-facing cards.
- `risk-and-constraint-analyst`
  - Reviews scope, feasibility, collisions, and side effects.
- `evidence-scout`
  - Optional role under `web_plus_llm` for current examples, standards, or market signals.

## Permission State

Use:

- `not_required`
- `pending`
- `granted`
- `denied`

## Permission Rules

- On the first substantial ideation turn, declare that sub-agents may be used for density expansion, critique, and risk review if policy requires explicit notice.
- If runtime policy requires approval, ask before using sub-agents for non-trivial ideation.
- If the user denies permission, keep the skill open and downgrade to inline critique instead of pretending the roles ran.
- If `socratic-critic` runs, fold its findings into the next card set instead of isolating them as internal commentary.

## Lower-Audit Fallback

If sub-agents are unavailable or denied:

- perform the same checks inline,
- mark `audit_coverage = lower_audit_coverage`,
- note which logical roles were skipped,
- do not claim that independent role validation happened.

## Route Expectations

- `light`
  - Sub-agents optional.
- `standard`
  - `socratic-critic` strongly recommended.
  - Run `socratic-critic` before final card selection when possible so critique affects the next questions directly.
  - Use it to challenge risky user assumptions before adding more creative expansion when both cannot fit cleanly in the same turn.
- `deep`
  - `idea-expander` and `socratic-critic` strongly recommended.
  - `risk-and-constraint-analyst` required unless lower-audit fallback is declared.
  - `evidence-scout` required when `research_mode = web_plus_llm`.

## Merge Rule

Even if multiple logical roles run, present only one merged user-facing question set.
Never expose internal role disagreements without translating them into a concise risk note or question card.
Prefer translating `socratic-critic` findings into concrete question cards that help the user think more critically, not just more creatively.
