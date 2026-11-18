# Turn Routing

## Goal

Classify the current turn so the skill can choose the right question shape, critique depth, and summary posture.

## Turn States

- `initial_expansion`
  - First ideation turn for a new task, or any turn where no user-adopted idea has been recorded yet.
- `reinforcement`
  - The user adopted one or more ideas, and the next turn should fold those choices into the working prompt while continuing to improve it.
- `conflict_resolution`
  - Previously adopted ideas, stated constraints, or new findings now conflict and must be reconciled before further expansion.
- `stop_candidate`
  - Coverage is strong enough that the agent may recommend stopping, but the user has not explicitly chosen to stop.

## Route Selection

Choose one route per turn.

- `auto`
  - Use only when the user explicitly wants maximum automation.
  - Keep internal review breadth high, but minimize user-facing decisions aggressively.
  - Strategic questions remain user-facing.
- `light`
  - Use when the task is simple, structural, or the user wants lower interaction burden.
  - Prefer fewer user-facing cards after triage and compression.
- `standard`
  - Use when the task benefits from multiple viewpoints, stronger contrast, or explicit risk review.
  - Keep a balanced mix of user-facing decisions and guarded auto-confirmation.
- `deep`
  - Use when the task has high ambiguity, high stakes, current-market dependency, unfamiliar terminology, or meaningful conflict among adopted ideas.
  - Prefer higher user-facing scrutiny and lighter compression.
  - Use sub-agent logic and Chain-Of-Density if runtime support allows it.

## Research Mode

- `none`
  - No external grounding is needed.
- `llm_only`
  - Use model synthesis only.
- `web_plus_llm`
  - Use web grounding plus model synthesis when freshness or external patterns materially improve the question set.

## Turn Selection Rules

1. Start with `initial_expansion` if no adopted ideas exist.
2. If the user explicitly supplies a route, honor it unless a safety rule forces stricter treatment of strategic decisions.
3. If the route is not explicit, obtain startup decisions using `startup-decision-policy.md`.
4. Move to `reinforcement` after the user adopts one or more options or provides compatible freeform direction.
5. Promote to `conflict_resolution` when:
   - two adopted ideas materially conflict,
   - a newly adopted idea breaks the preserved core,
   - a web finding introduces a constraint the current prompt cannot absorb cleanly,
   - the reinforced prompt becomes bloated or contradictory.
6. Use `stop_candidate` only when:
   - the reinforced prompt is coherent,
   - no material unresolved risk remains,
   - the next likely question would have marginal value,
   - and the user has not yet chosen to stop.

## Question Priorities By Turn State

- `initial_expansion`
  - clarify ambition level,
  - clarify deliverable shape,
  - clarify differentiation angle,
  - clarify validation posture.
- `reinforcement`
  - deepen the best adopted direction,
  - sharpen missing specificity,
  - test assumptions or add contrast,
  - reduce prompt ambiguity.
- `conflict_resolution`
  - surface the collision first,
  - ask a resolution-focused card before resuming broader ideation,
  - keep at least one safe in-scope option available.
- `stop_candidate`
  - ask only one final polish or confirmation card if needed,
  - otherwise summarize the stop recommendation and wait for the user's decision.

## Hard Overrides

- If the preserved core is unclear, do not continue normal routing. Trigger `think-clarifier` fallback.
- If high-risk domains require fresh evidence, do not stay in `none`.
- If a material conflict exists, do not keep asking broad ideation questions until the conflict is surfaced.
- Do not allow `auto` route to suppress strategic user decisions.
