# Socratic Risk Loop

## Goal

Force every turn through explicit critique so adopted ideas do not accumulate hidden contradictions or prompt bloat.

## Required Checks

Run these checks after each user turn:

1. `preserved_core_check`
   - Did any adopted idea break or distort the user's non-negotiable intent?
2. `contradiction_check`
   - Do adopted ideas or stated constraints conflict?
3. `scope_drift_check`
   - Has the reinforced prompt drifted too far from the original scope without clear labeling?
4. `prompt_collision_check`
   - Are there incompatible output shape, tone, audience, or validation demands?
5. `complexity_bloat_check`
   - Is the prompt becoming too broad or overloaded to execute well?
6. `evidence_posture_check`
   - Does the current prompt need fresher or stronger grounding than the current research mode allows?
7. `repair_opportunity_check`
   - Is there a weak assumption, underspecified requirement, or likely execution failure that should be surfaced as a question card before further expansion?

## Risk Flags

Use compact flags such as:

- `core_drift`
- `scope_collision`
- `tone_collision`
- `deliverable_collision`
- `validation_collision`
- `prompt_bloat`
- `needs_fresh_grounding`
- `hidden_assumption`
- `needs_requirement_repair`

## Escalation Rules

- If any high-severity flag exists, move the next turn to `conflict_resolution`.
- If `needs_fresh_grounding` is active, reevaluate `research_mode`.
- If `hidden_assumption` or `needs_requirement_repair` is active, convert that finding into at least one explicit question card on the next turn.
- If no material issue exists and coverage is strong, `stop_candidate` may be considered.

## User-Facing Summary Rule

Never dump raw internal analysis.
Translate the critique into:

- one short Korean summary line,
- at most a few risk bullets,
- one follow-up resolution card when needed.

## Question Conversion Rule

Do not leave Socratic critique as a passive warning.
When critique finds a materially risky assumption, missing requirement, or repairable weakness:

- convert it into a user-facing question card,
- make one option preserve current scope with added safety,
- make one option tighten or clarify the requirement,
- make one option reduce complexity or exposure,
- keep the fourth option available for a higher-ambition or assumption-accepting path if the user explicitly wants it.

## Follow-Up Question Rule

If a material issue exists, the next turn must contain at least one question card that:

- names the tradeoff or conflict,
- includes one safe in-scope option,
- includes one option that trims complexity,
- includes one option that explicitly accepts the tradeoff if the user wants it.
- If the issue is not a conflict but a weak assumption or missing requirement, the card should name that weakness and present options to repair, constrain, validate, or consciously accept it.
