# Validation Checklist

Use this checklist before treating the package or a runtime turn as valid.

## Package Structure

- `SKILL.md` exists.
- Frontmatter contains only `name` and `description`.
- `agents/openai.yaml` exists and matches the skill trigger.
- `references/` exists and is linked from `SKILL.md`.
- `assets/templates/` exists and contains reusable response skeletons.
- `_internal/readme.md` exists.
- `_internal/readme.md` starts with `## Table of Contents` and `## Skill Workspace Structure Tree`.
- `_internal/` remains docs-only.

## Trigger Quality

- Positive triggers are concrete.
- Negative triggers exclude translation, summarization, direct implementation, and unstructured brainstorming.
- The description alone is enough to infer when to use the skill.

## Runtime Contract

- Fixed section order is enforced.
- `Decision Status` is present on every user-facing turn.
- Startup decisions are explicit by the end of the first turn unless the user already provided them:
  - `Task Importance`
  - `Route`
  - `Sub-Agent`
- Route options include `auto`, `light`, `standard`, and `deep`.
- `Task Importance` is shown with an inline recommendation.
- `Recommended Route` is shown with an inline reason when route is not explicit.
- Each question card contains `Option A-D`.
- Each question card ends with a single `Recommendation` line naming the best-fit option for that card.
- Direction-shifting options are labeled `Expansion Hypothesis`.
- User-adopted ideas feed back into the reinforced prompt.
- Risk review runs after every user turn.
- The agent cannot stop the skill unilaterally.
- `Idea Question Cards` is followed by `Open Question`.
- `Open Question` contains exactly three bold follow-up prompts labeled `Open Q1`, `Open Q2`, and `Open Q3`.
- `Agent Auto-Confirmed` items are rendered in one-line form only.

## Scenario Checks

- A very short query still produces a safe first-turn card set.
- A first turn without explicit route still asks startup decisions in order.
- An `auto` route still preserves strategic user decisions.
- A reinforcement turn updates the prompt snapshot.
- A conflict turn surfaces the collision and asks a resolution card.
- A freshness-sensitive request can escalate to `web_plus_llm`.
- A no-sub-agent turn declares lower-audit coverage when needed.

## Rubric Alignment

The package should pass:

- Clarity >= 3
- Reusability >= 3
- Context Efficiency >= 3
- Validation Readiness >= 3
- Safety Boundary >= 3
- Documentation Boundary >= 3

At least two of:

- Clarity
- Reusability
- Context Efficiency
- Validation Readiness

should score `4` or higher.
