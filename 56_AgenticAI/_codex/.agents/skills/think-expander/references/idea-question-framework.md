# Idea Question Framework

## Goal

Produce compact, high-leverage question cards that expand the user's thinking without severing traceability to the preserved core.
Use the same card format for idea expansion, risk surfacing, and corrective clarification when those moves improve the user's next decision.
Not every internal question needs to become a user-facing card.

## User-Facing Card Count

- Card count applies to user-facing cards after triage and pre-resolution.
- `auto`
  - Prefer `0-2` cards.
- `light`
  - Prefer `1-2` cards.
- `standard`
  - Prefer `1-3` cards.
- `deep`
  - Prefer `2-5` cards when useful.

## Card Structure

Each question card must contain:

- `Question Description`
- `Why Important?`
- `Option A`
- `Option B`
- `Option C`
- `Option D`
- `Recommendation`

The user may still answer freely or combine options.

## Card Intent

Each card should have one primary intent:

- `idea expansion`
  - Open stronger or more differentiated paths.
- `risk surfacing`
  - Expose hidden assumptions, failure modes, tradeoffs, or unsafe shortcuts in the user's current request.
- `correction or reinforcement`
  - Repair missing constraints, sharpen vague success criteria, or strengthen a weak execution direction without changing the goal.

Do not label these intents in the user-facing headers unless the wording naturally helps the user.
Keep the visible format unchanged.

## Mandatory Option Semantics

- `Option A`
  - Stable idea that stays safely within the current scope.
- `Option B`
  - Challenging idea that still stays within the current scope.
- `Option C`
  - Creative idea that goes beyond the current scope.
- `Option D`
  - Very creative idea regardless of scope.

## Mandatory Fields Per Option

Every option must include:

- `Label`
- `Option Name Or Description`
- `Rationale`
- `Pros`
- `Cons`

Each question card must end with one rendered recommendation line.
Use that line to name the single best-fit option for the card and briefly state why it is recommended.

## Expansion Hypothesis Rule

- Label any direction-shifting or scope-stretching option as `Expansion Hypothesis`.
- Usually `Option C` and `Option D` will need that label when they widen direction.
- If `Option A` or `Option B` also changes direction materially, label them too.
- Preserve the user-facing format by placing `Expansion Hypothesis` inside the `Label` field instead of altering the `Option X` header.

## Diversity Rule

The four options must not be cosmetic rewrites.
Create contrast across meaningful axes such as:

- scope control,
- ambition,
- audience fit,
- execution depth,
- validation posture,
- differentiation,
- resource intensity,
- creativity level.

## Chain-Of-Density Use

When using Chain-Of-Density:

1. Start with the preserved core.
2. Generate a plain safe option.
3. Add one stronger in-scope contrast.
4. Add one beyond-scope creative option.
5. Add one high-creativity option.
6. Compress wording until each option is dense but still executable.

## User-Facing Formatting Contract

Render each card as a visibly separated block.
Recommended format:

```md
---
#### [질문 1] <Question_Description>
**Why Important?**: <Why Important?>

**Option A** : <Option_Name_Or_Description> (`<Label>`)
<Rationale>
    (장점) <Pros>
    (단점) <Cons>

**Option B** : <Option_Name_Or_Description> (`<Label>`)
<Rationale>
    (장점) <Pros>
    (단점) <Cons>

**Option C** : <Option_Name_Or_Description> (`<Label>`)
<Rationale>
    (장점) <Pros>
    (단점) <Cons>

**Option D** : <Option_Name_Or_Description> (`<Label>`)
<Rationale>
    (장점) <Pros>
    (단점) <Cons>

&#9733; Recommendation : <Option X - why this is the best fit for this question>
---
```

Formatting rules:

- Render the divider as a standalone `---` line before and after each question card block.
- Indent `(장점)` and `(단점)` lines with exactly four spaces.
- Write `(장점)` and `(단점)` as plain text labels, not as code spans or escaped markers.
- Do not append the recommendation marker to any option header.
- Add exactly one `&#9733; Recommendation : ...` line after `Option D` in each question card.
- In that line, name the single recommended option letter for the card and explain the recommendation briefly.
- Do not print the literal string `\star`.

Repeat the pattern for up to `5` question cards in the same turn, keeping the `---` divider around each question card block.

## Selection Rules

- Keep at least one low-risk in-scope path visible at all times.
- If the task is already strong, reduce novelty but still keep `Option D`.
- If a conflict is active, make at least one option explicitly resolve that conflict.
- If web findings are used, convert them into better questions instead of turning them into unsupported directives.
- If the Socratic review finds a material risk, hidden assumption, or missing requirement, dedicate at least one card to that issue on the next turn.
- When building a `risk surfacing` card, make the four options vary across mitigation posture, scope protection, validation strictness, or assumption tolerance instead of cosmetic wording.
- Strategic and tactical user decisions may become cards.
- `Agent Auto-Confirmed` and `Internal Review Only` items must not become ordinary user-facing cards unless escalation rules re-open them.
