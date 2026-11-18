# Think-Expander Design Rationale

## Why This Skill Exists

`think-expander` exists for a gap between raw brainstorming and strict requirement interviews.
The user often needs stronger prompt directions, deeper questions, and better idea contrast before implementation or planning.
That need is not well served by:

- pure paraphrasing,
- direct execution,
- or full requirement-interview workflows.

## Why It Is Complex

This package is intentionally `complex` because it combines:

- multi-turn interaction,
- prompt reinforcement,
- fixed output structure,
- mandatory four-lane options,
- critique after every user turn,
- optional web grounding,
- optional sub-agent logic,
- explicit stop authority rules.

## Why It Is Not `think-clarifier`

`think-clarifier` clarifies blockers into a planning-ready brief.
`think-expander` strengthens an evolving prompt and idea surface.

It borrows only the useful parts of `think-clarifier`:

- permission-aware runtime role usage,
- structured progress summaries,
- explicit critique loops,
- user-only stop authority.

It does not inherit:

- full staged requirement discovery,
- output-manual management,
- preview workflows,
- or planning-brief production as its main goal.

## Why `A-D` Is Mandatory

The four-lane structure creates consistent contrast.
It keeps at least one safe path visible while also preserving exploration space.
That prevents the skill from collapsing into either:

- repetitive safe rewrites,
- or chaotic creativity with weak relevance.

## Why Reinforced Prompt Snapshots Matter

Without explicit prompt reinforcement, multi-turn ideation becomes hard to reuse and easy to drift.
The compact and expanded snapshots make the current direction visible and reusable.

## Why Risk Review Runs Every Turn

The skill deliberately accumulates ideas.
That means contradiction, scope drift, and prompt bloat can appear gradually.
A mandatory risk loop prevents the package from producing attractive but incoherent outputs.
