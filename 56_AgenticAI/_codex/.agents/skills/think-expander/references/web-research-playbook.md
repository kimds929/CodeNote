# Web Research Playbook

## Goal

Use external grounding only when it materially improves the quality, specificity, or safety of the next idea question set.

## When To Upgrade To `web_plus_llm`

Upgrade from `none` or `llm_only` when one or more of these are true:

- the domain may have changed recently,
- the task quality depends on current market or ecosystem patterns,
- the user asks for stronger ideas based on what exists now,
- the request contains unfamiliar or ambiguous terms,
- high-risk recommendations require fresher grounding,
- external examples would materially reduce shallow generic questioning.

## External Finding Types

Collect only the minimum needed:

- current examples,
- market or competitor patterns,
- standards or regulations,
- terminology clarification,
- best-practice signals,
- notable constraints that affect prompt quality.

## Conversion Rule

Do not turn web findings into direct mandates unless the user asked for that.
Convert them into:

- `external_findings`
  - compact source-backed observations,
- `source_backed_questions`
  - higher-quality question cards that help the user decide how to use those findings.

## Research Boundaries

- Preserve user intent as the primary anchor.
- Use official or primary sources first when accuracy matters.
- Summarize rather than quote heavily.
- Do not let external examples override internal user constraints.

## High-Risk Domain Rule

For medical, legal, financial, or other high-risk domains:

- keep expansion structural rather than advisory,
- use research to sharpen questions, not to fabricate expert decisions,
- surface uncertainty explicitly,
- avoid speculative suggestion disguised as authoritative guidance.

## Output Reminder

If web grounding influenced the turn:

- reflect that in `research_mode`,
- summarize the external finding briefly in Korean,
- show how it changed the next question card or option contrast.
