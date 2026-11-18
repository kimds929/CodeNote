# Web Research Playbook

Use web research only to improve the interview, not to replace the user's context.

## Purpose

Trigger `research_mode` when targeted external context will materially improve:

- terminology clarification,
- domain-specific constraints,
- non-functional quality prompts,
- comparable workflow patterns,
- output archetype structure,
- `task_manual` creation or refresh,
- or high-stakes safety checks.

## Use Inside Parallel Orchestration

- When parallel mode is active, `evidence-scout` is the only role that should perform external lookup.
- `evidence-scout` should return `external_findings`, relevant `risk_flags`, `source_backed_questions`, and `manual_delta` candidates, not final conclusions.
- External findings must feed clarification prompts, `task_manual` deltas, and readiness checks instead of overriding user-provided context.

## Source Priority

Search in this order whenever possible:

1. Official documentation or standards
2. Recognized professional bodies or research institutes
3. Vendor documentation relevant to the named tool or platform
4. High-quality practitioner references

Avoid relying on anonymous summaries when stronger sources exist.

## Research Modes

### `off`

- No search.
- Use only the user's context and local files.

### `targeted`

- Search `1-3` queries.
- Focus on unknown nouns, constraints, quality targets, or output archetype expectations.
- Add only `2-5` follow-up questions or manual deltas.

### `broad`

- Search across similar workflows, policy context, representative quality targets, and artifact patterns.
- Use for regulated, security-sensitive, or explicitly comparative requests.
- Stop once the added findings no longer change the interview plan or manual delta.

## Output-Archetype Research

When `Stage 2` creates or refreshes a `task_manual`:

1. Confirm the output family first.
2. Search for canonical sections, common responsibilities, quality cues, and preview expectations.
3. Convert findings into:
   - `canonical_elements`
   - `optional_elements`
   - `questions_to_confirm`
   - `delta_log`
4. Keep the manual in English, but convert user-facing questions back into Korean.
5. Treat research as input to the interview, not as permission to skip user confirmation.

## Query Patterns

### Domain concept

- `"<term>" official documentation`
- `"<term>" requirements constraints`
- `"<term>" standard certification regulation`

### Quality and constraints

- `"<domain>" performance security availability requirements`
- `"<domain>" compliance constraints`
- `"<domain>" quality attribute scenarios`

### Similar cases

- `"<domain>" requirements elicitation best practices`
- `"<tool or workflow>" implementation planning checklist`
- `"<domain>" stakeholder interview questions`

### Output structure

- `"<output archetype>" required sections`
- `"<output archetype>" best practice layout`
- `"<output archetype>" UX pattern elements`
- `"<output archetype>" accessibility checklist`

## Extraction Rules

Collect only findings that affect the next question set, preview, or manual:

- definitions that change the meaning of the request,
- mandatory constraints or legal boundaries,
- common stakeholder or workflow roles,
- quality attributes that should be explicitly discussed,
- measurable success indicators or known failure patterns,
- canonical sections or elements for the output family,
- common layout or behavior expectations that should be confirmed with the user.

Ignore general marketing language and long descriptive sections.

## Research To Question Conversion

Turn each useful finding into one of these:

- a clarification question,
- a boundary check,
- a priority question,
- a quality target question,
- a risk confirmation question,
- or a `task_manual` delta candidate.

### Examples

- Finding: a named standard applies to the domain.
  - Question: "이번 요청에도 `<standard>` 기준을 실제 요구사항으로 봐야 할까요?"
- Finding: the domain often treats availability as critical.
  - Question: "가용성이나 복구 목표를 이번 결과물의 품질 기준에 포함해야 할까요?"
- Finding: similar web pages usually include a testimonial section.
  - Question: "유사한 웹페이지에서는 `testimonial` 섹션이 자주 필수인데, 이번에도 포함해야 할까요?"
- Finding: the named tool has multiple deployment models.
  - Question: "여기서는 SaaS와 self-hosted 중 어느 배포 모델을 전제로 보면 될까요?"

## Safety Rules

- Never override explicit user context with generic web advice.
- Keep high-stakes domains in `needs confirmation` state until the user confirms applicability.
- Prefer asking a better question over asserting an external fact as settled.
- If search results conflict, summarize the conflict and ask the user to choose.

## Research Output Format

When research is used, add:

- `research_mode`
- `external_findings`
- `source_backed_questions`
- `task_manual_delta` when Stage 2 uses a manual

Keep each list short and decision-oriented.
