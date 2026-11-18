# Progress Tracking

## Goal

Keep every turn auditable and easy to scan while showing the evolving prompt state.

## Fixed Section Order

Always keep this section order:

1. `Original Interpretation`
2. `Preserved Core`
3. `Turn Status Summary`
4. `Decision Status`
5. `Adopted Ideas And Prompt Reinforcement`
6. `Risk And Conflict Review`
7. `Idea Question Cards`
8. `Open Question`

## Turn Status Summary Board

Summarize these fields in compact Korean:

- `task_importance`
- `route`
- `research_mode`
- `turn_state`
- `current_direction`
- `confirmed_or_adopted`
- `needs_exploration`
- `agent_stop_recommendation`
- `user_stop_choice`
- `subagent_permission_state`
- `audit_coverage`

Recommended format:

```md
### Turn Status Summary
- 현재 방향: <current_direction>
- task importance / route / research: <task_importance> / <route> / <research_mode>
- turn state: <turn_state>
- 이미 반영됨: <confirmed_or_adopted>
- 추가 탐색: <needs_exploration>
- sub-agent 상태: <subagent_permission_state>
- 검토 커버리지: <audit_coverage>
- 중단 권고: <agent_stop_recommendation>
- 사용자 종료 선택: <user_stop_choice>
```

## Decision Status

Always show:

- `User Confirmed`
- `Agent Auto-Confirmed`
- `Open Questions`

`Agent Auto-Confirmed` items must be rendered in one-line form only.
Use importance markers:

- no marker = low
- `*` = medium
- `★` = high

Recommended format:

```md
### Decision Status
- User Confirmed:
  - <item_1>
- Agent Auto-Confirmed:
  - <item -> value (reason)>
  - * <item -> value (reason)>
  - ★ <item -> value (reason)>
- Open Questions:
  - <item_1>
```

## Adopted Ideas And Prompt Reinforcement

If ideas were adopted:

- list adopted labels or freeform decisions,
- state how they changed the prompt,
- show `reinforced_prompt_snapshot.compact`.

If no ideas were adopted yet:

- explicitly say `아직 채택된 idea 없음`.

## Risk And Conflict Review

Always summarize:

- contradiction check,
- scope drift check,
- prompt collision check,
- feasibility or overload check,
- whether a resolution question is required next.

Recommended output:

```md
### Risk And Conflict Review
- 충돌 여부: <none | summary>
- scope drift: <none | summary>
- 실행 리스크: <none | summary>
- 다음 해결 질문 필요: <yes | no>
```

## Idea Question Cards

Keep each card self-contained.

- End every question card with a single `&#9733; Recommendation : ...` line.
- In that line, name the single recommended option letter for that card and explain it briefly.
- Do not create a separate `Recommended Path` section.
- Keep each card auditable without needing another section to interpret the recommendation.

## Open Question

Always add exactly three follow-up questions after `Idea Question Cards`.

- Write them as if the user is asking the agent.
- Label them in bold as `Open Q1`, `Open Q2`, and `Open Q3`.
- Put two line breaks before and after each question for spacing.
- Make each question one line and thought-provoking.
- Use them to deepen the topic, query, task, or unresolved tradeoff rather than repeating the existing options.
