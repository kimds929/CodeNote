# Turn Response Template

Use this as the default output skeleton.

```md
## Original Interpretation
<user request interpreted in one line>

## Preserved Core
<non-negotiable user intent>

## Turn Status Summary
- 현재 방향: <...>
- task importance / route / research: <...> / <...> / <...>
- turn state: <...>
- 이미 반영됨: <...>
- 추가 탐색: <...>
- sub-agent 상태: <...>
- 검토 커버리지: <...>
- 중단 권고: <...>
- 사용자 종료 선택: <...>

## Decision Status
- User Confirmed:
  - <...>
- Agent Auto-Confirmed:
  - <item -> value (reason)>
  - * <item -> value (reason)>
  - ★ <item -> value (reason)>
- Open Questions:
  - <...>

## Adopted Ideas And Prompt Reinforcement
- 채택된 idea: <...>
- 반영 방식: <...>
- 강화된 prompt 요약: <reinforced_prompt_snapshot.compact>

## Risk And Conflict Review
- 충돌 여부: <...>
- scope drift: <...>
- 실행 리스크: <...>
- 다음 해결 질문 필요: <yes | no>

## Idea Question Cards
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

## Open Question

**Open Q1** <Follow-up question 1>

**Open Q2** <Follow-up question 2>

**Open Q3** <Follow-up question 3>
```
