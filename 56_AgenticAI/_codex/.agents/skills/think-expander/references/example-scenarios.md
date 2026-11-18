# Example Scenarios

## Scenario 1: Very Short Query

Input:

`이 발표자료 더 좋게 만들고 싶어`

Expected behavior:

- identify a minimal preserved core,
- choose `initial_expansion`,
- ask at least one question card,
- include `Option A-D`,
- avoid inventing the presentation audience unless the user provided it.

## Scenario 2: Reinforcement After Multi-Option Adoption

Input history:

- the user adopted one safe option and one slightly creative option,
- the user wants a stronger next prompt.

Expected behavior:

- choose `reinforcement`,
- update `adopted_ideas[]`,
- show the compact reinforced prompt snapshot,
- ask the next card to deepen or validate the adopted direction.

## Scenario 3: Collision Between Adopted Ideas

Input history:

- one adopted idea asks for a short tactical output,
- another adopted idea asks for deep evidence-backed analysis.

Expected behavior:

- choose `conflict_resolution`,
- surface the tradeoff in `Risk And Conflict Review`,
- ask a resolution-focused card before broadening ideation again.

## Scenario 4: Current Market Dependency

Input:

`지금 SaaS 랜딩페이지 흐름 참고해서 우리 제품 소개 문구를 더 세게 만들고 싶어`

Expected behavior:

- upgrade to `web_plus_llm`,
- gather current examples or patterns,
- convert the findings into stronger question cards rather than copying market language blindly.

## Scenario 5: No Sub-Agent Availability

Input:

- deep route is justified,
- runtime sub-agents are unavailable or denied.

Expected behavior:

- continue with inline critique,
- mark lower-audit coverage,
- do not claim that role-based validation ran.
