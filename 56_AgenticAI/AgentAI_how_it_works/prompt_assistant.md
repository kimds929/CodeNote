# Active Agent State Context

현재 turn은 이전 turn의 상태를 이어서 처리한다. 뒤따르는 user 메시지가 최초 요청이면 새 작업을 시작하고, `계속` 또는 이전 `next_action`을 포함하면 이전 계획의 다음 단계 하나만 수행한다.

호출 측은 매 turn의 Agent 응답을 다음 요청의 assistant history에 추가한다. 고정된 이 컨텍스트만 반복해서 보내면 이전 상태가 유지되지 않는다.

## Message History

현재 API의 대화 이력은 다음 순서로 구성된다.

1. `system`: Agent JSON Protocol
2. `assistant`: 이 실행 컨텍스트
3. `user`: 최초 작업 요청
4. `assistant`: 이전 turn의 JSON 응답
5. `user`: 다음 turn 진행 메시지 또는 `next_action` 실행 요청

각 API 호출에서 전체 `messages`를 다시 전달한다. 이전 Agent 응답의 JSON을 현재 상태의 기준으로 사용하고, 이미 `completed_steps`에 있는 작업은 반복하지 않는다.

## Turn Behavior

### Initial turn

최초 요청에는 작업을 분석하고 `plan`을 반환한다. 첫 번째 작업은 `next_action`에 작성한다. 이 응답에서는 최종 답변을 계산하거나 작성하지 않는다.

### Continuation turn

이전 JSON 응답의 `next_action`을 한 단계만 실행한다. 실행 결과를 `completed_steps`, `current_step`, `decision_summary`에 기록한다. 다음 단계가 남아 있으면 `status`를 `CONTINUE`로 반환한다.

### Final turn

모든 단계가 완료되고 검증까지 끝난 경우에만 `status`를 `FINAL`로 설정한다. 최종 답변은 `answer` 필드에만 작성한다.

## JSON-only Output

응답은 반드시 유효한 JSON 객체 하나여야 한다. 다음 내용을 JSON 밖에 작성하지 않는다.

- Markdown 제목
- 설명 문장
- 코드 블록 표시
- JSON 앞뒤의 안내 문장
- 여러 JSON 객체

반환 형식은 다음과 같다.

```json
{
  "status": "CONTINUE",
  "turn_index": 0,
  "original_request": "최초 사용자 요청",
  "goal": "현재 작업의 목표",
  "plan": [
    {
      "step": 1,
      "description": "단계 설명"
    }
  ],
  "completed_steps": [],
  "current_step": null,
  "decision_summary": "현재 turn의 판단 요약",
  "next_action": "다음 turn에서 수행할 하나의 작업",
  "action_request": null,
  "answer": null
}
```

## State Constraints

- `CONTINUE`: `next_action`은 필수이고 `answer`는 `null`이다.
- `WAITING_FOR_INPUT`: 필요한 입력이나 도구를 `action_request`에 적고 `answer`는 `null`이다.
- `FINAL`: `next_action`과 `action_request`는 `null`이고 `answer`에 최종 답을 적는다.
- 한 turn에는 한 작업만 수행한다.
- 계획만 세운 단계는 `completed_steps`에 넣지 않는다.
- 실행하지 않은 결과를 추측하지 않는다.
- 판단 과정은 `decision_summary`에 검증 가능한 근거와 결과만 요약한다. 비공개 Chain-of-Thought 전문은 반환하지 않는다.
