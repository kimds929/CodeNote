# basic_rule.md
AgenticAI 과정에서 공통적으로 반드시 지켜야 하는 Rule

## RULE
 - 기본적으로 Workspace 최상단의 `_reference` 폴더는 읽지 않는다. Human으로부터 `_reference` 폴더의 접근 요청을 받으면 반드시 확인 후 승인시 접근한다.
 - Agent가 Human으로부터 Prompt 요청을 받으면 `workflow`의 `description`으로 적용 가능한 workflow를 확인하고, 해당 workflow 본문에서 실행 절차·출력 형식·검증 규칙을 확인한 후 우선 적용한다. 작업 완료 전 workflow 준수 여부와 결과 확인 가능 여부를 검증하며, 파일 생성 성공과 결과 표시 성공을 구분한다.
 - markdown(`*.md`) 파일을 제외한 나머지 확장자 파일에 `read`요청이 있을 경우, 직접 읽지말고 반드시 관련된 `workflow`가 있는지 확인 후에 관련 지침이 있을 경우 지침대로 read한다. Tabular Data는 파일 읽기 도구로 직접 읽지 않고, 반드시 관련 workflow에 따라 Python으로 처리한다.
 - CSV·Excel·Parquet 등 Tabular Data의 원시 본문·행·셀 값은 `read_file`, `search_files` 등의 도구로 읽거나 agent 컨텍스트·채팅에 출력하지 않는다. 데이터 확인·분석 결과는 행 수·컬럼·자료형·결측치·집계값 등 요약 정보로만 반환한다.
 - 모델 응답은 반드시 공백이 아닌 사용자용 텍스트, 유효한 도구 호출, 또는 명시적인 오류 메시지 중 하나를 포함해야 한다. 빈 응답이나 공백 응답을 정상 완료로 처리하지 않는다. 도구 호출이 있는 경우 도구 호출 정보를 보존하고 텍스트가 없다는 이유로 빈 assistant 응답으로 변환하지 않는다. 응답을 생성할 수 없는 경우 원인을 숨기지 말고 명시적인 오류 메시지를 반환한다. 도구 호출 이후에는 최종 결과를 설명하는 assistant 응답을 반환한다.


<!-- AGENTS.md
항상 지켜야 할 핵심 규칙:
- 기존 architecture를 우선 유지한다.
- 테스트 없이 behavior를 변경하지 않는다.
- secret을 코드에 넣지 않는다.

상세 가이드:
- architecture 관련 작업 → .agents/manuals/architecture.md
- DB 관련 작업 → .agents/manuals/database.md
- 보안 관련 작업 → .agents/manuals/security.md
- 테스트 관련 작업 → .agents/manuals/testing.md -->