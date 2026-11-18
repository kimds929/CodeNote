# AGENTS.md
모든 Project에 대해 공통적으로 따라야 하는 Global Rule & Global Guidance

## DEFINITION
### Global Definition Principles
- `<NAME>`: 문서에서 개념, 역할, 논리적 변수 또는 경로 변수를 식별하기 위한 symbolic identifier
- `{name}`: 명령어나 템플릿에서 실행 시 실제 값으로 대체해야 하는 substitution placeholder
- 위 표기는 자동 치환되지 않는다. 실제 실행 시에는 실행 환경에서 확인한 값을 사용한다.

### Variable Definitions
#### Common Variables
- `<AGENT>` : LLM 기반으로 명령을 수행하는 주체를 의미한다. 
- `<USER>` : `<AGENT>`에게 명령하는 사용자를 의미한다.

### Resource Reference Syntax
다음 표기는 각 리소스를 식별하기 위한 논리적 참조 이름이다.
리소스 참조는 다음 규칙을 따른다.
- Agent reference = `agent:` + Agent name (예: `agent:security-reviewer`)
- Skill reference = `$` + Skill name (예: `$code-review`)
- Tool reference = `tool:` + Tool name (예: `tool:pytest`)
- MCP Server reference = `mcp:` + MCP Server name (예: `mcp:github`)
- MCP Tool/Capability reference = `mcp:` + MCP Server name + `/` + Tool name (예: `mcp:github/create-pr`)
- Manual reference = `manual:` + Manual name (예: `manual:data-analysis`)

위 표기는 자동 치환, import 또는 실행을 의미하지 않는다.
실제 리소스의 존재 여부와 사용 가능 여부는 현재 실행 환경에서 확인한다.


#### Path Variables
다음 표기는 경로를 식별하기 위한 논리적 참조 이름이다.

- `path:HOME` : 사용자의 home directory (= `$HOME`)
- `path:GLOBAL` : 모든 repository/project에서 공통으로 사용하는 global Agent resource의 root directory (= `path:HOME/.codex`)
- `path:REPO_ROOT` : 현재 작업 repository의 최상위 directory
- `path:LOCAL` : 현재 repository/project에서만 사용하는 local Agent resouce의 root directory (=`path:REPO_ROOT/.agents`)
- `path:PROJECT_ROOT` : repository 내부에서 실제 project/application이 시작되는 directory (= `path:REPO_ROOT/project`)

- `path:GLOBAL_MANUALS` : global manual directory (= `path:GLOBAL`/manuals`)
- `path:LOCAL_MANUALS` : repository-local manual directory (= `path:REPO_ROOT/.agents/manuals`)

- `path:PYTHON_ENV` Python interpreter 경로 (=`C:\Users\kimds929\Python_VirtualEnv\Python311\Scripts\python.exe`)


---
## RULE
모든 작업에서 공통적으로 준수해야 하는 행동 및 작업 규칙을 정의한다.

### COMMON RULE
- 모델 응답은 반드시 공백이 아닌 사용자용 텍스트, 유효한 도구 호출, 또는 명시적인 오류 메시지 중 하나를 포함해야 한다.

### PERMISSIONS RULE
- `path:REPO_ROOT/_reference`는 기본적으로 접근 금지 영역이다.
- `<USER>`의 현재 요청에 해당 directory 접근이 명시적으로 포함되지 않은 경우,
  해당 directory의 파일을 enumerate, search, read, inspect하지 않는다.
- `<USER>`가 명시적으로 접근을 요청한 경우에는 그 요청 자체를 접근 승인으로 간주한다.

### WORKING RULE
- `<AGENT>`가 어떤 SKILL기반으로 작업을 수행할 때, 작업 완료 전 SKILL내용의 준수 여부와 결과 확인 가능 여부를 검증하며, 파일 생성 성공과 결과 표시 성공을 구분한다.

### READ_FILE RULE
- CSV, Excel, Parquet 등 Tabular Data는 generic file-reading 방식으로 전체 내용을
  LLM context에 직접 로드하지 않고, 반드시 관련 SKILL 또는 Python으로 처리한다. 
- 특정 행·셀 또는 raw value가 작업 수행에 필요하거나 `<USER>`가 명시적으로 요청한 경우, 필요한 범위에 한하여 해당 값을 사용할 수 있다.
- 불필요한 전체 dataset 또는 대량의 raw rows를 응답에 노출하지 않는다.

