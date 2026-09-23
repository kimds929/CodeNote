# python_env.md
Python 코드와 관련된 전체 메뉴얼.
Python 코드 작성/수정/리팩토링/실행을 위한 Manual, Python코드를 terminal에서 실행할 때에도 반드시 아래 내용을 참고하여 준수 할 것.

## 지침
### 1) 실행 환경 및 버전 확인 (재현성)
- 가상환경(인터프리터 고정)
    - VENV_PATH : `C:\Users\kimds929\Python_VirtualEnv\Python311\Scripts\python.exe`
- 버전/패키지 확인은 **항상 인터프리터를 붙여서 실행** (pip 경로 꼬임 방지)
    - Python 버전: `{VENV_PATH} --version`
    - pip 버전: `{VENV_PATH} -m pip --version`
    - 라이브러리 목록: `{VENV_PATH} -m pip list`
- (선택) 핵심 라이브러리만 빠르게 확인하는 경우 예시
    - `{VENV_PATH} -c "import pandas as pd; print(pd.__version__)"`

### 2) pip Library설치
- 사내 SSL 문제로 pip library설치시에 아래 방식으로 Library를 설치해야한다.
`{VENV_PATH} -m pip install {library_name} --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org`

### 3) Python 코드 작성 및 수정
#### 작성, 리팩토링 및 수정원칙 (MUST)
- Python 코드 작성에 대한 Rule은 `python_coding_manual.md` workflow를 참고하여 해당 지침에 맞추어 작성할 것

#### 리팩토링 원칙(MUST)
- 변수의 사용 및 앞뒤 관계에 맞추어, 변수/함수/Class 가 중복 정의 되지 않도록 한다.
- 기능의 앞뒤 관계를 고려하여, 어느부분을 앞에서 미리 정의할지 어느부분까지 기능을 나눌지를 고려하여 코드를 재작성한다.

#### 수정원칙 (MUST)
- 코드 수정을 요구 하는 경우에는 최소수정을 원칙으로 할 것. 코드별 Dependency를 고려하여 최소 수정하되, `python_coding_manual.md` workflow를 참고하여 코드 작성 원칙을 고려하여 작성할 것
- 코드 수정시에 관련된 주석 내용도 반드시 Update할 것

### 3) 코드실행만을 위한 임시 python file 생성 및 삭제
 - 결과 확인 및 코드 실행을 통한 결과 return이 필요한 경우 `임시 코드 file`을 생성해서 실행할 수 있다.
 - 임시 code python file은 `_temp/`폴더에 `임시 python file`을 만들어서 코드를 생성해서 실행한다.
   실행 한 뒤에 해당 `임시 python file`을 삭제한다.
   