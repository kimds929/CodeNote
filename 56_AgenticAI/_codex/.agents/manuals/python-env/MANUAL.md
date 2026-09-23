---
name: python-env
description: >
    Python 코드와 관련된 전체 메뉴얼.
    Python 코드 작성/수정/리팩토링/실행을 위한 Manual, Python코드를 terminal에서 실행할 때에도 반드시 아래 내용을 참고하여 준수 할 것.
---

# manual:python-env
#### 가상환경의 사용
- Python 관련 작업을 수행하는 경우 기본 interpreter로 `path:PYTHON_ENV`를 사용한다.
- 실행 전에 `path:PYTHON_ENV`가 존재하고 실행 가능한지 확인한다.
- 존재하지 않거나 사용할 수 없는 경우 다른 Python interpreter를 임의로 사용하지 않는다.
- 다른 interpreter 사용이 필요한 경우 `<USER>`에게 확인한다.

#### Module or Library의 설치
사내 SSL 문제로 pip library설치시에 아래 방식으로 Library를 설치해야한다.
`path:PYTHON_ENV -m pip install {library_name} --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org`

#### Python 코드 작성 및 수정
##### 코드파일 작성 및 수정원칙
코드 수정을 요구 하는 경우에는 최소수정을 원칙으로 할 것. 코드별 Dependency를 고려하여 최소 수정하되, 개별 코드 파일 안의 내용은 `manual:python_code_guide` MANUAL을 참고하여 코드 작성 원칙을 고려하여 작성할 것
- 코드 수정시에 관련된 주석 내용도 반드시 Update할 것

##### 코드실행만을 위한 임시 python file 생성 및 삭제
 - 결과 확인 및 코드 실행을 통한 결과 return이 필요한 경우 `임시 코드 file`을 생성해서 실행할 수 있다.
 - 임시 code python file은 `path:REPO_ROOT/_temp/`폴더에 `임시 python file`을 만들어서 코드를 생성해서 실행한다.
   실행 한 뒤에 해당 `임시 python file`을 삭제한다.