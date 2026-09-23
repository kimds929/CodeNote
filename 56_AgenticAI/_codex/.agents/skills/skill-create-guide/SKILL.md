---
name: skill-create-guide
description: >
    SKILL을 Creation시 따라야할 내용은 내장 tool인 `skill-creator`의 내용을 따르며, `SKILL.md` 작성시에 파일내에 content의 구조는 아래 `## Template`을 참고하여 작성한다.
---

# manual:skill-create-guide
## SKILL.md Template
아래 Template의 sub-section을 모두 갖춰야하는 것은 아니며 guide일 뿐이다.
```
---
name: skill-name
description: >
  SKILL에 대한 요약 설명이다.
  SKILL이 어떤경우에 발동 되어야 하는지 기술한다.
---

# skill-name
## 역할 및 목적
이 SKILL의 역할과 목적이다.

## 입력
이 SKILL을 작동할 때 반드시 필요한 입력사항에 대해 기술한다.

## 실행 절차
이 SKILL의 실행 절차를 기술한다.


## 출력
이 SKILL이 작동한 결과물에 대한 사항을 기술한다.

## 규칙
이 SKILL에서 지켜야할 규칙에 대해 기술한다.
규칙 Level을 나눌 필요가 있을 때에는 sub-section으로 `### MUST`, `### SHOULD`, `### AVOID`, `### NEVER`의 기준으로 구분하여 기술한다.

## 참고 자료 (Optional)
이 SKILL작동시에 반드시 참고해야할 자료가 있다면 그 자료들을 기술한다.
```