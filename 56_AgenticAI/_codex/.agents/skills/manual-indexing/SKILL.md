---
name: manual-indexing
description: >
  Create or update a scope-specific INDEX.md catalog for Global or Local
  Manual folders. Use when the user asks to index, refresh, or inspect which
  manuals are relevant to a request; do not use it to edit a MANUAL.md.
metadata:
  short-description: Index Global or Local manuals
---

# manual-indexing

## 역할 및 목적
선택된 Manual root 바로 아래에 있는 Manual들의 `MANUAL.md` metadata를
집약하여 해당 root의 `INDEX.md`를 생성하거나 갱신한다.

`INDEX.md`는 query에서 관련 Manual을 빠르게 찾기 위한 catalog이다. 실제
작업 규칙은 선택된 Manual의 `MANUAL.md`가 담당하므로, 이 skill은 Manual
본문을 복제하거나 수정하지 않는다.

## 입력
실행 전에 다음 Scope를 반드시 사용자에게 확인한다.

> **어떤 Scope의 Manual 폴더의 INDEX.md 파일을 Create/Update할 것인가요?**
- Option 1. Global + Local Manual Folder
- Option 2. Local Manual Folder
- Option 3. Global Manual Folder

경로는 현재 적용 중인 `AGENTS.md`의 path variable 정의를 기준으로
resolve한다.

- Global Manual root: `path:GLOBAL_MANUALS`
- Local Manual root: `path:LOCAL_MANUALS`

Option 1을 선택하면 두 root를 하나로 합치지 않고 각각 독립적으로 처리하여 각각의 root에 INDEX.md파일을 Create/Update한다.

## 실행 예제
1. 사용자가 선택한 Scope에 해당하는 Manual root를 확인한다.
2. 해당 root의 바로 아래 항목 중 Manual directory만 탐색한다.
3. 각 Manual directory의 `MANUAL.md`를 읽고 다음 정보를 추출한다.
   - `name`
   - `description`
   - query 판단에 도움이 되는 `triggers`, `keywords`, `when_to_use`
4. root에 있는 `INDEX.md`의 generated catalog를 생성하거나 갱신한다.
5. Manual 이름순으로 안정적으로 정렬하고 각 Manual의 상대경로를 기록한다.
6. 생성된 INDEX의 링크, 누락된 `MANUAL.md`, 누락 metadata를 확인한다.
7. 변경된 파일과 검증 결과를 사용자에게 보고한다.

권장 catalog 형식은 다음과 같다.

```md
# Manual Index

- Scope: Local
- Manual root: `path:LOCAL_MANUALS`
- Source: 각 Manual directory의 `MANUAL.md`

## Manual Catalog

| Name | Description | Query Signals | MANUAL.md |
|---|---|---|---|
| example-manual | Manual의 목적 요약 | 관련 query, keyword | [MANUAL.md](./example-manual/MANUAL.md) |
```

기존 INDEX에 사용자 작성 내용이 있으면 다음 marker 사이의 영역만
자동으로 갱신한다.

```md
<!-- BEGIN GENERATED MANUAL CATALOG -->
<!-- END GENERATED MANUAL CATALOG -->
```

## 출력

최종 보고에는 다음을 포함한다.

- 처리한 Scope와 실제 Manual root
- 생성 또는 갱신한 `INDEX.md` 경로
- catalog에 포함된 Manual 수
- `MANUAL.md` 또는 metadata가 누락된 항목
- 링크 검증 결과

파일 생성 성공과 catalog 내용 검증 성공을 구분하여 보고한다.

## 규칙

### MUST

- Global INDEX에는 Global Manual root의 Manual만 포함한다.
- Local INDEX에는 Local Manual root의 Manual만 포함한다.
- Option 1에서는 Global INDEX와 Local INDEX를 각각 갱신한다.
- `MANUAL.md`의 `name`과 `description`을 catalog의 기본 정보로 사용한다.
- Manual directory가 `MANUAL.md`를 가지고 있는지 확인한다.
- 경로는 가능한 한 INDEX 기준의 상대경로로 기록한다.
- 선택된 Scope 밖의 Manual을 임의로 추가하지 않는다.

### SHOULD

- `triggers`, `keywords`, `when_to_use`가 있으면 Query Signals에 반영한다.
- metadata가 부족한 경우 내용을 임의로 만들어내지 말고 경고로 보고한다.
- 이름, 정렬, 링크 형식을 결정적으로 유지하여 불필요한 diff를 줄인다.
- `INDEX.md`가 없으면 새로 생성하고, 있으면 기존 수동 작성 영역을 보존한다.
- Local과 Global에 같은 이름의 Manual이 있더라도 각 INDEX에는 해당 root의
  항목을 유지한다. Local 우선 해석은 Manual 탐색 단계에서 적용한다.

### AVOID

- `MANUAL.md`의 전체 본문을 INDEX에 복사하지 않는다.
- `scripts/`, `references/`, `assets/`를 별도 Manual로 catalog에 넣지 않는다.
- 현재 query와 관련이 없다는 이유로 실제 Manual directory를 임의로 삭제하거나
  INDEX에서 누락하지 않는다.

### NEVER

- 사용자에게 Scope를 확인하지 않고 Global 또는 Local INDEX를 갱신하지 않는다.
- 다른 Scope의 Manual을 현재 INDEX에 섞지 않는다.
- `MANUAL.md`가 없는 directory를 정상 Manual인 것처럼 기록하지 않는다.
- 이 skill의 실행만으로 Global/Local 간 우선순위 규칙을 변경하지 않는다.
