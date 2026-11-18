# Question Bank

Ask short Korean questions with a visible purpose.
Every question must point to at least one checklist component, permission blocker, preview blocker, or task-manual blocker.
Prefer `1-3` dense prompts over a checklist dump.

## Recommended Option Rule

- Every user-facing question must include exactly `3` recommended answer options.
- One option must be explicitly exploration-friendly so the user can widen or challenge the current framing.
- Format each question as one visible card separated by `---` so the user can immediately distinguish question boundaries.
- Keep the option label and short rationale on the same line as `**Option A|B|C** {label} ({rationale})`.
- Mark exactly one most-recommended option per question by appending \star immediately after its rationale.
- Each option must include:
  - a short label
  - a short rationale for why that option is recommended
  - one short pro
  - one short con
- Recommended options are scaffolding, not a hard multiple-choice limit. The user may answer in free form.

Preferred per-question shape:

```md
---
#### [질문 1] {question}
**Why Important?** {why_important}

**Option A** {label} ({what_this_answer_clarifies_or_unlocks}) \star
    (장점) {short_upside}
    (단점) {short_downside}

**Option B** {label} ({rationale})
    (장점) {short_upside}
    (단점) {short_downside}

**Option C** {exploration_friendly_label} ({rationale})
    (장점) {short_upside}
    (단점) {short_downside}
---
```

## Output Language Rule

- When speaking to the user, write Korean unless the user explicitly prefers another language.
- Keep internal field names such as `Goal` or `Output Archetype` in English when you need traceability, but keep the sentence itself Korean.

## Question Ordering

- Score blockers with [question-priority-engine.md](question-priority-engine.md) before picking the next question set.
- Hard overrides always apply in this order:
  1. sub-agent permission gate
  2. contradiction resolution
  3. highest priority score
- Prefer confirmation prompts before opening new discovery prompts.
- Stop adding questions when the next answer would not materially improve stage coverage.
- When multiple questions survive prioritization, give each one its own `3` recommended options instead of reusing one shared option block.

## Prompt Types

- `permission`
  - ask for explicit permission to spawn required logical roles
- `disambiguation`
  - separate competing interpretations or route-shaping ambiguity
- `discovery`
  - gather missing information that the checklist still needs
- `confirmation`
  - close a component with a short recap or explicit yes-no check
- `split follow-up`
  - ask the smallest next question when a prior answer was still too broad

## Permission Gate Prompts

- "이번 인터뷰에서는 `socratic-critic` 서브에이전트가 필요합니다. 실행 권한을 허용할까요?"
- "현재 경로에서는 `socratic-critic`, `cod-expander`가 필요합니다. 서브에이전트 실행을 허용하실지 먼저 확인할게요."
- "서브에이전트 사용을 원하지 않으시면 경로를 낮추거나 제한된 inline 검토로 전환해야 합니다. 어떤 쪽이 나을까요?"

## Stage 1 Prompt Patterns

### Goal / Deliverable / Problem

`disambiguation`

- "이 요청의 핵심은 방향성 정리인가요, 다음 산출물 정의인가요, 아니면 기존 초안 검증인가요?"
- "제가 이 작업을 `<working_interpretation>`로 이해했는데, 이 방향이 맞을까요?"

`discovery`

- "이 작업에서 가장 먼저 얻고 싶은 결과는 무엇인가요?"
- "최종적으로 어떤 형태의 결과물이 나오면 된다고 보시나요?"
- "현재 상태는 어떤 점이 문제이고, 무엇이 달라져야 하나요?"

`confirmation`

- "정리하면 목표는 `<summary>`인데, 이 이해가 맞을까요?"
- "현재 문제를 `<summary>`로 봐도 될까요?"

### Scope / Constraints / Stakeholders

`discovery`

- "이번 단계에서 반드시 포함해야 할 범위와 제외해야 할 범위를 나눠서 알려주세요."
- "반드시 지켜야 하는 제약이 있나요? 예: 도구, 정책, 일정, 형식"
- "누가 결과를 직접 쓰고, 누가 최종 승인하나요?"

`confirmation`

- "범위를 `<summary>`로 고정해도 될까요?"
- "`<role>`을 이번 단계의 결정권자로 기록해도 될까요?"

### Inputs / Outputs / Validation

`discovery`

- "지금 진행에 꼭 필요한 입력과 이번 단계가 내야 할 출력은 무엇인가요?"
- "어떤 검토 신호나 기준이 충족되면 완료로 볼 수 있나요?"

`confirmation`

- "`<summary>`를 충족하면 이 단계는 완료라고 봐도 될까요?"

### Priority / Risks / Assumption Policy

`discovery`

- "속도, 완성도, 품질, 리스크 중 무엇을 먼저 최적화해야 하나요?"
- "가장 크게 걱정되는 실패 요인이나 재작업 위험은 무엇인가요?"
- "가정이 일부 남아도 되는지, 된다면 구현 전에 무엇은 꼭 다시 확인해야 하나요?"

## Stage 2 Prompt Patterns

### Output Archetype / Target Consumer

`discovery`

- "결과물을 어떤 형태로 상상하고 계신가요? 예: 웹페이지, 리포트, 화면, 이메일"
- "이 결과물을 실제로 보는 사람과 판단하는 사람은 누구인가요?"

`confirmation`

- "이번 결과물을 `<output_archetype>`로 고정해도 될까요?"

### Canonical Sections / Elements

`discovery`

- "반드시 들어가야 하는 섹션이나 요소를 빠짐없이 적어주세요."
- "지금 빠지면 품질이 크게 떨어지는 핵심 요소는 무엇인가요?"

`confirmation`

- "필수 요소를 `<summary>`로 정리했는데, 이 목록이 맞을까요?"

### Layout / Placement

`discovery`

- "각 요소는 어디에 배치되어야 하나요? 위, 아래, 좌, 우, 첫 화면, 접힌 아래 등으로 말해주셔도 됩니다."
- "배치 순서나 강조 우선순위가 있나요?"

`confirmation`

- "배치를 `<summary>`로 이해했는데, 이렇게 보면 될까요?"

### Per-Element Responsibilities / Behaviors / States

`discovery`

- "각 요소가 맡아야 하는 역할은 무엇인가요?"
- "클릭, 입력, 전환 같은 상호작용이 있다면 무엇이 반드시 동작해야 하나요?"
- "로딩, 에러, 모바일, 빈 상태처럼 따로 챙겨야 할 상태가 있나요?"

`confirmation`

- "`<element>`는 `<summary>` 역할을 하면 된다고 봐도 될까요?"

### Quality Bar / Preview

`discovery`

- "좋은 결과물이라고 판단하는 기준은 무엇인가요? 예: 명확성, 설득력, 반응형, 접근성"
- "중간 미리보기를 HTML로 보여드리면 어떤 점을 먼저 확인하고 싶으신가요?"

`confirmation`

- "현재 기준이면 `assets/previews/<task_manual_key>/latest.html` 미리보기로 검토를 진행해도 될까요?"

## Research-Backed Follow-Up Prompts

- "외부 자료를 보니 `<constraint_or_quality_target>`가 자주 중요하게 다뤄집니다. 이번 작업에도 적용할까요?"
- "`<term>`이 두 가지 뜻으로 쓰이는데, 여기서는 어느 쪽 의미가 맞나요?"
- "유사 산출물에서는 `<element>`가 보통 필수인데, 이번에도 포함해야 하나요?"
- "외부 패턴상 `<validation_signal>`가 자주 쓰입니다. 이번 결과의 완료 기준으로도 적절할까요?"

## Socratic Probes

Use these after a user answer or internal summary to pressure-test sufficiency.

## Permission Prompt Overrides

Use these permission prompts instead of older examples whenever the skill starts a new interview turn:

- "이번 인터뷰에서는 `socratic-critic`와 `risk-and-constraint-analyst` 서브에이전트를 사용해 답변 충돌과 추가 리스크를 함께 점검할 수 있습니다. 실행 권한을 허용할까요?"
- "현재 경로에서는 `socratic-critic`, `risk-and-constraint-analyst`, `cod-expander`가 필요합니다. 서브에이전트 실행을 허용하실지 먼저 확인할게요."
- "서브에이전트 사용을 원하지 않으시면 경로를 낮추거나 제한된 inline 검토로 진행해야 합니다. 어떤 쪽이 더 적합할까요?"

### Probe Prompts

- "이 답변이 불완전하다면 아직 빠진 핵심 결정은 무엇일까?"
- "사용자가 확인하지 않았는데 내가 사실처럼 가정한 내용은 무엇일까?"
- "승인 경로, 이해관계자, 의존성 중 무엇이 아직 계획을 흔들 수 있을까?"
- "이 완료 기준이 너무 추상적이라 구현자가 여전히 추측해야 하는 부분은 무엇일까?"
- "출력 요소, 배치, 동작 중 아직 비어 있는 축은 무엇일까?"
- "지금 멈추면 어떤 결정이 아직 추측이 될까?"
