# Think-Clarifier Design Rationale

This package combines the local `meta-skill-creator` rules with requirements-elicitation guidance to make the interview stronger without bloating `SKILL.md`.

## Local design inputs

- `interview-protocol.md`
  - fixed the minimum reusable output fields
- `resource-selection-rule.md`
  - kept `SKILL.md` short and moved long detail into `references/`
- `quality-rubric.md`
  - forced visible trigger language, validation readiness, and safety boundaries
- `validation-playbook.md`
  - required sample scenarios and a revision loop

## Design goals in vNext

### 1. Planning quality and output quality both need explicit discovery

The prior package focused mostly on task direction. That left output structure vulnerable to model guesses. The new two-stage design separates planning clarification from output clarification so the user can confirm both the task boundary and the intended artifact itself.

### 2. Runtime sub-agent contracts must obey live tool policy

The prior package assumed required roles could run whenever the route demanded them. In practice, live tool policy can require explicit user permission before any sub-agent spawn. That is why the new package adds:

- `subagent_permission_state`
- an `Ask & Gate` rule
- logical-role mapping onto generic spawned agents
- trace-backed summaries for permission, run, and skip outcomes

### 3. Better questions come from ranking uncertainty, not fixed order

The package now ranks blockers using a small UCB-style priority rule so each turn asks the questions with the best expected payoff. That improves multi-turn efficiency without reducing auditability.

### 4. Output manuals reduce repeated discovery

When artifact structure matters, the package now stores reusable `task_manual` files. These manuals improve future interviews, but they remain subordinate to the current user's confirmation.

### 5. Preview-backed validation reduces hidden mismatch

Visual or interactive outputs benefit from a concrete preview. The package now treats preview artifacts as validation support for Stage 2 instead of relying only on prose summaries.

## Design consequences in this package

- `Stage 1: Task Direction Clarification`
  - closes planning blockers
- `Stage 2: Task Output Clarification`
  - closes artifact-shape blockers
- `stage1_state | stage2_state | interview_state`
  - separate "close enough" from "allowed to stop"
- component checklist + output checklist
  - prevent broad summaries from being treated as sufficient evidence
- route gate flags + permission gate
  - make early stop auditable instead of intuitive
- runtime logical-role contract
  - makes `socratic-critic` and `cod-expander` actual obligations while still obeying live tool policy
- priority-based question ordering
  - improves information gain per user turn
- `task_manual` memory
  - keeps reusable output knowledge inside the skill package
- preview protocol
  - gives the user a concrete artifact to confirm when layout or behavior matters

## Similar-pattern conclusion

No local reusable package already covered this exact combination of staged elicitation, permission-gated runtime criticism, persistent output manuals, and preview-backed closure. The existing `think-clarifier` package therefore evolved by extending its own structure rather than by copying a separate local skill.
