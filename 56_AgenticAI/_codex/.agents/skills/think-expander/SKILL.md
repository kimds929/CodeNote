---
name: think-expander
description: "Strengthen short, vague, or improvable queries and in-progress artifacts into denser prompt directions through multi-turn idea questions, startup task-importance and route selection, guarded auto-confirm, prompt reinforcement, and auditable risk review. Use when Codex needs to preserve the user's core intent while expanding execution paths, reduce user-facing decision burden without reducing internal review depth, surface deeper questions, pressure-test hidden assumptions, or improve prompt quality with optional web-backed grounding."
---

# Purpose

Turn a user's short, plain, or improvable query, task direction, or in-progress artifact into a stronger working prompt through multi-turn idea expansion without silently changing the user's goal.

Keep the original intent as the anchor.
Ask only high-leverage idea questions.
Keep internal review breadth high even when user-facing question count is reduced.
Use question cards not only for idea expansion but also for risk surfacing, corrective clarification, and missing-constraint repair when that is the higher-leverage move.
Attach exactly four recommendation lanes per question card.
Fold user-adopted ideas back into the reinforced prompt after every turn.
Review risks, contradictions, and scope drift after every turn.
Only the user can decide to stop.

# Workflow

Follow these steps in order.

1. Read the user's request and write a one-line `Original Interpretation`.
2. Extract the non-negotiable `Preserved Core`.
3. On the first turn, determine whether `task_importance`, `route`, or `subagent_permission_state` were explicitly supplied.
4. If any startup decision is missing, apply [references/startup-decision-policy.md](references/startup-decision-policy.md).
   - Ask `Task Importance`, `Route`, and `Sub-Agent` as separate decisions in that order.
   - Show all four routes inline when route was not explicitly provided.
5. Detect the current `turn_state` using [references/turn-routing.md](references/turn-routing.md).
6. Choose `research_mode = none | llm_only | web_plus_llm`.
7. On the first substantial ideation turn, declare that sub-agents may be used for density expansion, critique, and risk review if runtime policy requires that notice.
8. If runtime support is available, apply [references/sub-agent-runtime-contract.md](references/sub-agent-runtime-contract.md).
   - When `route = standard | deep`, use the `socratic-critic` role before finalizing the next user-facing question set so critique can shape what gets asked, not only what gets reviewed afterward.
9. If web grounding is needed, apply [references/web-research-playbook.md](references/web-research-playbook.md).
10. Build the internal question pool.
    - The internal pool may contain more questions than will be shown to the user.
    - Include idea expansion, risk surfacing, correction, reinforcement, and closure checks when relevant.
11. Apply [references/question-triage.md](references/question-triage.md).
    - Classify each internal question by `Scope Impact`, `Reversibility Cost`, and `Ambiguity / User-Intent Sensitivity`.
    - Map each question into one of:
      - `Strategic User Decision`
      - `Tactical User Decision`
      - `Agent Auto-Confirmed`
      - `Internal Review Only`
12. Apply route-aware `Decision Compression` and `Agent Pre-Resolution Layer` from [references/question-triage.md](references/question-triage.md).
13. Build only the remaining user-facing question cards using [references/idea-question-framework.md](references/idea-question-framework.md).
14. If the user has already adopted ideas, merge them into the working prompt using [references/prompt-reinforcement-playbook.md](references/prompt-reinforcement-playbook.md).
15. Run post-turn critique using [references/socratic-risk-loop.md](references/socratic-risk-loop.md).
16. Summarize the turn with [references/progress-tracking.md](references/progress-tracking.md).
17. Validate the response with [references/validation-checklist.md](references/validation-checklist.md) before finalizing the turn.
18. Continue until the user explicitly chooses to stop, finalize, or move on.

# Conditional Reference Loading

Load only the references needed for the current turn.

- Read [references/turn-routing.md](references/turn-routing.md) on every turn.
- Read [references/startup-decision-policy.md](references/startup-decision-policy.md) on the first turn or whenever startup decisions are missing.
- Read [references/question-triage.md](references/question-triage.md) on every turn that classifies questions or updates auto-confirm status.
- Read [references/idea-question-framework.md](references/idea-question-framework.md) on every turn that generates or revises question cards.
- Read [references/prompt-reinforcement-playbook.md](references/prompt-reinforcement-playbook.md) after the user adopts one or more ideas.
- Read [references/progress-tracking.md](references/progress-tracking.md) whenever a user-facing turn summary is needed.
- Read [references/sub-agent-runtime-contract.md](references/sub-agent-runtime-contract.md) when sub-agent permission, lower-audit fallback, or logical role mapping matters.
- Read [references/socratic-risk-loop.md](references/socratic-risk-loop.md) after every user turn.
- Read [references/web-research-playbook.md](references/web-research-playbook.md) when current examples, market patterns, standards, unfamiliar terms, or freshness materially affect idea quality.
- Read [references/example-scenarios.md](references/example-scenarios.md) during self-check or maintenance validation.
- Read [references/think-expander-design-rationale.md](references/think-expander-design-rationale.md) only for maintenance or package refinement.

# Rules

Apply these rules throughout the workflow.

## Positive Triggers

- The user wants better prompts, better task framing, or better execution directions before implementation.
- The user provides a short, vague, or plain request that would benefit from multiple idea paths.
- The user wants denser questions or stronger recommendation options while keeping the same overall goal.
- The user wants to improve an in-progress artifact, draft, or task result through structured idea expansion.
- The user request would benefit from surfacing hidden risks, weak assumptions, or missing constraints before execution.

## Negative Triggers

- The user explicitly wants strict literal execution with no expansion.
- The task is pure translation or pure summarization.
- The user already supplied a complete implementation spec and wants direct implementation.
- The request is open-ended brainstorming with no practical prompt or task handoff.

## Runtime Contract

- Keep the fixed user-facing sections:
  - `Original Interpretation`
  - `Preserved Core`
  - `Turn Status Summary`
  - `Decision Status`
  - `Adopted Ideas And Prompt Reinforcement`
  - `Risk And Conflict Review`
  - `Idea Question Cards`
  - `Open Question`
- Startup decisions must be explicit by the end of the first turn unless the user already provided them:
  - `Task Importance`
  - `Route`
  - `Sub-Agent`
- Route options must include:
  - `auto`
  - `light`
  - `standard`
  - `deep`
- `Task Importance` must be shown with an inline recommendation when not explicit.
- `Recommended Route` must be shown with an inline reason when route is not explicit.
- Every question card must include exactly four recommendation lanes: `Option A`, `Option B`, `Option C`, `Option D`.
- A question card may focus on idea expansion, risk surfacing, or corrective clarification, but it must still preserve traceability to the user's core intent.
- `Option A` is stable and safely in scope.
- `Option B` is challenging and still in scope.
- `Option C` is creative and goes beyond the current scope.
- `Option D` is highly creative regardless of scope.
- Every question card must end with a `Recommendation` line that names the best-fit option for that card.
- Any direction-shifting option must be labeled `Expansion Hypothesis`.
- Keep internal state at minimum:
  - `task_importance`
  - `route`
  - `research_mode`
  - `subagent_permission_state`
  - `turn_state`
  - `decision_buckets`
  - `consistency_streak_by_axis`
  - `adopted_ideas`
  - `reinforced_prompt_snapshot`
  - `risk_flags`
  - `open_questions`
  - `agent_stop_recommendation`
  - `user_stop_choice`

## Boundaries

- Do not silently replace the user's goal.
- Do not invent facts, stakeholders, or constraints as if they were supplied.
- Do not produce superficial rewrites as different options.
- Do not skip post-turn risk review.
- Do not let research results override user intent.
- Do not force pure ideation when a Socratic challenge, risk repair, or constraint clarification would improve the user's request more.
- Do not auto-confirm any `Strategic User Decision`.
- Do not use persistent preference memory beyond the active session/task.
- Keep `_internal/` docs-only.

## Fallback

Use the `think-clarifier` skill only when one of these is true:
- the preserved core cannot be identified,
- stated constraints directly conflict and safe idea expansion is blocked,
- there is not enough information to create even one minimal safe question card.

If fallback is needed:
- ask only the minimum clarification needed,
- return to `think-expander` immediately after the minimum safe threshold is restored,
- keep the fallback narrow enough that `think-expander` remains the primary workflow.

# Completion Check

Do not finalize a turn unless all of the following are true.

- The original intent is still preserved.
- The turn meaningfully improves prompt quality or decision quality.
- The output contains the fixed section structure.
- `Decision Status` is present on every user-facing turn.
- `Task Importance` and `Route` are explicit by the end of the first turn unless the user explicitly provided them.
- At least one idea question card is present unless the user explicitly asked to stop.
- At least one question card addresses a material risk, contradiction, or missing requirement when the Socratic review finds one.
- Every question card contains `Option A-D`.
- Every question card ends with a `Recommendation` line naming the best-fit option for that card.
- User-adopted ideas are reflected in the reinforced prompt when applicable.
- Risks, contradictions, and scope drift were reviewed for the current turn.
- `Agent Auto-Confirmed` items are rendered in one-line form only.
- Any unresolved risk is converted into a follow-up question on the next turn.
- The agent recommends stop only as a suggestion, not as a unilateral decision.
- The output ends with `Open Question` containing exactly three follow-up questions labeled `Open Q1`, `Open Q2`, and `Open Q3`.
