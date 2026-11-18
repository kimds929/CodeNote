# Question Priority Engine

Use this document to rank blockers before choosing the next `1-3` user-facing questions.

## Purpose

- maximize information gain per turn
- prioritize critical confirmation over detail gathering
- reduce user burden by removing safely decidable items from the question queue

## Hard Overrides

Always apply these before numeric scoring:

1. `permission gate`
   - if a required runtime role is blocked by missing permission, ask this first
2. `contradiction resolution`
   - resolve conflicts before opening a new axis
3. `stage transition blocker`
   - if Stage 2 cannot safely activate or reconfirm, ask this before lower-value detail questions
4. `stage2 route confirm blocker`
   - if `stage2_route_active` is still pending while Stage 2 is active, ask this before ordinary Stage 2 detail questions
5. `critical confirmation blocker`
   - if a critical blocker needs confirmation, keep it ahead of creative or execution-detail questions
6. `safety or policy blocker`
   - if compliance, approval, or risk posture changes, move it ahead of equal-scoring detail questions
7. `startup decision gap`
   - if startup decisions are still unresolved, close them before lower-value clarification details

## Score Formula

Use this score for remaining user-facing blockers:

`priority_score = (uncertainty * impact * unlocking_power) + exploration_bonus`

Recommended scales:

- `uncertainty`
  - `1` = nearly closed
  - `5` = multiple plausible interpretations remain
- `impact`
  - `1` = execution detail only
  - `5` = changes route, stage gate, or acceptance
- `unlocking_power`
  - `1` = answers one narrow detail
  - `5` = closes or reshapes multiple blockers

`exploration_bonus = sqrt((2 * ln(1 + total_turns + total_questions_asked)) / (1 + asks_for_component))`

## Delegation Rule

Before building the next question set:

- remove `Agent Decided` items from the user-facing queue
- keep `Agent Recommended` visible on the board
- promote `Agent Recommended` to a confirmation card only when it blocks closure, route progression, or validation quality

## Tie-Break Rules

When scores are close, prefer:

1. blockers that close a critical component
2. blockers that close Stage 2 output structure
3. confirmation prompts that can safely close a component
4. blockers that reduce future user burden

## Output Rules

- Ask at most `3` questions per turn.
- Keep at least one confirmation prompt when the interview is close to closure.
- If a critical blocker is deferred, record the defer reason on the board.
- Re-score after every user turn, research finding, preview update, manual delta, or stage-route change.
