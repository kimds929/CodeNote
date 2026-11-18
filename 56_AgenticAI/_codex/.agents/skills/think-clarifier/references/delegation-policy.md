# Delegation Policy

Use this document whenever the skill must decide whether to ask the user, recommend a default, or decide a low-risk item directly.

## Goal

Reduce user burden without weakening requirement clarification.

The package should ask fewer burdensome questions, not fewer necessary confirmations.

## Decision Factors

Determine actual delegation with this combination:

- `route`
- `blocker class`
- `criticality`
- `inference safety`
- `permission state`
- `stage context`
- `user waiver`

`route` is a baseline only. It never overrides critical-confirmation rules.

## Allowed Buckets

- `User Decision Required`
  - the user must choose directly
- `User Confirmation Needed`
  - the agent may prefill a recommendation, but the user must confirm
- `Agent Recommended`
  - the agent proposes a default and keeps it visible; user confirmation may be deferred until needed
- `Agent Decided`
  - the agent decides a low-risk item and keeps it visible so the user can reopen it
- `Internal Review Only`
  - internal quality checks only

## Never Delegate Rules

Never allow `Agent Decided` when any of these apply:

- the item is critical
- the item can materially change user intent
- the item changes scope boundary or acceptance boundary
- a contradiction is present
- validation remains weak or non-observable
- the item touches policy, approval, or security edges

These items must remain in:

- `User Decision Required`, or
- `User Confirmation Needed`

## Startup Rendering Rules

- `Task Importance` may be recommended, but the user confirms it.
- `Stage 1 Route` must be asked with its own `Prefill + Confirm` card.
- `Stage 2 Provisional Route` must be asked with its own `Prefill + Confirm` card whenever Stage 2 may become active.
- If a permission blocker exists, handle permission before other non-contradiction startup cards.

## User-Facing Rendering Rules

- `User Decision Required`
  - show as a normal question card
  - no hidden default
- `User Confirmation Needed`
  - show as `Prefill + Confirm`
  - include one compact `Agent Recommended` line before the options
- `Agent Recommended`
  - show on the board under `Agent Recommended`
  - promote to a confirmation card only if it blocks closure, route progression, or validation quality
- `Agent Decided`
  - show on the board under `Agent Decided`
  - include a short reason
  - allow user override at any later turn
- `Internal Review Only`
  - do not show unless it becomes a blocker

## Route Baselines

These are delegation baselines. Critical-confirmation rules still override them.

### Stage 1

| Route | Delegation baseline |
| --- | --- |
| `light` | low-risk non-critical items may become `Agent Decided` |
| `standard` | most low-risk items become `Agent Recommended`; some medium-risk tactical items may become `Agent Decided` when inference safety is high |
| `deep` | prefer `User Confirmation Needed`; keep `Agent Decided` close to `Internal Review Only` |

### Stage 2

| Route | Delegation baseline |
| --- | --- |
| `light` | reuse obvious output defaults and simple preview/manual posture through `Agent Decided` or `Agent Recommended` |
| `standard` | keep structure-driving choices visible; allow medium-risk tactical defaults to be recommended or occasionally decided |
| `deep` | keep most output-shape choices in confirmation space; use `Agent Decided` only for clearly low-risk formatting or documentation hygiene |

## Slightly Stronger Profile

This package uses a profile slightly stronger than the current baseline:

- `light`
  - allow broader `Agent Decided` for low-risk non-critical items
- `standard`
  - allow some medium-risk tactical items to be `Agent Decided`
  - keep the default posture as `Prefill + Confirm`
- `deep`
  - keep most items in `Prefill + Confirm`
  - reserve `Agent Decided` for narrow low-risk hygiene or documentation detail

## Reopen Rules

Reopen a recommended or decided item when:

- the user corrects it
- a contradiction appears
- a new dependency changes it
- new research materially changes the context
- the item becomes critical because of a downstream decision

## Final Brief Rules

The final brief must summarize delegated content in stage-split form:

- `agent_recommended_stage1_summary`
- `agent_recommended_stage2_summary`
- `agent_decided_stage1_summary`
- `agent_decided_stage2_summary`
- `remaining_user_confirm_items`

Do not dump the full decision log into the final brief.
