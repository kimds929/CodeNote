# Validation Checklist

Use this checklist after drafting the skill package or after using the skill on a real request.

## Structure Check

- [ ] `SKILL.md` exists.
- [ ] Frontmatter uses only `name` and `description`.
- [ ] `references/delegation-policy.md` exists.
- [ ] `references/startup-decision-policy.md` reflects separate Stage 1 and Stage 2 route cards.
- [ ] `references/interview-routing.md` reflects stage-specific routes.
- [ ] `assets/templates/interview-brief-template.md` matches the output schema.

## Trigger And Identity Check

- [ ] The skill is still clearly for requirement clarification.
- [ ] The skill did not turn into ideation-only or implementation guidance.
- [ ] The package reduces user burden without weakening critical confirmation.

## Runtime Contract Check

- [ ] Startup captures `Task Importance`, `Stage 1 Route`, and `Stage 2 Provisional Route`.
- [ ] Startup route cards are separate.
- [ ] Startup route cards use `Prefill + Confirm`.
- [ ] Permission gates outrank other non-contradiction startup questions when required.
- [ ] `stage2_route_active` is confirmed when Stage 2 activates.
- [ ] `stage2_route_confirmation_state` is explicit.
- [ ] User-facing question cards keep `3` options.
- [ ] User-facing question cards include one compact `Agent Recommended` line.
- [ ] Every turn shows:
  - `User Confirmed`
  - `Agent Recommended`
  - `Agent Decided`
  - `Open Questions`

## Delegation Check

- [ ] Actual delegation is not route-only.
- [ ] The package uses `route + blocker class + criticality + inference safety + permission state + stage context + user waiver`.
- [ ] Critical or intent-changing items are never `Agent Decided`.
- [ ] `light` allows broader low-risk `Agent Decided`.
- [ ] `standard` allows some medium-risk tactical `Agent Decided` but defaults to `Prefill + Confirm`.
- [ ] `deep` keeps most items in confirmation space.
- [ ] `Agent Decided` items remain visible on the board until finalized or reopened.

## Stage 2 Burden Control Check

- [ ] Stage 2 route affects preview burden.
- [ ] Stage 2 route affects manual burden.
- [ ] First route confirmation, first manual seed, and first preview draft count as discovery only.
- [ ] Stage 2 cannot close on those first artifacts alone.

## Final Brief Check

- [ ] The final brief includes:
  - `stage1_route`
  - `stage2_route_provisional`
  - `stage2_route_active`
  - `stage2_route_confirmation_state`
  - `agent_recommended_stage1_summary`
  - `agent_recommended_stage2_summary`
  - `agent_decided_stage1_summary`
  - `agent_decided_stage2_summary`
  - `remaining_user_confirm_items`
- [ ] The final brief keeps decision summaries compact.
- [ ] The full board is not pasted into the brief.

## Scenario Checks

- [ ] `standard` without prior permission: permission-first still blocks ordinary questions.
- [ ] `standard` with granted permission: stage-specific trace remains auditable.
- [ ] `deep` with denied permission: required-role conflict prevents silent finalization.
- [ ] `Stage 1 light + Stage 2 deep`: Stage 1 stays efficient while Stage 2 stays strong.
- [ ] `Stage 2 provisional route = standard`, then `deep` on activation: reconfirm and permission re-evaluation are visible.
- [ ] Many `Agent Decided` items plus one critical blocker: stop remains blocked until critical confirmation happens.
