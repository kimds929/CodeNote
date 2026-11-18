# Final Brief Shaping

## Goal

Delay output-density choice until the task is nearly closed, so startup burden stays low while the final brief still matches user preference.

## Output Density Preference

Ask this only near final brief confirmation, not during startup.

### Allowed Values

- `lean`
- `balanced`
- `rich`

### Recommended User-Facing Format

```md
Output Density Recommendation
- Recommended: `balanced` (why: closure quality matters, but over-detailed brief is not necessary yet)
```

### Meaning

| Level | Meaning |
| --- | --- |
| `lean` | core gaps, core decisions, minimal summary only |
| `balanced` | recommended default; include core items plus necessary supporting rationale |
| `rich` | include more detailed reasoning, checklist context, and summary depth |

## Timing Rule

Ask for `Output Density Preference` only when:

- critical Stage 1 and Stage 2 blockers are nearly closed,
- remaining gaps are close to execution-detail only,
- and the interview is approaching `stop_candidate` or final brief handoff.

## Final Brief Impact

`Output Density Preference` controls:

- how compressed the brief is,
- how much supporting rationale appears,
- how dense the checklist summaries are,
- and how many explanatory details are retained in the handoff output.
