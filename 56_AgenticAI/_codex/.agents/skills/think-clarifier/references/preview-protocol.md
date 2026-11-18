# Preview Protocol

Use this document whenever Stage 2 needs a user-visible intermediate artifact.

## Purpose

- make the current output shape inspectable before finalization
- reduce mismatch between the user's mental model and the drafted result
- keep preview burden proportional to the active Stage 2 route

## Preview Requirement

Create or keep a preview when any of these apply:

- the artifact is visual or interactive
- placement, hierarchy, or behavior still needs confirmation
- the user explicitly asks to inspect the intermediate result
- the active Stage 2 route requires stronger output-shape validation

## Route-Aware Preview Rules

### Stage 2 `light`

- preview is optional
- use it when a quick artifact makes disagreement easier to catch

### Stage 2 `standard`

- preview is recommended when layout, hierarchy, or behavior still materially affects quality

### Stage 2 `deep`

- preview is strongly required whenever the output is visual, interactive, or structurally rich

## Preview States

- `draft`
- `user_confirmed`
- `revise_requested`
- `waived`

## Preview Rules

- surface preview path and state on the board and in the final brief
- a preview strengthens closure evidence but does not prove closure by itself
- if preview confirmation is still material, do not close Stage 2 while the preview remains only `draft`
- the first preview proposal or first preview draft counts as discovery evidence only
