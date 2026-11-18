# Routing Policy

## Pre-Read Discovery

Code Reader applies whenever the agent reads code, including example code the user asks to analyze as code, regardless of language, task, or file length. Filename-only discovery, prose, and data alone do not trigger it. Before any search, apply the active project instructions and exclude forbidden paths and sensitive files. When a location is unknown, use a bounded filename or symbol-location search within the allowed scope. Use `rg --files` or `rg -l` for candidate paths, or a symbol search tool that returns only symbol names, paths, and locations; do not use `rg -n`, context flags, or an equivalent command that emits source bodies or secret values during discovery. A single match does not prove that behavior is self-contained, and no match does not prove that code is absent. Check relevant allowed manifests, hidden paths, or generated-source locations only when the question calls for them.

## Direct Read

Select `direct_read` after discovery when the question can be answered from a known, self-contained code unit. Also select it for a simple comparison of code units the user explicitly identified when no call tracing or runtime claim is needed. The main agent reads only the necessary ranges and creates one compact Context Bundle for the reading question. File length and the number of initially unknown filenames do not determine the route.

## Explorer Required

Select read-only exploration when the answer requires one or more of these:

- locating an implementation that remains unknown after bounded path-only discovery;
- tracing behavior, calls, references, includes, queries, or styles across files or layers;
- establishing a global or universal claim, including middleware, configuration, or feature-flag conditions;
- resolving dynamic loading or registration, generated code, runtime SQL or template composition, or actual rendered state;
- finding material tests, configuration, Git changes, or risks that cannot be verified from the identified local units.

A known filename alone does not make any of these questions suitable for `direct_read`. If a direct read reveals a material hidden dependency, promote the route to exploration and keep the evidence already collected.

## Dynamic Role Plan

The main agent first names the independent investigation goals that the user's question actually needs. Give each explorer one question, a starting file or symbol, allowed and excluded paths, required evidence fields, and read-only restrictions. Use one explorer when there is one goal or the next search depends on the first result. When two or more goals can proceed without waiting for one another and concurrency is available, dispatch them in parallel, normally using no more than three roles. Otherwise reuse an explorer or run the goals sequentially. Explorers return scoped evidence packets and unresolved gaps; the main agent waits for the assigned results, merges them, and directly verifies the cited source. If a direct read is promoted to exploration, record the final route and retain the earlier evidence in `findings`. Record `parallel_explorers` only when multiple explorers actually ran concurrently; sequential investigation is `explorer`. Do not let explorers delegate, edit files, run tests, or make state changes.

## Unavailable Explorer And Uncertainty

If an explorer cannot be used, record the actual route as `main_fallback`. The main agent conducts targeted inspection within the original question and allowed paths, applying the same Bundle and evidence rules. Record any material scope not checked. Do not substitute an incomplete search for proof of absence. If static source cannot settle a dynamic or rendered result, report `unknown` with the evidence gap and the next source or runtime condition that would resolve it.
