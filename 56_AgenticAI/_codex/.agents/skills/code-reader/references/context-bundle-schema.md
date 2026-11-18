# Context Bundle Schema

Create one internal Bundle per reading question. Aim to keep the merged Bundle within 3,000 tokens, but retain evidence and material unknowns needed to answer the original question even when this target is exceeded. Do not ask for approval solely because the Bundle needs more tokens. Prefer evidence in this order: reading question, code location, applicable cross-file relationships, tests, risks, and unresolved questions.

```json
{
  "reading_question": "user question summarized without changing intent",
  "repository_revision": "commit SHA or working-tree identifier",
  "route": "direct_read | explorer | parallel_explorers | main_fallback",
  "findings": [
    {
      "file": "src/path/to/file.ext",
      "code_unit": "function, SQL statement, CSS selector, HTML element, or cell",
      "lines": "42-89",
      "cell": null,
      "role": "why this source is relevant",
      "evidence": "short source excerpt or exact observation",
      "claim_type": "fact | inference",
      "confidence": "high | medium | low"
    }
  ],
  "call_flow": ["caller -> callee, reference -> target, or include -> template"],
  "tests": ["test path and relevant assertion or scenario"],
  "risks": ["behavioral or integration risk"],
  "unknowns": ["unresolved item and why it is unresolved"],
  "sanitized_context": ["optional approved setting or diff reference"],
  "next_reading_actions": ["source to inspect to answer the reading question"],
  "overall_confidence": "high | medium | low"
}
```

Every `finding` needs a file, location, evidence, claim type, and confidence. `lines` uses file line numbers for text files. For notebook code cells, set `cell` to the cell index or stable cell ID and use cell-local line numbers in `lines`. Set `code_unit` to a function, class, SQL statement, CSS selector, HTML element, template block, or other stable anchor when one exists; otherwise use `null`. Do not add an `unknown` merely because a code unit, call flow, or test does not apply. Use empty `call_flow` and `tests` arrays when they do not apply; reserve `unknowns` for relevant questions that evidence cannot resolve.

For user-provided code without a file, set `file` to `provided-input` and use line numbers local to the provided snippet.

The JSON template contains one blank finding to show its fields. Replace it with actual evidence or remove it before delivering a Bundle.

The explorer reports evidence and possible risks, not code patches or change recommendations. The main agent verifies cited sources and presents the reading result.

## Route Profiles

Keep the same JSON keys for every route. For `direct_read`, include the reading question, source identifier, cited findings, material unknowns, and overall confidence; leave inapplicable `call_flow`, `tests`, `risks`, `sanitized_context`, and `next_reading_actions` arrays empty. A simple comparison of explicitly named units may have multiple findings in one Bundle. For `explorer`, `parallel_explorers`, and `main_fallback` routes, fill relationship, test, risk, and next-action arrays only when they matter to the question. Never empty `unknowns` merely to meet the token target or to hide an unchecked material path. Keep this JSON internal unless the user or an evaluation request asks to inspect it.

`route` records the final investigation path. If `direct_read` reveals a dependency that promotes the work to exploration, record the explorer route actually used (or `main_fallback` if no explorer is available) and retain the initial direct-read evidence in `findings`.

Use `fact` for an observation directly supported by the cited source and `inference` for a conclusion drawn from observations. A bounded search result is a fact about that search scope, not proof that code is absent elsewhere. `high` confidence means the cited evidence directly settles the claim, `medium` means the static relationship is supported but conditional, and `low` means a relevant path is incompletely checked. `overall_confidence` rates the answer to the entire reading question, not merely the strongest individual finding; a material unknown that could change the main answer prevents `high` overall confidence. If an incomplete path could change the main answer, report it in `unknowns` instead of treating a low-confidence guess as the answer.

## Source Identifier

Keep the existing `repository_revision` string field. Use `git:<commit SHA>` only when cited files match a clean working tree at that commit. For a dirty Git tree, use `git:<commit SHA>+cited-sha256:<digest>`. If Git metadata or the command is unavailable, use `unversioned:cited-sha256:<digest>`. For code supplied only in the request, use `provided-input:sha256:<digest>`.

Compute `cited-sha256` separately for each Bundle from the files cited by that reading question only: sort their forward-slash normalized relative paths ordinally, calculate lowercase hexadecimal SHA-256 for each file's raw bytes, then hash the UTF-8 sequence of `path`, a NUL separator, the lowercase file hash, and a newline for each path. Use lowercase hexadecimal for the final digest as well. Keep sensitive source content out of the Bundle; a digest is an identifier, not evidence for a behavioral claim. Before presenting the result, re-check the commit/clean state or recompute the digest. If a cited file changed, re-read the affected evidence and update the Bundle.

Where Python is available, run [source_fingerprint.py](../scripts/source_fingerprint.py) from the skill root with the approved interpreter: `{python_interpreter} scripts/source_fingerprint.py --root {allowed-root} {cited-relative-paths}`. It computes `unversioned:cited-sha256:<digest>` without displaying source content. Run it once per Bundle and again before the final answer. For a dirty Git tree, use its digest with the `git:<commit SHA>+cited-sha256:<digest>` form. If the helper is unavailable, use an equivalent read-only calculation; do not substitute timestamps or file sizes for the content digest.
