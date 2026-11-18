# Streamlit Customer History Design Elements

## Status

- Task manual key: `streamlit_customer_history_design`
- State: frontend preview confirmed; backend audit active
- Output archetype: implementation-ready Streamlit app design document
- Route: Stage 2 deep (revised with user confirmation)
- Scope: document the migration of `☆ customer_history.ipynb`; do not implement the app in this interview.

## Confirmed elements

- Current notebook behavior and evidence: five search modes, front/back surfaces, twelve defect groups, data and ranking parity.
- Read-only file flow: Oracle lookup where needed; the notebook-compatible Docker client's `read_csv`/`read_json` for mapping and customer files; in-memory filtering and feature calculation; no Docker file writes or remote execution. Initial authentication may POST to JupyterHub and warm up the user server.
- Docker API username/password are supplied by a server-managed file or startup script. The app trusts the current Docker-provided CSV and does not check source version, refresh cadence, or atomic publication.
- Coil search uses the notebook's default 550-day lookback based on the current execution environment's date. The app has no date controls; its operating timezone must be checked against the notebook environment. Oracle SQL must use bound parameters in a new repository, because the existing helper interpolates SQL text.
- Each search keeps an immutable source snapshot and a source-row ordinal through filtering, group sorting, weighted permutation, and table selection.
- Portable service settings: inject the virtualenv Python path and .env file path per server account; keep both out of app source.
- Retrieval modes: notebook-identical deterministic ranking by default; the revised reference uses `정렬` and `큰결함 섞기` buttons for deterministic ordering and rank-weighted permutation without replacement of every row in the selected surface and defect code.
- Row selection: show the full defect table without a result-count limit; clicking the coil number or defect ID sends that row and the full unpermuted `df_target` to defect rendering.
- Coil context: match `MIDT_CLT_DT` and `ColdCoil_MTL_NO` in the full group to show the selected coil's performance and defect distribution.
- App structure: search inputs, resolved customer and grade, history results, defect groups, image detail.
- Module responsibilities: input validation, customer/grade resolution, read-only repository, history transformation, ranking, image access and rendering, Streamlit presentation.
- Operations: internal server with Oracle and JupyterHub access, shared internal audience without app login, server-managed credentials, deployment prerequisites, and error handling.
- Acceptance: compare the five search paths and front/back defect ordering against the notebook using equivalent data snapshots.
- The coil map uses the complete unpermuted frame for the active surface and defect code, then matches the selected coil number and production timestamp. Its broader row coverage than the notebook image limit is intentional.

## Confirmed layout

- Use the supplied `frontend_candidate_원본.png` as the layout reference. Show all five search inputs in one row and keep a compact explicit search-mode selector; highlight the required inputs.
- Show front/back and defect-code tabs; fetch and render only the image of the row clicked in the active code.
- Use the revised reference's two ordering buttons. Repeated `큰결함 섞기` clicks create a fresh weighted permutation while `정렬` restores deterministic ordering.
- Place the full defect table, a vertical same-coil defect map, and the large selected defect image side by side. Put concise identification and grade/code text above the image and structured location/feature values below it.
- Add independent Coil-Map and Roi-Box toggles, both on by default. Hiding Coil-Map gives its column to the image and scales the image up; hiding Roi-Box removes only the red rectangle. Preserve the selected defect and reuse the already loaded source image across view toggles.
- Show coil/defect identifiers, group/score, location, and size by default; put remaining attributes behind expansion.

## Behavior hypotheses to confirm

- Show resolved customer, grade, record count, and data timestamp before images.
- Render empty, missing-image, stale-data, and service-error states without replacing the entire page.
- Reset prior result selections on a new search and allow per-image retry after partial failure.

## Optional elements

- Result export: omit unless the user explicitly requests it.
- Saved searches: omit unless the user explicitly requests them.

## Questions to confirm

- Confirm the rank-weight strength. The candidate pool and no-replacement full permutation are confirmed; the implementation recommendation is to retain the permutation per search snapshot/surface/code until explicit reshuffling.
- Confirm whether a fixed server-side sampling strength is enough or users need an adjustable control.
- Which data/security owner approves the confirmed no-login, all-customer access scope? This is a pre-deployment gate.

## Implementation checks

- Confirm actual file paths and required columns through notebook-compatible read calls. Empty file, HTTP/auth failure, CSV parse failure, and missing required columns must not be treated as a successful zero-result search. Live remote files were not probed in the static audit.

## Change log

- Seeded from the confirmed Stage 1 scope and the inspected notebook code.
- Refreshed after user confirmation: retained the five-mode form and summary-first group navigation; changed the detail layout from side-by-side map/ROI to prominent ROI with expandable map; removed all-images-at-once as a default.
- Refreshed after user confirmation: default/expanded defect attributes are settled; final document density is balanced; preview revision was requested and the exact screen change is pending.
- Refreshed after new requirements: added portable virtualenv/.env configuration, weighted sampling without replacement, defect-code tabs, and repeated HTML preview review.
- Revised interactive preview: docs/visuals/frontend_candidate.html with synthetic values and docs/visuals/frontend_candidate.png as its screenshot. It shows a full defect table, row selection, same-coil context, and probabilistic ordering.
- Revised from the supplied original screenshot: moved the map between table and image, kept all five inputs visible, and replaced Matplotlib title/xlabel text with separate app-owned UI elements. The updated PNG is docs/visuals/frontend_candidate.png.
- Revised after the original screenshot changed: replaced the probabilistic checkbox and separate reshuffle control with `정렬` and `큰결함 섞기` buttons, preserving the full non-repeating weighted permutation behavior.
- Revised after the reference changed again: added independent Coil-Map and Roi-Box toggles and captured on/map-off/ROI-off PNGs. The existing `show_defect` forces `roi_box=True`, so the app-owned renderer must keep the source image and ROI overlay separate.
- User confirmed the frontend candidate and requested an additional backend gap audit before planning handoff.
- Backend audit retained the confirmed frontend and group-specific sort rules, and added the 550-day coil lookback, bound Oracle query, immutable source-row identity, CSV publication/snapshot contract, and a non-spawning read-path gate. The revised preview remains user-confirmed; no visual change was requested.
- User revised the backend source contract: retained notebook-compatible `docker.read_csv`, moved Docker API credentials to a server-managed file/script, and removed version, refresh, atomic-publication, and alternate-endpoint gates. File read error and required-column handling remain implementation checks.
