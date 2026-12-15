# Project audit (from the zip "Nanvi_Manufacturing_AI (3)", raw data folder already removed)

Evidence level: [V] = I checked it in the zip, [R] = reproduced by running code, [I] = inference, not verified.

## A. Folder structure problems
1. [V] The zip has a wrapper folder "Nanvi_Manufacturing AI/" that contains a COMPLETE second copy of the project next to the real one:
   - wrapper: app/ data/ tests/ models/ samples/ docs/ README.md Dockerfile render.yaml docker-compose.yml requirements.txt .env
   - real project (the git repo, branch `cleanup`): nanvi_drawing_to_3d/ with its own app/ data/ tests/ models/ samples/ docs/ ...
   - Comparing wrapper app/ with nanvi_drawing_to_3d/app/: 0 files only in the wrapper, 8 only in the real one (assistant/, cad_worker.py, ...), 58 files differ. So the wrapper copy is STALE (an older snapshot). Edits made there are lost or confusing.
2. [V] "nanvi_llm_orct (2)/nanvi_llm_orct/" is the old standalone LLM-orchestrator project (backend/, frontend/). INTEGRATION_ARCHITECTURE.md says it was already integrated into app/assistant. Only quotation.py and assistant/reference.py mention it. It should not live next to the repo.
3. [V] The real repo has 34 modified and 13 untracked files NOT committed (including app/security.py, app/modules/drawing_to_3d/feasibility_service.py, tests/test_nanvi_feature_updates.py, feedback/). Anything not committed is one disk problem away from being lost. Commit or back up FIRST.
4. [V] Junk in the project root: scratch/ (6 MB), scratch_*.png (8 files), tmp_check.png, scratch_nav_crop.png, __pycache__/, .pytest_cache/, 0-byte data/app.db and data/nanvi_drawing.db, SQLite -wal/-shm files.
5. [V] IMPLEMENTATION_REPORT.md and INSTALL_WINDOWS.md in the real repo have the same size (2185 bytes) but different md5: probably one was copied over the other by mistake.
6. [V] 4 scripts sit in the repo root (eval_completeness.py, eval_detection.py, run_regression.py, train_from_feedback.py). They belong in scripts/.
7. [V] Runtime data is large: data/uploads 177 MB, data/outputs 177 MB (generated files), training/reports 35 MB (overlays of customer drawings). All must stay git-ignored and out of any zip you share.
8. [V] No model weights (.pt/.onnx) are present; detection runs on the rule-based fallback unless the Hugging Face service is configured.

## B. Secret
9. [V] The wrapper folder contains a `.env` with GROQ_API_KEY filled in (56 characters). It is inside the zip you uploaded here. Treat that key as exposed: rotate it at the provider and keep keys only in the local .env, never in a zip, chat, or git. The key was NOT found in the git history of the real repo (search for "gsk_"), and `.env` is not tracked there [V].

## C. Customer data hygiene
10. [V] The git history of the real repo earlier tracked data/uploads (191 generated files; untracked in commit 75c22de but still in history). The repo is private, so this is fine today, but purge history before the repo is shared or made public.
11. [V] samples/ contains drawings whose title blocks show company names (for example 6210287.png, test_6313603_render.png). Decide with your team whether they are allowed in a repo.

## D. The degree symbol bug (reproduced) [R]
Cause: the Gates CAD drawings store special symbols in a symbol font as control-character groups in the PDF text layer, for example `\x01n\x02`, `\x01$\x02`, `\x01#\x02`. In the PDF you uploaded earlier (TATA ACE spacer) the text layer has no "°" at all, but has "$" and `\x01...\x02` groups. The production parser (inspection/parser.py) has no handler for them. Only tools/build_ground_truth.py (test side) strips `\x01\x02`. I ran the real parser on raw strings:

| raw text from the PDF | what the parser returns | correct |
|---|---|---|
| `2x 45\x01$\x02 / 0.5` | linear 45 mm | chamfer, qty 2, 0.5 x 45 deg |
| `2x 45$` | linear 45 mm | chamfer |
| `\x01n\x0225±0.2` | None (callout lost) | diameter 25 +-0.2 |
| `\x01n\x0235.1+0.3/0` | None (callout lost) | diameter 35.1 +0.3/0 |
| `30\x01$\x021\x01$\x02` | linear 30 mm | angle 30 deg +-1 deg |
| `56\x01$\x02 \x01#\x021\x01$\x02` | linear 56 mm, tolerance lost | angle 56 deg +-1 deg |
| `15\x01$\x022.5\x01$\x02` | linear 15 mm | angle 15 deg +-2.5 deg |
| `2x 45° / 0.5` (clean) | chamfer 0.5 x 45 deg (correct) | ok |

So the parser is fine when the symbol is a real "°", but the symbol never arrives in the text layer path. Today the app recovers some of them only through raster image heuristics (for example the HYUNDAI sleeve), which is why results differ between drawings and between the text-layer path and the image path. Also, in the TATA ACE PDF the span for "2x 45" carries no degree character, so for some callouts the degree is probably not in the text at all (the page has 449 tiny shapes, some of them degree circles, others arrowheads: the agent must check).
Second effect: on the image/OCR path the degree sign is read as 0 or 9 ("30°±1°" -> "300+19", "2x15°±1°" -> "2x150+10", seen in the ground-truth disagreement list).
Verified-by-me boundaries: [I] the mapping n->diameter, $->degree, #->plus/minus is consistent over the drawings I saw (TATA ACE, pulley hub, spacer, sleeve ground-truth entries). Other codes may exist; the agent must enumerate them from the private data.

## E. Why the 3D model is wrong [V from code, not run]
Current UI builds 3D only from the inspection pipeline (app.js calls POST /api/inspection/projects/{id}/build3d; legacy autobuild is not used for the result). In inspection/:
1. build3d.py applies chamfers as symmetric `.chamfer(size)`. `chamfer_angle` is stored by features.py but never used, so "C1.2 x 15 deg" becomes a 45 degree chamfer.
2. features.py collects `angle_dim` but nothing uses it. There is no feature for taper/cone, V-groove (pulleys: most of your training drawings), thread, keyway, cross hole, flats. A pulley therefore builds as a plain tube.
3. Turned parts are built from the number list (OD, bore, length, counterbore), not from the section-view outline, so any step or groove the numbers do not name is missing.
4. If the degree never reaches the parser (section D), angles cannot reach the builder either. Fix D first.
5. The legacy builder app/modules/drawing_to_3d/revolve.py has working taper/half-angle logic (profile based). Mine it for ideas; do not route to it silently.
6. Legacy autobuild.py and ocr.py contain part-number-specific presets (KNOWN_DRAWING_SPECS, 16+ fingerprint rules). Keep them labelled "legacy preset" and off by default so a result is never presented as derived from the drawing when it is not.

## F. Not verified
The app was not started, tests were not run, no private drawings were opened (data/raw was removed). Numbers quoted by the agent in earlier reports (recall, precision) were not re-measured by me.
