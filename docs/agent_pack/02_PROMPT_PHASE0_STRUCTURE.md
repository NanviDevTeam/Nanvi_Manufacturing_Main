# PROMPT 1 for the coding agent: align the folder structure (report first, then apply)

You are working on the Nanvi Manufacturing AI project (Windows, VS Code, Python venv, no Conda, free/open-source only). The workspace has a wrapper folder "Nanvi_Manufacturing AI/" that contains (a) a STALE duplicate of the app (app/, data/, tests/, models/, samples/, docs/, README.md, Dockerfile, render.yaml, .env), (b) the real project `nanvi_drawing_to_3d/` (the git repo, branch `cleanup`), and (c) `nanvi_llm_orct (2)/` (an old standalone project, already integrated into nanvi_drawing_to_3d/app/assistant). Read docs/agent_pack/01_PROJECT_AUDIT.md and docs/agent_pack/PROPOSED_STRUCTURE.txt first. They are the specification.

HARD RULES
- Nothing is deleted. Anything removed from the repo is MOVED to `../_archive/<date>/` (outside the repo) with its relative path kept.
- Use `git mv` so history is kept. One logical change per commit.
- Do not touch customer data. data/raw/ and data/processed/ may be absent; tests that need them must skip, not fail.
- Do not print or copy any secret. Never read the wrapper `.env` values; only check that it exists and that no real key is tracked or copied.
- The repo is the folder with the .git directory. Do not rename it in this task.
- Do not change behaviour. This task changes locations, ignores, imports and docs only. Test results must be identical before and after.

STEP 0 (safety, before anything else)
1. `git status`: there are about 34 modified and 13 untracked files (including app/security.py, app/modules/drawing_to_3d/feasibility_service.py, tests/test_nanvi_feature_updates.py, feedback/). Review them, then commit the real work in sensible commits on a new branch `chore/align-structure` (do not commit .env, data/uploads, data/outputs, scratch*, feedback/ content with customer crops). Tag the commit before the first move as `pre-align`.
2. Make a full backup zip of the workspace OUTSIDE the repo, excluding .venv. Print its path and size.
3. Record the baseline: `pytest -m "not needs_socket" -q` (expected about 216 passed, 66 deselected) and `python run_regression.py` output. Save both to docs/align_baseline.txt.

STEP 1 (REPORT ONLY, then STOP and wait for my approval)
Produce docs/align_report.md with:
a. For wrapper vs repo: every file that exists only in the wrapper, only in the repo, or differs (counts and the list for app/, tests/, samples/, data/, docs/, root files). Say for each differing file which side is newer (mtime and git log) and whether the wrapper version contains anything missing in the repo. Expected: the wrapper is a stale copy; prove it, do not assume.
b. For `nanvi_llm_orct (2)`: which of its files are not present in app/assistant, and whether the repo imports anything from it.
c. Junk list: scratch/, scratch_*.png, tmp_check.png, scratch_nav_crop.png, __pycache__, .pytest_cache, 0-byte data/app.db and data/nanvi_drawing.db, SQLite -wal/-shm. For each: tracked or not, and where it should go.
d. IMPLEMENTATION_REPORT.md vs INSTALL_WINDOWS.md (same size, different md5): show the diff and say which is wrong.
e. Imports and paths that would break if the 4 root scripts (eval_completeness.py, eval_detection.py, run_regression.py, train_from_feedback.py) move to scripts/: list every reference (README, run.ps1, tests, docs, CI, other scripts).
f. Dockerfile / render.yaml / .dockerignore: confirm `COPY . .` does not pull in data/uploads, data/outputs, data/raw, data/processed, feedback, training/reports, models, scratch, .env, and that data/engineering_drawing_intelligence_reference_pack IS included. Explain how that pack reaches /app/data in production, given render.yaml mounts a persistent disk on /app/data (a mounted disk hides what the image has there). If nothing seeds the disk, say so and propose the smallest fix; do not apply it yet.
g. Secrets: confirm .env is not tracked, `git log --all -S"gsk_"` and -S"SUPABASE" find nothing, and that .env.example holds only placeholders. Remind me in the report to rotate the GROQ key that sat in the wrapper `.env`.
h. History: count customer-drawing files in git history (data/uploads, samples, feedback) and give the command to purge them later (git filter-repo), without running it.
i. The target tree from PROPOSED_STRUCTURE.txt and the exact list of moves needed to reach it.

STEP 2 (only after I say "approved")
Apply the moves in small commits, in this order: (1) .gitignore/.dockerignore fixes, (2) archive wrapper duplicates, nanvi_llm_orct, scratch and junk to ../_archive/, (3) move the 4 scripts to scripts/ with all references fixed (README, run.ps1, pytest.ini, tests, docs), (4) fix the duplicate docs, (5) add docs/agent_pack/ with the files from this pack, (6) add LEGACY.md describing app/modules/drawing_to_3d (autobuild.py presets, ocr.py KNOWN_DRAWING_SPECS) and add a setting LEGACY_PRESETS=off by default; when a legacy preset would be used, the UI must say "legacy preset, not derived from this drawing". Do not edit autobuild.py or ocr.py in this task; only gate their use where they are called.
After each commit run the relevant tests. At the end run the full suite and run_regression.py and compare with docs/align_baseline.txt: they must match. Start the app (`uvicorn app.main:app`) and call GET /api/health or the nearest health route; report the result.

FINAL REPORT
Final `tree -L 3` of the repo, the list of moves, the test comparison, the app start check, and anything you could not do. Do not push. STOP.
