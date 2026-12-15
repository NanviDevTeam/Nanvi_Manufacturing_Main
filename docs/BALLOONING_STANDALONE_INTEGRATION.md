# Ballooning Standalone Integration Assessment

Date: 2026-12-12

## Integration status

The existing application already provides an integrated drawing inspection and ballooning workflow. `app/main.py` registers `inspection.api.router`; the router exposes upload, project review, settings, report editing and download endpoints under `/api/inspection`. The frontend calls those endpoints from its Reports & Export review flow. The active implementation is the project-root `inspection/` package.

`Ballooning_Standalone/` is a self-contained extraction with its own CLI and a copy of the inspection engine. It is not the code imported by the application. All 12 corresponding engine files checked (`api.py`, `associate.py`, `build3d.py`, `detect.py`, `features.py`, `feedback.py`, `ingest.py`, `layout.py`, `parser.py`, `report.py`, `validate.py`, and `views.py`) differ from the active project files. Its README describes the copied API as dependent on host-owned database and service modules, while its CLI deliberately runs the extracted stages directly.

Connecting the extracted copy as another live engine, or replacing the current engine with it, would create a second implementation with distinct behavior and risk balloon numbering, detections, and downstream feature/model results. No such runtime switch was made. The existing API/UI remains the integration path; the standalone CLI remains available for isolated use and comparison. The original `Ballooning_Standalone/README.md` and extracted source were left unchanged.

## Architecture and data flow

The current application handles uploaded drawings through its existing project flow. The inspection API and UI use the root `inspection/` package for ingestion, layout, detection, association/numbering, validation, overlays and report artifacts. The extracted CLI in `Ballooning_Standalone/run_ballooning.py` runs its own equivalent stage sequence and writes JSON, XLSX, PDF and overlay outputs into a separate output directory. The standalone run does not overwrite the uploaded source drawing.

The standalone pipeline's copied compatibility `app/` modules support imports expected by the extraction. They are not imported into the host `app` namespace by `app/main.py`; the application imports its existing root `inspection.api` router.

## Models and accuracy constraints

Neither `models/` nor `Ballooning_Standalone/models/` contains trained weights; each has only a README note. Thus neither learned-model loading nor learned prediction parity can be established. The recorded standalone smoke run uses its rule/OpenCV fallback. Its included example ground-truth JSON is a schema fixture, not annotations for the smoke drawing.

The extraction's `config/preprocessing.json` and `config/class_mapping.json` are descriptive snapshots. Its README states that the copied engine uses constants in its Python source and does not load these JSON files. Do not treat edits to those JSON files as changes to inference behavior.

## Dependencies

The root and standalone requirements overlap substantially. The standalone list additionally declares `paddleocr`, `easyocr`, and `ultralytics`, and lists packages already present in the root list without pinned versions. The existing `.venv` has `easyocr 1.7.2` and `rapidocr-onnxruntime 1.4.4`; `paddleocr` and `ultralytics` are not installed. No packages were installed, upgraded, or downgraded for this assessment. There is no demonstrated package-version conflict from the requirements files alone, but installing the extra OCR or YOLO packages could alter the selected OCR/model backend and should be evaluated in an isolated environment first. Tesseract and ODA File Converter are external optional executables described in the standalone README.

## Validation evidence and limits

The extraction's `tests/VALIDATION_REPORT.md` records a CLI smoke run on `examples/demo_block_inches.webp`, import checks, and exact JSON equality between the copied and source stages for that one drawing. It reports 13 detected items, zero printed balloons, and rule/OpenCV fallback. It explicitly does not validate learned weights, ground-truth accuracy, scanned-PDF parity, multi-page processing, DXF/DWG conversion, or CAD generation.

I ran the existing drawing-inspection regression suites in the project `.venv`:

```text
pytest tests/test_ingest_layout.py tests/test_stage3_detect_associate_validate.py \
       tests/test_stage4_report.py tests/test_stage5_ui_feedback.py \
       tests/test_stage6_views.py tests/test_stage7_features_build3d.py \
       tests/test_stage8_validate3d.py -q
113 passed, 4 failed, 3 warnings (590.55 s)
```

Failures observed:

1. `test_synthetic_ambiguous_drawing_expects_unknown`: classified the synthetic triangle as `PRISMATIC`, expected `UNKNOWN`.
2. `test_pulley_recovers_missed_end_view_od_and_section_length`: expected the recovered outer cylinder feature to include `estimated=True`; the key was absent.
3. Dataset case `20.I8389_MM_sleeve(1).pdf`: a model parameter source came from a registered template when the test expects drawing evidence.
4. Dataset case `17. LK90 PULLEY(1).pdf`: extracted outer diameter was 74.0, expected 80.0.

These are current-workspace baseline results, not before/after regressions caused by this assessment; no implementation files or model configurations were changed. The run also emitted three duplicate FastAPI operation-ID warnings and a blocked Gemini network-call warning in a dataset test. The failing expectations should be investigated separately before claiming a clean regression baseline.

## Run instructions

Run the integrated app using the existing setup (`.\\run.ps1` or the Uvicorn command in the root README). Upload a drawing and open Reports & Export to review its inspection/balloon results. Existing API endpoints are listed in `inspection/api.py`.

To run the isolated extracted CLI from the project root:

```powershell
.\.venv\Scripts\python.exe Ballooning_Standalone\run_ballooning.py `
  Ballooning_Standalone\examples\demo_block_inches.webp `
  --output $env:TEMP\nanvi-ballooning-smoke
```

CLI options include `--model`, `--numbering-order`, `--unballooned`, `--force-ocr`, and `--max-pages`. A trained local YOLO checkpoint and compatible `ultralytics` installation are required to validate learned-model inference; neither is currently available in this workspace.

## Change record

No existing runtime files, frontend files, model weights, dependency manifests, or standalone source files were modified. This assessment document is the only addition. There is therefore no before/after model comparison to report; the existing standalone parity report covers a single fallback-mode sample only.
