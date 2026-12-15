# Nanvi Manufacturing AI — Drawing to 3D CAD & Automated Inspection (BoC)

100% free & open-source offline Python 3.10+ application (FastAPI, PyMuPDF, OpenCV, RapidOCR/Paddle-ONNX, ReportLab, OpenPyXL, Three.js, SQLite). No paid API keys required; runs on CPU.

## Features

1. **Drawing to 3D CAD (`app/modules/drawing_to_3d/`):**
   - Upload PNG/JPG/WEBP/BMP/TIFF/PDF/DXF/DWG -> view/dimension extraction -> interactive review -> parametric CadQuery 3D model + STEP/STL/OBJ/GLB/DXF export -> Three.js viewport -> Multi-agent Engineering & Quotation PDF.
2. **Automated Bill of Characteristics (BoC) & Inspection Reports (`inspection/`):**
   - **Stage 1 (`inspection/parser.py`):** Pure-Python parser for dimensions (`2x`, `Ø`, `R`, `°`, chamfers, depths), symmetric/stacked/unilateral/limit/MAX/MIN tolerances, reference dims `(42.15)`, inch leading-zero decimals (`.250 ±.005`), 14 GD&T frames + modifiers, and general tolerances (decimal place & ISO 2768-f/m/c/v).
   - **Stage 2 (`inspection/ingest.py`, `layout.py`):** Hybrid PDF vector text layer extraction via PyMuPDF (zero OCR loss when embedded text exists) or 300 DPI OpenCV deskew/denoise + RapidOCR (`paddle_onnx`) fallback; generalized title-block metadata, notes, revision table, and view segmentation (excluding isometric views).
   - **Stage 3 (`inspection/detect.py`, `associate.py`, `validate.py`):** 10-class detector extending existing YOLO hooks (`models/drawing_yolo.pt` when installed) with rule-based/OpenCV fallback, Hough/contour leader-line balloon association (or deterministic `view -> top -> left` auto-numbering), datum-to-feature linking, 7-rule engineering validation, and PNG debug overlay.
   - **Stage 4 (`inspection/report.py`):** Two-sheet OpenPyXL `.xlsx` (`Inspection Report` with live `=Nominal-Tol-`, `=Nominal+Tol+`, and `=IF(Measured="","",IF(AND(...),"PASS","FAIL"))` formulas; `Notes & Summary` with live `COUNTIF` PASS/FAIL/Pending counts, title block data, notes, and full assumption log; optional LibreOffice recalculation check), Landscape A4 PDF with ballooned drawing overlay, and structured JSON.
   - **Stage 5 (`inspection/api.py`, `inspection/feedback.py`, `train_from_feedback.py`, Step 6 UI):** Side-by-side uploaded drawing & editable BoC table inside Nanvi UI (`6. Reports & Export`) highlighting low-confidence/flagged rows in yellow, inline edit/add/delete with instant Excel/PDF/JSON regeneration, YOLO crop/label capture under `/feedback/`, and fine-tuning CLI `train_from_feedback.py`.
   - **Stage 6 (`inspection/views.py`):** Projection-aware (`first_angle`/`third_angle`) view classification (`front`, `top`, `side`, `section`, `detail`, `isometric`), cutting-plane & detail-circle linking, calibrated pixel-to-real scale conversion (never assumes 1:1), `TURNED` vs `PRISMATIC` classification, and `views.json` export.
   - **Stage 7 (`inspection/features.py`, `inspection/build3d.py`):** Section-aware nominal feature list extraction (outer cylinder, through holes, counterbores, chamfers, base block, holes, slots, and pulley groove patterns) and unified CadQuery 3D builder (half-profile revolve for TURNED parts, extrude/cut for PRISMATIC parts, chamfers/fillets last, `build_warnings` on missing items, STEP + STL export). Explicit numeric dimensions survive mistaken isometric-view classification; unballooned PDF diameter callouts can be recovered from symbol-marked text, with an explicit review warning. For pulleys, targeted end-view OCR can recover a missed outer diameter and explicit section width; groove depth remains flagged for review when not dimensioned. Uncalibrated pixel geometry is never assigned an invented physical scale: incomplete envelopes stay reviewable but block solid generation until dimensions or a calibrated view scale are available.
   - Registered turned-part CAD templates are editable in `inspection/model_patterns.json`. `bindings` map extracted feature types/fields or filtered drawing dimensions into template parameters; derived parameters can sum other parameters, and `distinct_from` prevents a single drawing feature from being reused for two distinct shaft diameters. Update templates with `params` and `code`, and use `feature_overrides` to keep the exposed feature list aligned with the generated shape. `axial_axis` accepts `x` or `z`, and `auto_match_terms`/`keywords` control matching; explicit alphanumeric pattern identifiers can also match the source filename. Unmapped fields and fields supported only by low-confidence estimates retain template values and are reported for review; a failed template build does not silently substitute unrelated geometry.
   - **Stage 8 (`inspection/validate3d.py`, Step 5 UI):** Automated bounding-box envelope match, volume × material density weight cross-check (>10% mismatch flag), 3D-to-2D re-projection overlay with match score, GLB export into Three.js viewer (rotate/zoom/wireframe/section cut), interactive feature editing + rebuild, and `/feedback/` logging.

---

## Windows Setup & Run Steps (PowerShell)

### 1. Create Virtual Environment & Install Dependencies
```powershell
cd "c:\Users\Muthu\Desktop\Nanvi_Project\Nanvi_Manufacturing AI\nanvi_drawing_to_3d"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> **Note:** On Windows, invoke `.\.venv\Scripts\python.exe -m pip ...` (and `.\.venv\Scripts\python.exe -m pytest ...`) directly so packages install cleanly inside `.venv`.

### 2. Start the Web Application
Option A — helper script:
```powershell
.\run.ps1
```
Option B — direct Uvicorn command:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **http://127.0.0.1:8000** in your browser.
1. Upload a drawing on **Step 1 (`Upload Drawing`)**.
2. Open **Step 6 (`Reports & Export`)** to view the uploaded drawing + balloon overlay side-by-side beside the editable Inspection Characteristics table.
3. Low-confidence or validation-flagged rows are highlighted in **yellow**. Edit any cell, add/delete rows, and click **Save Edits & Regenerate Excel / PDF** to download updated `.xlsx`, `.pdf`, or `.json` files and record YOLO training crops/labels under `/feedback/`.

### 3. Run Automated Tests (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_parser.py tests/test_ingest_layout.py tests/test_stage3_detect_associate_validate.py tests/test_stage4_report.py tests/test_stage5_ui_feedback.py tests/test_stage6_views.py tests/test_stage7_features_build3d.py tests/test_stage8_validate3d.py -v -s
```

### 4. Run End-to-End Validation on a Drawing Folder
```powershell
.\.venv\Scripts\python.exe run_regression.py --samples-dir "New folder\data" --output-dir "data\outputs\drawing_dataset_audit" --recursive
```
Exact duplicate files are skipped by default. The output folder contains generated STEP/STL files, balloon-overlay images, and `dataset_report.json` with per-drawing extraction, numbering, completeness, build, bounding-box and weight validation messages. Completeness and model checks are diagnostic heuristics, not proof of drawing fidelity; balloon recall is not reported unless verified balloon annotations are available.

### 5. Fine-Tune YOLO From Saved User Corrections (`/feedback/`)
Validate the collected YOLO dataset first:
```powershell
.\.venv\Scripts\python.exe train_from_feedback.py --feedback feedback --dry-run
```
Execute fine-tuning (requires optional `ultralytics` + PyTorch installed on a training workstation):
```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics
.\.venv\Scripts\python.exe train_from_feedback.py --feedback feedback --epochs 25 --output models/drawing_yolo.pt
```

---

## Optional Tools & Honest Environment Notes
- **OCR:** `rapidocr-onnxruntime` (PP-OCR ONNX models on CPU) runs offline out of the box. PyMuPDF vector extraction runs automatically without OCR on vector PDFs with embedded text layers.
- **LibreOffice Recalculation:** If `soffice` (`LibreOffice`) is installed on Windows, `export_excel` automatically executes headless recalculation (`soffice --headless --convert-to xlsx`) and checks for Excel formula errors; if unavailable, formulas are verified structurally via `openpyxl` syntax audit and noted honestly in `Notes & Summary`.
- **YOLO Weights:** No `.pt` weight file is bundled in the repository by default. `inspection/detect.py` reuses `models/drawing_yolo.pt` if supplied and otherwise falls back cleanly to rule-based + OpenCV detection.
- **Local API keys:** Use `.env.example` as a template and add `GEMINI_API_KEY` to your existing local `.env` for the standalone drawing app; do not overwrite an existing `.env`. Never paste API keys into source files or commit `.env`; `.env` is ignored by Git.
- **LangSmith Tracing (optional):** In that local `.env`, set `LANGSMITH_TRACING=true` and provide `LANGSMITH_API_KEY`. Traces record sanitized argument shapes and safe status metadata, not drawing images, prompts, extracted text, or generated CAD code.

---

## Project Layout
```
app/
  main.py                  FastAPI app entry point + static UI + routers
  db.py                    SQLite / SQLAlchemy models
  static/                  index.html, app.css, app.js, nanvi_logo.png, vendor/
  modules/drawing_to_3d/   CAD reconstruction pipeline & legacy API
inspection/
  parser.py                Stage 1: dimension, GD&T & general tolerance parser
  ingest.py                Stage 2: PyMuPDF text layer + 300 DPI OpenCV + OCR
  layout.py                Stage 2: title block, notes, revision table & view segmentation
  detect.py                Stage 3: 10-class YOLO wrapper + rule/OpenCV fallback
  associate.py             Stage 3: Hough/contour leader linking, auto-numbering & datum links
  validate.py              Stage 3: 7 validation rules & debug overlay renderer
  report.py                Stage 4: OpenPyXL Excel (formulas), ReportLab PDF & JSON export
  feedback.py              Stage 5: YOLO crop + .txt label persistence under /feedback/
  api.py                   Stage 5: /api/inspection/... FastAPI endpoints
train_from_feedback.py     Stage 5: YOLO fine-tuning CLI reading /feedback/
samples/                   Sample engineering drawings & generator script
tests/                     Pytest suites for Stages 1-5
```

## API Endpoints
- **Drawing-to-3D:** `POST /api/d3/upload` · `GET /api/d3/projects` · `GET /api/d3/projects/{id}` · `PUT|POST /api/d3/projects/{id}/dimensions` · `POST /api/d3/projects/{id}/generate` · `GET /api/d3/projects/{id}/download/{step|stl|obj|glb|dxf}` · `DELETE /api/d3/projects/{id}`
- **Inspection BoC & Feedback:** `GET /api/inspection/projects/{id}` · `PUT /api/inspection/projects/{id}/report` · `GET /api/inspection/projects/{id}/download/{xlsx|pdf|json|overlay|original}` · `GET /api/inspection/feedback`
