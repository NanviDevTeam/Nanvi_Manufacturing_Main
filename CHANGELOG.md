# Changelog

All notable changes to the Nanvi Manufacturing AI Drawing-to-3D & Automated Inspection BoC system.

## [2.2.0] - Views, 3D Reconstruction & Automated 3D Validation (Stages 6-8)

### Stage 8 - 3D Validation, Re-Projection Overlay & Interactive Preview
- Added `inspection/validate3d.py`: bounding-box vs drawing dimension check, material density table (`SAE 1018/1020`, `7075`, `6061`, stainless, brass, plastics) × volume weight comparison (>10% mismatch flag), orthographic/cross-section 3D-to-2D re-projection overlay & similarity match score, `needs_review` verdict, and `trimesh` GLB export.
- Extended `inspection/api.py` (`POST /api/inspection/projects/{pid}/build3d`, `PUT /api/inspection/projects/{pid}/features`, STEP/STL/GLB/re-projection downloads) and Step 5 UI (`5. 3D Model & Data`) with Three.js section cut plane + slider, editable feature table beside the model, validation checks, re-projection preview, STEP/STL/Excel/PDF download buttons, and `/feedback/` logging on feature corrections.
- Added `tests/test_stage8_validate3d.py`.

### Stage 7 - Feature Extraction & Generic CadQuery Builder
- Added `inspection/features.py` extracting ordered nominal features (`outer_cylinder`, `through_hole`, `counterbore`, `chamfer`, `fillet`, `base_block`, `hole`, `slot`, `pocket`, `step`) prioritizing section views and quantity multipliers (`2x`, `4x`) with full view/dimension provenance.
- Added `inspection/build3d.py` using CadQuery (trimesh fallback) with XZ half-profile 360° revolve for `TURNED` parts and box extrude + boolean cuts for `PRISMATIC` parts, chamfers/fillets last, uniform title-block unit conversion, honest `build_warnings`, and STEP + STL export.
- Added `tests/test_stage7_features_build3d.py`.

### Stage 6 - View Classification, Scale Calibration, Linking & TURNED/PRISMATIC
- Added `inspection/views.py` classifying `front`/`top`/`side`/`section`/`detail`/`isometric` views using titles, cutting-plane letters (`A-A`), detail callouts (`DETAIL B`), and `first_angle`/`third_angle` projection conventions.
- Parsed view scales (`SCALE 2:1`, `1:2`, `SCALE 2.000`) and calibrated `px_per_unit` per view from geometry vs dimensions without ever assuming 1:1.
- Implemented `TURNED` vs `PRISMATIC` part classifier combining concentric circle analysis (contours + `HoughCircles`), axial mirror symmetry, rectangular bolt-hole face signals, and characteristic sets; exports `views.json`.
- Added `tests/test_stage6_views.py` validating spacer and mounting-block drawings in `/samples/`.

## [2.1.0] - Inspection Report Pipeline (Stages 1-5)

### Stage 5 - Interactive Review UI, Feedback Loop & Documentation
- Added split-pane **Inspection Report Review & BoC** workspace inside Screen 6 (`6. Reports & Export`) in `app/static/index.html`, `app/static/app.css`, and `app/static/app.js` while preserving existing Nanvi theme colors, layout components, 3D workflow, and `nanvi_logo.png`.
- Highlighted low-confidence / flagged rows in yellow (`#fef9c3` / dark-mode amber tint) with inline cell editing, add/delete row actions, and instant Excel/PDF/JSON regeneration via `/api/inspection/projects/{pid}/report`.
- Added `inspection/feedback.py` saving cropped drawing regions, normalized YOLO `.txt` bounding-box labels (with empty `.txt` negative samples on deleted false positives), `classes.txt`, `data.yaml`, and audit JSON records into `/feedback/`.
- Added `train_from_feedback.py` CLI to validate `/feedback/` YOLO datasets and fine-tune YOLO weights (`models/drawing_yolo.pt`) when `ultralytics` is installed, with honest diagnostics when absent.
- Enhanced `inspection/detect.py` circle thresholding to detect software-added blue balloons cleanly and filter outer drawing border zoning numbers.
- Added end-to-end test suite `tests/test_stage5_ui_feedback.py` covering UI review/regeneration, `/feedback/` YOLO export, `train_from_feedback.py`, and 3 drawing archetypes (vector PDF with balloons, PNG with software blue balloons, and `samples/demo_block_inches.webp`).
- Updated `README.md` with Windows setup/run instructions and added `CHANGELOG.md`.

### Stage 4 - Excel, PDF & JSON Inspection Deliverables
- Added `inspection/report.py` generating two-sheet `openpyxl` workbooks:
  - `"Inspection Report"` with 15 standardized columns (`Item`..`Notes`), live Excel formulas (`Min = G-I`, `Max = G+H`, `Result = IF(M="","",IF(AND(M>=J,M<=K),"PASS","FAIL"))`), Arial font, frozen headers, autofilter, blue font for extracted inputs, bright yellow empty `Measured` column, grey styling for `REF`/datum/note rows, and highlight fill for low-confidence/flagged items.
  - `"Notes & Summary"` with title-block metadata, drawing notes, live `COUNTIF` PASS/FAIL/Pending/REF counts, and transparent pipeline assumption list.
- Added optional LibreOffice (`soffice`) headless recalculation + formula error audit cleanly reporting host availability.
- Added Landscape A4 ReportLab PDF export (embedding overlaid ballooned drawing image + full BoC table + notes/assumptions) and structured JSON export.
- Added `tests/test_stage4_report.py`.

### Stage 3 - Detection, Association, Validation & Debug Overlay
- Added `inspection/detect.py` extending existing YOLO hooks (`models/drawing_yolo.pt`, `best.pt`, `recognition.DETECTORS`) onto 10 canonical classes with full rule-based + OpenCV fallback.
- Added `inspection/associate.py` with Hough/contour leader-line balloon linking, nearest-neighbor fallback, deterministic `view -> top-to-bottom -> left-to-right` auto-numbering, cross-view duplicate preservation, and datum-to-feature stem linking.
- Added `inspection/validate.py` enforcing 7 engineering checks (`tolerance_missing`, `non_positive_nominal`, `invalid_limits`, `very_tight`, `gdt_missing_datum`, `duplicate_balloon`, `out_of_size_range`), calibrated `confidence`/`needs_review`, and PIL debug overlay renderer (`render_debug_overlay`).
- Added `tests/test_stage3_detect_associate_validate.py`.

### Stage 2 - Hybrid Ingestion & Layout Analysis
- Added `inspection/ingest.py` supporting PyMuPDF vector word extraction with bboxes (no OCR when text layer exists) and 300 DPI OpenCV deskew/denoise + RapidOCR (`paddle_onnx`) fallback with nearby token callout merging.
- Added `inspection/layout.py` segmenting title block metadata, revision table, numbered notes, and views while detecting/ignoring oblique isometric views.
- Expanded inch/X.X/X.XX/X.XXX title-block tolerance parsing cleanly across `parser.py` & `layout.py`.
- Added `tests/test_ingest_layout.py`.

### Stage 1 - Pure-Python Dimension & GD&T Parser
- Added `inspection/parser.py` and `tests/test_parser.py` covering dimension quantities, OCR confusion normalization (`Ø`, `n` -> `Ø`, `±` variants), 5 dimension categories + depths, stacked/unilateral/limit/MAX/MIN tolerances, reference dims, 14 GD&T symbols/modifiers, and place-decimal + ISO 2768 general tolerance lookup.

## [2.0.4] - Deployment Stability & Subprocess Isolation
- Added `ocr_worker.py` and `cad_worker.py` subprocess isolation, lazy-loaded `cadquery`/`trimesh`, and optimized `preprocessing.py` for zero-cost memory-constrained Render deployment.