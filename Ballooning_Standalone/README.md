# Ballooning Standalone

This folder is a source-preserving copy of the repository's drawing inspection and ballooning engine. Its primary path reads a PDF/raster drawing, extracts text and image data, finds drawing layout, detects dimensions, GD&T frames, datums, printed balloons and notes, associates or assigns characteristic numbers, validates the result, and writes an annotated image plus Excel, PDF and JSON reports.

The copied implementation is unchanged. The only added execution code is `run_ballooning.py`; it calls the same public stages in their existing order. There are no hardcoded references to the original checkout in this entrypoint. Compatibility modules retain the original `app.*` import paths expected by copied engine code.

## Important availability note

No trained `.pt` weights were present in the source checkout. `models/README.txt` was the only model-folder file. Consequently, this extraction preserves the model loader and rule/OpenCV fallback, but cannot demonstrate learned-model loading or compare learned-model predictions. Add the original trained weights at `models/drawing_yolo.pt` or pass `--model`; install `ultralytics` to use them. Do not substitute another model if prediction parity is required.

There are no ground-truth annotations paired to the copied `examples/` drawings. The included `ground_truth_example.json` is a schema/example fixture, not truth data for any copied drawing. OCR quality depends on installed engines and, for Tesseract, its system executable and language data. DWG conversion depends on external ODA File Converter.

## Folder contents

```text
Ballooning_Standalone/
├── README.md
├── requirements.txt
├── run_ballooning.py
├── config/
│   ├── class_mapping.json
│   └── preprocessing.json
├── inspection/                 # Copied engine package; see file inventory below
├── app/                        # Small compatibility subset for original imports
│   ├── drawing_data_policy.py
│   └── modules/drawing_to_3d/
│       ├── ingest.py            # PDF/image and DWG conversion helpers
│       ├── recognition.py       # Legacy detector registry and model hook
│       ├── yolo_client.py       # Optional remote client (not enabled by CLI)
│       └── intelligence/projection.py
├── models/
│   └── README.txt               # Source note; no trained weights were available
├── feedback/
│   ├── classes.txt              # YOLO label order for corrections/training
│   ├── data.yaml                # Relative-path feedback dataset config
│   ├── images/                  # Runtime correction crops (initially empty)
│   ├── labels/                  # Runtime YOLO labels (initially empty)
│   └── records/                 # Runtime correction audit JSON (initially empty)
├── examples/                    # Copies of source samples plus example JSON
└── tests/
    └── VALIDATION_REPORT.md
```

### `inspection/` source inventory

All Python files from the source `inspection/` directory were copied, including the host application's `api.py` integration router.

| File | Role |
|---|---|
| `__init__.py` | Package exports for the inspection stages and public helpers. |
| `ingest.py` | Stage 1/2 file ingestion, PDF text extraction/rendering, raster preparation, OCR selection/cache, token normalization and callout merging. |
| `parser.py` | Parses dimensions, tolerances, dual units, general tolerances, GD&T frames and text. |
| `layout.py` | Finds sheet/frame, title block, notes, tables, legend, revision area and drawing views; supplies exclusion masks and metadata. |
| `detect.py` | Stage 3 detector: canonical 10-class taxonomy, optional YOLO normalization/inference, drawing/OCR/OpenCV detection, completeness accounting and detection summaries. |
| `associate.py` | Links printed balloons to characteristics and datums/GD&T; retains existing IDs or numbers unballooned characteristics according to settings. |
| `validate.py` | Validation flags/confidence/review rules and annotated overlay rendering. |
| `report.py` | Report rows, assumption collection, XLSX/PDF/JSON exports and optional LibreOffice recalculation checks. |
| `feedback.py` | Saves/list user corrections as YOLO crops, labels and JSON records. |
| `views.py` | View classification, scale calibration, view linking, and TURNED/PRISMATIC analysis. |
| `features.py` | Extracts geometric features from validated characteristics and drawing evidence. |
| `rotational_profile.py` | Rotational-profile parsing and geometry evidence helpers used by feature extraction. |
| `build3d.py` | Optional CAD solid generation from extracted features. |
| `validate3d.py` | Optional 3D model bounds, material/weight and export validation helpers. |
| `dxf_ingest.py` | DXF/DWG vector ingestion; DWG conversion calls the copied compatibility `app.modules.drawing_to_3d.ingest` helper. |
| `api.py` | Original FastAPI inspection/review router, including upload, settings, edit/feedback and persistence endpoints. It imports host-owned `app.db` and `services`; see integration notes. |

`feedback/` reproduces the Stage 5 correction dataset layout. `inspection.feedback.ensure_feedback_dataset()` can initialize/update its classes and YAML at runtime. The source checkout contained historical image crops, labels and review records; those records were not copied because they are user correction/training artifacts and are not required to execute inference. The standalone feedback directories start empty.

The additional `app` compatibility files exist because the detector looks up `app.drawing_data_policy`, legacy registered detectors and the optional projection helper, while DXF ingestion imports the drawing-to-3D conversion utilities. Those implementation files are copied. One compatibility change is made: `app/modules/drawing_to_3d/intelligence/__init__.py` is a narrow initializer instead of the original eager export initializer. The original initializer imports unrelated LangGraph, GD&T, CAD-knowledge and quotation modules merely to reach the projection helper. The copied `projection.py` itself is unchanged, and `inspection.views` imports it through the same module path.

## Workflow and implementation details

`run_ballooning.py` invokes the implementation in this order for each ingested page:

1. `inspection.ingest.ingest_drawing` validates/opens the input and creates page records. PDFs with extractable text use PyMuPDF word boxes; scans/raster drawings are rendered or decoded and OCR'd. The ingest code records page size, DPI, text-layer status, image coverage, deskew and OCR-engine metadata.
2. `inspection.layout.analyze_layout` classifies sheet regions, title block, notes/tables, revision/legend areas and views. Layout regions inform detection exclusions and downstream association.
3. `inspection.detect.detect_items` runs the detector. If configured, it attempts supplied/local YOLO weights and registered legacy detectors, then uses its existing rule-based/OCR/OpenCV paths. The default YOLO confidence passed by the source detector is `0.25`; the CLI does not enable remote inference.
4. `compute_completeness_summary` compares detections against body tokens, drawing ink and embedded images.
5. `inspection.associate.associate_characteristics` performs balloon/leader association and datum links. Defaults are `numbering_order="reading"` and `unballooned_dimensions="suggest"`; `clockwise` and `auto_add` are available. Existing printed IDs are retained by the source algorithm where recognized. Association scores, geometric/leader evidence, stable ordering and collision/duplicate rules are implemented in that source file.
6. `inspection.validate.validate_items` checks missing/invalid tolerances and limits, tight tolerance (fixed documented rule at `0.01`), low confidence, duplicates, size outliers, GD&T datum dependencies, missing balloons and related review conditions. The default minimum review confidence is `0.65`.
7. `render_debug_overlay` produces the page overlay. `generate_inspection_reports` writes XLSX, PDF and JSON. The CLI disables the optional LibreOffice recalculation subprocess.

The code is the source of truth for exact preprocessing kernels, resize caps, OCR crop/cache behavior, geometric thresholds, class aliases, coordinate transforms, vector PDF special cases and drawing-specific heuristics. These constants are deliberately not restated as replacement settings or applied from the descriptive JSON files below.

### Input and outputs

The ingestion implementation supports PDF, PNG, JPG/JPEG, WEBP, BMP, TIFF, DXF and DWG. PDF processing defaults to a maximum of five pages; use `--max-pages 0` only if invoking your own wrapper with `None` (the command-line integer is a page cap). Raster inputs use native pixel coordinates. PDF page records use rendered-image pixel coordinates; all reported boxes and overlay coordinates remain page-scoped. DXF/DWG support has additional conversion requirements described below.

For each page the CLI creates `<stem>_page_N.json`, `.xlsx`, `.pdf` and `_overlay.png` in the output folder. JSON contains detections, classes, balloon numbers, parsed values, coordinates, validation status and report metadata. The image/PDF rendering functions in `validate.py` and `report.py` determine annotation sizes and styles. The CLI defaults to five PDF pages; the programmatic `run(..., max_pages=None)` processes all pages.

### Model, labels and OCR

The model architecture is Ultralytics YOLO when a compatible `.pt` file and `ultralytics` are installed; the project does not include an architecture definition or weights separate from that checkpoint. `inspection.detect.DETECTION_CLASSES` is the canonical label order and `YOLO_TAXONOMY_ALIASES` maps recognized model/dataset names. `config/class_mapping.json` is a readable snapshot generated from those constants; changing it does not change source behavior.

Weight discovery checks an explicit path, `YOLO_MODEL_PATH`, then repository-local `models/drawing_yolo.pt`, `models/best.pt`, and deployment model locations. Within this copy those locations resolve under `Ballooning_Standalone`. When weights or Ultralytics are absent, the detector reports this in `yolo_status` and continues with its original rule-based fallback. Remote inference requires an explicit caller opt-in and the source privacy policy allows local-only drawing data, so the supplied CLI never calls remote inference.

OCR engine availability is detected dynamically. The ingestion module supports PaddleOCR, RapidOCR ONNX, EasyOCR and Tesseract; engine availability/order and per-engine settings are implemented in `inspection/ingest.py`. Tesseract requires a separately installed executable. OCR model assets may be downloaded/cached by third-party packages on first use; they are not embedded here.

### Configuration

`config/preprocessing.json` records non-operative facts from the ingestion constants for discoverability. It is not read by the copied pipeline, avoiding a behavioral change. To keep behavior, edit the source constants only deliberately and review output parity after any change.

Supported environment/configuration controls include `YOLO_MODEL_PATH` for local weights and the relevant OCR package/system configuration. CLI flags expose input, output directory, weight path, OCR forcing, page cap, numbering order and unballooned-dimension behavior. No original checkout path is embedded in the CLI.

## Install and run

Use Python compatible with the selected versions of OpenCV/PyMuPDF and CADQuery. Install the runtime package list, then install a system OCR engine if needed:

```powershell
cd Ballooning_Standalone
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_ballooning.py .\examples\demo_block_inches.webp --output .\output
```

On Linux/macOS activate `.venv/bin/activate`. `pytesseract` is only a Python wrapper; install Tesseract separately. For DWG, install ODA File Converter and configure it as expected by the copied `app/modules/drawing_to_3d/ingest.py`. LibreOffice is optional and the CLI currently disables recalculation. `ezdxf` supports DXF paths. CADQuery/trimesh are for optional downstream 3D helpers, not needed for basic image ballooning.

Programmatic entrypoint:

```python
from pathlib import Path
from run_ballooning import run

result = run(Path("drawing.pdf"), Path("out"),
             model_path="models/drawing_yolo.pt",
             numbering_order="reading",
             unballooned_dimensions="suggest")
```

## Integrating into another codebase

1. Copy this folder and install `requirements.txt` plus the optional system tools needed for your input formats/OCR.
2. Call the stages directly (`ingest_drawing` → `analyze_layout` → `detect_items` → `associate_characteristics` → `validate_items` → report functions), or call `run_ballooning.run`.
3. Supply the exact original trained checkpoint if learned detection is required. Set `YOLO_MODEL_PATH` or pass `model_path`; preserve the checkpoint and class ordering.
4. Keep the same engine versions, OCR engine availability, image/PDF rendering, confidence thresholds and CLI/API settings for the closest parity. The copied dependency specification is unpinned to match the source project's unpinned package style; for reproducible deployment, lock versions only after confirming parity.
5. `inspection.api` is a host integration router and depends on the host application's `app.db` database models and `app.modules.drawing_to_3d.services`, including storage conventions. The core CLI does not require these. Mounting the router requires adapting/providing those host contracts; do not assume the copied API is a self-contained web application.

## Validation status and known limits

The detailed validation report is in `tests/VALIDATION_REPORT.md`. It distinguishes source/import/CLI checks from model and OCR checks that cannot be completed without the absent checkpoint or unavailable external executables. The examples are copied as test inputs but contain no paired ground truth in this extraction. No output-accuracy claim is made where dependencies or labels are absent.

## Troubleshooting

- `No OCR engine available`: install RapidOCR (`rapidocr-onnxruntime`), PaddleOCR, EasyOCR, or Tesseract plus `pytesseract`.
- Unexpected rule-only results: inspect the printed `yolo_status`; provide the original checkpoint and `ultralytics` if the source model was used in production.
- Import/module errors: run from this directory or ensure its path is importable; do not mix the standalone `inspection` package with another version on `PYTHONPATH`.
- DXF/DWG errors: install `ezdxf`; DWG additionally needs ODA File Converter.
- Blank/low quality OCR: use the original-resolution drawing, check the selected OCR engine and page rendering; do not arbitrarily alter source resize/threshold settings when accuracy parity matters.
- PDF report/XLSX errors: install `reportlab`, `openpyxl` and Pillow. LibreOffice is only needed for optional formula recalculation.
