# Validation report

Validation was run on 2026-12-12 using the workspace Python 3.11 environment and the copied `examples/demo_block_inches.webp`.

## Passed

- `python -m compileall -q Ballooning_Standalone`: all copied and added Python sources compiled.
- Imported the standalone `inspection` package and its exports successfully.
- Imported the copied detection policy, legacy recognition/model hook, conversion helper, optional projection helper, and DXF ingestion successfully. Explicitly checked `inspection.api`; its import stops at the absent host `app.db` module as described below.
- Executed the CLI through ingest, RapidOCR, layout analysis, detection, association, validation, overlay rendering, and XLSX/PDF/JSON generation. It exited successfully and wrote all four artifacts.
- The sample selected `rapidocr_paddle_onnx`; available OCR engines in this environment were RapidOCR ONNX and Tesseract.
- Ran the same stage sequence against the original project and extracted package in separate Python processes, on the same sample and same environment. Parsed stage JSON matched exactly for the one page at every compared stage: tokens, callouts, layout, detections, associations/balloon numbering, and validation.
- The sample produced 13 detected items and zero printed balloons. It exercised automatic detection/numbering behavior; it is not a ground-truth accuracy test.
- The reported YOLO state was rule/OpenCV fallback: no weights found, Ultralytics unavailable, zero YOLO detections. This is consistent with the original checkout's `models/` folder, which had only `README.txt`.

## Not validated / unavailable

- Trained model loading/inference and prediction parity cannot be tested because no `.pt` model weights were present. The implementation's fallback path is what was compared.
- Accuracy against ground truth cannot be scored: no annotations were paired with the sample input. `examples/ground_truth_example.json` is a fixture example only.
- A scanned PDF OCR parity test, multi-page test, DXF/DWG conversion test and CAD geometry generation test were not part of this execution. DWG conversion needs the external ODA converter.
- `inspection.api` is included as original integration code, but cannot be imported as a standalone router without host-owned `app.db` models and `app.modules.drawing_to_3d.services`. The CLI/core package has no such dependency. API integration is documented in the README.
- Historical feedback crops, YOLO labels and JSON correction records from the source checkout were not copied; the standalone includes the empty feedback structure, class list and YAML required to collect new corrections. Old feedback is training/customer data, not runtime inference dependency.
- The copied projection helper is unchanged; its package initializer is narrowed to avoid importing unrelated application intelligence modules. This extraction-only compatibility adjustment is documented in the README.
- Results are only established for the recorded environment/dependencies and sample. Dependency version changes, OCR engine differences, GPU/CPU model execution and different weights can affect predictions.

## Artifacts

The smoke artifacts were generated under `tests/smoke_output/`: JSON, XLSX, PDF and overlay PNG. `parity_probe.py` is retained to reproduce source/copy stage comparison when both code roots are available.
