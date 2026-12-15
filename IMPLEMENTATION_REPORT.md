# Implementation report
Validated in the current Windows checkout with the project virtual environment. The focused parser, Stage 3, Stage 6, Stage 7, and Stage 8 suites pass: **154 passed**, with three pre-existing FastAPI duplicate-operation warnings.

| Area | Status |
|---|---|
| Upload/validation (type, size, empty, corrupt) | Done, tested |
| PNG/JPG/BMP/TIFF, PDF (PyMuPDF), DXF (ezdxf) | Done, tested with samples |
| DWG | Needs free external converter (LibreDWG / ODA); clear error otherwise; not tested with a real DWG |
| OpenCV: gray, denoise, threshold, edges, deskew, lines, circles, rectangles, view regions | Done; rule-based, tuned on clean synthetic drawings |
| Tesseract dimension extraction (Ø, R, M-thread, angle, tolerance, quantity, linear) with confidence + bbox | Done; works on clean samples, may fail on poor scans |
| Part generators: plate (holes, slots), cylinder, pipe, stepped shaft, L-bracket (holes), simple gear | Done, volumes checked against formulas |
| Not built | Automotive/industrial/sheet-metal generators, automatic multi-view depth reconstruction, YOLO models |
| Validation: solid validity, single body, volume, bounding box, hole count, mesh watertight | Done, tested incl. failure cases |
| Viewer: rotate/zoom/pan, front/top/side/iso, wireframe, bbox dimensions | Done (checked in headless Chromium) |
| Export: STEP, STL, OBJ, GLB, DXF (bottom-face footprint) | Done; STEP/STL/OBJ/GLB tested |
| Database + history + manual-correction record | Done (SQLite, `create_all`, no Alembic) |
| Module sub-folders (upload/, ocr/ ...) | Flat files used instead, same separation of stages |
| Existing-app integration | This checkout now connects drawing-derived features to its CAD builder, edit/rebuild endpoint, model validation, and artifact downloads |

| Two-view measured reconstruction (front + side) | Done for drawings like `demo_block_inches.webp`; refuses when views do not match the numbers |
| WEBP input | Done |
| Hex nut drawing (PDF) | Auto-read + built (tested on the Hutchinson 5710157 sample); thread/chamfers not modelled |
| Automatic flow on upload (read -> measure -> build -> preview), editable measured values, labelled Detected view | Done |
| EasyOCR / YOLO | Optional hooks only; could not be installed/tested in the build sandbox |

## CadQuarry-inspired editable CAD programs

The drawing-to-3D pipeline now writes an editable Python CAD program, a JSON
parameter schema, and a JSON feature specification for each inspection build.
The Python artifact exposes `PARAMS` and `build(p)`, and routes parameter
overrides through the same deterministic feature-tree builder, solid checks,
and STEP/STL exports used by the application. The inspection 3D panel provides
downloads for the source and parameter schema. Parameters keep the units from
the drawing; uncertain values retain the pipeline's warnings and do not get
invented UI bounds.

This adapts CadQuarry's parameterized-program and execution-validation pattern
to geometry extracted from uploaded drawings. It does not package CadQuarry's
synthetic corpus or generator families into this application. The generated
Python artifact imports this project's `inspection` package, so it runs from
this project checkout and its CAD environment.

The local `CadQuarry-main` source was also reviewed for reusable modeling
operations. Its explicit countersink feature pattern has been adapted into the
drawing feature extractor and both CAD backends: an included angle is required
to calculate the conical seat, and missing angles are surfaced for user review
rather than guessed. Hole diameter, countersink outer diameter, angle, and
position can be edited in the 3D feature table before rebuilding.

## Dataset-driven reconstruction updates

The cached upload inspection data under `data/outputs` was used as a
reconstruction regression set. The extractor now excludes dimensions already
flagged for invalid limits, non-positive values, or out-of-range OCR, and it
also rejects very large dimensions when the OCR confidence is below 0.5. Each
excluded value is reported so it can be checked instead of being silently
corrected. Date filtering also recognizes partial year-month labels such as
`2019.07`, preventing title-block OCR from becoming a model dimension. Titled
hollow turned parts can use a close pair of large end-profile radii as inner
and outer diameters; unsectioned shafts treat smaller diameters as external
steps unless the drawing gives evidence for a bore. Title lookup now scans the
lower-right title-block region rather than relying on OCR token order, and the
build cache was bumped to version 10 so existing models rebuild.

Validation on this Windows checkout: `tests/test_stage6_views.py` passed (14
tests), `tests/test_stage7_features_build3d.py` passed (21 tests), and all 58
cached upload inspection runs returned a valid CADQuery model in the isolated
`data/outputs/_cad_eval` folder. This confirms model generation and export,
not exact drawing fidelity: results with warnings, ambiguous dimensions,
unsupported contours, or missing hole locations still need review.

The clean adjustable-retainer regression covers partial year-month text such
as `2019.07`; it verifies that the value is excluded from model features and
that the resulting valid STEP/STL model stays within a 150 mm envelope.

The pulley matching the first uploaded screenshot now keeps its explicit Ø65
dimension instead of replacing it with a noisy 68.495 mm circle estimate. Its
sole unmatched section length (15 mm) is associated with the Ø46.96 reduced
diameter as a centered shoulder, with a review warning because the association
is inferred. The rebuilt solid has a 65 x 65 x 26 mm envelope and valid STEP/STL
exports.

The additional `New folder/data` set contains 126 PDFs representing 63 unique
drawings, mainly automotive pulleys and sleeves. A fresh vector-PDF pipeline run
on the grooved 6PK pulley exposed three specific errors: groove pitch was
treated as a counterbore depth, a gage-ball callout was treated as a bore, and
the top-view diameter was treated as axial length. The feature extractor now
uses the title and nearby drawing tokens to identify those callouts, extracts
the six-groove pattern, and the CadQuery builder cuts the repeated V grooves.
On that drawing the generated model has a valid solid and a 72.4 x 72.4 x
25.5 mm envelope. Groove depth is estimated at 2.492 mm because this sheet does
not provide it as a numeric dimension; the model warning marks that estimate.
Repeated section dimensions whose geometric direction remains unclear are left
out and warned about instead of being inserted as potentially wrong shoulders.
The raster `10. TATA 6PK PULLEY` drawing had OCR read the printed diameter
symbol as lowercase `p`; the parser now normalizes that glyph. Balloon 1 links
to Ø72.4, and the builder creates a six-groove pattern from the explicit
5 x 3.56 mm pitch and 40° angle. Groove depth 2.492 mm is estimated and
flagged. The valid solid exports a 72.4 x 72.4 x 26.18 mm envelope.

The final end-to-end rerun processed all 63 unique PDFs: all 63 produced valid
CAD solids, with zero `UNKNOWN` classifications. The detector found 1,617
balloons; 25 (1.55%) had no linked characteristic (98.45% linked). This is a
linkage metric, not a ground-truth accuracy score. OCR results, inferred
dimensions, and unlinked balloon targets still need drawing-by-drawing review
before manufacturing use.
