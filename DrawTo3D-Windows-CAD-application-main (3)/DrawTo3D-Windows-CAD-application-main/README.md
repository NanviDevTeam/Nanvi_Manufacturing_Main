# DrawTo3D

Windows desktop app that converts 2D engineering drawings (PDF, DXF, scans and pictures) into
dimensionally correct 3D B-rep models and exports them as **STEP** (plus STL and a JSON report).

The drawing's **dimensions** decide the model, not the drawn lines. A printed value is built
exactly as printed (`24.44 0/-0.5` is 24.44 in the model); where the sheet prints only two limits
(`54.98/54.96`) the middle, 54.97, is suggested. You can choose any other size inside the limits. Anything the drawing does not state is
listed for review instead of being guessed silently.

**Status (v0.12.0):**
- Revolved parts (shafts, bushes, pulleys) from a dimensioned **section view** work end to end.
- The built model opens in an interactive 3D viewer. Click any surface to see its values and
  the drawing dimension that produced it.
- Different drawing styles: the section view is found by its hatching, line widths or label, at any common scale, with
  the axis across or upright, with sideways lettering, and on sheets lying on their side.
- Sleeves with an **off-centre bore** are built when the sheet prints the distance of the two axes.
- A model that fits too few of the printed Ø sizes is never passed as good; the check says so.
- When the sizes of a sheet cannot be read, the app measures the section, looks for the printed numbers that agree, and
  asks you to confirm or correct each size. Correct one, and the others follow in proportion.
- When no section can be used, a form beside the drawing lets you **enter the part by hand**: steps outside and inside,
  an off-centre bore, round and hexagonal holes, rounded or bevelled rims. The app measures the round views and their
  section and fills the form in; it says for each size where it comes from. Such a model is always marked as not compared with the drawing.
- Not read reliably: assemblies, prismatic parts, shafts drawn without a section view, and drawings pasted into a PDF as a
  small picture. These lead to the questions or the form above; the app does not guess.
- Scanned drawings (picture PDFs, PNG, JPG, TIF, BMP) are read on your computer, see
  [Scanned drawings](#scanned-drawings).
- Prismatic parts and AI-assist are still to come.

## Screenshots

All images come from the app itself (`python -m tools.screenshots`), run on the sample
drawing `tests/data/sample_flanged_bush.pdf`.

**1. Open a drawing.** The app finds the section view and parses each dimension. Stacked
limits such as `40.1/39.9` show up as "built at 40". Ø, R, `2X 0.5 X 45°` chamfers and
tolerances are recognised. Low-confidence items, such as a plain integer with no tolerance,
are shown in orange.

![Parsed dimensions of a section drawing](docs/app_dimensions_light.png)

**2. Choose the open sizes** (File → Convert to STEP…, or Ctrl+E). A tolerance allows a range, so
the app lists those sizes with a suggestion taken from the sheet: the printed value, the middle of
two limits, or the stated MIN / MAX. Accept it, pick another, or type your own.

- A size outside the printed limits is refused.
- Widths that have to add up (5.74 + 21.00 + 5.74 = 32.48) follow each other: your size stays exact,
  another moves inside its own limits (marked blue), and sizes that cannot fit together are refused.
- Sizes the sheet leaves unclear (MIN / MAX, or a callout that differs from the drawn size) come
  first and must be confirmed.
- Your sizes are used by the check, written to the report, and offered again next time.
- The app cannot know your fit or process; the suggestion is only what the drawing supports.
- Angles are not asked: they are built as printed, or at the middle of their limits.

![Choosing the sizes a tolerance leaves open](docs/app_values.png)

On the command line: `--list-values`, then `--set "54.98/54.96=54.98"`.

**The result.** The STEP and report are written.
The **Used for** column shows which feature each dimension drove, and the part is re-measured
from the solid it built.

![Conversion result](docs/app_convert_result.png)

**3. Interactive 3D model.** Rotate (drag), zoom (wheel) and pan (Shift+drag). Click a surface,
or a row in the feature list, to highlight it (blue) and see its values: diameter, radius,
axial position and extent, chamfer legs and angle, fillet radius, area. The panel also lists
the drawing dimension that produced the surface and its tolerance limits. Here the Ø40
cylinder comes from `Ø40.1/39.9`, built at the mid-band value 40.000.

![Clicking a surface shows its values](docs/app_model_pick.png)

**Section cut** shows a quarter cut-away, with the cut faces in orange. Here the R1 fillet is
selected.

![Section cut with a fillet selected](docs/app_model_tab.png)

**Material** gives the part the look of metal, wood, glass or plastic (14 to choose from). It is remembered
for the next start. The STEP file gets its colour and transparency: choose the material before converting, or press
**Save STEP…** afterwards. Reflections and wood grain are not part of the STEP format, so wood arrives in its
average colour. The file also names a material with its density: the one the drawing states, or the chosen one
if the drawing states none. Shape and weight never change. Command line: `--material Brass`.

![Steel, brass, oak, walnut, glass and plastic](docs/app_materials.png)

**Realistic picture…** makes a photo-like image of the model, from the side and in the material shown, to save
or copy. Blender's Python API makes it in the background, on this computer. The setup file brings it along; when
you run from source, install it into a folder of its own (or have Blender installed):

```
python -m venv .blender
.blender\Scripts\python -m pip install bpy==4.5.18
```

![The same part in six materials, made by Blender](docs/app_pictures.png)

The same depth-correct VTK renderer makes the cut-away picture used in reports (`--png`):

![Generated STEP, quarter cut-away](docs/model_cutaway.png)

**Title-block parsing.** Drawing vectors and text are drawn from the extracted data, so
zooming stays sharp. Title, number, revision, scale, units, projection, general tolerances,
material and mass are read from the title block. CONFIDENTIAL markings are flagged.

![Title block zoom](docs/app_titleblock_zoom.png)

**DXF import (dark theme).** DIMENSION entities and their stored values are listed. The
projection is not stated in this file, so it stays "unknown" (orange) until you choose it.

![DXF drawing, dark theme](docs/app_dxf_dark.png)

## Accuracy

**Acceptance test.** The idler pulley from the specification was converted from its real,
dimensioned production drawing. That drawing is confidential, so it is not in this repository.

| Check | Result | Target |
|---|---|---|
| Volume vs reference STEP | −1.6e-9 % | < 1 % |
| Max surface deviation vs reference | 3e-10 mm | < 0.1 mm |
| Diameters | Ø70.00, Ø66.0, Ø59.0, Ø54.97 | mid-tolerance band |
| Fillets / chamfers | 4 × R1.5, 8 × 0.25×45° | callouts |
| Mass (1018 steel) | 0.1931 kg vs 0.190 kg on the drawing | ±5 % |
| Total time (import → STEP → comparison) | 27 s | < 30 s |

**Automated tests.** The test suite checks the conversion against exact CadQuery solids: the
symmetric difference must be empty. One test draws the sample 0.8 % off scale and checks that
the dimensions still win.

**Different designs.** `tests/integration/test_revolved_variety.py` generates 13 different
revolved-part drawings from known profiles and converts each back to exactly that solid
(volume to 1e-6). The set covers:

- tubes, spools, stepped bores, solid shafts (no bore) and conical sides;
- the axis drawn horizontal or vertical;
- views drawn at 2:1 and 1:2;
- ± and limit tolerances;
- section labels written as `SECT A-A`, `SECTION VIEW B-B`, or missing altogether;
- linework drawn 3 % off scale, and a sheet whose stated scale is wrong.

**Dimensions on the model.** The 3D Model tab draws the dimensions on the part like a CAD
sketch: widths above, diameters to the right, radii, chamfers and angles to the left, the
profile in blue. The labels repeat the text of the sheet digit for digit; where it prints only two
limits the built value comes first, `Ø54.97 (54.98/54.96)`. Grey ones were only used as a cross-check. *3D view* and *Side view* turn the part, *Dimensions* hides them.

**Check against the drawing.** Every conversion is checked, and the result is shown in the
result dialog, the **Check** tab and the JSON report: the model is cut through its axis and
compared with the drawn section (0.1 mm), the dimensions it used are re-measured on the solid at the place they point to (printed value
to 0.001 mm; inside the limits but off the printed value is reported),
and its weight is compared with the one on the sheet (3 %). The verdict is *passed*,
*passed, please check* (for example when a callout differs from what is drawn) or *failed*.
Dimensions that could not be tied to a feature are listed as *not checked*, never as passed.

**Detail views.** Enlarged details such as `DETAIL B  SCALE 5:1` or
`VIEW IN CIRCLE C  SCALE 10:1` are found and placed onto the section, either by matching
their lines or by the detail circle drawn on the main view. Where the main view simplifies a
feature, the detail's geometry and the dimensions written next to it are used instead. Where
both views show the same thing, the detail serves as a cross-check.
`tests/integration/test_detail_views.py` checks a groove that is shown only in a 5:1 detail.
Angle callouts (groove angles, flank angles) are checked against the drawn profile.

When a view is not drawn to scale, the one factor that makes most dimensions agree is found
and applied, and the change is flagged. A flat plate is refused rather than built as a revolved
part.

## Scanned drawings

A scan holds no lines or numbers, only dots. The app recovers both and then works as usual:

- **Numbers** (`core/importers/raster.py`, `ocr.py`): the text recognition built into Windows 10/11 gives a
  first reading. Every character is then compared with its look-alikes on the sheet. Ø and ± are told by shape.
- **Lines** (`core/importers/trace.py`): strokes are thinned to their centre lines, split into thin
  and outline strokes, and fitted with straight lines and arcs. A sheet scanned askew is turned straight.
- A printed size still decides the model; the traced line only says which edge it belongs to.
- A number that was hard to read is marked, and you must confirm or correct it before the model is built.

Scan at 300 dpi or more, in black and white or grey. Very grainy or coarse scans, and large sheets (A0) scanned
below 300 dpi, may be refused or end with the verdict FAIL in the Check tab; do not use such a model.
Sizes the sheet does not print are measured from the picture, good to roughly 0.05-0.1 mm.

## How conversion works

1. **Import.** Vector paths and text spans come from the PDF (PyMuPDF) or the DXF (ezdxf), in
   sheet millimetres.
2. **Dimensions** (`core/analysis/dim_parse.py`). The parser recognises:
   - stacked limits, `±` and `+a/-b` tolerances, Ø / R / SR, `NX` counts
   - chamfers `0.25 X 45°` / `C1`, threads `M8x1.25`
   - `(ref)`, boxed basic dimensions and MIN/MAX
   - Ø symbols drawn as vector lines rather than text

   Balloons, revision and key-characteristic tables, surface-finish values and the title
   block are skipped.
3. **Section view to profile** (`core/analysis/section_profile.py`).
   - Find the `SECT A-A` view and its outline (heaviest stroke).
   - Find the axis: the section's radial extent equals the largest Ø.
   - Polygonise one half. The material region is the one that does not touch the axis.
   - Split the outline into main sides plus chamfers and fillets.
4. **Bind dimensions and solve.** Each Ø is matched to a cylinder, each linear dimension to a
   pair of planes, each R to the fillets and each chamfer callout to the chamfers.
   - Matching uses a tolerance taken from how accurately the view is drawn.
   - A weighted least-squares solve makes the dimensions exact. Measured geometry fills in
     only what is undimensioned, and each such value is listed for review.
5. **Build and check.** The CadQuery revolve is checked for B-rep validity, then exported as
   STEP AP214 (and optionally STL).
   - The solid is re-measured by face type, and its mass is checked against the title block.
   - It can optionally be compared with a reference STEP, using axis alignment and two-way
     surface deviation.

Drawings without dimensions (an isometric wireframe only) can still be reconstructed by the
wireframe path (`core/analysis/iso_wireframe.py`). That path needs a scale reference.

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python -m app.main                                   # empty window
.\.venv\Scripts\python -m app.main tests\data\sample_flanged_bush.pdf
```

Command-line conversion:

```powershell
.\.venv\Scripts\python -m core.pipeline drawing.pdf -o part.step --stl part.stl --png part.png --compare reference.step
```

This writes `part.step`, `part.report.json` (how each dimension was used, review notes,
re-measured values, comparison) and prints PASS/FAIL against the reference.

Regenerate the sample drawings: `.\.venv\Scripts\python -m tests.sample_drawings`.
Regenerate the screenshots: `.\.venv\Scripts\python -m tools.screenshots`.

## Test and lint

```powershell
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\ruff check .
.\.venv\Scripts\black --check .
```

## Architecture

```
core/importers     pdf_vector.py, dxf.py        ─► DrawingDocument (sheet mm, y down)
                   scan_file.py, raster.py,        scans: picture → characters and strokes → the same
                   ocr.py, trace.py                DrawingDocument
core/analysis      titleblock.py                   title block, units, projection, CONFIDENTIAL
                   dim_parse.py                    dimension text → value, limits, kind, flags
                   section_profile.py              section view → dimension-driven half profile
                   iso_wireframe.py                isometric wireframe → profile (fallback)
core/models        recipe.py                       PartRecipe / RevolvedPart (reviewable JSON)
core/builders      revolved.py                     CadQuery revolve + validity checks
core/materials.py                                  metals, woods, glasses, plastics: colour, density
core/export        step.py, preview.py             STEP AP214 with colour and material, STL, cut-away PNG (VTK)
core/validate      remeasure.py, compare_step.py   face measurement, mass, deviation vs reference
                   face_info.py                    per-face values linked to drawing dimensions
core/pipeline.py                                   drawing → STEP + report (GUI and CLI)
app/                                               PySide6 GUI, background jobs, themes
   widgets/model_view.py                           interactive 3D view (pyvista/VTK), face picking
   widgets/materials.py                            metal, wood, glass and plastic looks
```

Logs go to `%APPDATA%\DrawTo3D\logs\drawto3d.log` (rotating). The app makes no network
calls.

## Known limitations

- Only revolved parts (Family A) are supported, from a section view with straight sides,
  fillets and chamfers. Prismatic parts (plates, brackets, housings), sheet metal, threads,
  grooves for keys or circlips, and cross holes are not built yet. A drawing of such a part is
  refused with a message rather than built wrongly.
- A feature that is drawn but not dimensioned is taken from the drawing geometry and flagged.
- MIN/MAX callouts are built at the stated value and flagged for confirmation.
- Basic dimensions to construction points (not profile corners) are cross-checks only.
- General-tolerance values that are drawn as graphics rather than text are flagged, not read.
- Scans need the text recognition of Windows 10/11 with English (or another Latin-script language) installed.
  Handwritten drawings and photos taken at an angle are not supported.
- AI-assist is not implemented yet.
- The Windows setup file is not code-signed, so Windows shows an "unknown publisher" warning.
  Build it with `python -m PyInstaller -y --distpath dist --workpath build packaging/drawto3d.spec`,
  then `python packaging/make_setup.py` (writes the zip and one `DrawTo3D-<version>-Setup.exe` to `dist`).
