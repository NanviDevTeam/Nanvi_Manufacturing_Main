# PROMPT 2 for the coding agent: the degree / diameter / plus-minus symbol bug

Context: read docs/agent_pack/01_PROJECT_AUDIT.md section D first. Short version: the Gates CAD drawings keep special symbols in a symbol font as control-character groups in the PDF text layer (`\x01n\x02` = diameter, `\x01$\x02` = degree, `\x01#\x02` = plus/minus, as far as seen). inspection/parser.py has no handler, so callouts are lost or typed wrongly. I reproduced it on the real parser:

  `2x 45\x01$\x02 / 0.5`            -> linear 45 mm            (must be chamfer qty 2, 0.5 x 45 deg)
  `\x01n\x0225±0.2`                -> None (lost)             (must be diameter 25 ±0.2)
  `\x01n\x0235.1+0.3/0`            -> None (lost)             (must be diameter 35.1 +0.3/0)
  `30\x01$\x021\x01$\x02`          -> linear 30 mm            (must be angle 30 deg, tolerance 1 deg)
  `56\x01$\x02 \x01#\x021\x01$\x02` -> linear 56 mm            (must be angle 56 ±1 deg)
  `15\x01$\x022.5\x01$\x02`        -> linear 15 mm            (must be angle 15 deg ±2.5 deg)
  `2x 45° / 0.5`                    -> chamfer 0.5 x 45 deg (already correct)

Also: on the image path the degree sign is read as 0 or 9 ("30°±1°" -> "300+19", "2x15°±1°" -> "2x150+10"), and in the TATA ACE spacer PDF the span for "2x 45" carries no degree character at all (the degree may be a tiny vector circle).

RULES: no sample/file-name/part-number logic; every guess lowers confidence and sets needs_review with a reason; do not touch autobuild.py, ocr.py, cad.py, routes.py, recognition.py; private data stays in data/raw (git-ignored, may be absent: tests skip then). Report first for items 1 and 2, wait for my approval, then implement 3 to 8.

1. ENUMERATE (read-only report). Write tools/scan_symbol_codes.py that scans every PDF under data/raw/ with PyMuPDF (get_text("rawdict") or "dict") and lists every `\x01<char(s)>\x02` group and every unusual character, with counts, font name, and 3 example words plus page and bbox. For each distinct code, render the glyph bbox to a PNG in training/reports/symbol_codes/ and tell me what symbol it shows (diameter, degree, plus/minus, square, depth, counterbore, arc, others), judged from the image, not guessed from the letter. Output training/reports/symbol_codes.md. Also count callouts where a number has NO degree character but a tiny circle (page.get_drawings(): small closed shape, size under about 40% of the text height, sitting at the top-right of the number) is present. STOP and show me the table.

2. DESIGN (report): one module inspection/symbols.py with `normalize_cad_symbols(text, spans=None)` and `detect_vector_degree_marks(page, word_bboxes)`; the same module is imported by production ingest AND by tools/build_ground_truth.py, so ground truth and production can never disagree again. Say which functions in tools/build_ground_truth.py currently do their own mapping.

3. IMPLEMENT normalize_cad_symbols: map the verified codes (start with n -> Ø, $ -> °, # -> ±) only when wrapped by the control markers, or when the font is the known symbol font; unknown codes stay visible as a placeholder and set needs_review ("unknown symbol code X"). Join spans of the same callout that PyMuPDF splits (same baseline, small x gap) before parsing. Apply it in ingest.py on the text-layer path (page.get_text words/spans), before the parser sees the text. Keep raw_text in the output next to the normalized text.

4. VECTOR DEGREE MARKS: in the text-layer path, after normalization, for each number token without a degree sign that has a tiny unfilled circle or arc glyph at its top-right (from page.get_drawings(), scaled to the same coordinates), append "°" and set needs_review with reason "degree mark from vector circle". Also use the vector marks to separate degree circles from arrowheads and dots.

5. IMAGE PATH (OCR): degree read as 0 or 9. When a callout ends with an extra 0/9/o after a number and any of these holds: an arc dimension line or an angle label is nearby, the number is under 360, or the same callout carries a tolerance of the form "N0"/"N9" after a plus/minus: propose the degree reading, lower confidence, needs_review ("degree sign inferred"). Never silently replace.

6. PARSER semantics (inspection/parser.py): after normalization these must parse exactly as below; add every case to tests/test_parser.py and tests/test_symbols.py:
   - `2x 45° / 0.5`, `2x 45\x01$\x02 / 0.5` -> chamfer, qty 2, size 0.5, angle 45.
   - `C1.2 x 15°`, `C 1.2 X 15` -> chamfer, size 1.2, angle 15 (NOT 45). Record chamfer_convention (default "size measured along the axis, angle from the axis" is NOT assumed silently: store "convention_assumed" and set needs_review; if the chamfer triangle is visible in the view, measure it with the view scale and take the convention from the geometry).
   - `\x01n\x0225±0.2` -> diameter 25 ±0.2;  `\x01n\x0235.1+0.3/0` -> diameter 35.1 +0.3/0.
   - `56° ±1°`, `56\x01$\x02 \x01#\x021\x01$\x02` -> angle 56 ±1.
   - `15°±2.5°`, `15\x01$\x022.5\x01$\x02` -> angle 15 ±2.5 (when the plus/minus glyph is missing between two degree numbers, treat the second as a symmetric tolerance and set needs_review "plus/minus implied").
   - `26.57° ±0.20°`, `20°`, `40° ±1°` -> angle with unit "deg".
   - Angles never go through length unit conversion (mm/inch) and are never typed "linear"; "typ", "REF", "MAX" keep working.
   - Add negative tests: `450` (a real number) must stay a number when there is no angle evidence; `2X 45` without any degree evidence stays needs_review.

7. UI/REPORT: show ° in the overlay, table and Excel; angle rows get unit "deg", min/max in degrees; chamfers show "size x angle".

8. EVALUATE: run eval_detection (or scripts/eval_detection.py) on the development drawings before and after, both paths (text layer and forced OCR). Report value accuracy per drawing, and list every changed callout (before/after text and type). Rebuild the ground truth with the shared normalizer and list ground-truth entries that changed. Do not tune on held-out drawings. pytest -m "not needs_socket" must stay green except for tests whose expectation was wrong; list each such test and why. Commit on the current branch and STOP.
