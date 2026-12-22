"""Title-block parsing: units, sheet scale, projection, general tolerances, metadata.

The parser works on positioned text spans. A field is found by its label
("DWG NO", "SCALE", ...); its value is the text after the label in the same span,
or else the nearest span to the right on the same row or directly below.
When a label appears more than once, the hit nearest the bottom-right corner
(where title blocks live) wins.

Anything that cannot be determined is reported as a ``Flag`` instead of guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.models.drawing import Flag, GeneralTolerances, Page, Projection, TextSpan, TitleBlock, Units

NUM = r"(\d*\.?\d+)"
PM = "±"
MAX_VALUE_GAP_MM = 120.0  # label -> value distance in a title-block row


def normalise(text: str) -> str:
    t = text.replace("+/-", PM).replace("+-", PM).replace("±", PM)
    t = t.replace("–", "-").replace("−", "-")
    return re.sub(r"\s+", " ", t).strip()


@dataclass
class _Row:
    text: str
    spans: list[TextSpan]

    @property
    def x(self) -> float:
        return self.spans[0].bbox[0]

    @property
    def y(self) -> float:
        return self.spans[0].cy


def group_rows(spans: list[TextSpan]) -> list[_Row]:
    """Cluster horizontal spans into text rows (left-to-right, top-to-bottom).

    Spans on the same row are only merged when they are close (gap < 3 × font
    size), so separate title-block cells stay separate rows.
    """
    horiz = [s for s in spans if abs(s.angle) < 1.0]
    horiz.sort(key=lambda s: (round(s.cy, 1), s.bbox[0]))
    rows: list[list[TextSpan]] = []
    for s in sorted(horiz, key=lambda s: s.cy):
        tol = 0.5 * max(s.size, 1.0)
        placed = False
        for row in rows:
            last = row[-1]
            if abs(last.cy - s.cy) <= tol and 0 <= s.bbox[0] - last.bbox[2] <= 3 * max(s.size, 1.0):
                row.append(s)
                placed = True
                break
        if not placed:
            rows.append([s])
    for row in rows:
        row.sort(key=lambda s: s.bbox[0])
    return [_Row(normalise(" ".join(s.text for s in r)), r) for r in rows]


# Label patterns, anchored at the start of a span.
LABELS: dict[str, str] = {
    "title": r"TITLE\b(?!\s*BLOCK)",
    "drawing_number": r"(?:DWG\.?|DRAWING|DRG\.?|PART)\s*(?:NO\.?|NUMBER|#)",
    "revision": r"REV(?:ISION)?\b\.?",
    "scale": r"SCALE\b",
    "material": r"MAT(?:ERIA)?L\b",
    "finish": r"FINISH\b",
}
_ANY_LABEL = re.compile(r"^\s*(?:" + "|".join(LABELS.values()) + r"|SHEET|SIZE|DATE|DRAWN|CHECKED|APPROVED|WEIGHT|MASS)", re.I)


def _bottom_right_score(span: TextSpan, page: Page) -> float:
    return span.cx / max(page.width_mm, 1) + span.cy / max(page.height_mm, 1)


def find_field(page: Page, key: str, exclude: str | None = None) -> str | None:
    """Return the value of a labelled title-block field, or None."""
    label_re = re.compile(r"^\s*(?:" + LABELS[key] + r")\s*[:#.\-]?\s*", re.I)
    excl = re.compile(exclude, re.I) if exclude else None
    hits = []
    for s in page.texts:
        if abs(s.angle) >= 1.0:
            continue
        text = normalise(s.text)
        m = label_re.match(text)
        if not m or (excl and excl.search(text)):
            continue
        hits.append((s, text[m.end() :].strip()))
    hits.sort(key=lambda h: _bottom_right_score(h[0], page), reverse=True)
    for s, rest in hits:
        if rest:
            return rest
        nb = _neighbour_value(page, s)
        if nb:
            return nb
    return None


def _neighbour_value(page: Page, label: TextSpan) -> str | None:
    size = max(label.size, 1.0)
    best: tuple[float, str] | None = None
    for s in page.texts:
        if s is label or abs(s.angle) >= 1.0:
            continue
        text = normalise(s.text)
        if not text or _ANY_LABEL.match(text):
            continue
        dx = s.bbox[0] - label.bbox[2]
        dy = s.bbox[1] - label.bbox[3]
        if abs(s.cy - label.cy) <= 0.6 * size and -0.5 <= dx <= MAX_VALUE_GAP_MM:  # right, same row
            dist = dx
        elif (
            s.size > 1.3 * size
            and s.bbox[1] >= label.bbox[1] - 0.5
            and s.bbox[1] <= label.bbox[3] + 2 * size
            and label.bbox[0] - 1 <= s.bbox[0] <= label.bbox[2] + 12 * size
        ):
            # larger value text in the same cell, below and to the right of its label
            # ("TITLE:" over "IDLER PULLEY", "DRAWING NUMBER:" over a big number)
            dist = 1000 + max(0.0, s.bbox[1] - label.bbox[3]) + 0.02 * max(0.0, s.bbox[0] - label.bbox[2])
        elif -0.5 <= dy <= 4 * size and s.bbox[0] < label.bbox[2] + 2 * size and s.bbox[2] > label.bbox[0] - 2 * size:
            dist = 2000 + dy + 0.5  # below, overlapping horizontally
        else:
            continue
        if best is None or dist < best[0]:
            best = (dist, text)
    return best[1] if best else None


_REV_CODE = re.compile(r"^[A-Z]{1,2}\d{0,2}$")


def latest_revision(page: Page) -> str | None:
    """Latest entry of a revision table: the lowest code in the column under a 'REV' header."""
    best = None
    for h in page.texts:
        if normalise(h.text).upper().strip(" .:") not in ("REV", "REVISION", "REV."):
            continue
        # a table header has at least two revision codes stacked under it
        col = [
            s
            for s in page.texts
            if s is not h
            and s.cy > h.cy
            and abs(s.cx - h.cx) < 2 * h.size
            and _REV_CODE.match(normalise(s.text).strip())
            and s.cy - h.cy < 60 * h.size
        ]
        if len(col) >= 2:
            col.sort(key=lambda s: s.cy)
            # stop at the first big vertical gap (end of the table)
            run = [col[0]]
            for s in col[1:]:
                if s.cy - run[-1].cy > 3 * h.size:
                    break
                run.append(s)
            cand = normalise(run[-1].text).strip()
            if best is None or len(run) > best[0]:
                best = (len(run), cand)
    return best[1] if best else None


def parse_scale(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    m = re.search(NUM + r"\s*:\s*" + NUM, text)
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    return (a, b) if a > 0 and b > 0 else None


def parse_units(full_text: str) -> Units | None:
    t = full_text.upper()
    mm = re.search(r"\b(?:MM|MILLIMET(?:ER|RE)S?)\b", t)
    inch = re.search(r"\b(?:INCH(?:ES)?|INCHES)\b", t) or re.search(r"\bUNITS?\s*[:=]?\s*IN\b", t)
    if mm and not inch:
        return Units.MM
    if inch and not mm:
        return Units.INCH
    if mm and inch:
        # e.g. "DIMENSIONS IN MM [INCHES]": the first one mentioned near "DIMENSION" wins
        dm = re.search(r"DIMENSIONS?[^.\n]{0,40}?\b(MM|MILLIMET|INCH)", t)
        if dm:
            return Units.INCH if dm.group(1) == "INCH" else Units.MM
    return None


def parse_projection(full_text: str) -> Projection:
    t = full_text.upper()
    third = re.search(r"\b(?:THIRD|3RD)\s*[- ]?\s*ANGLE", t)
    first = re.search(r"\b(?:FIRST|1ST)\s*[- ]?\s*ANGLE", t)
    if third and not first:
        return Projection.THIRD_ANGLE
    if first and not third:
        return Projection.FIRST_ANGLE
    return Projection.UNKNOWN


_PLACE_WORDS = {"NO": 0, "ZERO": 0, "0": 0, "ONE": 1, "1": 1, "TWO": 2, "2": 2, "THREE": 3, "3": 3}


def parse_general_tolerances(rows: list[str]) -> GeneralTolerances:
    gt = GeneralTolerances()
    for raw in rows:
        row = normalise(raw).upper()
        found = False
        # X.XX ±0.05  /  .XX ±0.05  /  0.00 ±0.05
        for m in re.finditer(r"(?<![\w.])[X0]?\.([X0]+)\s*[:=]?\s*" + PM + r"\s*" + NUM, row):
            gt.linear[len(m.group(1))] = float(m.group(2))
            found = True
        # X ±0.5 (whole numbers)
        for m in re.finditer(r"(?<![\w.])[X0](?![\w.])\s*[:=]?\s*" + PM + r"\s*" + NUM, row):
            gt.linear.setdefault(0, float(m.group(1)))
            found = True
        # ONE PLACE DECIMAL ±0.1 / 2 DECIMALS ±0.05
        for m in re.finditer(
            r"\b(NO|ZERO|ONE|TWO|THREE|[0-3])\s*(?:PLACES?|DEC(?:IMAL)?S?)\b[^" + PM + r"\d]{0,20}" + PM + r"\s*" + NUM, row
        ):
            gt.linear[_PLACE_WORDS[m.group(1)]] = float(m.group(2))
            found = True
        # ANGULAR ±0.5°  /  ANGLES ±30'
        m = re.search(r"ANG(?:ULAR|LES?)\b[^" + PM + r"]{0,20}" + PM + r"\s*" + NUM + r"\s*(°|'|DEG)?", row)
        if m:
            val = float(m.group(1))
            gt.angular_deg = val / 60.0 if m.group(2) == "'" else val
            found = True
        if found:
            gt.text.append(raw)
    return gt


def parse_mass_kg(rows: list[str]) -> float | None:
    for row in rows:
        m = re.search(
            r"\b(?:MASS|WEIGHT|WT\.?)(?:\s+[A-Z]+){0,3}\s*[:=]?\s*" + NUM + r"\s*(KGS?|G|GMS?|GRAMS?|LBS?|LB)?\b", row.upper()
        )
        if m:
            v = float(m.group(1))
            unit = (m.group(2) or "KG").upper()
            if unit.startswith("G"):
                return v / 1000.0
            if unit.startswith("LB"):
                return v * 0.45359237
            return v
    return None


CONFIDENTIAL_WORDS = ("CONFIDENTIAL", "PROPRIETARY", "TRADE SECRET", "DO NOT DISCLOSE", "RESTRICTED")


def parse_title_block(page: Page) -> TitleBlock:
    rows = group_rows(page.texts)
    row_texts = [r.text for r in rows]
    full = "\n".join(row_texts)
    tb = TitleBlock()

    tb.title = find_field(page, "title")
    tb.drawing_number = find_field(page, "drawing_number")
    tb.revision = latest_revision(page) or find_field(page, "revision", exclude=r"REVISIONS?\b\s+(?:HISTORY|BLOCK)|DESCRIPTION")
    tb.material = find_field(page, "material")
    tb.finish = find_field(page, "finish")
    tb.sheet_scale = parse_scale(find_field(page, "scale", exclude=r"VIEW|DETAIL|SECT"))
    tb.mass_kg = parse_mass_kg(row_texts)
    tb.general_tolerances = parse_general_tolerances(row_texts)

    units = parse_units(full)
    if units is None:
        tb.units = Units.MM
        tb.flags.append(
            Flag(
                level="question", field="units", message="Units not stated on the drawing; assuming millimetres. Please confirm."
            )
        )
    else:
        tb.units = units

    tb.projection = parse_projection(full)
    if tb.projection == Projection.UNKNOWN:
        tb.flags.append(
            Flag(
                level="question",
                field="projection",
                message="Projection (first/third angle) not found in text. Please choose it.",
            )
        )
    if tb.sheet_scale is None:
        tb.flags.append(
            Flag(
                level="warning",
                field="scale",
                message="Sheet scale not found; dimensions will be used without a scale cross-check.",
            )
        )
    if not tb.drawing_number:
        tb.flags.append(Flag(level="info", field="drawing_number", message="Drawing number not found."))
    if not tb.general_tolerances.linear and tb.general_tolerances.angular_deg is None:
        if re.search(r"\b[0-3]\s*PLACES?\b|\bX\.XX?\b|TOLERANCES?\s+ON", upper := full.upper()):
            tb.flags.append(
                Flag(
                    level="warning",
                    field="general_tolerances",
                    message="General-tolerance labels found, but their values are drawn as graphics, not text; "
                    "read them from the sheet. (Every model dimension on a limit/± callout is unaffected.)",
                )
            )
        else:
            tb.flags.append(
                Flag(level="info", field="general_tolerances", message="No general tolerances found in the title block.")
            )

    upper = full.upper()
    tb.confidential_words = [w for w in CONFIDENTIAL_WORDS if w in upper]
    tb.confidential = bool(tb.confidential_words)
    return tb
