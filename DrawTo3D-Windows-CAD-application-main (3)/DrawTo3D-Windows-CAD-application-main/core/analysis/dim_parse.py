"""Dimension text parsing (spec 3.1 / 3.2) and collection of dimensions from a page.

``parse_dim_text`` understands one dimension or callout string:
    Ø25 / DIA 25 / R1.5 / SR4 / 4X R1.5 MIN / 8X 0.25 X 45° MAX / C1 / 1 X 45°
    25±0.1 / 25 +0.1/-0 / 25 +0.1 -0.05 / (10.5) / [30.48] basic / M8x1.25 / 4.0 MIN
    THRU, TYP, EQ SP, PCD / BC, MIN / MAX limits
``collect_dimensions`` finds dimension text on a page: combines stacked limit pairs,
joins split spans ("(" "10.5" ")"), and skips balloons, border zone marks, tables,
notes and the title block.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from core.models.dimension import DimKind, nominal_for_build
from core.models.drawing import Page, TextSpan

NUM = r"(\d+(?:\.\d*)?|\.\d+)"


def normalise(text: str) -> str:
    t = re.sub(r"\x01#", "±", text)  # symbol-font ± (CourierStd and similar)
    t = re.sub(r"[\x00-\x08]", "", t).upper().strip()  # symbol-font shift codes
    t = t.replace("⌀", "Ø").replace("ø", "Ø").replace("Φ", "Ø").replace("φ", "Ø")
    t = re.sub(r"(?<=\d)\s*\$", "°", t)  # some CAD fonts encode ° as $
    t = re.sub(r"(?<=\d)\s*DEG\b", "°", t)
    t = t.replace("+/-", "±").replace("+-", "±").replace("−", "-")
    t = re.sub(r"\bDIA\.?\s*", "Ø", t)
    t = re.sub(r"(\d)\s*(±\s*[\d.]+)\s*°", r"\1°\2", t)  # 20±0.5° -> 20°±0.5
    t = re.sub(r"°\s*(±\s*[\d.]+)\s*°", r"°\1", t)  # 20° ±0.5° -> 20°±0.5
    t = re.sub(r"(?<=\d),(?=\d{1,3}(?!\d))", ".", t)  # decimal comma (ISO/European drawings): 20,2 -> 20.2
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"^([^()]*\d[^()]*?)\s*\((\d+)\s*X\)$", r"\2X \1", t)  # "R0.5 (4X)" -> "4X R0.5"
    return t


@dataclass
class ParsedDim:
    kind: DimKind
    value: float | None = None
    upper: float | None = None  # absolute limits
    lower: float | None = None
    multiplier: int = 1
    is_reference: bool = False
    is_basic: bool = False
    limit_kind: str | None = None  # MIN | MAX
    angle_deg: float | None = None  # chamfer angle
    thread: str | None = None
    flags: list[str] = field(default_factory=list)
    words: str = ""  # remaining text (e.g. "THICKNESS")
    is_limit_pair: bool = False  # only the two limits are printed, no value
    chosen: float | None = None  # the user's value within the limits
    adjusted: float | None = None  # moved inside its limits so that the widths add up
    unclear: str = ""  # scans: why the number may be misread

    @property
    def build(self) -> float | None:
        """The size the model gets.  ``value`` stays the sheet's own and finds the matching feature."""
        return next((v for v in (self.chosen, self.adjusted) if v is not None), self.value)

    @property
    def tol_text(self) -> str:
        if self.upper is not None and self.lower is not None:
            return f"{self.lower:g} – {self.upper:g}"
        return ""


class NotADimension(ValueError):
    pass


_RE = re.compile(
    rf"""^
    (?:(?P<mult>\d+)X\s+)?                          # 4X  ("1 X 45°" is a chamfer, not 1×)
    (?P<ref>\()?\s*
    (?P<prefix>Ø|SR|R|M|C)?\s*                      # symbol
    (?P<val>{NUM})
    (?:\s*X\s*(?P<pitch_or_second>{NUM})\s*(?P<deg2>°)?)?   # 0.25 X 45° | M8X1.25
    \s*(?P<deg>°)?
    \s*(?:
        ±\s*(?P<pm>{NUM})
      | \+\s*(?P<plus>{NUM})\s*/?\s*-\s*(?P<minus>{NUM})
      | -\s*(?P<minus_only>{NUM})\s*/?\s*\+\s*(?P<plus2>{NUM})
    )?
    \s*(?P<ref_close>\))?
    (?:\s+(?P<rest>.*))?$""",
    re.X,
)

_SUFFIX_WORDS = {"MIN", "MAX", "TYP", "TYP.", "REF", "THRU", "EQ", "SP", "PCD", "BC", "B.C.", "BASIC", "PLACES"}


def parse_dim_text(text: str) -> ParsedDim:
    """Parse one dimension string. Raises NotADimension for anything else."""
    t = normalise(text)
    t = re.sub(r"^((?:\d+X\s*)?R[\d.]+)\s+R[\d.]+\s*(?:MIN|MAX)\.?$", r"\1", t)  # "R0.48 R0.40 MIN": basic size, then limit
    if re.fullmatch(r"\d\s+PLACES?", t):  # general-tolerance table: "2 PLACE"
        raise NotADimension(text)
    boxed = t.startswith("[") and t.endswith("]")
    if boxed:
        t = t[1:-1].strip()
    m = _RE.match(t)
    if not m:
        raise NotADimension(text)
    if re.match(r"0\d", m.group("val")):
        raise NotADimension(text)  # "C02", "07" are revision / zone marks, not values
    rest = (m.group("rest") or "").strip()
    words = [w.rstrip(".") if w.rstrip(".") in _SUFFIX_WORDS else w for w in rest.split()]  # "MIN." -> MIN
    if any(not (w in _SUFFIX_WORDS or re.fullmatch(r"[A-Z]+", w)) for w in words):
        raise NotADimension(text)
    if words and not any(w in _SUFFIX_WORDS for w in words) and len(words) > 3:
        raise NotADimension(text)

    val = float(m.group("val"))
    prefix = m.group("prefix")
    second = m.group("pitch_or_second")
    pd = ParsedDim(kind=DimKind.LINEAR, value=val)
    pd.multiplier = int(m.group("mult")) if m.group("mult") else 1
    pd.is_reference = bool(m.group("ref")) and bool(m.group("ref_close"))
    if bool(m.group("ref")) != bool(m.group("ref_close")):
        raise NotADimension(text)
    pd.is_basic = boxed or "BASIC" in words

    if prefix == "Ø":
        pd.kind = DimKind.DIAMETER
    elif prefix == "R":
        pd.kind = DimKind.RADIUS
    elif prefix == "SR":
        pd.kind = DimKind.SPHERICAL_RADIUS
    elif prefix == "M":
        pd.kind = DimKind.THREAD
        pd.thread = f"M{val:g}" + (f"x{float(second):g}" if second else "")
        pd.flags.append("Thread modelled as a plain hole at the nominal diameter; thread kept as metadata.")
    elif prefix == "C":
        pd.kind = DimKind.CHAMFER
        pd.angle_deg = 45.0
    if second is not None and prefix != "M":
        if m.group("deg2"):  # 0.25 X 45°
            pd.kind = DimKind.CHAMFER
            pd.angle_deg = float(second)
        else:
            raise NotADimension(text)  # "2 X 3" style is not a single dimension
    if m.group("deg") and pd.kind == DimKind.LINEAR:
        pd.kind = DimKind.ANGLE

    if m.group("pm"):
        tol = float(m.group("pm"))
        pd.upper, pd.lower = val + tol, val - tol
    elif m.group("plus"):
        pd.upper, pd.lower = val + float(m.group("plus")), val - float(m.group("minus"))
    elif m.group("minus_only"):
        pd.upper, pd.lower = val + float(m.group("plus2")), val - float(m.group("minus_only"))

    if "MIN" in words:
        pd.limit_kind = "MIN"
        pd.flags.append("MIN limit: built at the stated value. Please confirm.")
    if "MAX" in words:
        pd.limit_kind = "MAX"
        pd.flags.append("MAX limit: built at the stated value. Please confirm.")
    if pd.is_reference:
        pd.flags.append("Reference dimension: used for cross-checking only.")
    pd.words = " ".join(w for w in words if w not in ("MIN", "MAX"))
    return pd


def parse_limit_pair(upper_text: str, lower_text: str) -> ParsedDim:
    """Stacked limit dimension (e.g. 70.25 over 69.75). Nominal = middle of the band."""
    a = parse_dim_text(upper_text)
    b = parse_dim_text(lower_text)
    if a.value is None or b.value is None or a.upper is not None or b.upper is not None:
        raise NotADimension(f"{upper_text}/{lower_text}")
    hi, lo = max(a.value, b.value), min(a.value, b.value)
    if hi > 2 and lo < 0.5 * hi:  # two separate callouts above each other ("R0.5" over "79"), not limits
        raise NotADimension(f"{upper_text}/{lower_text}")
    kind = a.kind if a.kind != DimKind.LINEAR else b.kind
    if lo > 10 and hi - lo > 0.1 * hi and kind in (DimKind.LINEAR, DimKind.DIAMETER):  # "Ø79" above "Ø62.3"
        raise NotADimension(f"{upper_text}/{lower_text}")
    pd = ParsedDim(kind=kind, value=round((hi + lo) / 2, 9), upper=hi, lower=lo, multiplier=a.multiplier)
    pd.is_limit_pair = True
    return pd


# ----------------------------------------------------------------------------- page
@dataclass
class DimCandidate:
    parsed: ParsedDim
    raw: str
    bbox: tuple[float, float, float, float]
    spans: list[TextSpan]
    confidence: float


def _is_numeric_dim_like(text: str) -> bool:
    return bool(re.search(r"\d", text))


def _row_gap(last: TextSpan, s: TextSpan) -> float:
    """Largest gap that still joins two spans of one dimension.  After a count ("2x ") a Ø drawn
    as geometry sits in the gap, so allow room for it."""
    if re.search(r"\d+\s*[xX]\s*$", last.text):
        return 1.8 * max(s.size, 1)
    return 0.8 * max(s.size, 1)


def _row_merge(spans: list[TextSpan]) -> list[list[TextSpan]]:
    """Join spans on the same baseline that nearly touch ("(" "10.5" ")")."""
    spans = sorted(spans, key=lambda s: (round(s.cy, 1), s.bbox[0]))
    rows: list[list[TextSpan]] = []
    for s in sorted(spans, key=lambda s: s.bbox[0]):
        for row in rows:
            last = row[-1]
            if (
                abs(last.cy - s.cy) <= 0.3 * max(s.size, 1)
                and abs(last.angle - s.angle) < 1
                and -0.5 * max(s.size, 1) <= s.bbox[0] - last.bbox[2] <= _row_gap(last, s)
            ):
                row.append(s)
                break
        else:
            rows.append([s])
    return rows


def _bbox(spans: list[TextSpan]) -> tuple[float, float, float, float]:
    return (
        min(s.bbox[0] for s in spans),
        min(s.bbox[1] for s in spans),
        max(s.bbox[2] for s in spans),
        max(s.bbox[3] for s in spans),
    )


def _is_balloon(page: Page, bb: tuple[float, float, float, float], size: float) -> bool:
    """Callout balloons: curved (rounded) outline on both sides of the number."""
    cy = (bb[1] + bb[3]) / 2
    left = right = False
    for s in page.segments:
        if s.kind.value not in ("bezier", "arc", "circle"):
            continue
        xs = [p[0] for p in s.points]
        ys = [p[1] for p in s.points]
        if not (min(ys) - 1 <= cy <= max(ys) + 1) or max(ys) - min(ys) > 4 * size:
            continue
        if bb[0] - 3.5 * size <= max(xs) <= bb[0] + 0.5:
            left = True
        if bb[2] - 0.5 <= min(xs) <= bb[2] + 3.5 * size:
            right = True
        if left and right:
            return True
    return False


_SEG_BOXES: tuple | None = None  # (segment list, bounding boxes) of the page last searched


def _segs_in(page: Page, x0: float, y0: float, x1: float, y1: float):
    global _SEG_BOXES
    cache = _SEG_BOXES
    if cache is None or cache[0] is not page.segments or len(cache[1]) != len(page.segments):
        boxes = [
            (min(p[0] for p in s.points), min(p[1] for p in s.points), max(p[0] for p in s.points), max(p[1] for p in s.points))
            for s in page.segments
        ]
        cache = _SEG_BOXES = (page.segments, np.array(boxes, float).reshape(-1, 4))
    b = cache[1]
    for i in np.flatnonzero((b[:, 0] >= x0) & (b[:, 1] >= y0) & (b[:, 2] <= x1) & (b[:, 3] <= y1)):
        s = page.segments[i]
        yield s, [p[0] for p in s.points], [p[1] for p in s.points]


def _has_vector_diameter(page: Page, bb, size: float) -> bool:
    """Ø drawn as geometry (closed loop + diagonal stroke) just left of the text."""
    loop = slash = False
    for s, xs, ys in _segs_in(page, bb[0] - 1.6 * size, bb[1] - 0.3 * size, bb[0] + 0.3, bb[3] + 0.3 * size):
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        closed = (
            len(s.points) > 4 and abs(s.points[0][0] - s.points[-1][0]) < 0.05 and abs(s.points[0][1] - s.points[-1][1]) < 0.05
        )
        if (closed or s.kind.value in ("circle", "bezier")) and 0.4 * size < w < 1.2 * size and 0.4 * size < h < 1.2 * size:
            loop = True
        if len(s.points) == 2 and w > 0.3 * size and h > 0.6 * size:
            slash = True
    return loop and slash


def _has_vector_pm(page: Page, left: TextSpan, right: TextSpan) -> bool:
    """± drawn as strokes between two numbers: an upright crossed by one bar, with a second bar below."""
    z = max(right.size, 1)
    x0, x1 = left.bbox[2] - 0.5 * z, right.bbox[0] + 0.5 * z
    ups, bars = [], []
    for s, xs, ys in _segs_in(page, x0 - z, left.bbox[1] - 0.2 * z, x1 + z, left.bbox[3] + 0.2 * z):
        if len(s.points) != 2:
            continue
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if w < 0.05 and 0.3 * z < h < 1.1 * z and x0 <= xs[0] <= x1:
            ups.append((xs[0], min(ys), max(ys)))
        elif h < 0.05 and 0.2 * z < w < 1.1 * z:
            bars.append((min(xs), max(xs), ys[0]))
    for x, _y0, _y1 in ups:
        if len({round(b[2], 1) for b in bars if b[0] - 0.05 <= x <= b[1] + 0.05}) >= 2:
            return True
    return False


def _has_vector_degree(page: Page, bb, size: float) -> bool:
    """° drawn as a small circle at the top right of the number."""
    for s, xs, ys in _segs_in(page, bb[2] - 0.1 * size, bb[1] - 0.4 * size, bb[2] + 0.9 * size, bb[1] + 0.6 * size):
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        closed = (
            len(s.points) > 4 and abs(s.points[0][0] - s.points[-1][0]) < 0.05 and abs(s.points[0][1] - s.points[-1][1]) < 0.05
        )
        if (closed or s.kind.value in ("circle", "bezier")) and 0.12 * size < w < 0.6 * size and 0.12 * size < h < 0.6 * size:
            return True
    return False


def _has_box(page: Page, bb, size: float) -> bool:
    """Basic dimension: a rectangle tightly framing the text."""
    pad = 0.8 * size
    hs = vs = 0
    for s, xs, ys in _segs_in(page, bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad):
        if len(s.points) != 2:
            continue
        if max(ys) - min(ys) < 0.05 and max(xs) - min(xs) > 0.9 * (bb[2] - bb[0]):
            hs += 1
        if max(xs) - min(xs) < 0.05 and max(ys) - min(ys) > 0.9 * (bb[3] - bb[1]):
            vs += 1
    return hs >= 2 and vs >= 2


def _is_surface_finish(page: Page, bb, size: float) -> bool:
    """Roughness value sitting on a check-mark (two strokes meeting at a point below the text)."""
    ends = []
    for s, xs, ys in _segs_in(page, bb[0] - size, bb[1], bb[2] + 2 * size, bb[3] + 2 * size):
        if len(s.points) == 2 and max(ys) - min(ys) > 0.5 * size and max(xs) - min(xs) > 0.3 * size:
            ends.append(max(s.points, key=lambda p: p[1]))
    near = 0.5 if page.scanned else 0.05
    return any(abs(a[0] - b[0]) < near and abs(a[1] - b[1]) < near for i, a in enumerate(ends) for b in ends[i + 1 :])


def _finish(page: Page, pd: ParsedDim, bb, size: float) -> ParsedDim | None:
    if pd.kind == DimKind.LINEAR and _has_vector_diameter(page, bb, size):
        pd.kind = DimKind.DIAMETER
    if _has_box(page, bb, size):
        pd.is_basic = True
    return pd


def collect_dimensions(
    page: Page, exclude_boxes: list[tuple[float, float, float, float]] | None = None, margin: float = 15.0
) -> list[DimCandidate]:
    """All dimensions of a sheet.  Sideways text is read with the sheet turned, so stacked tolerances and
    signs drawn as lines (Ø, ±, °) are found there just as in upright text."""
    up = [t for t in page.texts if abs(t.angle - 90) < 1]
    down = [t for t in page.texts if abs(t.angle + 90) < 1]
    if not up and not down:
        return _collect(page, exclude_boxes, margin)
    turned = {id(t) for t in up + down}
    out = _collect(page.model_copy(update={"texts": [t for t in page.texts if id(t) not in turned]}), exclude_boxes, margin)
    W, H = page.width_mm, page.height_mm
    for texts, go, back in (
        (up, lambda x, y: (H - y, x), lambda x, y: (y, H - x)),
        (down, lambda x, y: (y, W - x), lambda x, y: (W - y, x)),
    ):
        if not any(re.search(r"\d", t.text) for t in texts):
            continue

        def box(bb, f):
            (xa, ya), (xb, yb) = f(bb[0], bb[1]), f(bb[2], bb[3])
            return min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)

        spans = [t.model_copy(update={"bbox": box(t.bbox, go), "origin": go(*t.origin), "angle": 0.0}) for t in texts]
        original = {id(s): t for s, t in zip(spans, texts, strict=True)}
        near = [box((b[0] - 12, b[1] - 12, b[2] + 12, b[3] + 12), lambda x, y: (x, y)) for b in (t.bbox for t in texts)]
        segs = []
        for s in page.segments:
            x0, x1 = min(p[0] for p in s.points), max(p[0] for p in s.points)
            y0, y1 = min(p[1] for p in s.points), max(p[1] for p in s.points)
            if any(x0 <= n[2] and x1 >= n[0] and y0 <= n[3] and y1 >= n[1] for n in near):
                segs.append(s.model_copy(update={"points": [go(*p) for p in s.points]}))
        side = page.model_copy(update={"texts": spans, "segments": segs, "width_mm": H, "height_mm": W})
        for d in _collect(side, [box(b, go) for b in exclude_boxes or []], margin):
            d.bbox, d.spans = box(d.bbox, back), [original.get(id(s), s) for s in d.spans]
            out.append(d)
    return out


def _collect(
    page: Page, exclude_boxes: list[tuple[float, float, float, float]] | None = None, margin: float = 15.0
) -> list[DimCandidate]:
    exclude_boxes = exclude_boxes or []

    def excluded(bb) -> bool:
        if bb[0] < margin or bb[1] < margin or bb[2] > page.width_mm - margin or bb[3] > page.height_mm - margin:
            return True
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in exclude_boxes)

    rows = _row_merge([s for s in page.texts if s.text.strip()])
    items = []
    for row in rows:
        text = "".join(
            (
                " "
                if k
                and (
                    row[k].bbox[0] - row[k - 1].bbox[2] > 0.1 * row[k].size
                    or s.text[:1].isspace()
                    or row[k - 1].text[-1:].isspace()
                )
                else ""
            )
            + (
                "±"
                if k
                and re.match(r"\d", s.text.strip())
                and re.search(r"\d$", row[k - 1].text.strip())
                and _has_vector_pm(page, row[k - 1], s)
                else ""
            )
            + ("Ø" if k and re.match(r"\d", s.text.strip()) and _has_vector_diameter(page, s.bbox, s.size) else "")
            + s.text.strip().replace("\x01#", "±")
            + ("°" if re.search(r"\d$", s.text.strip()) and _has_vector_degree(page, s.bbox, s.size) else "")
            for k, s in enumerate(row)
        )
        text = re.sub(r"(?<=\d)\$", "°", re.sub(r"[\x00-\x08]", "", text)).strip()
        items.append((re.sub(r"°\s*[$°]", "°", text), row))  # ° found both as a glyph and as a drawn circle
    used: set[int] = set()
    out: list[DimCandidate] = []

    # value followed by stacked deviations ("39.96" then "+0.02" over "-0.01", or "24.44" then "0" over "-0.5")
    dev_re = re.compile(r"^[+\-]?\s*(?:\d+(?:\.\d*)?|\.\d+)°?$")
    for i, (ti, ri) in enumerate(items):
        if i in used or not _is_numeric_dim_like(ti) or dev_re.match(ti.replace(" ", "")) and ti.strip()[:1] in "+-":
            continue
        bi = _bbox(ri)
        size = ri[0].size
        right = [
            (j, tj, _bbox(rj))
            for j, (tj, rj) in enumerate(items)
            if j != i
            and j not in used
            and dev_re.match(tj.replace(" ", ""))
            and -0.3 * size <= _bbox(rj)[0] - bi[2] <= 1.2 * size
            and abs(rj[0].size - size) <= 0.3 * size
        ]
        tops = [r for r in right if r[2][1] < bi[1] and bi[1] - r[2][1] < 0.9 * size]
        bots = [r for r in right if r[2][1] > bi[1] and r[2][1] - bi[1] < 0.9 * size]
        if not tops or not bots:
            continue
        top, bot = min(tops, key=lambda r: bi[1] - r[2][1]), min(bots, key=lambda r: r[2][1] - bi[1])
        try:
            base = parse_dim_text(ti)
            up = float(top[1].replace(" ", "").rstrip("°"))
            lo = float(bot[1].replace(" ", "").rstrip("°"))
        except (NotADimension, ValueError):
            continue
        if base.value is None or base.upper is not None or up < lo:
            continue
        hi_v, lo_v = base.value + up, base.value + lo
        base.upper, base.lower, base.value = hi_v, lo_v, nominal_for_build(base.value, hi_v, lo_v)
        if (top[1] + bot[1]).count("°") and base.kind == DimKind.LINEAR:
            base.kind = DimKind.ANGLE
        bb = (bi[0], min(bi[1], top[2][1]), max(top[2][2], bot[2][2]), max(bi[3], bot[2][3]))
        if excluded(bb):
            continue
        _finish(page, base, bb, size)
        out.append(
            DimCandidate(base, f"{ti} {top[1].strip()}/{bot[1].strip()}", bb, ri + items[top[0]][1] + items[bot[0]][1], 0.95)
        )
        used.update((i, top[0], bot[0]))

    # stacked limit pairs: same left edge (or same right edge), same size, one line apart
    for i, (ti, ri) in enumerate(items):
        if i in used or not _is_numeric_dim_like(ti):
            continue
        bi = _bbox(ri)
        for j, (tj, rj) in enumerate(items):
            if j == i or j in used:
                continue
            bj = _bbox(rj)
            size = ri[0].size
            if abs(rj[0].size - size) > (0.14 if page.scanned else 0.05) * size or not (0.5 * size < bj[1] - bi[1] < 1.8 * size):
                continue
            if abs(bj[0] - bi[0]) > 0.4 * size and abs(bj[2] - bi[2]) > 0.4 * size:
                continue
            try:
                pd = parse_limit_pair(ti, tj)
            except NotADimension:
                continue
            bb = (min(bi[0], bj[0]), bi[1], max(bi[2], bj[2]), bj[3])
            if excluded(bb) or (pd.upper.is_integer() and pd.lower.is_integer() and "." not in ti + tj):
                continue  # integer pairs are balloon / item numbers, not limit dimensions
            raw = f"{ti}/{tj}"
            mid = (bb[1] + bb[3]) / 2
            for k, (tk, rk) in enumerate(items):  # "4X R" to the left, "X 45°" to the right of the pair
                bk = _bbox(rk)
                if k in (i, j) or k in used or abs((bk[1] + bk[3]) / 2 - mid) > 0.5 * size:
                    continue
                nk = normalise(tk)
                m = re.fullmatch(r"(?:(\d+)\s*X)?\s*(Ø|R)?", nk)
                if m and nk and -0.5 * size <= bi[0] - bk[2] <= 1.8 * size:
                    pd.multiplier = int(m.group(1) or pd.multiplier)
                    if m.group(2):
                        pd.kind = DimKind.RADIUS if m.group(2) == "R" else DimKind.DIAMETER
                    raw = f"{tk.strip()} {raw}"
                    used.add(k)
                m = re.fullmatch(r"X\s*(\d+(?:\.\d+)?)\s*°", nk)
                if m and -0.5 * size <= bk[0] - bb[2] <= 1.8 * size:
                    pd.kind, pd.angle_deg = DimKind.CHAMFER, float(m.group(1))
                    raw = f"{raw} {tk.strip()}"
                    used.add(k)
            _finish(page, pd, bb, size)
            out.append(DimCandidate(pd, raw, bb, ri + rj, 0.95))
            used.update((i, j))
            break

    for i, (t, row) in enumerate(items):
        if i in used or not _is_numeric_dim_like(t):
            continue
        bb = _bbox(row)
        if excluded(bb):
            continue
        if row[0].enclosed and re.fullmatch(r"Ø?\s*\d*\.\d+(\s+[A-Z])+", t.strip()):
            continue  # "0.13 A": a form / position tolerance frame, not a size
        # A dimension string is short; let the next row add words ("4.0 MIN THICKNESS").
        try:
            pd = parse_dim_text(t)
        except NotADimension:
            continue
        size = row[0].size
        if (
            pd.kind == DimKind.LINEAR
            and pd.upper is None
            and not pd.is_reference
            and float(pd.value).is_integer()
            and "." not in t
        ):
            if _is_balloon(page, bb, size) or (row[0].enclosed and not _has_box(page, bb, size)):
                continue
        if pd.kind == DimKind.LINEAR and pd.upper is None and _is_surface_finish(page, bb, size):
            continue
        _finish(page, pd, bb, size)
        conf = 0.85 if pd.upper is not None or pd.kind != DimKind.LINEAR or pd.multiplier > 1 else 0.7
        out.append(DimCandidate(pd, t, bb, row, conf))
    return out
