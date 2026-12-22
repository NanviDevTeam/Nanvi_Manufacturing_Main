"""Direct vector-PDF -> Shapely section polygon -> weighted least-squares dimension solver -> exact revolved profile.

Adapts DrawTo3D's core accuracy engine directly into this repository using:
- PyMuPDF ``rawdict`` + ``page.rotation_matrix`` + CAD symbol-font decoding
- Shapely ``polygonize`` / ``unary_union`` / ``STRtree`` (via ``hatch_section.py``)
- NumPy weighted least-squares solving (``HARD = 1e4`` for printed dimensions,
  ``1.0`` for measured geometry only where undimensioned)
- Exact analytic ``line`` + ``arc`` (``threePointArc``) half-profile segments
  for ``inspection.build3d._build_revolved_from_segments_cadquery``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import polygonize, unary_union

from .hatch_section import extract_hatched_material_polygons, find_mirrored_section_pairs
from .pdf_vector_extract import PT_TO_MM, _extract_vector_paths_pt, _VectorSymbolDetector, decode_cad_symbol_text

logger = logging.getLogger(__name__)

_NUM_RE = r"(\d+(?:\.\d*)?|\.\d+)"
_SCALE_RE = re.compile(r"\bSCALE\s*[:=]?\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_DIM_RE = re.compile(
    rf"""^
    (?:(?P<mult>\d+)\s*[xX×]\s+)?
    (?P<ref>\()?\s*
    (?P<prefix>Ø|SR|R|M|C)?\s*
    (?P<val>{_NUM_RE})
    (?:\s*[xX×]\s*(?P<second>{_NUM_RE})\s*(?P<deg2>°)?)?
    \s*(?P<deg>°)?
    \s*(?:
        ±\s*(?P<pm>{_NUM_RE})
      | \+\s*(?P<plus>{_NUM_RE})\s*/?\s*-\s*(?P<minus>{_NUM_RE})
      | -\s*(?P<minus2>{_NUM_RE})\s*/?\s*\+\s*(?P<plus2>{_NUM_RE})
    )?
    \s*(?P<ref_close>\))?
    (?:\s+(?P<rest>.*))?$""",
    re.VERBOSE,
)
_SUFFIX_WORDS = {"MIN", "MAX", "TYP", "REF", "THRU", "EQ", "SP", "BASIC"}


@dataclass
class _SpanMM:
    text: str
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in sheet mm
    size: float
    angle: float

    @property
    def cy(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])


@dataclass
class _DimItem:
    kind: str  # diameter | linear | radius | chamfer | angle
    value: float  # nominal / mid-band value used for matching & solving
    raw: str
    bbox: tuple[float, float, float, float]
    multiplier: int = 1
    lower: Optional[float] = None
    upper: Optional[float] = None
    angle_deg: Optional[float] = None
    is_reference: bool = False
    is_limit_pair: bool = False
    confidence: float = 0.8


@dataclass
class _Corner:
    kind: str = "sharp"  # sharp | chamfer | fillet
    size: float = 0.0
    measured: float = 0.0
    angle_deg: float = 45.0


@dataclass
class _MainSide:
    orient: str  # axial | radial | slanted
    p0: tuple[float, float]  # (z, r) measured
    p1: tuple[float, float]
    level: int = -1


def _parse_single_dim(text: str) -> Optional[_DimItem]:
    t = decode_cad_symbol_text(text).upper().strip()
    t = t.replace("+/-", "±").replace("+-", "±")
    t = re.sub(r"\bDIA\.?\s*", "Ø", t)
    t = re.sub(r"(?<=\d),(?=\d{1,3}(?!\d))", ".", t)
    t = re.sub(r"\s+", " ", t)
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1].strip()
    m = _DIM_RE.match(t)
    if not m:
        return None
    if re.match(r"^0\d", m.group("val")):
        return None
    rest = (m.group("rest") or "").strip()
    if rest:
        words = [w.rstrip(".") for w in rest.split()]
        if any(w not in _SUFFIX_WORDS for w in words):
            return None
    if bool(m.group("ref")) != bool(m.group("ref_close")):
        return None

    val = float(m.group("val"))
    prefix = m.group("prefix")
    second = m.group("second")
    mult = int(m.group("mult")) if m.group("mult") else 1
    is_ref = bool(m.group("ref") and m.group("ref_close"))
    kind = "linear"
    angle_deg = None

    if prefix == "Ø":
        kind = "diameter"
    elif prefix in ("R", "SR"):
        kind = "radius"
    elif prefix == "C":
        kind = "chamfer"
        angle_deg = 45.0
    elif prefix == "M":
        return None  # thread callouts handled separately

    if second is not None:
        if m.group("deg2"):
            kind = "chamfer"
            angle_deg = float(second)
        else:
            return None
    if m.group("deg") and kind == "linear":
        kind = "angle"

    upper = lower = None
    conf = 0.72
    if m.group("pm"):
        tol = float(m.group("pm"))
        upper, lower = val + tol, val - tol
        conf = 0.90
    elif m.group("plus"):
        upper, lower = val + float(m.group("plus")), val - float(m.group("minus"))
        conf = 0.90
    elif m.group("minus2"):
        upper, lower = val + float(m.group("plus2")), val - float(m.group("minus2"))
        conf = 0.90
    elif kind != "linear" or mult > 1:
        conf = 0.85

    return _DimItem(
        kind=kind,
        value=val,
        raw=t,
        bbox=(0.0, 0.0, 0.0, 0.0),
        multiplier=mult,
        lower=lower,
        upper=upper,
        angle_deg=angle_deg,
        is_reference=is_ref,
        confidence=conf,
    )


def _extract_spans_and_segments_mm(page: Any) -> tuple[list[_SpanMM], list[dict[str, Any]], float, Optional[str]]:
    """Extract PDF spans and paths in exact rotated sheet millimetres plus sheet scale & material."""
    mat = page.rotation_matrix
    paths_pt = _extract_vector_paths_pt(page, mat)
    sym_det = _VectorSymbolDetector(paths_pt)

    raw = page.get_text("rawdict") or {}
    spans_mm: list[_SpanMM] = []
    balloon_bboxes_mm: list[tuple[float, float, float, float]] = []
    import pymupdf as fitz  # type: ignore

    for block in raw.get("blocks") or []:
        if block.get("type") != 0:
            continue
        for line in block.get("lines") or []:
            cos_v, sin_v = line.get("dir", (1.0, 0.0))
            angle = round(math.degrees(math.atan2(-float(sin_v), float(cos_v))), 2) + 0.0
            for sp in line.get("spans") or []:
                text = decode_cad_symbol_text("".join(str(ch.get("c") or "") for ch in sp.get("chars") or []))
                if not text.strip():
                    continue
                r_pt = fitz.Rect(sp["bbox"]) * mat
                bb_pt = (float(r_pt.x0), float(r_pt.y0), float(r_pt.x1), float(r_pt.y1))
                sz_pt = float(sp.get("size") or 0.0)
                t_strip = text.strip()
                if abs(angle) < 1.5 and re.fullmatch(r"\d{1,3}", t_strip) and paths_pt:
                    if sym_det.is_balloon(bb_pt, max(sz_pt, 2.0)):
                        balloon_bboxes_mm.append((bb_pt[0] * PT_TO_MM, bb_pt[1] * PT_TO_MM, bb_pt[2] * PT_TO_MM, bb_pt[3] * PT_TO_MM))
                        continue
                if abs(angle) < 1.5 and any(ch.isdigit() for ch in text) and paths_pt:
                    if re.match(r"^\d", t_strip) and not t_strip.startswith("Ø") and sym_det.has_vector_diameter(bb_pt, max(sz_pt, 2.0)):
                        text = f"Ø{t_strip}"
                    if re.search(r"\d$", t_strip) and not t_strip.endswith("°") and sym_det.has_vector_degree(bb_pt, max(sz_pt, 2.0)):
                        text = f"{t_strip}°"
                spans_mm.append(
                    _SpanMM(
                        text=text,
                        bbox=(bb_pt[0] * PT_TO_MM, bb_pt[1] * PT_TO_MM, bb_pt[2] * PT_TO_MM, bb_pt[3] * PT_TO_MM),
                        size=max(sz_pt * PT_TO_MM, 0.5),
                        angle=angle,
                    )
                )

    paths_mm = [
        {
            "kind": p["kind"],
            "points": [(x * PT_TO_MM, y * PT_TO_MM) for x, y in p["points"]],
            "width": p["width"] * PT_TO_MM,
            "dashed": p["dashed"],
        }
        for p in paths_pt
    ]

    full_txt = " ".join(s.text for s in spans_mm)
    page_w_mm = float(page.rect.width) * PT_TO_MM
    page_h_mm = float(page.rect.height) * PT_TO_MM

    # Prefer the title-block SCALE field (bottom-right corner) so DETAIL / VIEW IN CIRCLE scales
    # like "DETAIL-B SCALE:5:1" never hijack the main sheet scale!
    sheet_scale = 1.0
    found_tb_scale = False
    scale_labels = [
        s for s in spans_mm
        if s.bbox[0] >= 0.60 * page_w_mm
        and s.bbox[1] >= 0.70 * page_h_mm
        and re.search(r"\bSCALE\b", s.text, re.IGNORECASE)
    ]
    scale_labels.sort(key=lambda s: (s.bbox[0] + s.bbox[1]), reverse=True)
    for lbl in scale_labels:
        m_in = re.search(r"(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", lbl.text)
        if m_in:
            a, b = float(m_in.group(1)), float(m_in.group(2))
            if a > 0 and b > 0:
                sheet_scale = a / b
                found_tb_scale = True
                break
        # Check nearest span to the right on the same row or directly below (handles ":2:1" / "1:1" / "2:1")
        best_nb: Optional[tuple[float, float]] = None
        for nb in spans_mm:
            if nb is lbl:
                continue
            m_nb = re.search(r"(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", nb.text)
            if not m_nb:
                continue
            a, b = float(m_nb.group(1)), float(m_nb.group(2))
            if a <= 0 or b <= 0:
                continue
            dx = nb.bbox[0] - lbl.bbox[2]
            dy = nb.bbox[1] - lbl.bbox[3]
            if abs(nb.cy - lbl.cy) <= max(4.0, lbl.size * 1.2) and -2.0 <= dx <= 80.0:
                dist = abs(dx)
            elif -2.0 <= dy <= 18.0 and abs(nb.bbox[0] - lbl.bbox[0]) <= 35.0:
                dist = 100.0 + abs(dy)
            else:
                continue
            if best_nb is None or dist < best_nb[0]:
                best_nb = (dist, a / b)
        if best_nb is not None:
            sheet_scale = best_nb[1]
            found_tb_scale = True
            break

    if not found_tb_scale:
        # Fallback: ignore SCALE text immediately near DETAIL / VIEW IN CIRCLE
        for s in spans_mm:
            if re.search(r"\b(?:DETAIL|CIRCLE)\b", s.text, re.IGNORECASE):
                continue
            m_sc = _SCALE_RE.search(s.text)
            if m_sc:
                a, b = float(m_sc.group(1)), float(m_sc.group(2))
                if a > 0 and b > 0:
                    sheet_scale = a / b
                    break

    material = None
    m_mat = re.search(r"\bMAT(?:ERIA)?L\s*[:=]?\s*([A-Z0-9][A-Z0-9\s\-/]{2,28})", full_txt.upper())
    if m_mat:
        material = m_mat.group(1).strip()

    return spans_mm, paths_mm, sheet_scale, material


def _collect_dims_mm(
    spans: Sequence[_SpanMM],
    page_w_mm: float,
    page_h_mm: float,
    view_bbox: tuple[float, float, float, float],
) -> list[_DimItem]:
    """Merge row spans & stacked limit pairs, collecting dimensions near the section view."""
    # Group horizontal spans sharing a baseline
    horiz = sorted([s for s in spans if abs(s.angle) < 1.5], key=lambda s: (round(s.cy, 1), s.bbox[0]))
    rows: list[list[_SpanMM]] = []
    for s in sorted(horiz, key=lambda item: item.bbox[0]):
        placed = False
        for row in rows:
            last = row[-1]
            gap = s.bbox[0] - last.bbox[2]
            max_gap = 1.8 * s.size if re.search(r"\d+\s*[xX×]\s*$", last.text.strip()) else 0.85 * s.size
            if abs(last.cy - s.cy) <= 0.35 * max(last.size, s.size) and -0.5 * s.size <= gap <= max_gap:
                row.append(s)
                placed = True
                break
        if not placed:
            rows.append([s])

    items: list[tuple[str, tuple[float, float, float, float], float]] = []
    for row in rows:
        row.sort(key=lambda item: item.bbox[0])
        txt = " ".join(s.text.strip() for s in row).strip()
        bb = (
            min(s.bbox[0] for s in row),
            min(s.bbox[1] for s in row),
            max(s.bbox[2] for s in row),
            max(s.bbox[3] for s in row),
        )
        items.append((txt, bb, float(row[0].size)))

    def near_view(bb: tuple[float, float, float, float]) -> bool:
        if bb[0] < 8 or bb[1] < 8 or bb[2] > page_w_mm - 8 or bb[3] > page_h_mm - 8:
            return False
        dx = max(view_bbox[0] - bb[2], bb[0] - view_bbox[2], 0.0)
        dy = max(view_bbox[1] - bb[3], bb[1] - view_bbox[3], 0.0)
        return math.hypot(dx, dy) <= max(45.0, 0.22 * page_w_mm)

    used: set[int] = set()
    dims: list[_DimItem] = []

    # 1) Stacked limit pairs (e.g. "40.1" above "39.9", "30.2" above "29.8")
    for i, (ti, bi, si) in enumerate(items):
        if i in used or not any(ch.isdigit() for ch in ti):
            continue
        pa = _parse_single_dim(ti)
        if pa is None or pa.upper is not None:
            continue
        for j, (tj, bj, sj) in enumerate(items):
            if j == i or j in used or abs(sj - si) > 0.1 * si:
                continue
            if not (0.45 * si < bj[1] - bi[1] < 1.9 * si):
                continue
            if abs(bj[0] - bi[0]) > 0.55 * si and abs(bj[2] - bi[2]) > 0.55 * si:
                continue
            pb = _parse_single_dim(tj)
            if pb is None or pb.upper is not None:
                continue
            hi, lo = max(pa.value, pb.value), min(pa.value, pb.value)
            if hi > 2 and lo < 0.5 * hi:
                continue
            if "." not in ti + tj and float(hi).is_integer() and float(lo).is_integer():
                continue
            kind = pa.kind if pa.kind != "linear" else pb.kind
            if lo > 10 and (hi - lo) > 0.12 * hi and kind in ("linear", "diameter"):
                continue
            bb = (min(bi[0], bj[0]), bi[1], max(bi[2], bj[2]), bj[3])
            if not near_view(bb):
                continue
            mult = max(pa.multiplier, pb.multiplier)
            angle_deg = None
            raw_pair = f"{ti}/{tj}"
            mid_y = 0.5 * (bb[1] + bb[3])
            # Attach adjacent "4X R", "2X", "Ø" prefix on the left and "X 45°" suffix on the right
            # (e.g. "2X 11.83/11.57", "4X R0.75/0.25", "1.00/0.75 X 45°")
            for k, (tk, bk, _sk) in enumerate(items):
                if k in (i, j) or k in used or abs(0.5 * (bk[1] + bk[3]) - mid_y) > 0.6 * si:
                    continue
                nk = decode_cad_symbol_text(tk).upper().strip()
                m_pre = re.fullmatch(r"(?:(\d+)\s*[xX×])?\s*(Ø|R)?", nk)
                if m_pre and nk and -0.6 * si <= bi[0] - bk[2] <= 2.2 * si:
                    if m_pre.group(1):
                        mult = int(m_pre.group(1))
                    if m_pre.group(2) == "R":
                        kind = "radius"
                    elif m_pre.group(2) == "Ø":
                        kind = "diameter"
                    raw_pair = f"{nk} {raw_pair}"
                    used.add(k)
                    continue
                m_suf = re.fullmatch(r"[xX×]\s*(\d+(?:\.\d+)?)\s*°?", nk)
                if m_suf and -0.6 * si <= bk[0] - bb[2] <= 2.2 * si:
                    kind = "chamfer"
                    angle_deg = float(m_suf.group(1))
                    raw_pair = f"{raw_pair} {nk}"
                    used.add(k)
            dims.append(
                _DimItem(
                    kind=kind,
                    value=round(0.5 * (hi + lo), 6),
                    raw=raw_pair,
                    bbox=bb,
                    multiplier=mult,
                    lower=lo,
                    upper=hi,
                    angle_deg=angle_deg,
                    is_limit_pair=True,
                    confidence=0.95,
                )
            )
            used.update((i, j))
            break

    # 2) Stacked unilateral/bilateral deviations right of a nominal (e.g. "24.44" with "+0" / "-0.5")
    dev_re = re.compile(r"^[+\-]?\s*(?:\d+(?:\.\d*)?|\.\d+)°?$")
    for i, (ti, bi, si) in enumerate(items):
        if i in used or not any(ch.isdigit() for ch in ti):
            continue
        if dev_re.match(ti.replace(" ", "")) and ti.strip()[:1] in "+-":
            continue
        base = _parse_single_dim(ti)
        if base is None or base.upper is not None:
            continue
        right = [
            (j, tj, bj)
            for j, (tj, bj, sj) in enumerate(items)
            if j != i
            and j not in used
            and dev_re.match(tj.replace(" ", ""))
            and -0.3 * si <= bj[0] - bi[2] <= 1.3 * si
            and abs(sj - si) <= 0.35 * si
        ]
        tops = [r for r in right if r[2][1] < bi[1] and bi[1] - r[2][1] < 0.95 * si]
        bots = [r for r in right if r[2][1] > bi[1] and r[2][1] - bi[1] < 0.95 * si]
        if not tops or not bots:
            continue
        top = min(tops, key=lambda r: bi[1] - r[2][1])
        bot = min(bots, key=lambda r: r[2][1] - bi[1])
        try:
            up = float(top[1].replace(" ", "").rstrip("°"))
            lo = float(bot[1].replace(" ", "").rstrip("°"))
        except ValueError:
            continue
        if up < lo:
            continue
        bb = (bi[0], min(bi[1], top[2][1]), max(top[2][2], bot[2][2]), max(bi[3], bot[2][3]))
        if not near_view(bb):
            continue
        base.upper = base.value + up
        base.lower = base.value + lo
        base.raw = f"{ti} {top[1].strip()}/{bot[1].strip()}"
        base.bbox = bb
        base.confidence = 0.95
        dims.append(base)
        used.update((i, top[0], bot[0]))

    # 3) Remaining standalone dimension strings
    for i, (ti, bi, _si) in enumerate(items):
        if i in used or not any(ch.isdigit() for ch in ti) or not near_view(bi):
            continue
        pd = _parse_single_dim(ti)
        if pd is None:
            continue
        pd.bbox = bi
        dims.append(pd)
    return dims


def _circle_fit_radius(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c = sol
        return float(math.sqrt(max(1e-9, c + cx * cx + cy * cy)))
    except Exception:
        return 0.0


def _split_ring_into_sides_and_corners(poly: Polygon, scale: float) -> tuple[list[_MainSide], list[_Corner]]:
    """Decompose a CCW (z, r) half-profile polygon into straight main sides + corner treatments."""
    coords = list(poly.exterior.coords)
    if not poly.exterior.is_ccw:
        coords = list(reversed(coords))
    pts = np.asarray(coords[:-1], dtype=np.float64)

    # Strip collinear vertices
    keep: list[np.ndarray] = []
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        u, v = b - a, c - b
        denom = max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
        if abs(float(u[0] * v[1] - u[1] * v[0])) / denom > 2e-3:
            keep.append(b)
    if len(keep) < 3:
        return [], []
    pts = np.asarray(keep, dtype=np.float64)
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    lens = [float(np.linalg.norm(b - a)) for a, b in edges]
    turns = []
    for i in range(n):
        u = edges[i - 1][1] - edges[i - 1][0]
        v = edges[i][1] - edges[i][0]
        turns.append(math.degrees(math.atan2(float(u[0] * v[1] - u[1] * v[0]), float(u @ v))))

    # Group short consecutive edges with small same-sign turns into arc fillet chains
    short_len = 1.2 / max(scale, 0.1) + 0.65
    in_arc = [False] * n
    for i in range(n):
        j = (i + 1) % n
        if lens[i] < short_len and lens[j] < short_len and 0.5 < abs(turns[j]) < 35.0 and 0.4 < lens[i] / max(lens[j], 1e-9) < 2.5:
            in_arc[i] = in_arc[j] = True

    start = next((i for i in range(n) if not in_arc[i]), 0)
    order = [(start + k) % n for k in range(n)]
    prims: list[tuple[Any, ...]] = []
    k = 0
    while k < n:
        i = order[k]
        if in_arc[i]:
            run = [i]
            sign = 0.0
            while (
                k + 1 < n
                and in_arc[order[k + 1]]
                and 0.5 < abs(turns[order[k + 1]]) < 35.0
                and 0.4 < lens[order[k]] / max(lens[order[k + 1]], 1e-9) < 2.5
            ):
                t = turns[order[k + 1]]
                if sign and t * sign < 0:
                    break
                sign = t
                k += 1
                run.append(order[k])
            arc_pts = np.asarray([edges[run[0]][0]] + [edges[r][1] for r in run], dtype=np.float64)
            prims.append(("arc", arc_pts))
        else:
            prims.append(("line", edges[i][0], edges[i][1]))
        k += 1

    # Merge adjacent collinear line segments
    merged: list[tuple[Any, ...]] = []
    for p in prims:
        if p[0] == "line" and merged and merged[-1][0] == "line":
            a, b = merged[-1][1], merged[-1][2]
            c = p[2]
            u, v = b - a, c - b
            denom = max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
            if abs(float(u[0] * v[1] - u[1] * v[0])) / denom < 0.01:
                merged[-1] = ("line", a, c)
                continue
        merged.append(p)

    mains: list[_MainSide] = []
    corners: list[_Corner] = []

    def orient_of(a: np.ndarray, b: np.ndarray) -> str:
        dz, dr = abs(float(b[0] - a[0])), abs(float(b[1] - a[1]))
        ang = math.degrees(math.atan2(dr, dz)) if max(dz, dr) > 1e-9 else 0.0
        if ang < 1.0:
            return "axial"
        if ang > 89.0:
            return "radial"
        return "slanted"

    # Separate main axial/radial/long-slanted walls from short chamfers & arc fillets
    pending: Optional[_Corner] = None
    for p in merged:
        if p[0] == "arc":
            rad = _circle_fit_radius(p[1])
            pending = _Corner(kind="fillet", size=rad, measured=rad)
            continue
        a, b = p[1], p[2]
        ori = orient_of(a, b)
        dz, dr = abs(float(b[0] - a[0])), abs(float(b[1] - a[1]))
        if ori == "slanted" and max(dz, dr) <= 2.5 and abs(dz - dr) <= 0.35 * max(dz, dr, 1e-6):
            leg = 0.5 * (dz + dr)
            pending = _Corner(kind="chamfer", size=leg, measured=leg, angle_deg=45.0)
            continue
        if mains:
            corners.append(pending if pending is not None else _Corner(kind="sharp"))
        pending = None
        mains.append(_MainSide(orient=ori, p0=(float(a[0]), float(a[1])), p1=(float(b[0]), float(b[1]))))
    if mains:
        corners.append(pending if pending is not None else _Corner(kind="sharp"))
    return mains, corners


def _line_intersection(
    p0: tuple[float, float],
    p1: tuple[float, float],
    q0: tuple[float, float],
    q1: tuple[float, float],
) -> tuple[float, float]:
    dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
    dx2, dy2 = q1[0] - q0[0], q1[1] - q0[1]
    det = dx1 * dy2 - dy1 * dx2
    if abs(det) < 1e-9:
        return p1
    t = ((q0[0] - p0[0]) * dy2 - (q0[1] - p0[1]) * dx2) / det
    return (p0[0] + t * dx1, p0[1] + t * dy1)


def _find_section_labels(spans_mm: Sequence[_SpanMM]) -> list[tuple[float, float]]:
    """Locate `(cx, cy)` centers of `SECT A-A` / `SECTION-AA` / `SECTION A-A` labels."""
    lbl_re = re.compile(r"\bSECT(?:ION)?\.?\s*[-\s]?\s*([A-Z])\s*[-\s]?\s*\1?\b", re.IGNORECASE)
    out: list[tuple[float, float]] = []
    for s in spans_mm:
        if lbl_re.search(s.text):
            out.append((0.5 * (s.bbox[0] + s.bbox[2]), 0.5 * (s.bbox[1] + s.bbox[3])))
    return out


def _pair_to_zr_polygon(
    a: Polygon,
    b: Polygon,
    sheet_scale: float,
) -> Optional[tuple[Polygon, tuple[float, float, float, float]]]:
    A, B = a.bounds, b.bounds
    view_bb = (min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3]))
    same_x = abs(A[0] - B[0]) <= 1.2 and abs(A[2] - B[2]) <= 1.2
    if same_x:
        upper = a if a.centroid.y < b.centroid.y else b
        lower = b if upper is a else a
        axis_y = 0.5 * (upper.bounds[3] + lower.bounds[1])
        z0 = view_bb[0]
        zr_coords = [((x - z0) / sheet_scale, (axis_y - y) / sheet_scale) for x, y in upper.exterior.coords]
    else:
        right = a if a.centroid.x > b.centroid.x else b
        left = b if right is a else a
        axis_x = 0.5 * (left.bounds[2] + right.bounds[0])
        z0 = view_bb[1]
        zr_coords = [((y - z0) / sheet_scale, (x - axis_x) / sheet_scale) for x, y in right.exterior.coords]
    zr_poly = Polygon(zr_coords)
    if zr_poly.is_valid and float(zr_poly.area) > 1e-2 and zr_poly.bounds[1] >= -1e-2:
        return zr_poly, view_bb
    return None


def _pick_best_pair(
    pairs: Sequence[tuple[Polygon, Polygon]],
    section_labels: Sequence[tuple[float, float]],
) -> Optional[tuple[Polygon, Polygon]]:
    """Prefer mirrored pair closest to a `SECT A-A` / `SECTION-AA` label, else largest area."""
    if not pairs:
        return None
    if not section_labels:
        return max(pairs, key=lambda pr: float(pr[0].area + pr[1].area))

    def score(pr: tuple[Polygon, Polygon]) -> tuple[float, float]:
        a, b = pr
        A, B = a.bounds, b.bounds
        x0, y0, x1, y1 = min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3])
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        min_d = min(math.hypot(cx - lx, cy - ly) for lx, ly in section_labels)
        return (min_d, -float(a.area + b.area))

    return min(pairs, key=score)


def _find_section_half_polygon(
    paths_mm: Sequence[dict[str, Any]],
    sheet_scale: float,
    section_labels: Sequence[tuple[float, float]] = (),
) -> Optional[tuple[Polygon, tuple[float, float, float, float], str]]:
    """Find a symmetric revolved section half-polygon via hatched or outline-weight detection."""
    line_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for p in paths_mm:
        if p["dashed"]:
            continue
        pts = p["points"]
        for k in range(len(pts) - 1):
            if math.dist(pts[k], pts[k + 1]) > 1e-5:
                line_segs.append((pts[k], pts[k + 1]))

    # Ignore tiny title-block lettering (< 50 mm^2) and allow slight hatch asymmetry (18%)
    mat_polys = extract_hatched_material_polygons(line_segs, scanned=False, min_area=50.0)
    pairs = find_mirrored_section_pairs(mat_polys, area_tol_ratio=0.18, align_tol=1.2)
    best_h = _pick_best_pair(pairs, section_labels)
    if best_h is not None:
        conv = _pair_to_zr_polygon(best_h[0], best_h[1], sheet_scale)
        if conv is not None:
            return conv[0], conv[1], "hatched_section"

    # Fallback: pick heaviest stroke-width band (within 0.04 mm so 0.50 & 0.51 mm stay merged!)
    by_w: dict[float, float] = {}
    for p in paths_mm:
        if p["dashed"]:
            continue
        pts = p["points"]
        L = sum(math.dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
        by_w[round(p["width"], 2)] = by_w.get(round(p["width"], 2), 0.0) + L
    total = sum(by_w.values())
    heavy_ws = [w for w, L in by_w.items() if L > min(150.0, max(30.0, 0.05 * total))]
    if not heavy_ws:
        return None
    w_out = max(heavy_ws)
    heavy_lines = [
        LineString([p["points"][k], p["points"][k + 1]])
        for p in paths_mm
        if not p["dashed"] and abs(p["width"] - w_out) <= 0.045
        for k in range(len(p["points"]) - 1)
        if math.dist(p["points"][k], p["points"][k + 1]) > 1e-5
    ]
    if len(heavy_lines) < 6:
        return None
    polys = [poly for poly in polygonize(unary_union(MultiLineString(heavy_lines))) if float(poly.area) >= 50.0]
    hpairs = find_mirrored_section_pairs(polys, area_tol_ratio=0.18, align_tol=1.2)
    best_o = _pick_best_pair(hpairs, section_labels)
    if best_o is not None:
        conv = _pair_to_zr_polygon(best_o[0], best_o[1], sheet_scale)
        if conv is not None:
            return conv[0], conv[1], "outline_section"
    return None


def solve_revolved_section_from_pdf(pdf_path: str | Path) -> Optional[dict[str, Any]]:
    """Convert a dimensioned vector PDF section view into exact analytic revolved profile segments.

    Returns a dict ready for ``revolved_profile`` CAD building:
    ``{"profile_segments": [...], "used_dimensions": [...], "notes": [...], "info": [...], "material": ...}``
    or ``None`` if no valid revolved section view is found.
    """
    p = Path(pdf_path)
    if not p.is_file() or p.suffix.lower() != ".pdf":
        return None

    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        import fitz  # type: ignore

    with fitz.open(str(p)) as doc:
        if len(doc) == 0:
            return None
        page = doc[0]
        page_w_mm = float(page.rect.width) * PT_TO_MM
        page_h_mm = float(page.rect.height) * PT_TO_MM
        spans_mm, paths_mm, sheet_scale, material = _extract_spans_and_segments_mm(page)

    sec_labels = _find_section_labels(spans_mm)
    found = _find_section_half_polygon(paths_mm, sheet_scale, section_labels=sec_labels)
    if found is None:
        return None
    zr_poly, view_bb, detect_mode = found
    dims = _collect_dims_mm(spans_mm, page_w_mm, page_h_mm, view_bb)
    if not dims:
        return None

    mains, corners = _split_ring_into_sides_and_corners(zr_poly, sheet_scale)
    if len(mains) < 4:
        return None

    # Build z-level (radial walls) and r-level (axial walls) tables
    def level_index(table: list[list[Any]], value: float, tol: float = 0.04) -> int:
        for i, entry in enumerate(table):
            if abs(entry[0] - value) < tol:
                entry[1].append(value)
                return i
        table.append([value, [value]])
        return len(table) - 1

    zt: list[list[Any]] = []
    rt: list[list[Any]] = []
    for side in mains:
        if side.orient == "axial":
            side.level = level_index(rt, 0.5 * (side.p0[1] + side.p1[1]))
        elif side.orient == "radial":
            side.level = level_index(zt, 0.5 * (side.p0[0] + side.p1[0]))
    if not zt or not rt:
        return None

    zm = np.asarray([float(np.mean(v[1])) for v in zt], dtype=np.float64)
    rm = np.asarray([float(np.mean(v[1])) for v in rt], dtype=np.float64)

    # Symmetry check on z levels
    z_mid = 0.5 * (float(zm.min()) + float(zm.max()))
    sym_pairs: list[tuple[int, int]] = []
    for i in range(len(zm)):
        j = int(np.argmin(np.abs(zm - (2.0 * z_mid - zm[i]))))
        if abs(zm[j] - (2.0 * z_mid - zm[i])) < 0.06 and i < j:
            sym_pairs.append((i, j))

    # Bind dimensions & build weighted least-squares system (HARD = 1e4 vs geometry = 1.0)
    HARD = 1e4
    eqs_z: list[tuple[dict[int, float], float, float]] = []
    eqs_r: list[tuple[dict[int, float], float, float]] = []
    r_taken: set[int] = set()
    z_taken: set[tuple[int, int]] = set()
    used_dims: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    info: list[str] = [f"Detected section half via {detect_mode} (scale {sheet_scale:g}:1)."]
    notes: list[str] = []

    def tol_bind(val: float) -> float:
        return max(0.35, 0.015 * abs(val))

    for k, d in sorted(enumerate(dims), key=lambda item: -item[1].confidence):
        if d.kind == "diameter":
            r_target = 0.5 * d.value
            j = int(np.argmin(np.abs(rm - r_target)))
            if abs(rm[j] - r_target) <= tol_bind(r_target) and j not in r_taken:
                if d.is_reference:
                    used_dims.append({"text": d.raw, "used_for": f"reference Ø{d.value:g}"})
                else:
                    eqs_r.append(({j: 1.0}, r_target, HARD))
                    r_taken.add(j)
                    used_dims.append({"text": d.raw, "used_for": f"cylinder Ø{d.value:g} (r={r_target:g})"})
                used_idx.add(k)

    if not r_taken:
        return None

    for k, d in sorted(enumerate(dims), key=lambda item: -item[1].confidence):
        if d.kind != "linear" or k in used_idx:
            continue
        # Bare integers without decimals/tolerances (often balloon/item numbers) must match tightly
        is_bare_int = d.upper is None and d.lower is None and d.multiplier == 1 and "." not in d.raw and float(d.value).is_integer()
        eff_tol = 0.04 if is_bare_int else tol_bind(d.value)
        best: Optional[tuple[float, int, int, float]] = None
        for i in range(len(zm)):
            for j in range(len(zm)):
                if zm[j] <= zm[i]:
                    continue
                meas = float(zm[j] - zm[i])
                err = abs(meas - d.value)
                if err <= eff_tol and (best is None or err < best[0]):
                    best = (err, i, j, meas)
        if best is None:
            continue
        _, i, j, meas = best
        if (i, j) in z_taken:
            used_idx.add(k)
            continue
        if not d.is_reference:
            eqs_z.append(({j: 1.0, i: -1.0}, d.value, HARD))
            z_taken.add((i, j))
            used_dims.append({"text": d.raw, "used_for": f"axial span {d.value:g} (measured {meas:.3f})"})
        used_idx.add(k)

    if sym_pairs:
        for i, j in sym_pairs:
            eqs_z.append(({i: 1.0, j: 1.0}, 0.0, HARD))
    else:
        eqs_z.append(({int(np.argmin(zm)): 1.0}, 0.0, HARD))

    def solve_lsq(n: int, meas: np.ndarray, eqs: Sequence[tuple[dict[int, float], float, float]]) -> np.ndarray:
        rows = []
        rhs = []
        for co, b, w in eqs:
            row = np.zeros(n, dtype=np.float64)
            for idx, c in co.items():
                row[idx] = c
            rows.append(row * w)
            rhs.append(b * w)
        for i in range(n):
            row = np.zeros(n, dtype=np.float64)
            row[i] = 1.0
            rows.append(row)
            rhs.append(float(meas[i]))
        sol, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(rhs), rcond=None)
        return sol

    zs = solve_lsq(len(zm), zm - (z_mid if sym_pairs else float(zm.min())), eqs_z)
    rs = solve_lsq(len(rm), rm, eqs_r)
    # Shift z so min(zs) == 0.0 for compatibility with Turn/Revolve convention (Z in [0, L])
    z_origin_before = z_mid if sym_pairs else float(zm.min())
    z_shift = float(np.min(zs))
    zs = zs - z_shift
    # Same frame transform for measured slanted (conical/V-rib) walls: (z - z_origin_before) - z_shift
    slanted_z_offset = z_origin_before + z_shift

    # Bind fillet R and chamfer callouts to detected corner groups
    for kind, label in (("radius", "fillet"), ("chamfer", "chamfer")):
        matching_corners = [c for c in corners if c.kind == label]
        if not matching_corners:
            continue
        matching_corners.sort(key=lambda c: c.measured)
        groups: list[list[_Corner]] = []
        for c in matching_corners:
            if groups and c.measured <= 1.15 * groups[-1][-1].measured + 0.05:
                groups[-1].append(c)
            else:
                groups.append([c])
        taken_g: set[int] = set()
        for k, d in sorted(enumerate(dims), key=lambda item: -item[1].confidence):
            if d.kind != kind or k in used_idx:
                continue
            best_g: Optional[tuple[Any, int]] = None
            for gi, grp in enumerate(groups):
                if gi in taken_g:
                    continue
                meas = float(np.mean([c.measured for c in grp]))
                if meas <= 0 or not (0.5 <= d.value / meas <= 2.0):
                    continue
                score = (d.multiplier not in (len(grp), 2 * len(grp), 1), abs(d.value - meas))
                if best_g is None or score < best_g[0]:
                    best_g = (score, gi)
            if best_g is None:
                continue
            gi = best_g[1]
            taken_g.add(gi)
            for c in groups[gi]:
                c.size = d.value
                if d.angle_deg is not None:
                    c.angle_deg = d.angle_deg
            used_dims.append({"text": d.raw, "used_for": f"{len(groups[gi])} {label}(s) {d.value:g}"})
            used_idx.add(k)

    # Build solved infinite lines for each main side
    def solved_endpoints(side: _MainSide) -> tuple[tuple[float, float], tuple[float, float]]:
        if side.orient == "axial":
            r = float(rs[side.level])
            return ((side.p0[0] - slanted_z_offset, r), (side.p1[0] - slanted_z_offset, r))
        if side.orient == "radial":
            z = float(zs[side.level])
            return ((z, side.p0[1]), (z, side.p1[1]))
        return ((side.p0[0] - slanted_z_offset, side.p0[1]), (side.p1[0] - slanted_z_offset, side.p1[1]))

    lines_s = [solved_endpoints(s) for s in mains]
    n_sides = len(mains)
    r_max_bound = float(zr_poly.bounds[3]) * 1.35 + 2.0
    z_max_bound = float(zr_poly.bounds[2] - zr_poly.bounds[0]) * 1.35 + 2.0
    verts: list[tuple[float, float]] = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        a0, a1 = lines_s[i]
        b0, b1 = lines_s[j]
        vi = _line_intersection(a0, a1, b0, b1)
        # Only fall back for near-parallel slanted flanks shooting an intersection out of bounds!
        both_slanted = mains[i].orient == "slanted" and mains[j].orient == "slanted"
        out_of_bounds = (
            not (math.isfinite(vi[0]) and math.isfinite(vi[1]))
            or vi[1] < -0.1
            or vi[1] > r_max_bound
            or vi[0] < -z_max_bound * 0.3
            or vi[0] > z_max_bound
        )
        if out_of_bounds or (both_slanted and math.hypot(vi[0] - 0.5 * (a1[0] + b0[0]), vi[1] - 0.5 * (a1[1] + b0[1])) > 2.5):
            vi = (0.5 * (a1[0] + b0[0]), 0.5 * (a1[1] + b0[1]))
        verts.append(vi)

    # Reconstruct closed half-profile with exact chamfers & analytic threePointArc fillets
    segs: list[dict[str, Any]] = []
    trim_starts: list[tuple[float, float]] = [verts[i - 1] for i in range(n_sides)]
    trim_ends: list[tuple[float, float]] = [verts[i] for i in range(n_sides)]
    corner_segs: list[Optional[dict[str, Any]]] = [None] * n_sides

    for i in range(n_sides):
        c = corners[i]
        v = verts[i]
        prev_v = verts[i - 1]
        next_v = verts[(i + 1) % n_sides]
        d1_vec = np.asarray([prev_v[0] - v[0], prev_v[1] - v[1]], dtype=np.float64)
        d2_vec = np.asarray([next_v[0] - v[0], next_v[1] - v[1]], dtype=np.float64)
        l1 = float(np.linalg.norm(d1_vec))
        l2 = float(np.linalg.norm(d2_vec))
        if l1 < 1e-4 or l2 < 1e-4:
            continue
        d1 = d1_vec / l1
        d2 = d2_vec / l2

        if c.kind == "chamfer" and c.size > 0 and c.size < 0.45 * min(l1, l2):
            leg = float(c.size)
            t1 = (v[0] + leg * float(d1[0]), v[1] + leg * float(d1[1]))
            t2 = (v[0] + leg * float(d2[0]), v[1] + leg * float(d2[1]))
            trim_ends[i] = t1
            trim_starts[(i + 1) % n_sides] = t2
            corner_segs[i] = {"kind": "line", "start": [round(t1[0], 6), round(t1[1], 6)], "end": [round(t2[0], 6), round(t2[1], 6)]}
        elif c.kind == "fillet" and c.size > 0:
            cos_th = float(np.clip(d1 @ d2, -0.9999, 0.9999))
            half_th = 0.5 * math.acos(cos_th)
            tan_half = math.tan(half_th)
            if tan_half <= 1e-4:
                continue
            rad = float(c.size)
            dist_t = rad / tan_half
            if dist_t >= 0.48 * min(l1, l2):
                continue
            t1 = (v[0] + dist_t * float(d1[0]), v[1] + dist_t * float(d1[1]))
            t2 = (v[0] + dist_t * float(d2[0]), v[1] + dist_t * float(d2[1]))
            bis = d1 + d2
            bis_len = float(np.linalg.norm(bis))
            if bis_len < 1e-5:
                continue
            bis_u = bis / bis_len
            center_dist = rad / max(math.sin(half_th), 1e-4)
            cx = v[0] + center_dist * float(bis_u[0])
            cy = v[1] + center_dist * float(bis_u[1])
            mx = cx - rad * float(bis_u[0])
            my = cy - rad * float(bis_u[1])
            trim_ends[i] = t1
            trim_starts[(i + 1) % n_sides] = t2
            corner_segs[i] = {
                "kind": "arc",
                "start": [round(t1[0], 6), round(t1[1], 6)],
                "mid": [round(mx, 6), round(my, 6)],
                "end": [round(t2[0], 6), round(t2[1], 6)],
            }

    for i in range(n_sides):
        a = [round(trim_starts[i][0], 6), round(trim_starts[i][1], 6)]
        b = [round(trim_ends[i][0], 6), round(trim_ends[i][1], 6)]
        if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
            segs.append({"kind": "line", "start": a, "end": b})
        cs = corner_segs[i]
        if cs is not None:
            segs.append(cs)

    # Ensure strict loop closure
    if len(segs) < 4:
        return None
    for i in range(len(segs)):
        nxt = segs[(i + 1) % len(segs)]
        nxt["start"] = list(segs[i]["end"])
    if any(min(s["start"][1], s["end"][1]) < -1e-4 for s in segs):
        return None

    r_vals = [float(r) for r in rs]
    return {
        "profile_segments": segs,
        "used_dimensions": used_dims,
        "outer_diameter_mm": round(2.0 * max(r_vals), 4),
        "bore_diameter_mm": round(2.0 * min(r_vals), 4),
        "length_mm": round(float(np.max(zs) - np.min(zs)), 4),
        "sheet_scale": sheet_scale,
        "material": material,
        "detect_mode": detect_mode,
        "info": info,
        "notes": notes,
    }


__all__ = ["solve_revolved_section_from_pdf"]
