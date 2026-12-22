"""Family A from a dimensioned drawing: section view -> dimension-driven half profile.

Steps
1. Find the section view ("SECT A-A") and its outline (heaviest stroke width).
2. Find the axis: the radial extent of the section equals the largest Ø dimension.
3. Polygonise the outline on one side of the axis; the material profile is the region
   that does not touch the axis (projected silhouette lines always run across it).
4. Split the profile into main lines and corner treatments (chamfer / fillet), and
   collect the axial (z) and radial (r) levels of the main lines.
5. Bind dimensions to levels (Ø -> r level, linear -> pair of z levels, R -> fillets,
   N X c X 45° -> chamfers) and solve the levels by weighted least squares:
   dimensions are hard constraints, measured geometry fills what is undimensioned.
   Each dimension is built at its printed value (a limit pair at the middle of its band).
6. Rebuild the profile from the solved levels and re-apply the corner treatments.

Nothing is guessed silently: every undimensioned value, MIN/MAX build choice,
geometry-vs-dimension disagreement and unused dimension is written to ``notes``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import polygonize, unary_union

from core.analysis.dim_parse import DimCandidate, collect_dimensions, normalise
from core.annotations import Placed, printed_text
from core.chain import Chain
from core.choices import ValueNotAllowed, apply_values, fit_chain
from core.models.dimension import DimKind
from core.models.drawing import Page, TextSpan
from core.models.recipe import ProfileSegment, RevolvedPart, ScaleReference

log = logging.getLogger(__name__)

LABEL_RE = re.compile(
    r"^\s*(?:(?:SECT(?:ION)?\.?(?:\s+VIEW)?|VIEW)(?:\s+|\s*-\s*))?([A-Z]{1,2})\s*[-–]?\s*\1\b(?:\s*\(?SCALE\s*[\d.]+\s*:\s*[\d.]+\)?)?\s*$",
    re.I,
)
SINGLE_LABEL_RE = re.compile(r"^\s*SECT(?:ION)?\.?(?:\s+VIEW)?\s+[A-Z]\s*$", re.I)  # "SECT A"
SCALE_RE = re.compile(r"SCALE\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", re.I)


class SectionError(RuntimeError):
    pass


@dataclass
class Corner:
    kind: str  # sharp | chamfer | fillet
    size: float = 0.0  # chamfer leg or fillet radius (mm, measured then solved)
    measured: float = 0.0


@dataclass
class MainLine:
    orient: str  # axial (constant r) | radial (constant z) | slanted
    p0: tuple[float, float]  # (z, r) measured
    p1: tuple[float, float]
    level: int = -1  # index into z or r level table


@dataclass
class SectionResult:
    part: RevolvedPart
    dims: list[DimCandidate]
    used: dict[int, str] = field(default_factory=dict)  # dim index -> what it drove
    view_bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    scale: float = 1.0
    drawn_profile: object = None  # shapely Polygon of the section as drawn (model mm, z/r), before solving
    chain: Chain | None = None  # axial sizes that have to add up
    drawn: dict[int, float] = field(default_factory=dict)  # drawn size of each used dimension
    annotations: list[Placed] = field(default_factory=list)  # where each dimension sits on the model
    intended_shift: float = 0.0  # largest move (mm) the dimensions and callouts asked for, against the drawn outline
    bore: SectionResult | None = None  # an off-centre bore, read like a part of its own
    offset_dim: int = -1  # the dimension that gives the distance of its axis
    measured: int = 0  # sizes taken from the outline because the sheet could not be read
    printed: list = field(default_factory=list)  # numbers on the sheet (a section measured without reading its Ø)
    doubt: str = ""  # why this may be the wrong view or scale, when few of the printed sizes fit it


# ----------------------------------------------------------------------------- view
def _flatten(seg) -> list[tuple[float, float]]:
    return [tuple(p) for p in seg.points]


def _outline_width(page: Page) -> float:
    by_w: dict[float, float] = {}
    for s in page.segments:
        pts = s.points
        L = sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
        by_w[round(s.width, 2)] = by_w.get(round(s.width, 2), 0) + L
    total = sum(by_w.values())
    heavy = [w for w, L in by_w.items() if L > min(150.0, max(40.0, 0.05 * total))]
    if not heavy and len(page.segments) < 50:
        raise SectionError("This sheet has almost no lines, so there is no part to read on it.")
    if not heavy:
        raise SectionError("No outline stroke width found.")
    return max(heavy)


def _widths(page: Page) -> list[float]:
    """The stroke widths most of the sheet is drawn with."""
    length: dict[float, float] = {}
    for s in page.segments:
        w = round(s.width, 2)
        length[w] = length.get(w, 0) + sum(math.dist(a, b) for a, b in zip(s.points, s.points[1:], strict=False))
    return sorted((w for w, total in length.items() if total > 40), key=lambda w: -length[w])[:4]


def _clusters(segs, gap: float = 1.5):
    boxes = [
        (min(p[0] for p in s.points), min(p[1] for p in s.points), max(p[0] for p in s.points), max(p[1] for p in s.points))
        for s in segs
    ]
    parent = list(range(len(segs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = sorted(range(len(segs)), key=lambda i: boxes[i][0])
    for a_i, a in enumerate(order):
        for b in order[a_i + 1 :]:
            if boxes[b][0] > boxes[a][2] + gap:
                break
            A, B = boxes[a], boxes[b]
            if A[0] - gap <= B[2] and B[0] - gap <= A[2] and A[1] - gap <= B[3] and B[1] - gap <= A[3]:
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(len(segs)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        bb = (
            min(boxes[i][0] for i in idx),
            min(boxes[i][1] for i in idx),
            max(boxes[i][2] for i in idx),
            max(boxes[i][3] for i in idx),
        )
        out.append(([segs[i] for i in idx], bb))
    return out


def view_boxes(page: Page) -> list[tuple[float, float, float, float]]:
    """Bounding boxes of the drawing views (clusters of outline-weight strokes)."""
    w = _outline_width(page)
    heavy = [s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2]
    out = []
    for segs, bb in _clusters(heavy):
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        if (
            sum(len(s.points) - 1 for s in segs) >= 4
            and max(bw, bh) > 15
            and bw < 0.8 * page.width_mm
            and bh < 0.8 * page.height_mm
        ):
            out.append(bb)
    return out


def _hatched_views(page: Page):
    """Full sections recognised by their hatching: [(outline segments, bbox)], largest first."""
    from core.analysis import hatch_section as hs

    out = []
    for a, b in hs.mirrored_pairs(_materials(page)):
        A, B = a.bounds, b.bounds
        out.append((hs.as_segments([a, b], 0.0), (min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3]))))
    return out


_MATERIALS: tuple | None = None  # (segment list, hatched regions) of the page last searched


def _materials(page: Page) -> list:
    global _MATERIALS
    from core.analysis.hatch_section import material_polygons, scanned_materials

    if _MATERIALS is None or _MATERIALS[0] is not page.segments:
        found = material_polygons(page)
        if page.scanned:
            found += [
                p for p in scanned_materials(page) if not any(p.symmetric_difference(q).area < 0.02 * p.area for q in found)
            ]
        _MATERIALS = (page.segments, found)
    return _MATERIALS[1]


def drawing_dimensions(page: Page, exclude_boxes=None) -> list[DimCandidate]:
    """Dimensions that belong to a view (tables, notes and the title block are far from every view)."""
    dims = collect_dimensions(page, exclude_boxes)
    try:
        views = view_boxes(page)
    except SectionError:
        return dims
    for w in _widths(page):
        views += [
            bb
            for segs, bb in _clusters([s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2])
            if 4 <= len(segs) < 400
            and min(bb[2] - bb[0], bb[3] - bb[1]) > 15
            and max(bb[2] - bb[0], bb[3] - bb[1]) < 0.4 * page.width_mm
            and bb[3] < 0.8 * page.height_mm
        ]
    views += [bb for _, bb in _hatched_views(page)]
    views += [p.bounds for p in _materials(page)]
    if not views:
        return dims
    reach = max(40.0, 0.075 * page.width_mm, min(75.0, 0.12 * page.width_mm))
    far = max(reach, 0.2 * page.width_mm)  # dimensions listed in columns, joined to the view by leaders
    keep = []
    for d in dims:
        p = d.parsed
        plain = p.kind == DimKind.LINEAR and p.upper is None and p.multiplier == 1 and not p.limit_kind
        zone = re.fullmatch(r"C\d+", d.raw.strip())  # a sheet zone in the revision table reads like a chamfer
        if (plain or zone) and _in_table(page, d.bbox):
            continue
        if p.value is not None and p.value < 0.5 and (p.kind == DimKind.DIAMETER or p.is_basic and p.kind == DimKind.LINEAR):
            continue  # a tolerance from a form / position frame, not a size
        if plain and p.value is not None and p.value < 0.5:
            continue  # the same without its frame: a surface or form note
        if p.is_limit_pair and p.lower == p.upper:
            continue  # the same number twice is not a pair of limits
        if plain and "." not in d.raw and 1990 <= p.value <= 2040:
            continue  # a year
        if any(_box_gap(d.bbox, v) <= (reach if plain else far) for v in views):
            keep.append(d)
    return keep


def _in_table(page: Page, bb) -> bool:
    """Text in a ruled table row: long horizontal rules close above and below it."""
    h = bb[3] - bb[1]
    above = below = False
    for s in page.segments:
        if len(s.points) != 2:
            continue
        (xa, ya), (xb, yb) = s.points
        if abs(ya - yb) > 0.05 or abs(xa - xb) < 60 or min(xa, xb) > bb[0] or max(xa, xb) < bb[2]:
            continue
        above |= -0.3 * h < bb[1] - ya < h
        below |= -0.3 * h < ya - bb[3] < h
    return above and below


def _box_gap(a, b) -> float:
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return math.hypot(dx, dy)


def _section_likeness(segs, bb) -> float:
    """0..1: a revolved part's section is mostly straight axis-aligned lines, mirrored about its axis."""
    total = straight = 0.0
    pts = []
    for s in segs:
        p = s.points
        for a, b in zip(p, p[1:], strict=False):
            L = math.dist(a, b)
            total += L
            if abs(a[0] - b[0]) < 1e-3 or abs(a[1] - b[1]) < 1e-3:
                straight += L
            pts.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    if total <= 0 or not pts:
        return 0.0
    P = np.array(pts)
    cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    sym = 0.0
    for mirror in (np.c_[P[:, 0], 2 * cy - P[:, 1]], np.c_[2 * cx - P[:, 0], P[:, 1]]):
        d = np.min(np.linalg.norm(P[:, None, :] - mirror[None, :, :], axis=2), axis=1)
        sym = max(sym, float(np.mean(d < 0.3)))
    return (straight / total) * sym


def label_rows(page: Page) -> list[TextSpan]:
    """Text joined along a row with word-sized gaps: view labels are often split into
    several spans ("SECTION " + "A-A", "VIEW IN CIRCLE" + "B")."""
    spans = sorted((t for t in page.texts if t.text.strip() and abs(t.angle) < 1), key=lambda t: t.bbox[0])
    rows: list[list[TextSpan]] = []
    for t in spans:
        for row in rows:
            last = row[-1]
            if abs(last.cy - t.cy) <= 0.3 * max(t.size, 1) and -0.5 <= t.bbox[0] - last.bbox[2] <= 3.0 * max(t.size, 1):
                row.append(t)
                break
        else:
            rows.append([t])
    out = []
    for row in rows:
        if len(row) == 1:
            out.append(row[0])
            continue
        bb = (min(t.bbox[0] for t in row), min(t.bbox[1] for t in row), max(t.bbox[2] for t in row), max(t.bbox[3] for t in row))
        out.append(
            TextSpan(
                text=" ".join(t.text.strip() for t in row),
                bbox=bb,
                origin=row[0].origin,
                size=max(t.size for t in row),
            )
        )
    return out


def find_section_view(page: Page, sheet_scale: float = 1.0):
    rows = label_rows(page)
    labels = [t for t in rows if LABEL_RE.match(normalise(t.text))]
    labels = labels or [t for t in rows if SINGLE_LABEL_RE.match(normalise(t.text))]
    w = _outline_width(page)
    heavy = [s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2]
    clusters = [
        c
        for c in _clusters(heavy)
        if (c[1][2] - c[1][0]) * (c[1][3] - c[1][1]) > 25
        and c[1][2] - c[1][0] < 0.8 * page.width_mm
        and c[1][3] - c[1][1] < 0.8 * page.height_mm
    ]
    one_weight = page.scanned and len({round(s.width, 2) for s in page.segments}) == 1
    if labels and not (one_weight and _hatched_views(page)):  # all lines alike: clusters say nothing
        best = None
        for lab in labels:
            for segs, bb in clusters:
                if not (bb[0] - 5 <= lab.cx <= bb[2] + 5) or bb[3] > lab.bbox[1] + 1:
                    continue
                gap = lab.bbox[1] - bb[3]
                if gap < max(80.0, 0.15 * page.height_mm) and (best is None or gap < best[0]):
                    best = (gap, lab, segs, bb)
        if best is not None:
            _, lab, segs, bb = best
            scale = sheet_scale
            for t in rows:
                m = SCALE_RE.search(t.text)
                if m and abs(t.cx - lab.cx) < 30 and 0 <= t.cy - lab.cy < 12:
                    scale = float(m.group(1)) / float(m.group(2))
            return lab, segs, bb, scale
    hatched = _hatched_views(page)
    if hatched:
        # One stroke width for everything: the hatching shows which region is cut material.
        segs, bb = hatched[0]
        near = [t for t in labels if bb[0] - 5 <= t.cx <= bb[2] + 5]
        lab = near[0] if near else TextSpan(text="hatched section", bbox=(bb[0], bb[3], bb[2], bb[3]), origin=(bb[0], bb[3]))
        return lab, segs, bb, sheet_scale
    # No (usable) label: take the view that looks most like a revolved section (straight, mirrored lines).
    scored = sorted(
        ((_section_likeness(segs, bb), (bb[2] - bb[0]) * (bb[3] - bb[1]), segs, bb) for segs, bb in clusters),
        key=lambda t: (round(t[0], 1), t[1]),
        reverse=True,
    )
    if not scored or scored[0][0] < 0.5:
        raise SectionError("No section view found: no label like 'SECT A-A' above a view, and no view looks like a section.")
    _, _, segs, bb = scored[0]
    lab = TextSpan(text="unlabelled view", bbox=(bb[0], bb[3], bb[2], bb[3]), origin=(bb[0], bb[3]))
    return lab, segs, bb, sheet_scale


def _apply_detail_views(page, segs, bb, horiz, axis_pos, centre, scale, poly, info, notes, paper: float = 1.0):
    """Register enlarged detail views on the section and use their geometry where they show it."""
    from core.analysis import detail_views as dvw

    try:
        w = _outline_width(page)
    except SectionError:
        return poly
    heavy = [s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2]
    clusters = _clusters(heavy)
    details = dvw.find_detail_views(page, label_rows(page), clusters, bb, scale / paper)
    for dv in details:
        dv.scale *= paper
    if not details:
        return poly

    def to_zr(p):
        x, y = p
        return ((x - centre) / scale, (axis_pos - y) / scale) if horiz else ((centre - y) / scale, (x - axis_pos) / scale)

    def to_local(p, n):
        x, y = p
        return (x / n, -y / n) if horiz else (-y / n, x / n)

    main_lines = [np.array([to_zr(p) for p in s.points]) for s in segs if len(s.points) >= 2]
    placed = []
    rows = label_rows(page)
    for dv in details:
        anchor = dvw.detail_circle(page, dv.name, bb, rows)
        if dvw.register(dv, main_lines, to_local, anchor=anchor, to_zr=to_zr):
            placed.append(dv)
            if dv.anchored:
                notes.append(
                    f"Detail {dv.name} ({_ratio_text(dv.scale)}) was placed by its circle on the main view; "
                    "positions inside it are set by its dimensions. Please check."
                )
                continue
            info.append(
                f"Detail {dv.name} ({_ratio_text(dv.scale)}) placed on the section: {100 * dv.agreement:.0f} % of its lines "
                f"lie on the main view (within {dv.max_dev:.3f} mm)."
            )
        else:
            notes.append(
                f"Detail {dv.name} ({_ratio_text(dv.scale)}) could not be placed on the section "
                f"(best fit {100 * dv.agreement:.0f} %); it was not used."
            )
    if not placed:
        return poly
    new = dvw.merge(poly, placed, 0.2 if page.scanned else 0.0)
    for dv in placed:
        if dv.used and dv.note.startswith("changed"):
            notes.append(
                f"Detail {dv.name} ({_ratio_text(dv.scale)}): geometry the main view simplifies "
                f"was taken from the detail ({dv.note})."
            )
        elif dv.note:
            info.append(f"Detail {dv.name} ({_ratio_text(dv.scale)}): {dv.note}.")
        else:
            info.append(
                f"Detail {dv.name} ({_ratio_text(dv.scale)}): checked against the section "
                "(it shows no closed region to take over)."
            )
    return new


# ----------------------------------------------------------------------------- profile
def _ratio_text(scale: float) -> str:
    return f"{scale:.3g}:1" if scale >= 1 else f"1:{1 / scale:.3g}"


def _scale_correction(poly: Polygon, dims) -> tuple[float, int, int]:
    """(factor drawn/true, number of dimensions supporting it, dimensions considered)."""
    pts = np.array(poly.exterior.coords)
    rr = np.unique(np.round(pts[:, 1], 3))
    rr = rr[rr > 1e-6]
    zz = np.unique(np.round(pts[:, 0], 3))
    dz = np.unique(np.round(np.abs(zz[:, None] - zz[None, :])[np.triu_indices(len(zz), 1)], 3))
    per_dim = []
    for d in dims:
        pd = d.parsed
        if pd.is_reference or pd.value <= 0:
            continue
        if pd.kind == DimKind.DIAMETER:
            per_dim.append(2 * rr / pd.value)
        elif pd.kind == DimKind.LINEAR:
            per_dim.append(dz / pd.value)
    per_dim = [r[(r > 0.02) & (r < 50)] for r in per_dim]
    per_dim = [r for r in per_dim if len(r)]
    if not per_dim:
        return 1.0, 0, 0
    per_dim = [np.sort(r) for r in per_dim]
    cands = np.unique(np.round(np.concatenate(per_dim), 4))

    def supported(c):
        """For each candidate factor: how many dimensions have a measured ratio within 0.2 %."""
        n = np.zeros(len(c), int)
        for r in per_dim:
            i = np.searchsorted(r, c * 0.998)
            n += (i < len(r)) & (r[np.minimum(i, len(r) - 1)] <= c * 1.002)
        return n

    sup_all = supported(cands)
    top = sup_all.max()
    tied = cands[sup_all == top]
    c = float(tied[np.argmin(np.abs(tied - 1))])
    sup = int(top)
    # refine: mean of the supporting ratios
    hits = [r[np.argmin(np.abs(r / c - 1))] for r in per_dim if np.any(np.abs(r / c - 1) < 0.002)]
    return float(np.mean(hits)), sup, len(per_dim)


def _paper_scale(poly: Polygon, dims) -> tuple[float, int, int]:
    """Like _scale_correction, for a scan: which one size of the paper puts most dimensions inside their own
    limits?  A tight, large dimension says more than a small one."""
    pts = np.array(poly.exterior.coords)
    rr = np.unique(np.round(pts[:, 1], 3))
    zz = np.unique(np.round(pts[:, 0], 3))
    dz = np.unique(np.round(np.abs(zz[:, None] - zz[None, :])[np.triu_indices(len(zz), 1)], 3))
    items = []
    for d in dims:
        pd = d.parsed
        if pd.is_reference or pd.is_basic or not pd.value or pd.value < 5 or pd.kind not in (DimKind.DIAMETER, DimKind.LINEAR):
            continue
        if pd.kind == DimKind.LINEAR and pd.upper is None and d.confidence < 0.8:
            continue
        m = 2 * rr if pd.kind == DimKind.DIAMETER else dz
        half = max((pd.upper - pd.lower) / 2 if pd.upper is not None else 0.0, 0.0)
        slack = (half + 0.08) / pd.value
        r = m / pd.value
        items.append((r[(r > 0.85) & (r < 1.18)], slack, 1 / (slack + 0.002)))
    items = [i for i in items if len(i[0])]
    if not items:
        return 1.0, 0, 0
    cands = np.unique(np.round(np.concatenate([r for r, _, _ in items]), 5))
    err = np.array([np.min(np.abs(r[None, :] / cands[:, None] - 1), axis=1) / slack for r, slack, _ in items])
    w = np.array([i[2] for i in items])[:, None]
    score = (w * np.clip(1.2 - err, 0, 1)).sum(0)
    c = cands[int(np.argmax(score - 1e-3 * np.abs(cands - 1)))]
    if abs(c - 1) < 0.004:  # so little may be the tracing: believe it only if it explains more dimensions

        def explained(f):
            return sum(bool(np.min(np.abs(r / f - 1)) <= slack * 1.2) for r, slack, _ in items)

        if explained(1.0) >= explained(c):
            return 1.0, explained(1.0), len(items)
    num = den = 0.0
    n = 0
    for r, slack, wgt in items:
        q = r[np.argmin(np.abs(r / c - 1))]
        if abs(q / c - 1) <= slack * 1.2:
            n += 1
            num += wgt**2 * q
            den += wgt**2
    return (num / den if den else float(c)), n, len(items)


def _matching_diameters(poly: Polygon, dims, k: float) -> int:
    levels = 2 * np.unique(np.round(np.array(poly.exterior.coords)[:, 1], 3)) / k
    n = 0
    for d in dims:
        pd = d.parsed
        if pd.kind == DimKind.DIAMETER and pd.value and not pd.is_reference:
            half = (pd.upper - pd.lower) / 2 if pd.upper is not None else 0.0
            n += bool(np.min(np.abs(levels - pd.value)) <= half + 0.08)
    return n


def _circle_fit(pts: np.ndarray):
    A = np.c_[2 * pts, np.ones(len(pts))]
    b = (pts**2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    return c, float(np.sqrt(sol[2] + c @ c))


def _profile_polygon(segs, axis_is_horizontal: bool, axis_pos: float, centre: float, scale: float) -> Polygon:
    """Material region on the r>0 side, in (z, r) mm."""
    lines = []
    for s in segs:
        pts = _flatten(s)
        zr = [
            (
                ((x - centre) / scale, (axis_pos - y) / scale)
                if axis_is_horizontal
                else ((axis_pos - y) / scale, (x - centre) / scale)
            )
            for x, y in pts
        ]
        if axis_is_horizontal:
            zr = [((x - centre) / scale, (axis_pos - y) / scale) for x, y in pts]
        else:
            zr = [((centre - y) / scale, (x - axis_pos) / scale) for x, y in pts]
        if len(zr) >= 2:
            lines.append(LineString(zr))
    allz = [p[0] for ln in lines for p in ln.coords]
    lo, hi = min(allz) - 1, max(allz) + 1
    upper = Polygon([(lo, 0), (hi, 0), (hi, 1e4), (lo, 1e4)])
    clipped = [ln.intersection(upper) for ln in lines]
    pieces = []
    for g in clipped:
        if g.is_empty:
            continue
        pieces.extend(list(g.geoms) if hasattr(g, "geoms") else [g])
    pieces = [p for p in pieces if p.geom_type == "LineString" and p.length > 1e-6]
    pieces.append(LineString([(lo, 0), (hi, 0)]))
    noded = unary_union(MultiLineString(pieces))
    polys = [p for p in polygonize(noded) if p.area > 1e-3]
    mats = [p for p in polys if p.bounds[1] > 1e-3]
    if not mats:
        # solid part (no bore): the material region runs down to the axis
        mats = [p for p in polys if p.bounds[1] <= 1e-3 and p.bounds[3] > 1e-3]
    if not mats:
        raise SectionError("No closed section region found in the section view.")
    mats.sort(key=lambda p: -p.area)
    return mats[0], [p for p in mats[1:] if p.area > 0.05 * mats[0].area]


def _split_profile(poly: Polygon, scale: float, rough: float = 0.0):
    """Exterior ring -> list of ('line', p0, p1) / ('arc', pts) primitives, CCW."""
    ring = poly.exterior
    if not ring.is_ccw:
        ring = LineString(list(ring.coords)[::-1])
    pts = np.array(ring.coords)[:-1]
    # drop collinear points
    keep = []
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        u, v = b - a, c - b
        cross = abs(u[0] * v[1] - u[1] * v[0]) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12)
        if cross > 2e-3:
            keep.append(b)
    pts = np.array(keep)
    n = len(pts)
    edges = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    lens = [np.linalg.norm(b - a) for a, b in edges]
    turn = []
    for i in range(n):
        u = edges[i - 1][1] - edges[i - 1][0]
        v = edges[i][1] - edges[i][0]
        turn.append(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], u @ v)))
    # arc chains: runs of short edges with small same-sign turns between them
    short = 1.2 / scale + 0.6
    in_arc = [False] * n
    for i in range(n):
        j = (i + 1) % n
        if lens[i] < short and lens[j] < short and 0.5 < abs(turn[j]) < 35 and 0.4 < lens[i] / lens[j] < 2.5:
            in_arc[i] = in_arc[j] = True
    # rotate so we start at a non-arc edge
    start = next((i for i in range(n) if not in_arc[i]), 0)
    order = [(start + k) % n for k in range(n)]
    prims = []
    k = 0
    while k < n:
        i = order[k]
        if in_arc[i]:
            run, sign = [i], 0.0
            while (
                k + 1 < n
                and in_arc[order[k + 1]]
                and 0.5 < abs(turn[order[k + 1]]) < 35
                and 0.4 < lens[order[k]] / lens[order[k + 1]] < 2.5
            ):
                t = turn[order[k + 1]]
                if sign and t * sign < 0:  # the curve bends the other way: two fillets, not one
                    break
                sign = t
                k += 1
                run.append(order[k])
            arc_pts = np.array([edges[run[0]][0]] + [edges[r][1] for r in run])
            prims.append(("arc", arc_pts))
        else:
            prims.append(("line", edges[i][0], edges[i][1]))
        k += 1
    if rough:  # traced from a picture: a curve flatter than the tracing error is a straight side
        prims = [p if p[0] == "line" or _sagitta(p[1]) > rough else ("line", p[1][0], p[1][-1]) for p in prims]
        return _one_side(_merge_lines(_split_s_curves(prims), rough), rough)
    return _merge_lines(_split_s_curves(prims))


def _one_side(prims, rough: float):
    """Straight pieces that run the same way to within a few degrees are a single side."""
    out = list(prims)
    i = 0
    while i < len(out) and len(out) > 3:
        p, q = out[i - 1], out[i]
        if p[0] == q[0] == "line":
            a, b, c = (np.asarray(v) for v in (p[1], p[2], q[2]))
            u, v = b - a, c - b
            w = (c - a) / max(np.linalg.norm(c - a), 1e-12)
            same = u @ v > math.cos(math.radians(4)) * np.linalg.norm(u) * np.linalg.norm(v)
            if same and abs(w[0] * (b - a)[1] - w[1] * (b - a)[0]) < 3 * rough:
                out[i] = ("line", a, c)
                del out[i - 1]
                continue
        i += 1
    return out


def _close_corners(mains, treat):
    """Two sides that run almost the same way have their common corner far from where the outline turns.
    The piece drawn between them is then a side of its own."""
    out_m, out_t = [], []
    for k, (m, t) in enumerate(zip(mains, treat, strict=True)):
        out_m.append(m)
        nxt = mains[(k + 1) % len(mains)]
        a, b = np.array(m.p1), np.array(nxt.p0)
        u, v = a - np.array(m.p0), np.array(nxt.p1) - b
        u, v = u / max(np.linalg.norm(u), 1e-12), v / max(np.linalg.norm(v), 1e-12)
        cross = u[0] * v[1] - u[1] * v[0]
        gap = float(np.linalg.norm(b - a))
        reach = np.inf if abs(cross) < 1e-9 else abs(((b - a)[0] * v[1] - (b - a)[1] * v[0]) / cross)
        same_level = m.orient == nxt.orient != "slanted" and reach == np.inf
        if t.kind != "sharp" and gap > 0.02 and reach > 2 * gap + 0.3 and not same_level:
            out_t.append(Corner("sharp"))
            out_m.append(MainLine(_orient(a, b), tuple(a), tuple(b)))
            t = Corner("sharp")
        out_t.append(t)
    return out_m, out_t


def _sagitta(pts: np.ndarray) -> float:
    d = pts[-1] - pts[0]
    n = np.linalg.norm(d)
    return float("inf") if n < 1e-9 else float(np.max(np.abs(d[0] * (pts - pts[0])[:, 1] - d[1] * (pts - pts[0])[:, 0])) / n)


def _split_s_curves(prims):
    """Two fillets that bend opposite ways meet on a (often very short) straight side: recover it."""

    def bend(pts):
        c = pts[len(pts) // 2] - pts[0], pts[-1] - pts[0]
        return np.sign(c[0][0] * c[1][1] - c[0][1] * c[1][0])

    out = []
    for p in prims:
        if p[0] == "arc" and out and out[-1][0] == "arc" and min(len(p[1]), len(out[-1][1])) > 3:
            a, b = out[-1][1], p[1]
            if bend(a) * bend(b) < 0:
                if np.linalg.norm(b[1] - b[0]) >= np.linalg.norm(a[-1] - a[-2]):
                    line, b = ("line", b[0], b[1]), b[1:]
                else:
                    line, a = ("line", a[-2], a[-1]), a[:-1]
                out[-1] = ("arc", a)
                out += [line, ("arc", b)]
                continue
        out.append(p)
    return out


def _merge_lines(prims, tol: float = 0.02):
    """Join straight pieces that form one side (a circle drawn tangent to a flank leaves tiny steps in it)."""
    out: list = []
    group: list = []  # vertices of the side being collected

    def flush():
        if group:
            out.append(("line", group[0], group[-1]))
            group.clear()

    def straight(pts):
        a, d = pts[0], pts[-1] - pts[0]
        n = np.linalg.norm(d)
        if n < 1e-9:
            return False
        return all(abs(d[0] * (q - a)[1] - d[1] * (q - a)[0]) / n <= tol and 0 <= (q - a) @ d <= n * n for q in pts[1:-1])

    for p in prims:
        if p[0] != "line":
            flush()
            out.append(p)
            continue
        if group and straight([*group, np.asarray(p[2])]):
            group.append(np.asarray(p[2]))
            continue
        flush()
        group += [np.asarray(p[1]), np.asarray(p[2])]
    flush()
    return out


def _orient(p0, p1, tol_deg=0.5):
    d = np.subtract(p1, p0)
    ang = abs(math.degrees(math.atan2(d[1], d[0]))) % 180
    if ang < tol_deg or ang > 180 - tol_deg:
        return "axial"
    if abs(ang - 90) < tol_deg:
        return "radial"
    return "slanted"


# ----------------------------------------------------------------------------- main
def section_to_part(
    page: Page,
    sheet_scale: float = 1.0,
    exclude_boxes=None,
    material: str | None = None,
    values: dict[str, float] | None = None,
    accept=lambda res: True,
) -> SectionResult:
    """Read the section view of a sheet.  A full section shows the part twice, mirrored at its axis; on a scan
    one half may be spoilt (something else is drawn over it), so the half that explains the sizes better counts.
    ``accept``: builds and checks a reading; the best one that passes is used, or the best one if none does."""
    sleeve = _read_eccentric(page, sheet_scale, exclude_boxes, material, values)
    if sleeve:
        return sleeve
    got, problem = [], None
    for other in (False, True) if page.scanned else (False,):
        try:
            got.append(_read_half(page, sheet_scale, exclude_boxes, material, values, other))
        except SectionError as exc:
            problem = problem or exc
        except ValueNotAllowed:
            raise
        except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
            log.debug("The section view could not be read: %s", exc)
            problem = problem or SectionError("The outline of the section view could not be read.")
    tried: list[bool] = []

    def passing(readings):
        for r in sorted(readings, key=lambda r: -_explained(r)):  # the first one when two are alike
            tried.append(accept(r))
            if tried[-1]:
                return r
        return None

    good = passing([r for r in got if _convincing(r)])
    if good:
        return good
    # Another customer's style: try every view of the sheet, both axis directions and the usual scales.
    for view, horiz in _other_views(page, sheet_scale, exclude_boxes):
        try:
            got.append(_read_half(page, sheet_scale, exclude_boxes, material, values, view=view, axis=horiz))
        except ValueNotAllowed as exc:
            problem = exc
        except (SectionError, ValueError, IndexError, np.linalg.LinAlgError) as exc:
            log.debug("View %s does not fit: %s", view[2], exc)
    if not got:
        return _measure(page, sheet_scale, exclude_boxes, material, values)
    best, outlines = [], []
    for r in got:
        hit, n = _diameters(r)
        if hit < 0.6 * n:
            r.doubt = f"Only {hit} of the {n} printed Ø sizes fit the model; the view or its scale may have been misread."
    for r in sorted(got, key=lambda r: (bool(r.doubt), -_explained(r))):
        outline = [(s.start, s.mid) for s in r.part.segments]
        if outline not in outlines:
            outlines.append(outline)
            best.append(r)
    good = passing(best[:5])
    if not good and best[0].doubt:  # better a measured section that asks than a wrong view
        try:
            return _measure(page, sheet_scale, exclude_boxes, material, values)
        except SectionError as exc:
            log.debug("The section could not be measured either: %s", exc)
    return good or best[0]


def _read_eccentric(page: Page, sheet_scale: float, exclude_boxes, material, values) -> SectionResult | None:
    """A sleeve with an off-centre bore.  Counts only when the sheet prints the distance of the two axes."""
    from core.analysis.eccentric import find_eccentric, halves
    from core.analysis.hatch_section import as_segments, outlined_materials

    found = find_eccentric([*_materials(page), *outlined_materials(page)]) if not page.scanned else []
    if not found:
        return None
    dims = drawing_dimensions(page, exclude_boxes)
    apply_values(dims, values)
    best = None
    for e in found[:6]:
        for scale in (sheet_scale, *(s for s in SCALES if s != sheet_scale)):
            off = abs(e.offset) / scale
            if off < 1:  # walls that differ by so little are a spoilt half, not an off-centre bore
                continue
            k = next(
                (k for k, d in enumerate(dims) if d.parsed.kind == DimKind.LINEAR and abs(d.parsed.value - off) < 0.06), None
            )
            if k is None:
                continue
            label = TextSpan(text="off-centre section", bbox=(0, 0, 0, 0), origin=(0, 0))
            args = (page, sheet_scale, exclude_boxes, material, values)
            try:
                body, bore = (
                    _read_half(
                        *args,
                        view=(label, as_segments(halves(shape, e.horizontal, at), 0.0), shape.bounds, scale),
                        axis=e.horizontal,
                        is_bore=shape is e.bore,
                    )
                    for shape, at in ((e.body, e.body_axis), (e.bore, e.bore_axis))
                )
            except ValueNotAllowed:
                raise
            except (SectionError, ValueError, IndexError, np.linalg.LinAlgError) as exc:
                log.debug("Off-centre section does not fit at %s: %s", scale, exc)
                continue
            if best is None or _explained(body) + _explained(bore) > best[0]:
                best = (_explained(body) + _explained(bore), body, bore, k, off)
        if best:
            break
    if not best:
        return None
    _, body, bore, k, off = best
    pd = dims[k].parsed
    # The bore starts and ends in the end faces of the body.
    z0, z1 = (f(s.start[0] for s in body.part.segments) for f in (min, max))
    b0, b1 = (f(s.start[0] for s in bore.part.segments) for f in (min, max))

    def along(p):
        return (z0 if abs(p[0] - b0) < 1e-6 else z1 if abs(p[0] - b1) < 1e-6 else p[0] - b0 + z0, p[1])

    for s in bore.part.segments:
        s.start, s.end, s.mid = along(s.start), along(s.end), along(s.mid) if s.mid else None
    for a in bore.annotations:
        if a.kind == "linear":
            a.a, a.b = along((a.a, 0))[0], along((a.b, 0))[0]
        a.points = [along(p) for p in a.points]
    bore.annotations.append(Placed("linear", dims[k].raw, 0.0, pd.build, index=k))
    part = body.part
    part.bore, part.bore_offset = bore.part, pd.build
    part.info.append(f"The bore lies {pd.build:g} mm beside the axis of the body (drawn {off:.3f}).")
    body.used |= {i: f"bore: {u}" for i, u in bore.used.items() if i not in body.used}
    body.used[k] = f"{dims[k].raw} → distance of the bore axis {pd.build:g} (measured {off:.3f})"
    body.drawn = {**bore.drawn, **body.drawn, k: off}
    # each half of the reading lists what it did not use: only what neither used is worth a note
    taken = tuple(f"{dims[i].raw}: not used" for i in body.used)
    keep = [n for n in part.notes if not n.startswith((*taken, "Cylinder Ø0.000 "))]
    keep += [f"Bore: {n}" for n in bore.part.notes if n not in part.notes and ": not used" not in n and "Ø0.000 " not in n]
    part.notes = keep
    body.bore, body.offset_dim = bore, k
    return body


def _from_one_half(page: Page, boxes) -> list:
    """Sections of which one hatched half reads cleanly: the other half is its mirror image.  The axis lies
    midway in the outline around it, or midway between it and another hatched region."""
    from shapely.affinity import scale as stretch

    from core.analysis.hatch_section import as_segments, outlined_materials

    polys: list = []
    for p in sorted([*_materials(page), *outlined_materials(page)], key=lambda p: -p.area):
        same = any(
            abs(p.area - q.area) < 0.5 and max(abs(a - b) for a, b in zip(p.bounds, q.bounds, strict=True)) < 0.1 for q in polys
        )
        if p.geom_type == "Polygon" and p.area > 20 and not same:
            polys.append(p)
    polys = polys[:14]
    out = []
    for p in polys:
        x0, y0, x1, y1 = p.bounds
        axes = set()
        for b in [*boxes, *(q.bounds for q in polys if q is not p)]:
            if b[0] - 1 <= x1 and x0 <= b[2] + 1 and min(x1, b[2]) - max(x0, b[0]) > 0.5 * min(x1 - x0, b[2] - b[0]):
                axes.add((True, round((min(b[1], y0) + max(b[3], y1)) / 2, 2)))
            if min(y1, b[3]) - max(y0, b[1]) > 0.5 * min(y1 - y0, b[3] - b[1]):
                axes.add((False, round((min(b[0], x0) + max(b[2], x1)) / 2, 2)))
        for horiz, at in sorted(axes)[:40]:
            if (y0 < at - 0.05 and y1 > at + 0.05) if horiz else (x0 < at - 0.05 and x1 > at + 0.05):
                continue  # the region lies across this axis
            other = stretch(p, 1, -1, origin=(0, at)) if horiz else stretch(p, -1, 1, origin=(at, 0))
            o = other.bounds
            out.append((as_segments([p, other], 0.0), (min(x0, o[0]), min(y0, o[1]), max(x1, o[2]), max(y1, o[3])), 0.5))
    return out


def _diameters(res: SectionResult) -> tuple[int, int]:
    """(Ø sizes that drive a cylinder, Ø sizes on the sheet)"""
    ks = [k for k, d in enumerate(res.dims) if d.parsed.kind == DimKind.DIAMETER and not d.parsed.is_reference]
    return sum("cylinder" in res.used.get(k, "") for k in ks), len(ks)


def _convincing(res: SectionResult) -> bool:
    hit, n = _diameters(res)
    return hit >= 0.6 * n and _explained(res) > 0


SCALES = (1, 2, 0.5, 3, 4, 5, 2.5, 1.5, 10, 0.2, 0.25, 0.4, 0.75, 1.4)


def _silhouettes(page: Page, views) -> list:
    """Shafts drawn from outside, without a section: the area inside their outline, cut at the axis."""
    from shapely.geometry import LineString
    from shapely.ops import polygonize, unary_union

    from core.analysis.eccentric import _likeness, halves
    from core.analysis.hatch_section import as_segments

    out = []
    for segs, _bb, _ in views:
        if len(segs) > 400:
            continue
        lines = [LineString(np.round(s.points, 2)) for s in segs if len({tuple(np.round(p, 2)) for p in s.points}) > 1]
        shape = unary_union(list(polygonize(unary_union(lines)))).buffer(0.02, join_style=2).buffer(-0.02, join_style=2)
        shape = max(getattr(shape, "geoms", [shape]), key=lambda g: g.area)
        if shape.is_empty or shape.area < 25:
            continue
        shape = Polygon(shape.exterior)
        x0, y0, x1, y1 = shape.bounds
        for horiz, at in ((True, (y0 + y1) / 2), (False, (x0 + x1) / 2)):
            if _likeness(shape, horiz, at) > 0.985:
                out.append((as_segments(halves(shape, horiz, at), 0.0), shape.bounds, 0.25))
    return out


def _measure(page: Page, sheet_scale: float, exclude_boxes, material, values) -> SectionResult:
    """The section built from its drawn size; the printed numbers that agree are offered as its sizes."""
    from core.analysis import measured as ms

    numbers = ms.printed_numbers(page)
    big = [n for n in numbers if n.value > 8 and n.weight >= 1]
    views = [(segs, bb, 3.0) for segs, bb in _hatched_views(page)]
    views += [(segs, bb, 2.0) for segs, bb, _ in _from_one_half(page, [bb for _, bb, _ in views])]
    try:
        _, segs, bb, sheet_scale = find_section_view(page, sheet_scale)
        views.append((segs, bb, 1.5))
    except SectionError:
        pass
    if not _hatched_views(page):
        parts = [c for w in _widths(page) for c in _clusters([s for s in page.segments if abs(s.width - w) < 0.02])]
        views += [(segs, bb, 0.5) for segs, bb, _ in _silhouettes(page, [(*c, 0.0) for c in parts])]
    found = []
    for segs, bb, bonus in views:
        if min(bb[2] - bb[0], bb[3] - bb[1]) < 6 or bb[2] - bb[0] > 0.6 * page.width_mm or bb[3] - bb[1] > 0.7 * page.height_mm:
            continue
        for horiz in (True, False):
            mid = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
            axis_pos, centre = (mid[1], mid[0]) if horiz else mid
            try:
                poly, _ = _profile_polygon(segs, horiz, axis_pos, centre, 1.0)
            except SectionError:
                continue
            rr, zz = ms.levels(poly)
            if not len(rr) or len(zz) < 2:
                continue
            # the hatched walls of a section lie on both sides of its axis, not across it
            apart = 2.0 if bonus >= 2 and poly.bounds[1] > 0.3 else 0.0
            lengths = (zz - zz[0])[1:]
            # a sheet printed to fit other paper has an odd scale: the one at which a Ø and a length both agree
            odd = [k for k in ms.odd_scales(2 * rr, lengths, numbers) if 0.1 < k < 12]
            for ratio in dict.fromkeys((sheet_scale, *SCALES, *odd)):
                stated = ratio == sheet_scale
                if bonus < 2 and not ms.agreement(2 * rr / ratio, [], big):
                    continue  # no hatching and no printed Ø that fits: it may be a plate or a front view
                # small numbers fit something at any scale: they do not count against the stated one
                fits = ms.agreement(2 * rr / ratio, lengths / ratio, numbers if stated else big) - (0 if ratio in SCALES else 2)
                # nothing printed agrees at the stated scale: the sheet was probably printed at another size
                trust = (3.5 if fits > 0 else 1.5) * stated
                found.append((fits + bonus + apart + trust, len(found), segs, bb, ratio, horiz, rr, zz))
    found.sort(key=lambda f: (-f[0], f[1]))
    for f in found[:8]:
        log.debug("Measured view %s at %g: %.2f", [round(v) for v in f[3]], f[4], f[0])
    others = [
        d for d in drawing_dimensions(page, exclude_boxes) if d.parsed.kind in (DimKind.RADIUS, DimKind.CHAMFER, DimKind.ANGLE)
    ]
    problem = SectionError("No section view found.")
    for _, _, segs, bb, ratio, horiz, rr, zz in found[:6]:
        sizes = [(DimKind.DIAMETER, 2 * v / ratio) for v in rr if v / ratio > 0.5]
        sizes += [(DimKind.LINEAR, (v - zz[0]) / ratio) for v in zz[:0:-1]]  # the overall length first
        dims = [ms.measured_dimension(kind, v, numbers, page.scanned) for kind, v in sizes]
        apply_values(dims, values)
        given_by_user = [d.parsed.chosen / v for d, (_, v) in zip(dims, sizes, strict=True) if d.parsed.chosen]
        k = float(np.median(given_by_user)) if given_by_user else 1.0
        if abs(k - 1) > 0.01:  # the user's sizes say at which scale the view is drawn
            ratio /= k
            for d, (_, v) in zip(dims, sizes, strict=True):
                d.parsed.value = v * k
        lab = TextSpan(text="section measured", bbox=(bb[0], bb[3], bb[2], bb[3]), origin=(bb[0], bb[3]))
        try:
            got = _read_half(
                page,
                sheet_scale,
                exclude_boxes,
                material,
                values,
                view=(lab, segs, bb, ratio),
                axis=horiz,
                given=[*dims, *others],
            )
        except ValueNotAllowed:
            raise
        except (SectionError, ValueError, IndexError, np.linalg.LinAlgError) as exc:
            problem = exc if isinstance(exc, SectionError) else problem
            continue
        got.printed = numbers
        got.measured = sum(1 for d in dims if d.parsed.unclear)
        open_ = sum(1 for d in dims if d.parsed.chosen is None)
        if open_:
            got.doubt = f"{open_} sizes were measured on the drawing, not read from it, and nobody has confirmed them."
        return got
    raise problem


def _other_views(page: Page, sheet_scale: float, exclude_boxes, most: int = 6):
    """[((label, segments, bbox, scale), axis is horizontal)], the view that explains most printed sizes first."""
    dims = [d for d in drawing_dimensions(page, exclude_boxes) if not d.parsed.is_reference and d.parsed.value]
    dia = [d.parsed for d in dims if d.parsed.kind == DimKind.DIAMETER and d.parsed.value > 2]
    lin = [d.parsed for d in dims if d.parsed.kind == DimKind.LINEAR and d.parsed.value > 2]
    if not dia:
        return []
    views = [(segs, bb, 1.0) for segs, bb in _hatched_views(page)]
    for w in _widths(page):
        for segs, bb in _clusters([s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2]):
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            if (
                min(bw, bh) > 4
                and max(bw, bh) > 8
                and bw < 0.6 * page.width_mm
                and bh < 0.8 * page.height_mm
                and len(segs) < 1500
            ):
                views.append((segs, bb, 0.0))

    views += _from_one_half(page, [bb for _, bb, _ in views])
    if not _hatched_views(page):
        views += _silhouettes(page, views)

    def near(levels, pd):
        half = (pd.upper - pd.lower) / 2 if pd.upper is not None else 0.0
        return len(levels) and float(np.min(np.abs(levels - pd.value))) <= half + max(0.06, 0.002 * pd.value)

    found = []
    for segs, bb, bonus in views:
        for horiz in (True, False):
            mid = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
            axis_pos, centre = (mid[1], mid[0]) if horiz else mid
            try:
                poly, _ = _profile_polygon(segs, horiz, axis_pos, centre, 1.0)
            except SectionError:
                continue
            pts = np.array(poly.exterior.coords)
            step = np.abs(np.diff(pts, axis=0))
            along, across = (step[:, 1] < 0.02) & (step[:, 0] > 0.3), (step[:, 0] < 0.02) & (step[:, 1] > 0.3)
            if step[along | across].sum() < 0.35 * np.hypot(step[:, 0], step[:, 1]).sum():
                continue  # mostly curves or slopes: a front view, a picture, a symbol
            rr, zz = np.unique(np.round(pts[:-1][along, 1], 2)), np.unique(np.round(pts[:-1][across, 0], 2))
            if not len(rr) or not len(zz):
                continue
            dz = np.unique(np.round(np.abs(zz[:, None] - zz[None, :]), 2))
            for ratio in dict.fromkeys((sheet_scale, *SCALES)):
                n_dia = len({p.value for p in dia if near(2 * rr / ratio, p)})
                n_lin = len({p.value for p in lin if near(dz / ratio, p)})
                big_enough = 2 * pts[:, 1].max() / ratio > 0.6 * max(p.value for p in dia)
                if big_enough and n_dia and n_dia + n_lin >= 2:
                    found.append((3 * n_dia + n_lin + bonus + 1.5 * (ratio == sheet_scale), len(found), segs, bb, ratio, horiz))
    found.sort(key=lambda f: (-f[0], f[1]))
    out = []
    for _, _, segs, bb, ratio, horiz in found[:most]:
        lab = TextSpan(text="view found by its sizes", bbox=(bb[0], bb[3], bb[2], bb[3]), origin=(bb[0], bb[3]))
        out.append(((lab, segs, bb, ratio), horiz))
    return out


def _explained(res: SectionResult) -> float:
    """Sizes that drive the model, less the sides without a size and less what is off the drawn outline."""
    driving = sum("check" not in u.split(" ")[0] for u in res.used.values())
    ring = [q for s in res.part.segments for q in ((s.start, s.mid) if s.mid else (s.start,))]
    built = Polygon(ring)
    if not built.is_valid:  # the outline crosses itself
        return -100.0
    off = built.symmetric_difference(res.drawn_profile).area / max(res.drawn_profile.area, 1e-9)
    return driving - 0.5 * sum("is not dimensioned" in n for n in res.part.notes) - 100 * max(off - 0.02, 0)


def _read_half(
    page: Page,
    sheet_scale: float,
    exclude_boxes,
    material: str | None,
    values: dict[str, float] | None,
    other_half: bool = False,
    view=None,
    axis: bool | None = None,
    is_bore: bool = False,
    given: list[DimCandidate] | None = None,
) -> SectionResult:
    lab, segs, bb, scale = view or find_section_view(page, sheet_scale)
    dims = given if given is not None else drawing_dimensions(page, exclude_boxes)
    for d in dims:
        d.parsed.unclear = next((s.doubt for s in d.spans if s.doubt), "")
    apply_values(dims, values)
    drawn: dict[int, float] = {}  # size of each used dimension as drawn
    notes: list[str] = []
    info: list[str] = []
    used: dict[int, str] = {}

    dia = [d for d in dims if d.parsed.kind == DimKind.DIAMETER and not d.parsed.is_reference]
    if not dia:
        raise SectionError("No Ø dimension found; cannot tell the axis of the section.")
    max_d = max(d.parsed.value for d in dia)
    w, h = (bb[2] - bb[0]) / scale, (bb[3] - bb[1]) / scale
    known_axis = axis

    def frame(horiz):
        return ((bb[1] + bb[3]) / 2, (bb[0] + bb[2]) / 2) if horiz else ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)

    def fit_score(horiz):
        """How many dimensions the profile read with this axis direction explains (at its best scale)."""
        try:
            pg, _ = _profile_polygon(segs, horiz, *frame(horiz), scale)
        except SectionError:
            return -1, 1.0
        k, support, _ = _scale_correction(pg, dims)
        if abs(k - 1) <= 0.004:
            return support + 0.5, k  # at the stated scale: wins a tie
        return support, k

    if view and abs(scale / sheet_scale - 1) > 1e-6:
        notes.append(f"The view is drawn at {_ratio_text(scale)}; the dimensions were used to find this. Please check.")
    if page.scanned and not view:
        best = None
        for ratio in (1, 2, 0.5, 5, 4, 2.5, 3, 10, 0.2, 0.4, 0.25, 0.1):
            for hz in (True, False):
                try:
                    pg, _ = _profile_polygon(segs, hz, *frame(hz), scale * ratio)
                except SectionError:
                    continue
                near = _paper_scale(pg, dims)
                # Ø sizes decide: lengths in a busy drawing often fit something by chance
                score = (3 * _matching_diameters(pg, dims, near[0]) + near[1] + (1.5 if ratio == 1 else 0), hz, ratio)
                if near[1] >= 3 and (best is None or score[0] > best[0]):
                    best = score
        if best is not None:
            if best[2] != 1:
                notes.append(
                    f"The view is drawn at {_ratio_text(scale * best[2])}, not the stated {_ratio_text(scale)}; "
                    "the dimensions were used to find this. Please check."
                )
            scale *= best[2]
            w, h = w / best[2], h / best[2]
            known_axis = best[1]
    sh, sv = fit_score(True), fit_score(False)
    if known_axis is not None:
        sh, sv = (1, 1.0) if known_axis else (0, 1.0), (0, 1.0) if known_axis else (1, 1.0)
    if sh[0] != sv[0]:
        horiz = sh[0] > sv[0]
    else:
        horiz = abs(h - max_d) <= abs(w - max_d)
        notes.append("Axis direction was ambiguous; check the axis.")
    axis_pos, centre = frame(horiz)
    info.append(f"Section '{lab.text.strip()}' at scale {scale:g}:1, axis {'horizontal' if horiz else 'vertical'} on the sheet.")

    half = segs
    if other_half:
        half = [
            s.model_copy(update={"points": [(x, 2 * axis_pos - y) if horiz else (2 * axis_pos - x, y) for x, y in s.points]})
            for s in segs
        ]
    poly, others = _profile_polygon(half, horiz, axis_pos, centre, scale)
    # Is the view drawn to the stated scale?  Find the one factor that makes most dimensions
    # agree with the drawn geometry; correct the scale only when several independent dimensions agree.
    k, support, n_dims = _scale_correction(poly, dims)
    paper = 1.0  # a scan may be a few percent larger or smaller than the sheet, all views alike
    if page.scanned:
        near = _paper_scale(poly, dims)
        if abs(k - 1) < 0.18 or near[1] >= 3:
            k, support, n_dims = near
    if page.scanned and support >= 3 and support >= 0.5 * n_dims and abs(k - 1) < 0.18:
        paper = k
        scale *= k
        info.append(f"The scan is {100 * (k - 1):+.1f} % off the sheet's real size ({support} dimensions agree); corrected.")
        poly, others = _profile_polygon(half, horiz, axis_pos, centre, scale)
        k = 1.0
    # lengths in a busy drawing fit a wrong scale by chance: it must not cost a Ø that fits as stated
    better = _matching_diameters(poly, dims, k) >= max(_matching_diameters(poly, dims, 1.0), 1)
    if abs(k - 1) > 0.004 and support >= 3 and support >= 0.6 * n_dims and better and not (view and abs(k - 1) > 0.05):
        new_scale = scale * k
        if abs(k - 1) > 0.05:
            notes.append(
                f"The view is drawn at about {_ratio_text(new_scale)}, not the stated {_ratio_text(scale)} "
                f"({support} of {n_dims} dimensions agree); dimensions were used, the scale was corrected."
            )
        else:
            notes.append(
                f"The view is not drawn exactly to scale (off by {100 * (k - 1):+.1f} %, "
                f"{support} of {n_dims} dimensions agree); the dimensions drive the model."
            )
        scale = new_scale
        poly, others = _profile_polygon(half, horiz, axis_pos, centre, scale)
    poly = _apply_detail_views(page, segs, bb, horiz, axis_pos, centre, scale, poly, info, notes, paper)
    if others:
        notes.append(f"{len(others)} further closed region(s) in the section were ignored; check the profile.")
    prims = _split_profile(poly, scale, min(0.06 / scale, 0.06) if page.scanned else 0.0)

    # main lines and corner treatments
    mains: list[MainLine] = []
    treat_after: list[Corner] = []  # treatment between mains[i] and mains[i+1]
    pending = Corner("sharp")
    cham_max = 1.5

    def next_line_orient(idx):
        for q in prims[idx + 1 :] + prims[:idx]:
            if q[0] == "line":
                return _orient(q[1], q[2])
        return None

    for idx, p in enumerate(prims):
        if p[0] == "line":
            o = _orient(p[1], p[2])
            L = float(np.linalg.norm(np.subtract(p[2], p[1])))
            # A chamfer is a short cut across a square corner: it joins an axial and a radial side.
            # (A short slanted side between two axial sides is a groove flank, not a chamfer.)
            square_corner = mains and {mains[-1].orient, next_line_orient(idx)} == {"axial", "radial"}
            leg = np.abs(np.subtract(p[2], p[1]))
            is_45 = abs(leg[0] - leg[1]) < 0.15 * max(leg)  # shallower cuts (lead-in tapers) keep their own angle
            if o == "slanted" and L < cham_max * 1.5 and square_corner and is_45 and not is_bore:  # a bore widens there
                d = np.abs(np.subtract(p[2], p[1]))
                pending = Corner("chamfer", measured=float(min(d)) if abs(d[0] - d[1]) < 0.2 * L else L / math.sqrt(2))
                continue
            if page.scanned and o == "slanted" and square_corner and L * scale < 0.8 and min(leg) > 0.5 * max(leg):
                pending = Corner("fillet", measured=float(max(leg)))  # a tiny rounded corner that was traced crooked
                continue
            if mains:
                treat_after.append(pending)
            pending = Corner("sharp")
            mains.append(MainLine(o, tuple(p[1]), tuple(p[2])))
        else:
            c, r = _circle_fit(p[1])
            pending = Corner("fillet", measured=r)
    treat_after.append(pending)  # between last and first
    if len(mains) < 3:
        raise SectionError("Section profile has fewer than three main sides.")
    if page.scanned:
        mains, treat_after = _close_corners(mains, treat_after)
    # Merge consecutive mains with the same orientation and level (split by noding).
    merged_m, merged_t = [mains[0]], []
    for m, t in zip(mains[1:], treat_after[:-1], strict=True):
        last = merged_m[-1]
        if t.kind == "sharp" and m.orient == last.orient != "slanted":
            merged_m[-1] = MainLine(last.orient, last.p0, m.p1)
        elif m.orient == last.orient != "slanted":  # a small step whose own side was taken for a corner
            merged_m += [MainLine("radial" if m.orient == "axial" else "axial", last.p1, m.p0), m]
            merged_t += [Corner("sharp"), Corner("sharp")]
        else:
            merged_t.append(t)
            merged_m.append(m)
    merged_t.append(treat_after[-1])
    if len(merged_m) > 3 and merged_t[-1].kind == "sharp" and merged_m[0].orient == merged_m[-1].orient != "slanted":
        end = merged_m.pop()  # the outline starts in the middle of a side
        merged_t.pop()
        merged_m[0] = MainLine(end.orient, end.p0, merged_m[0].p1)
    mains, treat_after = merged_m, merged_t
    if any(m.orient == "slanted" for m in mains):
        notes.append("Profile has slanted (conical) sides; they are kept as measured between solved levels.")

    # level tables
    def level_index(table, value, tol=0.02):
        for i, v in enumerate(table):
            if abs(v[0] - value) < tol:
                v[1].append(value)
                return i
        table.append([value, [value]])
        return len(table) - 1

    zt, rt = [], []
    for m in mains:
        if m.orient == "axial":
            m.level = level_index(rt, (m.p0[1] + m.p1[1]) / 2)
        elif m.orient == "radial":
            m.level = level_index(zt, (m.p0[0] + m.p1[0]) / 2)
    zm = np.array([np.mean(v[1]) for v in zt])
    rm = np.array([np.mean(v[1]) for v in rt])

    # symmetry about a mid plane
    z_mid = (zm.min() + zm.max()) / 2
    sym_pairs = []
    for i in range(len(zm)):
        j = int(np.argmin(np.abs(zm - (2 * z_mid - zm[i]))))
        if abs(zm[j] - (2 * z_mid - zm[i])) < 0.05 and i < j:
            sym_pairs.append((i, j))
    symmetric = all(any(i in p for p in sym_pairs) or abs(zm[i] - z_mid) < 0.05 for i in range(len(zm)))

    # ---- bind dimensions
    # How accurately is the view drawn? Use the stacked-limit / Ø dimensions (high confidence)
    # to estimate it, then only bind other dimensions within a few times that error.
    loose = lambda v: max(0.35, 0.01 * v)  # noqa: E731
    errs = []
    for d in dims:
        pd = d.parsed
        if d.confidence >= 0.95 and pd.kind == DimKind.DIAMETER and len(rm):
            e = float(np.min(np.abs(rm - pd.value / 2)))
            if e < loose(pd.value):
                errs.append(e)
        elif d.confidence >= 0.95 and pd.kind == DimKind.LINEAR and len(zm) > 1:
            e = min(abs(abs(zm[j] - zm[i]) - pd.value) for i in range(len(zm)) for j in range(i + 1, len(zm)))
            if e < loose(pd.value):
                errs.append(e)
    accuracy = float(np.median(errs)) if errs else None
    if accuracy is None:
        tol_bind = loose
        notes.append("Could not estimate how accurately the view is drawn; dimensions bound with a loose tolerance.")
    else:
        tol_bind = lambda v: max(0.06, 4 * accuracy, 0.002 * v) if accuracy < 0.05 else loose(v)  # noqa: E731
        info.append(f"View drawn to within ~{accuracy:.3f} mm of its dimensions (median of {len(errs)}).")

    def drawn_inside(pd, size) -> bool:
        """Drawn anywhere between its own limits, as with 50.0/49.5 drawn at 50."""
        return page.scanned and pd.is_limit_pair and pd.lower - 0.1 <= size <= pd.upper + 0.1

    eqs_z: list[tuple[dict[int, float], float, float]] = []  # (coeffs, rhs, weight)
    eqs_r: list[tuple[dict[int, float], float, float]] = []
    HARD = 1e4
    row_dim: dict[int, int] = {}  # row of eqs_z -> dimension that set it
    r_taken: set[int] = set()
    # dimension index -> what it belongs to (turned into coordinates once the profile is solved)
    on_level: dict[int, tuple[int, bool]] = {}
    on_span: dict[int, tuple[int, int, bool]] = {}
    on_corner: dict[int, list[Corner]] = {}
    on_slant: dict[int, float] = {}
    for k, d in sorted(enumerate(dims), key=lambda kd: -kd[1].confidence):
        pd = d.parsed
        if pd.kind == DimKind.DIAMETER:
            r = pd.value / 2
            j = int(np.argmin(np.abs(rm - r))) if len(rm) else -1
            if j >= 0 and (abs(rm[j] - r) < tol_bind(r) or drawn_inside(pd, 2 * rm[j])) and j not in r_taken:
                if pd.is_reference:
                    used[k] = f"checks Ø of r-level {rm[j]:.3f}"
                    on_level[k] = (j, True)
                    continue
                eqs_r.append(({j: 1.0}, pd.build / 2, HARD))
                drawn[k] = 2 * float(rm[j])
                r_taken.add(j)
                on_level[k] = (j, False)
                used[k] = f"Ø{pd.build:g} → cylinder r={pd.build / 2:g} (measured {rm[j]:.3f})"
    n_dia = sum(1 for d in dims if d.parsed.kind == DimKind.DIAMETER and not d.parsed.is_reference)
    unlabelled = lab.text == "unlabelled view"
    if not is_bore and not r_taken or (unlabelled and len(r_taken) < 0.5 * n_dia):
        raise SectionError(
            f"Only {len(r_taken)} of {n_dia} Ø dimensions match a cylinder in the "
            f"{'unlabelled ' if unlabelled else ''}view; it does not look like the section of a revolved part. "
            "Prismatic parts are not supported yet."
        )
    if unlabelled:
        notes.append("No section label was found; the view that looks like a section was used. Check it is the right view.")
    z_taken: set[tuple[int, int]] = set()
    for k, d in enumerate(dims):
        pd = d.parsed
        if pd.kind != DimKind.LINEAR or k in used:
            continue
        best = None
        cands = [(i, j, zm[j] - zm[i]) for i in range(len(zm)) for j in range(len(zm)) if zm[j] > zm[i]]
        cands += [(i, -1, abs(zm[i] - z_mid)) for i in range(len(zm))]  # to the mid plane
        for i, j, meas in cands:
            err = abs(meas - pd.value)
            if (err < tol_bind(pd.value) or drawn_inside(pd, meas)) and (best is None or err < best[0]):
                best = (err, i, j, meas)
        if best is None:
            continue
        _, i, j, meas = best
        if pd.is_reference or pd.is_basic and j == -1:
            used[k] = f"cross-check only: {pd.value:g} vs measured {meas:.3f}"
            on_span[k] = (i, j, True)
            continue
        if j == -1:
            notes.append(f"{d.raw}: measured from the symmetry plane; used as a check only.")
            used[k] = f"check: {pd.value:g} vs {meas:.3f}"
            on_span[k] = (i, j, True)
            continue
        if (i, j) in z_taken or (
            sym_pairs
            and any(
                (m_i, m_j) in z_taken
                for m_i, m_j in [
                    (next((b for a, b in sym_pairs if a == j), None), next((b for a, b in sym_pairs if a == i), None))
                ]
            )
        ):
            used[k] = f"duplicate of an applied dimension ({pd.value:g})"
            continue
        if pd.limit_kind and pd.chosen is None:
            notes.append(
                f"{d.raw}: built at {pd.value:g} (the stated {pd.limit_kind} value; "
                f"matches the drawn {meas:.3f}). Please confirm."
            )
        z_taken.add((i, j))
        on_span[k] = (i, j, False)
        row_dim[len(eqs_z)] = k
        eqs_z.append(({j: 1.0, i: -1.0}, pd.build, HARD))
        drawn[k] = float(meas)
        used[k] = f"{d.raw} → axial distance {pd.build:g} (measured {meas:.3f})"
    for i, j in sym_pairs:
        eqs_z.append(({i: 1.0, j: 1.0}, 0.0, HARD))  # mid plane at z = 0
    if not sym_pairs:
        eqs_z.append(({int(np.argmin(zm)): 1.0}, float(zm.min()), HARD))

    chain = Chain(len(zm), [(co, b) for co, b, _ in eqs_z], row_dim)
    for k, text in fit_chain(chain, dims).items():
        info.append(text)
        used[k] = (
            f"{dims[k].raw} → axial distance {dims[k].parsed.build:g} (measured {drawn[k]:.3f}), adjusted so the widths add up"
        )
    eqs_z = [(co, dims[row_dim[i]].parsed.build if i in row_dim else b, w) for i, (co, b, w) in enumerate(eqs_z)]

    def solve(n, meas, eqs):
        rows, rhs = [], []
        for co, b, wgt in eqs:
            row = np.zeros(n)
            for idx, c in co.items():
                row[idx] = c
            rows.append(row * wgt)
            rhs.append(b * wgt)
        for i in range(n):
            row = np.zeros(n)
            row[i] = 1.0
            rows.append(row)
            rhs.append(meas[i])
        sol, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
        return sol

    zs = solve(len(zm), zm - (z_mid if sym_pairs else 0), eqs_z)
    rs = solve(len(rm), rm, eqs_r)
    # undimensioned levels: keep measured value (rounded to the drawing's 0.01 mm), say so
    dimmed_z = set()
    for co, _, _ in eqs_z:
        if list(co.values()) == [1.0, -1.0]:
            dimmed_z.update(co)
    for i, j in sym_pairs:
        if i in dimmed_z or j in dimmed_z:
            dimmed_z.update((i, j))
    for i in range(len(zs)):
        if i not in dimmed_z:
            zs[i] = round(zs[i], 2)
            notes.append(
                f"Plane at z={zs[i]:+.3f} is not dimensioned; taken from the drawing geometry at {scale:g}:1. Please confirm."
            )
    for j in range(len(rs)):
        if j not in r_taken:
            rs[j] = round(rs[j], 2)
            notes.append(
                f"Cylinder Ø{2 * rs[j]:.3f} is not dimensioned; taken from the drawing geometry at {scale:g}:1. Please confirm."
            )

    # corner treatments from R / chamfer callouts
    fillets = [t for t in treat_after if t.kind == "fillet"]
    chams = [t for t in treat_after if t.kind == "chamfer"]

    def groups_by_size(items):
        """Corners of similar measured size (one callout usually covers one such group)."""
        out: list[list[Corner]] = []
        for t in sorted(items, key=lambda t: t.measured):
            if out and t.measured <= 1.06 * out[-1][-1].measured + 0.01:
                out[-1].append(t)
            else:
                out.append([t])
        return out

    def scan_groups(kind, items, groups):
        left = sorted(items, key=lambda t: t.measured)
        out = []
        order = [d.parsed for k, d in enumerate(dims) if d.parsed.kind == kind and k not in used and d.parsed.value]
        for pd in sorted(order, key=lambda p: -p.value):
            n = pd.multiplier  # some sheets count both halves of the section
            runs = [left[i : i + m] for m in {n, n // 2} if m > 1 for i in range(len(left) - m + 1)]
            runs = [g for g in runs if all(0.6 <= pd.value / t.measured <= 1.7 for t in g)]
            if runs:
                g = min(runs, key=lambda g: (-len(g), sum(abs(t.measured - pd.value) for t in g)))
                out.append(g)
                left = [t for t in left if not any(t is q for q in g)]
        return out + groups_by_size(left)

    def apply_callouts(kind, items, what):
        groups = groups_by_size(items)
        if page.scanned:  # tiny corners scatter more on a scan: the count printed with the callout groups them
            groups = scan_groups(kind, items, groups)
        cands = [k for k, d in enumerate(dims) if d.parsed.kind == kind and k not in used and d.parsed.value]
        taken: set[int] = set()
        for k in sorted(cands, key=lambda k: -dims[k].confidence):
            pd = dims[k].parsed
            best = None
            for gi, g in enumerate(groups):
                if gi in taken:
                    continue
                meas = float(np.mean([t.measured for t in g]))
                if meas <= 0 or not (0.55 <= pd.value / meas <= 1.8):
                    continue
                # prefer the group whose count matches the callout, then the closest size
                score = (pd.multiplier not in (len(g), 2 * len(g), 1), abs(pd.value - meas))
                if best is None or score < best[0]:
                    best = (score, gi, meas)
            if best is None:
                continue
            _, gi, meas = best
            g = groups[gi]
            taken.add(gi)
            for t in g:
                t.size = pd.build
            drawn[k] = meas
            d = dims[k]
            on_corner[k] = g
            used[k] = f"{d.raw} → {len(g)} {what}(s) {pd.build:g}" + (
                f"×{45 if pd.angle_deg is None else pd.angle_deg:g}°" if kind == DimKind.CHAMFER else f" (drawn {meas:.2f})"
            )
            if pd.multiplier not in (len(g), 2 * len(g), 1):
                notes.append(f"{d.raw}: callout count {pd.multiplier} vs {len(g)} {what}s of that size in the profile.")
            if pd.limit_kind and pd.chosen is None:
                notes.append(f"{d.raw}: built at {pd.value:g} (the stated {pd.limit_kind} value). Please confirm.")
            if page.scanned and kind == DimKind.CHAMFER and any(t.kind == "fillet" for t in g):
                for t in g:
                    t.kind = "chamfer"
            if kind == DimKind.RADIUS and abs(meas - pd.value) > 0.25 and pd.chosen is None:
                notes.append(f"Fillets are drawn at about R{meas:.2f} but the callout says R{pd.value:g}; the callout was used.")

    apply_callouts(DimKind.RADIUS, fillets, "fillet")
    if not page.scanned:
        apply_callouts(DimKind.CHAMFER, chams, "chamfer")
    else:
        # a cut smaller than the line is thick looks round on a scan (about 1.4 times its leg)
        tiny = [t for t in fillets if t.size == 0 and t.measured * scale < 1.0]
        for t in tiny:
            t.measured /= 1.4
        apply_callouts(DimKind.CHAMFER, chams + tiny, "chamfer")
        for t in tiny:
            if t.kind == "fillet":
                t.measured *= 1.4
    unsized = [t for t in treat_after if t.kind != "sharp" and t.size == 0]
    for g in groups_by_size(unsized):
        for t in g:
            t.size = round(t.measured, 2)
        sizes = sorted({t.size for t in g})
        size_txt = f"{sizes[0]:g}" if len(sizes) == 1 else f"{sizes[0]:g}–{sizes[-1]:g}"
        notes.append(f"{len(g)} {g[0].kind}(s) of {size_txt} mm have no matching callout; size measured from the drawing.")

    # Lengths of tapers (a slanted side between a cylinder and a face): "1.25/0.75", "1.5 X 30°".
    slant_shape: dict[int, SlantShape] = {i: SlantShape() for i, m in enumerate(mains) if m.orient == "slanted"}
    tapers = {}
    for i in slant_shape:
        a, b = mains[i - 1], mains[(i + 1) % len(mains)]
        if {a.orient, b.orient} == {"axial", "radial"}:
            face, cyl = (a, b) if a.orient == "radial" else (b, a)
            (za, ra), (zb, rb) = _corner_of(mains[i], face), _corner_of(mains[i], cyl)
            tapers[i] = (abs(zb - za), abs(rb - ra), math.copysign(1.0, zb - za), math.copysign(1.0, rb - ra), face, cyl)
            slant_shape[i].taper = tapers[i]
    on_taper: dict[int, list[tuple[int, str]]] = {}
    for k, d in enumerate(dims):
        pd = d.parsed
        if k in used or pd.is_basic or pd.is_reference or pd.kind not in (DimKind.LINEAR, DimKind.CHAMFER) or not pd.value:
            continue
        hit = []
        for i, (dz, dr, *_) in tapers.items():
            from_radial = math.degrees(math.atan2(dz, dr))
            if pd.kind == DimKind.CHAMFER and min(abs(pd.angle_deg - v) for v in (from_radial, 90 - from_radial)) > 1.0:
                continue
            leg, err = min((("z", abs(dz - pd.value)), ("r", abs(dr - pd.value))), key=lambda q: q[1])
            if pd.kind == DimKind.LINEAR:  # a plain length is measured along the part
                leg, err = "z", abs(dz - pd.value)
            if err < 0.06 and slant_shape[i].leg is None:
                hit.append((i, leg))
        # a bare number is only trusted when it carries limits or its count fits
        fits = pd.multiplier > 1 and pd.multiplier == len(hit)
        if not hit or not (fits or pd.kind == DimKind.CHAMFER or pd.upper is not None):
            continue
        for i, leg in hit:
            slant_shape[i].leg = (leg, pd.build)
            drawn[k] = float(tapers[i][0 if leg == "z" else 1])
            if pd.kind == DimKind.CHAMFER:
                a0 = math.degrees(math.atan2(tapers[i][0], tapers[i][1]))
                slant_shape[i].from_radial = min((pd.angle_deg, 90 - pd.angle_deg), key=lambda v, a0=a0: abs(v - a0))
        on_taper[k] = hit
        used[k] = f"{d.raw} → {len(hit)} taper(s) {pd.build:g} long"

    # Angles: check against the drawn slanted sides (flank angle to the radial / axial direction,
    # and the included angle of a V between two flanks).
    slants = [m for m in mains if m.orient == "slanted"]
    angs = set()
    for m in slants:
        dz, dr = abs(m.p1[0] - m.p0[0]), abs(m.p1[1] - m.p0[1])
        a = math.degrees(math.atan2(dz, dr))  # from radial
        angs.update({round(a, 2), round(90 - a, 2), round(2 * a, 2), round(180 - 2 * a, 2)})
    angs_arr = np.array(sorted(angs)) if angs else np.zeros(0)
    for k, d in enumerate(dims):
        pd = d.parsed
        if k in used or pd.kind != DimKind.ANGLE or not len(angs_arr) or pd.value is None:
            continue
        j = int(np.argmin(np.abs(angs_arr - pd.value)))
        lo = pd.lower if pd.lower is not None else pd.value - 0.5
        hi = pd.upper if pd.upper is not None else pd.value + 0.5
        if lo - 0.05 <= angs_arr[j] <= hi + 0.05:
            used[k] = f"check: drawn angle {angs_arr[j]:.2f}° within {lo:g}–{hi:g}° → OK"
            on_slant[k] = float(angs_arr[j])
            if abs(angs_arr[j] - pd.value) < 0.15:  # drawn at the printed angle: make it exact
                on_slant[k] = float(pd.value)
                for i, sh in slant_shape.items():
                    m = mains[i]
                    a = math.degrees(math.atan2(abs(m.p1[0] - m.p0[0]), abs(m.p1[1] - m.p0[1])))
                    v = min((pd.value, 90 - pd.value, pd.value / 2, 90 - pd.value / 2), key=lambda v: abs(v - a))
                    if sh.from_radial is None and abs(v - a) < 0.15:
                        sh.from_radial = v

    for k, d in enumerate(dims):
        if k not in used:
            pd = d.parsed
            why = (
                "basic dimension to a point that is not a profile corner" if pd.is_basic else "no matching feature in the section"
            )
            if pd.limit_kind == "MIN" and "THICK" in pd.words:
                webs = [abs(zs[a] - zs[b]) for a in range(len(zs)) for b in range(a + 1, len(zs))]
                thin = min(webs) if webs else float("nan")
                used[k] = f"check: thinnest axial wall {thin:.3f} ≥ {pd.value:g} → {'OK' if thin >= pd.value - 1e-6 else 'FAIL'}"
                continue
            notes.append(f"{d.raw}: not used ({why}).")

    # ---- rebuild corners
    z_off = z_mid if sym_pairs else 0.0
    shapes_by_line = {id(mains[i]): sh for i, sh in slant_shape.items()}

    def line_of(m: MainLine):
        sh = shapes_by_line.get(id(m))
        return _slant_line(m, sh, zs, rs, z_off) if sh else _line_of(m, zs, rs)

    def corner(a: MainLine, b: MainLine):
        return _intersect(line_of(a), line_of(b))

    pts = [corner(mains[i - 1], mains[i]) for i in range(len(mains))]  # start corner of mains[i]
    # How far did the dimensions move the sides?  Corners beyond that mean the outline was misread.
    move_z = float(np.max(np.abs(zs - (zm - z_off)))) if len(zm) else 0.0
    move_r = float(np.max(np.abs(rs - rm))) if len(rm) else 0.0
    shift = math.hypot(move_z, move_r)
    z0, r0, z1, r1 = poly.bounds
    room = 2.0 + 2 * shift
    for z, r in pts:
        if not (z0 - z_off - room <= z <= z1 - z_off + room and r0 - room <= r <= r1 + room):
            raise SectionError(
                f"The section outline could not be rebuilt: a corner fell at z={z:.1f}, r={r:.1f}, outside the drawn view."
            )
    segs_out: list[ProfileSegment] = []
    n = len(mains)
    # corner i sits at the start of mains[i]; its treatment is treat_after[i-1]
    trims = []
    corner_shift = 0.0
    for i in range(n):
        t = treat_after[i - 1]
        P = np.array(pts[i])
        A = np.array(pts[i - 1])  # previous corner
        B = np.array(pts[(i + 1) % n])  # next corner
        a = (A - P) / np.linalg.norm(A - P)
        b = (B - P) / np.linalg.norm(B - P)
        theta = math.acos(max(-1, min(1, float(a @ b))))
        if t.kind != "sharp":
            # distance between the drawn and the built corner curve
            f = (1 / math.sin(theta / 2) - 1) if t.kind == "fillet" else math.cos(theta / 2)
            corner_shift = max(corner_shift, abs(t.size - t.measured) * f)
        if t.kind == "sharp":
            trims.append((P, P, None))
        elif t.kind == "chamfer":
            trims.append((P + a * t.size, P + b * t.size, None))
        else:
            dist = t.size / math.tan(theta / 2)
            bis = (a + b) / np.linalg.norm(a + b)
            c = P + bis * t.size / math.sin(theta / 2)
            mid = c + (P - c) / np.linalg.norm(P - c) * t.size
            trims.append((P + a * dist, P + b * dist, (c, mid, t.size)))
    for i in range(n):
        T_in, T_out, arc = trims[i]
        if arc is None:
            if np.linalg.norm(T_out - T_in) > 1e-9:
                segs_out.append(ProfileSegment(kind="line", start=_t(T_in), end=_t(T_out), face="cone", note="chamfer"))
        else:
            c, mid, rr = arc
            segs_out.append(
                ProfileSegment(
                    kind="arc",
                    start=_t(T_in),
                    end=_t(T_out),
                    mid=_t(mid),
                    center=_t(c),
                    radius=float(rr),
                    face="torus",
                    note="fillet",
                )
            )
        nxt_in = trims[(i + 1) % n][0]
        m = mains[i]
        face = {"axial": "cylinder", "radial": "plane", "slanted": "cone"}[m.orient]
        segs_out.append(ProfileSegment(kind="line", start=_t(T_out), end=_t(nxt_in), face=face))
    # remove zero-length and close exactly
    segs_out = [s for s in segs_out if math.dist(s.start, s.end) > 1e-9]
    for k in range(len(segs_out)):
        nxt = segs_out[(k + 1) % len(segs_out)]
        segs_out[k] = segs_out[k].model_copy(update={"end": nxt.start})

    # ---- where each dimension belongs on the finished profile (for the 3D view)
    annotations: list[Placed] = []
    z_centre = 0.0 if sym_pairs else float(zs.min() + zs.max()) / 2
    for k, (j, ref) in on_level.items():
        annotations.append(Placed("diameter", dims[k].raw, a=float(rs[j]), reference=ref, index=k))
    for k, (i, j, ref) in on_span.items():
        zb = z_centre if j == -1 else float(zs[j])
        annotations.append(
            Placed("linear", dims[k].raw, a=float(zs[i]), b=z_centre if j == -1 else float(zs[j]), reference=ref, index=k)
        )
    for k, group in on_corner.items():
        where = []
        for i, t in enumerate(treat_after):
            if any(t is g for g in group):
                t_in, t_out, arc = trims[(i + 1) % n]
                where.append(_t(arc[1]) if arc else _t((t_in + t_out) / 2))
        pd = dims[k].parsed
        kind = "radius" if pd.kind == DimKind.RADIUS else "chamfer"
        annotations.append(
            Placed(kind, dims[k].raw, value=float(group[0].size), points=where, angle_deg=pd.angle_deg or 45.0, index=k)
        )
    for k, hits in on_taper.items():
        ends = [(trims[i][1], trims[(i + 1) % n][0]) for i, _ in hits]
        pd = dims[k].parsed
        if pd.kind == DimKind.CHAMFER:
            annotations.append(
                Placed(
                    "chamfer",
                    dims[k].raw,
                    value=pd.build,
                    points=[_t((p + q) / 2) for p, q in ends],
                    angle_deg=pd.angle_deg,
                    index=k,
                )
            )
        else:
            p, q = ends[0]
            annotations.append(Placed("linear", dims[k].raw, a=float(p[0]), b=float(q[0]), index=k))
    for k, ang in on_slant.items():
        where = []
        for i, m in enumerate(mains):
            if m.orient != "slanted":
                continue
            p, q = trims[i][1], trims[(i + 1) % n][0]
            a = math.degrees(math.atan2(abs(q[0] - p[0]), abs(q[1] - p[1])))
            if min(abs(ang - v) for v in (a, 90 - a, 2 * a, 180 - 2 * a)) < 0.1:
                where.append(_t((p + q) / 2))
        annotations.append(Placed("angle", dims[k].raw, value=ang, points=where, reference=True, index=k))
    for a in annotations:
        pd = dims[a.index].parsed
        a.text = printed_text(a.raw, a.kind, pd.build, pd.is_limit_pair, pd.angle_deg)
        if not pd.is_limit_pair and abs(pd.build - pd.value) > 1e-9:  # the user's own size, then the sheet's text
            sign = {"diameter": "Ø", "radius": "R"}.get(a.kind, "")
            a.text = f"{sign}{pd.build:.10g} ({a.text.strip('()')})"

    part = RevolvedPart(
        segments=segs_out,
        scale=ScaleReference(kind="drawing_scale", value_mm=scale, drawing_units_per_mm=scale),
        symmetric=bool(sym_pairs) and symmetric,
        source=f"section view {lab.text.strip()}",
        notes=notes,
        info=info,
    )
    return SectionResult(
        part=part,
        dims=dims,
        drawn=drawn,
        chain=chain,
        used=used,
        view_bbox=bb,
        scale=scale,
        drawn_profile=poly,
        intended_shift=shift + corner_shift,
        annotations=annotations,
    )


@dataclass
class SlantShape:
    """What the drawing says about one slanted side."""

    from_radial: float | None = None  # exact angle to the radial direction, degrees
    leg: tuple[str, float] | None = None  # ("z" | "r", length) of a taper
    taper: tuple | None = None  # (dz, dr, sign z, sign r, face, cylinder) when it joins a face and a cylinder


def _corner_of(slant: MainLine, level: MainLine):
    """The drawn corner between a slanted side and a neighbouring straight one."""
    p0, p1 = np.array(slant.p0), np.array(slant.p1)
    u = p1 - p0
    q = np.array(level.p0)
    axis = 1 if level.orient == "axial" else 0
    return p0 + u * (q[axis] - p0[axis]) / u[axis]


def _slant_line(m: MainLine, sh: SlantShape, zs, rs, z_off: float):
    """Line of a slanted side.  A taper moves with the face and the cylinder it joins, so its length
    and angle stay as drawn / dimensioned; other flanks (grooves) stay where they are drawn."""
    p0, p1 = np.array(m.p0, float), np.array(m.p1, float)
    u = p1 - p0
    if sh.from_radial is not None:
        a = math.radians(sh.from_radial)
        u = np.array([math.copysign(math.sin(a), u[0]), math.copysign(math.cos(a), u[1])])
    u = u / np.linalg.norm(u)
    if sh.taper is None:
        return (p0 + p1) / 2 - np.array([z_off, 0.0]), u
    dz, dr, sz, sr, face, cyl = sh.taper
    slope = abs(u[0] / u[1])  # dz per dr
    if sh.leg is not None and sh.leg[0] == "r":
        dz = sh.leg[1] * slope
    elif sh.leg is not None:
        dz = sh.leg[1]
    return np.array([zs[face.level] + sz * dz, rs[cyl.level]]), u


def _t(p) -> tuple[float, float]:
    return (round(float(p[0]), 9), round(float(p[1]), 9))


def _line_of(m: MainLine, zs, rs):
    """Infinite line (point, direction) of a main side in solved coordinates."""
    if m.orient == "axial":
        return np.array([0.0, rs[m.level]]), np.array([1.0, 0.0])
    if m.orient == "radial":
        return np.array([zs[m.level], 0.0]), np.array([0.0, 1.0])
    p0, p1 = np.array(m.p0), np.array(m.p1)
    return p0, (p1 - p0) / np.linalg.norm(p1 - p0)


def _intersect(L1, L2):
    (p, u), (q, v) = L1, L2
    M = np.array([u, -v]).T
    if abs(np.linalg.det(M)) < 1e-12:
        raise SectionError("Two consecutive profile sides are parallel; cannot form a corner.")
    s, _ = np.linalg.solve(M, q - p)
    return p + s * u
