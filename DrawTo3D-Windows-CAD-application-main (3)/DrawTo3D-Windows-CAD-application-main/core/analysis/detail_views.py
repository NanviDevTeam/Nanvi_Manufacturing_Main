"""Enlarged detail views ("DETAIL B  SCALE 5:1", "VIEW IN CIRCLE C  SCALE 10:1").

A detail view repeats part of the section at a larger scale, often with features the main view
leaves out or draws too small to read.  We

1. find each detail label, its scale and its outline strokes,
2. register the detail onto the main section in model millimetres (translation, plus the two
   mirror flips), by matching its strokes against the main section's strokes,
3. report how well it agrees, and merge it into the section profile: inside the region the
   detail covers, its geometry replaces the main view's.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from core.analysis.dim_parse import normalise
from core.models.drawing import Page, TextSpan

log = logging.getLogger(__name__)

DETAIL_RE = re.compile(r"^\s*(?:DETAIL(?:\s+VIEW)?|VIEW\s+IN\s+CIRCLE|VIEW)(?:\s+|\s*-\s*)([A-Z]{1,2})\b", re.I)
ENLARGED_RE = re.compile(r"^\s*ENLARGED\s+(?:VIEW|DETAIL)\s*(?:OF\s+)?(.*)$", re.I)  # named by what it shows
AGREE_MM = 0.03  # a detail differing from the main view by less than this is just registration noise
SCALE_RE = re.compile(r"SCALE\s*(\d+(?:\.\d+)?)\s*:\s*(\d+(?:\.\d+)?)", re.I)


@dataclass
class DetailView:
    name: str
    scale: float  # sheet mm per model mm
    label: TextSpan
    segs: list = field(default_factory=list)
    bbox: tuple[float, float, float, float] = (0, 0, 0, 0)
    # registration result
    flip: tuple[int, int] = (1, 1)
    offset: tuple[float, float] = (0.0, 0.0)  # model (z, r) of the detail's local origin
    agreement: float = 0.0  # share of detail strokes lying on the main section
    max_dev: float = float("nan")  # among matched points, mm
    coverage: Polygon | None = None  # region of the profile the detail shows, model (z, r)
    regions: list[Polygon] = field(default_factory=list)  # closed faces of the detail, model (z, r)
    used: bool = False
    anchored: bool = False  # placed by the detail circle on the main view
    note: str = ""


# ----------------------------------------------------------------------------- finding
def find_detail_views(page: Page, rows: list[TextSpan], heavy_clusters, main_bbox, main_scale: float) -> list[DetailView]:
    out: list[DetailView] = []
    for lab in rows:
        m = DETAIL_RE.match(normalise(lab.text))
        m = m or ENLARGED_RE.match(re.split(r"\bSCALE\b", normalise(lab.text))[0])
        if not m:
            continue
        sm = SCALE_RE.search(lab.text)
        if not sm:
            for t in rows:  # scale on the next line
                if t is lab:
                    continue
                if abs(t.cx - lab.cx) < 4 * max(lab.size, 1) and 0 < t.cy - lab.cy < 2.5 * max(lab.size, 1):
                    sm = SCALE_RE.search(t.text)
                    if sm:
                        break
        if not sm:
            continue
        scale = float(sm.group(1)) / float(sm.group(2))
        if abs(scale - main_scale) < 1e-9:
            continue  # same scale: not an enlargement
        best = None
        for segs, bb in heavy_clusters:
            if bb == main_bbox or bb[3] > lab.bbox[1] + 1:
                continue
            if not (bb[0] - 10 <= lab.cx <= bb[2] + 10):
                continue
            gap = lab.bbox[1] - bb[3]
            if gap < max(80.0, 0.15 * page.height_mm) and (best is None or gap < best[0]):
                best = (gap, segs, bb)
        if best is None:
            continue
        _, segs, bb = best
        # strokes of one detail can form several clusters (a break line, separate pieces)
        group = [(segs, bb)]
        changed = True
        while changed:
            changed = False
            gx = _union_bb([g[1] for g in group])
            for c in heavy_clusters:
                if c in group or c[1] == main_bbox:
                    continue
                b = c[1]
                if b[0] < gx[2] + 4 and b[2] > gx[0] - 4 and b[1] < gx[3] + 4 and b[3] > gx[1] - 4 and b[3] <= lab.bbox[1] + 1:
                    group.append(c)
                    changed = True
        all_segs = [s for g in group for s in g[0]]
        out.append(
            DetailView(
                m.group(1).strip().title() if len(m.group(1)) > 2 else m.group(1).upper() or "view",
                scale,
                lab,
                all_segs,
                _union_bb([g[1] for g in group]),
            )
        )
    return out


def _union_bb(bbs):
    return (min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs))


def _is_full_circle(seg) -> bool:
    """Gauge balls and similar inspection circles: a closed, round stroke."""
    p = np.asarray(seg.points, float)
    if len(p) < 8 or np.linalg.norm(p[0] - p[-1]) > 1e-3:
        return False
    c = p.mean(axis=0)
    r = np.linalg.norm(p - c, axis=1)
    return r.mean() > 0 and r.std() < 0.03 * r.mean()


# ----------------------------------------------------------------------------- registration
def _sample(lines: list[np.ndarray], step: float) -> np.ndarray:
    pts = []
    for ln in lines:
        for a, b in zip(ln, ln[1:], strict=False):
            n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
            t = np.linspace(0, 1, n, endpoint=False)[:, None]
            pts.append(a + t * (b - a))
        pts.append(ln[-1:])
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _corners(lines: list[np.ndarray]) -> np.ndarray:
    pts = [ln[0] for ln in lines] + [ln[-1] for ln in lines]
    return np.unique(np.round(np.array(pts), 4), axis=0) if pts else np.zeros((0, 2))


def _fit_circle(p: np.ndarray):
    A = np.c_[2 * p, np.ones(len(p))]
    sol, *_ = np.linalg.lstsq(A, (p**2).sum(1), rcond=None)
    c = sol[:2]
    R = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
    return c, R, float(np.abs(np.linalg.norm(p - c, axis=1) - R).max()) if R > 0 else np.inf


def detail_circle(page: Page, name: str, main_bbox, rows: list[TextSpan]):
    """The circle drawn on the main view around the region a detail enlarges, named by a letter
    next to it (it may be drawn whole, as Bézier quarters or as dashes).  Returns
    (centre, radius) in sheet mm, or None."""
    x0, y0, x1, y1 = main_bbox
    pieces: list[tuple[np.ndarray, float]] = []
    for s in page.segments:
        if s.center is not None and s.radius:
            pieces.append((np.asarray(s.center, float), float(s.radius)))
            continue
        p = np.asarray(s.points, float)
        if len(p) < 8:  # curves are flattened into many points; a rectangle's 4 corners also fit a circle
            continue
        c, R, err = _fit_circle(p)
        if 0.5 < R < 200 and err < 0.02 * R and np.ptp(p, axis=0).max() > 0.2 * R:
            pieces.append((c, R))
    names = [t for t in rows if normalise(t.text).strip() == name]
    best = None
    size = max(x1 - x0, y1 - y0)
    for c, R in pieces:
        if R > size or not (x0 - R <= c[0] <= x1 + R and y0 - R <= c[1] <= y1 + R):
            continue
        if any(np.hypot(t.cx - c[0], t.cy - c[1]) < 2.5 * R for t in names) and (best is None or R > best[1]):
            best = (c, R)
    return best


def register(detail: DetailView, main_lines_zr: list[np.ndarray], to_local, tol: float = 0.06, anchor=None, to_zr=None) -> bool:
    """Find where the detail sits on the main section.  ``to_local`` maps sheet points to
    model mm with the main view's axis orientation, up to an unknown translation."""
    strokes = [s for s in detail.segs if not _is_full_circle(s) and len(s.points) >= 2]
    if not strokes or not main_lines_zr:
        return False
    local = [np.asarray([to_local(p, detail.scale) for p in s.points], float) for s in strokes]
    main_pts = _sample(main_lines_zr, 0.02)
    tree = cKDTree(main_pts)
    main_corners = _corners(main_lines_zr)
    det_pts_all = _sample(local, 0.05)
    rng = np.random.default_rng(0)
    probe = det_pts_all[rng.choice(len(det_pts_all), min(80, len(det_pts_all)), replace=False)]
    best = (-1.0, None, None)
    for fz in (1, -1):
        for fr in (1, -1):
            F = np.array([fz, fr], float)
            dc = _corners([ln * F for ln in local])
            if len(dc) > 40:
                dc = dc[rng.choice(len(dc), 40, replace=False)]
            # every corner of the detail may land on every corner of the main view
            T = (main_corners[None, :, :] - dc[:, None, :]).reshape(-1, 2)
            T = np.unique(np.round(T, 3), axis=0)
            P = probe * F
            for chunk in np.array_split(T, max(1, len(T) // 4000)):
                d, _ = tree.query((P[None, :, :] + chunk[:, None, :]).reshape(-1, 2), distance_upper_bound=tol)
                score = np.isfinite(d).reshape(len(chunk), -1).mean(axis=1)
                k = int(np.argmax(score))
                if score[k] > best[0]:
                    best = (float(score[k]), F, chunk[k])
    score, F, t = best
    detail.anchored = False
    if (F is None or score < 0.5) and anchor is not None and to_zr is not None:
        # Too little shared geometry (the main view simplifies what the detail shows):
        # centre the detail on its circle on the main view.
        c, _R = anchor
        bx = detail.bbox
        F = np.array([1.0, 1.0])
        t = np.asarray(to_zr(c), float) - np.asarray(to_local(((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2), detail.scale), float)
        detail.anchored = True
    if F is None:
        return False
    P = det_pts_all * F
    # refine on all points with a shrinking capture distance: median offset of matched points
    caps = [tol, tol, tol / 2, tol / 4, tol / 8]
    if detail.anchored:
        caps = [1.0, 0.5, 0.25, 0.12, *caps]  # the circle only gives the rough position
    for cap in caps:
        d, idx = tree.query(P + t, distance_upper_bound=cap)
        ok = np.isfinite(d)
        if ok.sum() < 10:
            break
        t = t + np.median(main_pts[idx[ok]] - (P[ok] + t), axis=0)
    d, _ = tree.query(P + t)
    matched = d < tol
    detail.flip = (int(F[0]), int(F[1]))
    detail.offset = (float(t[0]), float(t[1]))
    detail.agreement = float(matched.mean())
    detail.max_dev = float(np.percentile(d[matched], 95)) if matched.any() else float("nan")
    if detail.anchored:
        detail.agreement = max(detail.agreement, 0.5)  # placed by its circle, not by shape
    placed = [ln * F + t for ln in local]
    if np.mean(np.concatenate([ln[:, 1] for ln in placed])) < 0:
        placed = [ln * np.array([1.0, -1.0]) for ln in placed]  # a detail of the lower half: mirror onto r > 0
    noded = unary_union(MultiLineString([LineString(ln) for ln in placed if len(ln) >= 2]))
    faces = [p for p in polygonize(noded) if p.area > 1e-4]
    detail.regions = faces
    detail.coverage = unary_union(faces).buffer(0) if faces else None
    return detail.agreement >= 0.5


def _shown_region(dv: DetailView, profile: Polygon):
    """What the detail shows: its closed faces, plus the open pockets between them and the
    part's surface (a groove is air the detail shows; the area beyond a break line is not)."""
    cov = dv.coverage
    hull = cov.convex_hull
    boundary = profile.exterior
    extra = []
    pockets = hull.difference(cov)
    for g in getattr(pockets, "geoms", [pockets]):
        if g.is_empty or g.area < 1e-4:
            continue
        ring = g.exterior
        n = max(20, int(ring.length / 0.05))
        pts = [ring.interpolate(i / n, normalized=True) for i in range(n)]
        on_surface = np.mean([boundary.distance(p) < 0.05 for p in pts])
        if on_surface >= 0.15:  # the pocket opens onto the main view's outline
            extra.append(g)
    return unary_union([cov, *extra]).buffer(0) if extra else cov


def merge(profile: Polygon, details: list[DetailView], fuzz: float = 0.0) -> Polygon:
    """Inside each registered detail's coverage, take the detail's material faces instead of
    the main view's.  ``fuzz`` (scans) is how far the two views may disagree by drawing accuracy alone.
    A detail face is material when most of it is material in the main view.
    """
    out = profile
    for dv in details:
        if dv.coverage is None or not dv.regions:
            continue
        cov = _shown_region(dv, profile)
        if cov.intersection(profile).area < 1e-4:
            continue
        mat = [
            f
            for f in dv.regions
            if f.intersection(profile).area > 0.5 * f.area or profile.contains(Point(f.representative_point()))
        ]
        if not mat:
            continue
        rest = out.difference(cov)
        if fuzz and rest.buffer(-fuzz, join_style=2).is_empty:
            rest = Polygon()  # only slivers: the detail shows the whole section
        merged = unary_union([rest, *mat]).buffer(0)
        # remove hairline walls/slivers left where the detail meets the main view's outline
        merged = merged.buffer(-1e-3, join_style=2).buffer(1e-3, join_style=2)
        if merged.geom_type == "MultiPolygon":
            merged = max(merged.geoms, key=lambda g: g.area)
        if merged.is_empty or abs(merged.area - out.area) > 0.25 * out.area:
            dv.note = "merge rejected (changed the area too much)"
            continue
        dev = out.hausdorff_distance(merged)
        if dev < AGREE_MM:
            dv.note = f"agrees with the main view (within {dev:.3f} mm)"
            continue
        changed = out.symmetric_difference(merged).area
        out = merged
        dv.used = True
        dv.note = f"changed {changed:.3f} mm² of the profile, up to {dev:.3f} mm"
    return out
