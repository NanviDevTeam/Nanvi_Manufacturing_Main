"""Hatched cross-section material polygon extraction (Shapely-backed).

Ported from DrawTo3D's ``core/analysis/hatch_section.py`` concept:
When CAD exports draw outline, dimension, and hatch strokes with the same
stroke width, hatching directly marks cut material. We detect parallel,
evenly-spaced slanted hatch families (30/45/60/120/135/150 deg), polygonize
all strokes in each hatch cluster's region via ``shapely.ops.polygonize`` +
``unary_union``, select faces touched by hatch lines via ``STRtree``, and union
them into clean material cross-section polygons.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Sequence

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

Segment2D = tuple[tuple[float, float], tuple[float, float]]
_HATCH_ANGLES = (30, 45, 60, 120, 135, 150)
_MIN_HATCH = 6


def find_hatch_lines(
    segments: Sequence[Segment2D],
    *,
    scanned: bool = False,
    min_len: float = 0.8,
) -> list[Segment2D]:
    """Identify parallel, evenly-spaced slanted strokes forming section hatch patterns."""
    fam: dict[int, list[Segment2D]] = defaultdict(list)
    tilt, miss = (1.2, 0.18) if scanned else (0.7, 0.08)

    for a, b in segments:
        if math.dist(a, b) < min_len:
            continue
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180.0
        nearest = min(_HATCH_ANGLES, key=lambda t: abs(ang - t))
        if abs(ang - nearest) < tilt:
            fam[nearest].append((a, b))

    out: list[Segment2D] = []
    for ang, lines in fam.items():
        if len(lines) < _MIN_HATCH:
            continue
        n = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))], dtype=np.float64)
        mids = np.array([((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5) for a, b in lines], dtype=np.float64)
        off = mids @ n
        max_pitch = max(12.0, float(np.ptp(off)) * 0.35)
        for i, ln in enumerate(lines):
            near = np.linalg.norm(mids - mids[i], axis=1) < max(60.0, max_pitch * 6.0)
            d = np.unique(np.round(off[near] - off[i], 2))
            pitches = d[(np.abs(d) > 0.3) & (np.abs(d) < max_pitch)]
            pitch_ok = any(
                all(float(np.min(np.abs(d - k * p))) < max(miss, abs(p) * 0.08) for k in (2, 3))
                for p in pitches
            )
            if pitch_ok:
                out.append(ln)
    return out


def _group_hatch_lines(lines: Sequence[Segment2D], gap: float = 15.0) -> list[list[int]]:
    mids = np.array([((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5) for a, b in lines], dtype=np.float64)
    left = set(range(len(lines)))
    groups: list[list[int]] = []
    while left:
        stack = [left.pop()]
        grp: list[int] = []
        while stack:
            i = stack.pop()
            grp.append(i)
            nbrs = [j for j in list(left) if float(np.hypot(*(mids[i] - mids[j]))) < gap]
            for j in nbrs:
                left.discard(j)
                stack.append(j)
        groups.append(grp)
    return groups


def extract_hatched_material_polygons(
    segments: Sequence[Segment2D],
    *,
    scanned: bool = False,
    cluster_gap: float = 15.0,
    min_area: float = 5.0,
) -> list[Polygon]:
    """Recover solid cross-section material polygons directly from hatched section regions."""
    hl = find_hatch_lines(segments, scanned=scanned)
    if not hl:
        return []

    out: list[Polygon] = []
    for grp in _group_hatch_lines(hl, gap=cluster_gap):
        if len(grp) < _MIN_HATCH:
            continue
        lines = [hl[i] for i in grp]
        pts_arr = np.array(lines, dtype=np.float64).reshape(-1, 2)
        (x0, y0), (x1, y1) = pts_arr.min(0) - 8.0, pts_arr.max(0) + 8.0

        strokes: list[LineString] = []
        for a, b in segments:
            if max(a[0], b[0]) < x0 or min(a[0], b[0]) > x1 or max(a[1], b[1]) < y0 or min(a[1], b[1]) > y1:
                continue
            if math.dist(a, b) > 1e-6:
                strokes.append(LineString([a, b]))
        if not strokes:
            continue

        faces = [f for f in polygonize(unary_union(strokes)) if float(f.area) > 1e-4]
        if not faces:
            continue

        tree = STRtree(faces)
        hit: set[int] = set()
        for a, b in lines:
            seg_len = math.dist(a, b)
            n_samples = max(5, int(seg_len / max(0.25, seg_len / 20.0)))
            skip = min(0.35 / max(seg_len, 1e-9), 0.35) if scanned else 0.05
            for t in np.linspace(skip, 1.0 - skip, n_samples + 2)[1:-1]:
                pt = Point(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                hit.update(int(k) for k in tree.query(pt, predicate="dwithin", distance=0.05))
        if not hit:
            continue

        merged = unary_union([faces[k] for k in hit]).buffer(0.005, join_style=2).buffer(-0.005, join_style=2)
        geoms = getattr(merged, "geoms", [merged])
        for g in geoms:
            if g.geom_type == "Polygon" and float(g.area) >= min_area:
                out.append(g)
    return out


def find_mirrored_section_pairs(
    polys: Sequence[Polygon],
    *,
    area_tol_ratio: float = 0.03,
    align_tol: float = 0.5,
) -> list[tuple[Polygon, Polygon]]:
    """Pair symmetric `(upper, lower)` or `(left, right)` halves of a full revolved section view."""
    pairs: list[tuple[Polygon, Polygon]] = []
    for i, a in enumerate(polys):
        aa = float(a.area)
        if aa <= 0:
            continue
        A = a.bounds
        for b in polys[i + 1 :]:
            ba = float(b.area)
            if abs(aa - ba) > area_tol_ratio * aa:
                continue
            B = b.bounds
            same_x = abs(A[0] - B[0]) <= align_tol and abs(A[2] - B[2]) <= align_tol
            same_y = abs(A[1] - B[1]) <= align_tol and abs(A[3] - B[3]) <= align_tol
            if same_x != same_y:
                pairs.append((a, b))
    return sorted(pairs, key=lambda pair: -float(pair[0].area))


__all__ = [
    "extract_hatched_material_polygons",
    "find_hatch_lines",
    "find_mirrored_section_pairs",
]
