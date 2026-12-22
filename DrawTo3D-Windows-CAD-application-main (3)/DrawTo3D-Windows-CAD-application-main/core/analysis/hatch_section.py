"""Find a section view by its hatching.

Some CAD exports draw outline, dimension and hatch lines with one stroke width, so the outline
cannot be picked by weight.  Hatching marks cut material directly: split the view into faces
with *all* its strokes, keep the faces that touch hatch lines, and join them.  Centre lines,
extension lines and the hatch itself only subdivide the material, so the union removes them.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from core.models.drawing import Page, Segment, SegmentKind

MIN_HATCH = 8


def hatch_lines(page: Page, least: int = MIN_HATCH) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Straight slanted strokes that belong to a family of parallel, evenly spaced lines."""
    fam = defaultdict(list)
    tilt, miss = (1.2, 0.16) if page.scanned else (0.6, 0.06)  # a scan is read to about a pixel
    for s in page.segments:
        if len(s.points) != 2:
            continue
        a, b = s.points
        if math.dist(a, b) < 0.8:
            continue
        ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 180
        if min(abs(ang - t) for t in (30, 45, 60, 120, 135, 150)) < tilt:
            fam[min((30, 45, 60, 120, 135, 150), key=lambda t: abs(ang - t)) if page.scanned else round(ang)].append((a, b))
    out = []
    for ang, lines in fam.items():
        if len(lines) < least:
            continue
        n = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
        mids = np.array([((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in lines])
        off = mids @ n
        for i, ln in enumerate(lines):
            near = np.linalg.norm(mids - mids[i], axis=1) < 60
            d = np.unique(np.round(off[near] - off[i], 2))
            # evenly spaced: neighbours at p, 2p, 3p on one side.  Other lines may lie between them
            # (the two halves of a section are often hatched out of step with each other).
            pitch_ok = any(all(np.min(np.abs(d - k * p)) < miss for k in (2, 3)) for p in d[(np.abs(d) > 0.3) & (np.abs(d) < 12)])
            if pitch_ok:
                out.append(ln)
    return out


def _groups(lines, gap: float):
    mids = np.array([((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in lines])
    left, groups = set(range(len(lines))), []
    while left:
        stack, grp = [left.pop()], []
        while stack:
            i = stack.pop()
            grp.append(i)
            for j in [j for j in left if np.hypot(*(mids[i] - mids[j])) < gap]:
                left.discard(j)
                stack.append(j)
        groups.append(grp)
    return groups


def material_polygons(page: Page) -> list:
    """Hatched regions of the sheet as polygons (sheet mm)."""
    hl = hatch_lines(page)
    out = []
    for grp in _groups(hl, 15.0) if hl else []:
        if len(grp) < MIN_HATCH:
            continue
        lines = [hl[i] for i in grp]
        P = np.array(lines).reshape(-1, 2)
        (x0, y0), (x1, y1) = P.min(0) - 8, P.max(0) + 8
        strokes = []
        for s in page.segments:
            q = np.asarray(s.points, float)
            if len(q) < 2 or q[:, 0].max() < x0 or q[:, 0].min() > x1 or q[:, 1].max() < y0 or q[:, 1].min() > y1:
                continue
            strokes.append(LineString(q))
        faces = [f for f in polygonize(unary_union(strokes)) if f.area > 1e-4]
        if not faces:
            continue
        tree = STRtree(faces)
        hit: set[int] = set()
        for a, b in lines:
            # sample densely: an extension line may cut a short piece off the end of a hatch line
            n = max(5, int(math.dist(a, b) / 0.15))
            skip = min(0.35 / max(math.dist(a, b), 1e-9), 0.35) if page.scanned else 0.0  # ends may poke out a little
            for t in np.linspace(skip, 1 - skip, n + 2)[1:-1]:
                pt = Point(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
                hit.update(int(k) for k in tree.query(pt, predicate="dwithin", distance=0.01))
        if page.scanned:
            _add_slivers(faces, tree, hit)
        mat = unary_union([faces[k] for k in hit]).buffer(0.005, join_style=2).buffer(-0.005, join_style=2)
        out.extend(g for g in getattr(mat, "geoms", [mat]) if g.area > 5)
    return out


def outlined_materials(page: Page) -> list:
    """Hatched regions bounded by the thicker strokes only, so extension lines and symbols do not cut them up."""
    lines = hatch_lines(page, 4)
    if len(lines) < 4:
        return []
    mids = [Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in lines]
    P = np.array(lines).reshape(-1, 2)
    (x0, y0), (x1, y1) = P.min(0) - 60, P.max(0) + 60
    widths = sorted({round(s.width, 2) for s in page.segments})
    hatching = {frozenset((tuple(a), tuple(b))) for a, b in lines}
    out = []
    for w in widths[:6]:
        strokes = []
        for s in page.segments:
            if s.width < w - 0.011 or len(s.points) < 2 or frozenset(map(tuple, s.points)) in hatching:
                continue
            q = np.round(np.asarray(s.points, float), 2)
            if q[:, 0].max() < x0 or q[:, 0].min() > x1 or q[:, 1].max() < y0 or q[:, 1].min() > y1:
                continue
            if len(np.unique(q, axis=0)) > 1:
                strokes.append(LineString(q))
        faces = [f for f in polygonize(unary_union(strokes)) if f.area > 0.05] if strokes else []
        if not faces:
            continue
        tree = STRtree(faces)
        n = np.zeros(len(faces), int)
        for m in mids:
            for k in tree.query(m, predicate="within"):
                n[k] += 1
        # hatched evenly: a region with one stray slanted stroke in it is not material
        mat = unary_union([f for f, c in zip(faces, n, strict=True) if c]).buffer(0.01, join_style=2).buffer(-0.01, join_style=2)
        out.extend(g for g in getattr(mat, "geoms", [mat]) if g.area > 20 and g.geom_type == "Polygon")
    return out


def scanned_materials(page: Page, reach: float = 0.6) -> list:
    """Hatched regions of a scan, whose outline has small gaps: every stroke is made ``reach`` mm longer."""
    lines = [LineString(q) for q in hatch_lines(page, 4)]
    if len(lines) < 4:
        return []
    hatching = {frozenset((tuple(a), tuple(b))) for a, b in (ln.coords for ln in lines)}
    area = unary_union(lines).buffer(25)
    strokes = []
    for s in page.segments:
        q = np.asarray(s.points, float)
        if len(q) < 2 or frozenset(map(tuple, s.points)) in hatching or math.dist(q[0], q[-1]) < 0.3:
            continue
        if not area.intersects(LineString(q)):
            continue
        for end, inner in ((0, 1), (-1, -2)):
            d = q[end] - q[inner]
            size = math.hypot(*d)
            if size > 0.2:
                q[end] = q[end] + d / size * min(reach, size)
        strokes.append(LineString(np.round(q, 2)))
    faces = [f for f in polygonize(unary_union(strokes)) if f.area > 0.1] if strokes else []
    tree = STRtree(lines)
    mat = []
    for f in faces:
        inside = sum(lines[k].intersection(f).length for k in tree.query(f))
        if inside > max(0.4, 0.04 * f.area):  # strokes a few mm apart at most
            mat.append(f)
    whole = unary_union(mat).buffer(0.15, join_style=2).buffer(-0.3, join_style=2).buffer(0.15, join_style=2)
    return [Polygon(g.exterior) for g in getattr(whole, "geoms", [whole]) if g.area > 10 and g.geom_type == "Polygon"]


def _add_slivers(faces, tree, hit: set[int], largest: float = 1.0) -> None:
    """Small faces that no hatch line runs through, but that lie mostly between hatched ones."""
    for _ in range(3):
        new = set()
        for k, f in enumerate(faces):
            if k in hit or f.area > largest:
                continue
            shared = sum(f.boundary.intersection(faces[j].boundary).length for j in map(int, tree.query(f)) if j in hit)
            if shared > 0.6 * f.length:
                new.add(k)
        if not new:
            return
        hit |= new


def mirrored_pairs(polys) -> list[tuple]:
    """(upper, lower) or (left, right) halves of one full section, largest first."""
    pairs = []
    for i, a in enumerate(polys):
        for b in polys[i + 1 :]:
            if abs(a.area - b.area) > 0.03 * a.area:
                continue
            A, B = a.bounds, b.bounds
            same_x = abs(A[0] - B[0]) < 0.3 and abs(A[2] - B[2]) < 0.3
            same_y = abs(A[1] - B[1]) < 0.3 and abs(A[3] - B[3]) < 0.3
            if same_x != same_y:
                pairs.append((a, b))
    return sorted(pairs, key=lambda p: -p[0].area)


def as_segments(polys, width: float) -> list[Segment]:
    return [Segment(kind=SegmentKind.POLYLINE, points=[tuple(c) for c in p.exterior.coords], width=width) for p in polys]
