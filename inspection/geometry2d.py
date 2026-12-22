"""Shapely-backed 2D geometry engine for reliable 2D-to-3D CAD reconstruction.

Provides topology-safe polygon repair, segment noding & planar polygonization,
exact containment/intersection/distance queries, loop hierarchy resolution,
and hole-to-boundary clearance checks using GEOS via ``shapely>=2.0``.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from shapely import make_valid
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

Point2D = tuple[float, float]
Segment2D = tuple[Point2D, Point2D]


def _extract_polygons(geom: BaseGeometry | None, *, min_area: float = 0.0) -> list[Polygon]:
    """Recursively collect valid non-empty ``Polygon`` parts from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    gtype = geom.geom_type
    if gtype == "Polygon":
        poly = geom  # type: ignore[assignment]
        return [poly] if float(poly.area) > min_area else []
    if hasattr(geom, "geoms"):
        out: list[Polygon] = []
        for sub in geom.geoms:  # type: ignore[attr-defined]
            out.extend(_extract_polygons(sub, min_area=min_area))
        return out
    return []


def _normalize_coords(points: Sequence[Sequence[float]]) -> list[Point2D]:
    """Filter finite 2D coordinates and strip consecutive duplicates."""
    out: list[Point2D] = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            continue
        x, y = float(p[0]), float(p[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if not out or math.hypot(x - out[-1][0], y - out[-1][1]) > 1e-9:
            out.append((x, y))
    if len(out) >= 2 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()
    return out


def _ring_coords(
    poly: Polygon,
    *,
    precision: int | None = None,
) -> list[Point2D]:
    """Return exterior ring vertices without the repeated closing point."""
    coords = list(poly.exterior.coords)[:-1]
    if precision is not None:
        return [(round(float(x), precision), round(float(y), precision)) for x, y in coords]
    return [(float(x), float(y)) for x, y in coords]


def ensure_valid_polygon(
    points: Sequence[Sequence[float]],
    *,
    min_area: float = 1e-6,
    simplify_tol: float = 0.0,
    ccw: bool = True,
) -> Optional[Polygon]:
    """Build a valid, simple, oriented Shapely ``Polygon`` from raw 2D points.

    Repairs self-intersections (bow-ties, figure-8s, zero-area spikes) via
    ``shapely.make_valid``, selects the dominant polygon component if split,
    optionally simplifies collinear/noisy vertices while preserving topology,
    and enforces CCW (``ccw=True``) or CW (``ccw=False``) winding.
    """
    coords = _normalize_coords(points)
    if len(coords) < 3:
        return None
    poly = Polygon(coords)
    if not poly.is_valid:
        repaired = make_valid(poly)
        polys = _extract_polygons(repaired, min_area=min_area)
        if not polys:
            return None
        poly = max(polys, key=lambda p: float(p.area))
    if float(poly.area) <= min_area:
        return None

    # Always strip exact collinear vertices via preserve_topology=True; use caller tol if larger
    tol = max(0.0, float(simplify_tol))
    simplified = poly.simplify(tol, preserve_topology=True)
    if not simplified.is_valid:
        simplified = make_valid(simplified)
    polys = _extract_polygons(simplified, min_area=min_area)
    if polys:
        poly = max(polys, key=lambda p: float(p.area))

    poly = orient(poly, sign=1.0 if ccw else -1.0)
    return poly if float(poly.area) > min_area and len(poly.exterior.coords) >= 4 else None


def clean_polygon_points(
    points: Sequence[Sequence[float]],
    *,
    min_area: float = 1e-6,
    simplify_tol: float = 0.0,
    ccw: bool = True,
    precision: int | None = None,
) -> list[Point2D]:
    """Return validated, self-intersection-free, oriented ``(x, y)`` polygon vertices."""
    poly = ensure_valid_polygon(
        points,
        min_area=min_area,
        simplify_tol=simplify_tol,
        ccw=ccw,
    )
    if poly is None:
        return []
    return _ring_coords(poly, precision=precision)


def polygon_signed_area(points: Sequence[Sequence[float]]) -> float:
    """Compute signed area of a 2D polygon (positive for CCW, negative for CW)."""
    coords = _normalize_coords(points)
    if len(coords) < 3:
        return 0.0
    from shapely.geometry.polygon import signed_area

    return float(signed_area(Polygon(coords).exterior))


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    """Compute non-negative valid area of a 2D polygon."""
    poly = ensure_valid_polygon(points, min_area=0.0)
    return float(poly.area) if poly is not None else 0.0


def _snap_segments(
    segments: Sequence[Segment2D],
    snap_tol: float,
) -> list[LineString]:
    """Snap near-coincident segment endpoints in O(N) using spatial grid buckets."""
    tol = max(1e-6, float(snap_tol))
    inv_tol = 1.0 / tol
    buckets: dict[tuple[int, int], list[int]] = {}
    canonical: list[Point2D] = []

    def snap(pt: Point2D) -> Point2D:
        px, py = float(pt[0]), float(pt[1])
        gx = int(math.floor(px * inv_tol))
        gy = int(math.floor(py * inv_tol))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for idx in buckets.get((gx + dx, gy + dy), ()):
                    vx, vy = canonical[idx]
                    if abs(px - vx) <= tol and abs(py - vy) <= tol and math.hypot(px - vx, py - vy) <= tol:
                        return (vx, vy)
        idx = len(canonical)
        canonical.append((px, py))
        buckets.setdefault((gx, gy), []).append(idx)
        return (px, py)

    lines: list[LineString] = []
    for p1, p2 in segments:
        if not (
            math.isfinite(p1[0])
            and math.isfinite(p1[1])
            and math.isfinite(p2[0])
            and math.isfinite(p2[1])
        ):
            continue
        a = snap(p1)
        b = snap(p2)
        if math.hypot(a[0] - b[0], a[1] - b[1]) <= 1e-9:
            continue
        lines.append(LineString([a, b]))
    return lines


def _deduplicate_polygons(
    polys: Sequence[Polygon],
    *,
    iou_threshold: float = 0.96,
) -> list[Polygon]:
    """Deduplicate nearly identical polygons using exact Shapely IoU."""
    unique: list[Polygon] = []
    for cand in sorted(polys, key=lambda p: float(p.area), reverse=True):
        c_area = float(cand.area)
        c_bounds = cand.bounds
        duplicate = False
        for existing in unique:
            eb = existing.bounds
            if c_bounds[2] < eb[0] or eb[2] < c_bounds[0] or c_bounds[3] < eb[1] or eb[3] < c_bounds[1]:
                continue
            inter = float(cand.intersection(existing).area)
            if inter <= 0.0:
                continue
            union = c_area + float(existing.area) - inter
            if union > 0.0 and (inter / union) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            unique.append(cand)
    return unique


def chain_segments_into_loops(
    segments: Sequence[Segment2D],
    *,
    snap_tol: float = 0.05,
    min_area: float | None = None,
    simplify_tol: float | None = None,
    max_loops: int = 64,
    include_merged_outer: bool = True,
) -> list[list[Point2D]]:
    """Node unordered 2D line segments and extract clean closed CCW polygon loops.

    Uses endpoint snapping, ``shapely.ops.unary_union`` (which automatically
    nodes crossing lines and T-junctions), and ``shapely.ops.polygonize`` (which
    discards dangling spurs like leader tails and extension lines).
    """
    if not segments:
        return []
    tol = max(1e-4, float(snap_tol))
    area_floor = float(min_area) if min_area is not None else (tol * tol * 4.0)
    simp_tol = float(simplify_tol) if simplify_tol is not None else max(1e-4, tol * 0.15)

    lines = _snap_segments(segments, snap_tol=tol)
    if not lines:
        return []

    noded = unary_union(lines)
    raw_faces = list(polygonize(noded))
    if not raw_faces:
        return []

    valid_faces: list[Polygon] = []
    for face in raw_faces:
        if not face.is_valid:
            valid_faces.extend(_extract_polygons(make_valid(face), min_area=area_floor))
        elif float(face.area) > area_floor:
            valid_faces.append(face)

    if not valid_faces:
        return []

    candidates: list[Polygon] = list(valid_faces)
    # If multiple adjacent sub-faces touch (e.g. a parting/construction line crosses the part),
    # their union recovers the true outer silhouette alongside the individual faces.
    if include_merged_outer and len(valid_faces) > 1:
        merged = unary_union(valid_faces)
        candidates.extend(_extract_polygons(merged, min_area=area_floor))

    unique = _deduplicate_polygons(candidates)
    out: list[list[Point2D]] = []
    for poly in unique[:max_loops]:
        simp = poly.simplify(simp_tol, preserve_topology=True)
        if not simp.is_valid:
            simp = make_valid(simp)
        cleaned = _extract_polygons(simp, min_area=area_floor)
        if not cleaned:
            continue
        best = orient(max(cleaned, key=lambda p: float(p.area)), sign=1.0)
        pts = _ring_coords(best)
        if len(pts) >= 3:
            out.append(pts)
    return out


def polygon_contains_point(
    outer_points: Sequence[Sequence[float]],
    point: Sequence[float],
    *,
    boundary_tol: float = 1e-6,
) -> bool:
    """Return True if ``point`` lies inside or within ``boundary_tol`` of the polygon."""
    poly = ensure_valid_polygon(outer_points, min_area=0.0)
    if poly is None or len(point) < 2:
        return False
    pt = Point(float(point[0]), float(point[1]))
    if poly.covers(pt):
        return True
    return boundary_tol > 0 and float(poly.distance(pt)) <= boundary_tol


def polygon_contains_polygon(
    outer_points: Sequence[Sequence[float]],
    inner_points: Sequence[Sequence[float]],
    *,
    tol: float = 1e-3,
) -> bool:
    """Return True if the entire ``inner`` polygon lies inside ``outer`` (handles concave shapes)."""
    outer = ensure_valid_polygon(outer_points, min_area=0.0)
    inner = ensure_valid_polygon(inner_points, min_area=0.0)
    if outer is None or inner is None:
        return False
    container = outer.buffer(tol) if tol > 0 else outer
    return bool(container.covers(inner))


def polygon_iou(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
) -> float:
    """Compute exact 2D Intersection-over-Union (IoU) between two polygons."""
    pa = ensure_valid_polygon(points_a, min_area=0.0)
    pb = ensure_valid_polygon(points_b, min_area=0.0)
    if pa is None or pb is None:
        return 0.0
    inter = float(pa.intersection(pb).area)
    if inter <= 0.0:
        return 0.0
    union = float(pa.area) + float(pb.area) - inter
    return float(inter / union) if union > 0.0 else 0.0


def polygons_intersection_area(
    points_a: Sequence[Sequence[float]],
    points_b: Sequence[Sequence[float]],
) -> float:
    """Compute exact 2D intersection area between two polygons."""
    pa = ensure_valid_polygon(points_a, min_area=0.0)
    pb = ensure_valid_polygon(points_b, min_area=0.0)
    if pa is None or pb is None:
        return 0.0
    return float(pa.intersection(pb).area)


def point_to_polygon_distance(
    point: Sequence[float],
    polygon_points: Sequence[Sequence[float]],
    *,
    to_boundary: bool = True,
) -> float:
    """Compute Euclidean distance from ``point`` to a polygon or its boundary."""
    poly = ensure_valid_polygon(polygon_points, min_area=0.0)
    if poly is None or len(point) < 2:
        return float("inf")
    pt = Point(float(point[0]), float(point[1]))
    return float(poly.boundary.distance(pt) if to_boundary else poly.distance(pt))


def clip_polygon_to_bounds(
    points: Sequence[Sequence[float]],
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    *,
    min_area: float = 1e-4,
) -> list[Point2D]:
    """Clip a 2D polygon cleanly to an axis-aligned bounding box."""
    poly = ensure_valid_polygon(points, min_area=min_area)
    if poly is None or x_max <= x_min or y_max <= y_min:
        return []
    clipped = poly.intersection(box(float(x_min), float(y_min), float(x_max), float(y_max)))
    polys = _extract_polygons(clipped, min_area=min_area)
    if not polys:
        return []
    best = orient(max(polys, key=lambda p: float(p.area)), sign=1.0)
    return _ring_coords(best)


def offset_polygon(
    points: Sequence[Sequence[float]],
    distance: float,
    *,
    join_style: str = "mitre",
    min_area: float = 1e-4,
) -> list[Point2D]:
    """Offset (expand/inset) a 2D polygon by ``distance`` with clean corner handling."""
    poly = ensure_valid_polygon(points, min_area=min_area)
    if poly is None:
        return []
    res = poly.buffer(float(distance), join_style=join_style)
    polys = _extract_polygons(res, min_area=min_area)
    if not polys:
        return []
    best = orient(max(polys, key=lambda p: float(p.area)), sign=1.0)
    return _ring_coords(best)


def extract_loop_hierarchy(
    loops: Sequence[Sequence[Sequence[float]]],
    *,
    snap_tol: float = 0.05,
    min_area: float | None = None,
    iou_dedup: float = 0.96,
) -> tuple[Optional[list[Point2D]], list[list[Point2D]]]:
    """Resolve raw polygon loops into ``(outer_loop, inner_cutouts)`` using exact containment.

    Deduplicates overlapping equivalent loops by IoU and verifies that every
    returned inner cutout is wholly contained inside the outer boundary (even
    for concave L-, U-, or T-shaped parts).
    """
    tol = max(1e-4, float(snap_tol))
    area_floor = float(min_area) if min_area is not None else (tol * tol * 4.0)

    valid_polys: list[Polygon] = []
    for lp in loops:
        poly = ensure_valid_polygon(lp, min_area=area_floor, ccw=True)
        if poly is not None:
            valid_polys.append(poly)
    if not valid_polys:
        return None, []

    unique = _deduplicate_polygons(valid_polys, iou_threshold=iou_dedup)
    outer = unique[0]
    outer_area = float(outer.area)
    container = outer.buffer(tol)

    inners: list[list[Point2D]] = []
    for cand in unique[1:]:
        c_area = float(cand.area)
        if c_area >= outer_area * 0.98 or c_area <= area_floor:
            continue
        if container.covers(cand):
            inners.append(_ring_coords(orient(cand, sign=1.0)))

    return _ring_coords(orient(outer, sign=1.0)), inners


def validate_hole_positions_in_profile(
    outer_points: Sequence[Sequence[float]],
    holes: Sequence[dict[str, Any]],
    *,
    min_edge_clearance: float = 0.0,
    min_hole_spacing: float = 0.0,
) -> list[dict[str, Any]]:
    """Inspect geometric relationships of holes against a 2D outer profile and each other.

    Each item in ``holes`` should contain ``position: (x, y)`` and ``radius: float``
    (optional ``label: str``). Returns a list of diagnostic dicts for any hole
    that lies outside the profile, breaks through the boundary, or overlaps
    another hole.
    """
    outer = ensure_valid_polygon(outer_points, min_area=1e-4)
    if outer is None or not holes:
        return []

    issues: list[dict[str, Any]] = []
    parsed: list[tuple[float, float, float, str]] = []
    for idx, h in enumerate(holes):
        pos = h.get("position")
        if not isinstance(pos, (list, tuple)) or len(pos) < 2:
            continue
        x, y = float(pos[0]), float(pos[1])
        r = max(0.0, float(h.get("radius") or 0.0))
        label = str(h.get("label") or f"hole[{idx}]")
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(r)):
            continue
        parsed.append((x, y, r, label))

        pt = Point(x, y)
        edge_dist = float(outer.boundary.distance(pt))
        inside = bool(outer.covers(pt))
        if not inside:
            issues.append({
                "kind": "outside_profile",
                "hole": label,
                "position": [x, y],
                "distance_to_boundary": round(edge_dist, 4),
                "message": f"{label} at ({x:.2f}, {y:.2f}) lies {edge_dist:.2f} mm outside the 2D part profile.",
            })
        elif r > 0.0 and edge_dist < r + min_edge_clearance:
            issues.append({
                "kind": "edge_clearance",
                "hole": label,
                "position": [x, y],
                "radius": r,
                "edge_clearance": round(edge_dist - r, 4),
                "message": (
                    f"{label} at ({x:.2f}, {y:.2f}) has edge clearance "
                    f"{edge_dist - r:.2f} mm (below {min_edge_clearance:.2f} mm)."
                ),
            })

    for i in range(len(parsed)):
        x1, y1, r1, lbl1 = parsed[i]
        for j in range(i + 1, len(parsed)):
            x2, y2, r2, lbl2 = parsed[j]
            center_dist = math.hypot(x2 - x1, y2 - y1)
            gap = center_dist - r1 - r2
            if gap < min_hole_spacing:
                issues.append({
                    "kind": "hole_overlap",
                    "holes": [lbl1, lbl2],
                    "center_distance": round(center_dist, 4),
                    "gap": round(gap, 4),
                    "message": (
                        f"{lbl1} and {lbl2} overlap or are too close "
                        f"(gap {gap:.2f} mm, center distance {center_dist:.2f} mm)."
                    ),
                })
    return issues


__all__ = [
    "chain_segments_into_loops",
    "clean_polygon_points",
    "clip_polygon_to_bounds",
    "ensure_valid_polygon",
    "extract_loop_hierarchy",
    "offset_polygon",
    "point_to_polygon_distance",
    "polygon_area",
    "polygon_contains_point",
    "polygon_contains_polygon",
    "polygon_iou",
    "polygon_signed_area",
    "polygons_intersection_area",
    "validate_hole_positions_in_profile",
]
