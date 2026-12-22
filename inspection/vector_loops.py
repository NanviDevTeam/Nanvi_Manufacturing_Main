"""Open-source 2D vector closed-loop & planar profile extraction from PDF & DXF drawings.

Extracts exact vector outer profiles and internal hole/cutout loops directly
from vector PDFs (via PyMuPDF ``page.get_drawings()``) and CAD DXF files (via
``ezdxf``), avoiding rasterization noise when reconstructing 3D B-Rep solids.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from .geometry2d import (
    chain_segments_into_loops,
    clean_polygon_points,
    extract_loop_hierarchy,
    polygon_area,
    polygon_contains_point,
    polygon_signed_area,
)


def _shoelace_signed_area(points: Sequence[tuple[float, float]]) -> float:
    return polygon_signed_area(points)


def _point_in_polygon(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    """Exact Shapely point-in-polygon containment test (covers boundary)."""
    return polygon_contains_point(poly, pt)


def _simplify_collinear(
    points: Sequence[tuple[float, float]],
    *,
    min_edge_len: float = 1e-3,
    collinear_sin_tol: float = 0.015,
) -> list[tuple[float, float]]:
    """Repair self-intersections, remove redundant collinear vertices, and orient CCW via Shapely."""
    # Scale simplify tolerance gently from min_edge_len; preserve topology to prevent bow-ties
    simp_tol = max(0.0, float(min_edge_len)) * max(0.0, float(collinear_sin_tol)) * 10.0
    cleaned = clean_polygon_points(points, min_area=1e-8, simplify_tol=simp_tol, ccw=True)
    return cleaned if len(cleaned) >= 3 else [(float(p[0]), float(p[1])) for p in points]


def _sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(steps + 1):
        t = k / steps
        mt = 1.0 - t
        x = (mt ** 3) * p0[0] + 3 * (mt ** 2) * t * p1[0] + 3 * mt * (t ** 2) * p2[0] + (t ** 3) * p3[0]
        y = (mt ** 3) * p0[1] + 3 * (mt ** 2) * t * p1[1] + 3 * mt * (t ** 2) * p2[1] + (t ** 3) * p3[1]
        pts.append((x, y))
    return pts


def _chain_segments_into_closed_loops(
    segments: Sequence[tuple[tuple[float, float], tuple[float, float]]],
    *,
    snap_tol: float = 0.75,
    max_loops: int = 64,
) -> list[list[tuple[float, float]]]:
    """Node unordered 2D line segments and extract closed CCW polygon loops via Shapely."""
    return chain_segments_into_loops(
        segments,
        snap_tol=snap_tol,
        max_loops=max_loops,
        include_merged_outer=True,
    )


def extract_dxf_closed_profiles(
    dxf_path: str | Path,
    *,
    snap_tol: float = 0.05,
) -> dict[str, Any]:
    """Extract exact 2D outer boundary polygon, inner hole circles, and inner polygon cutouts from a DXF file."""
    import ezdxf

    doc = ezdxf.readfile(str(dxf_path))
    msp = doc.modelspace()

    explicit_loops: list[list[tuple[float, float]]] = []
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []
    circles: list[dict[str, float]] = []

    for entity in msp:
        dxftype = entity.dxftype()
        layer = str(getattr(entity.dxf, "layer", "") or "").upper()
        if any(skip in layer for skip in ("DIM", "TEXT", "BORDER", "TITLE", "CENTER", "HATCH", "DEFPOINTS")):
            continue

        if dxftype == "LINE":
            s = entity.dxf.start
            e = entity.dxf.end
            segments.append(((float(s.x), float(s.y)), (float(e.x), float(e.y))))
        elif dxftype == "CIRCLE":
            c = entity.dxf.center
            r = float(entity.dxf.radius)
            if r > 0:
                circles.append({"cx": float(c.x), "cy": float(c.y), "diameter": round(2.0 * r, 5)})
        elif dxftype == "ARC":
            c = entity.dxf.center
            r = float(entity.dxf.radius)
            a0 = float(entity.dxf.start_angle)
            a1 = float(entity.dxf.end_angle)
            if a1 < a0:
                a1 += 360.0
            span = max(1.0, a1 - a0)
            steps = max(4, int(math.ceil(span / 10.0)))
            pts = [
                (
                    float(c.x) + r * math.cos(math.radians(a0 + span * k / steps)),
                    float(c.y) + r * math.sin(math.radians(a0 + span * k / steps)),
                )
                for k in range(steps + 1)
            ]
            for k in range(len(pts) - 1):
                segments.append((pts[k], pts[k + 1]))
        elif dxftype == "LWPOLYLINE":
            raw_pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            if len(raw_pts) >= 2:
                is_closed = bool(entity.closed) or (
                    len(raw_pts) >= 3
                    and math.hypot(raw_pts[0][0] - raw_pts[-1][0], raw_pts[0][1] - raw_pts[-1][1]) <= snap_tol
                )
                if is_closed and len(raw_pts) >= 3:
                    clean = _simplify_collinear(raw_pts, min_edge_len=snap_tol * 0.25)
                    if len(clean) >= 3:
                        if _shoelace_signed_area(clean) < 0:
                            clean = list(reversed(clean))
                        explicit_loops.append(clean)
                else:
                    for k in range(len(raw_pts) - 1):
                        segments.append((raw_pts[k], raw_pts[k + 1]))
        elif dxftype == "POLYLINE":
            raw_pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in entity.vertices]
            if len(raw_pts) >= 2:
                if entity.is_closed and len(raw_pts) >= 3:
                    clean = _simplify_collinear(raw_pts, min_edge_len=snap_tol * 0.25)
                    if len(clean) >= 3:
                        if _shoelace_signed_area(clean) < 0:
                            clean = list(reversed(clean))
                        explicit_loops.append(clean)
                else:
                    for k in range(len(raw_pts) - 1):
                        segments.append((raw_pts[k], raw_pts[k + 1]))

    chained = _chain_segments_into_closed_loops(segments, snap_tol=snap_tol)
    outer, raw_inners = extract_loop_hierarchy([*explicit_loops, *chained], snap_tol=snap_tol)

    if outer is None and circles:
        # Pure circular part in DXF: largest circle is outer disc, smaller inside circles are bores/holes
        circles_sorted = sorted(circles, key=lambda c: c["diameter"], reverse=True)
        outer_c = circles_sorted[0]
        r_out = outer_c["diameter"] / 2.0
        inner_holes = [
            {
                "position": [round(c["cx"] - (outer_c["cx"] - r_out), 4), round(c["cy"] - (outer_c["cy"] - r_out), 4)],
                "diameter": c["diameter"],
            }
            for c in circles_sorted[1:]
            if math.hypot(c["cx"] - outer_c["cx"], c["cy"] - outer_c["cy"]) + c["diameter"] / 2.0 <= r_out + snap_tol
        ]
        return {
            "outer_is_circle": True,
            "outer_diameter": outer_c["diameter"],
            "outer_loop": None,
            "bounds": [outer_c["diameter"], outer_c["diameter"]],
            "inner_circles": inner_holes,
            "inner_loops": [],
        }

    if outer is None:
        return {"outer_is_circle": False, "outer_loop": None, "bounds": None, "inner_circles": [], "inner_loops": []}

    min_x = min(p[0] for p in outer)
    min_y = min(p[1] for p in outer)
    max_x = max(p[0] for p in outer)
    max_y = max(p[1] for p in outer)
    outer_norm = [[round(x - min_x, 4), round(y - min_y, 4)] for x, y in outer]

    inner_circles = []
    for c in circles:
        if polygon_contains_point(outer, (c["cx"], c["cy"]), boundary_tol=snap_tol):
            inner_circles.append({
                "position": [round(c["cx"] - min_x, 4), round(c["cy"] - min_y, 4)],
                "diameter": round(c["diameter"], 4),
            })

    inner_loops: list[list[list[float]]] = [
        [[round(x - min_x, 4), round(y - min_y, 4)] for x, y in cand]
        for cand in raw_inners
    ]

    return {
        "outer_is_circle": False,
        "outer_loop": outer_norm,
        "bounds": [round(max_x - min_x, 4), round(max_y - min_y, 4)],
        "inner_circles": inner_circles,
        "inner_loops": inner_loops,
    }


def extract_pdf_view_vector_outline(
    pdf_path: str | Path,
    view_bbox_px: Sequence[float],
    sheet_size_px: Sequence[float],
    target_x: float,
    target_y: float,
    *,
    page_index: int = 0,
) -> list[list[float]]:
    """Extract an exact closed outer profile from a Vector PDF view region via PyMuPDF ``get_drawings()``.

    Maps the pixel-space view bounding box onto PDF point coordinates, ignores
    dashed/hairline annotation strokes, chains solid part-outline segments into
    closed loops, and normalizes the dominant part silhouette onto ``(target_x, target_y)``.
    """
    try:
        import pymupdf as fitz  # type: ignore
    except ImportError:
        import fitz  # type: ignore

    p = Path(pdf_path)
    if not p.is_file() or len(view_bbox_px) < 4 or len(sheet_size_px) < 2:
        return []
    if target_x <= 0 or target_y <= 0:
        return []

    sw_px, sh_px = float(sheet_size_px[0]), float(sheet_size_px[1])
    if sw_px <= 0 or sh_px <= 0:
        return []

    doc = fitz.open(str(p))
    try:
        if page_index >= len(doc):
            return []
        page = doc[page_index]
        pw, ph = float(page.rect.width), float(page.rect.height)
        if pw <= 0 or ph <= 0:
            return []

        sx = pw / sw_px
        sy = ph / sh_px
        vx0 = float(view_bbox_px[0]) * sx
        vy0 = float(view_bbox_px[1]) * sy
        vx1 = (float(view_bbox_px[0]) + float(view_bbox_px[2])) * sx
        vy1 = (float(view_bbox_px[1]) + float(view_bbox_px[3])) * sy
        vw_pt = vx1 - vx0
        vh_pt = vy1 - vy0
        if min(vw_pt, vh_pt) < 12.0:
            return []

        drawings = page.get_drawings()
    finally:
        doc.close()

    if not drawings:
        return []

    def in_view(pt_x: float, pt_y: float, pad: float = 4.0) -> bool:
        return (vx0 - pad) <= pt_x <= (vx1 + pad) and (vy0 - pad) <= pt_y <= (vy1 + pad)

    explicit_loops: list[list[tuple[float, float]]] = []
    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

    # Filter out dashed centerlines / hidden lines when solid visible strokes exist
    widths = [
        float(d.get("width") or 0.0)
        for d in drawings
        if d.get("width") is not None and not d.get("dashes")
    ]
    max_w = max(widths, default=1.0)
    min_visible_w = 0.35 * max_w if max_w > 0.4 else 0.0

    for path in drawings:
        dashes = str(path.get("dashes") or "").strip()
        if dashes and dashes not in ("[] 0", "[] 0.0"):
            continue
        w = float(path.get("width") or 0.0)
        if widths and w > 0 and w < min_visible_w:
            continue

        rect = path.get("rect")
        if rect is not None:
            rx0, ry0, rx1, ry1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
            # Skip full-sheet borders or tiny specks
            if (rx1 - rx0) > 0.92 * pw and (ry1 - ry0) > 0.92 * ph:
                continue
            if not (in_view(rx0, ry0) and in_view(rx1, ry1)):
                continue

        items = path.get("items") or []
        path_pts: list[tuple[float, float]] = []
        for item in items:
            op = item[0]
            if op == "l":
                p1, p2 = item[1], item[2]
                a = (float(p1.x), ph - float(p1.y))
                b = (float(p2.x), ph - float(p2.y))
                segments.append((a, b))
                if not path_pts:
                    path_pts.append(a)
                path_pts.append(b)
            elif op == "re":
                r = item[1]
                rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                if in_view(rx0, ry0) and in_view(rx1, ry1):
                    explicit_loops.append([
                        (rx0, ph - ry1),
                        (rx1, ph - ry1),
                        (rx1, ph - ry0),
                        (rx0, ph - ry0),
                    ])
            elif op == "c":
                p0, p1, p2, p3 = item[1], item[2], item[3], item[4]
                curve_pts = _sample_cubic_bezier(
                    (float(p0.x), ph - float(p0.y)),
                    (float(p1.x), ph - float(p1.y)),
                    (float(p2.x), ph - float(p2.y)),
                    (float(p3.x), ph - float(p3.y)),
                    steps=8,
                )
                for k in range(len(curve_pts) - 1):
                    segments.append((curve_pts[k], curve_pts[k + 1]))
                if not path_pts:
                    path_pts.append(curve_pts[0])
                path_pts.extend(curve_pts[1:])

        if path.get("closePath") and len(path_pts) >= 3:
            clean = _simplify_collinear(path_pts, min_edge_len=0.25)
            if len(clean) >= 3:
                if _shoelace_signed_area(clean) < 0:
                    clean = list(reversed(clean))
                explicit_loops.append(clean)

    chained = _chain_segments_into_closed_loops(segments, snap_tol=0.8)
    candidates = [*explicit_loops, *chained]
    if not candidates:
        return []

    view_area = vw_pt * vh_pt
    valid_loops: list[tuple[float, list[tuple[float, float]]]] = []
    for lp in candidates:
        repaired = clean_polygon_points(lp, min_area=0.04 * view_area, simplify_tol=0.1, ccw=True)
        if not (4 <= len(repaired) <= 64):
            continue
        xs = [pt[0] for pt in repaired]
        ys = [pt[1] for pt in repaired]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if bw < 0.20 * vw_pt or bh < 0.20 * vh_pt:
            continue
        if bw > 0.98 * vw_pt and bh > 0.98 * vh_pt:
            continue
        area = polygon_area(repaired)
        if area < 0.04 * view_area:
            continue
        valid_loops.append((area, repaired))

    if not valid_loops:
        return []

    _, best = max(valid_loops, key=lambda item: item[0])
    xs = [pt[0] for pt in best]
    ys = [pt[1] for pt in best]
    bx, by = min(xs), min(ys)
    bw = max(1e-6, max(xs) - bx)
    bh = max(1e-6, max(ys) - by)

    tx, ty = (
        (max(target_x, target_y), min(target_x, target_y))
        if bw >= bh
        else (min(target_x, target_y), max(target_x, target_y))
    )
    return [
        [round((x - bx) / bw * tx, 4), round((y - by) / bh * ty, 4)]
        for x, y in best
    ]


__all__ = [
    "extract_dxf_closed_profiles",
    "extract_pdf_view_vector_outline",
]
