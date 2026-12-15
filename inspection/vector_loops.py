"""Open-source 2D vector closed-loop & planar profile extraction from PDF & DXF drawings.

Extracts exact vector outer profiles and internal hole/cutout loops directly
from vector PDFs (via PyMuPDF ``page.get_drawings()``) and CAD DXF files (via
``ezdxf``), avoiding rasterization noise when reconstructing 3D B-Rep solids.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional, Sequence


def _shoelace_signed_area(points: Sequence[tuple[float, float]]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    area2 = 0.0
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return 0.5 * area2


def _point_in_polygon(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon containment test."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_int = (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1
            if x < x_int:
                inside = not inside
    return inside


def _simplify_collinear(
    points: Sequence[tuple[float, float]],
    *,
    min_edge_len: float = 1e-3,
    collinear_sin_tol: float = 0.015,
) -> list[tuple[float, float]]:
    """Remove duplicate consecutive vertices and redundant collinear midpoints."""
    dedup: list[tuple[float, float]] = []
    for x, y in points:
        if not dedup or math.hypot(x - dedup[-1][0], y - dedup[-1][1]) > min_edge_len:
            dedup.append((float(x), float(y)))
    if len(dedup) >= 2 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= min_edge_len:
        dedup.pop()
    if len(dedup) <= 3:
        return dedup

    simplified: list[tuple[float, float]] = []
    n = len(dedup)
    for i in range(n):
        ax, ay = dedup[(i - 1) % n]
        bx, by = dedup[i]
        cx, cy = dedup[(i + 1) % n]
        ux, uy = bx - ax, by - ay
        vx, vy = cx - bx, cy - by
        lu = math.hypot(ux, uy)
        lv = math.hypot(vx, vy)
        if lu <= min_edge_len or lv <= min_edge_len:
            continue
        cross = abs(ux * vy - uy * vx) / (lu * lv)
        dot = (ux * vx + uy * vy) / (lu * lv)
        # Keep vertex unless adjacent edges travel in the same direction collinearly
        if cross <= collinear_sin_tol and dot > 0.0:
            continue
        simplified.append((bx, by))
    return simplified if len(simplified) >= 3 else dedup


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
    """Chain unordered 2D line segments into closed simple polygon loops using planar right-hand traversal."""
    if not segments:
        return []
    tol = max(1e-4, float(snap_tol))

    vertices: list[tuple[float, float]] = []

    def snap_vertex(pt: tuple[float, float]) -> int:
        px, py = float(pt[0]), float(pt[1])
        for idx, (vx, vy) in enumerate(vertices):
            if abs(px - vx) <= tol and abs(py - vy) <= tol and math.hypot(px - vx, py - vy) <= tol:
                return idx
        vertices.append((px, py))
        return len(vertices) - 1

    adj: dict[int, set[int]] = {}
    for p1, p2 in segments:
        u = snap_vertex(p1)
        v = snap_vertex(p2)
        if u == v:
            continue
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    # Iteratively prune degree-1 dangling spurs (dimension extension lines, leader tails, centerlines)
    changed = True
    while changed:
        changed = False
        dangling = [node for node, nbrs in list(adj.items()) if len(nbrs) < 2]
        for node in dangling:
            for nbr in list(adj.get(node, ())):
                adj[nbr].discard(node)
            adj.pop(node, None)
            changed = True

    if not adj:
        return []

    # Sort outgoing neighbors counter-clockwise by polar angle for planar face traversal
    ordered_nbrs: dict[int, list[int]] = {}
    for u, nbrs in adj.items():
        ux, uy = vertices[u]
        ordered_nbrs[u] = sorted(
            nbrs,
            key=lambda v: math.atan2(vertices[v][1] - uy, vertices[v][0] - ux),
        )

    visited_half_edges: set[tuple[int, int]] = set()
    loops: list[list[tuple[float, float]]] = []

    for u, nbr_list in ordered_nbrs.items():
        for v in nbr_list:
            if (u, v) in visited_half_edges:
                continue
            chain: list[int] = [u]
            cur_u, cur_v = u, v
            steps = 0
            max_steps = len(ordered_nbrs) * 2 + 8
            while steps <= max_steps:
                visited_half_edges.add((cur_u, cur_v))
                if cur_v == u and len(chain) >= 3:
                    poly = [vertices[idx] for idx in chain]
                    clean = _simplify_collinear(poly, min_edge_len=tol * 0.25)
                    if len(clean) >= 3 and abs(_shoelace_signed_area(clean)) > (tol * tol * 4.0):
                        loops.append(clean)
                    break
                if cur_v in chain:
                    break
                chain.append(cur_v)
                v_nbrs = ordered_nbrs.get(cur_v) or []
                if not v_nbrs or cur_u not in v_nbrs:
                    break
                # Planar face walk: pick next edge clockwise around cur_v (previous in CCW order)
                back_idx = v_nbrs.index(cur_u)
                next_w = v_nbrs[(back_idx - 1) % len(v_nbrs)]
                if len(v_nbrs) > 1 and next_w == cur_u:
                    break
                cur_u, cur_v = cur_v, next_w
                steps += 1
            if len(loops) >= max_loops:
                break
        if len(loops) >= max_loops:
            break

    # Deduplicate equivalent cycles (e.g. inner face vs outer bounding cycle with reversed winding)
    unique_loops: list[list[tuple[float, float]]] = []
    seen_keys: set[tuple[float, float, float, float, float]] = set()
    for lp in sorted(loops, key=lambda pts: abs(_shoelace_signed_area(pts)), reverse=True):
        xs = [p[0] for p in lp]
        ys = [p[1] for p in lp]
        area = abs(_shoelace_signed_area(lp))
        sig = (
            round(min(xs), 1),
            round(min(ys), 1),
            round(max(xs), 1),
            round(max(ys), 1),
            round(area, 0),
        )
        if sig in seen_keys:
            continue
        seen_keys.add(sig)
        # Ensure consistent CCW winding
        if _shoelace_signed_area(lp) < 0:
            lp = list(reversed(lp))
        unique_loops.append(lp)
    return unique_loops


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
    all_loops = sorted(
        [*explicit_loops, *chained],
        key=lambda lp: abs(_shoelace_signed_area(lp)),
        reverse=True,
    )

    if not all_loops and circles:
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

    if not all_loops:
        return {"outer_is_circle": False, "outer_loop": None, "bounds": None, "inner_circles": [], "inner_loops": []}

    outer = all_loops[0]
    min_x = min(p[0] for p in outer)
    min_y = min(p[1] for p in outer)
    max_x = max(p[0] for p in outer)
    max_y = max(p[1] for p in outer)
    outer_norm = [[round(x - min_x, 4), round(y - min_y, 4)] for x, y in outer]

    inner_circles = []
    for c in circles:
        if _point_in_polygon((c["cx"], c["cy"]), outer):
            inner_circles.append({
                "position": [round(c["cx"] - min_x, 4), round(c["cy"] - min_y, 4)],
                "diameter": round(c["diameter"], 4),
            })

    outer_area = abs(_shoelace_signed_area(outer))
    inner_loops: list[list[list[float]]] = []
    for cand in all_loops[1:]:
        cand_area = abs(_shoelace_signed_area(cand))
        if cand_area >= outer_area * 0.98 or cand_area <= snap_tol * snap_tol * 4.0:
            continue
        cx = sum(p[0] for p in cand) / len(cand)
        cy = sum(p[1] for p in cand) / len(cand)
        if _point_in_polygon((cx, cy), outer):
            inner_loops.append([[round(x - min_x, 4), round(y - min_y, 4)] for x, y in cand])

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
        if not (4 <= len(lp) <= 64):
            continue
        xs = [pt[0] for pt in lp]
        ys = [pt[1] for pt in lp]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if bw < 0.20 * vw_pt or bh < 0.20 * vh_pt:
            continue
        if bw > 0.98 * vw_pt and bh > 0.98 * vh_pt:
            continue
        area = abs(_shoelace_signed_area(lp))
        if area < 0.04 * view_area:
            continue
        valid_loops.append((area, lp))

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
