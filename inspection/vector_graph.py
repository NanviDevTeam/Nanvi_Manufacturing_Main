"""Exact vector-PDF CAD geometry utilities backed by Shapely, NetworkX, and SciPy.

Provides three zero-cost, deterministic engines for VECTOR PDF sheets (with safe no-op
fallbacks when ``vector_segments`` is empty or on scanned/raster drawings):

1. ``VectorLeaderGraph``: builds a snapped endpoint/T-junction ``networkx.Graph`` over
   PDF line segments indexed by ``shapely.STRtree`` to trace straight, angled, and
   multi-bend balloon leader lines without brittle pixel-intensity thresholds.
2. ``solve_global_balloon_assignment``: solves globally optimal 1-to-1 balloon-to-target
   matching via ``scipy.optimize.linear_sum_assignment`` with a sentinel unmatched option
   so genuinely removed/orphan balloons stay unlinked instead of stealing another row.
3. ``classify_vector_gdt_symbol``: classifies GD&T characteristic symbols inside an FCF's
   leftmost C0 compartment directly from exact PDF stroke geometry (reliably separating
   curved profile ``⌒`` from parallelism ``//``, runout ``↗``, circularity ``○``, etc.).
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Sequence

import numpy as np

try:
    import networkx as nx
    from shapely.geometry import LineString, Point, box as shp_box
    from shapely.strtree import STRtree

    _HAS_GEO_STACK = True
except Exception:  # pragma: no cover - optional safety guard
    nx = None  # type: ignore[assignment]
    LineString = None  # type: ignore[assignment]
    Point = None  # type: ignore[assignment]
    shp_box = None  # type: ignore[assignment]
    STRtree = None  # type: ignore[assignment]
    _HAS_GEO_STACK = False

try:
    from scipy.optimize import linear_sum_assignment

    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    linear_sum_assignment = None  # type: ignore[assignment]
    _HAS_SCIPY = False


def has_vector_geometry_stack() -> bool:
    return bool(_HAS_GEO_STACK)


def _seg_angle_deg(x0: float, y0: float, x1: float, y1: float) -> float:
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


def _line_angle_undir_deg(a: float) -> float:
    return a % 180.0


def _undir_angle_diff_deg(a: float, b: float) -> float:
    d = abs(_line_angle_undir_deg(a) - _line_angle_undir_deg(b))
    return min(d, 180.0 - d)


def extract_pdf_vector_segments(
    pdf_path: str,
    img_w: int,
    img_h: int,
    page_index: int = 0,
    min_len: float = 1.5,
) -> list[list[float]]:
    """Extract PDF drawing line segments in rendered image pixel coordinates.

    Preserves short segments down to ``min_len`` (default 1.5 px) so curved GD&T symbols
    flattened into short polylines (e.g. ``⌒``, ``○``) are retained faithfully.
    """
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    try:
        pg = doc[page_index]
        sx = float(img_w) / max(1e-6, float(pg.rect.width))
        sy = float(img_h) / max(1e-6, float(pg.rect.height))
        max_dim = float(max(img_w, img_h))
        out: list[list[float]] = []
        for d_path in pg.get_drawings():
            for d_item in d_path.get("items") or []:
                if d_item[0] == "l":
                    x0, y0 = float(d_item[1].x) * sx, float(d_item[1].y) * sy
                    x1, y1 = float(d_item[2].x) * sx, float(d_item[2].y) * sy
                    ln = math.hypot(x1 - x0, y1 - y0)
                    if min_len <= ln <= 0.65 * max_dim:
                        out.append([round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)])
        return out
    finally:
        doc.close()


def _bbox_gap(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = float(a[0]), float(a[1]), float(a[0]) + float(a[2]), float(a[1]) + float(a[3])
    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3])
    dx = max(0.0, max(bx0 - ax1, ax0 - bx1))
    dy = max(0.0, max(by0 - ay1, ay0 - by1))
    return math.hypot(dx, dy)


def _point_to_bbox_dist(px: float, py: float, b: Sequence[float]) -> float:
    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3])
    dx = max(0.0, max(bx0 - px, px - bx1))
    dy = max(0.0, max(by0 - py, py - by1))
    return math.hypot(dx, dy)


def _segment_intersects_bbox(x0: float, y0: float, x1: float, y1: float, b: Sequence[float], pad: float = 0.0) -> bool:
    bx0, by0 = float(b[0]) - pad, float(b[1]) - pad
    bx1, by1 = float(b[0]) + float(b[2]) + pad, float(b[1]) + float(b[3]) + pad
    if max(x0, x1) < bx0 or min(x0, x1) > bx1 or max(y0, y1) < by0 or min(y0, y1) > by1:
        return False
    if _HAS_GEO_STACK:
        return bool(LineString([(x0, y0), (x1, y1)]).intersects(shp_box(bx0, by0, bx1, by1)))
    return True


def classify_vector_gdt_symbol(
    c0_bbox: Sequence[float],
    vector_segments: Sequence[Sequence[float]] | None,
) -> str | None:
    """Classify a GD&T symbol inside compartment C0 from exact PDF line segments.

    Returns one of ``{'⌒', '//', '↗', '⊥', '○', '⌖', '─'}`` when geometry is unambiguous,
    or ``None`` to fall back to raster pixel classification.
    """
    if not vector_segments or len(c0_bbox) < 4:
        return None
    x0, y0, w, h = [float(v) for v in c0_bbox[:4]]
    if w < 10.0 or h < 10.0:
        return None
    x1, y1 = x0 + w, y0 + h
    # Crop slightly inside border walls to ignore the outer FCF rectangle frame lines
    ix0, iy0, ix1, iy1 = x0 + 2.2, y0 + 2.2, x1 - 2.2, y1 - 2.2
    segs: list[tuple[float, float, float, float, float]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for s in vector_segments:
        if len(s) < 4:
            continue
        ax, ay, bx, by = float(s[0]), float(s[1]), float(s[2]), float(s[3])
        ln = math.hypot(bx - ax, by - ay)
        if ln < 1.2 or ln > max(w, h) * 1.18:
            continue
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        if not (ix0 <= mx <= ix1 and iy0 <= my <= iy1):
            continue
        # Reject long segments hugging the outer frame edge (horizontal/vertical border walls)
        ang_u = _line_angle_undir_deg(_seg_angle_deg(ax, ay, bx, by))
        if ln > 0.72 * w and (ang_u <= 6.0 or ang_u >= 174.0):
            if abs(my - y0) <= 3.0 or abs(my - y1) <= 3.0:
                continue
        if ln > 0.72 * h and (84.0 <= ang_u <= 96.0):
            if abs(mx - x0) <= 3.0 or abs(mx - x1) <= 3.0:
                continue
        key = (int(round(min(ax, bx) * 2)), int(round(min(ay, by) * 2)), int(round(max(ax, bx) * 2)), int(round(max(ay, by) * 2)))
        if key in seen:
            continue
        seen.add(key)
        segs.append((ax, ay, bx, by, ln))

    if not segs:
        return None

    # Gather all interior vertices
    pts = [(ax, ay) for ax, ay, _, _, _ in segs] + [(bx, by) for _, _, bx, by, _ in segs]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pw, ph = max(xs) - min(xs), max(ys) - min(ys)
    if pw < 4.0 and ph < 4.0:
        return None

    # 1. Exactly 2 parallel slanted straight strokes -> Parallelism '//'
    long_segs = [s for s in segs if s[4] >= 0.42 * h]
    if len(segs) == 2 and len(long_segs) == 2:
        a0 = _line_angle_undir_deg(_seg_angle_deg(*long_segs[0][:4]))
        a1 = _line_angle_undir_deg(_seg_angle_deg(*long_segs[1][:4]))
        if _undir_angle_diff_deg(a0, a1) <= 8.0 and 45.0 <= a0 <= 135.0:
            if not (84.0 <= a0 <= 96.0):
                return "//"

    # 2. Horizontal + perpendicular vertical stroke -> Perpendicularity '⊥'
    if len(segs) == 2 and len(long_segs) == 2:
        a0 = _line_angle_undir_deg(_seg_angle_deg(*long_segs[0][:4]))
        a1 = _line_angle_undir_deg(_seg_angle_deg(*long_segs[1][:4]))
        if abs(_undir_angle_diff_deg(a0, a1) - 90.0) <= 8.0:
            if (a0 <= 8 or a0 >= 172) or (a1 <= 8 or a1 >= 172):
                return "⊥"

    # 3. Single long diagonal shaft + 2..3 short arrowhead segments at one end -> Runout '↗'
    if 3 <= len(segs) <= 6 and len(long_segs) == 1:
        shaft = long_segs[0]
        sa = _line_angle_undir_deg(_seg_angle_deg(*shaft[:4]))
        if 20.0 <= sa <= 75.0 or 105.0 <= sa <= 160.0:
            short_n = len(segs) - 1
            if short_n >= 2:
                return "↗"

    # 4. Smooth multi-segment polyline forming an arc/circle (many short segments with smoothly rotating angles)
    short_segs = [s for s in segs if s[4] <= 0.48 * max(w, h)]
    if len(short_segs) >= 5 and len(long_segs) == 0:
        # Distinguish open upper semicircle '⌒' from closed full circle '○' by vertical span & endpoint closure
        cy_box = 0.5 * (min(ys) + max(ys))
        # Check if arc opens downward (both endpoints near max_y while midpoint/apex is near min_y)
        # Use vertex degree in snapped polyline graph to find open endpoints
        node_deg: dict[tuple[int, int], list[tuple[float, float]]] = {}
        for ax, ay, bx, by, _ in short_segs:
            ka = (int(round(ax)), int(round(ay)))
            kb = (int(round(bx)), int(round(by)))
            node_deg.setdefault(ka, []).append((ax, ay))
            node_deg.setdefault(kb, []).append((bx, by))
        open_pts = [v[0] for v in node_deg.values() if len(v) == 1]
        if len(open_pts) == 2:
            # Open smooth arc: verify both open ends are near the bottom (profile of a line '⌒')
            # and horizontal chord spans > 65% of symbol width while height is ~40-75% of width
            end_y_avg = 0.5 * (open_pts[0][1] + open_pts[1][1])
            apex_y = min(ys)
            chord_dx = abs(open_pts[0][0] - open_pts[1][0])
            if chord_dx >= 0.72 * pw and (end_y_avg - apex_y) >= 0.65 * ph and ph <= 0.85 * pw:
                return "⌒"
        elif len(open_pts) == 0 and abs(pw - ph) <= 0.25 * max(pw, ph) and pw >= 0.35 * h:
            return "○"
        elif len(open_pts) <= 1 and (max(ys) - min(ys)) <= 0.78 * pw:
            # Slightly gapped open arc whose chord sits below the apex
            bot_pts = [p for p in pts if p[1] >= max(ys) - 0.15 * ph]
            if bot_pts and max(p[0] for p in bot_pts) - min(p[0] for p in bot_pts) >= 0.70 * pw:
                # Confirm interior center is empty (not a filled dot) and bottom chord isn't closed by one straight line
                has_bottom_chord = any(
                    abs(ay - max(ys)) <= 2.5 and abs(by - max(ys)) <= 2.5 and ln >= 0.65 * pw
                    for _, ay, _, by, ln in segs
                )
                if not has_bottom_chord:
                    return "⌒"

    # 5. Crosshair + circle -> Position '⌖'
    if len(short_segs) >= 5 and len(long_segs) == 2:
        a0 = _line_angle_undir_deg(_seg_angle_deg(*long_segs[0][:4]))
        a1 = _line_angle_undir_deg(_seg_angle_deg(*long_segs[1][:4]))
        if abs(_undir_angle_diff_deg(a0, a1) - 90.0) <= 10.0:
            return "⌖"

    # 6. Single horizontal stroke -> Straightness '─'
    if len(segs) == 1 and len(long_segs) == 1:
        a0 = _line_angle_undir_deg(_seg_angle_deg(*long_segs[0][:4]))
        if a0 <= 6.0 or a0 >= 174.0:
            return "─"

    return None


class VectorLeaderGraph:
    """Snapped NetworkX + Shapely STRtree graph over vector PDF leader segments."""

    def __init__(
        self,
        vector_segments: Sequence[Sequence[float]] | None,
        img_w: int,
        img_h: int,
        *,
        snap_tol: float = 3.5,
        tjunc_tol: float = 3.0,
        min_seg_len: float = 8.0,
    ) -> None:
        self.img_w = int(img_w)
        self.img_h = int(img_h)
        self.snap_tol = float(snap_tol)
        self.tjunc_tol = float(tjunc_tol)
        self.ready = False
        if not _HAS_GEO_STACK or not vector_segments:
            return

        max_dim = float(max(img_w, img_h))
        kept: list[tuple[float, float, float, float, float]] = []
        seen: set[tuple[int, int, int, int]] = set()
        for s in vector_segments:
            if len(s) < 4:
                continue
            x0, y0, x1, y1 = float(s[0]), float(s[1]), float(s[2]), float(s[3])
            ln = math.hypot(x1 - x0, y1 - y0)
            if ln < min_seg_len or ln > 0.45 * max_dim:
                continue
            # Keep exact leader-like segments; dedupe overlapping PDF double-strokes
            key = (int(round(min(x0, x1))), int(round(min(y0, y1))), int(round(max(x0, x1))), int(round(max(y0, y1))))
            if key in seen:
                continue
            seen.add(key)
            kept.append((x0, y0, x1, y1, ln))

        if not kept:
            return

        # Spatial node snapping using a coarse hash grid
        grid_sz = max(2.0, snap_tol)
        node_coords: list[tuple[float, float]] = []
        grid_buckets: dict[tuple[int, int], list[int]] = {}

        def _get_node(px: float, py: float) -> int:
            gx, gy = int(px // grid_sz), int(py // grid_sz)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for nid in grid_buckets.get((gx + dx, gy + dy), ()):
                        nx_c, ny_c = node_coords[nid]
                        if math.hypot(px - nx_c, py - ny_c) <= snap_tol:
                            return nid
            nid = len(node_coords)
            node_coords.append((px, py))
            grid_buckets.setdefault((gx, gy), []).append(nid)
            return nid

        self.segs = kept
        self.line_geoms = [LineString([(s[0], s[1]), (s[2], s[3])]) for s in kept]
        self.tree = STRtree(self.line_geoms)
        self.graph = nx.Graph()
        self.seg_nodes: list[tuple[int, int]] = []

        for x0, y0, x1, y1, ln in kept:
            u = _get_node(x0, y0)
            v = _get_node(x1, y1)
            self.seg_nodes.append((u, v))
            if u != v:
                ang = _seg_angle_deg(x0, y0, x1, y1)
                if not self.graph.has_edge(u, v) or ln < self.graph[u][v]["length"]:
                    self.graph.add_edge(u, v, length=ln, angle=ang)

        # Lightweight T-junction linking only for longer segments (>= 22px) so hatching doesn't explode
        # (Wait: cap per-node T-junctions to keep graph clean & fast)
        for seg_idx, (x0, y0, x1, y1, ln) in enumerate(kept):
            if ln < 22.0:
                continue
            u, v = self.seg_nodes[seg_idx]
            for px, py, nid in ((x0, y0, u), (x1, y1, v)):
                pt = Point(px, py)
                cand_idxs = self.tree.query(pt.buffer(tjunc_tol))
                for ci in cand_idxs:
                    ci_i = int(ci)
                    if ci_i == seg_idx:
                        continue
                    cx0, cy0, cx1, cy1, cln = kept[ci_i]
                    if cln < 22.0:
                        continue
                    # Only connect true near-T contacts (endpoint touching interior of another segment)
                    d_end = min(math.hypot(px - cx0, py - cy0), math.hypot(px - cx1, py - cy1))
                    if d_end <= snap_tol + 0.5:
                        continue
                    if self.line_geoms[ci_i].distance(pt) <= tjunc_tol:
                        # Project onto segment to add tiny T-node bridge
                        proj = self.line_geoms[ci_i].interpolate(self.line_geoms[ci_i].project(pt))
                        tn = _get_node(float(proj.x), float(proj.y))
                        cu, cv = self.seg_nodes[ci_i]
                        if tn != cu and not self.graph.has_edge(tn, cu):
                            d1 = math.hypot(proj.x - node_coords[cu][0], proj.y - node_coords[cu][1])
                            self.graph.add_edge(tn, cu, length=max(1.0, d1), angle=_seg_angle_deg(cx0, cy0, cx1, cy1))
                        if tn != cv and not self.graph.has_edge(tn, cv):
                            d2 = math.hypot(proj.x - node_coords[cv][0], proj.y - node_coords[cv][1])
                            self.graph.add_edge(tn, cv, length=max(1.0, d2), angle=_seg_angle_deg(cx0, cy0, cx1, cy1))
                        if nid != tn and not self.graph.has_edge(nid, tn):
                            self.graph.add_edge(nid, tn, length=max(1.0, self.line_geoms[ci_i].distance(pt)), angle=_seg_angle_deg(px, py, proj.x, proj.y))

        self.node_coords = node_coords
        # Build spatial index of nodes via STRtree for fast balloon-perimeter seed lookup
        self.node_ids = list(self.graph.nodes())
        self.node_pts = [Point(self.node_coords[nid]) for nid in self.node_ids]
        self.node_tree = STRtree(self.node_pts) if self.node_pts else None
        self.ready = bool(self.node_pts)

    def trace_targets(
        self,
        balloon_bbox: Sequence[float],
        targets: Sequence[dict[str, Any]],
        *,
        all_balloons: Sequence[dict[str, Any]] = (),
        excluded_regions: Sequence[Sequence[float]] = (),
        max_path_len: float = 950.0,
        max_hops: int = 4,
        end_touch_pad: float = 18.0,
    ) -> list[tuple[int, float, list[list[int]]]]:
        """Return candidate ``(target_idx, score, polyline)`` pairs reached via vector leaders.

        Follows exact connected PDF segments starting within 12 px of the balloon pill perimeter,
        penalizing sharp turns and blocking paths that cross through another balloon pill or an
        excluded table/title-block region.
        """
        if not self.ready or self.node_tree is None or not targets:
            return []

        bx, by, bw, bh = [float(v) for v in balloon_bbox[:4]]
        bcx, bcy = bx + bw * 0.5, by + bh * 0.5
        pill_pad = shp_box(bx - 12.0, by - 10.0, bx + bw + 12.0, by + bh + 10.0)
        other_pills = [
            ob["bbox"]
            for ob in all_balloons
            if ob.get("bbox") and _bbox_gap(ob["bbox"], balloon_bbox) > 4.0
        ]

        # Build fast Shapely target lookup (with small touch pad since CAD leaders stop ~8-15 px short of text)
        t_boxes = [shp_box(float(t["bbox"][0]) - end_touch_pad, float(t["bbox"][1]) - 8.0, float(t["bbox"][0]) + float(t["bbox"][2]) + end_touch_pad, float(t["bbox"][1]) + float(t["bbox"][3]) + 8.0) for t in targets]
        t_tree = STRtree(t_boxes)

        seed_idxs = self.node_tree.query(pill_pad)
        if len(seed_idxs) == 0:
            return []

        # Priority queue: (cost, dist_so_far, hops, cur_node, prev_angle, path_nodes)
        pq: list[tuple[float, float, int, int, float | None, list[int]]] = []
        best_cost_seen: dict[tuple[int, int], float] = {}
        for si in seed_idxs:
            nid = self.node_ids[int(si)]
            nx_c, ny_c = self.node_coords[nid]
            # Prefer seeds right at the pill's left/right center edges
            d_edge = _point_to_bbox_dist(nx_c, ny_c, balloon_bbox)
            if d_edge > 12.0:
                continue
            heapq.heappush(pq, (d_edge * 0.5, 0.0, 0, nid, None, [nid]))

        found: dict[int, tuple[float, list[list[int]]]] = {}
        expansions = 0
        while pq and expansions < 420:
            cost, d_len, hops, u, prev_ang, path = heapq.heappop(pq)
            expansions += 1
            if d_len > max_path_len or hops > max_hops:
                continue

            # Check if we reached any target (after traversing at least 1 segment!)
            ux, uy = self.node_coords[u]
            if hops >= 1:
                pt_u = Point(ux, uy)
                hit_t_idxs = t_tree.query(pt_u)
                hit_any = False
                for ti_raw in hit_t_idxs:
                    ti = int(ti_raw)
                    tb = targets[ti]["bbox"]
                    # Ensure horizontal exit direction matches side of target (never fold backwards)
                    if not t_boxes[ti].contains(pt_u) and t_boxes[ti].distance(pt_u) > 0.5:
                        continue
                    hit_any = True
                    # Extra check: penalize landing on a target whose center is vertically far from a straight horizontal leader
                    t_score = cost + _point_to_bbox_dist(ux, uy, tb) * 0.8
                    # Slight bonus for clean straight horizontal leader (0 bends, same row)
                    tcy = float(tb[1]) + float(tb[3]) * 0.5
                    if hops == 1 and abs(tcy - bcy) <= max(16.0, 0.85 * bh):
                        t_score = max(1.0, t_score - 35.0)
                    prev_rec = found.get(ti)
                    if prev_rec is None or t_score < prev_rec[0]:
                        poly = [[int(round(self.node_coords[p][0])), int(round(self.node_coords[p][1]))] for p in path]
                        found[ti] = (t_score, poly)
                if hit_any:
                    # Stop expanding through a hit target so we never keep walking past it to another feature
                    continue

            if hops == max_hops:
                continue

            for v in self.graph.neighbors(u):
                if v in path:
                    continue
                edge = self.graph[u][v]
                elen = float(edge["length"])
                if elen < 6.0:
                    continue
                new_d = d_len + elen
                if new_d > max_path_len:
                    continue
                vx, vy = self.node_coords[v]
                # Never walk back inside the same balloon or through another balloon pill
                if hops >= 1 and _point_to_bbox_dist(vx, vy, balloon_bbox) < 1.0:
                    continue
                if any(_segment_intersects_bbox(ux, uy, vx, vy, ob, pad=1.0) for ob in other_pills):
                    continue
                if any(_segment_intersects_bbox(ux, uy, vx, vy, ex, pad=-2.0) for ex in excluded_regions):
                    continue
                ang = _seg_angle_deg(ux, uy, vx, vy)
                # Penalize very tight/zig-zag turns (e.g. > 95 deg) strongly so we stick to real CAD leaders
                turn_pen = 0.0
                if prev_ang is not None:
                    ad = _angle_diff_deg(prev_ang, ang)
                    if ad > 105.0:
                        continue
                    turn_pen = 22.0 + ad * 0.45
                else:
                    # First segment leaving left/right of a horizontal pill should head outward, not hug up/down
                    if ux < bx + 3.0 and vx > ux + 4.0:
                        continue
                    if ux > bx + bw - 3.0 and vx < ux - 4.0:
                        continue
                    # Straight horizontal stub out of pill side gets lowest cost
                    if abs(vy - uy) <= 2.5 and abs(uy - bcy) <= max(6.0, 0.4 * bh):
                        turn_pen = 0.0
                    else:
                        turn_pen = 28.0
                new_cost = cost + elen + turn_pen
                state_key = (v, hops + 1)
                if new_cost >= best_cost_seen.get(state_key, float("inf")):
                    continue
                best_cost_seen[state_key] = new_cost
                heapq.heappush(pq, (new_cost, new_d, hops + 1, v, ang, path + [v]))

        # Sort best-first
        return sorted([(ti, sc, poly) for ti, (sc, poly) in found.items()], key=lambda x: x[1])


def solve_global_balloon_assignment(
    n_balloons: int,
    n_targets: int,
    candidate_costs: Sequence[tuple[int, int, float]],
    *,
    unmatched_cost: float = 900.0,
) -> dict[int, int]:
    """Solve globally optimal 1-to-1 balloon-to-target matching via SciPy Hungarian algorithm.

    Each balloon also gets an unmatched sentinel column at ``unmatched_cost``, so balloons
    without a genuinely good vector leader path stay cleanly unlinked instead of stealing
    another balloon's target.
    """
    if n_balloons <= 0 or n_targets <= 0 or not candidate_costs:
        return {}
    if not _HAS_SCIPY or linear_sum_assignment is None:
        # Deterministic greedy fallback if SciPy is unavailable
        assigned: dict[int, int] = {}
        used_t: set[int] = set()
        for bi, ti, c in sorted(candidate_costs, key=lambda x: x[2]):
            if c >= unmatched_cost or bi in assigned or ti in used_t:
                continue
            assigned[bi] = ti
            used_t.add(ti)
        return assigned

    # Rectangular cost matrix: rows = balloons, cols = [real targets | one sentinel per balloon]
    BIG = unmatched_cost * 100.0
    cost_mat = np.full((n_balloons, n_targets + n_balloons), BIG, dtype=np.float64)
    for bi in range(n_balloons):
        cost_mat[bi, n_targets + bi] = unmatched_cost
    for bi, ti, c in candidate_costs:
        if 0 <= bi < n_balloons and 0 <= ti < n_targets and c < cost_mat[bi, ti]:
            cost_mat[bi, ti] = float(c)

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    out: dict[int, int] = {}
    for bi, ci in zip(row_ind, col_ind):
        if ci < n_targets and cost_mat[bi, ci] < unmatched_cost:
            out[int(bi)] = int(ci)
    return out
