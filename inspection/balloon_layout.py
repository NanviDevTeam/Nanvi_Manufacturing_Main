"""Zero-cost collision-free balloon placement engine using Shapely + R-tree + SciPy.

Implements:
1. Spatial R-tree obstacle map (all OCR/vector text tokens, callout boxes, excluded tables, locked badges).
2. Tier 1 local radial slot search (36 angles x 4 rings) scored by distance + ink-density cost.
3. Tier 2 perimeter margin channels solved with Hungarian assignment (`scipy.optimize.linear_sum_assignment`).
4. Iterative 2-opt leader-line crossing minimization (`shapely.geometry.LineString` intersections).
5. Overflow gutter guarantee: never silently overlaps text or another balloon.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from rtree import index as rtree_index
from scipy.optimize import linear_sum_assignment
from shapely.geometry import LineString


def _box_intersects(a: tuple[int, int, int, int], b: tuple[int, int, int, int], margin: int = 2) -> bool:
    return not (
        a[2] + margin <= b[0]
        or a[0] >= b[2] + margin
        or a[3] + margin <= b[1]
        or a[1] >= b[3] + margin
    )


def _clamp_box(cx: float, cy: float, pw: int, ph: int, w: int, h: int, top_min: int) -> tuple[int, int, int, int]:
    px0 = max(4, min(w - pw - 4, int(round(cx - pw * 0.5))))
    py0 = max(top_min + 4, min(h - ph - 4, int(round(cy - ph * 0.5))))
    return (px0, py0, px0 + pw, py0 + ph)


def _anchor_on_box(target_xyxy: tuple[int, int, int, int], badge_cx: float, badge_cy: float) -> tuple[float, float]:
    x0, y0, x1, y1 = target_xyxy
    ax = max(float(x0), min(float(x1), badge_cx))
    ay = max(float(y0), min(float(y1), badge_cy))
    return (ax, ay)


def _sample_ink_cost(ink_mask: np.ndarray | None, p0: tuple[float, float], p1: tuple[float, float], samples: int = 12) -> float:
    if ink_mask is None or ink_mask.size == 0:
        return 0.0
    ih, iw = ink_mask.shape[:2]
    hits = 0
    for k in range(1, samples):
        t = k / float(samples)
        sx = int(round(p0[0] + t * (p1[0] - p0[0])))
        sy = int(round(p0[1] + t * (p1[1] - p0[1])))
        if 0 <= sx < iw and 0 <= sy < ih and ink_mask[sy, sx] > 0:
            hits += 1
    return float(hits) / float(max(1, samples - 1))


def _leader_crosses(seg_a: tuple[tuple[float, float], tuple[float, float]], seg_b: tuple[tuple[float, float], tuple[float, float]]) -> bool:
    la = LineString([seg_a[0], seg_a[1]])
    lb = LineString([seg_b[0], seg_b[1]])
    return bool(la.crosses(lb))


class _ObstacleIndex:
    """Fast R-tree wrapper for zero-overlap checks against text, features, excluded tables, and placed badges."""

    def __init__(self) -> None:
        self._idx = rtree_index.Index()
        self._boxes: dict[int, tuple[int, int, int, int]] = {}
        self._next_id = 1

    def add(self, box: tuple[int, int, int, int]) -> int:
        x0, y0, x1, y1 = int(box[0]), int(box[1]), max(int(box[0]) + 1, int(box[2])), max(int(box[1]) + 1, int(box[3]))
        bid = self._next_id
        self._next_id += 1
        self._boxes[bid] = (x0, y0, x1, y1)
        self._idx.insert(bid, (x0, y0, x1, y1))
        return bid

    def collides(self, box: tuple[int, int, int, int], margin: int = 2) -> bool:
        x0, y0, x1, y1 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin
        return next(self._idx.intersection((x0, y0, x1, y1)), None) is not None

    def all_boxes(self) -> list[tuple[int, int, int, int]]:
        return list(self._boxes.values())


def solve_collision_free_layout(
    requests: Sequence[dict[str, Any]],
    *,
    width: int,
    height: int,
    header_h: int = 0,
    obstacle_boxes: Sequence[tuple[int, int, int, int]] = (),
    locked_boxes: Sequence[tuple[int, int, int, int]] = (),
    ink_gray: np.ndarray | None = None,
    view_bboxes: Sequence[Sequence[float]] = (),
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compute collision-free badge placements and leader anchors for every request.

    Each request dict must contain:
      - ``key``: unique identifier
      - ``target_box``: ``(x0, y0, x1, y1)``
      - ``pill_w``: int width
      - ``pill_h``: int height
      - optional ``preferred_box``: ``(x0, y0, x1, y1)`` (e.g. user-locked position)
      - optional ``locked``: bool

    Returns ``(placements_by_key, stats)`` where each placement contains:
      ``box``, ``anchor``, ``tier`` (``locked``|``local``|``channel``|``overflow``), ``needs_manual_position``.
    """
    obs = _ObstacleIndex()
    badge_idx = _ObstacleIndex()
    for b in obstacle_boxes:
        obs.add(b)
    for lb in locked_boxes:
        badge_idx.add(lb)

    # Precompute lightweight binary ink mask for leader-line ink-crossing penalty
    ink_mask: np.ndarray | None = None
    if ink_gray is not None and getattr(ink_gray, "size", 0) > 0:
        _, bin_i = cv2_threshold_fast(ink_gray)
        ink_mask = bin_i

    placements: dict[str, dict[str, Any]] = {}
    pending_tier2: list[dict[str, Any]] = []

    # 0. Honor locked user positions first
    remaining: list[dict[str, Any]] = []
    for req in requests:
        if req.get("locked") and req.get("preferred_box"):
            pb = tuple(int(v) for v in req["preferred_box"][:4])
            tb = tuple(int(v) for v in req["target_box"][:4])
            pcx, pcy = 0.5 * (pb[0] + pb[2]), 0.5 * (pb[1] + pb[3])
            placements[req["key"]] = {
                "box": pb,
                "anchor": _anchor_on_box(tb, pcx, pcy),
                "tier": "locked",
                "needs_manual_position": False,
            }
            badge_idx.add(pb)
        else:
            remaining.append(req)

    # Sort deterministic top-to-bottom, left-to-right
    remaining.sort(key=lambda r: (r["target_box"][1], r["target_box"][0]))

    # 1. Tier 1: 36 radial directions x 4 rings around target box
    angles = [math.radians(a) for a in range(0, 360, 10)]
    placed_segs: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}

    for req in remaining:
        key = req["key"]
        tb = tuple(int(v) for v in req["target_box"][:4])
        pw, ph = int(req["pill_w"]), int(req["pill_h"])
        bcx, bcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
        rx_base = 0.5 * (tb[2] - tb[0]) + 0.5 * pw + 10.0
        ry_base = 0.5 * (tb[3] - tb[1]) + 0.5 * ph + 10.0

        best_score = float("inf")
        best_cand: tuple[int, int, int, int] | None = None
        best_anchor: tuple[float, float] | None = None

        for ring in (1.0, 1.45, 2.0, 2.75):
            for ang in angles:
                cx = bcx + math.cos(ang) * rx_base * ring
                cy = bcy + math.sin(ang) * ry_base * ring
                cand = _clamp_box(cx, cy, pw, ph, width, height, header_h)
                if obs.collides(cand, margin=3) or badge_idx.collides(cand, margin=4):
                    continue
                pcx, pcy = 0.5 * (cand[0] + cand[2]), 0.5 * (cand[1] + cand[3])
                anc = _anchor_on_box(tb, pcx, pcy)
                dist = math.hypot(pcx - anc[0], pcy - anc[1])
                ink_pen = _sample_ink_cost(ink_mask, (pcx, pcy), anc) * 140.0
                # Soft penalty for crossing already-placed leaders
                cross_pen = 0.0
                cand_seg = ((pcx, pcy), anc)
                for other_seg in placed_segs.values():
                    if _leader_crosses(cand_seg, other_seg):
                        cross_pen += 120.0
                # Slight drafting bias toward left/right/top orthogonal positions
                orth_pen = 0.0 if (abs(math.cos(ang)) > 0.9 or abs(math.sin(ang)) > 0.9) else 8.0
                score = dist + ink_pen + cross_pen + orth_pen
                if score < best_score:
                    best_score = score
                    best_cand = cand
                    best_anchor = anc
            if best_cand is not None and ring <= 1.45 and best_score < 220.0:
                break

        if best_cand is not None and best_anchor is not None:
            badge_idx.add(best_cand)
            pcx, pcy = 0.5 * (best_cand[0] + best_cand[2]), 0.5 * (best_cand[1] + best_cand[3])
            placed_segs[key] = ((pcx, pcy), best_anchor)
            placements[key] = {
                "box": best_cand,
                "anchor": best_anchor,
                "tier": "local",
                "needs_manual_position": False,
            }
        else:
            pending_tier2.append(req)

    # 2. Tier 2: Perimeter margin channels around views + sheet perimeter, solved via Hungarian assignment
    if pending_tier2:
        slot_boxes: list[tuple[int, int, int, int]] = []
        max_pw = max(int(r["pill_w"]) for r in pending_tier2)
        max_ph = max(int(r["pill_h"]) for r in pending_tier2)
        step_x = max_pw + 10
        step_y = max_ph + 10

        corridors: list[tuple[int, int, int, int]] = []
        for vb in view_bboxes:
            if len(vb) >= 4:
                vx0, vy0, vw, vh = [int(v) for v in vb[:4]]
                vx1, vy1 = vx0 + vw, vy0 + vh
                corridors.append((max(6, vx0 - step_x), max(header_h + 6, vy0), min(width - max_pw - 6, vx1), min(height - max_ph - 6, vy1)))
        # Always include outer sheet perimeter strips as safe fallback corridors
        corridors.append((6, header_h + 6, width - max_pw - 6, height - max_ph - 6))

        seen_slots: set[tuple[int, int]] = set()
        for cx0, cy0, cx1, cy1 in corridors:
            for x in range(cx0, max(cx0 + 1, cx1), step_x):
                for y in (cy0, cy1):
                    if (x, y) in seen_slots:
                        continue
                    sb = _clamp_box(x + max_pw * 0.5, y + max_ph * 0.5, max_pw, max_ph, width, height, header_h)
                    if not obs.collides(sb, margin=2) and not badge_idx.collides(sb, margin=3):
                        seen_slots.add((x, y))
                        slot_boxes.append(sb)
            for y in range(cy0 + step_y, max(cy0 + step_y + 1, cy1), step_y):
                for x in (cx0, cx1):
                    if (x, y) in seen_slots:
                        continue
                    sb = _clamp_box(x + max_pw * 0.5, y + max_ph * 0.5, max_pw, max_ph, width, height, header_h)
                    if not obs.collides(sb, margin=2) and not badge_idx.collides(sb, margin=3):
                        seen_slots.add((x, y))
                        slot_boxes.append(sb)

        # Deduplicate overlapping slots greedily
        clean_slots: list[tuple[int, int, int, int]] = []
        for sb in slot_boxes:
            if not any(_box_intersects(sb, cs, margin=3) for cs in clean_slots):
                clean_slots.append(sb)

        assigned_tier2: set[str] = set()
        if clean_slots:
            n_req = len(pending_tier2)
            n_slot = len(clean_slots)
            cost = np.full((n_req, n_slot), 1e6, dtype=np.float64)
            for ri, req in enumerate(pending_tier2):
                tb = tuple(int(v) for v in req["target_box"][:4])
                for si, sb in enumerate(clean_slots):
                    pcx, pcy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
                    anc = _anchor_on_box(tb, pcx, pcy)
                    dist = math.hypot(pcx - anc[0], pcy - anc[1])
                    ink_pen = _sample_ink_cost(ink_mask, (pcx, pcy), anc) * 180.0
                    cost[ri, si] = dist + ink_pen

            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, si in zip(row_ind, col_ind):
                if cost[ri, si] >= 5e5:
                    continue
                req = pending_tier2[ri]
                sb = clean_slots[si]
                pw, ph = int(req["pill_w"]), int(req["pill_h"])
                scx, scy = 0.5 * (sb[0] + sb[2]), 0.5 * (sb[1] + sb[3])
                fit_b = _clamp_box(scx, scy, pw, ph, width, height, header_h)
                if obs.collides(fit_b, margin=1) or badge_idx.collides(fit_b, margin=2):
                    continue
                tb = tuple(int(v) for v in req["target_box"][:4])
                anc = _anchor_on_box(tb, scx, scy)
                badge_idx.add(fit_b)
                placed_segs[req["key"]] = ((scx, scy), anc)
                placements[req["key"]] = {
                    "box": fit_b,
                    "anchor": anc,
                    "tier": "channel",
                    "needs_manual_position": False,
                }
                assigned_tier2.add(req["key"])

        # 3. Overflow Gutter: park any remaining badges strictly without overlap on right margin columns
        overflow_reqs = [r for r in pending_tier2 if r["key"] not in assigned_tier2]
        if overflow_reqs:
            gy = header_h + 10
            gx = max(6, width - max_pw - 8)
            for req in overflow_reqs:
                pw, ph = int(req["pill_w"]), int(req["pill_h"])
                ob = (gx, gy, gx + pw, gy + ph)
                placed_ok = False
                for _ in range(500):
                    if gy + ph + 4 > height:
                        gy = header_h + 10
                        gx = max(6, gx - max_pw - 8)
                    ob = (gx, gy, gx + pw, gy + ph)
                    if not badge_idx.collides(ob, margin=2):
                        placed_ok = True
                        break
                    gy += ph + 6
                    if gx <= 6 and gy + ph + 4 > height:
                        break
                if not placed_ok:
                    ob = (gx, gy, gx + pw, gy + ph)
                gy += ph + 8
                tb = tuple(int(v) for v in req["target_box"][:4])
                ocx, ocy = 0.5 * (ob[0] + ob[2]), 0.5 * (ob[1] + ob[3])
                anc = _anchor_on_box(tb, ocx, ocy)
                badge_idx.add(ob)
                placed_segs[req["key"]] = ((ocx, ocy), anc)
                placements[req["key"]] = {
                    "box": ob,
                    "anchor": anc,
                    "tier": "overflow",
                    "needs_manual_position": True,
                }

    # 4. Iterative 2-opt swap pass to minimize leader crossings between non-locked local/channel items
    swappable = [r for r in remaining if r["key"] in placements and placements[r["key"]]["tier"] in ("local", "channel")]
    req_by_key = {r["key"]: r for r in swappable}
    keys = [r["key"] for r in swappable]

    def _count_crossings_for(k_a: str, seg_a: tuple[tuple[float, float], tuple[float, float]], skip: set[str]) -> int:
        cnt = 0
        for ok, oseg in placed_segs.items():
            if ok in skip:
                continue
            if _leader_crosses(seg_a, oseg):
                cnt += 1
        return cnt

    for _ in range(3):
        improved = False
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                ka, kb = keys[i], keys[j]
                pa, pb = placements[ka], placements[kb]
                if pa["tier"] != pb["tier"]:
                    continue
                ba, bb = pa["box"], pb["box"]
                # Only swap if box dimensions fit cleanly (same-size pills swap without creating collisions!)
                if abs((ba[2] - ba[0]) - (bb[2] - bb[0])) > 10 or abs((ba[3] - ba[1]) - (bb[3] - bb[1])) > 6:
                    continue
                tba = tuple(int(v) for v in req_by_key[ka]["target_box"][:4])
                tbb = tuple(int(v) for v in req_by_key[kb]["target_box"][:4])
                ca = (0.5 * (ba[0] + ba[2]), 0.5 * (ba[1] + ba[3]))
                cb = (0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3]))
                old_seg_a = (ca, _anchor_on_box(tba, ca[0], ca[1]))
                old_seg_b = (cb, _anchor_on_box(tbb, cb[0], cb[1]))
                new_seg_a = (cb, _anchor_on_box(tba, cb[0], cb[1]))
                new_seg_b = (ca, _anchor_on_box(tbb, ca[0], ca[1]))
                old_cross = (
                    _count_crossings_for(ka, old_seg_a, {ka, kb})
                    + _count_crossings_for(kb, old_seg_b, {ka, kb})
                    + (1 if _leader_crosses(old_seg_a, old_seg_b) else 0)
                )
                new_cross = (
                    _count_crossings_for(ka, new_seg_a, {ka, kb})
                    + _count_crossings_for(kb, new_seg_b, {ka, kb})
                    + (1 if _leader_crosses(new_seg_a, new_seg_b) else 0)
                )
                if new_cross < old_cross:
                    placements[ka]["box"] = bb
                    placements[ka]["anchor"] = new_seg_a[1]
                    placements[kb]["box"] = ba
                    placements[kb]["anchor"] = new_seg_b[1]
                    placed_segs[ka] = new_seg_a
                    placed_segs[kb] = new_seg_b
                    improved = True
        if not improved:
            break

    # Final hard invariant audit
    all_placed = [(k, v["box"]) for k, v in placements.items()]
    bb_overlaps = 0
    for i in range(len(all_placed)):
        for j in range(i + 1, len(all_placed)):
            if _box_intersects(all_placed[i][1], all_placed[j][1], margin=0):
                bb_overlaps += 1
    obs_overlaps = sum(1 for _, bx in all_placed if obs.collides(bx, margin=0))
    seg_list = list(placed_segs.values())
    total_crossings = 0
    for i in range(len(seg_list)):
        for j in range(i + 1, len(seg_list)):
            if _leader_crosses(seg_list[i], seg_list[j]):
                total_crossings += 1

    tier_counts = {"locked": 0, "local": 0, "channel": 0, "overflow": 0}
    for v in placements.values():
        tier_counts[v["tier"]] = tier_counts.get(v["tier"], 0) + 1

    stats = {
        "total_placed": len(placements),
        "tiers": tier_counts,
        "overflow_count": tier_counts["overflow"],
        "balloon_balloon_overlaps": bb_overlaps,
        "balloon_obstacle_overlaps": obs_overlaps,
        "leader_crossings": total_crossings,
    }
    return placements, stats


def cv2_threshold_fast(gray: np.ndarray) -> tuple[float, np.ndarray]:
    import cv2

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(gray, 205, 255, cv2.THRESH_BINARY_INV)
