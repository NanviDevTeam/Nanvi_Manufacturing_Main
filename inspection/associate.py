"""Stage 3 association engine: balloon linking, auto-numbering, and datum linking.

Connects detected inspection balloons to characteristics via OpenCV leader-line
tracing (`HoughLinesP` segment graph + local contour bridge) with nearest-neighbor
fallback, assigns deterministic view-then-top-to-bottom-then-left-to-right
numbers when no balloons exist, preserves duplicate nominals across distinct
views, and links datum letters to their geometric datum features.
"""

from __future__ import annotations

import copy
import logging
import math
import re
import statistics
from collections import deque
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from .spatial_index import SpatialRectIndex

logger = logging.getLogger(__name__)

INSPECTABLE_CLASSES: frozenset[str] = frozenset(
    {
        "linear_dim",
        "diameter_dim",
        "radius_dim",
        "angle_dim",
        "chamfer_dim",
        "gdt_frame",
        "surface_finish",
    }
)


def _balloon_sort_key(bnum: Any) -> tuple[int, int, str, str]:
    s = str(bnum or "").strip()
    if not s:
        return (999999, 0, "", s)
    from inspection.drawing_patterns import format_balloon_id

    norm = format_balloon_id(s)
    if isinstance(norm, int):
        return (norm, 0, "", s)
    if isinstance(norm, str):
        m_n = re.match(r"^(\d+)(?:[\-./](\d+)|([A-HJ-NP-Za-hj-np-z]))?$", norm)
        if m_n:
            return (int(m_n.group(1)), int(m_n.group(2) or 0), (m_n.group(3) or "").upper(), s)
    m = re.match(r"^(\d+)(?:[\-./](\d+)|([A-HJ-NP-Za-hj-np-z]))?$", s)
    if m:
        return (int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").upper(), s)
    return (999999, 0, "", s)


def _attach_balloon_to_target(
    balloon: dict[str, Any],
    target: dict[str, Any],
    method: str,
    polyline: Optional[list[list[int]]],
) -> None:
    """Attach a balloon to a target item, supporting many-to-one shared callouts."""
    b_num = balloon.get("balloon_number")
    if b_num is None:
        b_num = (balloon.get("parsed") or {}).get("balloon_number")

    balloon["linked_to_id"] = target["id"]
    balloon["association_method"] = method
    balloon["leader_path"] = polyline

    existing_bnums: list[Any] = list(target.get("balloon_numbers") or [])
    if not existing_bnums and target.get("balloon_number") is not None:
        existing_bnums.append(target["balloon_number"])
    if b_num is not None and str(b_num) not in {str(x) for x in existing_bnums}:
        existing_bnums.append(b_num)
    existing_bnums.sort(key=_balloon_sort_key)

    prev_primary = target.get("balloon_number")
    prev_method = str(target.get("association_method") or "")
    _prio = {"leader_line": 3, "row_alignment": 2, "vlm_leader_pick": 2, "nearest": 1, "nearest_neighbor": 1}
    prev_prio = _prio.get(prev_method, 0)
    new_prio = _prio.get(str(method or ""), 0)

    target["balloon_numbers"] = existing_bnums
    new_primary = existing_bnums[0] if existing_bnums else b_num
    target["balloon_number"] = new_primary
    target["balloon_source"] = "existing"
    # Keep balloon_bbox/linked_to_id aligned with the highest-priority association method;
    # among equal-priority associations, prefer the primary (lowest-sorted) balloon number.
    should_replace_owner = (
        "balloon_bbox" not in target
        or new_prio > prev_prio
        or (
            new_prio == prev_prio
            and b_num is not None
            and str(b_num) == str(new_primary)
            and str(new_primary) != str(prev_primary)
        )
    )
    if should_replace_owner:
        target["balloon_bbox"] = balloon["bbox"]
        target["linked_to_id"] = balloon["id"]

    # Preserve stronger geometric methods (leader_line / row_alignment) over weaker fallbacks (nearest)
    if new_prio >= prev_prio:
        target["association_method"] = method
        target["leader_path"] = polyline

    if method in ("nearest", "nearest_neighbor"):
        target["needs_review"] = True

    b_cls = (balloon.get("parsed") or {}).get("classification")
    if b_cls:
        target.setdefault("parsed", {})["classification"] = b_cls

    b_flags = balloon.get("validation_flags") or []
    b_parsed = balloon.get("parsed") or {}
    if "number_inferred_from_sequence" in b_flags or b_parsed.get("inferred_from_sequence"):
        target["needs_review"] = True
        t_flags = target.setdefault("validation_flags", [])
        if "number_inferred_from_sequence" not in t_flags:
            t_flags.append("number_inferred_from_sequence")
        t_msgs = target.setdefault("validation_messages", [])
        if "number inferred from sequence" not in t_msgs:
            t_msgs.append("number inferred from sequence")
        cur_note = str(target.setdefault("parsed", {}).get("note") or "").strip()
        if "number inferred from sequence" not in cur_note.lower():
            target["parsed"]["note"] = (
                f"{cur_note}; number inferred from sequence" if cur_note else "number inferred from sequence"
            )


def _rect_distance(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, aw, ah = a[:4]
    bx1, by1, bw, bh = b[:4]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    dx = max(0.0, max(bx1 - ax2, ax1 - bx2))
    dy = max(0.0, max(by1 - ay2, ay1 - by2))
    return float(math.hypot(dx, dy))


def _point_to_rect_distance(px: float, py: float, rect: Sequence[float]) -> tuple[float, tuple[float, float]]:
    rx, ry, rw, rh = rect[:4]
    qx = min(max(px, rx), rx + rw)
    qy = min(max(py, ry), ry + rh)
    return float(math.hypot(px - qx, py - qy)), (float(qx), float(qy))


def _point_to_segment_distance(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> tuple[float, tuple[float, float]]:
    vx, vy = x2 - x1, y2 - y1
    seg_len2 = vx * vx + vy * vy
    if seg_len2 <= 1e-9:
        return float(math.hypot(px - x1, py - y1)), (float(x1), float(y1))
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / seg_len2))
    qx = x1 + t * vx
    qy = y1 + t * vy
    return float(math.hypot(px - qx, py - qy)), (float(qx), float(qy))


def _segment_to_rect_distance(
    seg: tuple[int, int, int, int], rect: Sequence[float]
) -> tuple[float, tuple[float, float]]:
    """Approximate minimum distance between a line segment and a rectangle."""
    x1, y1, x2, y2 = [float(v) for v in seg]
    rx, ry, rw, rh = [float(v) for v in rect[:4]]
    best_d = float("inf")
    best_pt = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    # Sample along segment plus corners of rectangle
    steps = max(4, min(20, int(math.hypot(x2 - x1, y2 - y1) / 8.0) + 1))
    for i in range(steps + 1):
        t = i / float(steps)
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        d, _ = _point_to_rect_distance(px, py, (rx, ry, rw, rh))
        if d < best_d:
            best_d = d
            best_pt = (px, py)
    for cx, cy in ((rx, ry), (rx + rw, ry), (rx, ry + rh), (rx + rw, ry + rh)):
        d, q = _point_to_segment_distance(cx, cy, x1, y1, x2, y2)
        if d < best_d:
            best_d = d
            best_pt = q
    return best_d, best_pt


def _extract_leader_segments(
    gray: np.ndarray,
    text_bboxes: Sequence[Sequence[float]],
    excluded_boxes: Sequence[Sequence[float]],
) -> list[tuple[int, int, int, int]]:
    """Detect non-border ink line segments suitable for leader/datum tracing."""
    h, w = gray.shape[:2]
    edges = cv2.Canny(gray, 50, 150)

    # Suppress sheet-wide border/frame lines while keeping view leader lines
    min_len = max(10, int(min(h, w) * 0.008))
    max_border = 0.55 * max(h, w)

    # Slightly mask interior of large exclusion zones (title block, rev table, notes)
    # Inset mask by margin so leader lines crossing or terminating inside mask margins survive
    margin = max(16, int(0.015 * min(h, w)))
    mask = np.full((h, w), 255, dtype=np.uint8)
    for eb in excluded_boxes:
        if len(eb) < 4:
            continue
        x, y, bw, bh = [int(v) for v in eb[:4]]
        xm = x + margin
        ym = y + margin
        wm = max(0, bw - 2 * margin)
        hm = max(0, bh - 2 * margin)
        if wm > 0 and hm > 0:
            cv2.rectangle(mask, (max(0, xm), max(0, ym)), (min(w, xm + wm), min(h, ym + hm)), 0, -1)

    # Also suppress dense text glyph strokes inside callout text interiors (shrunk by 2px so touching tips survive)
    for tb in text_bboxes:
        if len(tb) < 4:
            continue
        x, y, bw, bh = [int(v) for v in tb[:4]]
        if bw > 6 and bh > 6:
            cv2.rectangle(mask, (max(0, x + 2), max(0, y + 2)), (min(w, x + bw - 2), min(h, y + bh - 2)), 0, -1)

    masked_edges = cv2.bitwise_and(edges, mask)
    raw_lines = cv2.HoughLinesP(
        masked_edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=16,
        minLineLength=min_len,
        maxLineGap=6,
    )
    segments: list[tuple[int, int, int, int]] = []
    if raw_lines is not None:
        for x1, y1, x2, y2 in raw_lines.reshape(-1, 4):
            length = math.hypot(x2 - x1, y2 - y1)
            if length < min_len or length > max_border:
                continue
            segments.append((int(x1), int(y1), int(x2), int(y2)))
    return segments


def _detect_balloon_exit_side(
    balloon: dict[str, Any],
    gray: np.ndarray,
    segments: Sequence[tuple[int, int, int, int]],
) -> str:
    """Detect whether a balloon's leader stub exits from the left ('L'), right ('R'), or unknown ('')."""
    h, w = gray.shape[:2]
    bx, by, bw, bh = [int(v) for v in balloon["bbox"][:4]]
    bcy = by + bh / 2.0

    y0 = max(0, by + int(0.18 * bh))
    y1 = min(h, by + int(0.82 * bh))
    left_score = 0.0
    right_score = 0.0

    if y1 > y0:
        lx0, lx1 = max(0, bx - 16), max(0, bx - 1)
        rx0, rx1 = min(w, bx + bw + 1), min(w, bx + bw + 16)
        if lx1 > lx0:
            l_strip = gray[y0:y1, lx0:lx1] < 175
            left_score += float(np.sum(np.any(l_strip, axis=0)))
        if rx1 > rx0:
            r_strip = gray[y0:y1, rx0:rx1] < 175
            right_score += float(np.sum(np.any(r_strip, axis=0)))

    for x1, sy1, x2, sy2 in segments:
        if abs(sy1 - bcy) <= 0.65 * bh and abs(x1 - bx) <= 10 and x2 < bx - 4:
            left_score += 10.0
        elif abs(sy2 - bcy) <= 0.65 * bh and abs(x2 - bx) <= 10 and x1 < bx - 4:
            left_score += 10.0
        if abs(sy1 - bcy) <= 0.65 * bh and abs(x1 - (bx + bw)) <= 10 and x2 > bx + bw + 4:
            right_score += 10.0
        elif abs(sy2 - bcy) <= 0.65 * bh and abs(x2 - (bx + bw)) <= 10 and x1 > bx + bw + 4:
            right_score += 10.0

    if right_score >= max(5.0, 1.7 * left_score):
        return "R"
    if left_score >= max(5.0, 1.7 * right_score):
        return "L"
    return ""


def _build_target_dimension_segments(
    targets: Sequence[dict[str, Any]],
    segments: Sequence[tuple[int, int, int, int]],
) -> dict[str, list[tuple[int, int, int, int]]]:
    """Map each target ID to Hough line segments forming its attached dimension line / leader shelf."""
    out: dict[str, list[tuple[int, int, int, int]]] = {}
    for t in targets:
        tx, ty, tw, th = [float(v) for v in t["bbox"][:4]]
        is_vert = th >= 1.25 * tw
        attached: list[tuple[int, int, int, int]] = []
        for seg in segments:
            x1, y1, x2, y2 = seg
            slen = math.hypot(x2 - x1, y2 - y1)
            if slen > 240.0:
                continue
            d_rect, _ = _segment_to_rect_distance(seg, t["bbox"])
            if is_vert:
                # Vertical dimension line passing alongside or through the vertical text callout
                if d_rect <= max(28.0, 1.15 * tw) and abs(x2 - x1) <= 0.38 * max(1, abs(y2 - y1)):
                    attached.append(seg)
            else:
                if d_rect <= max(16.0, 0.70 * min(tw, th)):
                    attached.append(seg)
        out[t["id"]] = attached
    return out


def _pt_strictly_inside(px: float, py: float, rect: Sequence[float], shrink: float = 4.0) -> bool:
    rx, ry, rw, rh = [float(v) for v in rect[:4]]
    if rw <= 2.0 * shrink or rh <= 2.0 * shrink:
        return rx <= px <= rx + rw and ry <= py <= ry + rh
    return (rx + shrink) <= px <= (rx + rw - shrink) and (ry + shrink) <= py <= (ry + rh - shrink)


def _same_view_allowed(
    balloon: dict[str, Any],
    target: dict[str, Any],
    view_bboxes_by_id: dict[Any, list[int]],
    view_diag_map: dict[Any, float],
    balloon_only_views: set[Any] | None = None,
) -> bool:
    """Callout and pill must belong to the same view (note pills and balloon-only margin columns are exempt)."""
    if target.get("cls") == "note" or balloon.get("linked_to_cls") == "note":
        return True
    bv = balloon.get("view_id")
    tv = target.get("view_id")
    if bv is not None and balloon_only_views and bv in balloon_only_views:
        bv = None
    if bv is not None and tv is not None:
        return bv == tv
    if bv is None and tv is not None and tv in view_bboxes_by_id:
        bx, by, bw, bh = balloon["bbox"][:4]
        d_out = _point_to_rect_distance(bx + bw / 2.0, by + bh / 2.0, view_bboxes_by_id[tv])[0]
        return d_out <= max(450.0, 0.85 * view_diag_map[tv])
    if tv is None and bv is not None and bv in view_bboxes_by_id:
        tx, ty, tw, th = target["bbox"][:4]
        d_out = _point_to_rect_distance(tx + tw / 2.0, ty + th / 2.0, view_bboxes_by_id[bv])[0]
        return d_out <= max(450.0, 0.85 * view_diag_map[bv])
    return True


def _row_aligned_target(
    balloon: dict[str, Any],
    targets: Sequence[dict[str, Any]],
    view_bboxes_by_id: dict[Any, list[int]],
    view_diag_map: dict[Any, float],
    linked_target_ids: set[str] | None = None,
    max_gap_override: float | None = None,
    balloon_only_views: set[Any] | None = None,
) -> Optional[dict[str, Any]]:
    """Prefer a nearby callout on the balloon's row when its leader is ambiguous."""
    bx, by, bw, bh = [float(v) for v in balloon["bbox"][:4]]
    bcy = by + bh / 2.0
    max_gap = max_gap_override if max_gap_override is not None else max(240.0, 3.6 * bw)
    max_dy = max(14.0, 0.80 * bh)
    linked_set = linked_target_ids or set()
    ranked: list[tuple[int, int, float, float, dict[str, Any]]] = []
    for target in targets:
        if not _same_view_allowed(balloon, target, view_bboxes_by_id, view_diag_map, balloon_only_views):
            continue
        tx, ty, tw, th = [float(v) for v in target["bbox"][:4]]
        dy = abs(bcy - (ty + th / 2.0))
        gap = _rect_distance(balloon["bbox"], target["bbox"])
        if dy > max_dy or gap > max_gap:
            continue
        is_taken = 1 if target.get("id") in linked_set else 0
        if is_taken and gap > 24.0:
            continue
        ranked.append((is_taken, int(round(gap / 14.0)), dy, gap, target))
    if not ranked:
        return None
    return min(ranked, key=lambda row: (row[0], row[1], row[2], row[3]))[4]


def _max_leader_len_for_pair(
    balloon: dict[str, Any],
    target: dict[str, Any],
    view_diag_map: dict[Any, float],
    sheet_diag: float,
    *,
    view_frac: float = 0.80,
    no_view_frac: float = 0.35,
) -> float:
    tv = target.get("view_id")
    bv = balloon.get("view_id")
    if tv is not None and tv in view_diag_map:
        return max(48.0, view_frac * view_diag_map[tv])
    if bv is not None and bv in view_diag_map:
        return max(48.0, view_frac * view_diag_map[bv])
    return max(48.0, no_view_frac * sheet_diag)


def _leader_crosses_other_region(
    pts: Sequence[Sequence[float]] | None,
    balloon: dict[str, Any],
    target: dict[str, Any],
    view_bboxes_by_id: dict[Any, list[int]],
    excluded_regions: Sequence[Sequence[float]],
) -> bool:
    """Return True if a leader polyline crosses into a different view or excluded table/block."""
    if not pts or len(pts) < 2:
        return False
    is_note = target.get("cls") == "note" or balloon.get("linked_to_cls") == "note"
    bv = balloon.get("view_id")
    tv = target.get("view_id")
    other_views = [
        vb for vid, vb in view_bboxes_by_id.items()
        if vid != bv and vid != tv
    ]
    for idx in range(len(pts) - 1):
        x0, y0 = float(pts[idx][0]), float(pts[idx][1])
        x1, y1 = float(pts[idx + 1][0]), float(pts[idx + 1][1])
        for frac in (0.15, 0.30, 0.45, 0.55, 0.70, 0.85):
            sx = x0 + frac * (x1 - x0)
            sy = y0 + frac * (y1 - y0)
            if not is_note:
                for ov in other_views:
                    if _pt_strictly_inside(sx, sy, ov, shrink=6.0):
                        return True
            for ex in excluded_regions:
                if _pt_strictly_inside(sx, sy, ex, shrink=4.0):
                    return True
    return False


def _find_inline_stub_target(
    balloon: dict[str, Any],
    targets: Sequence[dict[str, Any]],
    all_balloons: Sequence[dict[str, Any]],
    gray: np.ndarray,
    exit_side: str,
    linked_target_ids: set[str],
    view_bboxes_by_id: dict[Any, list[int]] | None = None,
    view_diag_map: dict[Any, float] | None = None,
    excluded_regions: Sequence[Sequence[float]] = (),
    sheet_diag: float = 0.0,
) -> tuple[Optional[dict[str, Any]], Optional[list[list[int]]], float]:
    """Find a 0-hop target sitting on the same horizontal row as the balloon along its stub exit side."""
    h, w = gray.shape[:2]
    eff_sheet_diag = sheet_diag or math.hypot(h, w)
    v_boxes = view_bboxes_by_id or {}
    v_diags = view_diag_map or {}
    bx, by, bw, bh = [float(v) for v in balloon["bbox"][:4]]
    bcx = bx + bw / 2.0
    bcy = by + bh / 2.0

    best_target: Optional[dict[str, Any]] = None
    best_poly: Optional[list[list[int]]] = None
    best_score = float("inf")

    for t in targets:
        if v_boxes and not _same_view_allowed(balloon, t, v_boxes, v_diags):
            continue
        tx, ty, tw, th = [float(v) for v in t["bbox"][:4]]
        tcx = tx + tw / 2.0
        tcy = ty + th / 2.0
        max_rel_inline = _max_leader_len_for_pair(balloon, t, v_diags, eff_sheet_diag, view_frac=0.75, no_view_frac=0.48)
        dy = abs(tcy - bcy)
        row_tol = max(20.0, 0.82 * max(bh, min(th, 36.0)))
        vert_span_ok = (ty - 8.0) <= bcy <= (ty + th + 8.0)
        if dy > row_tol and not vert_span_ok:
            continue

        base_max_gap = min(max_rel_inline, max(240.0, 4.6 * bw))
        ink_max_gap = min(max_rel_inline, max(base_max_gap, 0.36 * w))
        if tcx >= bcx:
            side = "R"
            gap_x = tx - (bx + bw)
            if gap_x < -16.0 or gap_x > ink_max_gap:
                continue
            if exit_side == "L" and gap_x > 28.0:
                continue
        else:
            side = "L"
            gap_x = bx - (tx + tw)
            if gap_x < -16.0 or gap_x > ink_max_gap:
                continue
            if exit_side == "R" and gap_x > 22.0:
                continue

        start_x = int(round(bx + bw if side == "R" else bx))
        end_x = int(round(tx if side == "R" else tx + tw))
        cand_poly = [[start_x, int(round(bcy))], [end_x, int(round(tcy))]]
        if _leader_crosses_other_region(cand_poly, balloon, t, v_boxes, excluded_regions):
            continue

        # Ensure no other balloon sits horizontally between this balloon and the candidate target on the same row
        blocked = False
        for ob in all_balloons:
            if ob["id"] == balloon["id"]:
                continue
            obx, oby, obw, obh = [float(v) for v in ob["bbox"][:4]]
            obcx = obx + obw / 2.0
            obcy = oby + obh / 2.0
            if abs(obcy - bcy) <= max(18.0, 0.85 * bh):
                if side == "R" and (bx + bw - 6.0) <= obcx <= (tx + 6.0):
                    blocked = True
                    break
                if side == "L" and (tx + tw - 6.0) <= obcx <= (bx + 6.0):
                    blocked = True
                    break
        if blocked:
            continue

        # Check horizontal corridor ink between balloon endcap and target bbox
        ink_bonus = 0.0
        col_cov = 0.0
        if gap_x > 6.0:
            cy0 = max(0, int(min(bcy, tcy) - max(6.0, 0.35 * bh)))
            cy1 = min(h, int(max(bcy, tcy) + max(6.0, 0.35 * bh)))
            cx0 = max(0, int(bx + bw if side == "R" else tx + tw))
            cx1 = min(w, int(tx if side == "R" else bx))
            if cy1 > cy0 and cx1 > cx0:
                strip = gray[cy0:cy1, cx0:cx1] < 185
                col_cov = float(np.mean(np.any(strip, axis=0)))
                if gap_x > base_max_gap and col_cov < 0.52:
                    # Long horizontal spans (> base_max_gap) require verified continuous leader ink
                    continue
                if col_cov >= 0.45:
                    ink_bonus = -16.0
                elif col_cov < 0.10 and gap_x > max(75.0, 1.8 * bw):
                    # No connecting leader ink across a wide empty gap
                    continue
        elif gap_x > base_max_gap:
            continue

        side_penalty = 0.0 if (not exit_side or exit_side == side) else 30.0
        shared_penalty = 22.0 if t["id"] in linked_target_ids else 0.0
        score = max(0.0, gap_x) * 0.85 + dy * 3.2 + side_penalty + shared_penalty + ink_bonus
        if score < best_score:
            best_score = score
            best_target = t
            best_poly = cand_poly

    return best_target, best_poly, best_score


def _trace_leader_via_hough(
    balloon: dict[str, Any],
    targets: Sequence[dict[str, Any]],
    segments: Sequence[tuple[int, int, int, int]],
    target_dim_segs: dict[str, list[tuple[int, int, int, int]]],
    exit_side: str,
    linked_target_ids: set[str],
    view_bboxes_by_id: dict[Any, list[int]] | None = None,
    view_diag_map: dict[Any, float] | None = None,
    excluded_regions: Sequence[Sequence[float]] = (),
    sheet_diag: float = 0.0,
) -> tuple[Optional[dict[str, Any]], Optional[list[list[int]]], float]:
    """Trace connected Hough line segments emerging from a balloon toward a target bbox or its dimension line."""
    v_boxes = view_bboxes_by_id or {}
    v_diags = view_diag_map or {}
    eff_sheet_diag = sheet_diag or 2000.0
    bx, by, bw, bh = [float(v) for v in balloon["bbox"][:4]]
    bcx = bx + bw / 2.0
    bcy = by + bh / 2.0
    br = max(bw, bh) / 2.0
    if not segments:
        return None, None, float("inf")

    ring_tol = max(14.0, 0.55 * br)
    start_indices: list[int] = []
    for idx, seg in enumerate(segments):
        x1, y1, x2, y2 = seg
        d_rect, _ = _segment_to_rect_distance(seg, balloon["bbox"])
        d1 = _point_to_rect_distance(x1, y1, balloon["bbox"])[0]
        d2 = _point_to_rect_distance(x2, y2, balloon["bbox"])[0]
        if min(d1, d2, d_rect) <= ring_tol and max(d1, d2) > 4.0:
            fx, _fy = (x2, y2) if d2 >= d1 else (x1, y1)
            if exit_side == "R" and fx < bx - 8.0:
                continue
            if exit_side == "L" and fx > bx + bw + 8.0:
                continue
            start_indices.append(idx)

    if not start_indices:
        return None, None, float("inf")

    b_vid = balloon.get("view_id")
    b_diag = v_diags.get(b_vid) if b_vid is not None else None
    max_hop_seg = (0.55 * b_diag) if b_diag is not None else (0.45 * eff_sheet_diag)

    # Precompute tight AABBs and lengths for fast O(1) spatial rejection during BFS
    seg_meta: list[tuple[int, int, int, int, float]] = [
        (
            min(s[0], s[2]),
            min(s[1], s[3]),
            max(s[0], s[2]),
            max(s[1], s[3]),
            math.hypot(s[2] - s[0], s[3] - s[1]),
        )
        for s in segments
    ]

    # BFS across chained elbow/leader segments (max 3 hops, capped at 180 visited segments so
    # touching a dense CAD part outline never floods thousands of mesh segments)
    depth_map: dict[int, int] = {i: 0 for i in start_indices}
    parent: dict[int, Optional[int]] = {i: None for i in start_indices}
    queue: deque[tuple[int, int]] = deque((i, 0) for i in start_indices)
    endpoint_gap = max(14.0, 0.60 * br)
    max_visited_segs = 180

    while queue and len(depth_map) < max_visited_segs:
        cur, depth = queue.popleft()
        if depth >= 3:
            continue
        cx1, cy1, cx2, cy2 = segments[cur]
        c_x0, c_y0, c_x1, c_y1, _ = seg_meta[cur]
        c_x0_p = c_x0 - endpoint_gap
        c_y0_p = c_y0 - endpoint_gap
        c_x1_p = c_x1 + endpoint_gap
        c_y1_p = c_y1 + endpoint_gap
        for j, (nx1, ny1, nx2, ny2) in enumerate(segments):
            if j in depth_map:
                continue
            n_x0, n_y0, n_x1, n_y1, n_len = seg_meta[j]
            if n_len > max_hop_seg:
                continue
            if n_x1 < c_x0_p or n_x0 > c_x1_p or n_y1 < c_y0_p or n_y0 > c_y1_p:
                continue
            d_join = min(
                _point_to_segment_distance(cx1, cy1, nx1, ny1, nx2, ny2)[0],
                _point_to_segment_distance(cx2, cy2, nx1, ny1, nx2, ny2)[0],
                _point_to_segment_distance(nx1, ny1, cx1, cy1, cx2, cy2)[0],
                _point_to_segment_distance(nx2, ny2, cx1, cy1, cx2, cy2)[0],
            )
            if d_join <= endpoint_gap:
                depth_map[j] = depth + 1
                parent[j] = cur
                queue.append((j, depth + 1))
                if len(depth_map) >= max_visited_segs:
                    break

    target_tol = max(22.0, 0.90 * br)
    best_target: Optional[dict[str, Any]] = None
    best_score = float("inf")
    best_seg_idx: Optional[int] = None
    best_hit_pt: Optional[tuple[float, float]] = None

    for t in targets:
        if v_boxes and not _same_view_allowed(balloon, t, v_boxes, v_diags):
            continue
        max_len = _max_leader_len_for_pair(balloon, t, v_diags, eff_sheet_diag, view_frac=0.82, no_view_frac=0.48)
        t_box = t["bbox"]
        shared_pen = 22.0 if t["id"] in linked_target_ids else 0.0
        dim_segs = target_dim_segs.get(t["id"]) or []
        for s_idx, d_hop in depth_map.items():
            seg = segments[s_idx]
            d_rect, hit_pt = _segment_to_rect_distance(seg, t_box)
            if d_rect <= target_tol:
                dist_from_balloon = math.hypot(hit_pt[0] - bcx, hit_pt[1] - bcy)
                if dist_from_balloon > max_len:
                    continue
                if _leader_crosses_other_region([[bcx, bcy], [hit_pt[0], hit_pt[1]]], balloon, t, v_boxes, excluded_regions):
                    continue
                score = d_rect * 2.5 + d_hop * 36.0 + dist_from_balloon * 0.14 + shared_pen
                if score < best_score:
                    best_score = score
                    best_target = t
                    best_seg_idx = s_idx
                    best_hit_pt = hit_pt
            elif dim_segs:
                # Check if leader segment endpoint touches the target's attached dimension line
                sx1, sy1, sx2, sy2 = seg
                for dseg in dim_segs:
                    dx1, dy1, dx2, dy2 = dseg
                    d_end1, h1 = _point_to_segment_distance(sx1, sy1, dx1, dy1, dx2, dy2)
                    d_end2, h2 = _point_to_segment_distance(sx2, sy2, dx1, dy1, dx2, dy2)
                    d_dim, h_pt = (d_end1, h1) if d_end1 <= d_end2 else (d_end2, h2)
                    if d_dim <= 14.0:
                        dist_from_balloon = math.hypot(h_pt[0] - bcx, h_pt[1] - bcy)
                        if dist_from_balloon > max_len:
                            continue
                        if _leader_crosses_other_region([[bcx, bcy], [h_pt[0], h_pt[1]]], balloon, t, v_boxes, excluded_regions):
                            continue
                        score = d_dim * 2.5 + d_hop * 36.0 + dist_from_balloon * 0.16 + 16.0 + shared_pen
                        if score < best_score:
                            best_score = score
                            best_target = t
                            best_seg_idx = s_idx
                            best_hit_pt = h_pt
                            best_hit_pt = h_pt

    if best_target is None or best_seg_idx is None or best_hit_pt is None:
        return None, None, float("inf")

    chain: list[int] = []
    cur_idx: Optional[int] = best_seg_idx
    while cur_idx is not None:
        chain.append(cur_idx)
        cur_idx = parent.get(cur_idx)
    chain.reverse()

    polyline: list[list[int]] = [[int(round(bcx)), int(round(bcy))]]
    for s_idx in chain:
        x1, y1, x2, y2 = segments[s_idx]
        last = polyline[-1]
        if math.hypot(x1 - last[0], y1 - last[1]) <= math.hypot(x2 - last[0], y2 - last[1]):
            polyline.append([int(x1), int(y1)])
            polyline.append([int(x2), int(y2)])
        else:
            polyline.append([int(x2), int(y2)])
            polyline.append([int(x1), int(y1)])
    polyline.append([int(round(best_hit_pt[0])), int(round(best_hit_pt[1]))])
    return best_target, polyline, best_score


def _trace_leader_via_contour_bridge(
    balloon: dict[str, Any],
    targets: Sequence[dict[str, Any]],
    gray: np.ndarray,
    used_target_ids: set[str],
    view_bboxes_by_id: dict[Any, list[int]] | None = None,
    view_diag_map: dict[Any, float] | None = None,
    excluded_regions: Sequence[Sequence[float]] = (),
    sheet_diag: float = 0.0,
) -> Optional[dict[str, Any]]:
    """Fallback OpenCV connected-component leader check inside a local view-relative crop."""
    h, w = gray.shape[:2]
    eff_sheet_diag = sheet_diag or math.hypot(h, w)
    v_boxes = view_bboxes_by_id or {}
    v_diags = view_diag_map or {}
    bx, by, bw, bh = balloon["bbox"]
    bcx = bx + bw / 2.0
    bcy = by + bh / 2.0
    br = max(bw, bh) / 2.0
    b_vid = balloon.get("view_id")
    b_diag = v_diags.get(b_vid) if b_vid is not None else None
    roi_radius = int(min(0.75 * b_diag, 0.35 * eff_sheet_diag) if b_diag is not None else max(80.0, 0.30 * eff_sheet_diag))

    nearby = [
        t
        for t in targets
        if t["id"] not in used_target_ids
        and (not v_boxes or _same_view_allowed(balloon, t, v_boxes, v_diags))
        and _point_to_rect_distance(bcx, bcy, t["bbox"])[0] <= _max_leader_len_for_pair(
            balloon, t, v_diags, eff_sheet_diag, view_frac=0.75, no_view_frac=0.30
        )
    ]
    if not nearby:
        return None

    x0 = max(0, int(bcx - roi_radius))
    y0 = max(0, int(bcy - roi_radius))
    x1 = min(w, int(bcx + roi_radius))
    y1 = min(h, int(bcy + roi_radius))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None

    ink = (crop < 175).astype(np.uint8) * 255
    ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    # Sample labels around the balloon's outer ring
    ring_labels: set[int] = set()
    for ang_deg in range(0, 360, 15):
        rad = math.radians(ang_deg)
        sx = int(round(bcx - x0 + (br + 3) * math.cos(rad)))
        sy = int(round(bcy - y0 + (br + 3) * math.sin(rad)))
        if 0 <= sx < (x1 - x0) and 0 <= sy < (y1 - y0):
            lbl = int(labels[sy, sx])
            if lbl > 0:
                ring_labels.add(lbl)

    if not ring_labels or num_labels <= 1:
        return None

    best_target: Optional[dict[str, Any]] = None
    best_dist = float("inf")
    for t in nearby:
        tx, ty, tw, th = t["bbox"]
        pad = 6
        lx0 = max(0, tx - x0 - pad)
        ly0 = max(0, ty - y0 - pad)
        lx1 = min(x1 - x0, tx - x0 + tw + pad)
        ly1 = min(y1 - y0, ty - y0 + th + pad)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        sub = labels[ly0:ly1, lx0:lx1]
        hit = any(lbl in ring_labels for lbl in np.unique(sub) if lbl > 0)
        if hit:
            d, pt_t = _point_to_rect_distance(bcx, bcy, t["bbox"])
            if _leader_crosses_other_region([[bcx, bcy], [pt_t[0], pt_t[1]]], balloon, t, v_boxes, excluded_regions):
                continue
            if d < best_dist:
                best_dist = d
                best_target = t
    return best_target


def _link_nearest_target(
    balloon: dict[str, Any],
    targets: Sequence[dict[str, Any]],
    used_target_ids: set[str],
    sheet_diag: float,
    view_bboxes_by_id: dict[Any, list[int]] | None = None,
    view_diag_map: dict[Any, float] | None = None,
    excluded_regions: Sequence[Sequence[float]] = (),
) -> Optional[dict[str, Any]]:
    v_boxes = view_bboxes_by_id or {}
    v_diags = view_diag_map or {}
    bx, by, bw, bh = balloon["bbox"]
    bcx = bx + bw / 2.0
    bcy = by + bh / 2.0
    b_view = balloon.get("view_id")

    best_t: Optional[dict[str, Any]] = None
    best_score = float("inf")
    hard_cap = float(sheet_diag) if sheet_diag and sheet_diag > 0 else float("inf")
    if len(targets) >= 12:
        idx = SpatialRectIndex([(t, t["bbox"]) for t in targets if t["id"] not in used_target_ids])
        search_r = min(hard_cap, max(sheet_diag * 0.40, max(v_diags.values(), default=0.0) * 0.40, 1.0))
        candidates = [t for _, _, t in idx.query_within_distance((bcx, bcy, 0.0, 0.0), search_r)]
    else:
        candidates = [t for t in targets if t["id"] not in used_target_ids]
    for t in candidates:
        if v_boxes and not _same_view_allowed(balloon, t, v_boxes, v_diags):
            continue
        max_dist = min(
            hard_cap,
            _max_leader_len_for_pair(balloon, t, v_diags, sheet_diag, view_frac=0.35, no_view_frac=0.22),
        )
        d, pt_t = _point_to_rect_distance(bcx, bcy, t["bbox"])
        if d > max_dist:
            continue
        if _leader_crosses_other_region([[bcx, bcy], [pt_t[0], pt_t[1]]], balloon, t, v_boxes, excluded_regions):
            continue
        t_view = t.get("view_id")
        view_penalty = 150.0 if (b_view is not None and t_view is not None and b_view != t_view) else 0.0
        score = d + view_penalty
        if score < best_score:
            best_score = score
            best_t = t
    return best_t


def _sort_characteristics_stably(
    characteristics: list[dict[str, Any]],
    layout: dict[str, Any] | None,
    order: str = "reading",
) -> list[dict[str, Any]]:
    """Order characteristics deterministically: reading order or clockwise order by view."""
    views = (layout or {}).get("views") or []
    view_rank_map: dict[Any, int] = {}
    for idx, v in enumerate(views):
        vid = v.get("id")
        if vid is not None:
            view_rank_map[vid] = idx

    if order == "clockwise":
        by_view: dict[Any, list[dict[str, Any]]] = {}
        for c in characteristics:
            vid = c.get("view_id")
            by_view.setdefault(vid, []).append(c)

        sorted_chars: list[dict[str, Any]] = []
        for vid, group in sorted(by_view.items(), key=lambda kv: view_rank_map.get(kv[0], 999)):
            cxs = [c["bbox"][0] + c["bbox"][2] / 2.0 for c in group]
            cys = [c["bbox"][1] + c["bbox"][3] / 2.0 for c in group]
            cx_v = statistics.median(cxs) if cxs else 0.0
            cy_v = statistics.median(cys) if cys else 0.0

            def _cw_sort_key(item: dict[str, Any]) -> tuple[float, float, int, int]:
                bx, by, bw, bh = item["bbox"]
                ix = bx + bw / 2.0
                iy = by + bh / 2.0
                theta = math.atan2(ix - cx_v, -(iy - cy_v)) % (2 * math.pi)
                dist = math.hypot(ix - cx_v, iy - cy_v)
                return (theta, dist, int(bx), int(by))

            sorted_chars.extend(sorted(group, key=_cw_sort_key))
        return sorted_chars

    heights = [c["bbox"][3] for c in characteristics if c["bbox"][3] > 0]
    median_h = statistics.median(heights) if heights else 24.0
    row_band = max(10, int(round(0.6 * median_h)))

    def _sort_key(item: dict[str, Any]) -> tuple[int, int, int, int, str]:
        vid = item.get("view_id")
        v_rank = view_rank_map.get(vid, len(views) + (int(vid) if isinstance(vid, int) else 999))
        bx, by, bw, bh = item["bbox"]
        cy = by + bh / 2.0
        row_bucket = int(cy // row_band)
        return (v_rank, row_bucket, int(bx), int(by), str(item.get("text", "")))

    return sorted(characteristics, key=_sort_key)


def _link_datums_to_features(
    gray: np.ndarray,
    datums: list[dict[str, Any]],
    gdt_items: list[dict[str, Any]],
    segments: Sequence[tuple[int, int, int, int]],
    all_text_boxes: Sequence[Sequence[float]],
) -> None:
    """Attach geometric datum feature targets to `datum_label` items and cross-link GD&T."""
    h, w = gray.shape[:2]

    # Collect circular features from view geometry for datum hole/boss targets
    edges = cv2.Canny(gray, 50, 150)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    circle_features: list[dict[str, Any]] = []
    for c in cnts:
        if len(c) < 12:
            continue
        area = cv2.contourArea(c)
        if area < 120:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if r < 10.0 or r > 0.35 * min(h, w):
            continue
        if area / (math.pi * r * r) > 0.65:
            bx = [int(cx - r), int(cy - r), int(2 * r), int(2 * r)]
            if not any(_point_to_rect_distance(cx, cy, tb)[0] < 4.0 and tb[2] * tb[3] < 4 * area for tb in all_text_boxes):
                circle_features.append({"feature_type": "circle", "center": [int(cx), int(cy)], "radius": round(r, 1), "bbox": bx})

    for datum in datums:
        dx, dy, dw, dh = datum["bbox"]
        dcx = dx + dw / 2.0
        dcy = dy + dh / 2.0
        datum_letter = str((datum.get("parsed") or {}).get("datum") or datum.get("text", "")).strip(" -|[]")

        # 1. Trace stem segments starting close to datum box
        stem_segs: list[tuple[int, int, int, int]] = []
        for seg in segments:
            d_seg, _ = _segment_to_rect_distance(seg, datum["bbox"])
            if d_seg <= max(14.0, 0.7 * max(dw, dh)):
                stem_segs.append(seg)

        best_feature: Optional[dict[str, Any]] = None
        best_score = float("inf")

        if stem_segs:
            for s in stem_segs:
                sx1, sy1, sx2, sy2 = s
                # Farther endpoint from datum center points toward the datum feature
                p1_d = math.hypot(sx1 - dcx, sy1 - dcy)
                p2_d = math.hypot(sx2 - dcx, sy2 - dcy)
                fx, fy = (sx2, sy2) if p2_d >= p1_d else (sx1, sy1)

                # Check circle features touched near far endpoint
                for cf in circle_features:
                    d_circ = abs(math.hypot(fx - cf["center"][0], fy - cf["center"][1]) - cf["radius"])
                    if d_circ <= 16.0 and d_circ < best_score:
                        best_score = d_circ
                        best_feature = {
                            "feature_type": "circle",
                            "bbox": cf["bbox"],
                            "point": [int(fx), int(fy)],
                            "method": "datum_stem",
                        }

                # Check other line segments (part surface/edge) touching far endpoint at non-trivial angle
                ang_stem = math.degrees(math.atan2(sy2 - sy1, sx2 - sx1)) % 180.0
                for other in segments:
                    if other == s:
                        continue
                    # Do not match segments inside/overlapping the datum box itself
                    if _segment_to_rect_distance(other, datum["bbox"])[0] < 8.0:
                        continue
                    d_pt, hit = _point_to_segment_distance(fx, fy, *other)
                    ang_other = math.degrees(math.atan2(other[3] - other[1], other[2] - other[0])) % 180.0
                    d_ang = min(abs(ang_stem - ang_other), 180.0 - abs(ang_stem - ang_other))
                    if d_pt <= 18.0 and d_ang >= 15.0 and d_pt < best_score:
                        ox1, oy1, ox2, oy2 = other
                        ob = [min(ox1, ox2), min(oy1, oy2), max(4, abs(ox2 - ox1)), max(4, abs(oy2 - oy1))]
                        best_score = d_pt
                        best_feature = {
                            "feature_type": "edge",
                            "bbox": ob,
                            "point": [int(round(hit[0])), int(round(hit[1]))],
                            "method": "datum_stem",
                        }

                if best_feature is None:
                    # Endpoint itself terminates onto geometry/surface
                    best_feature = {
                        "feature_type": "surface_point",
                        "bbox": [int(fx) - 4, int(fy) - 4, 8, 8],
                        "point": [int(fx), int(fy)],
                        "method": "datum_stem",
                    }

        # 2. Nearest feature fallback if no stem segment traced
        if best_feature is None:
            max_search = 0.22 * max(h, w)
            for cf in circle_features:
                d = abs(math.hypot(dcx - cf["center"][0], dcy - cf["center"][1]) - cf["radius"])
                if d <= max_search and d < best_score:
                    best_score = d
                    best_feature = {
                        "feature_type": "circle",
                        "bbox": cf["bbox"],
                        "point": cf["center"],
                        "method": "nearest_feature",
                    }
            for other in segments:
                if _segment_to_rect_distance(other, datum["bbox"])[0] < 3.0:
                    continue
                d_pt, hit = _point_to_segment_distance(dcx, dcy, *other)
                if d_pt <= max_search and d_pt < best_score:
                    ox1, oy1, ox2, oy2 = other
                    ob = [min(ox1, ox2), min(oy1, oy2), max(4, abs(ox2 - ox1)), max(4, abs(oy2 - oy1))]
                    best_score = d_pt
                    best_feature = {
                        "feature_type": "edge",
                        "bbox": ob,
                        "point": [int(round(hit[0])), int(round(hit[1]))],
                        "method": "nearest_feature",
                    }

        if best_feature is None:
            best_feature = {
                "feature_type": "unknown",
                "bbox": None,
                "point": None,
                "method": "unlinked",
            }
        datum["linked_feature"] = best_feature
        datum["association_method"] = best_feature["method"]

        # Cross-link GD&T frames referencing this datum letter
        linked_gdt_ids: list[str] = []
        if datum_letter:
            for gdt in gdt_items:
                datums_ref = [str(d).upper() for d in ((gdt.get("parsed") or {}).get("datums") or [])]
                if datum_letter.upper() in datums_ref:
                    linked_gdt_ids.append(gdt["id"])
                    gdt.setdefault("parsed", {}).setdefault("linked_datum_ids", [])
                    if datum["id"] not in gdt["parsed"]["linked_datum_ids"]:
                        gdt["parsed"]["linked_datum_ids"].append(datum["id"])
        datum.setdefault("parsed", {})["linked_gdt_ids"] = linked_gdt_ids


def associate_characteristics(
    gray: np.ndarray,
    detected_items: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    *,
    completeness: dict[str, Any] | None = None,
    numbering_order: str = "reading",
    unballooned_dimensions: str = "suggest",
    ignore_existing_balloons: bool = False,
    vector_segments: Sequence[Sequence[int]] | None = None,
    page_kind: str = "RASTER",
    project_id: str = "default",
    budget: Any = None,
) -> dict[str, Any]:
    """Associate balloons, assign stable characteristic numbers, and link datums.

    Returns:
        Dict with keys:
        - `characteristics`: ordered inspectable characteristics with `balloon_number`
        - `reference_items`: non-inspected REFERENCE dimensions (`is_reference=True`)
        - `balloons`: detected balloon items with `linked_to_id` & `association_method`
        - `datum_links`: `datum_label` items with `linked_feature` & GD&T links
        - `notes`: `note` items
        - `has_existing_balloons`: whether existing/pre-numbered balloons were kept
        - `all_items`: combined copy of all items with updated association fields
    """
    if gray is None or gray.size == 0:
        raise ValueError("gray image is empty")
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    sheet_diag = math.hypot(h, w)

    layout = layout or {}
    items = [copy.deepcopy(dict(it)) for it in detected_items]

    balloons: list[dict[str, Any]] = []
    datums: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    reference_items: list[dict[str, Any]] = []
    inspectable: list[dict[str, Any]] = []
    ignored_other: list[dict[str, Any]] = []

    for it in items:
        cls = it.get("cls", "")
        if it.get("in_ignored_view"):
            ignored_other.append(it)
            continue
        if cls == "balloon":
            balloons.append(it)
        elif cls == "datum_label":
            datums.append(it)
        elif cls == "note":
            notes.append(it)
        elif cls in INSPECTABLE_CLASSES:
            parsed = it.get("parsed") or {}
            if parsed.get("is_reference") or parsed.get("kind") == "REFERENCE":
                it["balloon_number"] = None
                it["balloon_source"] = None
                reference_items.append(it)
            else:
                inspectable.append(it)
        else:
            ignored_other.append(it)

    # Pre-association stacked limit-pair merge: combine directly stacked top/bottom limit halves
    # (e.g. Ø54.98 / Ø54.96, 21.25 / 20.75, Ø59.2 / Ø58.8) BEFORE linking balloons so an orphaned
    # bottom half never steals an adjacent GD&T or reference balloon (e.g. 13, 20B, 15).
    if len(inspectable) >= 2:
        _pre_lim_re = re.compile(r"^\s*(SØ|SR|CR|□|⌒|[Ø⌀ø∅RC]?)\s*(\d+(?:[.,]\d+)?)\s*([°]?)\s*$", re.I)
        _merged_drop_ids: set[str] = set()
        _sorted_insp = sorted(inspectable, key=lambda it: (float(it["bbox"][1]), float(it["bbox"][0])))
        for i_t, top_it in enumerate(_sorted_insp):
            tid_t = str(top_it.get("id") or "")
            if tid_t in _merged_drop_ids:
                continue
            if top_it.get("cls") not in ("linear_dim", "diameter_dim", "radius_dim", "chamfer_dim", "angular_dim"):
                continue
            mt = _pre_lim_re.match(str(top_it.get("text") or ""))
            if not mt:
                continue
            t_pre, t_num_s, t_suf = mt.group(1), mt.group(2), mt.group(3)
            t_val = float(t_num_s.replace(",", "."))
            tx, ty, tw, th = [float(v) for v in top_it["bbox"][:4]]
            for bot_it in _sorted_insp[i_t + 1 :]:
                tid_b = str(bot_it.get("id") or "")
                if tid_b in _merged_drop_ids:
                    continue
                if bot_it.get("cls") != top_it.get("cls"):
                    continue
                bx_m, by_m, bw_m, bh_m = [float(v) for v in bot_it["bbox"][:4]]
                if by_m - (ty + th) > max(10.0, 0.45 * max(th, bh_m)):
                    break
                if by_m < ty + 0.35 * th:
                    continue
                ov_xm = max(0.0, min(tx + tw, bx_m + bw_m) - max(tx, bx_m))
                if ov_xm < 0.55 * min(tw, bw_m):
                    continue
                mb = _pre_lim_re.match(str(bot_it.get("text") or ""))
                if not mb:
                    continue
                b_pre, b_num_s, b_suf = mb.group(1), mb.group(2), mb.group(3)
                # Never merge a radius ('R') with a plain linear dimension (e.g. '0.46' + 'R0.5')
                _t_pu, _b_pu = t_pre.upper(), b_pre.upper()
                if _t_pu != _b_pu and not ({_t_pu, _b_pu} <= {"", "Ø", "⌀", "∅"}):
                    continue
                if t_suf != b_suf:
                    continue
                b_val = float(b_num_s.replace(",", "."))
                hi_v, lo_v = max(t_val, b_val), min(t_val, b_val)
                if hi_v <= lo_v or lo_v <= 0:
                    continue
                rel_diff = (hi_v - lo_v) / max(hi_v, 1e-6)
                if rel_diff > (0.72 if t_pre.upper() == "R" else 0.30):
                    continue
                # Merge bottom half into top half cleanly
                use_pre = "Ø" if (t_pre or b_pre) in ("Ø", "⌀", "ø", "∅") else (t_pre or b_pre)
                lo_s = b_num_s if b_val <= t_val else t_num_s
                hi_s = t_num_s if b_val <= t_val else b_num_s
                merged_txt = f"{use_pre}{lo_s}-{hi_s}{t_suf}"
                mx0, my0 = int(min(tx, bx_m)), int(min(ty, by_m))
                mx1, my1 = int(max(tx + tw, bx_m + bw_m)), int(max(ty + th, by_m + bh_m))
                top_it["text"] = merged_txt
                top_it["bbox"] = [mx0, my0, max(1, mx1 - mx0), max(1, my1 - my0)]
                mp = dict(top_it.get("parsed") or {})
                mp["lower_limit"] = lo_v
                mp["upper_limit"] = hi_v
                mp["nominal"] = round((lo_v + hi_v) / 2.0, 4)
                mp["tolerance_type"] = "limits"
                mp["raw_text"] = merged_txt
                top_it["parsed"] = mp
                _merged_drop_ids.add(tid_b)
                break
        if _merged_drop_ids:
            inspectable = [it for it in inspectable if str(it.get("id") or "") not in _merged_drop_ids]
            items[:] = [it for it in items if str(it.get("id") or "") not in _merged_drop_ids]

    # Extract layout exclusions + per-view bounds + text interior mask for leader tracing
    tb_bbox = (layout.get("title_block") or {}).get("bbox")
    rev = layout.get("revision_table")
    rev_bbox = rev.get("bbox") if isinstance(rev, dict) else None
    notes_bbox = (layout.get("notes_area") or {}).get("bbox")
    legend_bbox = (layout.get("legend") or {}).get("bbox") if isinstance(layout.get("legend"), dict) else None
    part_bbox = (layout.get("part_table") or {}).get("bbox") if isinstance(layout.get("part_table"), dict) else None
    inner_tb_bbox = (layout.get("inner_title_block") or {}).get("bbox") if isinstance(layout.get("inner_title_block"), dict) else None
    inner_rev_bbox = (layout.get("inner_revision") or {}).get("bbox") if isinstance(layout.get("inner_revision"), dict) else None
    inner_legend_bbox = (layout.get("inner_legend") or {}).get("bbox") if isinstance(layout.get("inner_legend"), dict) else None
    inner_notes_obj = layout.get("inner_notes")
    inner_notes_bbox = (
        inner_notes_obj.get("bbox")
        if isinstance(inner_notes_obj, dict)
        and (
            inner_notes_obj.get("numbered_notes")
            or any(len(str(c.get("text") or "").strip()) >= 2 for c in (inner_notes_obj.get("cjk_notes") or []))
        )
        else None
    )
    excluded_boxes = [
        b
        for b in (
            tb_bbox,
            rev_bbox,
            notes_bbox,
            legend_bbox,
            part_bbox,
            inner_tb_bbox,
            inner_rev_bbox,
            inner_legend_bbox,
            inner_notes_bbox,
        )
        if isinstance(b, (list, tuple)) and len(b) >= 4
    ]
    hard_cross_exclusions = [
        b
        for b in (tb_bbox, rev_bbox, legend_bbox, part_bbox, inner_tb_bbox, inner_rev_bbox, inner_legend_bbox)
        if isinstance(b, (list, tuple)) and len(b) >= 4
    ]
    view_bboxes_by_id: dict[Any, list[int]] = {}
    view_diag_map: dict[Any, float] = {}
    for v in layout.get("views") or []:
        vid = v.get("id")
        vb = v.get("bbox")
        if vid is not None and isinstance(vb, (list, tuple)) and len(vb) >= 4:
            vb_i = [int(x) for x in vb[:4]]
            view_bboxes_by_id[vid] = vb_i
            view_diag_map[vid] = max(1.0, math.hypot(vb_i[2], vb_i[3]))
    text_boxes = [it["bbox"] for it in items if len(it.get("bbox", [])) >= 4]
    segments = _extract_leader_segments(gray, text_boxes, excluded_boxes)
    if vector_segments:
        vec_tups = [
            (int(s[0]), int(s[1]), int(s[2]), int(s[3]))
            for s in vector_segments
            if isinstance(s, (list, tuple)) and len(s) >= 4
        ]
        # Vector PDF geometry segments take priority over raster Hough lines
        segments = vec_tups + segments

    # Sort inspectable deterministically first (view -> top-to-bottom -> left-to-right or clockwise)
    inspectable = _sort_characteristics_stably(inspectable, layout, order=numbering_order)

    ignored_existing_balloons: list[dict[str, Any]] = []
    if ignore_existing_balloons:
        # Discard existing printed drawing balloon numbers so every detected item receives a fresh sequential balloon
        ignored_existing_balloons = list(balloons)
        balloons = []
        for grp in (inspectable, reference_items, notes, datums):
            for it in grp:
                old_bn = it.get("balloon_number")
                if old_bn is not None and not it.get("drawing_balloon_ref"):
                    it["drawing_balloon_ref"] = old_bn
                it["balloon_number"] = None
                it["balloon_numbers"] = []
                it["balloon_source"] = None
                it["association_method"] = None
                it.pop("_note_pill_linked", None)
                it.pop("balloon_bbox", None)

    has_pre_numbered = (not ignore_existing_balloons) and any(it.get("balloon_number") is not None for it in inspectable)
    has_existing = bool(balloons) or has_pre_numbered

    if balloons:
        linked_target_ids: set[str] = set()
        prelinked_balloon_ids: set[str] = set()

        # Step 1a-pre: Honor inspectable items already explicitly paired to a printed balloon in detect.py
        # (e.g. consolidated multi-line hole/PCD specification blocks pointed to by a single balloon)
        for it in inspectable:
            it_bn = it.get("balloon_number")
            if it_bn is None or it.get("balloon_source") not in ("existing", None):
                continue
            linked_target_ids.add(it["id"])
            for b in balloons:
                if str(b["id"]) in prelinked_balloon_ids:
                    continue
                b_num = b.get("balloon_number") if b.get("balloon_number") is not None else (b.get("parsed") or {}).get("balloon_number")
                if b_num is not None and str(b_num) == str(it_bn):
                    bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
                    bcx, bcy = bx + bw / 2.0, by + bh / 2.0
                    _, pt_t = _point_to_rect_distance(bcx, bcy, it["bbox"])
                    _attach_balloon_to_target(
                        b,
                        it,
                        "leader_line",
                        [[int(round(bcx)), int(round(bcy))], [int(round(pt_t[0])), int(round(pt_t[1]))]],
                    )
                    prelinked_balloon_ids.add(str(b["id"]))
                    break

        # Step 1a: Link exact-number and row-aligned note pills FIRST so adjacent/orphan pills never hijack another note
        # Step 1b: Allow remaining unviewed pills strictly inside notes_bbox to claim nearby unlinked notes
        inner_notes_bbox = (layout.get("inner_notes") or {}).get("bbox")
        note_pass_candidates: list[dict[str, Any]] = []
        note_claimed_balloon_ids: set[str] = set(prelinked_balloon_ids)

        def _try_match_note_pill(b: dict[str, Any], allow_zone_fallback: bool) -> Optional[dict[str, Any]]:
            bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            b_num = b.get("balloon_number")
            if b_num is None:
                b_num = (b.get("parsed") or {}).get("balloon_number")
            in_notes_zone = bool(
                notes_bbox and len(notes_bbox) >= 4
                and (notes_bbox[0] - 25.0) <= bcx <= (notes_bbox[0] + notes_bbox[2] + 45.0)
                and (notes_bbox[1] - 25.0) <= bcy <= (notes_bbox[1] + notes_bbox[3] + 25.0)
            ) or bool(
                inner_notes_bbox and len(inner_notes_bbox) >= 4
                and (inner_notes_bbox[0] - 25.0) <= bcx <= (inner_notes_bbox[0] + inner_notes_bbox[2] + 45.0)
                and (inner_notes_bbox[1] - 25.0) <= bcy <= (inner_notes_bbox[1] + inner_notes_bbox[3] + 25.0)
            )
            matched_note: Optional[dict[str, Any]] = None
            best_note_d = float("inf")
            for nt in notes:
                nx, ny, nw, nh = [float(v) for v in nt["bbox"][:4]]
                d_nt, _ = _point_to_rect_distance(bcx, bcy, nt["bbox"])
                nt_num = nt.get("balloon_number") if nt.get("balloon_number") is not None else (nt.get("parsed") or {}).get("note_number")
                same_num = nt_num is not None and b_num is not None and str(nt_num) == str(b_num)
                if nt.get("_note_pill_linked"):
                    continue
                nt_in_zone = bool(
                    notes_bbox and len(notes_bbox) >= 4
                    and (notes_bbox[0] - 40.0) <= (nx + nw / 2.0) <= (notes_bbox[0] + notes_bbox[2] + 40.0)
                    and (notes_bbox[1] - 25.0) <= (ny + nh / 2.0) <= (notes_bbox[1] + notes_bbox[3] + 25.0)
                )
                if not same_num and not in_notes_zone and not nt_in_zone and (nt.get("parsed") or {}).get("note_number") is None:
                    continue
                # Prefer matching the note whose FIRST line aligns vertically with the pill center
                first_line_cy = ny + min(nh / 2.0, max(9.0, 0.55 * bh))
                row_right = (-14.0 <= (nx - (bx + bw)) <= max(240.0, 3.6 * bw)) and (abs(first_line_cy - bcy) <= max(20.0, 0.90 * bh))
                # Keep bilingual/side-by-side note balloons matched to their own column (never jump 500px across)
                if (same_num and d_nt <= max(160.0, 3.2 * bw)) or row_right:
                    score_nt = (0.0 if same_num else 25.0) + d_nt + abs(first_line_cy - bcy) * 2.0
                    if score_nt < best_note_d:
                        best_note_d = score_nt
                        matched_note = nt
            if matched_note is None and allow_zone_fallback and in_notes_zone and b.get("view_id") is None:
                for nt in notes:
                    if nt.get("_note_pill_linked"):
                        continue
                    nx_z, ny_z, _, nh_z = [float(v) for v in nt["bbox"][:4]]
                    first_cy_z = ny_z + min(nh_z / 2.0, max(9.0, 0.55 * bh))
                    # Never shift a note pill vertically onto a different note paragraph or into the title block
                    if abs(first_cy_z - bcy) > max(36.0, 1.6 * bh):
                        continue
                    d_nt, _ = _point_to_rect_distance(bcx, bcy, nt["bbox"])
                    if d_nt <= max(240.0, 0.08 * gray.shape[1]) and d_nt < best_note_d:
                        best_note_d = d_nt
                        matched_note = nt
            return matched_note

        for b in balloons:
            if str(b["id"]) in prelinked_balloon_ids:
                continue
            mn = _try_match_note_pill(b, allow_zone_fallback=False)
            if mn is not None:
                b_num = b.get("balloon_number") if b.get("balloon_number") is not None else (b.get("parsed") or {}).get("balloon_number")
                bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
                bcx, bcy = bx + bw / 2.0, by + bh / 2.0
                mn["balloon_number"] = b_num
                mn["balloon_numbers"] = [b_num] if b_num is not None else []
                mn["_note_pill_linked"] = True
                _, pt_nt = _point_to_rect_distance(bcx, bcy, mn["bbox"])
                _attach_balloon_to_target(b, mn, "leader_line", [[int(round(bcx)), int(round(bcy))], [int(round(pt_nt[0])), int(round(pt_nt[1]))]])
                b["linked_to_cls"] = "note"
                note_claimed_balloon_ids.add(str(b["id"]))
            else:
                note_pass_candidates.append(b)

        remaining_balloons: list[dict[str, Any]] = []
        for b in note_pass_candidates:
            bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            b_num = b.get("balloon_number") if b.get("balloon_number") is not None else (b.get("parsed") or {}).get("balloon_number")
            matched_note = _try_match_note_pill(b, allow_zone_fallback=True)
            if matched_note is not None:
                if not matched_note.get("_note_pill_linked"):
                    matched_note["balloon_number"] = b_num
                    matched_note["balloon_numbers"] = [b_num] if b_num is not None else []
                    matched_note["_note_pill_linked"] = True
                _, pt_nt = _point_to_rect_distance(bcx, bcy, matched_note["bbox"])
                _attach_balloon_to_target(
                    b,
                    matched_note,
                    "leader_line",
                    [[int(round(bcx)), int(round(bcy))], [int(round(pt_nt[0])), int(round(pt_nt[1]))]],
                )
                b["linked_to_cls"] = "note"
            elif (
                b.get("view_id") is None
                and (
                    (notes_bbox and len(notes_bbox) >= 4 and notes_bbox[0] <= bcx <= notes_bbox[0] + notes_bbox[2] + 25.0 and notes_bbox[1] - 15.0 <= bcy <= notes_bbox[1] + notes_bbox[3] + 15.0)
                    or (inner_notes_bbox and len(inner_notes_bbox) >= 4 and inner_notes_bbox[0] - 25.0 <= bcx <= inner_notes_bbox[0] + inner_notes_bbox[2] + 25.0 and inner_notes_bbox[1] - 15.0 <= bcy <= inner_notes_bbox[1] + inner_notes_bbox[3] + 15.0)
                )
                and not any(
                    it.get("id") not in linked_target_ids
                    and abs((it["bbox"][1] + it["bbox"][3] / 2.0) - bcy) <= max(18.0, 0.85 * bh)
                    and -10.0 <= max(it["bbox"][0] - (bx + bw), bx - (it["bbox"][0] + it["bbox"][2])) <= max(45.0, 1.0 * bw)
                    for it in inspectable
                )
            ):
                # Never fall back to pairing a note-zone pill with a datum or title-block item
                b["linked_to_cls"] = "note"
            else:
                remaining_balloons.append(b)

        # Promote any reference_item that has an inspection balloon pointing directly at it on the same row
        # (either within direct stub distance OR connected via continuous horizontal leader ink)
        for b in remaining_balloons:
            bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            b_exit_ref = _detect_balloon_exit_side(b, gray, segments)
            for ref_it in list(reference_items):
                rx, ry, rw, rh = [float(v) for v in ref_it["bbox"][:4]]
                rcx, rcy = rx + rw / 2.0, ry + rh / 2.0
                if abs(rcy - bcy) > max(18.0, 0.85 * bh):
                    continue
                # Respect balloon exit side: never jump backwards across a balloon pointing the opposite way
                if b_exit_ref in ("R", "right") and rcx < bcx - 4.0:
                    continue
                if b_exit_ref in ("L", "left") and rcx > bcx + 4.0:
                    continue
                # Never promote a reference_item when another balloon sits between b and ref_it or overlaps ref_it
                span_x0 = min(bx + bw, rx + rw) if max(rx - (bx + bw), bx - (rx + rw)) > 0 else min(bx, rx)
                span_x1 = max(bx, rx) if max(rx - (bx + bw), bx - (rx + rw)) > 0 else max(bx + bw, rx + rw)
                blocked_by_balloon = any(
                    ob is not b
                    and (span_x0 - 4.0) <= (ob["bbox"][0] + ob["bbox"][2] / 2.0) <= (span_x1 + 4.0)
                    and abs((ob["bbox"][1] + ob["bbox"][3] / 2.0) - bcy) <= max(28.0, 1.8 * bh)
                    for ob in remaining_balloons
                )
                if blocked_by_balloon:
                    continue
                gap_lr = max(rx - (bx + bw), bx - (rx + rw))
                # Guard against promoting tall vertical parenthesized reference dims (e.g. "(Ø22 -0.09/-0.15)")
                # without direct tight contact or continuous horizontal leader ink
                is_tall_vert_ref = rh > max(2.2 * bh, 1.4 * rw)
                direct_ok = (-10.0 <= gap_lr <= (14.0 if is_tall_vert_ref else max(160.0, 4.2 * bw)))
                ink_ok = False
                if not direct_ok and gap_lr <= min(560.0, 0.25 * w) and (gap_lr > 14.0 if is_tall_vert_ref else gap_lr > max(160.0, 4.2 * bw)):
                    cx0_r = max(0, int(bx + bw if rx >= bx else rx + rw))
                    cx1_r = min(w, int(rx if rx >= bx else bx))
                    cy0_r = max(0, int(min(bcy, rcy) - max(6.0, 0.35 * bh)))
                    cy1_r = min(h, int(max(bcy, rcy) + max(6.0, 0.35 * bh)))
                    if cx1_r > cx0_r + 4 and cy1_r > cy0_r:
                        cov_r = float(np.mean(np.any(gray[cy0_r:cy1_r, cx0_r:cx1_r] < 185, axis=0)))
                        ink_ok = cov_r >= (0.72 if is_tall_vert_ref else 0.50)
                if direct_ok or ink_ok:
                    same_side_insp = any(
                        abs((it["bbox"][1] + it["bbox"][3] / 2.0) - bcy) <= max(18.0, 0.80 * bh)
                        and ((it["bbox"][0] >= bx) == (rx >= bx))
                        and -10.0 <= max(it["bbox"][0] - (bx + bw), bx - (it["bbox"][0] + it["bbox"][2])) <= max(gap_lr + 10.0, 140.0)
                        for it in inspectable
                    )
                    if not same_side_insp:
                        reference_items.remove(ref_it)
                        ref_it.setdefault("parsed", {})["is_reference"] = False
                        if ref_it["parsed"].get("kind") == "REFERENCE":
                            ref_it["parsed"]["kind"] = "LINEAR"
                        inspectable.append(ref_it)

        all_targets: list[dict[str, Any]] = inspectable + datums
        # Balloons sitting in margin gutters outside their nearest view's bbox (or in balloon-only pseudo-views)
        # must not be artificially trapped to one view when their leader points into an adjacent view!
        views_with_targets = {t.get("view_id") for t in all_targets if t.get("view_id") is not None}
        for b in remaining_balloons:
            bvid = b.get("view_id")
            if bvid is None:
                continue
            if bvid not in views_with_targets:
                b["view_id"] = None
            elif bvid in view_bboxes_by_id:
                bx_m, by_m, bw_m, bh_m = [float(v) for v in b["bbox"][:4]]
                d_out_m = _point_to_rect_distance(bx_m + bw_m / 2.0, by_m + bh_m / 2.0, view_bboxes_by_id[bvid])[0]
                if d_out_m > 12.0:
                    b["view_id"] = None
        target_dim_segs = _build_target_dimension_segments(all_targets, segments)

        # Step 2a-vector (VECTOR PDFs only): build exact Shapely STRtree + NetworkX leader graph
        # over raw PDF line segments and solve globally optimal 1-to-1 matching via SciPy Hungarian
        # algorithm. Any unmatched balloon falls through seamlessly to Step 2a / 2a-long / 2b / 3.
        if (
            str(page_kind or "RASTER").upper() == "VECTOR"
            and vector_segments
            and remaining_balloons
            and inspectable
        ):
            try:
                from inspection.vector_graph import VectorLeaderGraph, solve_global_balloon_assignment

                _vgraph = VectorLeaderGraph(vector_segments, w, h)
                if _vgraph.ready:
                    _unlinked_insp = [t for t in inspectable if t.get("id") not in linked_target_ids]
                    _pair_costs: list[tuple[int, int, float]] = []
                    _pair_polys: dict[tuple[int, int], list[list[int]]] = {}
                    for _bi, _b in enumerate(remaining_balloons):
                        if _b.get("linked_to_id"):
                            continue
                        _hits = _vgraph.trace_targets(
                            _b["bbox"],
                            _unlinked_insp,
                            all_balloons=remaining_balloons,
                            excluded_regions=hard_cross_exclusions,
                            max_path_len=min(980.0, 0.36 * sheet_diag),
                            max_hops=4,
                            end_touch_pad=18.0,
                        )
                        for _ti, _sc, _poly in _hits[:4]:
                            _t_cand = _unlinked_insp[_ti]
                            if view_bboxes_by_id and not _same_view_allowed(_b, _t_cand, view_bboxes_by_id, view_diag_map):
                                continue
                            _pair_costs.append((_bi, _ti, float(_sc)))
                            _pair_polys[(_bi, _ti)] = _poly
                    _assigned = solve_global_balloon_assignment(
                        len(remaining_balloons),
                        len(_unlinked_insp),
                        _pair_costs,
                        unmatched_cost=820.0,
                    )
                    if _assigned:
                        _matched_b_idxs = set(_assigned.keys())
                        for _bi, _ti in _assigned.items():
                            _b_m = remaining_balloons[_bi]
                            _t_m = _unlinked_insp[_ti]
                            if _t_m.get("id") in linked_target_ids:
                                continue
                            _attach_balloon_to_target(
                                _b_m,
                                _t_m,
                                "leader_line",
                                _pair_polys.get((_bi, _ti)),
                            )
                            linked_target_ids.add(_t_m["id"])
                        remaining_balloons = [
                            _b for _bi, _b in enumerate(remaining_balloons) if _bi not in _matched_b_idxs
                        ]
            except Exception as _vg_exc:
                logger.debug("Vector leader graph skipped/fallback: %s", _vg_exc)

        # Step 2a: Lock tight row-aligned adjacent balloons (<= 45px) first so distant leaders cannot steal them
        step2b_balloons: list[dict[str, Any]] = []
        for b in remaining_balloons:
            tight_t = _row_aligned_target(
                b,
                inspectable,
                view_bboxes_by_id,
                view_diag_map,
                linked_target_ids=linked_target_ids,
                max_gap_override=45.0,
            )
            if tight_t is None:
                tight_t = _row_aligned_target(
                    b,
                    datums,
                    view_bboxes_by_id,
                    view_diag_map,
                    linked_target_ids=linked_target_ids,
                    max_gap_override=45.0,
                )
            if tight_t is not None:
                bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
                _, target_pt = _point_to_rect_distance(bx + bw / 2.0, by + bh / 2.0, tight_t["bbox"])
                _attach_balloon_to_target(
                    b,
                    tight_t,
                    "row_alignment",
                    [[int(round(bx + bw / 2.0)), int(round(by + bh / 2.0))], [int(round(target_pt[0])), int(round(target_pt[1]))]],
                )
                linked_target_ids.add(tight_t["id"])
            else:
                step2b_balloons.append(b)

        # Step 2a-long: Lock row-aligned targets connected by a straight horizontal leader line (up to 650px)
        # BEFORE general leader tracing / nearest fallback, so adjacent balloons pointing at notes/ref dims
        # (e.g. 1->AREA A, 7->2X(1.5), 15->2X(20.0)) never steal another balloon's same-row dimension (2A, 8, 17).
        step2b_after_long: list[dict[str, Any]] = []
        for b in step2b_balloons:
            bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            best_lt: Optional[dict[str, Any]] = None
            best_lt_gap = float("inf")
            for cand_t in inspectable:
                if cand_t.get("id") in linked_target_ids:
                    continue
                tx, ty, tw, th = [float(v) for v in cand_t["bbox"][:4]]
                # Match same visual row (center within 14px, OR balloon center inside tall stacked limit bbox)
                same_row_lt = (
                    abs((ty + th / 2.0) - bcy) <= max(14.0, 0.72 * bh)
                    or ((ty - 4.0) <= bcy <= (ty + th + 4.0))
                )
                if not same_row_lt:
                    continue
                gap_lt = max(tx - (bx + bw), bx - (tx + tw))
                if not (45.0 < gap_lt <= min(680.0, 0.28 * w)):
                    continue
                # Never jump over another balloon between b and cand_t
                sx0 = min(bx + bw, tx + tw)
                sx1 = max(bx, tx)
                if any(
                    ob is not b
                    and (sx0 - 4.0) <= (ob["bbox"][0] + ob["bbox"][2] / 2.0) <= (sx1 + 4.0)
                    and abs((ob["bbox"][1] + ob["bbox"][3] / 2.0) - bcy) <= max(18.0, 0.90 * bh)
                    for ob in remaining_balloons
                ):
                    continue
                # Verify continuous horizontal leader ink bridging b to cand_t
                cx0_l = max(0, int(bx + bw if tx >= bx else tx + tw))
                cx1_l = min(w, int(tx if tx >= bx else bx))
                cy0_l = max(0, int(bcy - max(5.0, 0.30 * bh)))
                cy1_l = min(h, int(bcy + max(5.0, 0.30 * bh)))
                if cx1_l <= cx0_l + 6 or cy1_l <= cy0_l:
                    continue
                strip_l = gray[cy0_l:cy1_l, cx0_l:cx1_l]
                bg_thr_l = min(220, int(np.percentile(strip_l, 90)) - 25)
                cov_l = float(np.mean(np.any(strip_l < max(185, bg_thr_l), axis=0)))
                if cov_l >= 0.55 and gap_lt < best_lt_gap:
                    best_lt_gap = gap_lt
                    best_lt = cand_t
            if best_lt is not None:
                _, target_pt = _point_to_rect_distance(bcx, bcy, best_lt["bbox"])
                _attach_balloon_to_target(
                    b,
                    best_lt,
                    "row_alignment",
                    [[int(round(bcx)), int(round(bcy))], [int(round(target_pt[0])), int(round(target_pt[1]))]],
                )
                linked_target_ids.add(best_lt["id"])
            else:
                step2b_after_long.append(b)
        step2b_balloons = step2b_after_long

        # Step 2b: Trace leader lines for remaining balloons onto unlinked targets
        unmatched_balloons: list[dict[str, Any]] = []
        for b in step2b_balloons:
            row_target = _row_aligned_target(
                b,
                inspectable,
                view_bboxes_by_id,
                view_diag_map,
                linked_target_ids=linked_target_ids,
            )
            if row_target is None:
                row_target = _row_aligned_target(
                    b,
                    datums,
                    view_bboxes_by_id,
                    view_diag_map,
                    linked_target_ids=linked_target_ids,
                )
            if row_target is not None:
                bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
                _, target_pt = _point_to_rect_distance(
                    bx + bw / 2.0,
                    by + bh / 2.0,
                    row_target["bbox"],
                )
                _attach_balloon_to_target(
                    b,
                    row_target,
                    "row_alignment",
                    [
                        [int(round(bx + bw / 2.0)), int(round(by + bh / 2.0))],
                        [int(round(target_pt[0])), int(round(target_pt[1]))],
                    ],
                )
                linked_target_ids.add(row_target["id"])
                continue

            exit_side = _detect_balloon_exit_side(b, gray, segments)
            t_inline, poly_inline, sc_inline = _find_inline_stub_target(
                b,
                all_targets,
                remaining_balloons,
                gray,
                exit_side,
                linked_target_ids,
                view_bboxes_by_id=view_bboxes_by_id,
                view_diag_map=view_diag_map,
                excluded_regions=hard_cross_exclusions,
                sheet_diag=sheet_diag,
            )
            t_hough, poly_hough, sc_hough = _trace_leader_via_hough(
                b,
                all_targets,
                segments,
                target_dim_segs,
                exit_side,
                linked_target_ids,
                view_bboxes_by_id=view_bboxes_by_id,
                view_diag_map=view_diag_map,
                excluded_regions=hard_cross_exclusions,
                sheet_diag=sheet_diag,
            )

            target: Optional[dict[str, Any]] = None
            polyline: Optional[list[list[int]]] = None
            if t_inline is not None and (t_hough is None or sc_inline <= sc_hough + 12.0):
                target = t_inline
                polyline = poly_inline
            elif t_hough is not None:
                target = t_hough
                polyline = poly_hough

            if target is None:
                target = _trace_leader_via_contour_bridge(
                    b,
                    all_targets,
                    gray,
                    linked_target_ids,
                    view_bboxes_by_id=view_bboxes_by_id,
                    view_diag_map=view_diag_map,
                    excluded_regions=hard_cross_exclusions,
                    sheet_diag=sheet_diag,
                )
                if target is not None:
                    bx, by, bw, bh = b["bbox"]
                    _, pt_t = _point_to_rect_distance(bx + bw / 2.0, by + bh / 2.0, target["bbox"])
                    polyline = [[int(bx + bw / 2.0), int(by + bh / 2.0)], [int(pt_t[0]), int(pt_t[1])]]

            # Cross-view leader fallback for strictly unlinked targets when a balloon sits near a view boundary
            # pointing into an adjacent detail view (e.g. sub-balloon column pointing into Detail A)
            if target is None and b.get("view_id") is not None:
                unlinked_cross = [t for t in inspectable if t.get("id") not in linked_target_ids]
                b_unpinned = {**b, "view_id": None}
                tc_in, pc_in, sc_cin = _find_inline_stub_target(
                    b_unpinned,
                    unlinked_cross,
                    remaining_balloons,
                    gray,
                    exit_side,
                    linked_target_ids,
                    view_bboxes_by_id=None,
                    view_diag_map=None,
                    excluded_regions=hard_cross_exclusions,
                    sheet_diag=sheet_diag,
                )
                tc_hg, pc_hg, sc_chg = _trace_leader_via_hough(
                    b_unpinned,
                    unlinked_cross,
                    segments,
                    target_dim_segs,
                    exit_side,
                    linked_target_ids,
                    view_bboxes_by_id=None,
                    view_diag_map=None,
                    excluded_regions=hard_cross_exclusions,
                    sheet_diag=sheet_diag,
                )
                if tc_in is not None and (tc_hg is None or sc_cin <= sc_chg + 12.0):
                    target = tc_in
                    polyline = pc_in
                elif tc_hg is not None:
                    target = tc_hg
                    polyline = pc_hg
                else:
                    row_cross = _row_aligned_target(
                        b_unpinned,
                        unlinked_cross,
                        {},
                        {},
                        linked_target_ids=linked_target_ids,
                        max_gap_override=max(320.0, 4.5 * float(b["bbox"][2])),
                    )
                    if row_cross is not None:
                        bx_c, by_c, bw_c, bh_c = [float(v) for v in b["bbox"][:4]]
                        tcx_c = float(row_cross["bbox"][0]) + float(row_cross["bbox"][2]) / 2.0
                        bcx_c = bx_c + bw_c / 2.0
                        if (
                            (exit_side in ("R", "right") and tcx_c > bcx_c)
                            or (exit_side in ("L", "left") and tcx_c < bcx_c)
                            or exit_side not in ("L", "R", "left", "right")
                        ):
                            _, pt_tc = _point_to_rect_distance(bcx_c, by_c + bh_c / 2.0, row_cross["bbox"])
                            target = row_cross
                            polyline = [[int(round(bcx_c)), int(round(by_c + bh_c / 2.0))], [int(round(pt_tc[0])), int(round(pt_tc[1]))]]

            if target is not None and target.get("id") in linked_target_ids:
                if _rect_distance(b["bbox"], target["bbox"]) > 24.0:
                    target = None
                    polyline = None

            if target is not None:
                linked_target_ids.add(target["id"])
                _attach_balloon_to_target(b, target, "leader_line", polyline)
            else:
                unmatched_balloons.append(b)

        # Step 3: On raster sheets, try Gemini skeleton/graph candidate picker before nearest-neighbour fallback.
        # Vector sheets skip Gemini completely and rely on exact vector leader geometry.
        for b in unmatched_balloons:
            bx, by, bw, bh = b["bbox"]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0

            if str(page_kind or "RASTER").upper() != "VECTOR":
                try:
                    from inspection.ai_assist import resolve_balloon_target_with_gemini

                    cands_sorted = sorted(
                        [
                            it for it in inspectable
                            if it.get("id") not in linked_target_ids
                            and _rect_distance(b["bbox"], it["bbox"]) <= min(sheet_diag * 0.45, 520.0)
                        ],
                        key=lambda it: _rect_distance(b["bbox"], it["bbox"]),
                    )[:6]
                    vlm_pick = resolve_balloon_target_with_gemini(
                        gray,
                        b,
                        cands_sorted,
                        project_id=project_id,
                        budget=budget,
                    )
                    if vlm_pick and vlm_pick.get("target") is not None and vlm_pick["target"].get("id") not in linked_target_ids:
                        target = vlm_pick["target"]
                        _, pt_t = _point_to_rect_distance(bcx, bcy, target["bbox"])
                        polyline = [[int(bcx), int(bcy)], [int(pt_t[0]), int(pt_t[1])]]
                        linked_target_ids.add(target["id"])
                        _attach_balloon_to_target(b, target, "vlm_leader_pick", polyline)
                        target["ai_provenance"] = vlm_pick["provenance"]
                        b["ai_provenance"] = vlm_pick["provenance"]
                        continue
                except Exception as exc:
                    logger.debug("Gemini balloon picker skipped/fallback: %s", exc)

            # Build stacked limit-pair partner set: if target A (e.g. Ø54.98) is already linked, do not let
            # an unrelated row's balloon steal its unmerged stacked partner B (e.g. Ø54.96 directly beneath it).
            def _is_stacked_with_linked(cand: dict[str, Any]) -> bool:
                cx, cy, cw, ch = [float(v) for v in cand["bbox"][:4]]
                ct = str(cand.get("text") or "").strip()
                c_cls = cand.get("cls")
                for lk in inspectable:
                    if lk.get("id") not in linked_target_ids or lk.get("id") == cand.get("id"):
                        continue
                    if lk.get("cls") != c_cls:
                        continue
                    lx, ly, lw, lh = [float(v) for v in lk["bbox"][:4]]
                    ov_x = max(0.0, min(cx + cw, lx + lw) - max(cx, lx))
                    if ov_x < 0.55 * min(cw, lw):
                        continue
                    v_gap = max(cy - (ly + lh), ly - (cy + ch))
                    if v_gap > max(12.0, 0.65 * max(ch, lh)):
                        continue
                    # Both share same prefix (e.g. Ø/R/C) or are bare numbers of similar length
                    lt = str(lk.get("text") or "").strip()
                    if (ct[:1] == lt[:1] and ct[:1] in ("Ø", "ø", "R", "C")) or (ct[:1].isdigit() and lt[:1].isdigit()):
                        return True
                return False

            nearest_candidates = [it for it in inspectable if it.get("id") in linked_target_ids or not _is_stacked_with_linked(it)]
            target = _link_nearest_target(
                b,
                nearest_candidates,
                linked_target_ids,
                sheet_diag,
                view_bboxes_by_id=view_bboxes_by_id,
                view_diag_map=view_diag_map,
                excluded_regions=hard_cross_exclusions,
            )
            # Do not let a balloon with a horizontal leader on the target-facing side jump far vertically
            # in nearest-neighbor fallback to steal an unrelated row's dimension (e.g. 1->2A, 7->8, 15->17, 27->24, 28->26).
            if target is not None:
                tb_n = target["bbox"]
                tcx_n = float(tb_n[0]) + float(tb_n[2]) / 2.0
                tcy_n = float(tb_n[1]) + float(tb_n[3]) / 2.0
                if abs(tcy_n - bcy) > max(55.0, 2.5 * float(bh)):
                    b_exit_n = _detect_balloon_exit_side(b, gray, segments)
                    has_side_ink = False
                    if b_exit_n in ("L", "R", "left", "right"):
                        has_side_ink = True
                    else:
                        # Handle balloons with a revision circle on the opposite side (e.g. '[15] (D08)' pointing left)
                        cy0_s = max(0, int(round(bcy - 4)))
                        cy1_s = min(h, int(round(bcy + 5)))
                        if tcx_n < bcx:
                            sx0_s, sx1_s = max(0, int(round(bx - 36))), max(0, int(round(bx)))
                        else:
                            sx0_s, sx1_s = min(w, int(round(bx + bw))), min(w, int(round(bx + bw + 36)))
                        if sx1_s > sx0_s + 8 and cy1_s > cy0_s:
                            strip_s = gray[cy0_s:cy1_s, sx0_s:sx1_s]
                            bg_thr_s = min(220, int(np.percentile(strip_s, 90)) - 25)
                            has_side_ink = float(np.mean(strip_s < max(185, bg_thr_s))) >= 0.08
                    if has_side_ink:
                        target = None
            if target is None:
                # Allow shared nearest inspectable target only when directly touching (<= 24px)
                target = _link_nearest_target(
                    b,
                    inspectable,
                    set(),
                    24.0,
                    view_bboxes_by_id=view_bboxes_by_id,
                    view_diag_map=view_diag_map,
                    excluded_regions=hard_cross_exclusions,
                )
            if target is None:
                target = _link_nearest_target(
                    b,
                    datums,
                    linked_target_ids,
                    min(sheet_diag, 220.0),
                    view_bboxes_by_id=view_bboxes_by_id,
                    view_diag_map=view_diag_map,
                    excluded_regions=hard_cross_exclusions,
                )
            if target is not None:
                _, pt_t = _point_to_rect_distance(bcx, bcy, target["bbox"])
                polyline = [[int(bcx), int(bcy)], [int(pt_t[0]), int(pt_t[1])]]
                linked_target_ids.add(target["id"])
                _attach_balloon_to_target(b, target, "nearest", polyline)
            else:
                b["association_method"] = "unlinked"
    elif has_pre_numbered:
        # Preserve software-added balloon numbers when already attached to characteristics
        for it in inspectable:
            if it.get("balloon_number") is not None and not it.get("balloon_source"):
                it["balloon_source"] = "existing"
            if it.get("balloon_number") is not None and not it.get("balloon_numbers"):
                it["balloon_numbers"] = [it["balloon_number"]]
    else:
        # Drawing has NO balloons OR ignore_existing_balloons=True -> fresh deterministic sequential numbering across ALL items
        next_num = 1
        for it in inspectable:
            it["balloon_number"] = next_num
            it["balloon_numbers"] = [next_num]
            it["balloon_source"] = "auto"
            it["association_method"] = "fresh_numbered" if ignore_existing_balloons else "auto_numbered"
            it["include_in_report"] = True
            next_num += 1
        if not ignore_existing_balloons:
            # On non-ballooned sheets, notes keep their note_number without colliding with auto-numbered balloon IDs
            for nt in notes:
                nt["balloon_number"] = None
                nt["balloon_numbers"] = []
                nt["balloon_source"] = None
        if ignore_existing_balloons:
            reference_items_sorted = sorted(
                reference_items,
                key=lambda it: (float((it.get("bbox") or [0, 0, 0, 0])[1]), float((it.get("bbox") or [0, 0, 0, 0])[0])),
            )
            for ref_it in reference_items_sorted:
                ref_it["balloon_number"] = next_num
                ref_it["balloon_numbers"] = [next_num]
                ref_it["balloon_source"] = "auto"
                ref_it["association_method"] = "fresh_numbered"
                next_num += 1
            notes_sorted = sorted(
                notes,
                key=lambda it: (float((it.get("bbox") or [0, 0, 0, 0])[1]), float((it.get("bbox") or [0, 0, 0, 0])[0])),
            )
            for nt in notes_sorted:
                nt["balloon_number"] = next_num
                nt["balloon_numbers"] = [next_num]
                nt["balloon_source"] = "auto"
                nt["association_method"] = "fresh_numbered"
                nt.setdefault("parsed", {})["note_number"] = next_num
                next_num += 1

    # Mixed numbering & sequence gap check when the drawing has existing printed balloons
    missing_balloon_numbers: list[int] = []
    balloon_sequence_warnings: list[str] = []
    if has_existing:
        existing_int_nums: set[int] = set()
        for src_it in balloons + inspectable + datums + notes:
            bsrc = src_it.get("balloon_source")
            if src_it.get("cls") != "balloon" and bsrc not in ("existing", None):
                continue
            b_candidates = list(src_it.get("balloon_numbers") or [])
            if src_it.get("balloon_number") is not None:
                b_candidates.append(src_it["balloon_number"])
            if (src_it.get("parsed") or {}).get("balloon_number") is not None:
                b_candidates.append(src_it["parsed"]["balloon_number"])
            from inspection.drawing_patterns import format_balloon_id as _fmt_bid

            for bc in b_candidates:
                norm_bc = _fmt_bid(str(bc).strip())
                src_s = str(norm_bc) if norm_bc is not None else str(bc).strip()
                m_int = re.match(r"^(\d+)", src_s)
                if m_int:
                    val_i = int(m_int.group(1))
                    if 1 <= val_i <= 999:
                        existing_int_nums.add(val_i)

        max_existing = max(existing_int_nums) if existing_int_nums else 0
        # If fewer than max(2, 20%) inspectable dimensions actually matched printed balloons,
        # the sheet is unballooned (only had stray circles/note-triangles) -> auto-number 1..N.
        linked_insp_cnt = sum(1 for it in inspectable if it.get("balloon_number") is not None)
        if (not ignore_existing_balloons) and len(inspectable) >= 3 and linked_insp_cnt < max(2, int(0.20 * len(inspectable))):
            has_existing = False
            next_num = 1
            for it in inspectable:
                it["balloon_number"] = next_num
                it["balloon_numbers"] = [next_num]
                it["balloon_source"] = "auto"
                it["association_method"] = "auto_numbered"
                it["include_in_report"] = True
                it.pop("balloon_bbox", None)
                next_num += 1
            for nt in notes:
                nt["balloon_number"] = None
                nt["balloon_numbers"] = []
                nt["balloon_source"] = None
        elif len(existing_int_nums) >= 2:
            for seq_n in range(1, max_existing):
                if seq_n not in existing_int_nums:
                    missing_balloon_numbers.append(seq_n)
                    balloon_sequence_warnings.append(f"balloon {seq_n} missing?")

        # Never renumber existing balloons; handle unlinked characteristics according to policy
        if has_existing and unballooned_dimensions == "suggest":
            for it in inspectable:
                if it.get("balloon_number") is None:
                    it["balloon_number"] = None
                    it["balloon_numbers"] = []
                    it["balloon_source"] = "not_ballooned"
                    it["association_method"] = "not_ballooned"
                    it["include_in_report"] = False
                else:
                    it["include_in_report"] = True
        else:
            next_added = max_existing + 1
            for it in inspectable:
                if it.get("balloon_number") is None:
                    it["balloon_number"] = next_added
                    it["balloon_numbers"] = [next_added]
                    it["balloon_source"] = "added"
                    it["association_method"] = "added"
                    it["include_in_report"] = True
                    next_added += 1
                else:
                    it["include_in_report"] = True

    # Link datum labels to geometric datum features and GD&T references
    gdt_items = [it for it in inspectable if it.get("cls") == "gdt_frame"]
    _link_datums_to_features(gray, datums, gdt_items, segments, text_boxes)

    all_out = inspectable + reference_items + balloons + datums + notes + ignored_other
    res: dict[str, Any] = {
        "characteristics": inspectable,
        "reference_items": reference_items,
        "balloons": balloons,
        "datum_links": datums,
        "notes": notes,
        "has_existing_balloons": has_existing,
        "existing_balloons_ignored": bool(ignore_existing_balloons and ignored_existing_balloons),
        "missing_balloons": missing_balloon_numbers,
        "balloon_sequence_warnings": balloon_sequence_warnings,
        "all_items": all_out,
    }
    if completeness is not None:
        res["completeness"] = copy.deepcopy(completeness)
    return res


__all__ = [
    "INSPECTABLE_CLASSES",
    "associate_characteristics",
]
