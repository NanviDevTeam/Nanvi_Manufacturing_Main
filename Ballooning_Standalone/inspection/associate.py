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


def _balloon_sort_key(bnum: Any) -> tuple[int, int, str]:
    s = str(bnum or "").strip()
    m = re.match(r"^(\d+)(?:-(\d+))?$", s)
    if m:
        return (int(m.group(1)), int(m.group(2) or 0), s)
    return (999999, 0, s)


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

    target["balloon_numbers"] = existing_bnums
    target["balloon_number"] = existing_bnums[0] if existing_bnums else b_num
    target["balloon_source"] = "existing"
    target.setdefault("balloon_bbox", balloon["bbox"])
    target.setdefault("linked_to_id", balloon["id"])

    # Keep leader_line as primary method on shared callouts if at least one balloon traced via leader
    if target.get("association_method") != "leader_line" or method == "leader_line":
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
    *,
    allow_cross_view_with_leader: bool = False,
) -> bool:
    """Callout and pill must belong to the same view (or adjacent detail/parent when explicit leader traces across)."""
    if target.get("cls") == "note" or balloon.get("linked_to_cls") == "note":
        return True
    bv = balloon.get("view_id")
    tv = target.get("view_id")
    if bv is not None and tv is not None:
        if bv == tv:
            return True
        if allow_cross_view_with_leader:
            t_lbl = str(target.get("view_label") or "").lower()
            b_lbl = str(balloon.get("view_label") or "").lower()
            if "detail" in t_lbl or "detail" in b_lbl:
                return True
            if tv in view_bboxes_by_id:
                bx, by, bw, bh = balloon["bbox"][:4]
                if _point_to_rect_distance(bx + bw / 2.0, by + bh / 2.0, view_bboxes_by_id[tv])[0] <= 0.60 * view_diag_map.get(tv, 0.0):
                    return True
        return False
    if bv is None and tv is not None and tv in view_bboxes_by_id:
        bx, by, bw, bh = balloon["bbox"][:4]
        d_out = _point_to_rect_distance(bx + bw / 2.0, by + bh / 2.0, view_bboxes_by_id[tv])[0]
        return d_out <= 0.45 * view_diag_map[tv]
    if tv is None and bv is not None and bv in view_bboxes_by_id:
        tx, ty, tw, th = target["bbox"][:4]
        d_out = _point_to_rect_distance(tx + tw / 2.0, ty + th / 2.0, view_bboxes_by_id[bv])[0]
        return d_out <= 0.45 * view_diag_map[bv]
    return True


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
    d_tv = view_diag_map.get(tv) if tv is not None else None
    d_bv = view_diag_map.get(bv) if bv is not None else None
    if d_tv is not None and d_bv is not None and tv != bv:
        return max(48.0, view_frac * max(d_tv, d_bv), 0.35 * sheet_diag)
    if d_tv is not None:
        return max(48.0, view_frac * d_tv)
    if d_bv is not None:
        return max(48.0, view_frac * d_bv)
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
        if v_boxes and not _same_view_allowed(balloon, t, v_boxes, v_diags, allow_cross_view_with_leader=True):
            continue
        tx, ty, tw, th = [float(v) for v in t["bbox"][:4]]
        tcx = tx + tw / 2.0
        tcy = ty + th / 2.0
        max_rel_inline = _max_leader_len_for_pair(balloon, t, v_diags, eff_sheet_diag, view_frac=0.55, no_view_frac=0.25)
        dy = abs(tcy - bcy)
        row_tol = max(20.0, 0.82 * max(bh, min(th, 36.0)))
        vert_span_ok = (ty - 8.0) <= bcy <= (ty + th + 8.0)
        if dy > row_tol and not vert_span_ok:
            continue

        if tcx >= bcx:
            side = "R"
            gap_x = tx - (bx + bw)
            max_gap = min(max_rel_inline, max(230.0, 4.6 * bw))
            if gap_x < -16.0 or gap_x > max_gap:
                continue
            if exit_side == "L" and gap_x > 28.0:
                continue
        else:
            side = "L"
            gap_x = bx - (tx + tw)
            max_gap = min(max_rel_inline, max(240.0, 4.6 * bw))
            if gap_x < -16.0 or gap_x > max_gap:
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
        if gap_x > 6.0:
            cy0 = max(0, int(min(bcy, tcy) - max(6.0, 0.35 * bh)))
            cy1 = min(h, int(max(bcy, tcy) + max(6.0, 0.35 * bh)))
            cx0 = max(0, int(bx + bw if side == "R" else tx + tw))
            cx1 = min(w, int(tx if side == "R" else bx))
            if cy1 > cy0 and cx1 > cx0:
                strip = gray[cy0:cy1, cx0:cx1] < 180
                col_cov = float(np.mean(np.any(strip, axis=0)))
                if col_cov >= 0.45:
                    ink_bonus = -28.0
                elif col_cov < 0.10 and gap_x > max(75.0, 1.8 * bw):
                    # No connecting leader ink across a wide empty gap
                    continue

        side_penalty = 0.0 if (not exit_side or exit_side == side) else 30.0
        shared_penalty = 120.0 if t["id"] in linked_target_ids else 0.0
        cross_view_pen = 28.0 if (balloon.get("view_id") is not None and t.get("view_id") is not None and balloon.get("view_id") != t.get("view_id")) else 0.0
        dy_eff = 0.0 if (ty - 6.0 <= bcy <= ty + th + 6.0) else dy
        dist_wt = 0.22 if ink_bonus < -20.0 else 0.85
        score = max(0.0, gap_x) * dist_wt + dy_eff * 2.2 + side_penalty + shared_penalty + cross_view_pen + ink_bonus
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
    all_balloons: Sequence[dict[str, Any]] = (),
    gray: Optional[np.ndarray] = None,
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

    other_balloon_boxes = [
        [float(v) for v in ob["bbox"][:4]]
        for ob in all_balloons
        if ob.get("id") != balloon.get("id") and len(ob.get("bbox", [])) >= 4
    ]

    def _touches_other_balloon_rim(seg: tuple[int, int, int, int]) -> bool:
        sx1, sy1, sx2, sy2 = seg
        smx, smy = (sx1 + sx2) / 2.0, (sy1 + sy2) / 2.0
        for obx, oby, obw, obh in other_balloon_boxes:
            pad_rect = (obx - 5.0, oby - 5.0, obw + 10.0, obh + 10.0)
            in1 = pad_rect[0] <= sx1 <= pad_rect[0] + pad_rect[2] and pad_rect[1] <= sy1 <= pad_rect[1] + pad_rect[3]
            in2 = pad_rect[0] <= sx2 <= pad_rect[0] + pad_rect[2] and pad_rect[1] <= sy2 <= pad_rect[1] + pad_rect[3]
            in_m = pad_rect[0] <= smx <= pad_rect[0] + pad_rect[2] and pad_rect[1] <= smy <= pad_rect[1] + pad_rect[3]
            if in_m or (in1 and in2):
                return True
        return False

    ring_tol = max(14.0, 0.55 * br)
    start_indices: list[int] = []
    for idx, seg in enumerate(segments):
        if _touches_other_balloon_rim(seg):
            continue
        x1, y1, x2, y2 = seg
        # Reject segments hugging balloon's own horizontal top/bottom capsule borders
        if abs(y1 - y2) <= 6 and (min(abs(y1 - by), abs(y1 - (by + bh))) <= 7.0) and abs((x1 + x2) / 2.0 - bcx) <= 0.65 * bw:
            continue
        d_rect, _ = _segment_to_rect_distance(seg, balloon["bbox"])
        d1 = _point_to_rect_distance(x1, y1, balloon["bbox"])[0]
        d2 = _point_to_rect_distance(x2, y2, balloon["bbox"])[0]
        if min(d1, d2, d_rect) <= ring_tol and max(d1, d2) > 4.0:
            fx, _fy = (x2, y2) if d2 >= d1 else (x1, y1)
            if exit_side == "R" and fx < bx + bw - 2.0:
                continue
            if exit_side == "L" and fx > bx + 2.0:
                continue
            start_indices.append(idx)

    if not start_indices:
        return None, None, float("inf")

    b_vid = balloon.get("view_id")
    b_diag = v_diags.get(b_vid) if b_vid is not None else None
    max_hop_seg = max((0.45 * b_diag) if b_diag is not None else (0.18 * eff_sheet_diag), 0.25 * eff_sheet_diag)

    # BFS across chained elbow/leader segments (max 2 corner bends, up to 4 total hops along collinear segments)
    depth_map: dict[int, int] = {i: 0 for i in start_indices}
    hop_map: dict[int, int] = {i: 0 for i in start_indices}
    parent: dict[int, Optional[int]] = {i: None for i in start_indices}
    queue: deque[tuple[int, int, int]] = deque((i, 0, 0) for i in start_indices)
    endpoint_gap = max(14.0, 0.60 * br)

    def _seg_angle_deg(sx1: float, sy1: float, sx2: float, sy2: float) -> float:
        return math.degrees(math.atan2(sy2 - sy1, sx2 - sx1)) % 180.0

    while queue:
        cur, depth, hops = queue.popleft()
        if depth >= 2 and hops >= 4:
            continue
        cx1, cy1, cx2, cy2 = segments[cur]
        c_ang = _seg_angle_deg(cx1, cy1, cx2, cy2)
        c_len = max(1.0, math.hypot(cx2 - cx1, cy2 - cy1))
        for j, (nx1, ny1, nx2, ny2) in enumerate(segments):
            if j in depth_map or _touches_other_balloon_rim((nx1, ny1, nx2, ny2)):
                continue
            n_len = math.hypot(nx2 - nx1, ny2 - ny1)
            if n_len > max_hop_seg:
                continue
            d_join = min(
                _point_to_segment_distance(cx1, cy1, nx1, ny1, nx2, ny2)[0],
                _point_to_segment_distance(cx2, cy2, nx1, ny1, nx2, ny2)[0],
                _point_to_segment_distance(nx1, ny1, cx1, cy1, cx2, cy2)[0],
                _point_to_segment_distance(nx2, ny2, cx1, cy1, cx2, cy2)[0],
            )
            n_ang = _seg_angle_deg(nx1, ny1, nx2, ny2)
            d_ang = abs(c_ang - n_ang)
            is_collinear = False
            if min(d_ang, 180.0 - d_ang) <= 6.5:
                ux, uy = (cx2 - cx1) / c_len, (cy2 - cy1) / c_len
                perp1 = abs((nx1 - cx1) * (-uy) + (ny1 - cy1) * ux)
                perp2 = abs((nx2 - cx1) * (-uy) + (ny2 - cy1) * ux)
                if max(perp1, perp2) <= 7.0:
                    is_collinear = True

            join_ok = d_join <= endpoint_gap or (is_collinear and d_join <= 65.0)
            if join_ok:
                next_depth = depth if is_collinear else (depth + 1)
                next_hops = hops + 1
                if next_depth <= 2 and next_hops <= 5:
                    depth_map[j] = next_depth
                    hop_map[j] = next_hops
                    parent[j] = cur
                    queue.append((j, next_depth, next_hops))

    def _build_chain_poly(end_idx: int, hit_pt: tuple[float, float]) -> list[list[int]]:
        chain_l: list[int] = []
        ci: Optional[int] = end_idx
        while ci is not None:
            chain_l.append(ci)
            ci = parent.get(ci)
        chain_l.reverse()
        poly_l: list[list[int]] = [[int(round(bcx)), int(round(bcy))]]
        for si in chain_l:
            sx1, sy1, sx2, sy2 = segments[si]
            last = poly_l[-1]
            if math.hypot(sx1 - last[0], sy1 - last[1]) <= math.hypot(sx2 - last[0], sy2 - last[1]):
                poly_l.append([int(sx1), int(sy1)])
                poly_l.append([int(sx2), int(sy2)])
            else:
                poly_l.append([int(sx2), int(sy2)])
                poly_l.append([int(sx1), int(sy1)])
        poly_l.append([int(round(hit_pt[0])), int(round(hit_pt[1]))])
        return poly_l

    target_tol = max(22.0, 0.90 * br)
    best_target: Optional[dict[str, Any]] = None
    best_score = float("inf")
    best_poly: Optional[list[list[int]]] = None

    for t in targets:
        if v_boxes and not _same_view_allowed(balloon, t, v_boxes, v_diags, allow_cross_view_with_leader=True):
            continue
        max_len = _max_leader_len_for_pair(balloon, t, v_diags, eff_sheet_diag, view_frac=0.80, no_view_frac=0.35)
        t_box = t["bbox"]
        shared_pen = 120.0 if t["id"] in linked_target_ids else 0.0
        cross_pen = 28.0 if (b_vid is not None and t.get("view_id") is not None and b_vid != t.get("view_id")) else 0.0
        dim_segs = target_dim_segs.get(t["id"]) or []
        for s_idx, d_hop in depth_map.items():
            seg = segments[s_idx]
            d_rect, hit_pt = _segment_to_rect_distance(seg, t_box)
            if d_rect <= target_tol:
                dist_from_balloon = math.hypot(hit_pt[0] - bcx, hit_pt[1] - bcy)
                if dist_from_balloon > max_len:
                    continue
                cand_poly = _build_chain_poly(s_idx, hit_pt)
                if _leader_crosses_other_region(cand_poly, balloon, t, v_boxes, excluded_regions):
                    continue
                score = d_rect * 2.5 + d_hop * 36.0 + dist_from_balloon * 0.14 + shared_pen + cross_pen
                if score < best_score:
                    best_score = score
                    best_target = t
                    best_poly = cand_poly
            elif gray is not None and math.hypot(seg[2] - seg[0], seg[3] - seg[1]) >= 35.0:
                # Forward collinear ray extension across short crossing gaps into arrowhead/target box
                sx1, sy1, sx2, sy2 = seg
                d_p1 = math.hypot(sx1 - bcx, sy1 - bcy)
                d_p2 = math.hypot(sx2 - bcx, sy2 - bcy)
                near_pt, far_pt = ((sx1, sy1), (sx2, sy2)) if d_p2 >= d_p1 else ((sx2, sy2), (sx1, sy1))
                vlen = max(1.0, math.hypot(far_pt[0] - near_pt[0], far_pt[1] - near_pt[1]))
                ux, uy = (far_pt[0] - near_pt[0]) / vlen, (far_pt[1] - near_pt[1]) / vlen
                ext_len = max(115.0, 1.65 * br)
                ext_seg = (int(round(far_pt[0])), int(round(far_pt[1])), int(round(far_pt[0] + ux * ext_len)), int(round(far_pt[1] + uy * ext_len)))
                d_ray, hit_pt = _segment_to_rect_distance(ext_seg, t_box)
                if d_ray <= 24.0:
                    gap_d = math.hypot(hit_pt[0] - far_pt[0], hit_pt[1] - far_pt[1])
                    if gap_d >= 8.0:
                        gh, gw = gray.shape[:2]
                        n_samp = max(8, int(gap_d / 3.0))
                        dark_hits = 0
                        for si_g in range(1, n_samp + 1):
                            fr = si_g / float(n_samp + 1)
                            gx = int(round(far_pt[0] + fr * (hit_pt[0] - far_pt[0])))
                            gy = int(round(far_pt[1] + fr * (hit_pt[1] - far_pt[1])))
                            if 0 <= gx < gw and 0 <= gy < gh:
                                patch = gray[max(0, gy - 4) : min(gh, gy + 5), max(0, gx - 4) : min(gw, gx + 5)]
                                if patch.size > 0 and int(patch.min()) < 190:
                                    dark_hits += 1
                        if (dark_hits / float(n_samp)) >= 0.30:
                            dist_from_balloon = math.hypot(hit_pt[0] - bcx, hit_pt[1] - bcy)
                            if dist_from_balloon <= max_len:
                                cand_poly = _build_chain_poly(s_idx, hit_pt)
                                if not _leader_crosses_other_region(cand_poly, balloon, t, v_boxes, excluded_regions):
                                    score = d_ray * 2.5 + d_hop * 36.0 + dist_from_balloon * 0.14 + shared_pen + cross_pen
                                    if score < best_score:
                                        best_score = score
                                        best_target = t
                                        best_poly = cand_poly
            elif dim_segs:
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
                        cand_poly = _build_chain_poly(s_idx, h_pt)
                        if _leader_crosses_other_region(cand_poly, balloon, t, v_boxes, excluded_regions):
                            continue
                        score = d_dim * 2.5 + d_hop * 36.0 + dist_from_balloon * 0.16 + 16.0 + shared_pen + cross_pen
                        if score < best_score:
                            best_score = score
                            best_target = t
                            best_poly = cand_poly

    if best_target is None or best_poly is None:
        return None, None, float("inf")
    return best_target, best_poly, best_score


def _trace_leader_via_contour_bridge(
    balloon: dict[str, Any],
    targets: Sequence[dict[str, Any]],
    gray: np.ndarray,
    used_target_ids: set[str],
    view_bboxes_by_id: dict[Any, list[int]] | None = None,
    view_diag_map: dict[Any, float] | None = None,
    excluded_regions: Sequence[Sequence[float]] = (),
    sheet_diag: float = 0.0,
    exit_side: str = "",
    all_balloons: Sequence[dict[str, Any]] = (),
) -> Optional[dict[str, Any]]:
    """Fallback OpenCV connected-component leader check inside a local view-relative crop."""
    h, w = gray.shape[:2]
    eff_sheet_diag = sheet_diag or math.hypot(h, w)
    v_boxes = view_bboxes_by_id or {}
    v_diags = view_diag_map or {}
    bx, by, bw, bh = balloon["bbox"]
    bcx = bx + bw / 2.0
    bcy = by + bh / 2.0
    b_vid = balloon.get("view_id")
    b_diag = v_diags.get(b_vid) if b_vid is not None else None
    roi_radius = int(max(min(0.75 * b_diag, 0.42 * eff_sheet_diag), 0.35 * eff_sheet_diag) if b_diag is not None else max(80.0, 0.35 * eff_sheet_diag))

    nearby = [
        t
        for t in targets
        if t["id"] not in used_target_ids
        and (not v_boxes or _same_view_allowed(balloon, t, v_boxes, v_diags, allow_cross_view_with_leader=True))
        and _point_to_rect_distance(bcx, bcy, t["bbox"])[0] <= _max_leader_len_for_pair(
            balloon, t, v_diags, eff_sheet_diag, view_frac=0.80, no_view_frac=0.35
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
    # Erase neighboring balloons and balloon interiors from ink so connected components cannot hop via neighbor rims
    for ob in all_balloons:
        if ob.get("id") == balloon.get("id") or len(ob.get("bbox", [])) < 4:
            continue
        obx, oby, obw, obh = [int(round(v)) for v in ob["bbox"][:4]]
        cv2.rectangle(
            ink,
            (max(0, obx - x0 - 2), max(0, oby - y0 - 2)),
            (min(x1 - x0, obx - x0 + obw + 2), min(y1 - y0, oby - y0 + obh + 2)),
            0,
            -1,
        )
    ink = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    # Sample labels around the balloon's actual elliptical pill boundary (exit side preferred when known)
    rx_b = bw / 2.0 + 4.0
    ry_b = bh / 2.0 + 4.0
    ring_labels: set[int] = set()
    for ang_deg in range(0, 360, 10):
        ang_norm = ((ang_deg + 180) % 360) - 180
        if exit_side == "R" and abs(ang_norm) > 80:
            continue
        if exit_side == "L" and abs(ang_norm) < 100:
            continue
        rad = math.radians(ang_deg)
        sx = int(round(bcx - x0 + rx_b * math.cos(rad)))
        sy = int(round(bcy - y0 + ry_b * math.sin(rad)))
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
    for t in targets:
        if t["id"] in used_target_ids:
            continue
        if v_boxes and not _same_view_allowed(balloon, t, v_boxes, v_diags):
            continue
        max_dist = _max_leader_len_for_pair(balloon, t, v_diags, sheet_diag, view_frac=0.35, no_view_frac=0.22)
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
    inner_notes_bbox = (layout.get("inner_notes") or {}).get("bbox") if isinstance(layout.get("inner_notes"), dict) else None
    excluded_boxes = [
        list(b)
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
            *(layout.get("non_view_exclusions") or ()),
        )
        if isinstance(b, (list, tuple)) and len(b) >= 4
    ]
    hard_cross_exclusions = [
        list(b)
        for b in (
            tb_bbox,
            rev_bbox,
            legend_bbox,
            part_bbox,
            inner_tb_bbox,
            inner_rev_bbox,
            inner_legend_bbox,
            *(layout.get("non_view_exclusions") or ()),
        )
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

    # Sort inspectable deterministically first (view -> top-to-bottom -> left-to-right or clockwise)
    inspectable = _sort_characteristics_stably(inspectable, layout, order=numbering_order)

    has_pre_numbered = any(it.get("balloon_number") is not None for it in inspectable)
    has_existing = bool(balloons) or has_pre_numbered

    if balloons:
        linked_target_ids: set[str] = {it["id"] for it in inspectable if it.get("balloon_number") is not None}

        # Step 1: Link note pills to their corresponding note items first so note pills never hijack dimensions
        remaining_balloons: list[dict[str, Any]] = []
        for b in balloons:
            bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            b_num = b.get("balloon_number")
            if b_num is None:
                b_num = (b.get("parsed") or {}).get("balloon_number")

            matched_note: Optional[dict[str, Any]] = None
            best_note_d = float("inf")
            for nt in notes:
                nx, ny, nw, nh = [float(v) for v in nt["bbox"][:4]]
                d_nt, _ = _point_to_rect_distance(bcx, bcy, nt["bbox"])
                same_num = nt.get("balloon_number") is not None and str(nt.get("balloon_number")) == str(b_num)
                row_right = (-14.0 <= (nx - (bx + bw)) <= max(200.0, 4.2 * bw)) and ((ny - 14.0) <= bcy <= (ny + nh + 14.0))
                if (same_num and d_nt <= max(280.0, 6.0 * bw)) or row_right:
                    score_nt = (0.0 if same_num else 25.0) + d_nt
                    if score_nt < best_note_d:
                        best_note_d = score_nt
                        matched_note = nt

            if matched_note is None and notes_bbox and len(notes_bbox) >= 4:
                nbx, nby, nbw, nbh = [float(v) for v in notes_bbox[:4]]
                if (nbx - 45.0) <= bcx <= (nbx + nbw + 45.0) and (nby - 30.0) <= bcy <= (nby + nbh + 30.0):
                    for nt in notes:
                        d_nt, _ = _point_to_rect_distance(bcx, bcy, nt["bbox"])
                        if d_nt <= max(180.0, 0.08 * gray.shape[1]) and d_nt < best_note_d:
                            best_note_d = d_nt
                            matched_note = nt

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
            elif notes_bbox and len(notes_bbox) >= 4 and (
                notes_bbox[0] - 25.0 <= bcx <= notes_bbox[0] + notes_bbox[2] + 25.0
                and notes_bbox[1] - 15.0 <= bcy <= notes_bbox[1] + notes_bbox[3] + 15.0
            ):
                # Never fall back to pairing a note-zone pill with a datum or title-block item
                b["linked_to_cls"] = "note"
            else:
                remaining_balloons.append(b)

        # Promote any reference_item that has an inspection balloon pointing directly at it on the same row (right OR left)
        for b in remaining_balloons:
            bx, by, bw, bh = [float(v) for v in b["bbox"][:4]]
            bcy = by + bh / 2.0
            for ref_it in list(reference_items):
                rx, ry, rw, rh = [float(v) for v in ref_it["bbox"][:4]]
                rcy = ry + rh / 2.0
                if abs(rcy - bcy) > max(18.0, 0.80 * bh):
                    continue
                is_right = -14.0 <= (rx - (bx + bw)) <= max(110.0, 2.2 * bw)
                is_left = -18.0 <= (bx - (rx + rw)) <= max(110.0, 2.2 * bw)
                if not (is_right or is_left):
                    continue
                if is_right:
                    ref_dist = rx - (bx + bw)
                    has_insp_on_side = any(
                        abs((it["bbox"][1] + it["bbox"][3] / 2.0) - bcy) <= max(18.0, 0.80 * bh)
                        and -14.0 <= (it["bbox"][0] - (bx + bw)) <= max(18.0, ref_dist + 18.0)
                        for it in inspectable
                    )
                else:
                    ref_dist = bx - (rx + rw)
                    has_insp_on_side = any(
                        abs((it["bbox"][1] + it["bbox"][3] / 2.0) - bcy) <= max(18.0, 0.80 * bh)
                        and -18.0 <= (bx - (it["bbox"][0] + it["bbox"][2])) <= max(18.0, ref_dist + 18.0)
                        for it in inspectable
                    )
                if not has_insp_on_side:
                    reference_items.remove(ref_it)
                    ref_it.setdefault("parsed", {})["is_reference"] = False
                    if ref_it["parsed"].get("kind") == "REFERENCE":
                        ref_it["parsed"]["kind"] = "LINEAR"
                    inspectable.append(ref_it)

        all_targets: list[dict[str, Any]] = inspectable + datums
        target_dim_segs = _build_target_dimension_segments(all_targets, segments)

        # Step 2: Trace leader lines (inline stub + Hough segment graph + local contour bridge)
        # Do NOT lock targets one-to-one so multiple balloons can point to one shared callout!
        unmatched_balloons: list[dict[str, Any]] = []
        for b in remaining_balloons:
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
                all_balloons=remaining_balloons,
                gray=gray,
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
                    exit_side=exit_side,
                    all_balloons=remaining_balloons,
                )
                if target is None:
                    target = _trace_leader_via_contour_bridge(
                        b,
                        all_targets,
                        gray,
                        set(),
                        view_bboxes_by_id=view_bboxes_by_id,
                        view_diag_map=view_diag_map,
                        excluded_regions=hard_cross_exclusions,
                        sheet_diag=sheet_diag,
                        exit_side=exit_side,
                        all_balloons=remaining_balloons,
                    )
                if target is not None:
                    bx, by, bw, bh = b["bbox"]
                    _, pt_t = _point_to_rect_distance(bx + bw / 2.0, by + bh / 2.0, target["bbox"])
                    polyline = [[int(bx + bw / 2.0), int(by + bh / 2.0)], [int(pt_t[0]), int(pt_t[1])]]

            if target is not None:
                linked_target_ids.add(target["id"])
                _attach_balloon_to_target(b, target, "leader_line", polyline)
            else:
                unmatched_balloons.append(b)

        # Step 3: Fall back to nearest-neighbour ONLY when no leader can be traced (Req 2e: association_method="nearest", needs_review=True).
        # Prefer inspectable dimensions/GD&T over bare datum boxes so unlinked datums never steal nearest-fallback balloons.
        for b in unmatched_balloons:
            bx, by, bw, bh = b["bbox"]
            bcx, bcy = bx + bw / 2.0, by + bh / 2.0
            target = _link_nearest_target(
                b,
                inspectable,
                linked_target_ids,
                sheet_diag,
                view_bboxes_by_id=view_bboxes_by_id,
                view_diag_map=view_diag_map,
                excluded_regions=hard_cross_exclusions,
            )
            if target is None:
                # Allow shared nearest inspectable target within tight proximity before falling back to datums
                target = _link_nearest_target(
                    b,
                    inspectable,
                    set(),
                    min(sheet_diag, 360.0),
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
        # Drawing has NO balloons -> auto-number stably: by view, then reading or clockwise
        for idx, it in enumerate(inspectable, start=1):
            it["balloon_number"] = idx
            it["balloon_numbers"] = [idx]
            it["balloon_source"] = "auto"
            it["association_method"] = "auto_numbered"
            it["include_in_report"] = True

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
            for bc in b_candidates:
                m_int = re.match(r"^(\d+)", str(bc).strip())
                if m_int:
                    val_i = int(m_int.group(1))
                    if 1 <= val_i <= 500:
                        existing_int_nums.add(val_i)

        max_existing = max(existing_int_nums) if existing_int_nums else 0
        if len(existing_int_nums) >= 2:
            for seq_n in range(1, max_existing):
                if seq_n not in existing_int_nums:
                    missing_balloon_numbers.append(seq_n)
                    balloon_sequence_warnings.append(f"balloon {seq_n} missing?")

        # Never renumber existing balloons; handle unlinked characteristics according to policy
        if unballooned_dimensions == "suggest":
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
