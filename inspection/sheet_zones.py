"""Zero-cost drawing zone grid, handwritten redline detector, and export-gate checks.

Pure NumPy / OpenCV / stdlib — Apache/BSD/MIT-safe, zero external API calls.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import cv2
import numpy as np

# Flags that block a RELEASED / Approved export under the zero-guess policy.
CRITICAL_EXPORT_FLAGS: frozenset[str] = frozenset(
    {
        "unrecognised_gdt_symbol",
        "gdt_symbol_unverified",
        "fcf_border_digit_suspect",
        "unit_mismatch_with_drawing",
        "angle_quote_confusion",
        "invalid_limits",
        "non_positive_nominal",
        "tolerance_exceeds_nominal",
        "duplicate_balloon",
        "missing_balloon_in_sequence",
        "missing_balloon_tail",
        "rev_table_leakage",
        "view_label_hijack",
        "handwritten_revision",
        "d23_conflict",
        "dual_unit_mismatch",
        "ocr_channel_conflict",
        "timestamp_noise",
        "overlapping_balloon",
        "needs_manual_position",
        "possible_missed_callout",
    }
)


def _cluster_axis_labels(entries: list[tuple[float, str]], merge_px: float) -> list[tuple[float, str]]:
    """Cluster duplicate border labels appearing at the same coordinate (keep canonical label)."""
    if not entries:
        return []
    entries_sorted = sorted(entries, key=lambda x: x[0])
    groups: list[list[tuple[float, str]]] = [[entries_sorted[0]]]
    for pos, lbl in entries_sorted[1:]:
        if abs(pos - groups[-1][-1][0]) <= merge_px:
            groups[-1].append((pos, lbl))
        else:
            groups.append([(pos, lbl)])
    out: list[tuple[float, str]] = []
    for g in groups:
        avg = sum(p for p, _ in g) / len(g)
        # Prefer the most common label in the cluster
        counts: dict[str, int] = {}
        for _, lbl in g:
            counts[lbl] = counts.get(lbl, 0) + 1
        best_lbl = max(counts.items(), key=lambda kv: kv[1])[0]
        out.append((avg, best_lbl))
    return out


def _build_bin_edges(centers: list[tuple[float, str]], lo: float, hi: float) -> list[dict[str, Any]]:
    """Turn sorted (center, label) ticks into contiguous [min, max, label] zone bins."""
    if len(centers) < 2:
        return []
    s = sorted(centers, key=lambda x: x[0])
    bins: list[dict[str, Any]] = []
    for i, (c, lbl) in enumerate(s):
        b_lo = lo if i == 0 else 0.5 * (s[i - 1][0] + c)
        b_hi = hi if i == len(s) - 1 else 0.5 * (c + s[i + 1][0])
        bins.append({"label": lbl, "min": round(b_lo, 2), "max": round(b_hi, 2), "center": round(c, 2)})
    return bins


def detect_zone_grid(
    tokens: Sequence[dict[str, Any]] | None,
    sheet_border: Sequence[float] | None,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Detect ASME/ISO drawing border zone letters (rows) and numbers (cols) from margin tokens.

    Returns exact detected bins when >=2 row labels and >=2 column labels are found in margins;
    otherwise returns ``detected=False`` so callers never fabricate fake zones.
    """
    if not tokens or width <= 0 or height <= 0:
        return {"detected": False, "rows": [], "cols": [], "border": list(sheet_border) if sheet_border else None}

    if sheet_border and len(sheet_border) >= 4:
        bx, by, bw, bh = [float(v) for v in sheet_border[:4]]
        bx0, by0, bx1, by1 = bx, by, bx + bw, by + bh
    else:
        bx0, by0, bx1, by1 = 0.04 * width, 0.04 * height, 0.96 * width, 0.96 * height

    margin_x = max(55.0, 0.065 * width)
    margin_y = max(45.0, 0.065 * height)

    row_cands: list[tuple[float, str]] = []
    col_cands: list[tuple[float, str]] = []

    for tok in tokens:
        txt = str(tok.get("text") or "").strip().upper()
        bb = tok.get("bbox")
        if not txt or not isinstance(bb, (list, tuple)) or len(bb) < 4:
            continue
        tx, ty, tw, th = [float(v) for v in bb[:4]]
        if tw <= 0 or th <= 0 or tw > 0.06 * width or th > 0.06 * height:
            continue
        cx, cy = tx + tw * 0.5, ty + th * 0.5

        in_left_margin = (0 <= cx <= bx0 + margin_x * 0.65) and (by0 <= cy <= by1)
        in_right_margin = (bx1 - margin_x * 0.65 <= cx <= width) and (by0 <= cy <= by1)
        in_top_margin = (0 <= cy <= by0 + margin_y * 0.65) and (bx0 <= cx <= bx1)
        in_bot_margin = (by1 - margin_y * 0.65 <= cy <= height) and (bx0 <= cx <= bx1)

        if (in_left_margin or in_right_margin) and re.fullmatch(r"[A-HJ-NP-Z]", txt) and ord(txt) <= ord("P"):
            # Exclude lone "I"/"O" and avoid corner overlaps; supports up to A0/oversize sheets
            if not (in_top_margin or in_bot_margin):
                row_cands.append((cy, txt))
        if (in_top_margin or in_bot_margin) and re.fullmatch(r"(?:[1-9]|1[0-9]|2[0-4])", txt):
            if not (in_left_margin or in_right_margin):
                col_cands.append((cx, txt))

    rows_cl = _cluster_axis_labels(row_cands, merge_px=max(24.0, 0.05 * height))
    cols_cl = _cluster_axis_labels(col_cands, merge_px=max(24.0, 0.05 * width))

    # Keep only unique labels (dedupe accidental border noise if a label repeats in the wrong spot)
    def _dedupe_labels(items: list[tuple[float, str]]) -> list[tuple[float, str]]:
        seen: set[str] = set()
        out: list[tuple[float, str]] = []
        for pos, lbl in items:
            if lbl not in seen:
                seen.add(lbl)
                out.append((pos, lbl))
        return out

    rows_cl = _dedupe_labels(rows_cl)
    cols_cl = _dedupe_labels(cols_cl)

    # Validate row letters are monotonic (either A->D top-to-bottom or D->A bottom-to-top)
    row_ok = False
    if len(rows_cl) >= 2:
        ords = [ord(lbl) for _, lbl in rows_cl]
        inc = all(b > a for a, b in zip(ords, ords[1:]))
        dec = all(b < a for a, b in zip(ords, ords[1:]))
        row_ok = inc or dec

    col_ok = False
    if len(cols_cl) >= 2:
        nums = [int(lbl) for _, lbl in cols_cl]
        inc = all(b > a for a, b in zip(nums, nums[1:]))
        dec = all(b < a for a, b in zip(nums, nums[1:]))
        col_ok = inc or dec

    # Fallback: if we have >=2 monotonically ordered letters or numbers spanning >=35% of sheet,
    # synthesize only missing evenly-spaced grid? NO — zero-guess policy: mark detected=False unless BOTH axes verified!
    if not (row_ok and col_ok):
        return {
            "detected": False,
            "rows": _build_bin_edges(rows_cl, by0, by1) if row_ok else [],
            "cols": _build_bin_edges(cols_cl, bx0, bx1) if col_ok else [],
            "border": [bx0, by0, bx1 - bx0, by1 - by0],
        }

    return {
        "detected": True,
        "rows": _build_bin_edges(rows_cl, by0, by1),
        "cols": _build_bin_edges(cols_cl, bx0, bx1),
        "border": [round(bx0, 1), round(by0, 1), round(bx1 - bx0, 1), round(by1 - by0, 1)],
    }


def compute_zone_for_bbox(bbox: Sequence[float] | None, grid: dict[str, Any] | None) -> str | None:
    """Return exact sheet zone (e.g. 'D5') for a bbox center, or None when grid is unverified."""
    if not bbox or len(bbox) < 4 or not grid or not grid.get("detected"):
        return None
    cx = float(bbox[0]) + float(bbox[2]) * 0.5
    cy = float(bbox[1]) + float(bbox[3]) * 0.5

    row_lbl: str | None = None
    for rb in grid.get("rows") or []:
        if rb["min"] <= cy <= rb["max"]:
            row_lbl = str(rb["label"])
            break
    col_lbl: str | None = None
    for cb in grid.get("cols") or []:
        if cb["min"] <= cx <= cb["max"]:
            col_lbl = str(cb["label"])
            break
    if row_lbl and col_lbl:
        return f"{row_lbl}{col_lbl}"
    return None


def detect_handwritten_redlines(
    gray: np.ndarray | None,
    layout: dict[str, Any] | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Detect probable handwritten margin annotations and diagonal/horizontal text strikethroughs.

    Zero-cost OpenCV heuristic designed to FLAG potential ECR redlines for human review —
    never attempts to interpret or apply handwritten changes automatically.
    """
    if gray is None or getattr(gray, "size", 0) == 0:
        return []
    h, w = gray.shape[:2]
    if h < 200 or w < 200:
        return []

    findings: list[dict[str, Any]] = []
    sb = (layout or {}).get("sheet_border")
    if sb and len(sb) >= 4:
        bx0, by0, bx1, by1 = int(sb[0]), int(sb[1]), int(sb[0] + sb[2]), int(sb[1] + sb[3])
    else:
        bx0, by0, bx1, by1 = int(0.04 * w), int(0.04 * h), int(0.96 * w), int(0.90 * h)

    # 1. Detect substantive ink clusters OUTSIDE the bottom sheet border (like handwritten ECR notes under the title block).
    pad = max(12, int(0.006 * max(w, h)))
    bot_y0 = min(h - 1, by1 + pad)
    if h - bot_y0 >= max(40, int(0.03 * h)):
        # Ignore far-right signature zone only? No — surface it honestly as margin annotation / redline candidate!
        margin_roi = gray[bot_y0:h, 0:w]
        _, bw_m = cv2.threshold(margin_roi, 185, 255, cv2.THRESH_BINARY_INV)
        # Dilate horizontally to group words of a handwritten note line together
        k_w = max(25, int(0.025 * w))
        k_h = max(9, int(0.008 * h))
        merged = cv2.dilate(bw_m, cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h)))
        cnts, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, cw, ch = cv2.boundingRect(c)
            if cw < max(120, int(0.06 * w)) or ch < max(24, int(0.014 * h)):
                continue
            roi_ink = int(np.sum(bw_m[y : y + ch, x : x + cw] > 0))
            if roi_ink < 350:
                continue
            # Require handwriting-like stroke irregularity / width (exclude single page stamp or tiny logo)
            fill_ratio = roi_ink / float(max(1, cw * ch))
            if 0.015 <= fill_ratio <= 0.45:
                # Avoid far-right corner signature block only if very compact square (<16% width)
                is_sig_corner = (x > 0.78 * w) and (cw < 0.18 * w)
                if not is_sig_corner:
                    findings.append(
                        {
                            "kind": "margin_handwriting",
                            "bbox": [int(x), int(bot_y0 + y), int(cw), int(ch)],
                            "message": "Possible handwritten annotation / ECR redline below drawing border — verify manually.",
                            "ink_pixels": roi_ink,
                        }
                    )

    # 2. Detect diagonal slash / cross-out strokes passing directly through note-block text tokens
    # (catches crossed-out 'B336' in Note 19 of 34011-59).
    notes_bb = ((layout or {}).get("notes_area") or {}).get("bbox")
    if notes_bb and len(notes_bb) >= 4 and tokens:
        nx0, ny0, nw, nh = [int(v) for v in notes_bb[:4]]
        nx1, ny1 = min(w, nx0 + nw), min(h, ny0 + nh)
        for tok in tokens:
            bb = tok.get("bbox")
            txt = str(tok.get("text") or "").strip()
            if not txt or len(txt) < 3 or not bb or len(bb) < 4:
                continue
            tx, ty, tw, th = [int(v) for v in bb[:4]]
            tcx, tcy = tx + tw // 2, ty + th // 2
            if not (nx0 <= tcx <= nx1 and ny0 <= tcy <= ny1):
                continue
            # Look inside the slightly padded token ROI for strong continuous diagonal strokes
            py0, py1 = max(0, ty - 6), min(h, ty + th + 6)
            px0, px1 = max(0, tx - 6), min(w, tx + tw + 6)
            if py1 - py0 < 16 or px1 - px0 < 24:
                continue
            roi = gray[py0:py1, px0:px1]
            edges = cv2.Canny(roi, 60, 160)
            lines = cv2.HoughLinesP(
                edges,
                1,
                np.pi / 180.0,
                threshold=max(18, int(th * 0.7)),
                minLineLength=max(int(th * 0.95), 24),
                maxLineGap=4,
            )
            diag_count = 0
            if lines is not None:
                for ln in lines.reshape(-1, 4):
                    lx0, ly0, lx1, ly1 = [int(v) for v in ln]
                    dx, dy = abs(lx1 - lx0), abs(ly1 - ly0)
                    if dx > 6 and dy > 8:
                        ang = abs(np.degrees(np.arctan2(dy, dx)))
                        if 25.0 <= ang <= 68.0:
                            diag_count += 1
            if diag_count >= 2:
                findings.append(
                    {
                        "kind": "crossed_out_note_text",
                        "bbox": [tx, ty, tw, th],
                        "text": txt,
                        "message": f"Possible strikethrough / hand-marked revision on note text '{txt}' — verify manually.",
                    }
                )

    return findings[:20]


def count_unresolved_critical_flags(
    validated_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """Evaluate zero-guess export gate across all characteristics, notes, redlines, and layout checks."""
    vr = validated_result or {}
    chars = list(vr.get("characteristics") or [])
    items_checked = 0
    unresolved_items: list[dict[str, Any]] = []
    flag_counts: dict[str, int] = {}

    for it in chars:
        if it.get("in_ignored_view"):
            continue
        items_checked += 1
        status = str(it.get("review_status") or "").lower()
        if status in ("human_verified", "human_edited", "approved", "rejected"):
            continue
        flags = [str(f) for f in (it.get("validation_flags") or [])]
        crit = [f for f in flags if f in CRITICAL_EXPORT_FLAGS]
        needs_rev = bool(it.get("needs_review"))
        if crit or needs_rev:
            for cf in crit:
                flag_counts[cf] = flag_counts.get(cf, 0) + 1
            unresolved_items.append(
                {
                    "id": it.get("id"),
                    "balloon": it.get("balloon_number"),
                    "text": str(it.get("text") or ""),
                    "critical_flags": crit,
                    "needs_review": needs_rev,
                }
            )

    redlines = list(vr.get("handwritten_redlines") or [])
    unack_redlines = [r for r in redlines if not r.get("acknowledged")]
    if unack_redlines:
        flag_counts["handwritten_revision"] = flag_counts.get("handwritten_revision", 0) + len(unack_redlines)

    missing_seq = list(vr.get("missing_balloons") or [])
    missing_tail = list(vr.get("missing_tail_balloons") or [])
    total_blockers = len(unresolved_items) + len(unack_redlines) + len(missing_tail)
    can_release = total_blockers == 0

    return {
        "can_release": can_release,
        "export_status": "RELEASED" if can_release else "DRAFT",
        "items_checked": items_checked,
        "unresolved_count": total_blockers,
        "unresolved_items_count": len(unresolved_items),
        "unacknowledged_redlines": len(unack_redlines),
        "missing_balloons": missing_seq,
        "missing_tail_balloons": missing_tail,
        "flag_counts": flag_counts,
        "unresolved_items": unresolved_items[:50],
    }
