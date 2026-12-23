"""Standalone, zero-cost, easily-removable targeted post-table balloon recheck.

Runs ONLY when the finished inspection table has:
  1. Missing balloon numbers (sequence gaps like #12 or missing tails like #21, #22)
  2. Duplicate balloon numbers (e.g. #7 appearing on 2+ rows)

Design guarantees:
- $0 cost: pure local OpenCV + RapidOCR + already-extracted tokens/items.
- Fast: crops ONLY the few suspect pill/note patches instead of re-running the sheet.
- Universal: depends only on balloon sequence math (works across any company template).
- Zero-guess: NEVER silently renumbers, NEVER overwrites verified rows, NEVER invents
  a row if a number isn't physically found (e.g. deleted on a revision). Every recovered
  item is tagged ``needs_review=True`` and ``targeted_recheck_candidate``.
- Easy off switch: set env ``NANVI_TARGETED_RECHECK=0`` (or delete this file).
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import defaultdict
from typing import Any, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_LOOKALIKE_MAP = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "l": "1",
        "|": "1",
        "Z": "2",
        "z": "2",
        "S": "5",
        "s": "5",
        "G": "6",
        "B": "8",
    }
)


def is_enabled() -> bool:
    raw = str(os.getenv("NANVI_TARGETED_RECHECK", "1")).strip().lower()
    return raw not in ("0", "false", "no", "off")


def _norm_num_token(text: str) -> str:
    s = re.sub(r"[^0-9A-Za-z|]", "", str(text or "").strip())
    return s.translate(_LOOKALIKE_MAP)


def _base_int(bval: Any) -> int | None:
    if bval is None:
        return None
    m = re.match(r"^(\d+)", str(bval).strip())
    if not m:
        return None
    v = int(m.group(1))
    return v if 1 <= v <= 500 else None


def _bbox_iou_xywh(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    if not a or not b or len(a) < 4 or len(b) < 4:
        return 0.0
    ax0, ay0, ax1, ay1 = float(a[0]), float(a[1]), float(a[0]) + float(a[2]), float(a[1]) + float(a[3])
    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[0]) + float(b[2]), float(b[1]) + float(b[3])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = max(1e-6, float(a[2]) * float(a[3]) + float(b[2]) * float(b[3]) - inter)
    return inter / union


def _pt_in_box(cx: float, cy: float, bb: Sequence[float] | None, pad: float = 0.0) -> bool:
    if not bb or len(bb) < 4:
        return False
    x, y, w, h = [float(v) for v in bb[:4]]
    return (x - pad) <= cx <= (x + w + pad) and (y - pad) <= cy <= (y + h + pad)


def _upscaled_ocr_text(gray: np.ndarray, bbox: Sequence[float], pad: int = 6, scale: float = 3.5) -> tuple[str, float]:
    """Run fast local RapidOCR on one small upscaled crop."""
    H, W = gray.shape[:2]
    x0 = max(0, int(round(float(bbox[0]))) - pad)
    y0 = max(0, int(round(float(bbox[1]))) - pad)
    x1 = min(W, int(round(float(bbox[0]) + float(bbox[2]))) + pad)
    y1 = min(H, int(round(float(bbox[1]) + float(bbox[3]))) + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return ("", 0.0)
    sub = gray[y0:y1, x0:x1]
    if sub.size == 0:
        return ("", 0.0)
    up = cv2.resize(sub, (max(16, int(round(sub.shape[1] * scale))), max(16, int(round(sub.shape[0] * scale)))), interpolation=cv2.INTER_CUBIC)
    up = cv2.copyMakeBorder(up, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        from inspection.ingest import _run_rapidocr

        toks = _run_rapidocr(up, page=1)
        if not toks:
            return ("", 0.0)
        toks_sorted = sorted(toks, key=lambda t: (round(float((t.get("bbox") or [0, 0])[1]) / 12.0), float((t.get("bbox") or [0, 0])[0])))
        txt = " ".join(str(t.get("text") or "").strip() for t in toks_sorted if str(t.get("text") or "").strip())
        conf = max(float(t.get("confidence", 0.0) or 0.0) for t in toks_sorted)
        return (txt.strip(), round(conf, 4))
    except Exception as exc:
        logger.debug("Targeted crop OCR skipped: %s", exc)
        return ("", 0.0)


def _find_pill_contours_in_roi(gray: np.ndarray, roi_xyxy: tuple[int, int, int, int], ref_w: float, ref_h: float) -> list[list[int]]:
    """Find unlabeled rounded-pill/circle contours inside a tight ROI matching neighboring balloon size."""
    H, W = gray.shape[:2]
    rx0, ry0, rx1, ry1 = max(0, roi_xyxy[0]), max(0, roi_xyxy[1]), min(W, roi_xyxy[2]), min(H, roi_xyxy[3])
    if rx1 - rx0 < 20 or ry1 - ry0 < 20:
        return []
    crop = gray[ry0:ry1, rx0:rx1]
    _, inv = cv2.threshold(crop, 200, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(inv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    out: list[list[int]] = []
    min_w, max_w = max(24.0, ref_w * 0.65), max(180.0, ref_w * 1.45)
    min_h, max_h = max(18.0, ref_h * 0.65), max(95.0, ref_h * 1.45)
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        if not (min_w <= cw <= max_w and min_h <= ch <= max_h):
            continue
        aspect = cw / max(1.0, float(ch))
        if not (0.85 <= aspect <= 4.2):
            continue
        cand = [int(rx0 + x), int(ry0 + y), int(cw), int(ch)]
        if any(_bbox_iou_xywh(cand, prev) >= 0.55 for prev in out):
            continue
        out.append(cand)
    out.sort(key=lambda b: (b[1], b[0]))
    return out[:12]


def _is_view_header_or_rev_noise(text: str) -> bool:
    """Reject view/detail/section headers, scale labels, revision-circle tags, and bare designators."""
    s = str(text or "").strip()
    if not s or len(s) < 3:
        return True
    if re.fullmatch(r"(?:KEY|SC|CC|SPC|MINOR|MAJOR|CRITICAL|TOOLING|[A-HJ-Z]0\d|[A-Z]\d{1,2})", s, re.I):
        return True
    if re.search(r"\b(?:SCALE\s*\d+\s*[:/]\s*\d+|VIEW\s+(?:IN|AT)\s+|DETAIL\s+[A-Z]\b|SECTION\s+[A-Z]\s*[-–]?\s*[A-Z]\b|CIRCLE\s+[A-Z]\b)", s, re.I):
        return True
    # Revision-table headers/rows leaked when a balloon sits just left of the table border
    if re.search(r"\b(?:ZONE\s+REV|REV(?:ISION)?\s+HISTORY|ECR\s*/?\s*ECN|REPOSITIONED|REMOVED\s+DIMENSION|ADDED\s+DIMENSION|PROTOTYPE\s+RELEASE)\b", s, re.I):
        return True
    return False


def _read_note_line_right_of_pill(
    gray: np.ndarray,
    pill_bb: Sequence[float],
    tokens: Sequence[dict[str, Any]],
    max_right_px: int = 520,
    excluded_boxes: Sequence[Sequence[float]] = (),
) -> tuple[str, list[int] | None]:
    """Assemble text tokens sitting directly right of a recovered note-stack pill (or crop-OCR that band)."""
    H, W = gray.shape[:2]
    max_span = min(int(max_right_px), max(220, int(0.18 * W)))
    px, py, pw, ph = [float(v) for v in pill_bb[:4]]
    pcy = py + ph * 0.5

    def _in_excl(bx_c: float, by_c: float) -> bool:
        return any(
            eb and len(eb) >= 4
            and (float(eb[0]) - 6.0) <= bx_c <= (float(eb[0]) + float(eb[2]) + 6.0)
            and (float(eb[1]) - 6.0) <= by_c <= (float(eb[1]) + float(eb[3]) + 6.0)
            for eb in excluded_boxes
        )

    def _assemble_leader_side_tokens(direction: str) -> tuple[str, list[int] | None, float]:
        """Find the nearest same-row token cluster on the given side ('R' or 'L'), bridging long horizontal leaders."""
        side_toks: list[dict[str, Any]] = []
        for t in tokens:
            tb = t.get("bbox")
            txt = str(t.get("text") or "").strip()
            if not txt or not isinstance(tb, (list, tuple)) or len(tb) < 4:
                continue
            tx, ty, tw, th = [float(v) for v in tb[:4]]
            tcy = ty + th * 0.5
            if _in_excl(tx + tw * 0.5, tcy):
                continue
            if abs(tcy - pcy) > max(24.0, ph * 0.90):
                continue
            if direction == "R":
                gap_s = tx - (px + pw)
                if -10 <= gap_s <= max_span:
                    side_toks.append(t)
            else:
                gap_s = px - (tx + tw)
                if -10 <= gap_s <= max_span:
                    side_toks.append(t)
        if not side_toks:
            return ("", None, float("inf"))

        # Deduplicate overlapping OCR tokens (keep longer phrase)
        side_toks.sort(key=lambda t: (float(t["bbox"][0]), -float(t["bbox"][2])))
        deduped: list[dict[str, Any]] = []
        for t in side_toks:
            replaced = False
            skip = False
            for idx_p, prev in enumerate(deduped):
                if _bbox_iou_xywh(t["bbox"], prev["bbox"]) >= 0.35:
                    if len(str(t["text"])) > len(str(prev["text"])):
                        deduped[idx_p] = t
                    skip = True
                    replaced = True
                    break
                if str(t["text"]).strip().upper() == str(prev["text"]).strip().upper() and abs(float(t["bbox"][0]) - float(prev["bbox"][0])) < 35:
                    skip = True
                    break
            if not skip and not replaced:
                deduped.append(t)
        if not deduped:
            return ("", None, float("inf"))

        # Walk outward from the pill edge to build the FIRST contiguous token cluster only
        word_gap_max = max(48.0, ph * 2.2)
        if direction == "R":
            ordered = sorted(deduped, key=lambda t: float(t["bbox"][0]))
            seed = ordered[0]
            lead_gap = float(seed["bbox"][0]) - (px + pw)
            cluster = [seed]
            edge_x = float(seed["bbox"][0]) + float(seed["bbox"][2])
            for t in ordered[1:]:
                tx = float(t["bbox"][0])
                if tx - edge_x > word_gap_max:
                    break
                cluster.append(t)
                edge_x = max(edge_x, tx + float(t["bbox"][2]))
        else:
            ordered = sorted(deduped, key=lambda t: -(float(t["bbox"][0]) + float(t["bbox"][2])))
            seed = ordered[0]
            lead_gap = px - (float(seed["bbox"][0]) + float(seed["bbox"][2]))
            cluster = [seed]
            edge_x = float(seed["bbox"][0])
            for t in ordered[1:]:
                tx1 = float(t["bbox"][0]) + float(t["bbox"][2])
                if edge_x - tx1 > word_gap_max:
                    break
                cluster.append(t)
                edge_x = min(edge_x, float(t["bbox"][0]))
        cluster.sort(key=lambda t: (round(float(t["bbox"][1]) / 10.0), float(t["bbox"][0])))

        min_x = min(float(t["bbox"][0]) for t in cluster)
        min_y = min(float(t["bbox"][1]) for t in cluster)
        max_x1 = max(float(t["bbox"][0]) + float(t["bbox"][2]) for t in cluster)
        max_y1 = max(float(t["bbox"][1]) + float(t["bbox"][3]) for t in cluster)
        if (max_x1 - min_x) > max_span:
            return ("", None, float("inf"))

        # If the cluster sits across a wide gap (> 140px), require horizontal leader-line ink bridging it!
        if lead_gap > max(140.0, ph * 3.5):
            cx0_l = max(0, int(px + pw if direction == "R" else max_x1))
            cx1_l = min(W, int(min_x if direction == "R" else px))
            cy0_l = max(0, int(pcy - max(5.0, 0.30 * ph)))
            cy1_l = min(H, int(pcy + max(5.0, 0.30 * ph)))
            if cx1_l <= cx0_l + 8 or cy1_l <= cy0_l:
                return ("", None, float("inf"))
            strip_l = gray[cy0_l:cy1_l, cx0_l:cx1_l]
            bg_thr_l = min(220, int(np.percentile(strip_l, 90)) - 25)
            cov_l = float(np.mean(np.any(strip_l < max(185, bg_thr_l), axis=0)))
            if cov_l < 0.50:
                return ("", None, float("inf"))

        # Tighten spacing around parentheses
        txt = " ".join(str(t["text"]).strip() for t in cluster).strip()
        txt = re.sub(r"\(\s+", "(", txt)
        txt = re.sub(r"\s+\)", ")", txt)
        if txt and not _is_view_header_or_rev_noise(txt) and len(txt) >= 5:
            return (
                txt,
                [int(round(min_x)), int(round(min_y)), max(1, int(round(max_x1 - min_x))), max(1, int(round(max_y1 - min_y)))],
                lead_gap,
            )
        return ("", None, float("inf"))

    # Prefer exact token cluster bridged by a horizontal leader line on either side (pick closer side)
    r_txt, r_bb, r_gap = _assemble_leader_side_tokens("R")
    l_txt, l_bb, l_gap = _assemble_leader_side_tokens("L")
    if r_txt and (not l_txt or r_gap <= l_gap):
        return (r_txt, r_bb)
    if l_txt:
        return (l_txt, l_bb)

    # Fallback: single fast crop-OCR directly to the right of the pill (only immediate horizontal band, never jumping columns!)
    def _is_valid_recheck_text(txt_s: str) -> bool:
        st_s = str(txt_s or "").strip()
        if _is_view_header_or_rev_noise(st_s):
            return False
        return (sum(ch.isalpha() for ch in st_s) >= 3) or any(ch.isdigit() for ch in st_s)

    # If pill_bb is only a bare digit token bbox (narrow), add horizontal clearance so endcaps aren't read as 'D'/'('
    end_pad = 0 if pw >= 2.2 * ph else max(8, int(round(ph * 0.95)))
    rx0 = int(round(px + pw + 6 + end_pad))
    ry0 = max(0, int(round(py - 4)))
    rx1 = min(W, int(round(rx0 + min(414, int(0.18 * W)))))
    ry1 = min(H, int(round(py + ph + 6)))
    if rx1 - rx0 >= 40 and ry1 - ry0 >= 16 and not _in_excl(rx0 + 20.0, (ry0 + ry1) * 0.5):
        # Clip right edge before any excluded table (e.g. revision_table border just right of balloons 19..25)
        for eb in excluded_boxes:
            if eb and len(eb) >= 4 and float(eb[1]) <= pcy <= float(eb[1]) + float(eb[3]) and float(eb[0]) > rx0:
                rx1 = min(rx1, int(round(float(eb[0]) - 6.0)))
        if rx1 - rx0 >= 40:
            ocr_t, ocr_c = _upscaled_ocr_text(gray, [rx0, ry0, rx1 - rx0, ry1 - ry0], pad=2, scale=2.0)
            if ocr_t and ocr_c >= 0.55 and _is_valid_recheck_text(ocr_t):
                est_w = min(rx1 - rx0, max(40, int(round(len(ocr_t.strip()) * max(10.0, ph * 0.62)))))
                return (ocr_t, [rx0, ry0, est_w, ry1 - ry0])
    # Try directly to the LEFT of the pill (catches right-side balloons like '↗ 0.13 A [12] KEY'!)
    lx1 = max(0, int(round(px - 6 - end_pad)))
    lx0 = max(0, int(round(lx1 - min(414, int(0.16 * W)))))
    if lx1 - lx0 >= 40 and ry1 - ry0 >= 16:
        ocr_l, ocr_lc = _upscaled_ocr_text(gray, [lx0, ry0, lx1 - lx0, ry1 - ry0], pad=2, scale=2.5)
        if ocr_l and ocr_lc >= 0.55 and any(ch.isdigit() for ch in ocr_l) and _is_valid_recheck_text(ocr_l):
            est_w = min(lx1 - lx0, max(40, int(round(len(ocr_l.strip()) * max(10.0, ph * 0.62)))))
            return (ocr_l, [max(lx0, lx1 - est_w), ry0, est_w, ry1 - ry0])
    return ("", None)


def _revision_mentions_deleted(layout: dict[str, Any] | None, bnum: int) -> bool:
    rev = (layout or {}).get("revision_table") or {}
    rows = rev.get("rows") or []
    blob = " ".join(str(r) for r in rows).upper()
    if re.search(rf"\b(?:BALLOONS?|BUBBLES?|DIMS?|DIMENSIONS?)\s*{bnum}\b.*\b(?:REMOVED|DELETED|REDUNDANT|OBSOLETE)\b", blob):
        return True
    if "REMOVED DIMENSION" in blob or "REDUNDANT" in blob or "RENUMBERED" in blob:
        return True
    return False


def _add_unique_flag(item: dict[str, Any], flag: str, msg: str) -> None:
    fl = list(item.get("validation_flags") or [])
    ms = list(item.get("validation_messages") or [])
    if flag not in fl:
        fl.append(flag)
    if msg not in ms:
        ms.append(msg)
    item["validation_flags"] = fl
    item["validation_messages"] = ms


def run_targeted_recheck(
    validated_result: dict[str, Any],
    gray: np.ndarray | None,
    layout: dict[str, Any] | None = None,
    tokens: Sequence[dict[str, Any]] | None = None,
    *,
    max_missing_checks: int = 12,
    max_dupe_checks: int = 12,
    attach_recovered_items: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Inspect the finished table for duplicate & missing balloon numbers and recheck ONLY those items."""
    tok_list = list(tokens or [])
    all_chars = list(validated_result.get("characteristics") or [])
    all_notes = list(validated_result.get("notes") or [])
    all_refs = list(validated_result.get("reference_items") or [])
    all_balloons = list(validated_result.get("balloons") or [])

    active_rows = [it for it in (all_chars + all_refs + all_notes) if not it.get("in_ignored_view")]
    by_bnum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bnum_int: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for it in active_rows:
        # Include ALL shared balloon numbers on an item (balloon_numbers), not only the primary scalar,
        # so shared-callout balloons are never falsely treated as missing and turned into duplicate recheck notes.
        raw_bns = it.get("balloon_numbers")
        bns_list = list(raw_bns) if isinstance(raw_bns, list) and raw_bns else ([it.get("balloon_number")] if it.get("balloon_number") is not None else [])
        seen_keys: set[str] = set()
        for bn in bns_list:
            if bn is None or str(bn).strip() in ("", "REF"):
                continue
            key = str(bn).strip()
            if key in seen_keys:
                continue
            seen_keys.add(key)
            by_bnum[key].append(it)
            bi = _base_int(bn)
            if bi is not None:
                by_bnum_int[bi].append(it)

    # Also record balloon_bbox positions for existing detected pills so neighbors guide tight ROI searches
    known_pill_by_int: dict[int, list[float]] = {}
    for b in all_balloons:
        bi = _base_int(b.get("balloon_number"))
        bb = b.get("bbox")
        if bi is not None and isinstance(bb, (list, tuple)) and len(bb) >= 4:
            known_pill_by_int[bi] = [float(v) for v in bb[:4]]
    for bi, items_b in by_bnum_int.items():
        if bi not in known_pill_by_int:
            bb = items_b[0].get("balloon_bbox")
            if isinstance(bb, (list, tuple)) and len(bb) >= 4:
                known_pill_by_int[bi] = [float(v) for v in bb[:4]]

    summary: dict[str, Any] = {
        "enabled": True,
        "duplicates_checked": 0,
        "duplicates_disambiguated": 0,
        "missing_checked": 0,
        "missing_recovered": 0,
        "missing_not_found": 0,
        "details": [],
    }

    # --- 1. TARGETED DUPLICATE RECHECK ---
    dupe_keys = sorted([k for k, v in by_bnum.items() if len(v) > 1])[:max_dupe_checks]
    for dk in dupe_keys:
        grp = by_bnum[dk]
        summary["duplicates_checked"] += 1
        readings: list[dict[str, Any]] = []
        same_pill = False
        if len(grp) >= 2:
            bb0, bb1 = grp[0].get("balloon_bbox"), grp[1].get("balloon_bbox")
            if bb0 and bb1 and _bbox_iou_xywh(bb0, bb1) >= 0.45:
                same_pill = True

        for it in grp:
            pbb = it.get("balloon_bbox")
            ocr_txt, ocr_conf = ("", 0.0)
            if gray is not None and isinstance(pbb, (list, tuple)) and len(pbb) >= 4:
                ocr_txt, ocr_conf = _upscaled_ocr_text(gray, pbb, pad=6, scale=3.5)
            norm_r = _norm_num_token(ocr_txt)
            norm_dk = _norm_num_token(dk)
            readings.append({"id": it.get("id"), "raw_ocr": ocr_txt, "conf": ocr_conf, "norm": norm_r, "differs": bool(norm_r and norm_r != norm_dk and re.fullmatch(r"\d{1,3}[A-Z]?", norm_r))})
            it["needs_review"] = True
            if same_pill:
                _add_unique_flag(it, "duplicate_same_pill", f"Duplicate #{dk}: multiple table rows share the exact same balloon badge — verify which feature owns #{dk}.")
            elif ocr_txt and norm_r and norm_r != norm_dk and re.fullmatch(r"\d{1,3}[A-Z]?", norm_r):
                it["recheck_suggested_balloon"] = norm_r
                it["recheck_ocr_reading"] = ocr_txt
                _add_unique_flag(
                    it,
                    "duplicate_balloon_misread",
                    f"Targeted crop re-read of duplicate #{dk} read '{ocr_txt}' (conf={ocr_conf:.2f}) — suggest verifying as #{norm_r}.",
                )
                summary["duplicates_disambiguated"] += 1
            else:
                _add_unique_flag(it, "duplicate_balloon", f"Duplicate balloon #{dk} confirmed across distinct items — verify against drawing.")

        summary["details"].append({"kind": "duplicate", "balloon": dk, "same_pill": same_pill, "readings": readings})

    # --- 2. TARGETED MISSING GAP & TAIL RECHECK ---
    missing_targets = sorted(
        set(int(x) for x in (validated_result.get("missing_balloons") or []))
        | set(int(x) for x in (validated_result.get("missing_tail_balloons") or []))
    )
    # Recompute dynamically if list wasn't pre-populated
    if not missing_targets and len(by_bnum_int) >= 2:
        mx = max(by_bnum_int.keys())
        missing_targets = [n for n in range(1, mx) if n not in by_bnum_int]
    missing_targets = [m for m in missing_targets if m not in by_bnum_int][:max_missing_checks]

    rev_bb = ((layout or {}).get("revision_table") or {}).get("bbox")
    existing_pill_bbs = list(known_pill_by_int.values())
    ref_pw = float(np.median([b[2] for b in existing_pill_bbs])) if existing_pill_bbs else 110.0
    ref_ph = float(np.median([b[3] for b in existing_pill_bbs])) if existing_pill_bbs else 46.0

    for target_n in missing_targets:
        summary["missing_checked"] += 1
        target_s = str(target_n)
        found_pill_bb: list[int] | None = None
        found_via: str | None = None

        # Step A: unlinked existing balloon detections
        for b in all_balloons:
            if b.get("linked_to_id"):
                continue
            bb = b.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) < 4:
                continue
            if _base_int(b.get("balloon_number")) == target_n or _norm_num_token(str(b.get("text") or "")) == target_s:
                found_pill_bb = [int(round(float(v))) for v in bb[:4]]
                found_via = "unlinked_balloon"
                break

        # Step B: already-extracted tokens outside the revision table
        if found_pill_bb is None and tok_list:
            for t in tok_list:
                tb = t.get("bbox")
                txt = str(t.get("text") or "").strip()
                if not txt or not isinstance(tb, (list, tuple)) or len(tb) < 4:
                    continue
                if float(tb[2]) > max(180.0, ref_pw * 1.6) or float(tb[3]) > max(90.0, ref_ph * 1.6):
                    continue
                tcx, tcy = float(tb[0]) + float(tb[2]) * 0.5, float(tb[1]) + float(tb[3]) * 0.5
                if rev_bb and _pt_in_box(tcx, tcy, rev_bb, pad=4.0):
                    continue
                # Avoid grabbing another already-used balloon or dimension digit (including narrow token inside full pill)
                if any(_bbox_iou_xywh(tb, eb) >= 0.40 or _pt_in_box(tcx, tcy, eb, pad=2.0) for eb in existing_pill_bbs):
                    continue
                exact_ok = txt == target_s
                lookalike_ok = (len(txt) == len(target_s) and _norm_num_token(txt) == target_s and re.fullmatch(r"[0-9A-Za-z|]+", txt))
                if not (exact_ok or lookalike_ok):
                    continue
                # Verify it sits inside a small pill-like contour OR vertically aligned with neighbor N-1 / N+1!
                prev_bb = known_pill_by_int.get(target_n - 1)
                next_bb = known_pill_by_int.get(target_n + 1)
                aligned_neighbor = False
                for nb in (prev_bb, next_bb):
                    if nb is not None:
                        ncx, ncy = nb[0] + nb[2] * 0.5, nb[1] + nb[3] * 0.5
                        if abs(tcx - ncx) <= max(120.0, ref_pw * 1.4) and 10.0 <= abs(tcy - ncy) <= max(240.0, ref_ph * 5.0):
                            aligned_neighbor = True
                            break
                if exact_ok and aligned_neighbor:
                    found_pill_bb = [int(round(float(v))) for v in tb[:4]]
                    found_via = "token_neighbor_aligned"
                    break

        # Step C: tight pill-contour crop OCR strictly near neighbor N-1 / N+1 (catches tail #21, #22!)
        if found_pill_bb is None and gray is not None:
            H, W = gray.shape[:2]
            prev_bb = known_pill_by_int.get(target_n - 1)
            next_bb = known_pill_by_int.get(target_n + 1)
            search_rois: list[tuple[int, int, int, int]] = []
            if prev_bb is not None:
                px, py, pw, ph = prev_bb
                search_rois.append((int(px - ref_pw * 0.8), int(py + ph * 0.5), int(px + pw + ref_pw * 0.8), int(min(H, py + ph * 4.5))))
            if next_bb is not None:
                nx, ny, nw, nh = next_bb
                search_rois.append((int(nx - ref_pw * 0.8), int(max(0, ny - ref_ph * 4.0)), int(nx + nw + ref_pw * 0.8), int(ny + nh * 0.5)))

            for roi in search_rois:
                cands = _find_pill_contours_in_roi(gray, roi, ref_pw, ref_ph)
                for cb in cands:
                    if any(_bbox_iou_xywh(cb, eb) >= 0.40 for eb in existing_pill_bbs):
                        continue
                    ocr_t, ocr_c = _upscaled_ocr_text(gray, cb, pad=3, scale=3.5)
                    if ocr_t and _norm_num_token(ocr_t) == target_s and ocr_c >= 0.45:
                        found_pill_bb = cb
                        found_via = f"neighbor_pill_crop_ocr({ocr_c:.2f})"
                        break
                if found_pill_bb is not None:
                    break

        if found_pill_bb is None:
            may_be_deleted = _revision_mentions_deleted(layout, target_n)
            hint = "possible_deleted_on_drawing" if may_be_deleted else "not_found_verify_manually"
            summary["missing_not_found"] += 1
            summary["details"].append({"kind": "missing", "balloon": target_n, "status": "not_found", "hint": hint})
            continue

        # Recovered pill location — attach nearest unballooned characteristic OR read text right of pill
        existing_pill_bbs.append([float(v) for v in found_pill_bb])
        known_pill_by_int[target_n] = [float(v) for v in found_pill_bb]
        pcx = found_pill_bb[0] + found_pill_bb[2] * 0.5
        pcy = found_pill_bb[1] + found_pill_bb[3] * 0.5

        linked_existing: dict[str, Any] | None = None
        best_dist = float("inf")
        for it in all_chars:
            if it.get("balloon_number") is not None or it.get("in_ignored_view"):
                continue
            ib = it.get("bbox")
            if not isinstance(ib, (list, tuple)) or len(ib) < 4:
                continue
            icx, icy = float(ib[0]) + float(ib[2]) * 0.5, float(ib[1]) + float(ib[3]) * 0.5
            d = math.hypot(icx - pcx, icy - pcy)
            if d <= 240.0 and d < best_dist:
                best_dist = d
                linked_existing = it

        if attach_recovered_items and linked_existing is not None:
            linked_existing["balloon_number"] = target_n
            linked_existing["balloon_numbers"] = [target_n]
            linked_existing["balloon_source"] = "targeted_recheck"
            linked_existing["balloon_bbox"] = found_pill_bb
            linked_existing["needs_review"] = True
            _add_unique_flag(
                linked_existing,
                "targeted_recheck_candidate",
                f"Recovered missing balloon #{target_n} via {found_via} — verify match & value.",
            )
            summary["missing_recovered"] += 1
            summary["details"].append(
                {"kind": "missing", "balloon": target_n, "status": "recovered_linked", "via": found_via, "text": linked_existing.get("text"), "balloon_bbox": found_pill_bb}
            )
        elif attach_recovered_items and gray is not None:
            # Skip fabricating duplicate notes for balloons that are already linked to an existing item
            if any(
                b.get("linked_to_id") and _base_int(b.get("balloon_number")) == target_n
                for b in all_balloons
            ):
                continue
            _excl_rc = [
                eb for eb in (
                    ((layout or {}).get("revision_table") or {}).get("bbox"),
                    ((layout or {}).get("title_block") or {}).get("bbox"),
                )
                if isinstance(eb, (list, tuple)) and len(eb) >= 4
            ]
            note_txt, text_bb = _read_note_line_right_of_pill(gray, found_pill_bb, tok_list, excluded_boxes=_excl_rc)
            # Reject recovered snippets that contain a revision-circle code or duplicate a view header
            if note_txt and re.search(r"\(\s*[A-HJ-Z]0\d\s*\)", note_txt, re.I):
                note_txt = ""
            if note_txt:
                rec_id = f"recheck_b{target_n}"
                new_item: dict[str, Any] = {
                    "id": rec_id,
                    "cls": "note",
                    "bbox": text_bb or found_pill_bb,
                    "balloon_bbox": found_pill_bb,
                    "balloon_number": target_n,
                    "balloon_numbers": [target_n],
                    "balloon_source": "targeted_recheck",
                    "association_method": found_via,
                    "text": note_txt,
                    "original_value": note_txt,
                    "confidence": 0.72,
                    "needs_review": True,
                    "validation_flags": ["targeted_recheck_candidate"],
                    "validation_messages": [f"Recovered missing balloon #{target_n} via {found_via} — verify text & type."],
                    "parsed": {"note_number": target_n},
                }
                all_notes.append(new_item)
                validated_result["notes"] = all_notes
                if isinstance(validated_result.get("all_items"), list):
                    validated_result["all_items"].append(new_item)
                summary["missing_recovered"] += 1
                summary["details"].append(
                    {"kind": "missing", "balloon": target_n, "status": "recovered_note", "via": found_via, "text": note_txt, "balloon_bbox": found_pill_bb}
                )
            else:
                summary["missing_not_found"] += 1
                summary["details"].append({"kind": "missing", "balloon": target_n, "status": "pill_found_no_text", "via": found_via, "balloon_bbox": found_pill_bb})
        else:
            summary["details"].append({"kind": "missing", "balloon": target_n, "status": "pill_found", "via": found_via, "balloon_bbox": found_pill_bb})

    # Update remaining missing lists only for items actually recovered
    recovered_ints = {
        int(d["balloon"])
        for d in summary["details"]
        if d.get("kind") == "missing" and d.get("status") in ("recovered_linked", "recovered_note")
    }
    if recovered_ints:
        validated_result["missing_balloons"] = [m for m in (validated_result.get("missing_balloons") or []) if int(m) not in recovered_ints]
        validated_result["missing_tail_balloons"] = [m for m in (validated_result.get("missing_tail_balloons") or []) if int(m) not in recovered_ints]

    validated_result["targeted_recheck"] = summary
    return validated_result, summary
