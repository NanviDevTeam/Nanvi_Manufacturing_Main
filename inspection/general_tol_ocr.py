"""Zero-cost OCR recovery for vector-stroked general tolerance tables in title blocks.

Many CAD PDFs (e.g. Gates Pro/E exports) store labels like '0 PLACE', '1 PLACE', '2 PLACE',
'ANGLE' as selectable text, while drawing the actual tolerance values ('±1', '±0.5', '±0.25',
'±2°') as vector strokes with no text layer. This module crops that block and runs local
RapidOCR (Apache 2.0, $0) to recover exact numeric decimal-place & angular tolerances.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _normalize_gt_ocr_text(raw: str) -> str:
    t = str(raw or "").strip()
    t = t.replace("OPLACE", "0 PLACE").replace("O PLACE", "0 PLACE")
    t = t.replace("IPLACE", "1 PLACE").replace("lPLACE", "1 PLACE").replace("|PLACE", "1 PLACE")
    t = t.replace("士", "±").replace("＋", "+").replace("−", "-").replace("–", "-")
    t = t.replace("+/-", "±").replace("+-", "±")
    return " ".join(t.split())


def parse_tolerance_block_tokens(ocr_tokens: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
    """Pair '0 PLACE' / '1 PLACE' / '2 PLACE' / 'ANGLE' headers with the '±X' value directly below each header."""
    if not ocr_tokens:
        return None
    norm_toks: list[dict[str, Any]] = []
    for t in ocr_tokens:
        bb = t.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) < 4:
            continue
        txt = _normalize_gt_ocr_text(str(t.get("text") or ""))
        if not txt:
            continue
        norm_toks.append({"text": txt, "bbox": [float(v) for v in bb[:4]]})

    headers: list[tuple[str, list[float]]] = []
    values: list[tuple[float, list[float]]] = []

    for i, t in enumerate(norm_toks):
        txt_u = t["text"].upper()
        bb = t["bbox"]
        # Header patterns (either merged '0 PLACE' / '4 PLACE' / 'DEC' / '.XX' or adjacent '0' + 'PLACE')
        m_p = re.fullmatch(r"([0-4])\s*(?:PLACES?|DEC(?:IMAL)?S?)", txt_u)
        if m_p:
            headers.append((m_p.group(1), bb))
            continue
        m_x = re.fullmatch(r"(\.X+|X(?:\.X+)?)", txt_u)
        if m_x:
            fmt_x = m_x.group(1)
            dec_x = len(fmt_x.split(".", 1)[1]) if "." in fmt_x else 0
            if 0 <= dec_x <= 4:
                headers.append((str(dec_x), bb))
                continue
        if txt_u in ("0", "1", "2", "3", "4") and i + 1 < len(norm_toks) and norm_toks[i + 1]["text"].upper().startswith(("PLACE", "DEC")):
            nbb = norm_toks[i + 1]["bbox"]
            if abs(nbb[1] - bb[1]) <= max(12.0, bb[3] * 0.7):
                headers.append((txt_u, [bb[0], bb[1], (nbb[0] + nbb[2]) - bb[0], max(bb[3], nbb[3])]))
                continue
        if txt_u.startswith(("ANGLE", "ANGULAR", "WINKEL")):
            headers.append(("ANGLE", bb))
            continue

        # Value patterns ('±1', '± 0.25', '±.005', '±2°', or lone '0.5'/'.005' right after '±')
        m_v = re.fullmatch(r"±\s*(\d+(?:\.\d+)?|\.\d+)\s*°?", txt_u)
        if m_v:
            values.append((float(m_v.group(1)), bb))
        elif txt_u == "±" and i + 1 < len(norm_toks):
            nxt = norm_toks[i + 1]
            m_nv = re.fullmatch(r"(\d+(?:\.\d+)?|\.\d+)\s*°?", nxt["text"].upper())
            if m_nv and abs(nxt["bbox"][1] - bb[1]) <= max(14.0, bb[3] * 0.8):
                values.append((float(m_nv.group(1)), nxt["bbox"]))

    if not headers or not values:
        return None

    place_tols: dict[int, float] = {}
    ang_tol: float | None = None
    used_v: set[int] = set()
    for h_key, hbb in headers:
        hcx = hbb[0] + hbb[2] * 0.5
        h_bot = hbb[1] + hbb[3]
        best_i = None
        best_score = float("inf")
        for vi, (val, vbb) in enumerate(values):
            if vi in used_v:
                continue
            vcx = vbb[0] + vbb[2] * 0.5
            dy = vbb[1] - h_bot
            dx = abs(vcx - hcx)
            if -8.0 <= dy <= max(55.0, hbb[3] * 2.5) and dx <= max(90.0, hbb[2] * 1.1):
                score = abs(dy) + 1.5 * dx
                if score < best_score:
                    best_score = score
                    best_i = vi
        if best_i is None:
            continue
        used_v.add(best_i)
        matched_val = values[best_i][0]
        if h_key == "ANGLE":
            ang_tol = matched_val
        else:
            place_tols[int(h_key)] = matched_val

    if not place_tols and ang_tol is None:
        return None

    parts = [f"{k} PLACE ±{place_tols[k]:g}" for k in sorted(place_tols)]
    if ang_tol is not None:
        parts.append(f"ANGLE ±{ang_tol:g}°")
    return {
        "standard": "Decimal Place General Tolerance",
        "iso_class": None,
        "place_tolerances": {str(k): v for k, v in place_tols.items()},
        "angular_tolerance": ang_tol,
        "raw_text": " ; ".join(parts),
        "source": "rapidocr_gen_tol_crop",
    }


def recover_general_tolerance_from_image(
    gray: np.ndarray | None,
    layout: dict[str, Any] | None,
    tokens: Sequence[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Locate 'UNLESS OTHERWISE SPECIFIED / PLACE' in the title block and OCR its vector-stroked values."""
    if gray is None or getattr(gray, "size", 0) == 0 or not tokens:
        return None
    H, W = gray.shape[:2]
    tb = (layout or {}).get("title_block") or {}
    tbb = tb.get("bbox")
    tb_x0, tb_y0, tb_x1, tb_y1 = (
        (int(tbb[0]), int(tbb[1]), int(tbb[0] + tbb[2]), int(tbb[1] + tbb[3]))
        if (isinstance(tbb, (list, tuple)) and len(tbb) >= 4)
        else (int(0.30 * W), int(0.65 * H), W, H)
    )

    anchor_boxes: list[list[float]] = []
    for t in tokens:
        txt_u = str(t.get("text") or "").upper()
        bb = t.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) < 4:
            continue
        cx, cy = float(bb[0]) + float(bb[2]) * 0.5, float(bb[1]) + float(bb[3]) * 0.5
        if not (tb_x0 - 20 <= cx <= tb_x1 + 20 and tb_y0 - 20 <= cy <= tb_y1 + 20):
            continue
        if any(k in txt_u for k in ("UNLESS", "TOLERANCE", "PLACE", "ANGLE")):
            if txt_u != "PROJECTION":
                anchor_boxes.append([float(v) for v in bb[:4]])

    if len(anchor_boxes) < 3:
        return None

    ax0 = max(0, int(min(b[0] for b in anchor_boxes)) - 30)
    ay0 = max(0, int(min(b[1] for b in anchor_boxes)) - 14)
    ax1 = min(W, int(max(b[0] + b[2] for b in anchor_boxes)) + 90)
    ay1 = min(H, int(max(b[1] + b[3] for b in anchor_boxes)) + 90)
    if ax1 - ax0 < 80 or ay1 - ay0 < 60:
        return None

    try:
        from inspection.ingest import _run_rapidocr

        crop = gray[ay0:ay1, ax0:ax1]
        ocr_toks = _run_rapidocr(crop, page=1)
        return parse_tolerance_block_tokens(ocr_toks)
    except Exception as exc:
        logger.debug("General tolerance OCR crop skipped: %s", exc)
        return None
