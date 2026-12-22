"""Zero-cost dual-channel crop verification for flagged/rotated/FCF callouts.

Uses ONLY free Apache 2.0 / built-in engines already installed locally:
- Channel A: primary pipeline reading (RapidOCR / vector text)
- Channel B: upright-rotated + border-stripped crop re-read via RapidOCR (rec/det)
  and optional lazy EasyOCR secondary engine on small flagged crops.

Zero cloud API calls, zero paid licenses, strict zero-guess consensus:
disagreements are NEVER silently overwritten — they are recorded on the item
and flagged ``ocr_channel_conflict`` for human review.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_EASY_READER: Any = None
_EASY_INIT_FAILED = False


def _strip_box_borders(crop_gray: np.ndarray) -> np.ndarray:
    """Erase thin long horizontal/vertical Feature Control Frame lines so '|' stops reading as '1' or ']'."""
    if crop_gray is None or crop_gray.size == 0:
        return crop_gray
    h, w = crop_gray.shape[:2]
    _, inv = cv2.threshold(crop_gray, 200, 255, cv2.THRESH_BINARY_INV)
    h_k = max(18, int(w * 0.45))
    v_k = max(14, int(h * 0.65))
    h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_k, 1)))
    v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_k)))
    # Dilate slightly to remove anti-aliased edge fringes around border lines
    mask = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    cleaned = crop_gray.copy()
    cleaned[mask > 0] = 255
    return cleaned


def _prepare_crop(gray: np.ndarray, bbox: list[float], pad: int = 6, strip_borders: bool = False) -> np.ndarray | None:
    h, w = gray.shape[:2]
    x0 = max(0, int(round(bbox[0])) - pad)
    y0 = max(0, int(round(bbox[1])) - pad)
    x1 = min(w, int(round(bbox[0] + bbox[2])) + pad)
    y1 = min(h, int(round(bbox[1] + bbox[3])) + pad)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    sub = gray[y0:y1, x0:x1].copy()
    if strip_borders:
        sub = _strip_box_borders(sub)
    # Upscale small crops to >= 64 px height for sharper recognition on tiny tolerances/superscripts
    sh, sw = sub.shape[:2]
    scale = max(1.0, min(4.0, 64.0 / float(max(1, min(sh, sw)))))
    if scale > 1.05:
        sub = cv2.resize(sub, (int(round(sw * scale)), int(round(sh * scale))), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(sub, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


def _norm_nums(text: str) -> list[float]:
    t = str(text or "").replace(",", ".").replace("Ø", " ").replace("ø", " ")
    vals: list[float] = []
    for m in re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?|\.\d+", t):
        try:
            vals.append(float(m))
        except ValueError:
            pass
    return vals


def _get_easyocr_reader() -> Any:
    global _EASY_READER, _EASY_INIT_FAILED
    if _EASY_INIT_FAILED:
        return None
    if _EASY_READER is None:
        try:
            import easyocr  # type: ignore

            _EASY_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
        except Exception as exc:
            logger.debug("EasyOCR secondary channel unavailable: %s", exc)
            _EASY_INIT_FAILED = True
            return None
    return _EASY_READER


def read_crop_channel_b(
    gray: np.ndarray,
    bbox: list[float],
    *,
    is_gdt_or_fcf: bool = False,
    allow_easyocr: bool = False,
) -> dict[str, Any]:
    """Read a single flagged/rotated/FCF crop via border-stripped multi-angle free OCR."""
    base = _prepare_crop(gray, bbox, pad=8, strip_borders=is_gdt_or_fcf)
    if base is None:
        return {"ok": False, "text": "", "confidence": 0.0, "engine": "none", "orientation_deg": 0}

    candidates: list[tuple[int, np.ndarray]] = [(0, base)]
    bw_ratio = (bbox[3] / max(1.0, bbox[2])) if len(bbox) >= 4 else 1.0
    if bw_ratio >= 1.15:
        # Tall vertical box — test 90° CW and 270° CW upright rotations!
        candidates.append((90, cv2.rotate(base, cv2.ROTATE_90_CLOCKWISE)))
        candidates.append((270, cv2.rotate(base, cv2.ROTATE_90_COUNTERCLOCKWISE)))

    best = {"ok": False, "text": "", "confidence": 0.0, "engine": "none", "orientation_deg": 0}

    # Try RapidOCR first (fast ONNX Apache 2.0)
    try:
        from inspection.ingest import _run_rapidocr

        for deg, img in candidates:
            toks = _run_rapidocr(img, page=1)
            if not toks:
                continue
            txt = " ".join(str(t.get("text") or "").strip() for t in toks if str(t.get("text") or "").strip())
            conf = max(float(t.get("confidence", 0.0) or 0.0) for t in toks)
            score = conf * (1.15 if any(ch.isdigit() for ch in txt) else 0.8)
            best_score = best["confidence"] * (1.15 if any(ch.isdigit() for ch in best["text"]) else 0.8)
            if txt and score > best_score:
                best = {
                    "ok": True,
                    "text": txt,
                    "confidence": round(conf, 4),
                    "engine": "rapidocr_border_strip" if is_gdt_or_fcf else "rapidocr_rotated_crop",
                    "orientation_deg": deg,
                }
    except Exception as exc:
        logger.debug("RapidOCR crop channel B failed: %s", exc)

    # Optional independent Apache 2.0 EasyOCR cross-check (only when explicitly enabled & crop is small)
    if allow_easyocr:
        reader = _get_easyocr_reader()
        if reader is not None:
            try:
                # Choose best-oriented candidate so EasyOCR doesn't triple CPU time
                chosen_deg, chosen_img = next(((d, im) for d, im in candidates if d == best["orientation_deg"]), candidates[0])
                res = reader.readtext(chosen_img, detail=1, paragraph=False)
                if res:
                    txt = " ".join(str(r[1]).strip() for r in res if str(r[1]).strip())
                    conf = float(max(r[2] for r in res))
                    if txt:
                        best["secondary_text"] = txt
                        best["secondary_conf"] = round(conf, 4)
                        best["secondary_engine"] = "easyocr"
                        if not best["ok"]:
                            best = {
                                "ok": True,
                                "text": txt,
                                "confidence": round(conf, 4),
                                "engine": "easyocr",
                                "orientation_deg": chosen_deg,
                                "secondary_text": txt,
                                "secondary_conf": round(conf, 4),
                                "secondary_engine": "easyocr",
                            }
            except Exception as exc:
                logger.debug("EasyOCR crop check failed: %s", exc)

    return best


def verify_flagged_crops_free(
    validated_result: dict[str, Any],
    gray: np.ndarray | None,
    *,
    max_crops: int = 16,
    allow_easyocr: bool = False,
) -> dict[str, Any]:
    """Run zero-cost Channel B verification on suspect / rotated / low-confidence characteristics.

    Never auto-overwrites values — attaches ``channel_b_reading`` and flags
    ``ocr_channel_conflict`` when Channel A and Channel B numeric values disagree.
    """
    summary = {"checked": 0, "agreed": 0, "conflicts": 0, "engine_used": "free_local_ocr"}
    if gray is None or getattr(gray, "size", 0) == 0:
        return summary

    chars = list(validated_result.get("characteristics") or [])
    suspect_flags = {
        "unrecognised_gdt_symbol",
        "gdt_symbol_unverified",
        "fcf_border_digit_suspect",
        "angle_quote_confusion",
        "unit_mismatch_with_drawing",
        "tolerance_exceeds_nominal",
        "invalid_limits",
        "non_positive_nominal",
    }

    for it in chars:
        if summary["checked"] >= max_crops:
            break
        if it.get("in_ignored_view"):
            continue
        bb = it.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) < 4:
            continue
        flags = set(str(f) for f in (it.get("validation_flags") or []))
        conf = float(it.get("confidence", 0.9) or 0.9)
        is_tall = float(bb[3]) >= float(bb[2]) * 1.15
        is_gdt = it.get("cls") == "gdt_frame"
        src_l = str(it.get("source") or "").lower()
        # NEVER challenge exact vector PDF text (pymupdf/dxf) with noisy raster crop OCR!
        is_exact_vector_item = ("pymupdf" in src_l or "pdf" in src_l or "vector" in src_l or "dxf" in src_l) and "ocr" not in src_l
        if is_exact_vector_item and not (flags & {"fcf_border_digit_suspect", "unrecognised_gdt_symbol"}):
            continue
        if not (flags & suspect_flags) and conf >= 0.80 and not is_tall and not is_gdt:
            continue

        ch_b = read_crop_channel_b(gray, list(bb[:4]), is_gdt_or_fcf=is_gdt, allow_easyocr=allow_easyocr)
        summary["checked"] += 1
        if not ch_b.get("ok"):
            continue
        it["channel_a_text"] = str(it.get("original_value") or it.get("text") or "")
        it["channel_b_reading"] = ch_b

        nums_a = _norm_nums(it["channel_a_text"])
        nums_b = _norm_nums(ch_b["text"])
        ch_b_conf = float(ch_b.get("confidence", 0.0) or 0.0)
        if nums_a and nums_b:
            same = abs(nums_a[0] - nums_b[0]) <= 0.011 and len(nums_a) == len(nums_b)
            if same:
                it["ocr_consensus"] = "agree"
                summary["agreed"] += 1
            elif ch_b_conf < 0.72 and not is_gdt:
                # Low-confidence crop re-read shouldn't trigger bogus conflict alarms on clear primary reads
                it["ocr_consensus"] = "single_channel"
            else:
                it["ocr_consensus"] = "conflict"
                it["needs_review"] = True
                fl = list(it.get("validation_flags") or [])
                ms = list(it.get("validation_messages") or [])
                if "ocr_channel_conflict" not in fl:
                    fl.append("ocr_channel_conflict")
                msg = f"Channel B ({ch_b['engine']}, {ch_b['orientation_deg']}°) read '{ch_b['text']}' vs '{it['channel_a_text']}' — verify manually."
                if msg not in ms:
                    ms.append(msg)
                it["validation_flags"] = fl
                it["validation_messages"] = ms
                summary["conflicts"] += 1
        else:
            it["ocr_consensus"] = "single_channel"

    validated_result["free_ocr_crosscheck"] = summary
    return summary
