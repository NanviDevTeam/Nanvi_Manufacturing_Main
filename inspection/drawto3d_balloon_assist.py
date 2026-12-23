"""DrawTo3D precision boost & cross-check layer for Nanvi's ballooning pipeline.

Strictly additive and cross-platform:
- Keeps GD&T frames, surface finish (Ra/Rz), notes, revision tables, and balloons untouched.
- Uses DrawTo3D's exact `core.analysis.dim_parse` (`normalise`, `parse_dim_text`,
  `collect_dimensions`) and cached `drawto3d_engine.load_document()` (PDF vector `rawdict`,
  DXF entities, and Windows offline `Windows.Media.Ocr` on scans when available).
- Boosts confidence on exact agreement, flags `needs_review=True` on disagreements or
  missed vector `Ø` symbols, recovers unparsed dimensions, and reports any DrawTo3D-found
  callouts missing from the ballooning output.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional

from inspection import drawto3d_engine

logger = logging.getLogger(__name__)

_SKIP_CLASSES = {
    "balloon",
    "note",
    "datum_label",
    "title_block",
    "revision_table",
    "gdt",
    "gdt_frame",
    "fcf",
    "surface_finish",
    "roughness",
}


def _should_skip_item(item: dict[str, Any]) -> bool:
    cls_name = str(item.get("cls") or item.get("category") or "").strip().lower()
    if cls_name in _SKIP_CLASSES:
        return True
    if any(k in cls_name for k in ("gdt", "fcf", "surface", "rough", "note", "balloon", "datum", "title", "revision")):
        return True
    return False


def _norm_type(kind_val: str) -> str:
    k = str(kind_val or "").lower()
    if k == "diameter":
        return "diameter"
    if k == "radius":
        return "radius"
    if k == "chamfer":
        return "chamfer"
    if k == "angle":
        return "angle"
    if k == "thread":
        return "thread"
    return "linear"


def _item_center_norm(item: dict[str, Any], img_w: float, img_h: float) -> Optional[tuple[float, float]]:
    bb = item.get("bbox")
    if not isinstance(bb, (list, tuple)) or len(bb) < 4 or img_w <= 0 or img_h <= 0:
        return None
    try:
        x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
    except (TypeError, ValueError):
        return None
    return (((x0 + x1) * 0.5) / img_w, ((y0 + y1) * 0.5) / img_h)


def _cand_center_norm(cand: Any, page_w_mm: float, page_h_mm: float) -> Optional[tuple[float, float]]:
    bb = getattr(cand, "bbox", None)
    if not bb or len(bb) < 4 or page_w_mm <= 0 or page_h_mm <= 0:
        return None
    return (((bb[0] + bb[2]) * 0.5) / page_w_mm, ((bb[1] + bb[3]) * 0.5) / page_h_mm)


def _values_agree(a: Optional[float], b: Optional[float], tol: float = 0.011) -> bool:
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def _parse_fallback_with_drawto3d(item: dict[str, Any], parse_dim_text: Any, normalise: Any, NotADimension: Any) -> bool:
    """Use DrawTo3D `normalise` + `parse_dim_text` to clean symbols and rescue unparsed/low-conf items."""
    raw = str(item.get("original_value") or item.get("raw_text") or item.get("text") or "").strip()
    if not raw:
        return False
    cleaned = normalise(raw)
    if cleaned and cleaned != raw and ("\x01#" in raw or "$" in raw or "⌀" in raw or "ø" in raw):
        item["d23_normalized_text"] = cleaned

    parsed = dict(item.get("parsed") or {})
    has_nominal = parsed.get("nominal") is not None
    conf = float(item.get("confidence") or 0.0)
    if has_nominal and conf >= 0.85:
        return False

    try:
        pd = parse_dim_text(cleaned)
    except NotADimension:
        return False
    if pd.value is None:
        return False

    if not has_nominal:
        parsed["nominal"] = round(float(pd.value), 6)
        parsed["type"] = _norm_type(pd.kind.value)
        parsed["qty"] = int(pd.multiplier or 1)
        parsed["is_reference"] = bool(pd.is_reference)
        if pd.upper is not None and pd.lower is not None:
            parsed["max"] = round(float(pd.upper), 6)
            parsed["min"] = round(float(pd.lower), 6)
            parsed["tol_plus"] = round(float(pd.upper - pd.value), 6)
            parsed["tol_minus"] = round(float(pd.value - pd.lower), 6)
        elif pd.limit_kind == "MIN":
            parsed["min"] = round(float(pd.value), 6)
        elif pd.limit_kind == "MAX":
            parsed["max"] = round(float(pd.value), 6)
        item["parsed"] = parsed
        item["d23_rescued_parse"] = True
        return True
    return False


_GDT_UNICODE = set("⊕⌰↗∥‖⊥⟂▱⏥⏤⎯⌭○◯∠◎⌯⌒⌓⌖")


def _bbox_iou_xywh(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = max(1e-6, a[2] * a[3] + b[2] * b[3] - inter)
    return inter / union


def _contains_gdt_symbol(text: str) -> bool:
    t = str(text or "")
    if any(ch in _GDT_UNICODE for ch in t):
        return True
    from inspection.drawing_patterns import SURFACE_FINISH_RE

    return bool(SURFACE_FINISH_RE.search(t))


def render_text_overlay_png(
    gray_image: Any,
    d23_tokens: list[dict[str, Any]],
    out_path: str | Path,
) -> Optional[Path]:
    """Draw every DrawTo3D-extracted text value cleanly above its detected box on the drawing sheet."""
    try:
        import cv2
        import numpy as np

        if gray_image is None or getattr(gray_image, "size", 0) == 0:
            return None
        canvas = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR) if gray_image.ndim == 2 else gray_image.copy()
        h, w = canvas.shape[:2]

        for tok in d23_tokens:
            txt = str(tok.get("text") or "").strip()
            bb = tok.get("bbox")
            if not txt or not bb or len(bb) < 4:
                continue
            x, y, bw, bh = int(round(bb[0])), int(round(bb[1])), max(1, int(round(bb[2]))), max(1, int(round(bb[3])))
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w - 1, x + bw), min(h - 1, y + bh)
            is_vec = "vector" in str(tok.get("source") or "")
            box_col = (200, 95, 16) if is_vec else (20, 120, 220)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), box_col, 1, cv2.LINE_AA)

            # Write the exact extracted value clearly above the detected region.
            ascii_lbl = txt.replace("Ø", "DIA ").replace("±", "+/-").replace("°", "deg")
            font_scale = max(0.32, min(0.55, h / 3200.0))
            (tw, th), _ = cv2.getTextSize(ascii_lbl, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            lx = max(2, min(w - tw - 6, x0))
            ly = y0 - 4 if y0 - th - 6 >= 0 else min(h - 4, y1 + th + 4)
            cv2.rectangle(canvas, (lx - 2, ly - th - 2), (lx + tw + 3, ly + 3), (255, 255, 255), -1)
            cv2.putText(canvas, ascii_lbl, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, font_scale, box_col, 1, cv2.LINE_AA)

        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(op), canvas)
        return op if op.is_file() else None
    except Exception as exc:
        logger.debug("DrawTo3D text overlay PNG skipped: %s", exc)
        return None


def prepass_override_tokens(
    drawing_path: str | Path,
    existing_tokens: list[dict[str, Any]],
    *,
    gray_image: Any = None,
    page_size: tuple[float, float] = (0.0, 0.0),
    overlay_path: Optional[str | Path] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run DrawTo3D full-sheet text extraction BEFORE ballooning and merge/override `pg.tokens`.

    - Vector PDF / DXF: DrawTo3D's exact `rawdict`/DXF text spans override noisy OCR tokens.
    - Windows scans: DrawTo3D's offline `Windows.Media.Ocr` + Ø/± shape-classified tokens
      upgrade low-confidence tokens and add any text spans RapidOCR missed.
    - Always preserves GD&T / surface finish tokens from the existing pipeline.
    - Optionally writes `drawto3d_text_overlay.png` with each extracted value drawn above its box.
    """
    info: dict[str, Any] = {
        "ok": False,
        "skipped": False,
        "source": None,
        "d23_spans": 0,
        "overridden_tokens": 0,
        "added_tokens": 0,
        "total_tokens": len(existing_tokens or []),
        "overlay_written": False,
    }
    if not drawto3d_engine.is_available():
        info["skipped"] = True
        info["reason"] = "DrawTo3D source directory not available"
        return list(existing_tokens or []), info

    dp = Path(drawing_path)
    if not dp.is_file():
        info["skipped"] = True
        info["reason"] = "Source drawing file not found"
        return list(existing_tokens or []), info

    try:
        doc = drawto3d_engine.load_document(dp)
        drawto3d_engine.ensure_drawto3d_loaded()
        from core.analysis.dim_parse import normalise
    except Exception as exc:
        logger.debug("DrawTo3D pre-pass skipped: %s", exc)
        info["skipped"] = True
        info["reason"] = str(exc)
        return list(existing_tokens or []), info

    if not doc.pages:
        info["ok"] = True
        return list(existing_tokens or []), info

    page = doc.pages[0]
    img_w = float(page_size[0] or (gray_image.shape[1] if gray_image is not None else 0.0))
    img_h = float(page_size[1] or (gray_image.shape[0] if gray_image is not None else 0.0))
    pg_w = float(page.width_mm or 0.0)
    pg_h = float(page.height_mm or 0.0)
    if img_w <= 0 or img_h <= 0 or pg_w <= 0 or pg_h <= 0:
        info["skipped"] = True
        info["reason"] = "Invalid page dimensions"
        return list(existing_tokens or []), info

    sx = img_w / pg_w
    sy = img_h / pg_h
    source_kind = getattr(getattr(doc, "source_kind", None), "value", "unknown")
    is_exact_vector = source_kind in ("pdf_vector", "dxf") and not getattr(page, "scanned", False)
    tok_source = "drawto3d_vector" if is_exact_vector else "drawto3d_windows_ocr"
    info["source"] = tok_source

    d23_tokens: list[dict[str, Any]] = []
    for sp in getattr(page, "texts", None) or []:
        raw_txt = str(getattr(sp, "text", "") or "").strip()
        if not raw_txt:
            continue
        # Decode CAD symbol-font artifacts (e.g. \x01# -> ±, $ -> °, ⌀/ø -> Ø) while preserving case if non-numeric.
        if "\x01#" in raw_txt or "$" in raw_txt or any(c in raw_txt for c in "⌀øΦφ"):
            clean_txt = normalise(raw_txt)
        else:
            clean_txt = " ".join(raw_txt.replace("−", "-").split())
        if not clean_txt:
            continue
        bx0, by0, bx1, by1 = [float(v) for v in sp.bbox]
        px0 = max(0.0, min(img_w - 1.0, bx0 * sx))
        py0 = max(0.0, min(img_h - 1.0, by0 * sy))
        px1 = max(px0 + 1.0, min(img_w, bx1 * sx))
        py1 = max(py0 + 1.0, min(img_h, by1 * sy))
        d23_tokens.append(
            {
                "text": clean_txt,
                "raw_text": raw_txt,
                "bbox": [int(round(px0)), int(round(py0)), max(1, int(round(px1 - px0))), max(1, int(round(py1 - py0)))],
                "confidence": 0.99 if is_exact_vector else 0.93,
                "conf": 0.99 if is_exact_vector else 0.93,
                "source": tok_source,
                "rotation": float(getattr(sp, "rotation_deg", 0.0) or 0.0),
            }
        )

    info["d23_spans"] = len(d23_tokens)
    if not d23_tokens:
        info["ok"] = True
        return list(existing_tokens or []), info

    # Merge/override existing tokens BEFORE detect_items / associate_characteristics run.
    merged: list[dict[str, Any]] = [dict(t) for t in (existing_tokens or [])]
    overridden = 0
    added = 0

    for dt in d23_tokens:
        db = dt["bbox"]
        dcx = db[0] + db[2] * 0.5
        dcy = db[1] + db[3] * 0.5
        best_idx: Optional[int] = None
        best_score = 0.0
        for idx, et in enumerate(merged):
            eb = et.get("bbox")
            if not isinstance(eb, (list, tuple)) or len(eb) < 4:
                continue
            eb_f = [float(v) for v in eb[:4]]
            iou = _bbox_iou_xywh(db, eb_f)
            center_in = (eb_f[0] - 3 <= dcx <= eb_f[0] + eb_f[2] + 3) and (eb_f[1] - 3 <= dcy <= eb_f[1] + eb_f[3] + 3)
            score = iou if iou > 0 else (0.25 if center_in else 0.0)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx is not None and best_score >= 0.25:
            et = merged[best_idx]
            existing_txt = str(et.get("text") or "").strip()
            raw_ec = et.get("confidence") if et.get("confidence") is not None else et.get("conf")
            existing_conf = float(raw_ec if raw_ec is not None else 0.85)
            # Never clobber GD&T / surface finish tokens with plain OCR text.
            if _contains_gdt_symbol(existing_txt) and not _contains_gdt_symbol(dt["text"]):
                continue
            if is_exact_vector or existing_conf < 0.88 or (existing_txt != dt["text"] and any(ch.isdigit() for ch in dt["text"])):
                if existing_txt != dt["text"]:
                    et["orig_ocr_text"] = existing_txt
                    et["text"] = dt["text"]
                    et["source"] = tok_source
                    et["confidence"] = max(existing_conf, dt["confidence"])
                    et["conf"] = et["confidence"]
                    et["d23_overridden"] = True
                    overridden += 1
        else:
            merged.append(dt)
            added += 1

    if overlay_path is not None and gray_image is not None:
        if render_text_overlay_png(gray_image, d23_tokens, overlay_path) is not None:
            info["overlay_written"] = True

    info["overridden_tokens"] = overridden
    info["added_tokens"] = added
    info["total_tokens"] = len(merged)
    info["ok"] = True
    return merged, info


def cross_check_ballooning(
    drawing_path: str | Path,
    val_result: dict[str, Any],
    *,
    page_size: tuple[float, float] = (0.0, 0.0),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run DrawTo3D's exact dimension extraction as a precision cross-check layer on ballooning results.

    Never fails ballooning: if DrawTo3D or Windows OCR is unavailable (e.g. Linux server),
    returns `(val_result, {"ok": False, "skipped": True, ...})` cleanly.
    """
    summary: dict[str, Any] = {
        "ok": False,
        "skipped": False,
        "engine_source": None,
        "d23_dimensions_count": 0,
        "verified_count": 0,
        "conflict_count": 0,
        "rescued_parse_count": 0,
        "symbol_upgraded_count": 0,
        "missing_callouts": [],
    }
    if not drawto3d_engine.is_available():
        summary["skipped"] = True
        summary["reason"] = "DrawTo3D source directory not available"
        return val_result, summary

    dp = Path(drawing_path)
    if not dp.is_file():
        summary["skipped"] = True
        summary["reason"] = "Source drawing file not found"
        return val_result, summary

    try:
        drawto3d_engine.ensure_drawto3d_loaded()
        from core.analysis.dim_parse import NotADimension, collect_dimensions, normalise, parse_dim_text
    except Exception as exc:
        summary["skipped"] = True
        summary["reason"] = f"DrawTo3D dim_parse import failed: {exc}"
        return val_result, summary

    # 1. Pure-text symbol normalization & parse rescue (fast, cross-platform, works on all OSes).
    chars = list(val_result.get("characteristics") or [])
    for item in chars:
        if _should_skip_item(item):
            continue
        if _parse_fallback_with_drawto3d(item, parse_dim_text, normalise, NotADimension):
            summary["rescued_parse_count"] += 1

    # 2. Spatial cross-check against DrawTo3D document extraction (cached PDF vector / DXF / Windows OCR).
    try:
        doc = drawto3d_engine.load_document(dp)
    except Exception as exc:
        # e.g. OcrUnavailable on Linux/Docker for raster scans — keep normalization rescue results cleanly.
        logger.debug("DrawTo3D balloon cross-check load_document skipped: %s", exc)
        summary["skipped"] = True
        summary["reason"] = str(exc)
        return val_result, summary

    if not doc.pages:
        summary["ok"] = True
        return val_result, summary

    page = doc.pages[0]
    source_kind = getattr(getattr(doc, "source_kind", None), "value", "unknown")
    is_exact_vector = source_kind in ("pdf_vector", "dxf") and not getattr(page, "scanned", False)
    summary["engine_source"] = "windows_ocr" if getattr(page, "scanned", False) else source_kind

    try:
        cands = collect_dimensions(page)
    except Exception as exc:
        logger.debug("DrawTo3D collect_dimensions failed: %s", exc)
        summary["skipped"] = True
        summary["reason"] = str(exc)
        return val_result, summary

    summary["d23_dimensions_count"] = len(cands)
    img_w, img_h = float(page_size[0] or 0.0), float(page_size[1] or 0.0)
    pg_w, pg_h = float(page.width_mm or 0.0), float(page.height_mm or 0.0)

    matched_cand_idx: set[int] = set()
    # Tighter matching on raster/Windows OCR avoids shifted-coordinate false matches (e.g. '23.9' -> '75.0').
    DIST_THRESH = 0.055 if is_exact_vector else 0.025
    tentative_pairs: list[tuple[dict[str, Any], int, Any, bool, bool]] = []

    for item in chars:
        if _should_skip_item(item):
            continue
        ic = _item_center_norm(item, img_w, img_h)
        parsed = item.get("parsed") or {}
        item_nom = parsed.get("nominal")
        try:
            item_nom_f = float(item_nom) if item_nom is not None else None
        except (TypeError, ValueError):
            item_nom_f = None

        best_i: Optional[int] = None
        best_dist = float("inf")
        if ic is not None:
            for ci, cand in enumerate(cands):
                cc = _cand_center_norm(cand, pg_w, pg_h)
                if cc is None:
                    continue
                dist = math.hypot(ic[0] - cc[0], ic[1] - cc[1])
                if dist < DIST_THRESH and dist < best_dist:
                    best_dist = dist
                    best_i = ci

        if best_i is None:
            continue

        cand = cands[best_i]
        pd = cand.parsed
        cand_val = float(pd.value) if pd.value is not None else None
        cand_kind = _norm_type(pd.kind.value)
        item_kind = _norm_type(parsed.get("type") or item.get("cls") or "linear")
        val_ok = _values_agree(item_nom_f, cand_val)
        dia_missed = cand_kind == "diameter" and item_kind == "linear" and val_ok
        tentative_pairs.append((item, best_i, cand, val_ok, dia_missed))

    # Sanity gate: if a non-vector OCR cross-check matched >=3 items and ZERO agree,
    # its coordinate frame is drifted/misaligned — do not pollute items with bogus conflicts!
    agreed_total = sum(1 for _, _, _, v_ok, _ in tentative_pairs if v_ok)
    if not is_exact_vector and len(tentative_pairs) >= 3 and agreed_total == 0:
        summary["skipped"] = True
        summary["ok"] = False
        summary["reason"] = f"DrawTo3D ({summary['engine_source']}) coordinate frame misaligned (0/{len(tentative_pairs)} agreed) — ignored to prevent false conflicts."
        val_result["drawto3d_crosscheck"] = summary
        return val_result, summary

    for item, best_i, cand, val_ok, dia_missed in tentative_pairs:
        matched_cand_idx.add(best_i)
        pd = cand.parsed
        cand_val = float(pd.value) if pd.value is not None else None
        parsed = item.get("parsed") or {}
        item_conf = float(item.get("confidence") or 0.8)
        item["d23_reading"] = cand.raw
        item["d23_source"] = summary["engine_source"]

        if val_ok and not dia_missed and not getattr(pd, "unclear", ""):
            item["d23_verified"] = True
            item["confidence"] = round(max(item_conf, 0.96 if is_exact_vector else 0.92), 3)
            summary["verified_count"] += 1
        elif dia_missed:
            # DrawTo3D caught a vector-drawn Ø symbol (or OCR Ø) that ballooning read as plain linear.
            if is_exact_vector:
                new_p = dict(parsed)
                new_p["type"] = "diameter"
                item["parsed"] = new_p
                item["d23_verified"] = True
                item["d23_symbol_upgraded"] = True
                summary["symbol_upgraded_count"] += 1
            else:
                item["d23_conflict"] = True
                item["needs_review"] = True
                summary["conflict_count"] += 1
                note = f"DrawTo3D ({summary['engine_source']}) detected diameter symbol: {cand.raw}"
                item["d23_note"] = note
        else:
            item["d23_conflict"] = True
            item["needs_review"] = True
            item["confidence"] = round(min(item_conf, 0.65), 3)
            summary["conflict_count"] += 1
            reason_parts = [f"DrawTo3D ({summary['engine_source']}) read '{cand.raw}'"]
            if getattr(pd, "unclear", ""):
                reason_parts.append(f"({pd.unclear})")
            item["d23_note"] = " ".join(reason_parts) + " — verify against drawing."
            if is_exact_vector and cand_val is not None:
                item["d23_vector_value"] = round(cand_val, 6)

    # Surface clear DrawTo3D dimensions that ballooning did not capture at all.
    missing: list[dict[str, Any]] = []
    for ci, cand in enumerate(cands):
        if ci in matched_cand_idx:
            continue
        pd = cand.parsed
        if pd.value is None:
            continue
        # Skip low-confidence plain integers on scanned sheets to avoid noise.
        if getattr(page, "scanned", False) and pd.kind.value == "linear" and pd.upper is None and float(pd.value).is_integer():
            continue
        missing.append(
            {
                "text": cand.raw,
                "kind": pd.kind.value,
                "value": round(float(pd.value), 6),
                "limits": [round(float(pd.lower), 6), round(float(pd.upper), 6)] if pd.upper is not None and pd.lower is not None else None,
                "bbox_mm": [round(float(v), 2) for v in cand.bbox],
                "confidence": round(float(cand.confidence), 2),
                "source": summary["engine_source"],
                "unclear": str(getattr(pd, "unclear", "") or ""),
            }
        )
    summary["missing_callouts"] = missing[:50]
    summary["ok"] = True
    val_result["drawto3d_crosscheck"] = summary
    return val_result, summary
