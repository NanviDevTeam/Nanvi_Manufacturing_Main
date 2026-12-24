"""Stage 2 Ingestion & OCR pipeline for manufacturing drawings.

Handles:
- Text-layer PDFs via PyMuPDF (extracts exact word coordinates without OCR).
- Raster images (PNG/JPG/WEBP/BMP/TIFF) and scanned/vector PDFs without text
  layers (rasterizes to ~300 DPI, deskews, denoises with OpenCV, and runs OCR).
- OCR backend priority: PaddleOCR -> RapidOCR (PaddleOCR ONNX models) -> EasyOCR -> Tesseract.
- Token normalization & geometric callout merging (e.g. stacked '10.3', '+0.2', '0').
"""
from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Cap max raster dimension so huge E-size sheets (~34"x22" @ 300 DPI = 10200x6600) do not OOM
MAX_RASTER_DIM = 3600
TARGET_PDF_DPI = 300.0
MIN_IMAGE_DIM_FOR_UPSCALE = 1800

_PADDLE_ENGINE: Any = None
_RAPID_ENGINE: Any = None
_EASY_ENGINE: Any = None


@dataclass
class Token:
    """Single word/token or merged callout extracted from a drawing page."""

    text: str
    bbox: list[int]  # [x, y, w, h] in page pixel coordinates
    confidence: float  # 0.0 .. 1.0
    source: str
    page: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class IngestPageResult:
    """Extraction output for a single page or image."""

    page: int
    width: int
    height: int
    dpi: float
    has_text_layer: bool
    deskew_angle: float
    ocr_engine: str | None
    tokens: list[dict[str, Any]] = field(default_factory=list)
    callouts: list[dict[str, Any]] = field(default_factory=list)
    gray_image: np.ndarray | None = field(default=None, repr=False)
    ocr_timings: dict[str, Any] = field(default_factory=dict)
    page_kind: str = "RASTER"
    embedded_images: list[dict[str, Any]] = field(default_factory=list)
    embedded_image_coverage: float = 0.0
    ocr_image_callout_count: int = 0
    orig_width: int = 0
    orig_height: int = 0
    image_clarity: dict[str, Any] = field(default_factory=dict)
    vector_segments: list[list[int]] = field(default_factory=list)


def assess_image_clarity(
    gray: np.ndarray | None,
    tokens: list[dict[str, Any]],
    *,
    page_kind: str = "RASTER",
    orig_width: int = 0,
    orig_height: int = 0,
    ocr_engine: str | None = None,
) -> dict[str, Any]:
    """Evaluate whether the ingested drawing image is clear enough for reliable inspection."""
    h, w = (int(gray.shape[0]), int(gray.shape[1])) if (gray is not None and gray.size > 0) else (0, 0)
    ow = int(orig_width or w)
    oh = int(orig_height or h)

    if page_kind == "VECTOR":
        return {
            "is_clear": True,
            "quality": "clear",
            "reason": "vector_text_layer",
            "message": "",
            "orig_width": ow,
            "orig_height": oh,
            "token_count": len(tokens),
            "mean_conf": 1.0,
            "median_conf": 1.0,
            "low_conf_ratio": 0.0,
            "laplacian_var": 0.0,
        }

    ocr_toks = [
        t for t in tokens if str(t.get("source") or "").startswith("ocr")
    ] if page_kind == "HYBRID" else list(tokens)
    confs = sorted(float(t.get("confidence", t.get("conf", 0.0)) or 0.0) for t in ocr_toks)
    n_toks = len(confs)
    mean_conf = round(sum(confs) / n_toks, 4) if n_toks else 0.0
    med_conf = round(confs[n_toks // 2], 4) if n_toks else 0.0
    low_cnt = sum(1 for c in confs if c < 0.75)
    low_ratio = round(low_cnt / n_toks, 4) if n_toks else 0.0

    tok_hs = sorted(
        float(t["bbox"][3])
        for t in ocr_toks
        if isinstance(t.get("bbox"), (list, tuple)) and len(t["bbox"]) >= 4 and 1.0 <= float(t["bbox"][3]) <= 90.0
    )
    med_tok_h = round(tok_hs[len(tok_hs) // 2], 2) if tok_hs else 0.0
    p25_tok_h = round(tok_hs[len(tok_hs) // 4], 2) if tok_hs else 0.0

    if gray is not None and gray.size > 0:
        ink_pixels = int(np.sum(gray < 210))
        lap_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    else:
        ink_pixels = 0
        lap_var = 0.0

    reasons: list[str] = []
    if page_kind == "RASTER" and ocr_engine in (None, "none") and ink_pixels >= 3000:
        reasons.append("ocr_unavailable_or_unreadable")
    if page_kind == "RASTER" and ow > 0 and oh > 0 and (max(ow, oh) < 320 or min(ow, oh) < 220):
        reasons.append("resolution_too_low")
    if n_toks >= 10 and (mean_conf < 0.80 or med_conf < 0.82 or low_ratio >= 0.35 or (low_ratio >= 0.25 and mean_conf < 0.87)):
        reasons.append("low_ocr_confidence")
    if page_kind != "VECTOR" and n_toks >= 25 and tok_hs and (med_tok_h < 16.5 or p25_tok_h < 12.5):
        reasons.append("text_resolution_too_low")
    if page_kind == "RASTER" and ow > 0 and oh > 0 and (max(ow, oh) < 650 or min(ow, oh) < 460) and ink_pixels >= 5000 and n_toks < 25:
        reasons.append("resolution_too_low")
    if page_kind == "RASTER" and ow > 0 and oh > 0 and max(ow, oh) < 900 and n_toks >= 65 and mean_conf < 0.88:
        reasons.append("dense_drawing_low_resolution")
    if page_kind == "RASTER" and ink_pixels >= 5000 and n_toks < 3 and lap_var < 120.0:
        reasons.append("blurry_or_unreadable_text")

    is_clear = len(reasons) == 0
    if is_clear:
        msg = ""
    else:
        detail_bits: list[str] = []
        if "text_resolution_too_low" in reasons and med_tok_h > 0:
            detail_bits.append(f"text size is only {med_tok_h:g} px")
        if "low_ocr_confidence" in reasons:
            detail_bits.append(f"OCR confidence {int(round(mean_conf * 100))}% with {int(round(low_ratio * 100))}% low-confidence tokens")
        detail_str = f" ({'; '.join(detail_bits)})" if detail_bits else ""
        msg = (
            f"Image is not clear enough for reliable inspection{detail_str} — "
            "please upload a clear image (>= 300 DPI PNG/JPG or original vector PDF) so small tolerances and GD&T symbols are not missed."
        )

    return {
        "is_clear": is_clear,
        "quality": "clear" if is_clear else "unclear",
        "reason": reasons[0] if reasons else "ok",
        "reasons": reasons,
        "message": msg,
        "orig_width": ow,
        "orig_height": oh,
        "token_count": n_toks,
        "low_conf_count": low_cnt,
        "mean_conf": mean_conf,
        "median_conf": med_conf,
        "low_conf_ratio": low_ratio,
        "median_text_px": med_tok_h,
        "p25_text_px": p25_tok_h,
        "stamp_overlay_tokens": sum(1 for t in tokens if t.get("source") == "pymupdf") if page_kind == "HYBRID" else 0,
        "laplacian_var": lap_var,
    }


_SIGNIFICANT_IMAGE_COVERAGE = 0.05


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, aw, ah = [float(v) for v in a[:4]]
    bx0, by0, bw, bh = [float(v) for v in b[:4]]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, aw * ah + bw * bh - inter)
    return inter / union


def _union_rects_area_pt(rects: Sequence[pymupdf.Rect]) -> float:
    """Compute exact union area of axis-aligned PyMuPDF Rect objects."""
    if not rects:
        return 0.0
    events: list[tuple[float, int, float, float]] = []
    for r in rects:
        if r.x1 > r.x0 and r.y1 > r.y0:
            events.append((float(r.x0), 1, float(r.y0), float(r.y1)))
            events.append((float(r.x1), -1, float(r.y0), float(r.y1)))
    if not events:
        return 0.0
    events.sort(key=lambda ev: ev[0])
    active: list[tuple[float, float]] = []
    total = 0.0
    prev_x = events[0][0]
    i = 0
    while i < len(events):
        x = events[i][0]
        if x > prev_x and active:
            ordered = sorted(active)
            cs, ce = ordered[0]
            ylen = 0.0
            for s, e in ordered[1:]:
                if s <= ce:
                    ce = max(ce, e)
                else:
                    ylen += ce - cs
                    cs, ce = s, e
            ylen += ce - cs
            total += (x - prev_x) * ylen
        while i < len(events) and events[i][0] == x:
            _, kind, y0, y1 = events[i]
            if kind == 1:
                active.append((y0, y1))
            else:
                active.remove((y0, y1))
            i += 1
        prev_x = x
    return total


def _rect_and_transform_from_image_info(
    info: dict[str, Any],
    page_rect: Any,
) -> tuple[Any | None, list[float], int]:
    """Compute clipped page-space bbox, transform, and rotation (deg) for a PDF embedded image."""
    import pymupdf

    transform = [float(v) for v in (info.get("transform") or [])[:6]]
    rot_deg = 0
    if len(transform) >= 6:
        a, b, c, d, e, f = transform
        corners = [(e, f), (a + e, b + f), (c + e, d + f), (a + c + e, b + d + f)]
        xs = [pt[0] for pt in corners]
        ys = [pt[1] for pt in corners]
        raw_rect = pymupdf.Rect(min(xs), min(ys), max(xs), max(ys))
        ang = math.degrees(math.atan2(b, a)) if (abs(a) > 1e-6 or abs(b) > 1e-6) else 0.0
        rot_deg = int(round(ang / 90.0) * 90) % 360
    elif info.get("bbox") and len(info["bbox"]) >= 4:
        raw_rect = pymupdf.Rect(info["bbox"][:4])
    else:
        return None, transform, 0

    clipped = raw_rect & page_rect
    if clipped.is_empty or clipped.width <= 0.0 or clipped.height <= 0.0:
        return None, transform, rot_deg
    return clipped, transform, rot_deg


def _extract_embedded_images_info(
    page: pymupdf.Page,
    scale: float,
    img_w: int,
    img_h: int,
) -> tuple[list[dict[str, Any]], float, list[pymupdf.Rect]]:
    """Inspect embedded raster images on a PDF page using transform & page clipping."""
    page_rect = page.rect
    page_area = max(float(page_rect.width * page_rect.height), 1.0)
    infos = page.get_image_info(xrefs=True) or []
    entries: list[dict[str, Any]] = []
    clipped_rects: list[pymupdf.Rect] = []
    for info in infos:
        clipped, transform, rot_deg = _rect_and_transform_from_image_info(info, page_rect)
        if clipped is None:
            continue
        cov = float(clipped.width * clipped.height) / page_area
        if cov <= 0.0:
            continue
        clipped_rects.append(clipped)
        px0 = max(0, min(img_w - 1, int(round(clipped.x0 * scale))))
        py0 = max(0, min(img_h - 1, int(round(clipped.y0 * scale))))
        px1 = max(px0 + 1, min(img_w, int(round(clipped.x1 * scale))))
        py1 = max(py0 + 1, min(img_h, int(round(clipped.y1 * scale))))
        entries.append(
            {
                "xref": int(info.get("xref") or 0),
                "width_px": int(info.get("width") or 0),
                "height_px": int(info.get("height") or 0),
                "bbox_pt": [round(float(clipped.x0), 2), round(float(clipped.y0), 2), round(float(clipped.x1), 2), round(float(clipped.y1), 2)],
                "bbox_px": [px0, py0, px1 - px0, py1 - py0],
                "transform": [round(v, 4) for v in transform],
                "rotation_deg": rot_deg,
                "coverage": round(cov, 4),
                "ocr_applied": False,
                "ocr_callout_count": 0,
            }
        )
    union_cov = min(1.0, _union_rects_area_pt(clipped_rects) / page_area)
    return entries, round(union_cov, 4), clipped_rects


def _ocr_embedded_image_regions(
    page: Any,
    page_num: int,
    base_dpi: float,
    img_w: int,
    img_h: int,
    entries: list[dict[str, Any]],
    *,
    file_md5: str = "",
    min_region_coverage: float = 0.02,
    min_trigger_coverage: float = _SIGNIFICANT_IMAGE_COVERAGE,
) -> tuple[list[dict[str, Any]], str | None, dict[str, Any]]:
    """Run the full OCR pipeline on significant embedded image regions and map tokens back to page pixels."""
    import pymupdf

    ocr_tokens: list[dict[str, Any]] = []
    used_engine: str | None = None
    agg_timings: dict[str, Any] = {}
    has_sig = any(e["coverage"] >= min_trigger_coverage for e in entries)
    if not has_sig:
        total_cov = sum(e["coverage"] for e in entries)
        if total_cov < min_trigger_coverage:
            return ocr_tokens, used_engine, agg_timings

    for entry_idx, entry in enumerate(entries):
        cov = float(entry["coverage"])
        if cov < min_region_coverage and cov < min_trigger_coverage:
            continue
        x0_pt, y0_pt, x1_pt, y1_pt = entry["bbox_pt"]
        clip_rect = pymupdf.Rect(x0_pt, y0_pt, x1_pt, y1_pt)
        w_in = max(clip_rect.width / 72.0, 1e-3)
        h_in = max(clip_rect.height / 72.0, 1e-3)
        tf = entry.get("transform") or []
        if len(tf) >= 4 and (abs(tf[0]) > 1e-6 or abs(tf[1]) > 1e-6):
            rot_swap = abs(tf[1]) > abs(tf[0])
            w_px_nat = entry["height_px"] if rot_swap else entry["width_px"]
            h_px_nat = entry["width_px"] if rot_swap else entry["height_px"]
        else:
            w_px_nat = entry["width_px"]
            h_px_nat = entry["height_px"]
        nat_dpi_x = float(w_px_nat) / w_in if w_px_nat > 0 else 0.0
        nat_dpi_y = float(h_px_nat) / h_in if h_px_nat > 0 else 0.0
        target_dpi = int(round(min(420.0, max(300.0, float(base_dpi), nat_dpi_x, nat_dpi_y))))

        clip_rgb = page.get_pixmap(clip=clip_rect, dpi=target_dpi, colorspace=pymupdf.csRGB)
        rgb_arr = np.frombuffer(clip_rgb.samples, dtype=np.uint8).reshape(clip_rgb.height, clip_rgb.width, 3).copy()
        del clip_rgb
        if rgb_arr.size == 0:
            continue
        bgr_clip = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
        del rgb_arr
        crop_gray = _denoise_image(_remove_red_watermark_to_gray(bgr_clip))
        del bgr_clip

        px, py, pw, ph = entry["bbox_px"]
        clip_md5 = f"{file_md5}_img{entry['xref']}_{entry_idx}_r{entry['rotation_deg']}" if file_md5 else ""
        raw_crop_toks, eng = _ocr_gray_image(
            crop_gray,
            page=page_num,
            file_md5=clip_md5,
            render_dpi=target_dpi,
        )
        agg_timings[f"img_{entry_idx}"] = dict(_LAST_OCR_TIMINGS)
        if eng:
            used_engine = eng
        sx = float(pw) / float(max(crop_gray.shape[1], 1))
        sy = float(ph) / float(max(crop_gray.shape[0], 1))

        entry_toks: list[dict[str, Any]] = []
        for tk in raw_crop_toks:
            tbx, tby, tbw, tbh = [float(v) for v in tk["bbox"][:4]]
            gx0 = max(0, min(img_w - 1, int(round(px + tbx * sx))))
            gy0 = max(0, min(img_h - 1, int(round(py + tby * sy))))
            gx1 = max(gx0 + 1, min(img_w, int(round(px + (tbx + tbw) * sx))))
            gy1 = max(gy0 + 1, min(img_h, int(round(py + (tby + tbh) * sy))))
            mapped_tk = {
                **tk,
                "bbox": [gx0, gy0, gx1 - gx0, gy1 - gy0],
                "source": "ocr-image",
                "image_xref": entry["xref"],
            }
            entry_toks.append(mapped_tk)

        entry["ocr_applied"] = True
        entry["render_dpi"] = round(target_dpi, 1)
        entry["ocr_callout_count"] = len(entry_toks)
        ocr_tokens.extend(entry_toks)

    return ocr_tokens, used_engine, agg_timings


def _merge_hybrid_tokens(
    pymupdf_tokens: list[dict[str, Any]],
    ocr_image_tokens: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge PyMuPDF vector tokens with OCR tokens from embedded images, preferring PyMuPDF on overlap."""
    dedup_ocr = _dedup_ocr_tokens(ocr_image_tokens) if ocr_image_tokens else []
    merged: list[dict[str, Any]] = list(pymupdf_tokens)
    for ot in dedup_ocr:
        ob = ot["bbox"]
        ocx = ob[0] + ob[2] / 2.0
        ocy = ob[1] + ob[3] / 2.0
        overlaps_pm = False
        for pt in pymupdf_tokens:
            pb = pt["bbox"]
            if _bbox_iou(ob, pb) >= 0.30:
                overlaps_pm = True
                break
            if pb[0] - 2 <= ocx <= pb[0] + pb[2] + 2 and pb[1] - 2 <= ocy <= pb[1] + pb[3] + 2:
                if abs(ob[2] * ob[3] - pb[2] * pb[3]) <= 3.0 * min(ob[2] * ob[3], pb[2] * pb[3]):
                    overlaps_pm = True
                    break
        if not overlaps_pm:
            merged.append(ot)
    return merged

    def to_dict(self, include_image: bool = False) -> dict[str, Any]:
        d = {
            "page": self.page,
            "width": self.width,
            "height": self.height,
            "dpi": self.dpi,
            "has_text_layer": self.has_text_layer,
            "deskew_angle": self.deskew_angle,
            "ocr_engine": self.ocr_engine,
            "tokens": self.tokens,
            "callouts": self.callouts,
            "ocr_timings": self.ocr_timings,
        }
        if include_image:
            d["gray_image"] = self.gray_image
        return d


# ---------------------------------------------------------------------------
# OpenCV Preprocessing: Upscale, Deskew, Denoise
# ---------------------------------------------------------------------------

def _upscale_if_needed(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Upscale low-resolution raster images toward ~300 DPI clarity."""
    h, w = gray.shape[:2]
    mx = max(h, w)
    if mx >= MIN_IMAGE_DIM_FOR_UPSCALE:
        return gray, 1.0
    scale = min(2.0, MIN_IMAGE_DIM_FOR_UPSCALE / max(mx, 1))
    if scale <= 1.05:
        return gray, 1.0
    up = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return up, round(scale, 3)


_ORIENT_KEYWORDS: tuple[str, ...] = (
    "REVISION",
    "HISTORY",
    "DESCRIPTION",
    "DESCRIPT",
    "ZONE",
    "DATE",
    "ECR",
    "ECN",
    "MATERIAL",
    "SCALE",
    "TITLE",
    "DRAWING",
    "NUMBER",
    "PROJECTION",
    "ANGLE",
    "NOTES",
    "NOTE",
    "FINISH",
    "TOLERANCE",
    "RELEASE",
    "PRODUCTION",
    "CHARACTERISTIC",
    "OFFICIAL",
    "MASTER",
    "VERSION",
    "APPROVAL",
    "CHECKED",
    "DRAWN",
)


def _auto_orient_raster_page(gray: np.ndarray) -> tuple[np.ndarray, int]:
    """Detect and correct 90° CW or 270° CW (90° CCW) page rotation on portrait-scanned drawing sheets."""
    h, w = gray.shape[:2]
    if h <= int(1.08 * w):
        return gray, 0

    try:
        cands = [
            (90, cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE)),
            (270, cv2.rotate(gray, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ]
        best_deg = 0
        best_img = gray
        best_score = -1.0
        for deg, r_img in cands:
            rh, rw = r_img.shape[:2]
            sc = min(0.55, 1150.0 / max(rh, rw, 1))
            small = r_img if sc >= 0.95 else cv2.resize(r_img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            toks = _run_rapidocr(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR), page=1, use_crop_cache=True)
            score = 0.0
            for t in toks:
                txt = str(t.get("text", "")).strip().upper()
                conf = float(t.get("confidence", 0.5))
                bx, by, bw, bh = t["bbox"]
                if bw < bh or len(txt) < 3:
                    continue
                alphas = sum(ch.isalpha() for ch in txt)
                if alphas >= 3 and conf >= 0.68:
                    score += 1.0
                for kw in _ORIENT_KEYWORDS:
                    if kw in txt:
                        score += 6.0
                        cy_frac = (by + bh / 2.0) / max(1.0, float(sh))
                        if kw in ("REVISION", "HISTORY", "ZONE", "ECR", "ECN") and cy_frac < 0.55:
                            score += 4.0
                        elif kw in ("TITLE", "SCALE", "DRAWING", "PROJECTION") and cy_frac > 0.45:
                            score += 4.0
            if score > best_score:
                best_score = score
                best_deg = deg
                best_img = r_img
        if best_score >= 8.0:
            return best_img, best_deg
    except Exception as exc:
        logger.debug("Auto page orientation check skipped: %s", exc)
    return gray, 0


def _deskew_image(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Correct small skew angles (0.3 deg <= |angle| <= 10 deg) via Hough lines."""
    h, w = gray.shape[:2]
    sc = min(1.0, 1400.0 / max(h, w))
    small = gray if sc >= 0.95 else cv2.resize(gray, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    binary = cv2.adaptiveThreshold(
        small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    lines = cv2.HoughLinesP(
        binary,
        1,
        np.pi / 180.0,
        threshold=max(60, int(180 * sc)),
        minLineLength=max(40, max(small.shape) // 6),
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return gray, 0.0

    angles: list[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        ang = (ang + 45.0) % 90.0 - 45.0
        angles.append(ang)

    if not angles:
        return gray, 0.0

    med_ang = float(np.median(angles))
    if abs(med_ang) < 0.3 or abs(med_ang) > 10.0:
        return gray, 0.0

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), med_ang, 1.0)
    rotated = cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    return rotated, round(med_ang, 2)


def _denoise_image(gray: np.ndarray) -> np.ndarray:
    """Apply fast edge-preserving denoising and contrast normalization."""
    h, w = gray.shape[:2]
    if max(h, w) <= 2600:
        den = cv2.bilateralFilter(gray, 5, 30, 30)
    else:
        den = cv2.GaussianBlur(gray, (3, 3), 0)
    return den


def _remove_red_watermark_to_gray(bgr: np.ndarray) -> np.ndarray:
    """Strip red/pink CAD trial watermarks (e.g. 'trial version / cadsofttools') via HSV+RGB filter."""
    if bgr.ndim != 3 or bgr.shape[2] < 3:
        return bgr if bgr.ndim == 2 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    b, g, r = cv2.split(bgr[:, :, :3])
    max_bg = np.maximum(b, g).astype(np.int16)
    red_excess = r.astype(np.int16) - max_bg
    if int(np.max(red_excess)) < 28:
        return cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_mask = ((h_ch <= 15) | (h_ch >= 165)) & (s_ch >= 45) & (v_ch >= 45) & (red_excess >= 28)
    if np.any(red_mask):
        cleaned = bgr[:, :, :3].copy()
        cleaned[red_mask] = (255, 255, 255)
        return cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(bgr[:, :, :3], cv2.COLOR_BGR2GRAY)


def _load_raster_gray(path: Path) -> np.ndarray:
    """Decode any supported raster image path into grayscale uint8 ndarray, stripping red watermarks."""
    color = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if color is not None:
        return _remove_red_watermark_to_gray(color)
    # Fallback via Pillow for WEBP / exotic TIFF subformats
    from PIL import Image
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return _remove_red_watermark_to_gray(bgr)


# ---------------------------------------------------------------------------
# OCR Backends: PaddleOCR -> RapidOCR (Paddle ONNX) -> EasyOCR -> Tesseract
# ---------------------------------------------------------------------------

def available_ocr_engines() -> list[str]:
    """Return installed/available OCR engines in priority order."""
    engines: list[str] = []
    if importlib.util.find_spec("paddleocr") is not None:
        engines.append("paddleocr")
    if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
        engines.append("rapidocr_paddle_onnx")
    if importlib.util.find_spec("easyocr") is not None:
        engines.append("easyocr")
    if importlib.util.find_spec("pytesseract") is not None:
        if shutil.which("tesseract") or (os.name == "nt" and os.path.exists(r"C:\Program Files\Tesseract-OCR\tesseract.exe")):
            engines.append("tesseract")
    return engines


def _poly_to_bbox(poly: Any) -> list[int]:
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    x0 = max(0, int(round(min(xs))))
    y0 = max(0, int(round(min(ys))))
    x1 = max(x0 + 1, int(round(max(xs))))
    y1 = max(y0 + 1, int(round(max(ys))))
    return [x0, y0, x1 - x0, y1 - y0]


def _run_paddleocr(bgr: np.ndarray, page: int) -> list[dict[str, Any]]:
    global _PADDLE_ENGINE
    from paddleocr import PaddleOCR
    if _PADDLE_ENGINE is None:
        _PADDLE_ENGINE = PaddleOCR(use_angle_cls=True, lang="en", show_log=False, use_gpu=False)
    res = _PADDLE_ENGINE.ocr(bgr, cls=True)
    tokens: list[dict[str, Any]] = []
    for block in (res or []):
        for item in (block or []):
            poly, (txt, conf) = item[0], item[1]
            txt_s = str(txt).strip()
            if txt_s:
                tokens.append(
                    Token(
                        text=txt_s,
                        bbox=_poly_to_bbox(poly),
                        confidence=round(min(1.0, max(0.0, float(conf))), 4),
                        source="paddleocr",
                        page=page,
                    ).to_dict()
                )
    return tokens


def _run_rapidocr(bgr: np.ndarray, page: int, *, use_crop_cache: bool = True) -> list[dict[str, Any]]:
    global _RAPID_ENGINE
    is_small_crop = use_crop_cache and bgr is not None and bgr.size > 0 and max(bgr.shape[:2]) <= 950
    crop_cache_path: Path | None = None
    if is_small_crop:
        crop_md5 = hashlib.md5(bgr.tobytes()).hexdigest()
        crop_dir = _OCR_CACHE_DIR / "crops"
        crop_cache_path = crop_dir / f"{crop_md5}_{bgr.shape[0]}x{bgr.shape[1]}.json"
        if crop_cache_path.is_file():
            try:
                cached_toks = json.loads(crop_cache_path.read_text(encoding="utf-8"))
                if isinstance(cached_toks, list):
                    return [{**t, "page": page} for t in cached_toks]
            except Exception:
                pass

    os.environ.setdefault("ORT_LOG_LEVEL", "3")
    os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
    os.environ.setdefault("ONNXRUNTIME_DISABLE_GPU", "1")
    from rapidocr_onnxruntime import RapidOCR
    if _RAPID_ENGINE is None:
        n_thr = 1 if (os.environ.get("RENDER") or os.environ.get("RAILWAY_ENVIRONMENT")) else max(1, min(3, (os.cpu_count() or 2) // 2))
        _RAPID_ENGINE = RapidOCR(intra_op_num_threads=n_thr, inter_op_num_threads=1)
    res, _ = _RAPID_ENGINE(bgr, use_cls=False)
    tokens: list[dict[str, Any]] = []
    for poly, txt, conf in (res or []):
        txt_s = str(txt).strip()
        if txt_s:
            tokens.append(
                Token(
                    text=txt_s,
                    bbox=_poly_to_bbox(poly),
                    confidence=round(min(1.0, max(0.0, float(conf))), 4),
                    source="rapidocr_paddle_onnx",
                    page=page,
                ).to_dict()
            )
    if crop_cache_path is not None:
        try:
            crop_cache_path.parent.mkdir(parents=True, exist_ok=True)
            crop_cache_path.write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return tokens


def _run_rapidocr_rec_only(
    img: np.ndarray,
    *,
    use_crop_cache: bool = True,
) -> list[tuple[str, float]]:
    """Run RapidOCR recognition model ONLY (skipping DBNet text-box detection) on a single-token crop."""
    global _RAPID_ENGINE
    if img is None or img.size == 0:
        return []
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    crop_cache_path: Path | None = None
    if use_crop_cache and max(bgr.shape[:2]) <= 600:
        crop_md5 = hashlib.md5(bgr.tobytes()).hexdigest()
        crop_dir = _OCR_CACHE_DIR / "rec_crops"
        crop_cache_path = crop_dir / f"{crop_md5}_{bgr.shape[0]}x{bgr.shape[1]}.json"
        if crop_cache_path.is_file():
            try:
                cached = json.loads(crop_cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, list):
                    return [(str(it[0]), float(it[1])) for it in cached if len(it) >= 2]
            except Exception:
                pass

    os.environ.setdefault("ORT_LOG_LEVEL", "3")
    os.environ.setdefault("ORT_LOGGING_LEVEL", "3")
    os.environ.setdefault("ONNXRUNTIME_DISABLE_GPU", "1")
    from rapidocr_onnxruntime import RapidOCR

    if _RAPID_ENGINE is None:
        n_thr = 1 if (os.environ.get("RENDER") or os.environ.get("RAILWAY_ENVIRONMENT")) else max(1, min(3, (os.cpu_count() or 2) // 2))
        _RAPID_ENGINE = RapidOCR(intra_op_num_threads=n_thr, inter_op_num_threads=1)

    res, _ = _RAPID_ENGINE(bgr, use_det=False, use_cls=False, use_rec=True)
    out: list[tuple[str, float]] = []
    for entry in (res or []):
        if isinstance(entry, (list, tuple)):
            if len(entry) == 2:
                txt_s = str(entry[0]).strip()
                conf_f = float(entry[1])
            elif len(entry) >= 3:
                txt_s = str(entry[1]).strip()
                conf_f = float(entry[2])
            else:
                continue
            if txt_s:
                out.append((txt_s, round(min(1.0, max(0.0, conf_f)), 4)))

    if crop_cache_path is not None:
        try:
            crop_cache_path.parent.mkdir(parents=True, exist_ok=True)
            crop_cache_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return out


def _run_easyocr(gray: np.ndarray, page: int) -> list[dict[str, Any]]:
    global _EASY_ENGINE
    import easyocr
    if _EASY_ENGINE is None:
        _EASY_ENGINE = easyocr.Reader(["en"], gpu=False, verbose=False)
    res = _EASY_ENGINE.readtext(gray)
    tokens: list[dict[str, Any]] = []
    for poly, txt, conf in (res or []):
        txt_s = str(txt).strip()
        if txt_s:
            tokens.append(
                Token(
                    text=txt_s,
                    bbox=_poly_to_bbox(poly),
                    confidence=round(min(1.0, max(0.0, float(conf))), 4),
                    source="easyocr",
                    page=page,
                ).to_dict()
            )
    return tokens


def _run_tesseract(gray: np.ndarray, page: int) -> list[dict[str, Any]]:
    import pytesseract
    win_bin = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(win_bin) and not shutil.which("tesseract"):
        pytesseract.pytesseract.tesseract_cmd = win_bin
    data = pytesseract.image_to_data(gray, config="--psm 11 -l eng", output_type=pytesseract.Output.DICT)
    tokens: list[dict[str, Any]] = []
    for i, txt in enumerate(data.get("text", [])):
        txt_s = (txt or "").strip()
        if not txt_s:
            continue
        conf_raw = float(data["conf"][i])
        conf = round(max(0.0, min(1.0, conf_raw / 100.0)), 4) if conf_raw >= 0 else 0.5
        bbox = [
            int(data["left"][i]),
            int(data["top"][i]),
            max(1, int(data["width"][i])),
            max(1, int(data["height"][i])),
        ]
        tokens.append(
            Token(
                text=txt_s,
                bbox=bbox,
                confidence=conf,
                source="tesseract",
                page=page,
            ).to_dict()
        )
    return tokens


def _map_rot90_cw_bbox(box: list[int], orig_w: int, orig_h: int) -> list[int]:
    """Map [x, y, w, h] from a 90-deg CW rotated image back to original (orig_w x orig_h)."""
    rx, ry, rw, rh = box
    # Forward 90CW: new_x = orig_h - 1 - old_y, new_y = old_x
    # Inverse: old_x = new_y, old_y = orig_h - (new_x + new_w)
    ox = max(0, ry)
    oy = max(0, orig_h - (rx + rw))
    return [ox, oy, max(1, rh), max(1, rw)]


def _map_rot270_cw_bbox(box: list[int], orig_w: int, orig_h: int) -> list[int]:
    """Map [x, y, w, h] from a 270-deg CW (90-deg CCW) rotated image back to original (orig_w x orig_h)."""
    rx, ry, rw, rh = box
    # Forward 270CW (90CCW): new_x = old_y, new_y = orig_w - 1 - old_x
    # Inverse: old_x = orig_w - (new_y + new_h), old_y = new_x
    ox = max(0, orig_w - (ry + rh))
    oy = max(0, rx)
    return [ox, oy, max(1, rh), max(1, rw)]


def _dedup_ocr_tokens(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """NMS-style deduplication across full-sheet, 2x tiled, and 90/270 rotated OCR passes."""
    if len(tokens) <= 1:
        for t in tokens:
            t.pop("_prio", None)
        return tokens

    def _score_key(tok: dict[str, Any]) -> tuple[int, int, int, int, int, int]:
        prio = int(tok.get("_prio", 0))
        txt = str(tok.get("text", "")).strip()
        conf = float(tok.get("confidence", 0.5))
        bx, by, bw, bh = tok["bbox"]
        # Penalize upside-down / garbled OCR punctuation (e.g. "S0'0+ 5'9 -", "T1 6.5 ±0.c", upside-down "08") vs clean CAD symbols
        has_garb = bool(
            re.search(r"\d['`′]\d", txt)
            or re.search(r"(?:^|\s)[A-Za-z]0['`′]", txt)
            or re.search(r"[±.]\s*[A-Za-z]$", txt)
            or re.match(r"^[A-Za-z]\d\s+\d", txt)
            or re.fullmatch(r"0\d+", txt)
            or txt.endswith(" -")
            or txt.count("'") >= 2
        )
        has_clean_sym = bool(re.search(r"[±°Ø⌀ø∅⊕⌖⊥∥▱∠◎↗⌰⌭]", txt)) and not has_garb
        has_clean_dec = bool(re.search(r"\d+\.\d+", txt)) and not has_garb
        is_intact_phrase = bool(not has_garb and conf >= 0.80 and (len(txt) >= 5 and (" " in txt or has_clean_sym or has_clean_dec)))
        quality = (
            (0 if has_garb else 2)
            + (1 if is_intact_phrase else 0)
            + (1 if has_clean_sym else 0)
            + (1 if has_clean_dec else 0)
        )
        conf_bucket = int(round(conf * 20.0))  # 0.05 confidence granularity beats arbitrary char length
        rot_dir = int(tok.get("_rot_dir", 0))  # tie-breaker: standard bottom-to-top 90CW vertical orientation
        return (prio, quality, conf_bucket, len(txt), rot_dir, bw * bh)

    ranked = sorted(tokens, key=_score_key, reverse=True)
    kept: list[dict[str, Any]] = []

    for tok in ranked:
        tx, ty, tw, th = [float(v) for v in tok["bbox"][:4]]
        t_area = max(1.0, tw * th)
        ttxt = str(tok.get("text", "")).strip()
        suppress = False
        for kt in kept:
            kx, ky, kw, kh = [float(v) for v in kt["bbox"][:4]]
            ix0, iy0 = max(tx, kx), max(ty, ky)
            ix1, iy1 = min(tx + tw, kx + kw), min(ty + th, ky + kh)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter_w = ix1 - ix0
            inter_h = iy1 - iy0
            inter = inter_w * inter_h
            k_area = max(1.0, kw * kh)
            union = t_area + k_area - inter
            iou = inter / union if union > 0 else 0.0
            ioa_small = inter / min(t_area, k_area)
            # Same-axis overlap guard so tightly stacked lines aren't merged
            same_row = inter_h >= 0.60 * min(th, kh) and inter_w >= 0.45 * min(tw, kw)
            same_col = inter_w >= 0.60 * min(tw, kw) and inter_h >= 0.45 * min(th, kh)
            ktxt = str(kt.get("text", "")).strip()
            if iou >= 0.42 or (same_row and ioa_small >= 0.72) or (same_col and ioa_small >= 0.72):
                # Never let a tiny 1-3 char tail fragment suppress a much wider clean multi-word callout
                tiny_kt_in_wide_tok = (
                    len(ktxt) <= 3
                    and k_area <= 0.40 * t_area
                    and ktxt in ttxt
                    and len(ttxt) >= len(ktxt) + 4
                    and float(tok.get("confidence", 0.0)) >= 0.80
                )
                if not tiny_kt_in_wide_tok and (
                    ttxt == ktxt or iou >= 0.42 or ttxt in ktxt or ktxt in ttxt or len(ktxt) >= len(ttxt)
                ):
                    suppress = True
                    break
        if not suppress:
            tok_clean = {k: v for k, v in tok.items() if k not in ("_prio", "_rot_dir")}
            kept.append(tok_clean)

    return kept


_OCR_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "ocr_cache"
_OCR_PARAMS_SIGNATURE = "full2200_tile1024x2.0_s820_vcrop2.5_rot1280x1.5_s1080_v5"
_LAST_OCR_TIMINGS: dict[str, Any] = {}


def _detect_and_mask_pill_contours_for_ocr(
    gray: np.ndarray,
) -> tuple[np.ndarray, list[list[int]]]:
    """Detect stadium pill contour bboxes and mask their interiors on a copy of `gray` for full-sheet OCR."""
    try:
        from inspection.detect import _detect_pill_and_fcf_contours

        pills, _ = _detect_pill_and_fcf_contours(gray, [], [])
    except Exception:
        return gray, []
    # Never mask OCR regions unless >= 2 verified stadium pill balloons are detected
    if len(pills) < 2:
        return gray, []
    h, w = gray.shape[:2]
    masked = gray.copy()
    pill_boxes: list[list[int]] = []
    for p in pills:
        bx, by, bw, bh = [int(v) for v in p["bbox"][:4]]
        pill_boxes.append([bx, by, bw, bh])
        x0 = max(0, bx + 1)
        y0 = max(0, by + 1)
        x1 = min(w, bx + bw - 1)
        y1 = min(h, by + bh - 1)
        if x1 > x0 and y1 > y0:
            masked[y0:y1, x0:x1] = 255
    return masked, pill_boxes


def _filter_tokens_overlapping_pills(
    tokens: list[dict[str, Any]],
    pill_boxes: list[list[int]],
) -> list[dict[str, Any]]:
    """Remove full-sheet OCR tokens that fall inside or merge across stacked pill contour regions."""
    if not tokens or not pill_boxes:
        return tokens
    kept: list[dict[str, Any]] = []
    for t in tokens:
        tb = t.get("bbox")
        if not tb or len(tb) < 4:
            kept.append(t)
            continue
        tx, ty, tw, th = [float(v) for v in tb[:4]]
        tcx, tcy = tx + tw / 2.0, ty + th / 2.0
        t_area = max(1.0, tw * th)
        inter_sum = 0.0
        pills_hit = 0
        center_in_pill = False
        for px, py, pw, ph in pill_boxes:
            if (px - 1.0) <= tcx <= (px + pw + 1.0) and (py - 1.0) <= tcy <= (py + ph + 1.0):
                center_in_pill = True
                break
            ix0 = max(tx, float(px))
            iy0 = max(ty, float(py))
            ix1 = min(tx + tw, float(px + pw))
            iy1 = min(ty + th, float(py + ph))
            if ix1 > ix0 and iy1 > iy0:
                ia = (ix1 - ix0) * (iy1 - iy0)
                inter_sum += ia
                if ia >= 0.20 * min(t_area, float(max(1, pw * ph))):
                    pills_hit += 1
        if center_in_pill or (inter_sum / t_area) >= 0.28 or pills_hit >= 2:
            continue
        kept.append(t)
    return kept


def _ocr_gray_image(
    gray: np.ndarray,
    page: int = 1,
    *,
    file_md5: str = "",
    render_dpi: float = 0.0,
    use_cache: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Run the highest-priority available OCR backend on a grayscale drawing image (with disk cache)."""
    global _LAST_OCR_TIMINGS
    t_total_0 = time.perf_counter()
    h, w = gray.shape[:2]
    engines = available_ocr_engines()
    if not engines:
        raise RuntimeError(
            "No OCR engine available. Install paddleocr (or rapidocr-onnxruntime), easyocr, or tesseract."
        )

    ocr_gray, pill_boxes = _detect_and_mask_pill_contours_for_ocr(gray)

    img_md5 = hashlib.md5(gray.tobytes()).hexdigest()
    eff_file_md5 = file_md5 or img_md5
    cache_id_raw = (
        f"f={eff_file_md5}|img={img_md5}|p={page}|dpi={round(float(render_dpi), 1)}"
        f"|shape={h}x{w}|engs={','.join(engines)}|params={_OCR_PARAMS_SIGNATURE}"
    )
    cache_key = hashlib.md5(cache_id_raw.encode("utf-8")).hexdigest()
    cache_path = _OCR_CACHE_DIR / f"{cache_key}.json"

    if use_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            c_toks = cached.get("tokens")
            c_eng = cached.get("engine")
            orig_t = dict(cached.get("timings") or {})
            is_poisoned_empty = (
                c_toks == []
                and int(orig_t.get("tiled_2x_calls", 0)) == 0
                and int(orig_t.get("rot_calls", 0)) == 0
            )
            is_degraded_fallback = (
                c_eng == "tesseract"
                and engines
                and engines[0] != "tesseract"
            )
            if isinstance(c_toks, list) and isinstance(c_eng, str) and not is_poisoned_empty and not is_degraded_fallback:
                orig_t["cache_hit"] = True
                orig_t["cached_wall_s"] = round(time.perf_counter() - t_total_0, 4)
                _LAST_OCR_TIMINGS = orig_t
                return _filter_tokens_overlapping_pills(c_toks, pill_boxes), c_eng
        except Exception as exc:
            logger.debug("OCR cache read skipped (%s): %s", cache_path.name, exc)

    # Keep OCR scale capped cleanly to balance speed, memory, and accuracy (using pill-masked ocr_gray)
    ocr_scale = min(1.0, 2200.0 / max(h, w))
    work = ocr_gray if ocr_scale >= 0.96 else cv2.resize(ocr_gray, None, fx=ocr_scale, fy=ocr_scale, interpolation=cv2.INTER_AREA)
    wh, ww = work.shape[:2]
    bgr = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)

    def _invoke(eng: str, img_bgr: np.ndarray, img_gray: np.ndarray) -> list[dict[str, Any]]:
        if eng == "paddleocr":
            return _run_paddleocr(img_bgr, page)
        if eng == "rapidocr_paddle_onnx":
            return _run_rapidocr(img_bgr, page)
        if eng == "easyocr":
            return _run_easyocr(img_gray, page)
        if eng == "tesseract":
            return _run_tesseract(img_gray, page)
        return []

    raw_tokens: list[dict[str, Any]] = []
    used_engine = "none"
    backend_ok = False

    t_full_0 = time.perf_counter()
    for eng in engines:
        try:
            raw_tokens = _invoke(eng, bgr, work)
            used_engine = eng
            backend_ok = True
            break
        except Exception as exc:
            logger.warning("OCR backend '%s' failed (%s); falling back to next backend.", eng, exc)
    full_pass_s = time.perf_counter() - t_full_0

    if not backend_ok:
        logger.error("All available OCR backends failed (%s); returning empty tokens without caching.", engines)
        _LAST_OCR_TIMINGS = {
            "full_pass_s": round(full_pass_s, 3),
            "tiled_2x_s": 0.0,
            "tiled_2x_calls": 0,
            "vert_crop_s": 0.0,
            "vert_crop_calls": 0,
            "rot_90_270_s": 0.0,
            "rot_calls": 0,
            "total_ocr_s": round(time.perf_counter() - t_total_0, 3),
            "cache_hit": False,
            "backend_ok": False,
        }
        del bgr, work
        gc.collect()
        return [], used_engine

    def _rescale(tok: dict[str, Any], scale_used: float, x_off: int = 0, y_off: int = 0, prio: int = 0) -> dict[str, Any]:
        bx, by, bw, bh = tok["bbox"]
        return {
            **tok,
            "_prio": prio,
            "bbox": [
                max(0, x_off + int(round(bx / scale_used))),
                max(0, y_off + int(round(by / scale_used))),
                max(1, int(round(bw / scale_used))),
                max(1, int(round(bh / scale_used))),
            ],
        }

    eff_work_scale = 1.0 if ocr_scale >= 0.96 else ocr_scale
    all_tokens: list[dict[str, Any]] = []
    for t in raw_tokens:
        rt = _rescale(t, eff_work_scale, prio=1)
        if rt["bbox"][3] >= 1.25 * rt["bbox"][2] and rt["bbox"][3] >= 26:
            rt["_prio"] = 0
        all_tokens.append(rt)

    # Overlapping tiled OCR upscaled 2x on full-resolution gray to catch dense small text
    t_tile_0 = time.perf_counter()
    tiled_2x_calls = 0
    try:
        tile_sz = 1024
        stride = 820  # ~20% overlap
        tile_up_scale = 2.0
        _cad_ink_lut = np.array(
            [int(min(255, round(((v / 228.0) ** 1.8) * 220))) if v < 228 else 255 for v in range(256)],
            dtype=np.uint8,
        )
        tile_src_gray = cv2.LUT(ocr_gray, _cad_ink_lut)
        if max(h, w) <= 1150:
            up_gray = cv2.resize(tile_src_gray, None, fx=tile_up_scale, fy=tile_up_scale, interpolation=cv2.INTER_CUBIC)
            up_bgr = cv2.cvtColor(up_gray, cv2.COLOR_GRAY2BGR)
            up_toks = _invoke(used_engine, up_bgr, up_gray)
            tiled_2x_calls += 1
            for ut in up_toks:
                mapped = _rescale(ut, tile_up_scale, prio=3)
                if mapped["bbox"][3] >= 1.25 * mapped["bbox"][2] and mapped["bbox"][3] >= 26:
                    mapped["_prio"] = 0
                all_tokens.append(mapped)
        else:
            xs = list(range(0, max(1, w - tile_sz + 1), stride))
            if not xs or xs[-1] + tile_sz < w:
                xs.append(max(0, w - tile_sz))
            ys = list(range(0, max(1, h - tile_sz + 1), stride))
            if not ys or ys[-1] + tile_sz < h:
                ys.append(max(0, h - tile_sz))
            for y0 in ys:
                y1 = min(h, y0 + tile_sz)
                for x0 in xs:
                    x1 = min(w, x0 + tile_sz)
                    tile = tile_src_gray[y0:y1, x0:x1]
                    if tile.size == 0 or int(np.min(tile)) > 225 or int(np.sum(tile < 210)) < 15:
                        continue
                    tile_up = cv2.resize(tile, None, fx=tile_up_scale, fy=tile_up_scale, interpolation=cv2.INTER_CUBIC)
                    tile_bgr = cv2.cvtColor(tile_up, cv2.COLOR_GRAY2BGR)
                    t_raw = _invoke(used_engine, tile_bgr, tile_up)
                    tiled_2x_calls += 1
                    tw_cur = x1 - x0
                    th_cur = y1 - y0
                    for tt in t_raw:
                        mapped = _rescale(tt, tile_up_scale, x_off=x0, y_off=y0, prio=3)
                        # Demote sideways vertical-aspect tokens read horizontally so upright rotated OCR wins
                        if mapped["bbox"][3] >= 1.25 * mapped["bbox"][2] and mapped["bbox"][3] >= 26:
                            mapped["_prio"] = 0
                        # Demote tokens clipped right against an internal tile seam so adjacent intact tile wins
                        mx, my, mw, mh = mapped["bbox"]
                        lx0, ly0 = mx - x0, my - y0
                        lx1, ly1 = lx0 + mw, ly0 + mh
                        at_seam = (
                            (x0 > 0 and lx0 <= 22)
                            or (x1 < w and lx1 >= tw_cur - 22)
                            or (y0 > 0 and ly0 <= 22)
                            or (y1 < h and ly1 >= th_cur - 22)
                        )
                        if at_seam:
                            mapped["_prio"] = 0
                        all_tokens.append(mapped)
    except Exception as exc:
        logger.debug("Tiled 2x OCR pass skipped: %s", exc)
    tiled_2x_s = time.perf_counter() - t_tile_0

    # Targeted 2.5x rotated crop OCR around vertical-aspect regions detected sideways in horizontal passes
    t_vcrop_0 = time.perf_counter()
    vert_crop_calls = 0
    try:
        vert_cands = [
            list(t["bbox"]) for t in all_tokens
            if t["bbox"][3] >= 1.25 * t["bbox"][2] and t["bbox"][3] >= 24 and t["bbox"][2] <= 120
        ]
        if vert_cands:
            vert_cands.sort(key=lambda b: (b[0], b[1]))
            v_clusters: list[list[int]] = []
            for vb in vert_cands:
                vx0, vy0, vw, vh = vb
                merged_vc = False
                for cl in v_clusters:
                    cx0, cy0, cw, ch = cl
                    if vx0 <= cx0 + cw + 35 and vx0 + vw + 35 >= cx0 and vy0 <= cy0 + ch + 35 and vy0 + vh + 35 >= cy0:
                        nx0, ny0 = min(cx0, vx0), min(cy0, vy0)
                        nx1, ny1 = max(cx0 + cw, vx0 + vw), max(cy0 + ch, vy0 + vh)
                        if (nx1 - nx0) <= 460 and (ny1 - ny0) <= 460:
                            cl[:] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                            merged_vc = True
                            break
                if not merged_vc:
                    v_clusters.append(vb)
            crop_scale = 2.5
            pad_px = max(36, int(0.015 * max(w, h)))
            for vx, vy, vw, vh in v_clusters[:20]:
                x0 = max(0, vx - pad_px)
                y0 = max(0, vy - pad_px)
                x1 = min(w, vx + vw + pad_px)
                y1 = min(h, vy + vh + pad_px)
                vcrop = gray[y0:y1, x0:x1]
                if vcrop.size == 0 or min(vcrop.shape[:2]) < 12:
                    continue
                vup = cv2.resize(vcrop, None, fx=crop_scale, fy=crop_scale, interpolation=cv2.INTER_CUBIC)
                uh, uw = vup.shape[:2]
                for rot_flag, map_fn in (
                    (cv2.ROTATE_90_CLOCKWISE, _map_rot90_cw_bbox),
                    (cv2.ROTATE_90_COUNTERCLOCKWISE, _map_rot270_cw_bbox),
                ):
                    rgray = cv2.rotate(vup, rot_flag)
                    rpad = cv2.copyMakeBorder(rgray, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
                    rbgr = cv2.cvtColor(rpad, cv2.COLOR_GRAY2BGR)
                    rcands = _invoke(used_engine, rbgr, rpad)
                    vert_crop_calls += 1
                    # Join genuine numeric/tolerance fragments split on the same rotated row (never merge stray extension line noise like "1-")
                    valid_rc = [
                        rc for rc in rcands
                        if rc["bbox"][2] >= 0.35 * rc["bbox"][3]
                        and float(rc.get("confidence", 0.0)) >= 0.55
                        and (
                            re.search(r"[\dRØ⌀ø∅⌴↧±]|THRU|CBORE|CSINK", rc["text"], re.I)
                            or rc["text"].strip() in ("±", "R", "C", "X")
                        )
                    ]
                    valid_rc.sort(key=lambda r: r["bbox"][0])
                    joined_rc: list[dict[str, Any]] = []
                    skip_rc: set[int] = set()
                    for ri, rc in enumerate(valid_rc):
                        if ri in skip_rc:
                            continue
                        cur = dict(rc)
                        cb = list(cur["bbox"])
                        ct = str(cur["text"]).strip()
                        c_conf = float(cur.get("confidence", 0.9))
                        for rj in range(ri + 1, len(valid_rc)):
                            if rj in skip_rc:
                                continue
                            nxt = valid_rc[rj]
                            nb = nxt["bbox"]
                            nt = str(nxt["text"]).strip()
                            n_conf = float(nxt.get("confidence", 0.9))
                            # Skip merging unrelated low-confidence extension-line dash noise (e.g. "1-" before "6.5 ±0.05")
                            if (ct.endswith("-") and len(ct) <= 3 and c_conf < 0.80) or (nt.endswith("-") and len(nt) <= 3 and n_conf < 0.80):
                                continue
                            rcy = cb[1] + cb[3] / 2.0
                            ncy = nb[1] + nb[3] / 2.0
                            gap_h = nb[0] - (cb[0] + cb[2])
                            should_join = (
                                ct.endswith((".", "±", "+"))
                                or nt.startswith(("±", "%", "."))
                                or (len(nt) <= 5 and re.fullmatch(r"\d+", nt) and ct.endswith("."))
                            )
                            if should_join and abs(ncy - rcy) <= 0.45 * max(cb[3], nb[3]) and -4 <= gap_h <= max(24, 1.1 * max(cb[3], nb[3])):
                                skip_rc.add(rj)
                                join_sep = "" if (ct.endswith((".", "±", "+")) or nt.startswith(("±", "%"))) else " "
                                ct = f"{ct}{join_sep}{nt}".strip()
                                x_end = max(cb[0] + cb[2], nb[0] + nb[2])
                                y_beg = min(cb[1], nb[1])
                                y_end = max(cb[1] + cb[3], nb[1] + nb[3])
                                cb = [min(cb[0], nb[0]), y_beg, max(1, x_end - min(cb[0], nb[0])), max(1, y_end - y_beg)]
                                c_conf = min(c_conf, n_conf)
                        cur["text"] = ct
                        cur["bbox"] = cb
                        cur["confidence"] = c_conf
                        joined_rc.append(cur)

                    for rc in joined_rc:
                        rcx, rcy, rcw, rch = rc["bbox"]
                        if rcw < 0.70 * rch or not re.search(r"[\dØ⌀ø∅±°R]|^(?:Rz?|Ra|MIN|MAX)\b", rc["text"], re.I):
                            continue
                        unpad_box = [max(0, rcx - 16), max(0, rcy - 16), rcw, rch]
                        orig_cbox = map_fn(unpad_box, uw, uh)
                        mapped = _rescale({**rc, "bbox": orig_cbox}, crop_scale, x_off=x0, y_off=y0, prio=4)
                        mapped["_rot_dir"] = 1 if rot_flag == cv2.ROTATE_90_CLOCKWISE else 0
                        all_tokens.append(mapped)
    except Exception as exc:
        logger.debug("Targeted vertical crop OCR skipped: %s", exc)
    vert_crop_s = time.perf_counter() - t_vcrop_0

    # Rotated passes at 90° CW and 270° CW (90° CCW): since vert_crop already OCRs vertical-aspect tokens at 2.5x,
    # run 1 whole-sheet rotated sweep per orientation at work scale (~2200px) when vertical candidates exist
    t_rot_0 = time.perf_counter()
    rot_calls = 0
    _rot_keep_re = re.compile(r"[\dØ⌀ø∅±°⊕⊥//▱⌭]|^(?:Rz?|Ra|MIN|MAX)\b", re.IGNORECASE)

    for rot_flag, map_fn, label in (
        (cv2.ROTATE_90_CLOCKWISE, _map_rot90_cw_bbox, "90CW"),
        (cv2.ROTATE_90_COUNTERCLOCKWISE, _map_rot270_cw_bbox, "270CW"),
    ):
        try:
            rot_gray = cv2.rotate(work, rot_flag)
            rot_bgr = cv2.cvtColor(rot_gray, cv2.COLOR_GRAY2BGR)
            rot_raw = _invoke(used_engine, rot_bgr, rot_gray)
            rot_calls += 1
            for rt in rot_raw:
                _, _, rtw, rth = rt["bbox"]
                if rtw < 0.65 * rth or not _rot_keep_re.search(rt["text"]):
                    continue
                orig_box = map_fn(rt["bbox"], ww, wh)
                # Only keep full prio for truly vertical/tall rotated regions; demote sideways short horizontal glyphs
                is_truly_vertical = orig_box[3] >= orig_box[2] or len(rt["text"].strip()) >= 4
                prio_r = 3 if is_truly_vertical else 0
                mapped = _rescale({**rt, "bbox": orig_box}, eff_work_scale, prio=prio_r)
                mapped["_rot_dir"] = 1 if (rot_flag == cv2.ROTATE_90_CLOCKWISE and orig_box[3] >= orig_box[2]) else 0
                all_tokens.append(mapped)
        except Exception as exc:
            logger.debug("Rotated %s OCR pass skipped: %s", label, exc)
    rot_90_270_s = time.perf_counter() - t_rot_0

    tokens = _filter_tokens_overlapping_pills(_dedup_ocr_tokens(all_tokens), pill_boxes)
    total_ocr_s = time.perf_counter() - t_total_0
    timings = {
        "full_pass_s": round(full_pass_s, 3),
        "tiled_2x_s": round(tiled_2x_s, 3),
        "tiled_2x_calls": tiled_2x_calls,
        "vert_crop_s": round(vert_crop_s, 3),
        "vert_crop_calls": vert_crop_calls,
        "rot_90_270_s": round(rot_90_270_s, 3),
        "rot_calls": rot_calls,
        "total_ocr_s": round(total_ocr_s, 3),
        "cache_hit": False,
    }
    _LAST_OCR_TIMINGS = dict(timings)

    should_write_cache = use_cache and not (used_engine == "tesseract" and engines and engines[0] != "tesseract")
    if should_write_cache:
        try:
            _OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            payload = {
                "file_md5": eff_file_md5,
                "image_md5": img_md5,
                "page": page,
                "render_dpi": round(float(render_dpi), 1),
                "ocr_params": _OCR_PARAMS_SIGNATURE,
                "engine": used_engine,
                "timings": timings,
                "tokens": tokens,
            }
            cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            logger.debug("OCR cache write skipped (%s): %s", cache_path.name, exc)

    del bgr, work
    gc.collect()
    return tokens, used_engine


# ---------------------------------------------------------------------------
# Token Grouping & Callout Merging
# ---------------------------------------------------------------------------

_TOL_PART_RE = re.compile(
    r"^(?:[+-]\s*(?:\d+(?:[.,]\d+)?|\.\d+)|[±#]\s*(?:\d+(?:[.,]\d+)?|\.\d+)|0[.,]\d{1,3}\s+-\s*0[.,]\d{1,3}|0(?:[.,]0+)?|MAX\.?|MIN\.?)$",
    re.IGNORECASE,
)
_STRICT_SIGNED_TOL_RE = re.compile(r"^[+-]\s*(?:\d+(?:[.,]\d+)?|\.\d+)$")
_NOMINAL_HEAD_RE = re.compile(
    r"^(?:(?:\d+\s*[xX×]\s*)?(?:[Øø⌀∅Φφ@nR]|DIA\.?|RAD\.?)?\s*(?:\d+(?:[.,]\d+)?|\.\d+)[°]?)$",
    re.IGNORECASE,
)
_QTY_ONLY_RE = re.compile(r"^\d+\s*[xX×]$")


def _union_bbox(b1: list[int], b2: list[int]) -> list[int]:
    x0 = min(b1[0], b2[0])
    y0 = min(b1[1], b2[1])
    x1 = max(b1[0] + b1[2], b2[0] + b2[2])
    y1 = max(b1[1] + b1[3], b2[1] + b2[3])
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


def _horiz_overlap(b1: list[int], b2: list[int]) -> float:
    x0 = max(b1[0], b2[0])
    x1 = min(b1[0] + b1[2], b2[0] + b2[2])
    if x1 <= x0:
        return 0.0
    return (x1 - x0) / float(max(1, min(b1[2], b2[2])))


def merge_nearby_tokens(
    tokens: list[dict[str, Any]],
    gray: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Merge spatially adjacent tokens into unified callouts.

    Handles:
    1. Stacked vertical tolerances (e.g. '10.3', '+0.2', '0' -> '10.3 +0.2/0';
       '68', '+0.2', '-0.5' -> '68 +0.2/-0.5').
    2. Prefix quantities adjacent on the left ('2x' + 'Ø17.5' -> '2x Ø17.5').
    3. Inline tolerance suffixes adjacent on the right ('46.9' + '±0.2' -> '46.9 ±0.2').
    4. Multi-token GD&T frames aligned on the same horizontal row.
    """
    if not tokens:
        return []

    items = [
        {
            "text": str(t["text"]).strip(),
            "bbox": list(t["bbox"]),
            "confidence": float(t.get("confidence", 1.0)),
            "source": str(t.get("source", "unknown")),
            "page": int(t.get("page", 1)),
        }
        for t in tokens
        if str(t.get("text", "")).strip()
    ]
    # Drop duplicate sub-token fragments (e.g. bare '5' inside '3XR0.25') so they cannot steal stacked tolerances
    keep_items: list[dict[str, Any]] = []
    for idx_k, tk in enumerate(items):
        tk_txt = tk["text"]
        tk_b = tk["bbox"]
        tk_cx = tk_b[0] + tk_b[2] / 2.0
        tk_cy = tk_b[1] + tk_b[3] / 2.0
        is_sub_frag = False
        if len(tk_txt) <= 3 and re.fullmatch(r"[\d.]+", tk_txt):
            for idx_w, wk in enumerate(items):
                if idx_w == idx_k:
                    continue
                wk_txt = wk["text"]
                if len(wk_txt) <= len(tk_txt) + 1 or tk_txt not in wk_txt:
                    continue
                wb = wk["bbox"]
                # Preserve stacked lower-tolerance '0' / '0.0' sitting in the lower half of a combined '8+0.03' / '31.3+0.1' token
                if (
                    re.fullmatch(r"0(?:[.,]0+)?", tk_txt)
                    and ("+" in wk_txt or "-" in wk_txt)
                    and tk_b[1] >= wb[1] + max(4, int(round(0.22 * wb[3])))
                ):
                    continue
                if (wb[0] - 4) <= tk_cx <= (wb[0] + wb[2] + 4) and (wb[1] - 4) <= tk_cy <= (wb[1] + wb[3] + 4) and _horiz_overlap(tk_b, wb) >= 0.45:
                    is_sub_frag = True
                    break
        if not is_sub_frag:
            keep_items.append(tk)
    items = keep_items
    used = [False] * len(items)
    merged: list[dict[str, Any]] = []

    # Step 0: Join immediately-adjacent split decimal suffixes (e.g. '65' + '.00' -> '65.00', '0.5' + '0' -> '0.50'),
    # '@6' + 'PLACES' -> '@6 PLACES', Pro/E '#' + '0.5' -> '±0.5', and trailing degree glyphs ('40' + '$' -> '40°').
    for i, head in enumerate(list(items)):
        if used[i]:
            continue
        htxt = head["text"]
        if re.fullmatch(r"\d{2,3}:", htxt):
            head["text"] = htxt[:-1]
            htxt = head["text"]
        hb = head["bbox"]
        hcy = hb[1] + hb[3] / 2.0
        # Join '@6' + 'PLACES' / 'PLS' immediately so '@6' is never mistaken for Ø6
        if re.fullmatch(r"@\s*\d{1,3}", htxt):
            for j, pl_t in enumerate(items):
                if i == j or used[j] or not re.fullmatch(r"PLACES?\.?|PLS\.?", pl_t["text"], re.I):
                    continue
                db = pl_t["bbox"]
                dx = db[0] - (hb[0] + hb[2])
                if -2.0 <= dx <= max(28.0, 1.4 * hb[3]) and abs((db[1] + db[3] / 2.0) - hcy) <= 0.45 * max(hb[3], db[3]):
                    used[i] = True
                    used[j] = True
                    items.append({
                        "text": f"{htxt} {pl_t['text']}",
                        "bbox": _union_bbox(hb, db),
                        "confidence": round(min(head["confidence"], pl_t["confidence"]), 4),
                        "source": head["source"],
                        "page": head["page"],
                    })
                    used.append(False)
                    break
            continue
        # Join standalone Pro/E '#' ('±') token with immediately right-adjacent numeric tolerance (e.g. '#' + '0.5' -> '±0.5')
        if htxt == "#":
            for j, num_t in enumerate(items):
                if i == j or used[j] or not re.fullmatch(r"(?:\d+(?:[.,]\d+)?|[.,]\d+)", num_t["text"]):
                    continue
                db = num_t["bbox"]
                dx = db[0] - (hb[0] + hb[2])
                if -2.0 <= dx <= max(18.0, 0.95 * hb[3]) and abs((db[1] + db[3] / 2.0) - hcy) <= 0.45 * max(hb[3], db[3]):
                    used[i] = True
                    used[j] = True
                    new_txt = f"±{num_t['text']}"
                    new_bb = _union_bbox(hb, db)
                    new_conf = min(head["confidence"], num_t["confidence"])
                    # Also absorb trailing '$' / '°' right after '±2' (e.g. '#' + '2' + '$' -> '±2°')
                    for k, deg_k in enumerate(items):
                        if k in (i, j) or used[k] or deg_k["text"] not in ("$", "°"):
                            continue
                        kb = deg_k["bbox"]
                        kdx = kb[0] - (new_bb[0] + new_bb[2])
                        if -2.0 <= kdx <= max(16.0, 0.9 * new_bb[3]) and abs((kb[1] + kb[3] / 2.0) - hcy) <= 0.45 * max(new_bb[3], kb[3]):
                            used[k] = True
                            new_txt = f"{new_txt}°"
                            new_bb = _union_bbox(new_bb, kb)
                            new_conf = min(new_conf, deg_k["confidence"])
                            break
                    items.append({
                        "text": new_txt,
                        "bbox": new_bb,
                        "confidence": round(new_conf, 4),
                        "source": head["source"],
                        "page": head["page"],
                    })
                    used.append(False)
                    break
            continue
        # Join split trailing zero digit touching a decimal (e.g. '0.5' + '0' -> '0.50')
        if re.fullmatch(r"(?:[Øø⌀∅ΦφR]?\s*)?\d+[.,]\d+", htxt):
            for j, tz in enumerate(items):
                if i == j or used[j] or not re.fullmatch(r"\d", tz["text"]):
                    continue
                db = tz["bbox"]
                dx = db[0] - (hb[0] + hb[2])
                if -1.0 <= dx <= max(4.0, 0.16 * hb[3]) and abs((db[1] + db[3] / 2.0) - hcy) <= 0.25 * max(hb[3], db[3]):
                    used[i] = True
                    used[j] = True
                    items.append({
                        "text": f"{htxt}{tz['text']}",
                        "bbox": _union_bbox(hb, db),
                        "confidence": round(min(head["confidence"], tz["confidence"]), 4),
                        "source": head["source"],
                        "page": head["page"],
                    })
                    used.append(False)
                    break
        if not used[i] and re.fullmatch(r"(?:[Øø⌀∅ΦφR]?\s*)?\d+", htxt):
            for j, dec in enumerate(items):
                if i == j or used[j] or not re.fullmatch(r"[.,]\d{2,3}", dec["text"]):
                    continue
                db = dec["bbox"]
                dx = db[0] - (hb[0] + hb[2])
                if -2.0 <= dx <= max(8.0, 0.35 * hb[3]) and abs((db[1] + db[3] / 2.0) - hcy) <= 0.25 * max(hb[3], db[3]):
                    used[i] = True
                    used[j] = True
                    items.append({
                        "text": f"{htxt}{dec['text']}",
                        "bbox": _union_bbox(hb, db),
                        "confidence": round(min(head["confidence"], dec["confidence"]), 4),
                        "source": head["source"],
                        "page": head["page"],
                    })
                    used.append(False)
                    break
        if not used[i] and _NOMINAL_HEAD_RE.match(htxt):
            for j, deg_t in enumerate(items):
                if i == j or used[j] or deg_t["text"] not in ("$", "°"):
                    continue
                db = deg_t["bbox"]
                dx = db[0] - (hb[0] + hb[2])
                if -2.0 <= dx <= max(16.0, 0.9 * hb[3]) and abs((db[1] + db[3] / 2.0) - hcy) <= 0.45 * max(hb[3], db[3]):
                    used[i] = True
                    used[j] = True
                    items.append({
                        "text": f"{htxt}°",
                        "bbox": _union_bbox(hb, db),
                        "confidence": round(min(head["confidence"], deg_t["confidence"]), 4),
                        "source": head["source"],
                        "page": head["page"],
                    })
                    used.append(False)
                    break

    # Step 1: Merge vertically stacked tolerance pairs (e.g. "+0.2" above "0" or "0" above "-0.25")
    stacked_tol_indices: dict[int, dict[str, Any]] = {}
    for i, top in enumerate(items):
        if used[i]:
            continue
        is_zero_top = bool(re.fullmatch(r"0(?:[.,]0+)?", top["text"]))
        if not (is_zero_top or _STRICT_SIGNED_TOL_RE.match(top["text"])):
            continue
        tb = top["bbox"]
        best_j = None
        best_dist = 1e9
        for j, bot in enumerate(items):
            if i == j or used[j] or not _TOL_PART_RE.match(bot["text"]):
                continue
            if is_zero_top and not re.match(r"^-\s*(?:\d+(?:[.,]\d+)?|\.\d+)$", bot["text"]):
                continue
            bb = bot["bbox"]
            dy = bb[1] - (tb[1] + tb[3])
            max_h = max(tb[3], bb[3], 8)
            min_h = max(min(tb[3], bb[3]), 8)
            if -0.70 * max_h <= dy <= 0.65 * min_h and bb[1] >= tb[1] + max(4, int(round(0.18 * tb[3]))):
                overlap = _horiz_overlap(tb, bb)
                dx_left = abs(tb[0] - bb[0])
                if overlap >= 0.2 or dx_left <= 1.8 * max_h:
                    sc_st = abs(dy) + 0.1 * dx_left
                    if sc_st < best_dist:
                        best_dist = sc_st
                        best_j = j
        if best_j is not None:
            bot = items[best_j]
            used[i] = True
            used[best_j] = True
            t_top = top["text"].replace(" ", "")
            t_bot = bot["text"].replace(" ", "")
            stack_item = {
                "text": f"{t_top}/{t_bot}",
                "bbox": _union_bbox(tb, bot["bbox"]),
                "confidence": round(min(top["confidence"], bot["confidence"]), 4),
                "source": top["source"],
                "page": top["page"],
                "_is_tol_stack": True,
            }
            stacked_tol_indices[len(items)] = stack_item
            items.append(stack_item)
            used.append(False)

    # Step 1b: Handle cases where OCR already merged nominal + top tolerance (e.g. "10.3 +0.2" or "30-0,05")
    # and the lower tolerance ("0" or "-0.5" or "-0,20") sits directly below the right half of that token.
    _TRAIL_SIGNED_RE = re.compile(r"^(.*?\d)\s*([+-]\s*(?:\d+(?:[.,]\d+)?|\.\d+))$")
    for i, top in enumerate(list(items)):
        if used[i] or top.get("_is_tol_stack"):
            continue
        m_tr = _TRAIL_SIGNED_RE.match(top["text"])
        if not m_tr:
            continue
        tb = top["bbox"]
        rhs_x0 = tb[0] + int(tb[2] * 0.25)
        rhs_box = [rhs_x0, tb[1], max(1, tb[0] + tb[2] - rhs_x0), tb[3]]
        best_j = None
        best_dist = 1e9
        for j, bot in enumerate(items):
            if i == j or used[j] or not _TOL_PART_RE.match(bot["text"]):
                continue
            bb = bot["bbox"]
            dy = bb[1] - (tb[1] + tb[3])
            max_h = max(tb[3], bb[3], 8)
            min_h = max(min(tb[3], bb[3]), 8)
            if -0.70 * max_h <= dy <= 0.55 * min_h and bb[1] >= tb[1] + max(4, int(round(0.18 * tb[3]))):
                if _horiz_overlap(rhs_box, bb) >= 0.2 or abs(rhs_x0 - bb[0]) <= 1.8 * max_h:
                    sc_sb = abs(dy) + 0.1 * abs(rhs_x0 - bb[0])
                    if sc_sb < best_dist:
                        best_dist = sc_sb
                        best_j = j
        if best_j is not None:
            bot = items[best_j]
            used[i] = True
            used[best_j] = True
            t_bot = bot["text"].replace(" ", "")
            items.append({
                "text": f"{m_tr.group(1).strip()} {m_tr.group(2).replace(' ', '')}/{t_bot}",
                "bbox": _union_bbox(tb, bot["bbox"]),
                "confidence": round(min(top["confidence"], bot["confidence"]), 4),
                "source": top["source"],
                "page": top["page"],
            })
            used.append(False)

    # Step 1c: Merge ASME stacked high-over-low limit dimensions (e.g. "44.60" directly above "44.45",
    # "36.0" above "35.5", "100" above "99", "6.6" above "6.1") into a single range callout ("44.45-44.60").
    # Guard strictly against ordinate ladders (which increase downward and form 3+ item vertical columns).
    _PLAIN_LIMIT_NUM_RE = re.compile(r"^(?:[Øø⌀∅Φφ]\s*)?(\d+(?:[.,]\d+)?)$")
    _lim_cands: list[tuple[int, float, bool, list[int]]] = []
    for idx_l, it_l in enumerate(items):
        if used[idx_l] or it_l.get("_is_tol_stack"):
            continue
        m_ln = _PLAIN_LIMIT_NUM_RE.fullmatch(it_l["text"].strip())
        if not m_ln:
            continue
        try:
            lv = float(m_ln.group(1).replace(",", "."))
        except ValueError:
            continue
        if lv > 0.0:
            has_dia_l = bool(re.match(r"^[Øø⌀∅Φφ]", it_l["text"].strip()))
            _lim_cands.append((idx_l, lv, has_dia_l, it_l["bbox"]))

    # Identify tokens belonging to >= 3-element vertical numeric columns (ordinate stacks) so we never merge them
    _in_ordinate_col: set[int] = set()
    for i_a, _, _, ba in _lim_cands:
        acx = ba[0] + ba[2] / 2.0
        col_peers = [
            i_b for i_b, _, _, bb in _lim_cands
            if abs((bb[0] + bb[2] / 2.0) - acx) <= max(22.0, 0.75 * max(ba[2], bb[2]))
            and abs(bb[1] - ba[1]) <= max(260.0, 10.0 * max(ba[3], bb[3]))
        ]
        if len(col_peers) >= 3:
            _in_ordinate_col.update(col_peers)

    for i_u, v_u, dia_u, bu in _lim_cands:
        if used[i_u] or i_u in _in_ordinate_col:
            continue
        uh = max(bu[3], 8)
        ucx = bu[0] + bu[2] / 2.0
        best_l = None
        best_dy = 1e9
        for i_l, v_l, dia_l, bl in _lim_cands:
            if i_l == i_u or used[i_l] or i_l in _in_ordinate_col or dia_l:
                continue
            if not (v_u > v_l > 0.0):
                continue
            rel_diff = (v_u - v_l) / v_u
            if not (0.0 < rel_diff <= 0.12):
                continue
            lh = max(bl[3], 8)
            if not (0.72 <= (uh / float(lh)) <= 1.38):
                continue
            dy = bl[1] - (bu[1] + bu[3])
            if not (-4 <= dy <= max(14, int(0.55 * max(uh, lh)))):
                continue
            lcx = bl[0] + bl[2] / 2.0
            if _horiz_overlap(bu, bl) >= 0.40 or abs(ucx - lcx) <= 0.55 * max(bu[2], bl[2]):
                if dy < best_dy:
                    best_dy = dy
                    best_l = (i_l, bl)
        if best_l is not None:
            i_l, bl = best_l
            used[i_u] = True
            used[i_l] = True
            top_s = items[i_u]["text"].strip().lstrip("Øø⌀∅Φφ ")
            bot_s = items[i_l]["text"].strip()
            pfx_d = "Ø" if dia_u else ""
            items.append({
                "text": f"{pfx_d}{bot_s}-{top_s}",
                "bbox": _union_bbox(bu, bl),
                "confidence": round(min(items[i_u]["confidence"], items[i_l]["confidence"]), 4),
                "source": items[i_u]["source"],
                "page": items[i_u]["page"],
            })
            used.append(False)

    # Step 2: Attach tolerance / stacked tolerance / MAX / MIN to nominal dimension on the left (or vertical adjacent)
    for i, nom in enumerate(items):
        if used[i] or nom.get("_is_tol_stack"):
            continue
        if not _NOMINAL_HEAD_RE.match(nom["text"]):
            continue
        nb = nom["bbox"]
        nw, nh = max(nb[2], 8), max(nb[3], 8)
        nom_cx = nb[0] + nb[2] / 2.0
        nom_cy = nb[1] + nb[3] / 2.0
        is_vert_nom = nb[3] >= 1.65 * nb[2]

        # Check right-adjacent tolerance (single or stacked), or stacked vertical tolerance above/below/beside a vertical nominal
        best_j = None
        best_dist = 1e9
        for j, tol in enumerate(items):
            if i == j or used[j]:
                continue
            if not (tol.get("_is_tol_stack") or _TOL_PART_RE.match(tol["text"])):
                continue
            tb = tol["bbox"]
            dx = tb[0] - (nb[0] + nb[2])
            ref_h = min(nh, max(tb[3], 8)) if is_vert_nom else nh
            if -0.25 * ref_h <= dx <= 3.0 * ref_h:
                tol_cy = tb[1] + tb[3] / 2.0
                max_cy_diff = (1.1 * nh if is_vert_nom else 0.55 * max(nh, tb[3]))
                cy_diff = abs(nom_cy - tol_cy)
                if cy_diff <= max_cy_diff:
                    sc_h = abs(dx) + 2.5 * cy_diff
                    if sc_h < best_dist:
                        best_dist = sc_h
                        best_j = j
            elif is_vert_nom:
                # Vertical dimension where tolerance sits directly above, below, or overlapping horizontally
                tol_cx = tb[0] + tb[2] / 2.0
                tol_cy = tb[1] + tb[3] / 2.0
                v_gap = max(0.0, tb[1] - (nb[1] + nb[3]), nb[1] - (tb[1] + tb[3]))
                h_dist = abs(tol_cx - nom_cx)
                if v_gap <= 1.5 * nw and h_dist <= 1.8 * nw:
                    score = v_gap + 0.5 * h_dist
                    if score < best_dist:
                        best_dist = score
                        best_j = j
        if best_j is not None:
            tol = items[best_j]
            used[i] = True
            used[best_j] = True
            tol_txt_clean = re.sub(r"^(0[.,]\d{1,3})\s+(-\s*0[.,]\d{1,3})$", r"+\1/\2", tol["text"]).replace(" ", "")
            joined = {
                "text": f"{nom['text']} {tol_txt_clean}",
                "bbox": _union_bbox(nb, tol["bbox"]),
                "confidence": round(min(nom["confidence"], tol["confidence"]), 4),
                "source": nom["source"],
                "page": nom["page"],
            }
            # If this vertical nominal still has another single signed/zero tolerance token on the opposite end (e.g. "+0.2" / "25.9" / "0"), attach it too
            if is_vert_nom and "/" not in tol["text"] and _TOL_PART_RE.match(tol["text"]):
                jb = joined["bbox"]
                for k, tol2 in enumerate(items):
                    if k in (i, best_j) or used[k] or tol2.get("_is_tol_stack") or not _TOL_PART_RE.match(tol2["text"]):
                        continue
                    t2b = tol2["bbox"]
                    v_gap2 = max(0.0, t2b[1] - (jb[1] + jb[3]), jb[1] - (t2b[1] + t2b[3]))
                    h_dist2 = abs((t2b[0] + t2b[2] / 2.0) - nom_cx)
                    if v_gap2 <= 1.5 * nw and h_dist2 <= 1.8 * nw:
                        used[k] = True
                        t1_s = tol["text"].replace(" ", "")
                        t2_s = tol2["text"].replace(" ", "")
                        joined["text"] = f"{nom['text']} {t1_s}/{t2_s}"
                        joined["bbox"] = _union_bbox(jb, t2b)
                        joined["confidence"] = round(min(joined["confidence"], tol2["confidence"]), 4)
                        break
            items.append(joined)
            used.append(False)

    # Step 2b: Merge nominal + bare unsigned tolerance separated by a vector-drawn '±' glyph
    # (both linear/diameter decimals like '3.56' + [±] + '0.05' and angles like '40°' + [±] + '1°')
    _PLAIN_NOM_RE = re.compile(r"^(?:[Øø⌀∅ΦφR]\s*)?\d+(?:[.,]\d+)?°?$")
    _BARE_DEC_TOL_RE = re.compile(r"^0[.,]\d{1,3}$")
    _BARE_ANG_TOL_RE = re.compile(r"^\d+(?:[.,]\d+)?°$")
    def _gap_has_pm_ink(bx_a: Sequence[int], bx_b: Sequence[int], orient: str) -> bool:
        if gray is None or gray.size == 0:
            return False
        gh_g, gw_g = gray.shape[:2]
        if orient == "h":
            gx0 = max(0, min(bx_a[0] + bx_a[2], bx_b[0]))
            gx1 = min(gw_g, max(bx_a[0] + bx_a[2], bx_b[0]))
            gy0 = max(0, min(bx_a[1], bx_b[1]) + 2)
            gy1 = min(gh_g, max(bx_a[1] + bx_a[3], bx_b[1] + bx_b[3]) - 2)
        elif orient == "v":
            gx0 = max(0, min(bx_a[0], bx_b[0]) + 2)
            gx1 = min(gw_g, max(bx_a[0] + bx_a[2], bx_b[0] + bx_b[2]) - 2)
            gy0 = max(0, bx_b[1] + bx_b[3])
            gy1 = min(gh_g, bx_a[1])
        else:
            acx, acy = bx_a[0] + bx_a[2] / 2.0, bx_a[1] + bx_a[3] / 2.0
            bcx, bcy = bx_b[0] + bx_b[2] / 2.0, bx_b[1] + bx_b[3] / 2.0
            mcx, mcy = int(round((acx + bcx) / 2.0)), int(round((acy + bcy) / 2.0))
            gx0, gx1 = max(0, mcx - 12), min(gw_g, mcx + 12)
            gy0, gy1 = max(0, mcy - 12), min(gh_g, mcy + 12)
        if gx1 - gx0 < 3 or gy1 - gy0 < 3:
            return False
        crop = gray[gy0:gy1, gx0:gx1]
        if orient == "d":
            dk = crop < 210
            if float(np.max(np.mean(dk, axis=1))) >= 0.70 or float(np.max(np.mean(dk, axis=0))) >= 0.70:
                return False
        return float(np.mean(crop < 210)) >= 0.04

    for i, nom in enumerate(list(items)):
        if used[i] or not _PLAIN_NOM_RE.match(nom["text"]):
            continue
        # Sub-1mm bare decimals like "0.05" or "0,01" inside GD&T FCF boxes must never steal an adjacent GD&T cell via ±
        if nom["text"].lstrip("Øø⌀∅ΦφR ").startswith(("0.", "0,")):
            continue
        nb = nom["bbox"]
        nw, nh = max(nb[2], 8), max(nb[3], 8)
        ncx, ncy = nb[0] + nb[2] / 2.0, nb[1] + nb[3] / 2.0
        is_ang_nom = nom["text"].endswith("°")
        best_j = None
        best_sc = 1e9
        for j, tol in enumerate(items):
            if i == j or used[j]:
                continue
            if is_ang_nom:
                if not (_BARE_ANG_TOL_RE.match(tol["text"]) or _BARE_DEC_TOL_RE.match(tol["text"])):
                    continue
            elif not _BARE_DEC_TOL_RE.match(tol["text"]):
                continue
            tb = tol["bbox"]
            tw, th = max(tb[2], 8), max(tb[3], 8)
            tcx, tcy = tb[0] + tb[2] / 2.0, tb[1] + tb[3] / 2.0
            h_gap = tb[0] - (nb[0] + nb[2])
            v_gap_above = nb[1] - (tb[1] + tb[3])
            is_h = (2.0 if is_ang_nom else 4.0) <= h_gap <= 36.0 and abs(ncy - tcy) <= 0.45 * max(nh, th) and abs(nb[1] - tb[1]) <= 12.0
            is_v = 4.0 <= v_gap_above <= 36.0 and abs(nb[0] - tb[0]) <= 8.0 and abs(nw - tw) <= 10.0 and nw >= 30.0
            center_dist = math.hypot(tcx - ncx, tcy - ncy)
            is_d = (
                not is_h
                and not is_v
                and min(nb[2], nb[3], tb[2], tb[3]) >= 28
                and 20.0 <= center_dist <= 1.25 * max(nw, nh, tw, th)
                and abs(tcx - ncx) >= 0.35 * center_dist
                and abs(nh - th) <= 14.0
            )
            if is_h and _gap_has_pm_ink(nb, tb, "h"):
                sc = h_gap
            elif is_v and _gap_has_pm_ink(nb, tb, "v"):
                sc = v_gap_above
            elif is_d and _gap_has_pm_ink(nb, tb, "d"):
                sc = center_dist
            else:
                continue
            if sc < best_sc:
                best_sc = sc
                best_j = j
        if best_j is not None:
            tol = items[best_j]
            used[i] = True
            used[best_j] = True
            items.append({
                "text": f"{nom['text']}±{tol['text']}",
                "bbox": _union_bbox(nb, tol["bbox"]),
                "confidence": round(min(nom["confidence"], tol["confidence"]), 4),
                "source": nom["source"],
                "page": nom["page"],
            })
            used.append(False)

    # Step 2c: Join diagonal/tilted single-letter radius/diameter prefixes ("R" + "0,25") and trailing "MAX"/"MIN" modifiers
    for i, pref in enumerate(list(items)):
        if used[i] or pref["text"] not in ("R", "Ø", "C", "M"):
            continue
        pb = pref["bbox"]
        pcx, pcy = pb[0] + pb[2] / 2.0, pb[1] + pb[3] / 2.0
        best_j = None
        best_d = 1e9
        for j, num in enumerate(items):
            if i == j or used[j] or not re.match(r"^\d+(?:[.,]\d+)?$", num["text"]):
                continue
            nb_r = num["bbox"]
            d = math.hypot((nb_r[0] + nb_r[2] / 2.0) - pcx, (nb_r[1] + nb_r[3] / 2.0) - pcy)
            if d <= max(60.0, 1.35 * max(pb[3], nb_r[3], pb[2], nb_r[2])) and d < best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            num = items[best_j]
            used[i] = True
            used[best_j] = True
            items.append({
                "text": f"{pref['text']}{num['text']}",
                "bbox": _union_bbox(pb, num["bbox"]),
                "confidence": round(min(pref["confidence"], num["confidence"]), 4),
                "source": pref["source"],
                "page": pref["page"],
            })
            used.append(False)

    for i, mod in enumerate(list(items)):
        if used[i] or mod["text"].upper() not in ("MAX", "MIN"):
            continue
        mb = mod["bbox"]
        mcx, mcy = mb[0] + mb[2] / 2.0, mb[1] + mb[3] / 2.0
        best_j = None
        best_d = 1e9
        for j, base in enumerate(items):
            if i == j or used[j] or not re.match(r"^(?:[ØR]\s*)?\d+(?:[.,]\d+)?(?:[±+-].+)?$", base["text"], re.I):
                continue
            bb_m = base["bbox"]
            d = math.hypot((bb_m[0] + bb_m[2] / 2.0) - mcx, (bb_m[1] + bb_m[3] / 2.0) - mcy)
            if d <= max(90.0, 1.8 * max(mb[3], bb_m[3], mb[2], bb_m[2])) and d < best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            base = items[best_j]
            used[i] = True
            used[best_j] = True
            items.append({
                "text": f"{base['text']} {mod['text']}",
                "bbox": _union_bbox(base["bbox"], mb),
                "confidence": round(min(base["confidence"], mod["confidence"]), 4),
                "source": base["source"],
                "page": base["page"],
            })
            used.append(False)

    # Step 2d: Attach trailing ISO fit code (e.g. 'H7', 'g6', 'js6') directly right of a dimension ('28 +0.021/0' + 'H7')
    _ISO_FIT_TOK_RE = re.compile(r"^(?:[HhGgFfEeDdCcKkMmNnPpRrSsTtUuXxZz]|js|JS)[4-9]$|^[HhGg]1[0-2]$")
    for i, fit_t in enumerate(list(items)):
        if used[i] or not _ISO_FIT_TOK_RE.fullmatch(fit_t["text"]):
            continue
        fb = fit_t["bbox"]
        fcy = fb[1] + fb[3] / 2.0
        best_j = None
        best_dx = 1e9
        for j, base in enumerate(items):
            if i == j or used[j]:
                continue
            if not re.match(r"^(?:\d+\s*[xX×]\s*)?(?:[Øø⌀∅Φφ]\s*)?\d+(?:[.,]\d+)?(?:\s*[±+-].+)?$", base["text"]):
                continue
            bb_f = base["bbox"]
            dx = fb[0] - (bb_f[0] + bb_f[2])
            bcy_f = bb_f[1] + bb_f[3] / 2.0
            if -4.0 <= dx <= max(28.0, 1.4 * fb[3]) and abs(fcy - bcy_f) <= max(14.0, 0.75 * max(bb_f[3], fb[3])):
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
        if best_j is not None:
            base = items[best_j]
            used[i] = True
            used[best_j] = True
            items.append({
                "text": f"{base['text']} {fit_t['text']}",
                "bbox": _union_bbox(base["bbox"], fb),
                "confidence": round(min(base["confidence"], fit_t["confidence"]), 4),
                "source": base["source"],
                "page": base["page"],
            })
            used.append(False)

    # Step 3: Attach prefix quantity ("2x", "4X") to immediately right-adjacent callout
    for i, qty in enumerate(items):
        if used[i] or not _QTY_ONLY_RE.match(qty["text"]):
            continue
        qb = qty["bbox"]
        qh = max(qb[3], 8)
        q_cy = qb[1] + qb[3] / 2.0
        best_j = None
        best_dx = 1e9
        for j, rhs in enumerate(items):
            if i == j or used[j] or _QTY_ONLY_RE.match(rhs["text"]):
                continue
            rb = rhs["bbox"]
            dx = rb[0] - (qb[0] + qb[2])
            r_cy = rb[1] + rb[3] / 2.0
            if -0.2 * qh <= dx <= 2.5 * qh and abs(q_cy - r_cy) <= 0.85 * max(qh, rb[3]):
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
        if best_j is not None:
            rhs = items[best_j]
            used[i] = True
            used[best_j] = True
            items.append({
                "text": f"{qty['text']} {rhs['text']}",
                "bbox": _union_bbox(qb, rhs["bbox"]),
                "confidence": round(min(qty["confidence"], rhs["confidence"]), 4),
                "source": qty["source"],
                "page": qty["page"],
            })
            used.append(False)

    # Step 4: Merge remaining horizontally adjacent tokens on the same baseline (e.g. GD&T frames or notes words)
    _STANDALONE_DIM_RE = re.compile(r"^(?:\d+\s*[xX×]\s*)?(?:[Øø⌀∅ΦφRQD]\s*)?\d+(?:[.,]\d+)?(?:\s*[±*+\-/].+)?$")
    rem = [items[i] for i in range(len(items)) if not used[i]]
    rem.sort(key=lambda it: (it["bbox"][1], it["bbox"][0]))

    lines_grouped: list[dict[str, Any]] = []
    for it in rem:
        ib = it["bbox"]
        iw, ih = max(ib[2], 8), max(ib[3], 8)
        icy = ib[1] + ib[3] / 2.0
        txt_s = it["text"].strip()
        # Only treat tall boxes as 90°-rotated vertical tokens when they have >= 3 chars or extreme aspect ratio,
        # OR are OCR-rotated; 1-2 char horizontal tokens (e.g. '1', '18', '54') naturally have font height > width in PDFs.
        is_vert_it = (
            any(ch.isdigit() for ch in txt_s)
            and (
                it.get("_rot_dir") is not None
                or (len(txt_s) >= 3 and ib[3] >= 1.30 * ib[2])
                or (len(txt_s) == 2 and ib[3] >= 2.05 * ib[2])
                or (len(txt_s) <= 2 and ib[3] >= 1.30 * ib[2] and it.get("source") != "pymupdf")
            )
        )
        attached = False
        # Only auto-join if tight horizontal proximity (< 1.2 * line height) and same baseline (never horizontally glue vertical tokens)
        if not is_vert_it:
            for prev in reversed(lines_grouped):
                pb = prev["bbox"]
                p_txt = prev["text"].strip()
                is_vert_prev = (
                    any(ch.isdigit() for ch in p_txt)
                    and (
                        (len(p_txt) >= 3 and pb[3] >= 1.30 * pb[2])
                        or (len(p_txt) == 2 and pb[3] >= 2.05 * pb[2])
                        or (len(p_txt) <= 2 and pb[3] >= 1.30 * pb[2] and prev.get("source") != "pymupdf")
                    )
                )
                if is_vert_prev:
                    continue
                ph = max(pb[3], 8)
                pcy = pb[1] + pb[3] / 2.0
                if abs(icy - pcy) <= 0.55 * max(ih, ph):
                    dx = ib[0] - (pb[0] + pb[2])
                    if -0.2 * ph <= dx <= 1.2 * max(ih, ph):
                        # Avoid gluing two independent numeric dimensions together
                        if _STANDALONE_DIM_RE.match(prev["text"]) and _STANDALONE_DIM_RE.match(it["text"]):
                            continue
                        prev["text"] = f"{prev['text']} {it['text']}"
                        prev["bbox"] = _union_bbox(pb, ib)
                        prev["confidence"] = round(min(prev["confidence"], it["confidence"]), 4)
                        attached = True
                        break
        if not attached:
            lines_grouped.append({
                "text": it["text"],
                "bbox": list(ib),
                "confidence": it["confidence"],
                "source": it["source"],
                "page": it["page"],
            })

    for g in lines_grouped:
        g.pop("_is_tol_stack", None)
        merged.append(g)

    merged.sort(key=lambda m: (m["bbox"][1], m["bbox"][0]))
    return merged


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def _has_usable_pdf_text_layer(raw_words: Sequence[Any], page_w_pt: float, page_h_pt: float) -> bool:
    """Return False when a PDF's text layer contains only giant watermark text or stamp words with no digits.

    Many CAD PDFs have vector-stroked/outlined dimensions plus a stamped text watermark
    (e.g. 'DFM ONLY', 'DRAFT', 'CONFIDENTIAL'). Treating those 1-4 non-numeric words as a
    real vector text layer skips OCR entirely and yields 0 extracted characteristics.
    """
    if not raw_words:
        return False
    pw = max(1.0, float(page_w_pt))
    ph = max(1.0, float(page_h_pt))
    usable: list[str] = []
    for entry in raw_words:
        if len(entry) < 5:
            continue
        x0, y0, x1, y1, word = float(entry[0]), float(entry[1]), float(entry[2]), float(entry[3]), str(entry[4]).strip()
        if not word:
            continue
        ww = max(0.0, x1 - x0)
        wh = max(0.0, y1 - y0)
        # Skip giant overlay watermark words spanning >= 18% of sheet width or height
        if ww >= 0.18 * pw or wh >= 0.18 * ph:
            continue
        usable.append(word)
    if not usable:
        return False
    if len(usable) < 5 and not any(any(ch.isdigit() for ch in w) for w in usable):
        return False
    return True


def _extract_pdf_watermark_bboxes(raw_words: Sequence[Any], page_w_pt: float, page_h_pt: float) -> list[Any]:
    """Identify giant diagonal/overlay watermark words so OCR fallback knows a watermark was present."""
    pw = max(1.0, float(page_w_pt))
    ph = max(1.0, float(page_h_pt))
    wm: list[Any] = []
    for entry in raw_words:
        if len(entry) < 5:
            continue
        x0, y0, x1, y1, word = float(entry[0]), float(entry[1]), float(entry[2]), float(entry[3]), str(entry[4]).strip()
        if not word:
            continue
        if (x1 - x0) >= 0.18 * pw or (y1 - y0) >= 0.18 * ph:
            wm.append(entry)
    return wm


def ingest_drawing(file_path: str | Path, max_pages: int = 5, force_ocr: bool = False) -> list[IngestPageResult]:
    """Ingest a PDF or raster drawing (PNG/JPG/WEBP/BMP/TIFF) into standardized page records.

    - For PDFs with an embedded text layer (when `force_ocr` is False): extracts words
      directly with PyMuPDF (no OCR) and renders the page image at ~300 DPI.
    - For scanned PDFs, vector-stroked PDFs, `force_ocr=True`, or raster images:
      rasterizes/upscales, deskews, denoises with OpenCV, and runs the OCR cascade.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Drawing file not found: {path}")

    ext = path.suffix.lower()
    file_md5 = hashlib.md5(path.read_bytes()).hexdigest()
    results: list[IngestPageResult] = []

    if ext == ".pdf":
        import pymupdf
        doc = pymupdf.open(str(path))
        try:
            for idx, page in enumerate(doc):
                if idx >= max_pages:
                    break
                page_num = idx + 1
                rect = page.rect
                max_pt = max(rect.width, rect.height, 1.0)
                # 300 DPI, bounded so large architectural/E-size sheets don't exceed MAX_RASTER_DIM
                dpi = max(72, int(round(min(TARGET_PDF_DPI, MAX_RASTER_DIM / (max_pt / 72.0)))))
                scale = dpi / 72.0

                raw_words = [] if force_ocr else page.get_text("words")  # (x0, y0, x1, y1, word, block_no, line_no, word_no)
                if raw_words and not _has_usable_pdf_text_layer(raw_words, rect.width, rect.height):
                    wm_words = _extract_pdf_watermark_bboxes(raw_words, rect.width, rect.height)
                    logger.info(
                        "PDF page %d text layer has only watermark/non-numeric stamp text (%d word(s), %d giant watermark(s)); falling back to OCR.",
                        page_num,
                        len(raw_words),
                        len(wm_words),
                    )
                    raw_words = []
                if raw_words:
                    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
                    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
                    del pix
                    img_h, img_w = gray.shape[:2]
                    embedded_imgs, img_cov, _ = _extract_embedded_images_info(page, scale, img_w, img_h)
                    has_sig_img = (
                        img_cov >= _SIGNIFICANT_IMAGE_COVERAGE
                        or any(e["coverage"] >= _SIGNIFICANT_IMAGE_COVERAGE for e in embedded_imgs)
                    )

                    # Exact DrawTo3D-style rawdict extraction: rotation_matrix, font size, angle,
                    # CAD symbol-font decoding, and vector-drawn Ø / ± / ° / [basic] / surface-finish recovery
                    vec_segs_raw: list[list[int]] = []
                    vec_meta: dict[str, Any] = {}
                    pm_tokens: list[dict[str, Any]] = []
                    try:
                        from .pdf_vector_extract import extract_pdf_vector_data

                        pm_tokens, vec_segs_raw, vec_meta = extract_pdf_vector_data(
                            page,
                            dpi_scale=scale,
                            page_num=page_num,
                            max_img_dim=max(img_w, img_h),
                        )
                    except Exception as exc:
                        logger.debug("rawdict vector PDF extraction fell back to words (%s)", exc)
                        pm_tokens = []
                        vec_segs_raw = []
                        vec_meta = {}

                    if not pm_tokens:
                        for x0, y0, x1, y1, word, *_ in raw_words:
                            w_str = str(word).strip()
                            if not w_str:
                                continue
                            px0 = max(0, int(round(x0 * scale)))
                            py0 = max(0, int(round(y0 * scale)))
                            px1 = max(px0 + 1, int(round(x1 * scale)))
                            py1 = max(py0 + 1, int(round(y1 * scale)))
                            pm_tokens.append(
                                Token(
                                    text=w_str,
                                    bbox=[px0, py0, px1 - px0, py1 - py0],
                                    confidence=1.0,
                                    source="pymupdf",
                                    page=page_num,
                                ).to_dict()
                            )

                    if has_sig_img:
                        ocr_img_tokens, ocr_eng, ocr_timings = _ocr_embedded_image_regions(
                            page,
                            page_num,
                            dpi,
                            img_w,
                            img_h,
                            embedded_imgs,
                            file_md5=file_md5,
                        )
                        tokens = _merge_hybrid_tokens(pm_tokens, ocr_img_tokens)
                        callouts = merge_nearby_tokens(tokens, gray=gray)
                        ocr_callout_cnt = sum(1 for c in callouts if c.get("source") == "ocr-image")
                        logger.info(
                            "Ingested HYBRID PDF page %d (%d pymupdf + %d ocr-image tokens -> %d callouts, img_cov=%.1f%%, %.1f DPI)",
                            page_num,
                            len(pm_tokens),
                            sum(1 for t in tokens if t.get("source") == "ocr-image"),
                            len(callouts),
                            img_cov * 100.0,
                            dpi,
                        )
                        results.append(
                            IngestPageResult(
                                page=page_num,
                                width=img_w,
                                height=img_h,
                                dpi=round(dpi, 1),
                                has_text_layer=True,
                                deskew_angle=0.0,
                                ocr_engine=ocr_eng,
                                tokens=tokens,
                                callouts=callouts,
                                gray_image=gray,
                                ocr_timings=ocr_timings,
                                page_kind="HYBRID",
                                embedded_images=embedded_imgs,
                                embedded_image_coverage=img_cov,
                                ocr_image_callout_count=ocr_callout_cnt,
                                orig_width=img_w,
                                orig_height=img_h,
                                image_clarity=assess_image_clarity(
                                    gray,
                                    tokens,
                                    page_kind="HYBRID",
                                    orig_width=img_w,
                                    orig_height=img_h,
                                    ocr_engine=ocr_eng,
                                ),
                            )
                        )
                    else:
                        callouts = merge_nearby_tokens(pm_tokens, gray=gray)
                        vec_segs = list(vec_segs_raw)
                        if not vec_segs:
                            try:
                                max_dim = max(img_w, img_h)
                                for d_path in page.get_drawings():
                                    for d_item in d_path.get("items") or []:
                                        if d_item[0] == "l":
                                            p0, p1 = d_item[1], d_item[2]
                                            sx0, sy0 = int(round(p0.x * scale)), int(round(p0.y * scale))
                                            sx1, sy1 = int(round(p1.x * scale)), int(round(p1.y * scale))
                                            seg_len = math.hypot(sx1 - sx0, sy1 - sy0)
                                            if 1.5 <= seg_len <= 0.65 * max_dim:
                                                vec_segs.append([sx0, sy0, sx1, sy1])
                            except Exception:
                                vec_segs = []
                        logger.info(
                            "Ingested PDF page %d via PyMuPDF rawdict layer (%d tokens -> %d callouts, %d vector segs, "
                            "vec_Ø=%d vec_±=%d vec_°=%d basic=%d sf=%d, %.1f DPI)",
                            page_num,
                            len(pm_tokens),
                            len(callouts),
                            len(vec_segs),
                            int(vec_meta.get("vector_diameter_recovered") or 0),
                            int(vec_meta.get("vector_pm_recovered") or 0),
                            int(vec_meta.get("vector_degree_recovered") or 0),
                            int(vec_meta.get("basic_box_count") or 0),
                            int(vec_meta.get("surface_finish_count") or 0),
                            dpi,
                        )
                        results.append(
                            IngestPageResult(
                                page=page_num,
                                width=img_w,
                                height=img_h,
                                dpi=round(dpi, 1),
                                has_text_layer=True,
                                deskew_angle=0.0,
                                ocr_engine=None,
                                tokens=pm_tokens,
                                callouts=callouts,
                                gray_image=gray,
                                page_kind="VECTOR",
                                embedded_images=embedded_imgs,
                                embedded_image_coverage=img_cov,
                                ocr_image_callout_count=0,
                                orig_width=img_w,
                                orig_height=img_h,
                                vector_segments=vec_segs,
                                image_clarity=assess_image_clarity(
                                    gray,
                                    pm_tokens,
                                    page_kind="VECTOR",
                                    orig_width=img_w,
                                    orig_height=img_h,
                                    ocr_engine=None,
                                ),
                            )
                        )
                else:
                    # Scanned or vector-stroked PDF (or force_ocr): render RGB to strip red watermarks, auto-orient 90/270, deskew, denoise, OCR
                    pix_rgb = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
                    rgb = np.frombuffer(pix_rgb.samples, dtype=np.uint8).reshape(pix_rgb.height, pix_rgb.width, 3).copy()
                    del pix_rgb
                    bgr_raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    del rgb
                    b_ch, g_ch, r_ch = cv2.split(bgr_raw)
                    red_excess_px = int(np.sum((r_ch.astype(np.int16) - np.maximum(b_ch, g_ch).astype(np.int16)) >= 28))
                    del b_ch, g_ch, r_ch
                    gray = _remove_red_watermark_to_gray(bgr_raw)
                    del bgr_raw
                    gray, page_rot_deg = _auto_orient_raster_page(gray)
                    gray, angle = _deskew_image(gray)
                    clean = _denoise_image(gray)
                    embedded_imgs_r, img_cov_r, _ = _extract_embedded_images_info(
                        page, scale, int(clean.shape[1]), int(clean.shape[0])
                    )
                    for ei in embedded_imgs_r:
                        ei["ocr_applied"] = True
                    tokens, eng = _ocr_gray_image(clean, page=page_num, file_md5=f"{file_md5}_rot{page_rot_deg}", render_dpi=dpi)
                    callouts = merge_nearby_tokens(tokens, gray=gray)
                    timings_out = dict(_LAST_OCR_TIMINGS)
                    timings_out["page_rotation_deg"] = page_rot_deg
                    timings_out["red_watermark_pixels_removed"] = red_excess_px
                    timings_out["red_watermark_removed"] = bool(red_excess_px >= 100)
                    logger.info(
                        "Ingested PDF page %d via OCR (%s: %d tokens -> %d callouts, %.1f DPI, rot=%d°, deskew=%.2f°)",
                        page_num, eng, len(tokens), len(callouts), dpi, page_rot_deg, angle,
                    )
                    gw, gh = int(gray.shape[1]), int(gray.shape[0])
                    results.append(
                        IngestPageResult(
                            page=page_num,
                            width=gw,
                            height=gh,
                            dpi=round(dpi, 1),
                            has_text_layer=False,
                            deskew_angle=angle,
                            ocr_engine=eng,
                            tokens=tokens,
                            callouts=callouts,
                            gray_image=gray,
                            ocr_timings=timings_out,
                            page_kind="RASTER",
                            embedded_images=embedded_imgs_r,
                            embedded_image_coverage=img_cov_r,
                            ocr_image_callout_count=len(callouts),
                            orig_width=gw,
                            orig_height=gh,
                            image_clarity=assess_image_clarity(
                                gray,
                                tokens,
                                page_kind="RASTER",
                                orig_width=gw,
                                orig_height=gh,
                                ocr_engine=eng,
                            ),
                        )
                    )
        finally:
            doc.close()
        return results

    # Raster image formats (.png, .jpg, .jpeg, .webp, .bmp, .tif, .tiff)
    gray = _load_raster_gray(path)
    orig_h, orig_w = int(gray.shape[0]), int(gray.shape[1])
    gray, up_scale = _upscale_if_needed(gray)
    gray, angle = _deskew_image(gray)
    clean = _denoise_image(gray)
    est_dpi = round(150.0 * up_scale, 1)
    tokens, eng = _ocr_gray_image(clean, page=1, file_md5=file_md5, render_dpi=est_dpi)
    callouts = merge_nearby_tokens(tokens, gray=clean)
    logger.info(
        "Ingested image %s via OCR (%s: %d tokens -> %d callouts, upscale=%.2fx, deskew=%.2f°)",
        path.name, eng, len(tokens), len(callouts), up_scale, angle,
    )
    results.append(
        IngestPageResult(
            page=1,
            width=int(gray.shape[1]),
            height=int(gray.shape[0]),
            dpi=est_dpi,
            has_text_layer=False,
            deskew_angle=angle,
            ocr_engine=eng,
            tokens=tokens,
            callouts=callouts,
            gray_image=gray,
            ocr_timings=dict(_LAST_OCR_TIMINGS),
            orig_width=orig_w,
            orig_height=orig_h,
            image_clarity=assess_image_clarity(
                gray,
                tokens,
                page_kind="RASTER",
                orig_width=orig_w,
                orig_height=orig_h,
                ocr_engine=eng,
            ),
        )
    )
    return results
