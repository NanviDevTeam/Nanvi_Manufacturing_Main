"""Dedicated Shapely + 3-engine ensemble rescanner for 2D engineering drawings.

Unlike the full-sheet pipeline (`detect_items`), this module uses a completely
SEPARATE, geometry-first local strategy built specifically for regions that the
main detector missed, fused, or misread (angled leaders like `R0.3`/`R0.4`,
vertical text like `17`, leader-crossed callouts, and text next to pre-printed
oval balloons):

1. **Shapely Balloon Masking** — Masks out pre-printed balloons (`validated["balloons"]`)
   and obvious capsule/oval balloon contours inside the drawn box so numbers like
   `25`, `26`, `16` are never mistaken for dimensions.
2. **CAD Line Removal & Auto-Deskew** — Uses `cv2.HoughLinesP` to detect the exact
   dominant baseline angles (e.g. `-30°`, `-90°`, `45°`, `0°`), erases long straight
   leader/dimension/arrow lines while preserving character strokes, closes minor
   stroke nicks, and rotates the patch flat.
3. **3-Engine Independent OCR Ensemble** — Runs **RapidOCR (ONNX)**, **Tesseract LSTM**
   (auto-detected on Windows/PATH), and **EasyOCR (PyTorch CRAFT+CRNN)** on the
   cleaned deskewed crop.
4. **Shapely Spatial Clustering & Majority Voting** — Maps every reading back to
   sheet coordinates, clusters overlapping readings across engines, normalizes
   minor OCR quirks (`Ro .3` -> `R0.3`, `R04` vs `R0.4`), and picks the consensus
   engineering value without fusing distinct stacked callouts (`R0.3` and `R0.4`
   stay two separate items).
5. **Surgical Merge & Unique Balloon Reuse** — Replaces only items centered in the
   drawn box, deduplicates reused balloon numbers, and never deletes existing items
   when a rescan returns zero valid callouts.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import threading
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from shapely.geometry import box as shapely_box

from inspection.drawing_patterns import BALLOON_CLASSIFICATION_TAG_RE
from inspection.parser import parse_dimension, parse_gdt_frame

logger = logging.getLogger(__name__)

# Lazy cached engine singletons (thread-safe) so repeated rescans stay fast.
_ENGINE_LOCK = threading.Lock()
_RAPID_OCR: Any = None
_EASY_OCR: Any = None
_TESS_CMD: str | None = None
_TESS_CHECKED = False

_ENG_WHITELIST = "0123456789.+-±ØøRCMSX°:/()[]a-zA-Z "
_SKIP_PUNCT_RE = re.compile(r"^[\s.,;:'\"`~^_\-–—|/\\<>()\[\]{}•·]+$")
_NOTE_HEADER_RE = re.compile(r"^(?:GENERAL\s+)?NOTES?\s*:?$|^注\s*記\s*[:：]?$|^REMARKS?\s*:?$", re.IGNORECASE)
_NOTE_NUMBERED_RE = re.compile(r"^\s*(?:(\d{1,2})|[|Il!])\s*[.,)、．]\s*(\S)")
_NOTE_PROSE_HINT_RE = re.compile(
    r"\b(?:NOTE|NOTES|MATERIAL|SURFACE|TREATMENT|HEAT|HARDNESS|BURRS?|SHARP|EDGES?|CHAMFER|"
    r"UNLESS|OTHERWISE|SPECIFIED|DIMENSIONAL|TOLERANCE|THICKNESS|PLATING|COATING|COLOR|"
    r"APPROVAL|REQUIRED|BEFORE|CHANGE|PROCESS|PROSESS|MANUFACTURING|CONDITION|FINISH|"
    r"REMOVE|BREAK|CORNERS?|DEBURR|WEIGHT|MASS|IMBALANCE|ESTIMATED|MAXIMUM|DIMENSIONS?|"
    r"MEASURED|PAINT|CLEAN|PACKING|INSPECT|GENERAL|CHROMATE|CHROME|ZINC|ANODIZE|NICKEL|"
    r"CARBURIZE|CURBRIZE|MEASURE|FORCE)\b",
    re.IGNORECASE,
)


def _get_tesseract_cmd() -> str | None:
    global _TESS_CMD, _TESS_CHECKED
    if _TESS_CHECKED:
        return _TESS_CMD
    with _ENGINE_LOCK:
        if _TESS_CHECKED:
            return _TESS_CMD
        found = shutil.which("tesseract")
        if not found:
            for cand in (
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            ):
                if os.path.isfile(cand):
                    found = cand
                    break
        _TESS_CMD = found
        _TESS_CHECKED = True
    return _TESS_CMD


def _get_rapid_ocr() -> Any:
    global _RAPID_OCR
    if _RAPID_OCR is not None:
        return _RAPID_OCR
    with _ENGINE_LOCK:
        if _RAPID_OCR is None:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR = RapidOCR()
    return _RAPID_OCR


def _get_easy_ocr() -> Any:
    global _EASY_OCR
    if _EASY_OCR is not None:
        return _EASY_OCR
    with _ENGINE_LOCK:
        if _EASY_OCR is None:
            import easyocr

            _EASY_OCR = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASY_OCR


def _clamp_bbox(bbox: Sequence[int | float], width: int, height: int) -> list[int]:
    if not bbox or len(bbox) < 4:
        raise ValueError("bbox must contain [x, y, w, h].")
    x, y, w, h = [int(round(float(v))) for v in bbox[:4]]
    x0 = max(0, min(width - 1, x))
    y0 = max(0, min(height - 1, y))
    x1 = max(x0 + 4, min(width, x + max(4, w)))
    y1 = max(y0 + 4, min(height, y + max(4, h)))
    return [x0, y0, x1 - x0, y1 - y0]


def _center_in_bbox(item_bbox: Sequence[float] | None, region: Sequence[float], pad: float = 2.0) -> bool:
    if not item_bbox or len(item_bbox) < 4:
        return False
    cx = float(item_bbox[0]) + float(item_bbox[2]) * 0.5
    cy = float(item_bbox[1]) + float(item_bbox[3]) * 0.5
    rx, ry, rw, rh = [float(v) for v in region[:4]]
    return (rx - pad) <= cx <= (rx + rw + pad) and (ry - pad) <= cy <= (ry + rh + pad)


def _iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    pa = shapely_box(float(a[0]), float(a[1]), float(a[0]) + max(1.0, float(a[2])), float(a[1]) + max(1.0, float(a[3])))
    pb = shapely_box(float(b[0]), float(b[1]), float(b[0]) + max(1.0, float(b[2])), float(b[1]) + max(1.0, float(b[3])))
    inter = pa.intersection(pb).area
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, pa.area + pb.area - inter)
    return float(inter / union)


def _balloon_polygons(
    existing_balloons: Sequence[dict[str, Any]] | None,
    pad: float = 3.0,
) -> list[Any]:
    polys: list[Any] = []
    for b in existing_balloons or []:
        bb = b.get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            bx, by, bw, bh = [float(v) for v in bb[:4]]
            if bw > 2 and bh > 2:
                polys.append(shapely_box(bx - pad, by - pad, bx + bw + pad, by + bh + pad))
    return polys


def _is_inside_any_poly(bbox: Sequence[float], polys: Sequence[Any]) -> bool:
    if not polys or not bbox or len(bbox) < 4:
        return False
    cx = float(bbox[0]) + float(bbox[2]) * 0.5
    cy = float(bbox[1]) + float(bbox[3]) * 0.5
    pt = shapely_box(cx - 0.5, cy - 0.5, cx + 0.5, cy + 0.5)
    return any(p.intersects(pt) for p in polys)


def _normalize_eng_text(raw: str) -> str:
    """Light, deterministic normalization of common multi-engine OCR artifacts."""
    s = str(raw or "").strip()
    if not s:
        return ""
    s = s.replace("“", "").replace("”", "").replace("`", "").replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip()
    # Collapse spaces around decimal points inside numbers: "Ro . 4" -> "R0.4"
    s = re.sub(r"([A-Za-zØø∅⌀0-9])\s*\.\s*(\d)", r"\1.\2", s)
    s = re.sub(r"(\d)\s*,\s*(\d)", r"\1.\2", s)
    # Leading R / S / Ø / C followed by O/o before digit or dot -> 0
    s = re.sub(r"^(S?R|SR|CR|C|Ø|ø|⌀|SØ)\s*[Oo](?=\.|\d)", lambda m: m.group(1).upper().replace("⌀", "Ø").replace("ø", "Ø") + "0", s)
    s = re.sub(r"^([Rr])[oO]\s*([0-9])", r"R0\2", s)
    s = re.sub(r"^R\s+(?=\d|\.)", "R", s)
    s = re.sub(r"^ø", "Ø", s)
    # Fix stray spaces inside common callouts like "R0. 4" or "M6 x 1"
    s = re.sub(r"^(R|SR|CR|C|Ø|SØ)\s+(\d+(?:\.\d+)?)$", r"\1\2", s)
    # Replace underscores between numbers/X (e.g. "0.50_X" -> "0.50 X")
    s = re.sub(r"(\d)_+([A-Za-z])", r"\1 \2", s)
    # Trim obvious stray leading/trailing leader-line glyphs ("-R34" -> "R34", "0.50 X 0.50 -" -> "0.50 X 0.50", "3.2/" -> "3.2")
    # Preserve a leading minus ONLY when directly followed by a digit or dot (e.g. "-0.5", "-.01").
    s = re.sub(r"^[\s|/\\>•·,;:'\"_–—]+", "", s)
    s = re.sub(r"^-(?!\.?\d)\s*", "", s)
    s = re.sub(r"[\s|/\\>•·,;:'\"_\-–—]+$", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _canonical_vote_key(text: str) -> str:
    t = _normalize_eng_text(text).upper()
    t = re.sub(r"\s+", "", t)
    t = t.replace("O", "0") if re.match(r"^[RSØCM]+[O0\d.\-+±°X]+$", t) else t
    return t


def _dim_cls_from_parsed(parsed: dict[str, Any] | None, is_gdt: bool) -> str:
    if is_gdt:
        return "gdt_frame"
    dt = str((parsed or {}).get("type") or "linear")
    return {
        "diameter": "diameter_dim",
        "radius": "radius_dim",
        "angle": "angle_dim",
        "chamfer": "chamfer_dim",
        "thread": "thread_callout",
        "surface_finish": "surface_finish",
        "roughness": "surface_finish",
    }.get(dt, "linear_dim")


def _parse_candidate(text: str, default_unit: str) -> tuple[dict[str, Any] | None, bool, str]:
    """Parse normalized candidate as GD&T or dimension; return (parsed, is_gdt, cls)."""
    norm = _normalize_eng_text(text)
    if not norm or _SKIP_PUNCT_RE.match(norm):
        return None, False, ""
    gdt = parse_gdt_frame(norm, default_unit=default_unit)
    if gdt is not None:
        return gdt, True, "gdt_frame"
    dim = parse_dimension(norm, default_unit=default_unit)
    if dim is not None:
        return dim, False, _dim_cls_from_parsed(dim, False)
    return None, False, ""


def _prepare_clean_crop(
    crop_gray: np.ndarray,
    ox: int,
    oy: int,
    balloon_polys: Sequence[Any],
    *,
    max_up_dim: int = 1100,
) -> tuple[np.ndarray, np.ndarray, float, list[int], list[Any]]:
    """Mask balloons with Shapely, upscale, erase long CAD leader lines, detect angles.

    Returns `(cleaned_gray, raw_masked_up, scale, candidate_angles, extra_balloon_polys)`.
    """
    img = crop_gray.copy()
    ch, cw = img.shape[:2]
    crop_poly = shapely_box(ox, oy, ox + cw, oy + ch)
    extra_polys: list[Any] = []

    # 1. Mask known pre-printed balloons using Shapely polygon intersection.
    for bp in balloon_polys:
        if crop_poly.intersects(bp):
            minx, miny, maxx, maxy = bp.bounds
            lx0, ly0 = max(0, int(math.floor(minx - ox))), max(0, int(math.floor(miny - oy)))
            lx1, ly1 = min(cw, int(math.ceil(maxx - ox))), min(ch, int(math.ceil(maxy - oy)))
            if lx1 > lx0 and ly1 > ly0:
                img[ly0:ly1, lx0:lx1] = 255

    # 2. Upscale cleanly for small engineering fonts (~3.5-4.0x, capped for speed).
    scale = max(2.0, min(4.0, float(max_up_dim) / max(1.0, float(max(cw, ch)))))
    raw_up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    uh, uw = raw_up.shape[:2]

    # 3. Also detect any closed oval/capsule balloon contour missed by global detection,
    #    PLUS hollow circular revision-delta bubbles like (G9), (G4), (D2), (F2).
    bw_inv = cv2.adaptiveThreshold(raw_up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10)
    cnts, _ = cv2.findContours(bw_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < (uh * uw) * 0.025 or area > (uh * uw) * 0.55:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = float(w) / max(1.0, float(h))
        hull = cv2.convexHull(cnt)
        solidity = float(area) / max(1.0, float(cv2.contourArea(hull)))
        is_capsule = 1.8 <= aspect <= 4.2 and solidity >= 0.88 and h >= 0.14 * uh and w >= 0.18 * uw
        # Circular revision bubbles are relatively large hollow circles (far larger than '0' or 'Ø' digits).
        is_rev_circle = 0.78 <= aspect <= 1.28 and solidity >= 0.88 and h >= 0.28 * uh and w >= 0.16 * uw and area >= (uh * uw) * 0.05
        if is_capsule or is_rev_circle:
            inset = max(3, int(0.18 * h))
            if w > 2 * inset and h > 2 * inset:
                inner_mean = float(np.mean(raw_up[y + inset : y + h - inset, x + inset : x + w - inset]))
                if inner_mean > 180.0:
                    cv2.rectangle(raw_up, (max(0, x - 3), max(0, y - 3)), (min(uw, x + w + 3), min(uh, y + h + 3)), 255, -1)
                    cv2.rectangle(bw_inv, (max(0, x - 3), max(0, y - 3)), (min(uw, x + w + 3), min(uh, y + h + 3)), 0, -1)
                    extra_polys.append(
                        shapely_box(ox + x / scale - 2.0, oy + y / scale - 2.0, ox + (x + w) / scale + 2.0, oy + (y + h) / scale + 2.0)
                    )

    # 4. Detect long straight CAD leader/dimension/arrow lines & erase them while preserving glyphs.
    min_dim = min(uw, uh)
    lines = cv2.HoughLinesP(
        bw_inv,
        1,
        np.pi / 180.0,
        threshold=max(36, int(0.18 * min_dim)),
        minLineLength=max(56, int(0.38 * min_dim)),
        maxLineGap=10,
    )
    line_mask = np.zeros_like(bw_inv)
    angle_bins: dict[int, float] = {}
    if lines is not None:
        line_thick = max(5, int(round(2.25 * scale)))
        for ln in lines.reshape(-1, 4):
            x1, y1, x2, y2 = int(ln[0]), int(ln[1]), int(ln[2]), int(ln[3])
            length = math.hypot(x2 - x1, y2 - y1)
            ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
            while ang >= 90.0:
                ang -= 180.0
            while ang < -90.0:
                ang += 180.0
            bkey = int(round(ang / 3.0) * 3)
            if bkey == 90:
                bkey = -90
            angle_bins[bkey] = angle_bins.get(bkey, 0.0) + length
            cv2.line(line_mask, (x1, y1), (x2, y2), 255, thickness=line_thick)

    cleaned_inv = cv2.bitwise_and(bw_inv, cv2.bitwise_not(line_mask))
    cleaned_inv = cv2.morphologyEx(cleaned_inv, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))

    # Drop ONLY tiny speckle noise created by line subtraction (keep decimal dots like in `1.6` / `3.2`!).
    min_cc_area = max(5, int(round(0.45 * scale * scale)))
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(cleaned_inv, connectivity=8)
    final_inv = np.zeros_like(cleaned_inv)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_cc_area:
            final_inv[lbl == i] = 255
    cleaned = 255 - final_inv

    # 5. Build compact, geometry-driven angle list (always include 0°, dominant Hough angles, ±90°).
    top_hough = [a for a, _ in sorted(angle_bins.items(), key=lambda kv: kv[1], reverse=True)[:2]]
    cand: list[int] = [0]
    for a in top_hough + [-90, 90]:
        if all(abs(a - ex) >= 6 for ex in cand):
            cand.append(int(a))
    # Cap angle list at 5 max for fast interactive response.
    return cleaned, raw_up, scale, cand[:5], extra_polys


def _rotate_with_inv(src: np.ndarray, angle_deg: float, pad_b: int = 24) -> tuple[np.ndarray, np.ndarray]:
    uh, uw = src.shape[:2]
    if abs(angle_deg) < 1e-2:
        padded = cv2.copyMakeBorder(src, pad_b, pad_b, pad_b, pad_b, cv2.BORDER_CONSTANT, value=255)
        M_inv = np.array([[1.0, 0.0, -float(pad_b)], [0.0, 1.0, -float(pad_b)]], dtype=np.float64)
        return padded, M_inv
    side = int(math.hypot(uw, uh)) + 2 * pad_b
    M = cv2.getRotationMatrix2D((uw / 2.0, uh / 2.0), angle_deg, 1.0)
    M[0, 2] += (side - uw) / 2.0
    M[1, 2] += (side - uh) / 2.0
    M_inv = cv2.invertAffineTransform(M)
    rot = cv2.warpAffine(src, M, (side, side), borderValue=255)
    return rot, M_inv


def _map_quad_to_sheet(
    quad: Sequence[Sequence[float]],
    M_inv: np.ndarray,
    scale: float,
    ox: int,
    oy: int,
    sheet_w: int,
    sheet_h: int,
) -> list[int]:
    corners = np.array([[float(p[0]), float(p[1]), 1.0] for p in quad], dtype=np.float64)
    pts = (corners @ M_inv.T) / scale
    x0 = max(0, min(sheet_w - 1, int(round(float(np.min(pts[:, 0])) + ox))))
    y0 = max(0, min(sheet_h - 1, int(round(float(np.min(pts[:, 1])) + oy))))
    x1 = max(x0 + 2, min(sheet_w, int(round(float(np.max(pts[:, 0])) + ox))))
    y1 = max(y0 + 2, min(sheet_h, int(round(float(np.max(pts[:, 1])) + oy))))
    return [x0, y0, x1 - x0, y1 - y0]


def _run_rapid_on_rot(rot_gray: np.ndarray, M_inv: np.ndarray, scale: float, ox: int, oy: int, sw: int, sh: int, angle: int, tag: str) -> list[dict[str, Any]]:
    bgr = cv2.cvtColor(rot_gray, cv2.COLOR_GRAY2BGR)
    raw, _ = _get_rapid_ocr()(bgr)
    out: list[dict[str, Any]] = []
    for box, txt, conf in raw or []:
        t_clean = str(txt or "").strip()
        cf = float(conf or 0.0)
        if not t_clean or cf < 0.35:
            continue
        bb = _map_quad_to_sheet(box, M_inv, scale, ox, oy, sw, sh)
        out.append({"text": t_clean, "bbox": bb, "confidence": cf, "engine": "rapidocr", "angle": angle, "variant": tag})
    return out


def _run_tesseract_on_rot(rot_gray: np.ndarray, M_inv: np.ndarray, scale: float, ox: int, oy: int, sw: int, sh: int, angle: int, tag: str) -> list[dict[str, Any]]:
    tess_cmd = _get_tesseract_cmd()
    if not tess_cmd:
        return []
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = tess_cmd
    cfg = f"--oem 3 --psm 11 -c tessedit_char_whitelist={_ENG_WHITELIST}"
    data = pytesseract.image_to_data(rot_gray, config=cfg, output_type=pytesseract.Output.DICT)
    out: list[dict[str, Any]] = []
    n = len(data.get("text") or [])
    for i in range(n):
        t_clean = str(data["text"][i] or "").strip()
        try:
            cf = float(data["conf"][i]) / 100.0
        except Exception:
            cf = -1.0
        if not t_clean or cf < 0.25:
            continue
        x, y, w, h = float(data["left"][i]), float(data["top"][i]), float(data["width"][i]), float(data["height"][i])
        if w < 3 or h < 3:
            continue
        quad = [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
        bb = _map_quad_to_sheet(quad, M_inv, scale, ox, oy, sw, sh)
        out.append({"text": t_clean, "bbox": bb, "confidence": cf, "engine": "tesseract", "angle": angle, "variant": tag})
    return out


def _run_easyocr_on_rot(rot_gray: np.ndarray, M_inv: np.ndarray, scale: float, ox: int, oy: int, sw: int, sh: int, angle: int, tag: str) -> list[dict[str, Any]]:
    raw = _get_easy_ocr().readtext(rot_gray, detail=1, paragraph=False)
    out: list[dict[str, Any]] = []
    for box, txt, conf in raw or []:
        t_clean = str(txt or "").strip()
        cf = float(conf or 0.0)
        if not t_clean or cf < 0.25:
            continue
        bb = _map_quad_to_sheet(box, M_inv, scale, ox, oy, sw, sh)
        out.append({"text": t_clean, "bbox": bb, "confidence": cf, "engine": "easyocr", "angle": angle, "variant": tag})
    return out


def _boxes_same_callout(a: Sequence[float], b: Sequence[float]) -> bool:
    if _iou_xywh(a, b) >= 0.22:
        return True
    acx, acy = float(a[0]) + float(a[2]) * 0.5, float(a[1]) + float(a[3]) * 0.5
    bcx, bcy = float(b[0]) + float(b[2]) * 0.5, float(b[1]) + float(b[3]) * 0.5
    in_b = (float(b[0]) - 2 <= acx <= float(b[0]) + float(b[2]) + 2) and (float(b[1]) - 2 <= acy <= float(b[1]) + float(b[3]) + 2)
    in_a = (float(a[0]) - 2 <= bcx <= float(a[0]) + float(a[2]) + 2) and (float(a[1]) - 2 <= bcy <= float(a[1]) + float(a[3]) + 2)
    if in_b or in_a:
        area_a = max(1.0, float(a[2]) * float(a[3]))
        area_b = max(1.0, float(b[2]) * float(b[3]))
        if min(area_a, area_b) / max(area_a, area_b) >= 0.22:
            return True
    return False


def _cluster_and_vote(
    detections: Sequence[dict[str, Any]],
    default_unit: str,
    user_bbox: Sequence[int],
    balloon_polys: Sequence[Any],
    general_tol_table: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Cluster overlapping multi-engine readings and vote for the best engineering callout."""
    # Collect bounding boxes of pure prose words (>= 4 alpha chars, e.g. "IDENTIFIER RING", "FACES")
    # so a bare 1-2 digit OCR misread (e.g. 'I' -> '1', 'F' -> '77') inside that word is suppressed!
    prose_word_polys: list[Any] = []
    # Also collect Gage Point (`GP`, `GAGE POINT`) qualifier zones on the same horizontal row
    # so boxed reference values like `MEASURED AT GP [1.5]` never hijack the main balloon (#18)!
    gp_zone_polys: list[Any] = []
    for d in detections:
        raw_t = _normalize_eng_text(d.get("text") or "")
        dbb = d.get("bbox")
        if not isinstance(dbb, (list, tuple)) or len(dbb) < 4:
            continue
        dx, dy, dw, dh = float(dbb[0]), float(dbb[1]), max(1.0, float(dbb[2])), max(1.0, float(dbb[3]))
        if len(re.findall(r"[A-Za-z]", raw_t)) >= 4 and len(re.findall(r"\d", raw_t)) == 0:
            prose_word_polys.append(shapely_box(dx, dy, dx + dw, dy + dh))
        if re.match(r"^(?:GP|GAGE\s*P(?:OIN)?T)$", raw_t.strip(), re.IGNORECASE):
            # Zone immediately to the right of `GP` on the same line (covers boxed `[1.5]`, `[20.2]`, etc.)
            gp_zone_polys.append(shapely_box(dx - 2.0, dy - 6.0, dx + dw + max(95.0, dh * 2.4), dy + dh + 6.0))

    filtered: list[dict[str, Any]] = []
    for d in detections:
        norm = _normalize_eng_text(d.get("text") or "")
        if not norm or _SKIP_PUNCT_RE.match(norm):
            continue
        # Never turn standalone balloon classification tags (KEY, KC, SC, CC, CTQ, MAJOR, MINOR) into values!
        if BALLOON_CLASSIFICATION_TAG_RE.match(norm):
            continue
        bb = d["bbox"]
        # Reject balloon text (e.g. "25", "26", "16") and readings outside user's box.
        if _is_inside_any_poly(bb, balloon_polys):
            continue
        if not _center_in_bbox(bb, user_bbox, pad=1.0):
            continue
        # Reject bare numeric Gage Point values sitting right after `GP` (e.g. `MEASURED AT GP [1.5]`).
        if gp_zone_polys and re.match(r"^\d+(?:[.,]\d+)?$", norm):
            if _is_inside_any_poly(bb, gp_zone_polys):
                continue
        # Reject 1-2 digit OCR fragments sitting inside a multi-letter English word (e.g. 'I'->'1', 'F'->'77').
        if re.match(r"^\d{1,2}$", norm) and prose_word_polys:
            p_bb = shapely_box(float(bb[0]), float(bb[1]), float(bb[0]) + max(1.0, float(bb[2])), float(bb[1]) + max(1.0, float(bb[3])))
            if any(p_bb.intersection(wp).area / max(1e-6, p_bb.area) >= 0.45 for wp in prose_word_polys):
                continue
        # Reject single-digit + stray trailing/leading dash noise like "7-" or "-3" from leader ticks
        if re.match(r"^\d\s*[-–—]$", norm) or re.match(r"^[-–—]\s*\d$", norm):
            continue
        # Reject bloated rotated boxes wrapping most of the drawn region (when crop is multi-item).
        parsed, is_gdt, cls = _parse_candidate(norm, default_unit)
        if parsed is None:
            continue
        # Reject bare single letters / stray non-numeric symbols that slip through parsers.
        if len(re.sub(r"[^0-9]", "", norm)) == 0 and not is_gdt:
            continue
        filtered.append(
            {
                **d,
                "norm_text": norm,
                "vote_key": _canonical_vote_key(norm),
                "parsed": parsed,
                "is_gdt": is_gdt,
                "cls": cls,
            }
        )

    if not filtered:
        return []

    # Sort best candidates first so cluster anchors are crisp, tight, COMPLETE callouts
    # (prefer compound callouts like "0.50 X 0.50" and horizontal 0° readings over split rotated pieces!).
    filtered.sort(
        key=lambda d: (
            1 if d.get("engine") == "pymupdf" else 0,
            1 if re.search(r"\d+(?:\.\d+)?\s*[Xx×]\s*\d+(?:\.\d+)?", d["norm_text"]) else 0,
            1 if "." in d["norm_text"] else 0,
            1 if int(d.get("angle") or 0) == 0 else 0,
            1 if d["engine"] == "rapidocr" else 0,
            float(d.get("confidence") or 0.0),
        ),
        reverse=True,
    )

    clusters: list[list[dict[str, Any]]] = []
    for det in filtered:
        placed = False
        for cl in clusters:
            anchor = cl[0]
            # Never merge two DIFFERENT valid radius/diameter/angle callouts that merely lie near each other!
            if (
                det["vote_key"] != anchor["vote_key"]
                and det["parsed"].get("nominal") is not None
                and anchor["parsed"].get("nominal") is not None
                and det["parsed"].get("nominal") != anchor["parsed"].get("nominal")
                and _iou_xywh(det["bbox"], anchor["bbox"]) < 0.45
            ):
                continue
            if _boxes_same_callout(det["bbox"], anchor["bbox"]):
                cl.append(det)
                placed = True
                break
        if not placed:
            clusters.append([det])

    # Vote inside each cluster across distinct OCR engines.
    results: list[dict[str, Any]] = []
    for idx, cl in enumerate(clusters, start=1):
        by_key: dict[str, dict[str, Any]] = {}
        for d in cl:
            k = d["vote_key"]
            entry = by_key.setdefault(
                k,
                {
                    "engines": set(),
                    "conf_sum": 0.0,
                    "best": d,
                    "count": 0,
                    "has_dot": "." in d["norm_text"],
                    "has_prefix": bool(re.match(r"^(?:R|SR|CR|C|Ø|SØ|M)", d["norm_text"], re.I)),
                    "is_compound": bool(re.search(r"\d+(?:\.\d+)?\s*[Xx×]\s*\d+(?:\.\d+)?", d["norm_text"])),
                },
            )
            entry["engines"].add(str(d.get("engine") or "ocr"))
            entry["conf_sum"] += float(d.get("confidence") or 0.0)
            entry["count"] += 1
            if float(d.get("confidence") or 0.0) > float(entry["best"].get("confidence") or 0.0):
                entry["best"] = d

        # Choose consensus winner!
        def _score_entry(kv: tuple[str, dict[str, Any]]) -> tuple[int, int, int, int, int, float]:
            e = kv[1]
            is_vec = 1 if "pymupdf" in e["engines"] else 0
            # Prefer a reading agreed upon by more independent engines, complete compound callouts,
            # prefix & decimal dot, then higher confidence!
            return (
                is_vec,
                len(e["engines"]),
                1 if e["is_compound"] else 0,
                1 if e["has_prefix"] else 0,
                1 if e["has_dot"] else 0,
                e["conf_sum"] / max(1, e["count"]),
            )

        best_key, win = max(by_key.items(), key=_score_entry)
        best = win["best"]
        engines_sorted = sorted(win["engines"])
        all_engines_in_cluster = sorted({str(d.get("engine") or "ocr") for d in cl})
        avg_conf = min(0.99, win["conf_sum"] / max(1, win["count"]))
        # Multi-engine agreement boosts confidence and can clear unnecessary review flags.
        votes = len(engines_sorted)
        eff_conf = min(0.99, avg_conf + (0.08 if votes >= 2 else 0.0) + (0.05 if votes >= 3 else 0.0))

        # Tightest, highest-confidence bbox from the winning reading.
        bb = list(best["bbox"])
        parsed = dict(best["parsed"])
        # Apply general tolerance lookup lightly when the callout itself has no explicit tolerance.
        flags: list[str] = []
        msgs: list[str] = [f"Rescanned via {', '.join(engines_sorted)} ({votes} engine{'s' if votes != 1 else ''} agreed, {best.get('angle', 0)}°)"]
        if general_tol_table and not best["is_gdt"] and parsed.get("tol_plus") is None and parsed.get("tol_minus") is None:
            try:
                from inspection.validate import _apply_general_tolerance_to_parsed

                _apply_general_tolerance_to_parsed(parsed, general_tol_table)
            except Exception:
                pass

        # Skip single-engine low-confidence noise if another strong callout already sits inside the cluster's bbox.
        results.append(
            {
                "id": f"rescan_{user_bbox[0]}_{user_bbox[1]}_{idx}",
                "cls": best["cls"],
                "bbox": bb,
                "text": best["norm_text"],
                "original_value": best["norm_text"],
                "confidence": round(eff_conf, 3),
                "source": "rescan_region",
                "parsed": parsed,
                "ocr_engines": all_engines_in_cluster,
                "consensus_engines": engines_sorted,
                "consensus_votes": votes,
                "deskew_angle": int(best.get("angle") or 0),
                "rescanned_bbox": list(user_bbox),
                "needs_review": bool(votes < 2 and eff_conf < 0.85),
                "validation_flags": flags,
                "validation_messages": msgs,
            }
        )

    # Final spatial deduplication:
    # 1. Drop weaker duplicate with same canonical key & high overlap.
    # 2. Suppress single-engine / lower-vote rotated fragments (e.g. '3' inside 'R0.3',
    #    '2' inside 'R0.4', '0.50' / '50 X' inside '0.50 X 0.50') whose Shapely box sits
    #    >= 50% inside a stronger or more complete callout!
    final_items: list[dict[str, Any]] = []
    results.sort(
        key=lambda it: (
            1 if re.search(r"\d+(?:\.\d+)?\s*[Xx×]\s*\d+(?:\.\d+)?", str(it["text"])) else 0,
            it["consensus_votes"],
            1 if "." in str(it["text"]) else 0,
            1 if it["cls"] != "linear_dim" else 0,
            len(str(it["text"])),
            it["confidence"],
        ),
        reverse=True,
    )
    for it in results:
        ck = _canonical_vote_key(it["text"])
        p_it = shapely_box(
            float(it["bbox"][0]),
            float(it["bbox"][1]),
            float(it["bbox"][0]) + max(1.0, float(it["bbox"][2])),
            float(it["bbox"][1]) + max(1.0, float(it["bbox"][3])),
        )
        suppressed = False
        for ex in final_items:
            if _canonical_vote_key(ex["text"]) == ck and (_iou_xywh(it["bbox"], ex["bbox"]) > 0.25 or _boxes_same_callout(it["bbox"], ex["bbox"])):
                suppressed = True
                break
            p_ex = shapely_box(
                float(ex["bbox"][0]),
                float(ex["bbox"][1]),
                float(ex["bbox"][0]) + max(1.0, float(ex["bbox"][2])),
                float(ex["bbox"][1]) + max(1.0, float(ex["bbox"][3])),
            )
            inter_ratio = p_it.intersection(p_ex).area / max(1e-6, p_it.area)
            ex_is_compound = bool(re.search(r"\d+(?:\.\d+)?\s*[Xx×]\s*\d+(?:\.\d+)?", str(ex["text"])))
            it_is_compound = bool(re.search(r"\d+(?:\.\d+)?\s*[Xx×]\s*\d+(?:\.\d+)?", str(it["text"])))
            if inter_ratio >= 0.50 and (
                (ex_is_compound and not it_is_compound)
                or ex["consensus_votes"] > it["consensus_votes"]
                or (ex["consensus_votes"] == it["consensus_votes"] and len(str(ex["text"])) > len(str(it["text"])))
            ):
                suppressed = True
                break
        if not suppressed:
            final_items.append(it)

    # Sort neatly top-to-bottom, left-to-right so balloon numbers follow natural reading order.
    final_items.sort(key=lambda it: (int(it["bbox"][1]), int(it["bbox"][0])))
    return final_items


def _looks_like_notes_region(lines: Sequence[str]) -> bool:
    """Detect whether a drawn region is a prose/numbered NOTE block rather than dimensions."""
    non_empty = [ln.strip() for ln in lines if ln and ln.strip()]
    if not non_empty:
        return False
    has_header = any(_NOTE_HEADER_RE.match(ln) for ln in non_empty[:3])
    numbered_cnt = sum(1 for ln in non_empty if _NOTE_NUMBERED_RE.match(ln))
    prose_hits = sum(1 for ln in non_empty if _NOTE_PROSE_HINT_RE.search(ln))
    long_word_lines = sum(1 for ln in non_empty if len(re.findall(r"[A-Za-z]{3,}", ln)) >= 3)
    if has_header and (numbered_cnt >= 1 or prose_hits >= 1 or long_word_lines >= 1):
        return True
    if numbered_cnt >= 2 and long_word_lines >= 1:
        return True
    if prose_hits >= 2 and long_word_lines >= 2:
        return True
    if prose_hits >= 3:
        return True
    # Single selected note line (e.g. "3. NO BURRS OR SHARP EDGES DETRIMENTAL TO FUNCTION.")
    if len(non_empty) == 1 and prose_hits >= 1 and len(re.findall(r"[A-Za-z]{3,}", non_empty[0])) >= 4:
        return True
    return False


def _merge_visual_rows(raw_lines: Sequence[dict[str, Any]], row_tol: float = 9.0) -> list[dict[str, Any]]:
    """Merge horizontal fragments sitting on the same visual line (e.g. 'THICKNESS' + '5µm MIN')."""
    if not raw_lines:
        return []
    ordered = sorted(raw_lines, key=lambda r: (float(r["bbox"][1]) + float(r["bbox"][3]) * 0.5, float(r["bbox"][0])))
    rows: list[list[dict[str, Any]]] = []
    for item in ordered:
        cy = float(item["bbox"][1]) + float(item["bbox"][3]) * 0.5
        if rows:
            prev_cy = sum(float(p["bbox"][1]) + float(p["bbox"][3]) * 0.5 for p in rows[-1]) / len(rows[-1])
            if abs(cy - prev_cy) <= row_tol:
                rows[-1].append(item)
                continue
        rows.append([item])

    merged: list[dict[str, Any]] = []
    for grp in rows:
        grp.sort(key=lambda r: float(r["bbox"][0]))
        x0 = min(int(r["bbox"][0]) for r in grp)
        y0 = min(int(r["bbox"][1]) for r in grp)
        x1 = max(int(r["bbox"][0] + r["bbox"][2]) for r in grp)
        y1 = max(int(r["bbox"][1] + r["bbox"][3]) for r in grp)
        txt = (
            " : ".join(str(r["text"]).strip() for r in grp if str(r["text"]).strip())
            if len(grp) == 2 and ":" not in str(grp[0]["text"])
            else " ".join(str(r["text"]).strip() for r in grp if str(r["text"]).strip())
        )
        avg_conf = sum(float(r.get("confidence") or 0.0) for r in grp) / max(1, len(grp))
        merged.append({"text": re.sub(r"\s+", " ", txt).strip(), "bbox": [x0, y0, max(4, x1 - x0), max(4, y1 - y0)], "confidence": avg_conf})
    return merged


def _group_note_items(
    rows: Sequence[dict[str, Any]],
    in_box_balloons: Sequence[dict[str, Any]],
    user_bbox: Sequence[int],
    *,
    tess_lines: Sequence[str] | None = None,
    engines_used: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Group horizontal visual lines into numbered/ballooned note items (skipping 'NOTE' header)."""
    # Drop pure header lines ("NOTE", "NOTES", "注記") and standalone balloon classification tags ("KEY", "KC", "SC", "CC", "CTQ")
    body_rows = [
        r
        for r in rows
        if not _NOTE_HEADER_RE.match(str(r.get("text") or "").strip())
        and not BALLOON_CLASSIFICATION_TAG_RE.match(str(r.get("text") or "").strip())
    ]
    if not body_rows:
        return []

    # Drop bottom-edge noise fragments (e.g. stray line/symbol below last note) when aligning prose rows.
    clean_rows = []
    for r in body_rows:
        rt = str(r.get("text") or "").strip()
        if len(re.findall(r"[A-Za-z0-9]", rt)) <= 1 and len(rt) <= 4:
            continue
        clean_rows.append(r)
    body_rows = clean_rows or body_rows
    clean_tess = [ln.strip() for ln in (tess_lines or []) if ln.strip() and not _NOTE_HEADER_RE.match(ln.strip()) and len(re.findall(r"[A-Za-z0-9]", ln)) >= 2]
    use_tess_text = len(clean_tess) == len(body_rows)

    def _row_aligns_with_balloon(row_bb: Sequence[int]) -> bool:
        rcy = float(row_bb[1]) + float(row_bb[3]) * 0.5
        for b in in_box_balloons:
            bbb = b.get("bbox")
            if isinstance(bbb, (list, tuple)) and len(bbb) >= 4:
                bcy = float(bbb[1]) + float(bbb[3]) * 0.5
                if abs(rcy - bcy) <= max(10.0, float(row_bb[3]) * 0.65):
                    return True
        return False

    grouped: list[dict[str, Any]] = []
    for idx, r in enumerate(body_rows):
        r_txt = str(r["text"]).strip()
        t_txt = clean_tess[idx] if use_tess_text else ""
        chosen = r_txt
        if t_txt:
            r_alpha = re.sub(r"[^A-Za-z0-9]", "", r_txt).upper()
            t_alpha = re.sub(r"[^A-Za-z0-9]", "", t_txt).upper()
            if r_alpha and t_alpha and (t_txt.count(" ") > r_txt.count(" ")) and (len(t_alpha) >= 0.7 * len(r_alpha)):
                chosen = t_txt
                chosen = re.sub(r"^[|Il!]\s*[.,)]\s*", "1. ", chosen)
                chosen = re.sub(r"^(\d{1,2})\s*,\s*", r"\1. ", chosen)

        is_new = bool(_NOTE_NUMBERED_RE.match(r_txt) or _NOTE_NUMBERED_RE.match(chosen))
        if not is_new and in_box_balloons and _row_aligns_with_balloon(r["bbox"]):
            is_new = True
        if not grouped or is_new:
            grouped.append(
                {
                    "lines": [chosen],
                    "bbox": list(r["bbox"]),
                    "conf_sum": float(r.get("confidence") or 0.85),
                    "count": 1,
                }
            )
        else:
            prev = grouped[-1]
            prev["lines"].append(chosen)
            px0, py0, pw, ph = prev["bbox"]
            rx0, ry0, rw, rh = r["bbox"]
            nx0, ny0 = min(px0, rx0), min(py0, ry0)
            nx1, ny1 = max(px0 + pw, rx0 + rw), max(py0 + ph, ry0 + rh)
            prev["bbox"] = [nx0, ny0, max(4, nx1 - nx0), max(4, ny1 - ny0)]
            prev["conf_sum"] += float(r.get("confidence") or 0.85)
            prev["count"] += 1

    eng_list = list(engines_used or ["rapidocr"])
    out: list[dict[str, Any]] = []
    for idx, g in enumerate(grouped, start=1):
        full_text = re.sub(r"\s+", " ", " ".join(g["lines"])).strip()
        if not full_text or _NOTE_HEADER_RE.match(full_text):
            continue
        conf = round(min(0.99, g["conf_sum"] / max(1, g["count"])), 3)
        out.append(
            {
                "id": f"rescan_note_{user_bbox[0]}_{user_bbox[1]}_{idx}",
                "cls": "note",
                "category": "note",
                "bbox": g["bbox"],
                "text": full_text,
                "original_value": full_text,
                "confidence": conf,
                "source": "rescan_region",
                "parsed": {"type": "note", "text": full_text},
                "ocr_engines": eng_list,
                "consensus_engines": eng_list,
                "consensus_votes": len(eng_list),
                "deskew_angle": 0,
                "rescanned_bbox": list(user_bbox),
                "needs_review": bool(conf < 0.78),
                "validation_flags": [],
                "validation_messages": [f"Rescanned note via {', '.join(eng_list)} (Notes Mode)"],
            }
        )
    return out


def _try_extract_notes_region(
    crop_gray: np.ndarray,
    ox: int,
    oy: int,
    user_bbox: Sequence[int],
    balloon_polys: Sequence[Any],
    in_box_balloons: Sequence[dict[str, Any]],
    *,
    use_rapidocr: bool = True,
    use_tesseract: bool = True,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fast horizontal full-line OCR path for NOTE / general-text blocks (no rotation, no line erasure)."""
    img = crop_gray.copy()
    ch, cw = img.shape[:2]
    crop_poly = shapely_box(ox, oy, ox + cw, oy + ch)
    for bp in balloon_polys:
        if crop_poly.intersects(bp):
            minx, miny, maxx, maxy = bp.bounds
            lx0, ly0 = max(0, int(math.floor(minx - ox))), max(0, int(math.floor(miny - oy)))
            lx1, ly1 = min(cw, int(math.ceil(maxx - ox))), min(ch, int(math.ceil(maxy - oy)))
            if lx1 > lx0 and ly1 > ly0:
                img[ly0:ly1, lx0:lx1] = 255

    scale = max(1.5, min(2.5, 1300.0 / max(1.0, float(max(cw, ch)))))
    up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    raw_lines: list[dict[str, Any]] = []
    tess_lines: list[str] = []
    engines: list[str] = []

    if use_tesseract:
        tess_cmd = _get_tesseract_cmd()
        if tess_cmd:
            try:
                import pytesseract

                pytesseract.pytesseract.tesseract_cmd = tess_cmd
                t_txt = pytesseract.image_to_string(up, config="--oem 3 --psm 6")
                tess_lines = [ln.strip() for ln in t_txt.splitlines() if ln.strip()]
                if tess_lines:
                    engines.append("tesseract")
            except Exception as exc:
                logger.debug("Notes mode Tesseract skipped: %s", exc)

    if tess_lines and not _looks_like_notes_region(tess_lines):
        return [], []

    if use_rapidocr:
        try:
            bgr = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
            r_res, _ = _get_rapid_ocr()(bgr)
            for box, txt, cf in r_res or []:
                t_clean = str(txt or "").strip()
                if not t_clean:
                    continue
                xs = [float(p[0]) / scale + ox for p in box]
                ys = [float(p[1]) / scale + oy for p in box]
                x0, y0 = int(round(min(xs))), int(round(min(ys)))
                x1, y1 = int(round(max(xs))), int(round(max(ys)))
                raw_lines.append({"text": t_clean, "bbox": [x0, y0, max(4, x1 - x0), max(4, y1 - y0)], "confidence": float(cf or 0.0)})
            if raw_lines:
                engines.append("rapidocr")
        except Exception as exc:
            logger.debug("Notes mode RapidOCR skipped: %s", exc)

    check_lines = [r["text"] for r in raw_lines] if raw_lines else tess_lines
    if not _looks_like_notes_region(check_lines) or not raw_lines:
        return [], []

    rows = _merge_visual_rows(raw_lines, row_tol=max(7.0, 0.35 * max((r["bbox"][3] for r in raw_lines), default=16)))
    note_items = _group_note_items(rows, in_box_balloons, user_bbox, tess_lines=tess_lines, engines_used=engines)
    return note_items, engines


def _read_balloon_id_from_box(
    gray: np.ndarray,
    bb: Sequence[int],
    existing_tokens: Sequence[dict[str, Any]] | None = None,
) -> Any:
    """Read a pre-printed balloon number (e.g. `12`, `13`, `20`, `21A`) inside capsule `bb`."""
    bx, by, bw, bh = [int(round(float(v))) for v in bb[:4]]
    # 1. Exact vector PDF token inside capsule (fastest & 100% accurate!).
    for t in existing_tokens or []:
        tbb = t.get("bbox")
        if not isinstance(tbb, (list, tuple)) or len(tbb) < 4:
            continue
        if _center_in_bbox(tbb, [bx, by, bw, bh], pad=2.0):
            raw = re.sub(r"\s+", "", str(t.get("text") or "").strip()).upper()
            if re.match(r"^\d{1,3}[A-Z]?$", raw):
                return int(raw) if raw.isdigit() else raw
    # 2. Quick tight crop OCR fallback on center white window (avoids black endcaps!).
    sh, sw = gray.shape[:2]
    inset_x = max(2, int(round(0.18 * bw)))
    inset_y = max(2, int(round(0.10 * bh)))
    x0, y0 = max(0, bx + inset_x), max(0, by + inset_y)
    x1, y1 = min(sw, bx + bw - inset_x), min(sh, by + bh - inset_y)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    sub = gray[y0:y1, x0:x1]
    up = cv2.resize(sub, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    up = cv2.copyMakeBorder(up, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    try:
        r_res, _ = _get_rapid_ocr()(cv2.cvtColor(up, cv2.COLOR_GRAY2BGR))
        for _, txt, cf in r_res or []:
            raw = re.sub(r"\s+", "", str(txt or "").strip()).upper()
            if float(cf or 0.0) >= 0.45 and re.match(r"^\d{1,3}[A-Z]?$", raw):
                return int(raw) if raw.isdigit() else raw
    except Exception:
        pass
    return None


def _discover_in_box_balloons(
    gray: np.ndarray,
    user_bbox: Sequence[int],
    existing_balloons: Sequence[dict[str, Any]] | None,
    existing_tokens: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Return all pre-printed balloons inside `user_bbox`, splitting merged stacked pairs
    (e.g. `[12]` touching `[13]`) and recovering missed oval capsules (e.g. `[20]`, `[21]`, `[21A]`).

    Returns `(balloons_list, did_discover_or_split)`.
    """
    rx, ry, rw, rh = [int(v) for v in user_bbox[:4]]
    sh, sw = gray.shape[:2]
    did_change = False
    base_list = [
        dict(b)
        for b in (existing_balloons or [])
        if isinstance(b.get("bbox"), (list, tuple))
        and len(b["bbox"]) >= 4
        and _center_in_bbox(b["bbox"], [rx, ry, rw, rh], pad=6.0)
    ]

    # Step 1: Split vertically merged double-height balloons (e.g. [12]/[13] touching at mid-seam).
    out: list[dict[str, Any]] = []
    for b in base_list:
        bx, by, bw, bh = [int(round(float(v))) for v in b["bbox"][:4]]
        asp = float(bw) / max(1.0, float(bh))
        if bh >= 56 and 1.1 <= asp <= 2.35 and (by + bh) <= sh and (bx + bw) <= sw:
            bcrop = gray[max(0, by) : by + bh, max(0, bx) : bx + bw]
            s0, s1 = int(0.36 * bh), int(0.64 * bh)
            if s1 > s0:
                row_dark = (bcrop[s0:s1] < 160).sum(axis=1)
                best_rel = int(np.argmax(row_dark))
                if int(row_dark[best_rel]) >= int(0.50 * bw):
                    split_y = by + s0 + best_rel
                    top_bb = [bx, by, bw, max(16, split_y - by)]
                    bot_bb = [bx, split_y, bw, max(16, by + bh - split_y)]
                    top_num = _read_balloon_id_from_box(gray, top_bb, existing_tokens)
                    bot_num = _read_balloon_id_from_box(gray, bot_bb, existing_tokens)
                    if top_num is not None and bot_num is not None and str(top_num) != str(bot_num):
                        did_change = True
                        out.append({**b, "id": f"{b.get('id', 'bal')}_top", "bbox": top_bb, "balloon_number": top_num, "text": str(top_num), "linked_to_id": b.get("linked_to_id"), "balloon_source": "existing"})
                        out.append({**b, "id": f"{b.get('id', 'bal')}_bot", "bbox": bot_bb, "balloon_number": bot_num, "text": str(bot_num), "linked_to_id": None, "balloon_source": "existing"})
                        continue
        if b.get("balloon_number") not in (None, ""):
            out.append(b)

    # Step 2: Recover any pre-printed oval/capsule balloon contour inside `user_bbox`
    # that the global OpenCV detector missed (e.g. [20], [21], [21A] on 65131-59-F01!).
    ox, oy = max(0, rx - 4), max(0, ry - 4)
    x1, y1 = min(sw, rx + rw + 4), min(sh, ry + rh + 4)
    crop = gray[oy:y1, ox:x1]
    if crop.size > 0 and min(crop.shape[:2]) >= 24:
        bw_inv = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
        cnts, _ = cv2.findContours(bw_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            cbx, cby, cbw, cbh = cv2.boundingRect(cnt)
            asp = float(cbw) / max(1.0, float(cbh))
            if not (1.7 <= asp <= 4.3 and 18 <= cbh <= 62 and 42 <= cbw <= 200):
                continue
            hull = cv2.convexHull(cnt)
            solidity = float(cv2.contourArea(cnt)) / max(1.0, float(cv2.contourArea(hull)))
            if solidity < 0.85:
                continue
            cand_bb = [ox + cbx, oy + cby, cbw, cbh]
            if any(_iou_xywh(cand_bb, ex["bbox"]) > 0.35 for ex in out):
                continue
            ins_x, ins_y = max(3, int(0.20 * cbw)), max(3, int(0.18 * cbh))
            if cbw <= 2 * ins_x or cbh <= 2 * ins_y:
                continue
            inner = crop[cby + ins_y : cby + cbh - ins_y, cbx + ins_x : cbx + cbw - ins_x]
            if float(np.mean(inner)) < 175.0:
                continue
            num = _read_balloon_id_from_box(gray, cand_bb, existing_tokens)
            if num is not None:
                did_change = True
                out.append(
                    {
                        "id": f"rescan_bal_{cand_bb[0]}_{cand_bb[1]}",
                        "cls": "balloon",
                        "bbox": cand_bb,
                        "text": str(num),
                        "balloon_number": num,
                        "balloon_source": "existing",
                        "linked_to_id": None,
                    }
                )

    return out, did_change


def _classify_gdt_symbol_cell(sym_gray: np.ndarray) -> tuple[str, str]:
    """Classify all 14 standard ASME/ISO GD&T symbols from a cropped symbol cell (`C0`).

    Covers: `▱` flatness, `⏤` straightness, `○` circularity, `⌭` cylindricity,
    `⌒` profile of a line, `⌓` profile of a surface, `∠` angularity,
    `⊥` perpendicularity, `//` parallelism, `⌖` position, `◎` concentricity,
    `⌯` symmetry, `↗` circular runout, and `⌰` total runout.
    """
    if sym_gray is None or sym_gray.size == 0 or min(sym_gray.shape[:2]) < 8:
        return "GD&T", "unknown"
    h, w = sym_gray.shape[:2]
    mx, my = max(2, int(0.12 * w)), max(2, int(0.14 * h))
    inner = sym_gray[my : h - my, mx : w - mx]
    if inner.size == 0 or min(inner.shape[:2]) < 6:
        return "GD&T", "unknown"
    dark = inner < 165
    ink = dark.astype(np.uint8)
    total = int(ink.sum())
    if total < 8:
        return "GD&T", "unknown"
    ch, cw = inner.shape[:2]

    # Row/col projections for bar & spine detection
    row_cov = np.mean(dark, axis=1)
    col_cov = np.mean(dark, axis=0)
    top_row_max = float(np.max(row_cov[: max(1, int(0.28 * ch))]))
    bot_row_max = float(np.max(row_cov[min(ch - 1, int(0.72 * ch)) :]))
    mid_row_center_max = float(np.max(row_cov[int(0.32 * ch) : max(int(0.32 * ch) + 1, int(0.68 * ch))]))
    mid_col_density = float(np.mean(dark[:, int(0.32 * cw) : max(int(0.32 * cw) + 1, int(0.68 * cw))]))
    mid_col_max = float(np.max(col_cov[int(0.30 * cw) : max(int(0.30 * cw) + 1, int(0.70 * cw))]))
    center_dot = float(np.mean(dark[int(0.38 * ch) : max(int(0.38 * ch) + 1, int(0.62 * ch)), int(0.38 * cw) : max(int(0.38 * cw) + 1, int(0.62 * cw))]))

    # Separated horizontal bar bands (for symmetry `⌯`, straightness `⏤`)
    bar_bands: list[tuple[int, int, float]] = []
    b_start: int | None = None
    for ri in range(ch):
        if float(row_cov[ri]) >= 0.28:
            if b_start is None:
                b_start = ri
        elif b_start is not None:
            bar_bands.append((b_start, ri - 1, float(np.max(row_cov[b_start:ri]))))
            b_start = None
    if b_start is not None:
        bar_bands.append((b_start, ch - 1, float(np.max(row_cov[b_start:ch]))))

    # 1. Closed contour / hole topology (handles ▱, ⌖, ◎, ⌭, ○, ⌓)
    cnts_c0, hier_c0 = cv2.findContours(ink * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier_c0 is not None:
        for ci_0, cc_0 in enumerate(cnts_c0):
            if int(hier_c0[0][ci_0][3]) != -1:
                continue
            rx0, ry0, rw0, rh0 = cv2.boundingRect(cc_0)
            if rw0 < max(7, int(0.30 * cw)) or rh0 < max(7, int(0.34 * ch)):
                continue
            asp = rw0 / float(max(1, rh0))
            if not (0.58 <= asp <= 2.30):
                continue
            holes_0: list[tuple[float, float, float, float]] = []
            ch_idx = int(hier_c0[0][ci_0][2])
            while ch_idx != -1:
                ha = float(cv2.contourArea(cnts_c0[ch_idx]))
                if ha >= 4.0:
                    hp = cv2.arcLength(cnts_c0[ch_idx], True)
                    hx0, hy0, hw0, hh0 = cv2.boundingRect(cnts_c0[ch_idx])
                    hc = (4.0 * math.pi * ha / (hp * hp)) if hp > 0 else 0.0
                    holes_0.append((ha, hc, (hx0 + 0.5 * hw0 - rx0) / float(max(1, rw0)), (hy0 + 0.5 * hh0 - ry0) / float(max(1, rh0))))
                ch_idx = int(hier_c0[0][ch_idx][0])
            max_ha = max((h_t[0] for h_t in holes_0), default=0.0)
            # Flatness `▱`
            if len(holes_0) == 1 and max_ha >= max(16.0, 0.12 * rw0 * rh0) and top_row_max >= 0.30 and bot_row_max >= 0.30 and holes_0[0][1] < 0.72:
                return "▱", "flatness"
            # Position `⌖`
            is_sq = 0.78 <= asp <= 1.28
            has_4q = (
                bool(holes_0)
                and min(h_t[2] for h_t in holes_0) < 0.45
                and max(h_t[2] for h_t in holes_0) > 0.55
                and min(h_t[3] for h_t in holes_0) < 0.45
                and max(h_t[3] for h_t in holes_0) > 0.55
            )
            if is_sq and has_4q and (len(holes_0) == 4 or (2 <= len(holes_0) <= 5 and bot_row_max < 0.28 and mid_col_density >= 0.50 and mid_row_center_max >= 0.48)):
                return "⌖", "position"
            # Cylindricity `⌭` (circle flanked by two slanted rails)
            if 2 <= len(holes_0) <= 3 and max_ha >= max(16.0, 0.08 * rw0 * rh0) and bot_row_max < 0.28:
                return "⌭", "cylindricity"
            if len(holes_0) == 1 and max_ha >= max(16.0, 0.08 * rw0 * rh0) and holes_0[0][1] >= 0.42:
                per_o = cv2.arcLength(cc_0, True)
                circ_o = (4.0 * math.pi * float(cv2.contourArea(cc_0)) / (per_o * per_o)) if per_o > 0 else 0.0
                hole_ratio = max_ha / float(max(1, rw0 * rh0))
                # Profile of a surface `⌓`
                if bot_row_max >= 0.42 and top_row_max < 0.28 and holes_0[0][1] < 0.72:
                    return "⌓", "profile_of_a_surface"
                # Concentricity `◎`
                if circ_o >= 0.58 and 0.80 <= asp <= 1.24 and hole_ratio >= 0.28 and center_dot >= 0.22:
                    return "◎", "concentricity"
                if asp >= 1.14 or hole_ratio < 0.28:
                    return "⌭", "cylindricity"
                if circ_o >= 0.52:
                    return "○", "circularity"

    # 2. Symmetry `⌯` (3 horizontal bars) & Straightness `⏤` (1 centered horizontal bar)
    if (
        len(bar_bands) == 3
        and mid_col_density < 0.45
        and bar_bands[1][2] >= bar_bands[0][2]
        and bar_bands[1][2] >= bar_bands[2][2]
        and bar_bands[0][1] < int(0.42 * ch)
        and bar_bands[2][0] >= int(0.58 * ch)
    ):
        return "⌯", "symmetry"
    if (
        len(bar_bands) == 1
        and int(0.32 * ch) <= bar_bands[0][0]
        and bar_bands[0][1] <= int(0.68 * ch)
        and bar_bands[0][2] >= 0.45
        and top_row_max < 0.18
        and bot_row_max < 0.18
    ):
        return "⏤", "straightness"

    # 3. Perpendicularity `⊥` (flat bottom rail + centered tall vertical spine)
    if bot_row_max >= 0.45 and top_row_max < 0.28 and mid_col_max >= 0.65:
        return "⊥", "perpendicularity"

    # 4. Angularity `∠` (flat bottom rail + slanted diagonal rising from left)
    tr_ink = int(ink[: ch // 2, cw // 2 :].sum())
    bl_ink = int(ink[ch // 2 :, : cw // 2].sum())
    tl_ink = int(ink[: ch // 2, : cw // 2].sum())
    br_ink = int(ink[ch // 2 :, cw // 2 :].sum())
    if bot_row_max >= 0.42 and tr_ink > 1.2 * max(1, tl_ink) and bl_ink > 0:
        return "∠", "angularity"

    # 5. Parallelism `//` (2 tall separated slanted strokes)
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(ink * 255)
    tall_ccs = [
        stats_cc[k]
        for k in range(1, n_cc)
        if stats_cc[k, cv2.CC_STAT_HEIGHT] >= int(0.42 * ch)
        and stats_cc[k, cv2.CC_STAT_WIDTH] >= 2
        and stats_cc[k, cv2.CC_STAT_AREA] >= 6
    ]
    if len(tall_ccs) == 2 and bot_row_max < 0.30 and top_row_max < 0.30:
        left_x = min(int(s[cv2.CC_STAT_LEFT]) for s in tall_ccs)
        right_x = max(int(s[cv2.CC_STAT_LEFT]) for s in tall_ccs)
        if right_x - left_x >= int(0.14 * cw):
            return "//", "parallelism"

    # 6. Runout `↗` vs Total Runout `⌰` (2 linked diagonal arrows)
    diag_pos = tr_ink + bl_ink
    diag_neg = tl_ink + br_ink
    if diag_pos > 1.50 * max(1, diag_neg) and tr_ink > 1.20 * max(1, tl_ink):
        if len(tall_ccs) >= 2 and bot_row_max >= 0.25:
            return "⌰", "total_runout"
        return "↗", "circular_runout"

    # 7. Profile of a line `⌒` (upper semicircle arc, open bottom)
    top_ink = int(ink[: ch // 2, :].sum())
    bot_ink = int(ink[ch // 2 :, :].sum())
    mid_bot = int(ink[int(ch * 0.55) :, int(cw * 0.22) : int(cw * 0.78)].sum())
    if top_ink > 1.25 * max(1, bot_ink) and mid_bot < 0.12 * total:
        return "⌒", "profile_of_a_line"

    return "GD&T", "unknown"


def _try_extract_gdt_frames(
    gray: np.ndarray,
    user_bbox: Sequence[int],
    balloon_polys: Sequence[Any],
    default_unit: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Detect and read bordered single- or multi-row GD&T Feature Control Frames
    (e.g. `↗ | 0.13 | A` stacked on `⌒ | 0.10 | A`) with frame lines kept intact!
    """
    rx, ry, rw, rh = [int(v) for v in user_bbox[:4]]
    sh, sw = gray.shape[:2]
    crop = gray[max(0, ry) : min(sh, ry + rh), max(0, rx) : min(sw, rx + rw)].copy()
    if crop.size == 0 or crop.shape[1] < 60 or crop.shape[0] < 20:
        return [], []
    crop_poly = shapely_box(rx, ry, rx + rw, ry + rh)
    for bp in balloon_polys:
        if crop_poly.intersects(bp):
            minx, miny, maxx, maxy = bp.bounds
            lx0, ly0 = max(0, int(math.floor(minx - rx))), max(0, int(math.floor(miny - ry)))
            lx1, ly1 = min(crop.shape[1], int(math.ceil(maxx - rx))), min(crop.shape[0], int(math.ceil(maxy - ry)))
            if lx1 > lx0 and ly1 > ly0:
                crop[ly0:ly1, lx0:lx1] = 255

    bw = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10)
    # Require vertical dividers to span >= 85% of the FULL row height so tall digit stems
    # (like `'1'` inside `0.13` / `0.10`, which span ~55-68% of row height) are NEVER mistaken
    # for GD&T cell walls when the user draws a tight box!
    h_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, int(crop.shape[1] * 0.22)), 1))
    v_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, int(min(crop.shape[0] * 0.18, 28)))))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kern)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kern)
    grid = cv2.bitwise_or(h_lines, v_lines)
    cnts, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def _cluster_idx(idxs: np.ndarray, gap: int = 6) -> list[int]:
        if len(idxs) == 0:
            return []
        groups: list[list[int]] = [[int(idxs[0])]]
        for v in idxs[1:]:
            if int(v) - groups[-1][-1] <= gap:
                groups[-1].append(int(v))
            else:
                groups.append([int(v)])
        return [int(round(sum(g) / len(g))) for g in groups]

    frames_out: list[dict[str, Any]] = []
    for cnt in cnts:
        fx, fy, fw, fh = cv2.boundingRect(cnt)
        if fw < 80 or fh < 20 or fw > int(0.95 * crop.shape[1]):
            continue
        sub_h = h_lines[fy : fy + fh, fx : fx + fw]
        h_ys = _cluster_idx(np.where((sub_h > 0).sum(axis=1) >= int(0.55 * fw))[0], gap=6)
        if len(h_ys) < 2:
            continue

        for r_i in range(len(h_ys) - 1):
            ry0, ry1 = fy + h_ys[r_i], fy + h_ys[r_i + 1]
            row_h = ry1 - ry0
            if row_h < 16 or row_h > 75:
                continue
            # Find vertical cell dividers PER ROW spanning >= 85% of row height (excludes digit '1'!).
            row_v = v_lines[max(0, ry0) : ry1, fx : fx + fw]
            row_v_xs = _cluster_idx(np.where((row_v > 0).sum(axis=0) >= int(0.85 * row_h))[0], gap=6)
            if len(row_v_xs) < 3:
                continue
            # Read each cell cleanly with box borders trimmed out (prevents vertical lines
            # splitting `0.13` into `'0','3'` or `0.10` into `'0','0','1'`).
            pad_y = max(2, int(round(0.10 * row_h)))
            pad_x = 3
            tol_val = None
            datums: list[str] = []
            confs: list[float] = []
            for c_i in range(1, len(row_v_xs) - 1):
                cx0 = fx + row_v_xs[c_i] + pad_x
                cx1 = fx + row_v_xs[c_i + 1] - pad_x
                if (cx1 - cx0) < 6:
                    continue
                cell_img = crop[max(0, ry0 + pad_y) : max(ry0 + pad_y + 4, ry1 - pad_y), max(0, cx0) : cx1]
                if cell_img.size == 0:
                    continue
                c_up = cv2.resize(cell_img, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                c_up = cv2.copyMakeBorder(c_up, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
                # Recognition-only skips DBNet so thin `.1` strokes inside `0.13` / `0.10` aren't split!
                c_txt = ""
                c_cf = 0.0
                try:
                    rec_res, _ = _get_rapid_ocr()(
                        cv2.cvtColor(c_up, cv2.COLOR_GRAY2BGR),
                        use_det=False,
                        use_cls=False,
                        use_rec=True,
                    )
                    if rec_res and len(rec_res[0]) >= 2:
                        c_txt = str(rec_res[0][0] or "").strip()
                        c_cf = float(rec_res[0][1] or 0.0)
                except Exception:
                    pass
                if not c_txt or c_cf < 0.55:
                    tess_cmd = _get_tesseract_cmd()
                    if tess_cmd:
                        try:
                            import pytesseract

                            pytesseract.pytesseract.tesseract_cmd = tess_cmd
                            t_out = pytesseract.image_to_string(
                                c_up,
                                config="--oem 3 --psm 7 -c tessedit_char_whitelist=0123456789.ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                            ).strip()
                            if t_out:
                                c_txt = t_out
                                c_cf = max(c_cf, 0.80)
                        except Exception:
                            pass
                if not c_txt:
                    continue
                m_num = re.search(r"(\d+\.\d+|\.\d+)", c_txt.replace(",", ".").replace(" ", ""))
                if m_num and tol_val is None:
                    tol_val = m_num.group(1)
                    confs.append(c_cf)
                    continue
                t_up = re.sub(r"[^A-Z]", "", c_txt.upper())
                if t_up and len(t_up) <= 2 and t_up in ("A", "B", "C", "D", "E", "F", "G", "H", "M", "L", "S"):
                    datums.append(t_up)
                    confs.append(c_cf)
            if tol_val is None:
                continue
            sym_x0, sym_x1 = fx + row_v_xs[0], fx + row_v_xs[1]
            sym_cell = crop[max(0, ry0) : ry1, max(0, sym_x0) : max(sym_x0 + 4, sym_x1)]
            sym_char, gdt_type = _classify_gdt_symbol_cell(sym_cell)
            txt_full = f"{sym_char} {tol_val}" + (f" {' '.join(datums)}" if datums else "")
            parsed = {
                "kind": "GDT",
                "symbol": sym_char,
                "gdt_type": gdt_type,
                "tolerance": float(tol_val),
                "datums": datums,
                "unit": default_unit,
                "raw_text": txt_full,
                "needs_review": gdt_type == "unknown",
            }
            conf = round(sum(confs) / max(1, len(confs)), 3) if confs else 0.85
            frame_x0 = rx + fx + row_v_xs[0]
            frame_w = max(8, row_v_xs[-1] - row_v_xs[0])
            frames_out.append(
                {
                    "id": f"rescan_gdt_{rx}_{ry}_{len(frames_out) + 1}",
                    "cls": "gdt_frame",
                    "bbox": [frame_x0, ry + ry0, frame_w, ry1 - ry0],
                    "text": txt_full,
                    "original_value": txt_full,
                    "confidence": conf,
                    "source": "rescan_region",
                    "parsed": parsed,
                    "ocr_engines": ["rapidocr", "gdt_geometry"],
                    "consensus_engines": ["rapidocr", "gdt_geometry"],
                    "consensus_votes": 2 if gdt_type != "unknown" else 1,
                    "deskew_angle": 0,
                    "rescanned_bbox": [rx, ry, rw, rh],
                    "needs_review": gdt_type == "unknown",
                    "validation_flags": [] if gdt_type != "unknown" else ["gdt_symbol_verify"],
                    "validation_messages": [
                        f"GD&T frame row extracted ({txt_full})" + (" — verify symbol" if gdt_type == "unknown" else "")
                    ],
                }
            )
    if frames_out:
        return frames_out, ["rapidocr", "gdt_geometry"]
    return [], []


def _merge_adjacent_vector_tokens(vec_toks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Join horizontally adjacent `pymupdf` dimension tokens (e.g. `'58,3' + '±' + '0,2'` -> `'58,3±0,2'`)
    without merging unrelated words or Gage Point qualifiers.
    """
    if len(vec_toks) <= 1:
        return [dict(t) for t in vec_toks]
    items = sorted(
        [
            {
                "text": str(t.get("text") or "").strip(),
                "bbox": [int(round(float(v))) for v in t["bbox"][:4]],
            }
            for t in vec_toks
            if str(t.get("text") or "").strip()
        ],
        key=lambda t: (t["bbox"][1] + t["bbox"][3] * 0.5, t["bbox"][0]),
    )
    # Cluster into visual rows by vertical center.
    rows: list[list[dict[str, Any]]] = []
    for it in items:
        cy = it["bbox"][1] + it["bbox"][3] * 0.5
        if rows and abs(cy - (sum(r["bbox"][1] + r["bbox"][3] * 0.5 for r in rows[-1]) / len(rows[-1]))) <= 10.0:
            rows[-1].append(it)
        else:
            rows.append([it])

    def _is_dim_piece(s: str) -> bool:
        return bool(
            re.match(
                r"^(?:[Øø⌀SRCR]{0,2}\d+(?:[.,]\d+)?(?:[±+\-°Xx×/]\d*(?:[.,]\d+)?)?|[±+\-°Xx×]|/\s*\d+(?:[.,]\d+)?)$",
                s.strip(),
            )
        )

    merged: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda t: t["bbox"][0])
        i = 0
        while i < len(row):
            cur = {"text": row[i]["text"], "bbox": list(row[i]["bbox"])}
            while i + 1 < len(row):
                nxt = row[i + 1]
                gap = nxt["bbox"][0] - (cur["bbox"][0] + cur["bbox"][2])
                if gap <= 16 and _is_dim_piece(cur["text"]) and _is_dim_piece(nxt["text"]):
                    # Avoid merging a plain word/tol with an unrelated distant token.
                    x0 = min(cur["bbox"][0], nxt["bbox"][0])
                    y0 = min(cur["bbox"][1], nxt["bbox"][1])
                    x1 = max(cur["bbox"][0] + cur["bbox"][2], nxt["bbox"][0] + nxt["bbox"][2])
                    y1 = max(cur["bbox"][1] + cur["bbox"][3], nxt["bbox"][1] + nxt["bbox"][3])
                    cur = {"text": cur["text"] + nxt["text"], "bbox": [x0, y0, max(2, x1 - x0), max(2, y1 - y0)]}
                    i += 1
                else:
                    break
            merged.append(cur)
            i += 1
    return merged


def _extract_balloon_int(bval: Any) -> int | None:
    if bval is None:
        return None
    m = re.match(r"^(\d+)", str(bval).strip())
    return int(m.group(1)) if m else None


def rescan_region_items(
    gray: np.ndarray,
    bbox: Sequence[int | float],
    *,
    existing_tokens: Sequence[dict[str, Any]] | None = None,
    existing_balloons: Sequence[dict[str, Any]] | None = None,
    layout: dict[str, Any] | None = None,
    page_kind: str | None = None,
    preferred_unit: str | None = None,
    use_multi_angle: bool = True,
    use_easyocr: bool = True,
    use_tesseract: bool = True,
    use_rapidocr: bool = True,
    use_vlm_fallback: bool = True,
    fast_escalate: bool = True,
    project_id: str = "default",
    budget: Any = None,
    ocr_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Rescan strictly inside `bbox` using Shapely balloon masking, CAD line removal,
    auto-deskew, and an independent 3-engine OCR ensemble (RapidOCR + Tesseract + EasyOCR).
    """
    if gray is None or gray.size == 0:
        raise ValueError("Drawing grayscale image is missing.")
    sh, sw = gray.shape[:2]
    rx, ry, rw, rh = _clamp_bbox(bbox, sw, sh)
    # Guard: never allow a full-sheet drag to overwrite the whole drawing (e.g. via Notes Mode)!
    if (rw * rh) > 0.45 * (sw * sh):
        return {
            "bbox": [rx, ry, rw, rh],
            "items": [],
            "angles_run": [],
            "engines_used": [],
            "used_vector_tokens": 0,
            "masked_balloons": 0,
            "token_count": 0,
            "skipped_too_large": True,
        }
    # Keep crop padding tight so neighboring callouts (e.g. tail of Ra6.3 above R0.3) are NOT pulled in.
    pad = 8
    ox, oy = max(0, rx - pad), max(0, ry - pad)
    x1, y1 = min(sw, rx + rw + pad), min(sh, ry + rh + pad)
    crop = gray[oy:y1, ox:x1]

    base_tb_meta = dict(((layout or {}).get("title_block") or {}).get("metadata") or {})
    default_unit = preferred_unit or str(base_tb_meta.get("units") or "mm")
    # Discover missing pre-printed balloons (e.g. [20], [21], [21A]) & split touching pairs ([12]/[13])!
    if ocr_fn is None:
        in_box_balloons, bals_changed = _discover_in_box_balloons(gray, [rx, ry, rw, rh], existing_balloons, existing_tokens)
    else:
        in_box_balloons = [
            b
            for b in (existing_balloons or [])
            if b.get("balloon_number") not in (None, "") and _center_in_bbox(b.get("bbox"), [rx, ry, rw, rh], pad=6.0)
        ]
        bals_changed = False
    balloon_polys = _balloon_polygons(list(existing_balloons or []) + list(in_box_balloons), pad=3.0)

    # Stage 0a: Fast horizontal Notes Mode (for compact multi-line prose / numbered NOTE blocks).
    # Refuse on very wide / large boxes so mixed drawings + tables never turn into [note] rows!
    if ocr_fn is None and rw >= 90 and rh >= 24 and (rw * rh) <= 0.35 * (sw * sh) and rw <= 0.65 * sw:
        note_items, note_engines = _try_extract_notes_region(
            crop,
            ox,
            oy,
            [rx, ry, rw, rh],
            balloon_polys,
            in_box_balloons,
            use_rapidocr=use_rapidocr,
            use_tesseract=use_tesseract,
        )
        if note_items:
            return {
                "bbox": [rx, ry, rw, rh],
                "items": note_items,
                "angles_run": [0],
                "engines_used": note_engines,
                "used_vector_tokens": 0,
                "masked_balloons": len(balloon_polys),
                "discovered_balloons": in_box_balloons if bals_changed else [],
                "token_count": len(note_items),
                "mode": "notes",
            }

    # Stage 0b: Dedicated GD&T Feature Control Frame reader (keeps frame borders intact!).
    if ocr_fn is None and rw >= 80 and rh >= 20:
        gdt_items, gdt_engines = _try_extract_gdt_frames(gray, [rx, ry, rw, rh], balloon_polys, default_unit)
        if gdt_items:
            return {
                "bbox": [rx, ry, rw, rh],
                "items": gdt_items,
                "angles_run": [0],
                "engines_used": gdt_engines,
                "used_vector_tokens": 0,
                "masked_balloons": len(balloon_polys),
                "discovered_balloons": in_box_balloons if bals_changed else [],
                "token_count": len(gdt_items),
                "mode": "gdt_frame",
            }

    # Stage 1: Shapely balloon mask + upscale + CAD line removal + auto-angle discovery.
    cleaned, raw_up, scale, auto_angles, extra_polys = _prepare_clean_crop(crop, ox, oy, balloon_polys)
    all_balloon_polys = list(balloon_polys) + extra_polys
    angles_to_run = auto_angles if use_multi_angle else [0]

    detections: list[dict[str, Any]] = []
    engines_used: list[str] = []

    # Include pure vector PDF tokens inside the user's box (excluding any pre-printed balloon stamps!).
    is_hybrid = str(page_kind or "").upper() == "HYBRID"
    raw_vec_toks = [
        t
        for t in (existing_tokens or [])
        if str(t.get("source") or "") == "pymupdf"
        and isinstance(t.get("bbox"), (list, tuple))
        and len(t["bbox"]) >= 4
        and _center_in_bbox(t["bbox"], [rx, ry, rw, rh], pad=2.0)
        and not _is_inside_any_poly(t["bbox"], all_balloon_polys)
        and not is_hybrid
    ]
    vec_toks = _merge_adjacent_vector_tokens(raw_vec_toks)
    for vt in vec_toks:
        detections.append(
            {
                "text": str(vt.get("text") or "").strip(),
                "bbox": [int(round(float(v))) for v in vt["bbox"][:4]],
                "confidence": 1.0,
                "engine": "pymupdf",
                "angle": 0,
                "variant": "vector",
            }
        )
    if vec_toks:
        engines_used.append("pymupdf")

    # Stage 2: Run independent OCR engines on auto-deskewed, balloon-masked, line-erased crop.
    if ocr_fn is not None:
        # Custom injected OCR function (for fast deterministic unit tests).
        engines_used.append("custom_ocr")
        for ang in angles_to_run:
            rot, M_inv = _rotate_with_inv(cleaned, float(ang))
            bgr = cv2.cvtColor(rot, cv2.COLOR_GRAY2BGR)
            raw = ocr_fn(bgr, page=1, use_crop_cache=False) or []
            for t in raw:
                txt = str(t.get("text") or "").strip()
                bb = t.get("bbox")
                if not txt or not isinstance(bb, (list, tuple)) or len(bb) < 4:
                    continue
                rx0, ry0, rw0, rh0 = [float(v) for v in bb[:4]]
                quad = [[rx0, ry0], [rx0 + rw0, ry0], [rx0 + rw0, ry0 + rh0], [rx0, ry0 + rh0]]
                s_bb = _map_quad_to_sheet(quad, M_inv, scale, ox, oy, sw, sh)
                detections.append(
                    {
                        "text": txt,
                        "bbox": s_bb,
                        "confidence": float(t.get("confidence") or 0.0),
                        "engine": "custom_ocr",
                        "angle": int(ang),
                        "variant": "clean",
                    }
                )
    else:
        # Pass A: Run fast engines (RapidOCR + Tesseract) across all candidate angles first.
        angle_hits: dict[int, int] = {}
        rot_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for ang in angles_to_run:
            rot_clean, M_inv = _rotate_with_inv(cleaned, float(ang))
            rot_cache[int(ang)] = (rot_clean, M_inv)
            hits_this = 0
            if use_rapidocr:
                try:
                    r_hits = _run_rapid_on_rot(rot_clean, M_inv, scale, ox, oy, sw, sh, int(ang), "clean")
                    detections.extend(r_hits)
                    hits_this += len(r_hits)
                    if "rapidocr" not in engines_used:
                        engines_used.append("rapidocr")
                except Exception as exc:
                    logger.debug("Rescanner RapidOCR skipped at %s°: %s", ang, exc)
            if use_tesseract:
                try:
                    t_hits = _run_tesseract_on_rot(rot_clean, M_inv, scale, ox, oy, sw, sh, int(ang), "clean")
                    detections.extend(t_hits)
                    hits_this += len(t_hits)
                    if "tesseract" not in engines_used:
                        engines_used.append("tesseract")
                except Exception as exc:
                    logger.debug("Rescanner Tesseract skipped at %s°: %s", ang, exc)
            angle_hits[int(ang)] = hits_this

        # Pass B: Smart EasyOCR escalation!
        # When `fast_escalate=True`, skip the heavier PyTorch EasyOCR pass if RapidOCR + Tesseract
        # already reached 2/2 consensus on every item with high confidence (>= 0.85).
        skip_easy = False
        if use_easyocr and fast_escalate:
            prelim_fast = _cluster_and_vote(detections, default_unit, [rx, ry, rw, rh], all_balloon_polys)
            if prelim_fast and all(it.get("consensus_votes", 0) >= 2 and float(it.get("confidence") or 0.0) >= 0.85 for it in prelim_fast):
                skip_easy = True

        if use_easyocr and not skip_easy:
            easy_angles = [
                a
                for a, _ in sorted(angle_hits.items(), key=lambda kv: (kv[1], 1 if kv[0] not in (0, 90, -90) else 0), reverse=True)
            ][:2]
            for ang in easy_angles:
                rot_clean, M_inv = rot_cache[int(ang)]
                try:
                    e_hits = _run_easyocr_on_rot(rot_clean, M_inv, scale, ox, oy, sw, sh, int(ang), "clean")
                    detections.extend(e_hits)
                    if "easyocr" not in engines_used:
                        engines_used.append("easyocr")
                except Exception as exc:
                    logger.debug("Rescanner EasyOCR skipped at %s°: %s", ang, exc)

        # Fallback: if line removal found nothing OR only produced low-confidence / dot-less readings
        # (e.g. roughness `3.2` beside a `√` triangle where line subtraction nicked the decimal dot!),
        # also run RapidOCR + Tesseract on balloon-masked `raw_up` (lines intact!).
        prelim = _cluster_and_vote(detections, default_unit, [rx, ry, rw, rh], all_balloon_polys)
        needs_raw_check = (not prelim) or all(
            (it.get("consensus_votes", 0) < 2 and float(it.get("confidence") or 0.0) < 0.88)
            or (re.match(r"^\d{2}$", str(it.get("text") or "")) and float(it.get("confidence") or 0.0) < 0.80)
            for it in prelim
        )
        if needs_raw_check:
            for ang in angles_to_run[:4]:
                rot_raw, M_inv_r = _rotate_with_inv(raw_up, float(ang))
                if use_rapidocr:
                    try:
                        detections.extend(_run_rapid_on_rot(rot_raw, M_inv_r, scale, ox, oy, sw, sh, int(ang), "raw"))
                    except Exception:
                        pass
                if use_tesseract:
                    try:
                        detections.extend(_run_tesseract_on_rot(rot_raw, M_inv_r, scale, ox, oy, sw, sh, int(ang), "raw"))
                    except Exception:
                        pass

    kept_items = _cluster_and_vote(
        detections,
        default_unit,
        [rx, ry, rw, rh],
        all_balloon_polys,
        general_tol_table=(layout or {}).get("general_tolerance_table"),
    )

    # Stage 3: Optional Gemini VLM fallback if the 3-engine ensemble found zero items.
    if not kept_items and use_vlm_fallback:
        try:
            from inspection.ai_assist import recover_callout_crop_with_gemini

            raw_ocr = " ".join(str(d.get("text") or "").strip() for d in detections if str(d.get("text") or "").strip()).strip()
            vlm_res = recover_callout_crop_with_gemini(
                crop,
                ocr_text=raw_ocr,
                default_unit=default_unit,
                item_id="rescan_region",
                project_id=project_id,
                budget=budget,
            )
            vlm_payload = (vlm_res or {}).get("vlm") or {}
            v_txt = str(vlm_payload.get("normalized_text") or "").strip()
            if (
                vlm_res
                and not vlm_res.get("shadow_only")
                and str(vlm_payload.get("status") or "") == "ok"
                and v_txt
            ):
                parsed, is_gdt, cls = _parse_candidate(v_txt, default_unit)
                if parsed is not None:
                    engines_used.append("gemini_vlm")
                    kept_items.append(
                        {
                            "id": f"rescan_{rx}_{ry}_vlm_1",
                            "cls": cls,
                            "bbox": [rx, ry, rw, rh],
                            "text": _normalize_eng_text(v_txt),
                            "original_value": v_txt,
                            "confidence": float(vlm_payload.get("confidence") or 0.78),
                            "source": "rescan_region",
                            "parsed": parsed,
                            "ocr_engines": ["gemini_vlm"],
                            "consensus_engines": ["gemini_vlm"],
                            "consensus_votes": 1,
                            "deskew_angle": 0,
                            "rescanned_bbox": [rx, ry, rw, rh],
                            "needs_review": True,
                            "validation_flags": [],
                            "validation_messages": ["Recovered by Rescan VLM fallback — verify"],
                        }
                    )
        except Exception as exc:
            logger.debug("Rescan VLM fallback skipped: %s", exc)

    return {
        "bbox": [rx, ry, rw, rh],
        "items": kept_items,
        "angles_run": angles_to_run,
        "engines_used": engines_used,
        "used_vector_tokens": len(vec_toks),
        "masked_balloons": len(all_balloon_polys),
        "discovered_balloons": in_box_balloons if bals_changed else [],
        "token_count": len(detections),
    }


def _pair_items_with_balloons(
    items: Sequence[dict[str, Any]],
    balloons: Sequence[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    """Optimally pair extracted value items with pre-printed balloons inside the box.

    Uses Shapely center distance with row alignment priority (`dy` weighted 2.2x `dx`)
    so stacked rows like `R0.3 <-> [25]` and `R0.4 <-> [26]` never swap.
    Returns `(item_index -> balloon_dict, unmatched_items)`.
    """
    candidates: list[tuple[float, int, int]] = []
    for ii, it in enumerate(items):
        ibb = it.get("bbox")
        if not isinstance(ibb, (list, tuple)) or len(ibb) < 4:
            continue
        icx = float(ibb[0]) + float(ibb[2]) * 0.5
        # Multi-line notes align their pre-printed balloon with the FIRST line, not paragraph center.
        icy = (
            float(ibb[1]) + min(10.0, float(ibb[3]) * 0.5)
            if str(it.get("cls") or "") == "note"
            else float(ibb[1]) + float(ibb[3]) * 0.5
        )
        for bi, b in enumerate(balloons):
            bbb = b.get("bbox")
            if not isinstance(bbb, (list, tuple)) or len(bbb) < 4:
                continue
            bcx = float(bbb[0]) + float(bbb[2]) * 0.5
            bcy = float(bbb[1]) + float(bbb[3]) * 0.5
            dx = abs(bcx - icx)
            dy = abs(bcy - icy)
            score = math.hypot(dx, dy * 2.2)
            candidates.append((score, ii, bi))

    candidates.sort(key=lambda t: t[0])
    used_items: set[int] = set()
    used_bals: set[int] = set()
    pairs: dict[int, dict[str, Any]] = {}
    for _, ii, bi in candidates:
        if ii in used_items or bi in used_bals:
            continue
        used_items.add(ii)
        used_bals.add(bi)
        pairs[ii] = balloons[bi]

    unmatched = [dict(it) for idx, it in enumerate(items) if idx not in used_items]
    return pairs, unmatched


def merge_rescanned_region(
    validated: dict[str, Any] | None,
    rescanned_items: Sequence[dict[str, Any]],
    bbox: Sequence[int | float],
    *,
    has_existing_balloons: bool | None = None,
    discovered_balloons: Sequence[dict[str, Any]] | None = None,
    allow_empty_delete: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Surgically replace existing items inside `bbox` with `rescanned_items`.

    - **Already-ballooned drawings (`has_existing_balloons=True`)**: NEVER invents new
      balloon numbers (`max_existing + 1`). Pairs each rescanned value directly with
      the pre-printed balloon inside the user's drawn box (updating that balloon's link),
      or falls back only to a removed item's existing balloon number. Any extra value
      with no matching balloon is skipped (use "+ Add Balloon" to create a new balloon).
    - **Unballooned drawings (`has_existing_balloons=False`)**: Reuses replaced balloon
      numbers in sorted order and assigns `max_existing + 1` for newly discovered items.
    """
    val = dict(validated or {})
    if has_existing_balloons is None:
        has_existing_balloons = bool(val.get("has_existing_balloons"))
    chars = list(val.get("characteristics") or [])
    refs = list(val.get("reference_items") or [])
    notes = list(val.get("notes") or [])
    balloons = [dict(b) for b in (val.get("balloons") or [])]
    # Integrate any newly split (e.g. [12]/[13]) or recovered pre-printed balloons (e.g. [20], [21], [21A])
    # strictly inside `bbox` before pairing!
    if discovered_balloons:
        kept_bals = [b for b in balloons if not _center_in_bbox(b.get("bbox"), bbox, pad=6.0)]
        balloons = kept_bals + [dict(db) for db in discovered_balloons]
        val["balloons"] = balloons

    removed_chars: list[dict[str, Any]] = []
    kept_chars: list[dict[str, Any]] = []
    for c in chars:
        if _center_in_bbox(c.get("bbox"), bbox, pad=4.0):
            removed_chars.append(c)
        else:
            kept_chars.append(c)

    if not rescanned_items and not allow_empty_delete and removed_chars:
        summary = {
            "bbox": [int(round(float(v))) for v in bbox[:4]],
            "removed_count": 0,
            "added_count": 0,
            "reused_balloons": [],
            "assigned_balloons": [],
            "skipped_empty_delete": True,
            "has_existing_balloons": bool(has_existing_balloons),
            "skipped_unballooned": [],
        }
        return val, summary

    removed_refs = [r for r in refs if _center_in_bbox(r.get("bbox"), bbox, pad=4.0)]
    kept_refs = [r for r in refs if not _center_in_bbox(r.get("bbox"), bbox, pad=4.0)]
    kept_notes = [n for n in notes if not _center_in_bbox(n.get("bbox"), bbox, pad=4.0)]

    assigned_balloons: list[Any] = []
    reused_used: list[Any] = []
    added_items: list[dict[str, Any]] = []
    skipped_unballooned: list[str] = []

    if has_existing_balloons:
        # 1. Collect pre-printed balloons whose center lies inside the user's drawn box.
        in_box_balloons = [
            b
            for b in balloons
            if b.get("balloon_number") not in (None, "")
            and _center_in_bbox(b.get("bbox"), bbox, pad=6.0)
        ]

        if in_box_balloons:
            pairs, _ = _pair_items_with_balloons(rescanned_items, in_box_balloons)
            # Drop ONLY an exact stale link to a pre-printed balloon inside `bbox` (by `linked_to_id`).
            # Do NOT drop unrelated characteristics on the opposite side of a bilingual sheet
            # that share the same balloon number (e.g. Japanese note #28 left vs English note #28 right)!
            paired_prev_links = {str(b.get("linked_to_id")) for b in pairs.values() if b.get("linked_to_id")}
            if paired_prev_links:
                new_kept_chars: list[dict[str, Any]] = []
                for kc in kept_chars:
                    if kc.get("id") and str(kc.get("id")) in paired_prev_links:
                        removed_chars.append(kc)
                        continue
                    new_kept_chars.append(kc)
                kept_chars = new_kept_chars

            for idx, it in enumerate(rescanned_items):
                b = pairs.get(idx)
                if b is None:
                    skipped_unballooned.append(str(it.get("text") or ""))
                    continue
                bn = b.get("balloon_number")
                new_it = dict(it)
                new_it["balloon_number"] = bn
                new_it["balloon_numbers"] = [bn]
                new_it["balloon_source"] = "existing"
                if isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) >= 4:
                    new_it["balloon_bbox"] = [int(round(float(v))) for v in b["bbox"][:4]]
                # Update pre-printed balloon link so overlay & AS9102 stay in sync.
                b["linked_to_id"] = new_it.get("id")
                b["association_method"] = "rescan_region"
                assigned_balloons.append(bn)
                reused_used.append(bn)
                added_items.append(new_it)
            val["balloons"] = balloons
        else:
            # No pre-printed balloon was inside the drawn box:
            # ONLY reuse existing unique balloon numbers from `removed_chars` — NEVER invent new numbers!
            used_outside = {
                str(c.get("balloon_number"))
                for c in kept_chars + kept_refs + kept_notes
                if c.get("balloon_number") not in (None, "")
            }
            reused_pool: list[Any] = []
            seen_reused: set[str] = set()
            for r in sorted(removed_chars, key=lambda x: _extract_balloon_int(x.get("balloon_number")) or 999999):
                bn = r.get("balloon_number")
                if bn in (None, ""):
                    continue
                bkey = str(bn)
                if bkey in used_outside or bkey in seen_reused:
                    continue
                seen_reused.add(bkey)
                reused_pool.append(bn)

            if not reused_pool and not removed_chars:
                # User boxed an unballooned value on an already-ballooned drawing -> keep sheet untouched!
                summary = {
                    "bbox": [int(round(float(v))) for v in bbox[:4]],
                    "removed_count": 0,
                    "added_count": 0,
                    "reused_balloons": [],
                    "assigned_balloons": [],
                    "skipped_no_balloon": True,
                    "skipped_unballooned": [str(it.get("text") or "") for it in rescanned_items],
                    "has_existing_balloons": True,
                }
                return val, summary

            for it in rescanned_items:
                if not reused_pool:
                    skipped_unballooned.append(str(it.get("text") or ""))
                    continue
                bn = reused_pool.pop(0)
                new_it = dict(it)
                new_it["balloon_number"] = bn
                new_it["balloon_numbers"] = [bn]
                new_it["balloon_source"] = "rescan_region"
                reused_used.append(bn)
                assigned_balloons.append(bn)
                added_items.append(new_it)

        # If we skipped everything and matched nothing, preserve existing items rather than deleting them!
        if not added_items and removed_chars and not allow_empty_delete:
            summary = {
                "bbox": [int(round(float(v))) for v in bbox[:4]],
                "removed_count": 0,
                "added_count": 0,
                "reused_balloons": [],
                "assigned_balloons": [],
                "skipped_no_balloon": True,
                "skipped_unballooned": skipped_unballooned,
                "has_existing_balloons": True,
            }
            return val, summary
    else:
        # Unballooned drawing: reuse replaced balloon numbers in sorted order and allocate
        # `max_existing + 1` for newly discovered items inside the box.
        used_outside = set()
        max_existing = 0
        for c in kept_chars + kept_refs + kept_notes:
            bn = c.get("balloon_number")
            if bn not in (None, ""):
                used_outside.add(str(bn))
            bi = _extract_balloon_int(bn)
            if bi is not None and bi > max_existing:
                max_existing = bi

        reused_pool = []
        seen_reused = set()
        for r in sorted(removed_chars, key=lambda x: _extract_balloon_int(x.get("balloon_number")) or 999999):
            bn = r.get("balloon_number")
            if bn in (None, ""):
                continue
            bkey = str(bn)
            if bkey in used_outside or bkey in seen_reused:
                continue
            seen_reused.add(bkey)
            reused_pool.append(bn)
            bi = _extract_balloon_int(bn)
            if bi is not None and bi > max_existing:
                max_existing = bi

        for it in rescanned_items:
            new_it = dict(it)
            if reused_pool:
                bn = reused_pool.pop(0)
                reused_used.append(bn)
            else:
                max_existing += 1
                while str(max_existing) in used_outside:
                    max_existing += 1
                bn = max_existing
                used_outside.add(str(bn))
            new_it["balloon_number"] = bn
            new_it["balloon_numbers"] = [bn]
            new_it["balloon_source"] = "rescan_region"
            assigned_balloons.append(bn)
            added_items.append(new_it)

    val["characteristics"] = kept_chars + added_items
    val["reference_items"] = kept_refs
    val["notes"] = kept_notes
    val["all_items"] = list(val["characteristics"]) + list(kept_refs) + list(kept_notes)
    if isinstance(val.get("validation_summary"), dict):
        vs = dict(val["validation_summary"])
        vs["total_items"] = len(val["all_items"])
        vs["needs_review_count"] = sum(1 for c in val["characteristics"] if c.get("needs_review"))
        flag_counts: dict[str, int] = {}
        for c in val["characteristics"]:
            for fl in c.get("validation_flags") or []:
                fkey = str(fl)
                flag_counts[fkey] = flag_counts.get(fkey, 0) + 1
        vs["flag_counts"] = flag_counts
        val["validation_summary"] = vs

    summary = {
        "bbox": [int(round(float(v))) for v in bbox[:4]],
        "removed_count": len(removed_chars) + len(removed_refs),
        "added_count": len(added_items),
        "reused_balloons": reused_used,
        "assigned_balloons": assigned_balloons,
        "has_existing_balloons": bool(has_existing_balloons),
        "skipped_unballooned": skipped_unballooned,
    }
    return val, summary


__all__ = ["merge_rescanned_region", "rescan_region_items"]
