"""Stage 3 characteristic & annotation detector for 2D engineering drawings.

Extends the existing YOLO pipeline (`recognition.DETECTORS`, local `.pt` weights,
and optional remote inference client) with deterministic rule-based + OpenCV
fallback detection from Stage 1 (`parser`) and Stage 2 (`ingest` / `layout`)
outputs so the app runs 100% offline on CPU when no YOLO weights or `ultralytics`
are installed.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import cv2
import numpy as np

from inspection.drawing_patterns import (
    BALLOON_ID_RE,
    BARE_NOM_RE,
    BOM_MATERIAL_TOKEN_RE,
    CONFIDENTIAL_NOTICE_RE,
    ENCLOSED_BALLOON_MAP,
    ENGINEERING_KEYWORD_RE,
    EXPLICIT_DEPTH_TOKEN_RE,
    GDT_LEAD_CHARS,
    HOLE_CALLOUT_PREFIX_RE,
    QTY_PREFIX_RE,
    RC_PREFIX_RE,
    ROUGHNESS_PROCESS_WORDS,
    SURFACE_FINISH_RE,
    extract_surface_finish_info,
    format_balloon_id,
)
from inspection.parser import (
    GeneralToleranceLookup,
    check_dual_unit_match,
    parse_dimension,
    parse_dual_token,
    parse_gdt_frame,
    parse_general_tolerance,
)

logger = logging.getLogger(__name__)

DETECTION_CLASSES: tuple[str, ...] = (
    "linear_dim",
    "diameter_dim",
    "radius_dim",
    "angle_dim",
    "chamfer_dim",
    "gdt_frame",
    "datum_label",
    "balloon",
    "surface_finish",
    "note",
)

# Canonicalize varied YOLO / dataset taxonomy names onto DETECTION_CLASSES.
YOLO_TAXONOMY_ALIASES: dict[str, str] = {
    "linear_dim": "linear_dim",
    "linear_dimension": "linear_dim",
    "linear": "linear_dim",
    "dimension": "linear_dim",
    "dim": "linear_dim",
    "depth_dim": "linear_dim",
    "diameter_dim": "diameter_dim",
    "diameter": "diameter_dim",
    "phi_dim": "diameter_dim",
    "hole_dim": "diameter_dim",
    "radius_dim": "radius_dim",
    "radius": "radius_dim",
    "r_dim": "radius_dim",
    "angle_dim": "angle_dim",
    "angle": "angle_dim",
    "angular_dim": "angle_dim",
    "chamfer_dim": "chamfer_dim",
    "chamfer": "chamfer_dim",
    "gdt_frame": "gdt_frame",
    "gdt": "gdt_frame",
    "fcf": "gdt_frame",
    "feature_control_frame": "gdt_frame",
    "datum_label": "datum_label",
    "datum": "datum_label",
    "datum_tag": "datum_label",
    "datum_feature": "datum_label",
    "balloon": "balloon",
    "bubble": "balloon",
    "item_balloon": "balloon",
    "callout_balloon": "balloon",
    "surface_finish": "surface_finish",
    "surface_roughness": "surface_finish",
    "roughness": "surface_finish",
    "finish": "surface_finish",
    "note": "note",
    "notes": "note",
    "general_note": "note",
}

_GDT_LEAD_CHARS = set(GDT_LEAD_CHARS)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_SURFACE_FINISH_RE = SURFACE_FINISH_RE
_ENCLOSED_BALLOON_MAP: dict[str, int] = dict(ENCLOSED_BALLOON_MAP)
_BALLOON_INT_RE = BALLOON_ID_RE
_REVISION_MARKER_RE = re.compile(r"^B\s*([1-9][0-9]{0,2})$", re.IGNORECASE)
_ZONE_DELTA_NOISE_RE = re.compile(r"^[A-HJ-NP-Z][1-9](?:[A-Z]{1,3})?$")
_DATUM_HYPHEN_RE = re.compile(r"^\s*[-|\[(\{]\s*([A-HJ-NP-Z])\s*[-|\])\}]\s*$")
_DATUM_SINGLE_LETTER_RE = re.compile(r"^\s*([A-HJ-NP-Z])\s*$")
_BORDER_ZONE_MARKER_RE = re.compile(r"^(?:[0-9]|1[0-9]|2[0-4]|[A-HJ-NP-Z])$")


def _format_balloon_match(m: re.Match[str]) -> int | str:
    """Convert a balloon regex match to an int or sub-balloon string (e.g. '21-1', '21.1', '3A')."""
    formatted = format_balloon_id(m.group(0))
    if formatted is not None:
        return formatted
    if m.lastindex and m.lastindex >= 3 and m.group(3):
        sep = "." if m.group(2) == "." else "-"
        return f"{m.group(1)}{sep}{m.group(3)}"
    if m.lastindex and m.lastindex >= 4 and m.group(4):
        return f"{m.group(1)}{m.group(4).upper()}"
    return int(m.group(1))
_EXPLICIT_DEPTH_TOKEN_RE = EXPLICIT_DEPTH_TOKEN_RE
_HOLE_CALLOUT_PREFIX_RE = HOLE_CALLOUT_PREFIX_RE
_HOLE_DEPTH_SPLIT_RE = re.compile(
    r"^(?P<main>.+?)\s*(?:[/,;x×]|(?<=[°\dA-Za-z)\]\"])\s+|\s+-\s+)\s*"
    r"(?P<depth>(?:[↓↧]\s*\.?\d+(?:[.,]\d+)?|\b(?:DEPTH|DP\.?)\s*[:=]?\s*\.?\d+(?:[.,]\d+)?|\d*(?:[.,]\d+)?\s*\b(?:DEEP|DP\.?|DEPTH)\b)(?:[^A-Za-z\n]{0,20})?)$",
    re.I,
)
_NON_DIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:SCALE|SHEET|REV|REVISION|DWG|DRAWING|PAGE|DATE|ISO|ASME|DIN|ANSI|ASTM|JIS|GB/T|GOST|BS|NF|IS)\b", re.I),
    re.compile(r"^(?:SECTION|DETAIL|VIEW|PROJECTION|THIRD|FIRST|ANGLE)\b", re.I),
    re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$"),  # dates like 05/07/15
    re.compile(r"^\d+\s*:\s*\d+$"),  # pure scale 1:2, 2:1 (no units/tolerance/symbol)
    re.compile(r"^[A-Z]{2,}\d*[-_]\d+$"),  # drawing codes
    re.compile(r"^(?:WEIGHT|MASS|MAT(?:ERIAL)?|FINISH|COATING|TOLERANCE)\b", re.I),
    re.compile(r"\b(?:THRU\s+SS|SS\s*\d{2,4}\s*[-–]|N\d{2,4}[A-Z]?\s*\d{3,}|BU\.?\s*N[O0]\.?|DRG\.?\s*\d|AS\s+ITEM\b|PLAN\s+N[O0]\.?|CONTRACT\s+N[O0]\.?|ORDER\s+N[O0]\.?)\b", re.I),
    re.compile(r"^\s*(?:THRU\s+)?SS\s*\*?\s*\d{2,4}(?:\s*[-–]\s*\d{2,4})?(?:\s*[-–]\s*[A-Z])?\s*$", re.I),
    re.compile(r"^\s*(?:II|TI|TT|JJ|LI)\s*\d{3,4}\s*$", re.I),
    re.compile(r"^\d{2,4}\s*[-–.]\s*\d{2,4}[A-Z]$", re.I),  # plan numbers like 150-408K
    re.compile(r"^\d{4}\s*[-–]\s*\d{3,4}$"),  # archive stamps like 1781-381
)


@dataclass
class DetectedItem:
    """Structured detection on a 2D manufacturing drawing."""

    id: str
    cls: str
    bbox: list[int]
    text: str = ""
    confidence: float = 0.85
    source: str = "rule_ocr"
    raw_class: Optional[str] = None
    view_id: Optional[int] = None
    view_label: Optional[str] = None
    in_ignored_view: bool = False
    parsed: dict[str, Any] = field(default_factory=dict)
    balloon_number: Optional[int | str] = None
    balloon_source: Optional[str] = None
    linked_to_id: Optional[str] = None
    association_method: Optional[str] = None
    linked_feature: Optional[dict[str, Any]] = None
    validation_flags: list[str] = field(default_factory=list)
    validation_messages: list[str] = field(default_factory=list)
    needs_review: bool = False
    notes: Optional[str] = None
    alt_value: Optional[float] = None
    alt_unit: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_yolo_class(raw_label: str) -> Optional[str]:
    """Map an arbitrary YOLO class label onto `DETECTION_CLASSES` when known."""
    if not raw_label:
        return None
    key = re.sub(r"[\s\-]+", "_", raw_label.strip().lower())
    if key in YOLO_TAXONOMY_ALIASES:
        return YOLO_TAXONOMY_ALIASES[key]
    for alias, canon in YOLO_TAXONOMY_ALIASES.items():
        if alias in key:
            return canon
    return None


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def discover_yolo_weights(model_path: str | Path | None = None) -> Optional[Path]:
    """Search configured paths and existing repo weight locations for `.pt` weights."""
    candidates: list[Path] = []
    if model_path:
        candidates.append(Path(model_path))
    env_path = os.getenv("YOLO_MODEL_PATH", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    root = _repo_root()
    candidates.extend(
        [
            root / "models" / "drawing_yolo.pt",
            root / "models" / "best.pt",
            root / "deployment" / "huggingface-yolo" / "models" / "drawing_yolo.pt",
            root / "deployment" / "huggingface-yolo" / "models" / "best.pt",
        ]
    )
    seen: set[str] = set()
    for path in candidates:
        resolved = str(path.resolve()) if path.exists() else str(path)
        if resolved in seen:
            continue
        seen.add(resolved)
        if path.is_file():
            return path
    return None


def _bbox_iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1, aw, ah = a[:4]
    bx1, by1, bw, bh = b[:4]
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def _bbox_contains_center(outer: Sequence[float], inner: Sequence[float], pad: float = 0.0) -> bool:
    ox, oy, ow, oh = outer[:4]
    cx = inner[0] + inner[2] / 2.0
    cy = inner[1] + inner[3] / 2.0
    return (ox - pad) <= cx <= (ox + ow + pad) and (oy - pad) <= cy <= (oy + oh + pad)


def _xyxy_to_xywh(box: Sequence[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    x = max(0, min(width - 1, int(round(min(x1, x2)))))
    y = max(0, min(height - 1, int(round(min(y1, y2)))))
    x_max = max(x + 1, min(width, int(round(max(x1, x2)))))
    y_max = max(y + 1, min(height, int(round(max(y1, y2)))))
    return [x, y, x_max - x, y_max - y]


def _parse_raw_yolo_outputs(raw_preds: Any, width: int, height: int) -> list[dict[str, Any]]:
    """Normalize outputs from ultralytics Results, custom callables, or HTTP JSON."""
    out: list[dict[str, Any]] = []
    if raw_preds is None:
        return out

    # Case 1: ultralytics Results sequence
    if isinstance(raw_preds, (list, tuple)) and raw_preds and hasattr(raw_preds[0], "boxes"):
        r0 = raw_preds[0]
        boxes = getattr(r0, "boxes", None)
        names = getattr(r0, "names", None) or {}
        if boxes is not None:
            for b in boxes:
                cls_raw = b.cls[0] if hasattr(b.cls, "__len__") else b.cls
                cls_id = int(cls_raw.item()) if hasattr(cls_raw, "item") else int(cls_raw)
                conf_raw = b.conf[0] if hasattr(b.conf, "__len__") else b.conf
                conf = float(conf_raw.item()) if hasattr(conf_raw, "item") else float(conf_raw)
                xyxy_raw = b.xyxy[0] if hasattr(b.xyxy, "__len__") else b.xyxy
                xyxy = xyxy_raw.tolist() if hasattr(xyxy_raw, "tolist") else list(xyxy_raw)
                raw_cls = str(names.get(cls_id, cls_id) if hasattr(names, "get") else names[cls_id])
                out.append(
                    {
                        "raw_class": raw_cls,
                        "cls": normalize_yolo_class(raw_cls),
                        "conf": conf,
                        "bbox": _xyxy_to_xywh(xyxy, width, height),
                    }
                )
        return out

    # Case 2: list of dicts or YOLO-like detection dicts
    items = raw_preds.get("detections", []) if isinstance(raw_preds, dict) else raw_preds
    if isinstance(items, (list, tuple)):
        for det in items:
            if not isinstance(det, dict):
                continue
            raw_cls = str(det.get("class") or det.get("cls") or det.get("label") or "")
            conf = float(det.get("conf", det.get("confidence", 0.7)))
            if "bbox" in det and len(det["bbox"]) >= 4:
                bx = [int(round(v)) for v in det["bbox"][:4]]
            elif "box" in det and len(det["box"]) >= 4:
                bx = _xyxy_to_xywh(det["box"][:4], width, height)
            elif all(k in det for k in ("x", "y", "w", "h")):
                bx = [int(det["x"]), int(det["y"]), int(det["w"]), int(det["h"])]
            else:
                continue
            out.append(
                {
                    "raw_class": raw_cls,
                    "cls": normalize_yolo_class(raw_cls),
                    "conf": conf,
                    "bbox": bx,
                }
            )
    return out


def run_yolo_detection(
    gray: np.ndarray,
    *,
    yolo_model: Any = None,
    model_path: str | Path | None = None,
    use_remote: bool = False,
    conf: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run YOLO detection using existing app weights/detectors if available.

    Never fails when `ultralytics` or `.pt` weights are absent; accurately reports
    status so rule-based detection handles the drawing offline.
    """
    h, w = gray.shape[:2]
    status: dict[str, Any] = {
        "backend": None,
        "weights_path": None,
        "weights_found": False,
        "ultralytics_available": False,
        "used_fallback_rules": True,
        "raw_count": 0,
        "mapped_count": 0,
        "message": "",
    }

    try:
        from ultralytics import YOLO  # type: ignore
        status["ultralytics_available"] = True
    except ImportError:
        YOLO = None  # type: ignore[assignment]
        status["ultralytics_available"] = False

    # 1. Explicit model / test double passed by caller
    if yolo_model is not None:
        try:
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray
            if hasattr(yolo_model, "predict"):
                raw = yolo_model.predict(bgr, conf=conf, verbose=False)
            elif callable(yolo_model):
                raw = yolo_model(bgr)
            else:
                raw = []
            parsed = _parse_raw_yolo_outputs(raw, w, h)
            status["backend"] = "injected_yolo"
            status["weights_found"] = True
            status["raw_count"] = len(parsed)
            status["mapped_count"] = sum(1 for d in parsed if d["cls"] is not None)
            status["message"] = "Used caller-supplied YOLO model/detector."
            return parsed, status
        except Exception as exc:
            logger.warning("Supplied YOLO model failed (%s); falling back to rules.", exc)
            status["message"] = f"Supplied YOLO failed: {exc}"

    # 2. Local weights search (`drawing_yolo.pt` / `best.pt`)
    weights = discover_yolo_weights(model_path)
    if weights is not None:
        status["weights_found"] = True
        status["weights_path"] = str(weights)
        if YOLO is not None:
            try:
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray
                model = YOLO(str(weights))
                raw = model.predict(bgr, conf=conf, verbose=False)
                parsed = _parse_raw_yolo_outputs(raw, w, h)
                status["backend"] = "local_ultralytics"
                status["raw_count"] = len(parsed)
                status["mapped_count"] = sum(1 for d in parsed if d["cls"] is not None)
                status["message"] = f"Loaded YOLO weights from {weights.name}."
                return parsed, status
            except Exception as exc:
                logger.warning("Local YOLO prediction error (%s); falling back.", exc)
                status["message"] = f"Local YOLO failed: {exc}"
        else:
            status["message"] = (
                f"YOLO weights found at {weights}, but ultralytics is not installed; "
                "using rule-based fallback."
            )
            logger.warning(status["message"])

    # 3. Existing app detectors registered in recognition.DETECTORS
    try:
        from app.modules.drawing_to_3d import recognition as legacy_rec  # type: ignore

        detectors: list[Callable[..., Any]] = list(getattr(legacy_rec, "DETECTORS", []) or [])
        if detectors:
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray
            all_raw: list[dict[str, Any]] = []
            for fn in detectors:
                res = fn(bgr)
                all_raw.extend(_parse_raw_yolo_outputs(res, w, h))
            status["backend"] = "recognition_DETECTORS"
            status["weights_found"] = True
            status["raw_count"] = len(all_raw)
            status["mapped_count"] = sum(1 for d in all_raw if d["cls"] is not None)
            status["message"] = f"Ran {len(detectors)} detector(s) from recognition.DETECTORS."
            return all_raw, status
    except Exception as exc:
        logger.debug("Existing recognition.DETECTORS skipped: %s", exc)

    # 4. Optional remote HuggingFace Space YOLO client (never used unless explicitly enabled)
    if use_remote:
        try:
            from app.modules.drawing_to_3d.yolo_client import default_client  # type: ignore

            if default_client.is_configured():
                res = default_client.detect(gray, conf=conf)
                parsed = _parse_raw_yolo_outputs(res, w, h)
                status["backend"] = "remote_yolo_client"
                status["weights_found"] = True
                status["raw_count"] = len(parsed)
                status["mapped_count"] = sum(1 for d in parsed if d["cls"] is not None)
                status["message"] = "Used remote YOLO inference service."
                return parsed, status
        except Exception as exc:
            logger.warning("Remote YOLO client unavailable (%s); falling back.", exc)

    if not status["message"]:
        status["message"] = "No YOLO weights or runtime detector available; using Stage 1/2 rule-based + OpenCV detection."
    logger.info(status["message"])
    return [], status


def _detect_circle_and_box_contours(
    gray: np.ndarray,
    excluded_boxes: Sequence[Sequence[float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Find candidate balloon circles and datum square boxes via OpenCV contours."""
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    binary_adap = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    _, binary_ink = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
    cnts_a, _ = cv2.findContours(binary_adap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts_b, hier_b = cv2.findContours(binary_ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cnts = list(cnts_a) + list(cnts_b)

    min_r = max(7.0, min_dim * 0.0055)
    max_r = max(36.0, min_dim * 0.045)
    min_box = max(12.0, min_dim * 0.009)
    max_box = max(75.0, min_dim * 0.065)

    circles: list[dict[str, Any]] = []
    boxes: list[dict[str, Any]] = []

    # Leader-touched circular balloons: when a leader line touches the outside of a circular balloon,
    # its outer contour merges with the leader, but the interior closed circle hole (RETR_CCOMP child)
    # remains a crisp circle! Harvest intact circular child holes directly.
    if hier_b is not None:
        h_arr_b = hier_b[0]
        for idx_c, c_h in enumerate(cnts_b):
            if int(h_arr_b[idx_c][3]) == -1:
                continue  # only interior holes
            area_h = cv2.contourArea(c_h)
            if area_h < 60:
                continue
            xh, yh, bwh, bhh = cv2.boundingRect(c_h)
            if any(_bbox_contains_center(ex, [xh, yh, bwh, bhh]) for ex in excluded_boxes):
                continue
            peri_h = cv2.arcLength(c_h, True)
            if peri_h <= 0:
                continue
            circ_h = 4.0 * math.pi * area_h / (peri_h * peri_h)
            if 0.74 <= (bwh / max(1, bhh)) <= 1.35 and circ_h >= 0.72:
                (cxh, cyh), rh = cv2.minEnclosingCircle(c_h)
                if min_r <= rh <= max_r and (area_h / (math.pi * rh * rh)) >= 0.68:
                    r_pad = rh + 2.5
                    circles.append(
                        {
                            "cx": float(cxh),
                            "cy": float(cyh),
                            "r": float(r_pad),
                            "bbox": [int(cxh - r_pad), int(cyh - r_pad), int(2 * r_pad), int(2 * r_pad)],
                        }
                    )

    for c in cnts:
        area = cv2.contourArea(c)
        if area < 45:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if any(_bbox_contains_center(ex, [x, y, bw, bh]) for ex in excluded_boxes):
            continue

        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        circularity = 4.0 * math.pi * area / (peri * peri)

        # Balloon candidate: round/oval/hexagonal/octagonal closed ring (never match 4-corner square datum boxes like [B])
        rect_extent = area / float(max(bw * bh, 1))
        is_square_poly = len(approx) == 4 and rect_extent >= 0.72 and 0.72 <= (bw / max(1, bh)) <= 1.38
        if not is_square_poly and 0.58 <= (bw / max(1, bh)) <= 1.72 and circularity >= 0.62:
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if min_r <= r <= max_r and (area / (math.pi * r * r)) >= 0.58:
                circles.append(
                    {
                        "cx": float(cx),
                        "cy": float(cy),
                        "r": float(r),
                        "bbox": [int(cx - r), int(cy - r), int(2 * r), int(2 * r)],
                    }
                )
                continue

        # Datum square/near-square box candidate (allow 4..6 vertices when attached stem meets box corner)
        if min_box <= bw <= max_box and min_box <= bh <= max_box:
            aspect = bw / max(1.0, float(bh))
            if len(approx) in (4, 5, 6) and 0.68 <= aspect <= 1.48 and rect_extent >= 0.60:
                boxes.append({"bbox": [x, y, bw, bh], "kind": "square"})
            elif len(approx) == 3 and 0.6 <= aspect <= 1.7 and rect_extent >= 0.35:
                boxes.append({"bbox": [x, y, bw, bh], "kind": "triangle"})

    # Solid filled circular balloons (e.g. blue/red/green filled circles with white numbers inside):
    # close small digit holes, then open with an ellipse kernel to detach thin 1-3 px leader lines.
    _, bin_dark_fill = cv2.threshold(gray, 165, 255, cv2.THRESH_BINARY_INV)
    k_dclose = max(5, min(11, int(round(min_dim * 0.0055)) | 1))
    k_dopen = max(7, min(13, int(round(min_dim * 0.007)) | 1))
    dark_closed = cv2.morphologyEx(bin_dark_fill, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dclose, k_dclose)))
    dark_opened = cv2.morphologyEx(dark_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dopen, k_dopen)))
    cnts_fill, _ = cv2.findContours(dark_opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cf in cnts_fill:
        af = cv2.contourArea(cf)
        if af < 110 or af > 3600:
            continue
        xf, yf, bwf, bhf = cv2.boundingRect(cf)
        if any(_bbox_contains_center(ex, [xf, yf, bwf, bhf]) for ex in excluded_boxes):
            continue
        pf = cv2.arcLength(cf, True)
        if pf <= 0:
            continue
        circ_f = 4.0 * math.pi * af / (pf * pf)
        aspect_f = bwf / max(1.0, float(bhf))
        if 0.72 <= aspect_f <= 1.38 and circ_f >= 0.70:
            (cxf, cyf), rf = cv2.minEnclosingCircle(cf)
            if min_r <= rf <= max_r and (af / (math.pi * rf * rf)) >= 0.65:
                # Require white interior digit contrast inside a truly dark circular disk (exclude white-background rings)
                ix0, iy0 = max(0, xf + 2), max(0, yf + 2)
                ix1, iy1 = min(w, xf + bwf - 2), min(h, yf + bhf - 2)
                sub_f = gray[iy0:iy1, ix0:ix1]
                if sub_f.size >= 16:
                    sh_f, sw_f = sub_f.shape[:2]
                    yy, xx = np.ogrid[:sh_f, :sw_f]
                    dist_norm = np.sqrt(((xx - sw_f / 2.0) / max(1.0, sw_f / 2.0)) ** 2 + ((yy - sh_f / 2.0) / max(1.0, sh_f / 2.0)) ** 2)
                    disk_px = sub_f[dist_norm <= 0.85]
                    if disk_px.size >= 12 and float(np.median(disk_px)) < 155.0 and float(np.mean(disk_px < 170)) >= 0.45 and int(np.percentile(disk_px, 95)) >= 195:
                        r_pad_f = rf + 1.0
                        circles.append(
                            {
                                "cx": float(cxf),
                                "cy": float(cyf),
                                "r": float(r_pad_f),
                                "bbox": [int(cxf - r_pad_f), int(cyf - r_pad_f), int(2 * r_pad_f), int(2 * r_pad_f)],
                                "filled": True,
                            }
                        )

    # Deduplicate nested circles (prefer solid filled balloons over slightly larger hollow contours)
    circles.sort(key=lambda c: (0 if c.get("filled") else 1, -c["r"]))
    uniq_circles: list[dict[str, Any]] = []
    for c in circles:
        if any(
            math.hypot(c["cx"] - u["cx"], c["cy"] - u["cy"]) < max(6.0, 0.6 * u["r"])
            for u in uniq_circles
        ):
            continue
        uniq_circles.append(c)

    # Deduplicate nested boxes
    boxes.sort(key=lambda b: -(b["bbox"][2] * b["bbox"][3]))
    uniq_boxes: list[dict[str, Any]] = []
    for b in boxes:
        if any(_bbox_iou_xywh(b["bbox"], u["bbox"]) > 0.45 for u in uniq_boxes):
            continue
        uniq_boxes.append(b)

    return uniq_circles, uniq_boxes


def _detect_pill_and_fcf_contours(
    gray: np.ndarray,
    excluded_for_pills: Sequence[Sequence[float]],
    excluded_for_shapes: Sequence[Sequence[float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect elongated rounded stadium pill balloons and partitioned GD&T FCF frame boxes."""
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    binary_adap = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    _, binary_ink = cv2.threshold(gray, 222, 255, cv2.THRESH_BINARY_INV)
    cnts_a, _ = cv2.findContours(binary_adap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts_b, _ = cv2.findContours(binary_ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Morphological H+V grid to isolate rectangular FCF frames even when a pill or leader touches their exterior
    h_fcf_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(32, int(min_dim * 0.018)), 1))
    v_fcf_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(14, int(min_dim * 0.008))))
    fcf_grid = cv2.bitwise_or(
        cv2.morphologyEx(binary_ink, cv2.MORPH_OPEN, h_fcf_k),
        cv2.morphologyEx(binary_ink, cv2.MORPH_OPEN, v_fcf_k),
    )
    cnts_fcf_grid, _ = cv2.findContours(fcf_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_pill_h = max(12.0, min_dim * 0.0055)
    max_pill_h = min(96.0, max(64.0, min_dim * 0.036))
    min_fcf_w = max(48.0, min_dim * 0.024)
    # A0/large vector drawings render GD&T FCF frames at ~20-22px when scaled to ~2550px height
    min_fcf_h = max(14.0, min_dim * 0.0065)
    max_fcf_h = max(95.0, min_dim * 0.055)

    pills: list[dict[str, Any]] = []
    fcf_raw: list[list[int]] = []
    fcf_cells: list[tuple[int, int, int, int]] = []

    for c in list(cnts_fcf_grid):
        x, y, bw, bh = cv2.boundingRect(c)
        if not (bw >= min_fcf_w and min_fcf_h <= bh <= max_fcf_h and 1.85 <= (bw / float(max(1, bh))) <= 14.0):
            continue
        if any(_bbox_contains_center(ex, [x, y, bw, bh]) for ex in excluded_for_shapes):
            continue
        pad_y = max(2, int(round(0.08 * bh)))
        inner_fcf = gray[y + pad_y : y + bh - pad_y, x : x + bw]
        top_rail = float(np.mean(np.min(gray[max(0, y) : min(h, y + 4), x : x + bw], axis=0) < 220)) if bh >= 8 else 0.0
        bot_rail = float(np.mean(np.min(gray[max(0, y + bh - 4) : min(h, y + bh), x : x + bw], axis=0) < 220)) if bh >= 8 else 0.0
        if inner_fcf.size > 0 and inner_fcf.shape[0] >= 6 and top_rail >= 0.58 and bot_rail >= 0.58:
            ink_col = np.mean(inner_fcf < 220, axis=0)
            div_cols = [col for col in range(int(0.14 * bw), int(0.88 * bw)) if ink_col[col] >= 0.72]
            divs_g: list[int] = []
            for col in div_cols:
                if not divs_g or col - divs_g[-1] > 4:
                    divs_g.append(col)
            if 1 <= len(divs_g) <= 4:
                fcf_raw.append([int(x), int(y), int(bw), int(bh)])

    # Parallel H-rail pair scan across binary_ink so leader-touched or stacked FCFs (e.g. two-tier frames) are never missed
    max_fcf_w = min(620.0, max(240.0, w * 0.24))
    h_fcf_raw = cv2.morphologyEx(binary_ink, cv2.MORPH_OPEN, h_fcf_k)
    rh_cnts, _ = cv2.findContours(h_fcf_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_segments: list[tuple[int, int, int]] = []
    for rc in rh_cnts:
        rx, ry, rbw, rbh = cv2.boundingRect(rc)
        if min_fcf_w <= rbw <= max_fcf_w and rbh <= 6:
            h_segments.append((rx, rx + rbw, ry + rbh // 2))
    h_segments.sort(key=lambda s: (s[2], s[0]))
    for idx_r in range(len(h_segments)):
        ax0, ax1, ay = h_segments[idx_r]
        for idx_r2 in range(idx_r + 1, len(h_segments)):
            bx0, bx1, by2 = h_segments[idx_r2]
            dy = by2 - ay
            if dy < min_fcf_h:
                continue
            if dy > max_fcf_h:
                break
            if abs(ax0 - bx0) <= 12 and (abs(ax1 - bx1) <= 12 or abs(bx1 - ax1) >= 12):
                cand_w = min(ax1, bx1) - min(ax0, bx0) if abs(bx1 - ax1) > 12 else (max(ax1, bx1) - min(ax0, bx0))
                cand_b = [min(ax0, bx0), ay - 1, cand_w, dy + 2]
                # When top & bottom rails differ in width (stacked multi-tier FCF sharing an internal divider),
                # verify a crisp vertical closing border connects `ay` down to `by2` at the narrower end.
                if abs(ax1 - bx1) > 12:
                    rx_edge = min(ax1, bx1)
                    if cand_w < min_fcf_w or rx_edge <= cand_b[0] + int(0.35 * cand_w):
                        continue
                    v_band = binary_ink[max(0, ay) : min(h, by2 + 1), max(0, rx_edge - 3) : min(w, rx_edge + 4)]
                    if v_band.size == 0 or float(np.mean(np.max(v_band, axis=1) > 0)) < 0.72:
                        continue
                if (
                    cand_b[2] <= max_fcf_w
                    and 1.85 <= (cand_b[2] / float(max(1, cand_b[3]))) <= 12.0
                    and not any(_bbox_contains_center(ex, cand_b) for ex in excluded_for_shapes)
                ):
                    if not any(_bbox_iou_xywh(cand_b, fr) > 0.65 for fr in fcf_raw):
                        fcf_raw.append(cand_b)
                    break

    for c in list(cnts_a) + list(cnts_b):
        x, y, bw, bh = cv2.boundingRect(c)
        if bh <= 0 or bw <= 0:
            continue
        area = cv2.contourArea(c)
        aspect = bw / float(bh)
        extent = area / float(bw * bh)
        peri = cv2.arcLength(c, True)
        circ = (4.0 * math.pi * area / (peri * peri)) if peri > 0 else 0.0
        hull_pill_ok = False
        if area < 120 or extent < 0.60 or circ < 0.38:
            if min_pill_h <= bh <= max_pill_h and 40 <= bw <= 260 and 1.45 <= aspect <= 5.2:
                hull = cv2.convexHull(c)
                h_area = cv2.contourArea(hull)
                h_peri = cv2.arcLength(hull, True)
                if h_area >= 120 and h_peri > 0:
                    h_ext = h_area / float(bw * bh)
                    h_circ = 4.0 * math.pi * h_area / (h_peri * h_peri)
                    if h_ext >= 0.78 and 0.42 <= h_circ <= 0.89:
                        hull_pill_ok = True
            if not hull_pill_ok and area < 120:
                continue
        elif peri <= 0:
            continue
        approx = cv2.approxPolyDP(c, 0.03 * max(1.0, peri), True)

        # Collect crisp 4-corner rectangular inner FCF cells so leader-touched, stacked, or datum-attached
        # GD&T frames whose outer border is broken still reconstruct cleanly (e.g. '↗|0.25|A', '○|0.010').
        if (
            min_fcf_h <= bh <= max_fcf_h
            and max(14.0, 0.55 * min_fcf_h) <= bw <= max(200.0, 5.5 * bh)
            and 0.55 <= aspect <= 5.5
            and extent >= 0.86
            and len(approx) == 4
            and not any(_bbox_contains_center(ex, [x, y, bw, bh]) for ex in excluded_for_shapes)
        ):
            fcf_cells.append((int(x), int(y), int(bw), int(bh)))

        # Wide partitioned GD&T Feature Control Frame rectangle candidate (check BEFORE pills so 3:1 rects aren't swallowed!)
        is_fcf_cand = False
        if (
            bw >= min_fcf_w
            and min_fcf_h <= bh <= max_fcf_h
            and 1.85 <= aspect <= 14.0
            and extent >= 0.84
            and len(approx) in (4, 5, 6)
            and not any(_bbox_contains_center(ex, [x, y, bw, bh]) for ex in excluded_for_shapes)
        ):
            pad_y = max(2, int(round(0.08 * bh)))
            inner_fcf = gray[y + pad_y : y + bh - pad_y, x : x + bw]
            has_corner_ink = int(np.min(gray[y : y + 4, x : x + 5])) < 218 or len(approx) == 4
            if inner_fcf.size > 0 and inner_fcf.shape[0] >= 6 and has_corner_ink:
                ink_col = np.mean(inner_fcf < 208, axis=0)
                div_cols = [col for col in range(int(0.14 * bw), int(0.88 * bw)) if ink_col[col] >= 0.74]
                divs: list[int] = []
                for col in div_cols:
                    if not divs or col - divs[-1] > 4:
                        divs.append(col)
                if 1 <= len(divs) <= 4:
                    fcf_raw.append([int(x), int(y), int(bw), int(bh)])
                    is_fcf_cand = True

        # Stadium / pill capsule candidate (always evaluate even if is_fcf_cand was True so pills are never suppressed)
        if 1.15 <= aspect <= 5.2 and min_pill_h <= bh <= max_pill_h and ((extent >= 0.60 and 0.38 <= circ <= 0.89) or hull_pill_ok):
            if not any(_bbox_contains_center(ex, [x, y, bw, bh]) for ex in excluded_for_pills):
                px_out, py_out, pw_out, ph_out = int(x), int(y), int(bw), int(bh)
                pill_style = "hollow"
                # Check if this contour is the inner white window of a black-endcap stadium pill
                cap_w = max(8, int(round(0.45 * bh)))
                if px_out >= cap_w and px_out + pw_out + cap_w < w and 1.15 <= aspect <= 2.45:
                    l_cap = gray[py_out + int(0.2 * ph_out) : py_out + int(0.8 * ph_out), px_out - cap_w : px_out]
                    r_cap = gray[py_out + int(0.2 * ph_out) : py_out + int(0.8 * ph_out), px_out + pw_out : px_out + pw_out + cap_w]
                    if l_cap.size > 0 and r_cap.size > 0 and float(np.mean(l_cap < 150)) >= 0.38 and float(np.mean(r_cap < 150)) >= 0.38:
                        px_out = max(0, px_out - cap_w)
                        pw_out = min(w - px_out, pw_out + 2 * cap_w)
                        pill_style = "filled_endcaps"
                if pill_style == "hollow":
                    l_in = gray[py_out + int(0.2 * ph_out) : py_out + int(0.8 * ph_out), px_out + 2 : px_out + max(4, int(0.16 * pw_out))]
                    r_in = gray[py_out + int(0.2 * ph_out) : py_out + int(0.8 * ph_out), px_out + int(0.84 * pw_out) : px_out + pw_out - 2]
                    m_in = gray[py_out + int(0.2 * ph_out) : py_out + int(0.8 * ph_out), px_out + int(0.28 * pw_out) : px_out + int(0.72 * pw_out)]
                    if m_in.size > 0 and float(np.mean(m_in)) < 130.0:
                        pill_style = "filled"
                    elif l_in.size > 0 and r_in.size > 0 and float(np.mean(l_in < 150)) >= 0.45 and float(np.mean(r_in < 150)) >= 0.45:
                        pill_style = "filled_endcaps"
                if (pw_out / float(max(1, ph_out))) < 1.65:
                    continue
                pills.append({
                    "cx": float(px_out + pw_out / 2.0),
                    "cy": float(py_out + ph_out / 2.0),
                    "rx": float(pw_out / 2.0),
                    "ry": float(ph_out / 2.0),
                    "r": float(max(pw_out, ph_out) / 2.0),
                    "bbox": [px_out, py_out, pw_out, ph_out],
                    "style": pill_style,
                })
                continue

    # Reconstruct GD&T FCF frames by merging horizontally adjacent crisp rectangular inner cells
    if len(fcf_cells) >= 2:
        dedup_cells: list[tuple[int, int, int, int]] = []
        for cell in sorted(fcf_cells, key=lambda b: (b[1], b[0], -(b[2] * b[3]))):
            if any(_bbox_iou_xywh(cell, prev) > 0.65 for prev in dedup_cells):
                continue
            dedup_cells.append(cell)
        used_cell: set[int] = set()
        dedup_cells.sort(key=lambda b: (b[0], b[1]))
        for ci, c0 in enumerate(dedup_cells):
            if ci in used_cell:
                continue
            chain = [c0]
            used_cell.add(ci)
            cy0, ch0 = c0[1], c0[3]
            cx_end = c0[0] + c0[2]
            while True:
                best_j: Optional[int] = None
                best_gap = 6
                for cj, c_next in enumerate(dedup_cells):
                    if cj in used_cell:
                        continue
                    gap_c = c_next[0] - cx_end
                    if -4 <= gap_c <= 5 and abs(c_next[1] - cy0) <= 4 and abs(c_next[3] - ch0) <= 4:
                        if gap_c < best_gap:
                            best_gap = gap_c
                            best_j = cj
                if best_j is None:
                    break
                cn = dedup_cells[best_j]
                chain.append(cn)
                used_cell.add(best_j)
                cx_end = max(cx_end, cn[0] + cn[2])
            if len(chain) >= 2:
                fx0 = min(cb[0] for cb in chain)
                fy0 = min(cb[1] for cb in chain)
                fx1 = max(cb[0] + cb[2] for cb in chain)
                fy1 = max(cb[1] + cb[3] for cb in chain)
                fw, fh = fx1 - fx0, fy1 - fy0
                # Extend rightward by one trailing datum cell if its box shares top/bottom rails (e.g. '↗|0.25|A')
                ext_max = min(w, fx1 + max(int(round(1.35 * fh)), 26))
                if ext_max > fx1 + 8:
                    top_r = gray[max(0, fy0) : min(h, fy0 + 4), fx1 : ext_max]
                    bot_r = gray[max(0, fy1 - 4) : min(h, fy1), fx1 : ext_max]
                    if top_r.size > 0 and bot_r.size > 0:
                        both_rail = (np.min(top_r, axis=0) < 220) & (np.min(bot_r, axis=0) < 220)
                        rail_len = 0
                        for val_br in both_rail:
                            if val_br:
                                rail_len += 1
                            else:
                                break
                        if rail_len >= max(12, int(round(0.55 * fh))):
                            fx1_ext = fx1 + rail_len
                            v_end = gray[fy0 : fy1, max(0, fx1_ext - 3) : min(w, fx1_ext + 2)]
                            if v_end.size > 0 and float(np.mean(np.min(v_end, axis=1) < 220)) >= 0.72:
                                fx1 = fx1_ext
                                fw = fx1 - fx0
                cand_f = [int(fx0), int(fy0), int(fw), int(fh)]
                if (
                    fw >= min_fcf_w
                    and 1.85 <= (fw / float(max(1, fh))) <= 14.0
                    and not any(_bbox_contains_center(ex, cand_f) for ex in excluded_for_shapes)
                    and not any(_bbox_iou_xywh(cand_f, fr) > 0.55 for fr in fcf_raw)
                ):
                    # Verify cells actually contain text/symbol ink (reject empty table rows)
                    in_f = gray[max(0, fy0 + 3) : min(h, fy1 - 3), max(0, fx0 + 3) : min(w, fx1 - 3)]
                    if in_f.size > 0 and 0.03 <= float(np.mean(in_f < 190)) <= 0.45:
                        fcf_raw.append(cand_f)

    # Deduplicate overlapping outer/inner pill contours (prefer larger outer capsule) and reject ruled table cells
    max_pill_w = max(260.0, 0.068 * max(h, w))

    def _is_true_stadium_pill(p_cand: dict[str, Any]) -> bool:
        px_p, py_p, pw_p, ph_p = [int(v) for v in p_cand["bbox"][:4]]
        if ph_p < min_pill_h or ph_p > max_pill_h or pw_p < 20 or pw_p > max_pill_w:
            return False
        # Reject ruled table grid cells where vertical walls at px_p or px_p+pw_p continue both above and below the cell
        if py_p >= 6 and py_p + ph_p + 6 < h:
            v_above_l = float(np.min(gray[py_p - 6 : py_p - 1, max(0, px_p - 1) : min(w, px_p + 3)])) < 185
            v_below_l = float(np.min(gray[py_p + ph_p + 1 : py_p + ph_p + 6, max(0, px_p - 1) : min(w, px_p + 3)])) < 185
            v_above_r = float(np.min(gray[py_p - 6 : py_p - 1, max(0, px_p + pw_p - 3) : min(w, px_p + pw_p + 1)])) < 185
            v_below_r = float(np.min(gray[py_p + ph_p + 1 : py_p + ph_p + 6, max(0, px_p + pw_p - 3) : min(w, px_p + pw_p + 1)])) < 185
            if (v_above_l and v_below_l) or (v_above_r and v_below_r):
                return False
        # Require continuous top and bottom middle-52% capsule rails (rejects touching digit clusters like "000")
        mx0 = px_p + int(0.24 * pw_p)
        mx1 = px_p + int(0.76 * pw_p)
        band_h = max(2, min(4, int(round(0.16 * ph_p))))
        top_rail = gray[max(0, py_p - 1) : min(h, py_p + band_h + 1), mx0:mx1]
        bot_rail = gray[max(0, py_p + ph_p - band_h - 1) : min(h, py_p + ph_p + 1), mx0:mx1]
        if top_rail.size == 0 or bot_rail.size == 0:
            return False
        tc = float(np.mean(np.min(top_rail, axis=0) < 228))
        bc = float(np.mean(np.min(bot_rail, axis=0) < 228))
        if tc < 0.72 or bc < 0.72:
            return False

        p_style = str(p_cand.get("style") or "hollow")
        if p_style != "filled":
            # Hollow & endcap pills have a white clearance margin inside their top and bottom rails
            gap_h = max(2, min(4, int(round(0.18 * ph_p))))
            top_gap_crop = gray[min(h, py_p + band_h) : min(h, py_p + band_h + gap_h), mx0:mx1]
            bot_gap_crop = gray[max(0, py_p + ph_p - band_h - gap_h) : max(0, py_p + ph_p - band_h), mx0:mx1]
            top_gap = float(np.mean(top_gap_crop < 175)) if top_gap_crop.size > 0 else 1.0
            bot_gap = float(np.mean(bot_gap_crop < 175)) if bot_gap_crop.size > 0 else 1.0
            if min(top_gap, bot_gap) > 0.36 or max(top_gap, bot_gap) > 0.48:
                return False

        if p_style == "filled_endcaps":
            cap_span = max(5, min(int(round(0.22 * pw_p)), int(round(0.45 * ph_p))))
            ly0, ly1 = py_p + int(0.22 * ph_p), py_p + int(0.50 * ph_p)
            uy0, uy1 = py_p + int(0.50 * ph_p), py_p + int(0.78 * ph_p)
            lx0 = px_p + 2
            rx1 = px_p + pw_p - 2
            for cx0, cx1 in ((lx0, min(w, lx0 + cap_span)), (max(0, rx1 - cap_span), rx1)):
                c_up = gray[ly0:ly1, cx0:cx1]
                c_lo = gray[uy0:uy1, cx0:cx1]
                if c_up.size == 0 or c_lo.size == 0:
                    return False
                if float(np.mean(c_up < 160)) < 0.50 or float(np.mean(c_lo < 160)) < 0.50:
                    return False
            return True

        # Reject sharp rectangular GD&T compartment cells sharing continuous horizontal rails left or right with neighbor cells
        ext_span = max(12, int(round(0.55 * ph_p)))
        if px_p >= ext_span:
            tl_ext = gray[py_p : min(h, py_p + band_h), px_p - ext_span : px_p]
            bl_ext = gray[max(0, py_p + ph_p - band_h) : min(h, py_p + ph_p), px_p - ext_span : px_p]
            if (
                tl_ext.size > 0 and bl_ext.size > 0
                and float(np.mean(np.min(tl_ext, axis=0) < 220)) >= 0.75
                and float(np.mean(np.min(bl_ext, axis=0) < 220)) >= 0.75
            ):
                return False
        if px_p + pw_p + ext_span <= w:
            tr_ext = gray[py_p : min(h, py_p + band_h), px_p + pw_p : px_p + pw_p + ext_span]
            br_ext = gray[max(0, py_p + ph_p - band_h) : min(h, py_p + ph_p), px_p + pw_p : px_p + pw_p + ext_span]
            if (
                tr_ext.size > 0 and br_ext.size > 0
                and float(np.mean(np.min(tr_ext, axis=0) < 220)) >= 0.75
                and float(np.mean(np.min(br_ext, axis=0) < 220)) >= 0.75
            ):
                return False

        c_sz = max(2, int(round(0.11 * ph_p)))
        corners = [
            gray[py_p : min(h, py_p + c_sz), px_p : min(w, px_p + c_sz)],
            gray[py_p : min(h, py_p + c_sz), max(0, px_p + pw_p - c_sz) : min(w, px_p + pw_p)],
            gray[max(0, py_p + ph_p - c_sz) : min(h, py_p + ph_p), px_p : min(w, px_p + c_sz)],
            gray[max(0, py_p + ph_p - c_sz) : min(h, py_p + ph_p), max(0, px_p + pw_p - c_sz) : min(w, px_p + pw_p)],
        ]
        white_corners = sum(1 for cp in corners if cp.size > 0 and float(np.mean(cp < 216)) <= 0.15)
        if white_corners >= 2:
            return True
        return p_style == "filled"

    pills.sort(key=lambda p: -(p["bbox"][2] * p["bbox"][3]))
    uniq_pills: list[dict[str, Any]] = []
    for p in pills:
        if not _is_true_stadium_pill(p):
            continue
        if any(
            _bbox_iou_xywh(p["bbox"], u["bbox"]) > 0.30
            or (abs(p["cx"] - u["cx"]) <= 0.55 * u["bbox"][2] and abs(p["cy"] - u["cy"]) <= 0.60 * u["bbox"][3])
            for u in uniq_pills
        ):
            continue
        uniq_pills.append(p)

    # Recover vertically stacked touching pill balloons (e.g. note lists 30/31/32/33 sharing a 1px seam rail)
    if len(uniq_pills) >= 2:
        col_groups: list[list[dict[str, Any]]] = []
        for p in sorted(uniq_pills, key=lambda x: (x["cx"], x["cy"])):
            pw_p, ph_p = p["bbox"][2], p["bbox"][3]
            placed = False
            for grp in col_groups:
                ref = grp[0]
                if (
                    abs(p["cx"] - ref["cx"]) <= max(6.0, 0.14 * max(pw_p, ref["bbox"][2]))
                    and abs(pw_p - ref["bbox"][2]) <= max(6.0, 0.15 * ref["bbox"][2])
                    and abs(ph_p - ref["bbox"][3]) <= max(5.0, 0.25 * ref["bbox"][3])
                ):
                    grp.append(p)
                    placed = True
                    break
            if not placed:
                col_groups.append([p])

        added_stacked: list[dict[str, Any]] = []
        for grp in col_groups:
            if len(grp) < 2:
                continue
            grp.sort(key=lambda x: x["bbox"][1])
            med_x = int(round(float(np.median([g["bbox"][0] for g in grp]))))
            med_w = int(round(float(np.median([g["bbox"][2] for g in grp]))))
            med_h = float(np.median([g["bbox"][3] for g in grp]))
            if med_h < min_pill_h or med_w < 20:
                continue
            for gi in range(len(grp) - 1):
                cur_g = grp[gi]["bbox"]
                nxt_g = grp[gi + 1]["bbox"]
                span_y = float(nxt_g[1] - cur_g[1])
                gap_y = float(nxt_g[1] - (cur_g[1] + cur_g[3]))
                if gap_y < 0.72 * med_h or span_y > 7.5 * med_h:
                    continue
                k_steps = int(round(span_y / med_h))
                if k_steps < 2:
                    continue
                step_h = span_y / float(k_steps)
                if not (0.76 * med_h <= step_h <= 1.24 * med_h):
                    continue
                for sk in range(1, k_steps):
                    sy_est = int(round(cur_g[1] + sk * step_h))
                    sh_est = max(int(round(med_h)), int(round(step_h)))
                    if sy_est < 0 or sy_est + sh_est >= h:
                        continue
                    mx0 = med_x + int(0.24 * med_w)
                    mx1 = med_x + int(0.76 * med_w)
                    # Snap top/bottom rails within +-2px to the darkest horizontal seam line
                    sy_top = sy_est
                    best_t_score = -1.0
                    for dy_s in range(-2, 3):
                        ry_s = sy_est + dy_s
                        if 0 <= ry_s < h:
                            sc_r = float(np.mean(gray[ry_s, mx0:mx1] < 220))
                            if sc_r > best_t_score:
                                best_t_score = sc_r
                                sy_top = ry_s
                    sy_bot = min(h - 1, sy_top + sh_est)
                    best_b_score = -1.0
                    for dy_s in range(-2, 3):
                        ry_s = sy_top + sh_est + dy_s
                        if sy_top + int(min_pill_h) <= ry_s < h:
                            sc_r = float(np.mean(gray[ry_s, mx0:mx1] < 220))
                            if sc_r > best_b_score:
                                best_b_score = sc_r
                                sy_bot = ry_s
                    cand_h = sy_bot - sy_top + 1
                    if cand_h < min_pill_h or cand_h > max_pill_h:
                        continue
                    cand_b = [med_x, sy_top, med_w, cand_h]
                    if any(_bbox_contains_center(ex, cand_b) for ex in excluded_for_pills):
                        continue
                    if any(_bbox_iou_xywh(cand_b, u["bbox"]) > 0.30 for u in uniq_pills + added_stacked):
                        continue
                    if best_t_score < 0.72 or best_b_score < 0.72:
                        continue
                    # Determine style and verify interior digit ink exists
                    l_in = gray[sy_top + int(0.2 * cand_h) : sy_top + int(0.8 * cand_h), med_x + 2 : med_x + max(4, int(0.16 * med_w))]
                    r_in = gray[sy_top + int(0.2 * cand_h) : sy_top + int(0.8 * cand_h), med_x + int(0.84 * med_w) : med_x + med_w - 2]
                    m_in = gray[sy_top + int(0.22 * cand_h) : sy_top + int(0.78 * cand_h), med_x + int(0.28 * med_w) : med_x + int(0.72 * med_w)]
                    if m_in.size == 0 or float(np.mean(m_in < 190)) < 0.04:
                        continue
                    st_c = "hollow"
                    if float(np.mean(m_in)) < 130.0:
                        st_c = "filled"
                    elif l_in.size > 0 and r_in.size > 0 and float(np.mean(l_in < 150)) >= 0.45 and float(np.mean(r_in < 150)) >= 0.45:
                        st_c = "filled_endcaps"
                    # Require white clearance margin inside top/bottom rails for hollow/endcap pills
                    if st_c != "filled":
                        gap_h = max(2, min(4, int(round(0.18 * cand_h))))
                        tg = gray[min(h, sy_top + 2) : min(h, sy_top + 2 + gap_h), mx0:mx1]
                        bg = gray[max(0, sy_bot - 1 - gap_h) : max(0, sy_bot - 1), mx0:mx1]
                        if tg.size == 0 or bg.size == 0:
                            continue
                        if float(np.mean(tg < 175)) > 0.36 or float(np.mean(bg < 175)) > 0.36:
                            continue
                    added_stacked.append({
                        "cx": float(med_x + med_w / 2.0),
                        "cy": float(sy_top + cand_h / 2.0),
                        "rx": float(med_w / 2.0),
                        "ry": float(cand_h / 2.0),
                        "r": float(max(med_w, cand_h) / 2.0),
                        "bbox": cand_b,
                        "style": st_c,
                    })
        uniq_pills.extend(added_stacked)

    def _is_pill_or_obround_contour(bx: int, by: int, bw: int, bh: int) -> bool:
        """Return True if candidate box is a filled, filled_endcaps, or obround pill capsule rather than a sharp FCF."""
        fb_cand = [bx, by, bw, bh]
        for up in uniq_pills:
            up_style = str(up.get("style") or "hollow")
            if (
                _bbox_iou_xywh(fb_cand, up["bbox"]) > 0.25
                or _bbox_contains_center(up["bbox"], fb_cand, pad=2.0)
                or _bbox_contains_center(fb_cand, up["bbox"], pad=2.0)
            ):
                if up_style in ("filled_endcaps", "filled"):
                    return True
                # Also reject narrow FCFs that are actually an inner slice of a hollow rounded stadium pill
                up_x, up_y, up_w, up_h = [int(v) for v in up["bbox"][:4]]
                if up_w <= 155 and bw <= up_w - 6 and up_h > 8:
                    return True
                if bw <= 145 and up_h > 8 and up_w >= 0.72 * bw and up_h >= 0.72 * bh:
                    c_sz_f = max(2, int(round(0.12 * up_h)))
                    fc_corners = [
                        gray[up_y : min(h, up_y + c_sz_f), up_x : min(w, up_x + c_sz_f)],
                        gray[up_y : min(h, up_y + c_sz_f), max(0, up_x + up_w - c_sz_f) : min(w, up_x + up_w)],
                        gray[max(0, up_y + up_h - c_sz_f) : min(h, up_y + up_h), up_x : min(w, up_x + c_sz_f)],
                        gray[max(0, up_y + up_h - c_sz_f) : min(h, up_y + up_h), max(0, up_x + up_w - c_sz_f) : min(w, up_x + up_w)],
                    ]
                    if sum(1 for cp in fc_corners if cp.size > 0 and float(np.mean(cp < 216)) <= 0.15) >= 2:
                        return True
        if bh <= 0 or bw <= 0:
            return False
        y0_m = max(0, by + int(0.20 * bh))
        y1_m = min(h, by + int(0.80 * bh))
        if y1_m > y0_m:
            l_in = gray[y0_m:y1_m, max(0, bx + 2) : min(w, bx + max(4, int(0.18 * bw)))]
            r_in = gray[y0_m:y1_m, max(0, bx + int(0.82 * bw)) : min(w, bx + bw - 2)]
            m_in = gray[y0_m:y1_m, max(0, bx + int(0.28 * bw)) : min(w, bx + int(0.72 * bw))]
            if m_in.size > 0 and float(np.mean(m_in)) < 138.0:
                return True
            if l_in.size > 0 and r_in.size > 0 and float(np.mean(l_in < 155)) >= 0.40 and float(np.mean(r_in < 155)) >= 0.40:
                return True
            cap_w = max(8, int(round(0.45 * bh)))
            if bx >= cap_w and bx + bw + cap_w <= w:
                l_out = gray[y0_m:y1_m, bx - cap_w : bx]
                r_out = gray[y0_m:y1_m, bx + bw : bx + bw + cap_w]
                if l_out.size > 0 and r_out.size > 0 and float(np.mean(l_out < 155)) >= 0.38 and float(np.mean(r_out < 155)) >= 0.38:
                    return True
        return False

    # Split stacked multi-tier FCF boxes (e.g. '↗|0.20|A|B' stacked directly on '⌒|0.10|A')
    # along any solid interior horizontal divider line before deduplication.
    split_fcf_raw: list[list[int]] = []
    for bx_s, by_s, bw_s, bh_s in fcf_raw:
        if bh_s >= max(36, int(round(2.1 * min_fcf_h))):
            y_lo = int(round(0.28 * bh_s))
            y_hi = int(round(0.72 * bh_s))
            mid_band = gray[max(0, by_s + y_lo) : min(h, by_s + y_hi), max(0, bx_s + 2) : min(w, bx_s + bw_s - 2)]
            if mid_band.size > 0 and mid_band.shape[1] >= 20:
                row_ink_m = np.mean(mid_band < 215, axis=1)
                best_ri = int(np.argmax(row_ink_m))
                if float(row_ink_m[best_ri]) >= 0.78:
                    ys_split = by_s + y_lo + best_ri
                    top_h = ys_split - by_s
                    bot_h = (by_s + bh_s) - ys_split
                    if top_h >= min_fcf_h and bot_h >= min_fcf_h:
                        # Also expand a stacked tier slightly rightward if its outer datum rail extends past the shared box
                        for ty_s, th_s in ((by_s, top_h + 1), (ys_split, bot_h)):
                            tx1_s = bx_s + bw_s
                            ext_m = min(w, tx1_s + max(int(round(1.6 * th_s)), 36))
                            if ext_m > tx1_s + 8:
                                tr_m = gray[max(0, ty_s) : min(h, ty_s + 4), tx1_s : ext_m]
                                br_m = gray[max(0, ty_s + th_s - 4) : min(h, ty_s + th_s), tx1_s : ext_m]
                                if tr_m.size > 0 and br_m.size > 0:
                                    both_m = (np.min(tr_m, axis=0) < 220) & (np.min(br_m, axis=0) < 220)
                                    rl = 0
                                    for v_bm in both_m:
                                        if v_bm:
                                            rl += 1
                                        else:
                                            break
                                    if rl >= max(12, int(round(0.55 * th_s))):
                                        v_m = gray[ty_s : ty_s + th_s, max(0, tx1_s + rl - 3) : min(w, tx1_s + rl + 2)]
                                        if v_m.size > 0 and float(np.mean(np.min(v_m, axis=1) < 220)) >= 0.70:
                                            tx1_s += rl
                            split_fcf_raw.append([int(bx_s), int(ty_s), int(tx1_s - bx_s), int(th_s)])
                        continue
        split_fcf_raw.append([bx_s, by_s, bw_s, bh_s])
    fcf_raw = split_fcf_raw

    # Validate internal vertical compartment dividers inside candidate FCF boxes
    fcf_raw.sort(key=lambda b: -(b[2] * b[3]))
    uniq_fcfs: list[dict[str, Any]] = []
    for bx, by, bw, bh in fcf_raw:
        if any(_bbox_iou_xywh([bx, by, bw, bh], u["bbox"]) > 0.45 for u in uniq_fcfs):
            continue
        if _is_pill_or_obround_contour(bx, by, bw, bh):
            continue
        pad_y = max(2, int(round(0.08 * bh)))
        inner = gray[by + pad_y : by + bh - pad_y, bx : bx + bw]
        if inner.size == 0 or inner.shape[0] < 6:
            continue
        strict_inner = gray[by + 2 : by + bh - 2, bx : bx + bw]
        strict_ink = np.mean(strict_inner < 208, axis=0) if strict_inner.shape[0] >= 6 else np.mean(inner < 208, axis=0)
        strict_cols = [
            col for col in range(int(0.14 * bw), int(0.88 * bw))
            if strict_ink[col] >= 0.92
        ]
        div_cols = strict_cols
        if not div_cols:
            ink_col = np.mean(inner < 208, axis=0)
            div_cols = [
                col for col in range(int(0.14 * bw), int(0.88 * bw))
                if ink_col[col] >= 0.72
            ]
        dividers: list[int] = []
        for col in div_cols:
            if not dividers or col - dividers[-1] > 4:
                dividers.append(col)
        if not (1 <= len(dividers) <= 4):
            continue
        # Reject wide part outlines whose left divider is far wider than a square FCF symbol box
        if dividers[0] < max(8, int(round(0.38 * bh))) or dividers[0] > max(24, int(round(2.1 * bh))):
            continue

        # Classify geometric symbol inside compartment C0 without clipping wide rectangular C0 boxes (e.g. 1.7*bh)
        c0_x1 = min(dividers[0] - 2, max(12, int(round(2.0 * bh))))
        c0_pad_y = max(2, int(round(0.14 * bh))) if bh <= 24 else 3
        c0_roi = gray[by + c0_pad_y : by + bh - c0_pad_y, bx + 2 : bx + max(6, c0_x1)]
        sym_hint = "?"
        if c0_roi.size > 0 and c0_roi.shape[0] >= 8 and c0_roi.shape[1] >= 8:
            dark = c0_roi < 208
            if int(np.sum(dark)) < 6:
                dark = cv2.adaptiveThreshold(c0_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5) > 0
            # Trim solid FCF frame border pixels (cov >= 0.85) from outermost rows/cols before symbol classification
            for _ in range(3):
                if dark.shape[0] <= 10:
                    break
                if float(np.mean(dark[0])) >= 0.85:
                    dark = dark[1:, :]
                elif float(np.mean(dark[-1])) >= 0.85:
                    dark = dark[:-1, :]
                else:
                    break
            for _ in range(3):
                if dark.shape[1] <= 10:
                    break
                if float(np.mean(dark[:, 0])) >= 0.85:
                    dark = dark[:, 1:]
                elif float(np.mean(dark[:, -1])) >= 0.85:
                    dark = dark[:, :-1]
                else:
                    break
            ch, cw = dark.shape
            row_cov = np.mean(dark, axis=1)
            col_cov = np.mean(dark, axis=0)
            top_row_max = float(np.max(row_cov[: max(2, int(0.32 * ch))]))
            bot_row_max = float(np.max(row_cov[int(0.68 * ch) :]))
            mid_row_max = float(np.max(row_cov[int(0.35 * ch) : max(int(0.35 * ch) + 1, int(0.65 * ch))]))
            mid_col_band = dark[:, max(0, cw // 2 - 6) : min(cw, cw // 2 + 7)]
            mid_col_density = float(np.max(np.mean(mid_col_band, axis=0))) if mid_col_band.size > 0 else 0.0
            mid_row_band = dark[max(0, ch // 2 - 4) : min(ch, ch // 2 + 5), :]
            mid_row_center_max = float(np.max(np.mean(mid_row_band, axis=1))) if mid_row_band.size > 0 else 0.0
            mid_row_density = float(np.mean(dark[int(0.28 * ch) : int(0.72 * ch), :]))
            center_dot = float(np.mean(dark[int(0.38 * ch) : int(0.62 * ch), int(0.38 * cw) : int(0.62 * cw)]))

            # Count separated horizontal bar bands (row_cov >= 0.30): e.g. Symmetry '⌯' has 3 bars (short-long-short)
            bar_bands: list[tuple[int, int, float]] = []
            b_start: int | None = None
            for ri in range(ch):
                if float(row_cov[ri]) >= 0.28:
                    if b_start is None:
                        b_start = ri
                elif b_start is not None:
                    band_cov = float(np.max(row_cov[b_start:ri]))
                    bar_bands.append((b_start, ri - 1, band_cov))
                    b_start = None
            if b_start is not None:
                bar_bands.append((b_start, ch - 1, float(np.max(row_cov[b_start:ch]))))

            # Check diagonal parallel strokes ('//') via connected components inside C0
            n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8) * 255)
            tall_ccs = [
                stats_cc[k] for k in range(1, n_cc)
                if stats_cc[k, cv2.CC_STAT_HEIGHT] >= int(0.42 * ch)
                and stats_cc[k, cv2.CC_STAT_WIDTH] >= 2
                and stats_cc[k, cv2.CC_STAT_AREA] >= 6
            ]

            # Classify closed circular/crosshair/semicircular C0 symbols:
            # - ⌖ (Position): 4 quadrant holes OR circle + full vertical/horizontal '+' crosshair
            # - ◎ (Concentricity): depth-2 nested concentric rings OR circular outer+hole + center dot (without '+' crosshair)
            # - ⌭ (Cylindricity /○/): central circular hole flanked left & right by parallel '/' strokes (rw0/rh0 >= 1.12 or hole < 30% of bbox)
            # - ○ (Circularity): single large round hole occupying >= 30% of contour bbox without flank strokes
            # - ⌓ (Profile of Surface): D-shaped single hole with strong flat bottom baseline and low top apex
            c0_circ_sym = "?"
            cnts_c0, hier_c0 = cv2.findContours((dark.astype(np.uint8)) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier_c0 is not None:
                for ci_0, cc_0 in enumerate(cnts_c0):
                    if int(hier_c0[0][ci_0][3]) != -1:
                        continue
                    rx0, ry0, rw0, rh0 = cv2.boundingRect(cc_0)
                    if rw0 < max(8, int(0.32 * cw)) or rh0 < max(8, int(0.36 * ch)):
                        continue
                    if not (0.58 <= (rw0 / float(max(1, rh0))) <= 2.25):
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
                    max_ha = max((h[0] for h in holes_0), default=0.0)
                    # Closed parallelogram '▱' (flatness): 1 slanted interior hole with both top & bottom horizontal rails
                    if len(holes_0) == 1 and max_ha >= max(24.0, 0.12 * rw0 * rh0) and top_row_max >= 0.30 and bot_row_max >= 0.30 and holes_0[0][1] < 0.72:
                        c0_circ_sym = "▱"
                        break
                    # Position '⌖' is nearly circular with '+' quadrant holes spanning top/bottom & left/right
                    # (unlike '⌰' total runout which is wider and has arrowhead pockets only in the upper-right)
                    is_square_outer = 0.78 <= (rw0 / float(max(1, rh0))) <= 1.28
                    has_4quad_holes = (
                        bool(holes_0)
                        and min(h[2] for h in holes_0) < 0.45
                        and max(h[2] for h in holes_0) > 0.55
                        and min(h[3] for h in holes_0) < 0.45
                        and max(h[3] for h in holes_0) > 0.55
                    )
                    if is_square_outer and has_4quad_holes and (
                        len(holes_0) == 4 or (
                            2 <= len(holes_0) <= 5
                            and bot_row_max < 0.28
                            and mid_col_density >= 0.52
                            and mid_row_center_max >= 0.50
                        )
                    ):
                        c0_circ_sym = "⌖"
                        break
                    if 2 <= len(holes_0) <= 3 and max_ha >= max(24.0, 0.08 * rw0 * rh0) and bot_row_max < 0.28:
                        c0_circ_sym = "⌭"
                        break
                    if len(holes_0) == 1 and max_ha >= max(24.0, 0.08 * rw0 * rh0) and holes_0[0][1] >= 0.42:
                        per_o = cv2.arcLength(cc_0, True)
                        circ_o = (4.0 * math.pi * float(cv2.contourArea(cc_0)) / (per_o * per_o)) if per_o > 0 else 0.0
                        hole_ratio = max_ha / float(max(1, rw0 * rh0))
                        # Profile of surface '⌓': flat bottom baseline + domed arch (lower half much wider/flatter than top apex)
                        if bot_row_max >= 0.42 and top_row_max < 0.28 and holes_0[0][1] < 0.72:
                            c0_circ_sym = "⌓"
                            break
                        if circ_o >= 0.58 and 0.80 <= (rw0 / float(max(1, rh0))) <= 1.24 and hole_ratio >= 0.28 and center_dot >= 0.22:
                            c0_circ_sym = "◎"
                            break
                        if (rw0 / float(max(1, rh0))) >= 1.14 or hole_ratio < 0.28:
                            c0_circ_sym = "⌭"
                            break
                        if circ_o >= 0.52:
                            c0_circ_sym = "○"
                            break

            # Symmetry '⌯': 3 distinct horizontal bars (top shorter, mid wider, bot shorter) with no vertical center spine
            is_symmetry_3bar = (
                len(bar_bands) == 3
                and mid_col_density < 0.45
                and bar_bands[1][2] >= bar_bands[0][2]
                and bar_bands[1][2] >= bar_bands[2][2]
                and int(bar_bands[0][1]) < int(0.42 * ch)
                and int(bar_bands[2][0]) >= int(0.58 * ch)
            )
            # Straightness '⏤': single horizontal bar centered vertically, empty top & bottom
            is_straight_1bar = (
                len(bar_bands) == 1
                and int(0.32 * ch) <= bar_bands[0][0]
                and bar_bands[0][1] <= int(0.68 * ch)
                and bar_bands[0][2] >= 0.45
                and top_row_max < 0.18
                and bot_row_max < 0.18
            )

            # Count horizontal dark-pixel runs across mid-height, upper-half, and lower-half rows
            # to separate 2-shaft symbols ('⌰', '//') from 1-shaft symbols ('∠', '↗', including hollow-arrowhead Pro/E '↗').
            def _median_row_runs(y_start: int, y_end: int) -> int:
                counts_r: list[int] = []
                for ri_m in range(max(0, y_start), min(ch, max(y_start + 1, y_end))):
                    r_arr = dark[ri_m]
                    runs_r = 0
                    in_run = False
                    for px_v in r_arr:
                        if px_v and not in_run:
                            runs_r += 1
                            in_run = True
                        elif not px_v:
                            in_run = False
                    if runs_r > 0:
                        counts_r.append(runs_r)
                return sorted(counts_r)[len(counts_r) // 2] if counts_r else 0

            med_mid_runs = _median_row_runs(int(0.38 * ch), int(0.72 * ch))
            med_bot_runs = _median_row_runs(int(0.56 * ch), int(0.88 * ch))
            med_top_runs = _median_row_runs(int(0.14 * ch), int(0.46 * ch))

            # Quadrant ink distribution for distinguishing circular runout '↗', total runout '⌰', parallelism '//', angularity '∠'
            qh, qw = ch // 2, cw // 2
            tr_ink = int(np.sum(dark[:qh, qw:]))
            tl_ink = int(np.sum(dark[:qh, :qw]))
            bl_ink = int(np.sum(dark[qh:, :qw]))
            br_ink = int(np.sum(dark[qh:, qw:]))
            is_single_arrow_runout = (
                med_bot_runs <= 1
                and bot_row_max < 0.28
                and tl_ink < max(12, int(0.65 * max(1, tr_ink)))
                and br_ink < max(12, int(0.65 * max(1, tr_ink)))
                and (
                    tr_ink >= max(16, int(1.38 * max(1, bl_ink)))
                    or (tr_ink >= max(10, int(1.22 * max(1, bl_ink))) and bl_ink >= 4 and (tr_ink + bl_ink) >= int(1.8 * max(1, tl_ink + br_ink)))
                )
            )

            if c0_circ_sym != "?":
                sym_hint = c0_circ_sym
            elif (
                bot_row_max >= 0.26
                and (med_mid_runs >= 2 or med_bot_runs >= 2 or len(tall_ccs) >= 2)
                and top_row_max < 0.62
                and tr_ink >= int(1.20 * max(1, tl_ink))
                and bl_ink >= int(1.35 * max(1, br_ink))
                and (tr_ink + bl_ink) >= int(1.45 * max(1, tl_ink + br_ink))
            ):
                sym_hint = "⌰"
            elif is_symmetry_3bar:
                sym_hint = "⌯"
            elif is_straight_1bar:
                sym_hint = "⏤"
            elif bot_row_max >= 0.30 and mid_col_density >= 0.34 and top_row_max < 0.24 and med_mid_runs <= 1:
                sym_hint = "⊥"
            elif bot_row_max >= 0.30 and top_row_max < 0.24 and mid_col_density < 0.45 and med_mid_runs <= 1 and tr_ink > tl_ink:
                sym_hint = "∠"
            elif top_row_max >= 0.30 and bot_row_max >= 0.30 and mid_col_density < 0.55 and mid_row_max < 0.24:
                # Flatness '▱' has thin slanted left & right walls bridging middle rows; '==' parallel horizontal bars lack side walls
                mid_slice = dark[int(0.32 * ch) : int(0.68 * ch), :]
                if mid_slice.shape[0] > 0:
                    l_wall_frac = float(np.mean(np.any(mid_slice[:, : qw], axis=1)))
                    r_wall_frac = float(np.mean(np.any(mid_slice[:, qw :], axis=1)))
                    sym_hint = "▱" if (l_wall_frac >= 0.65 and r_wall_frac >= 0.65) else "//"
                else:
                    sym_hint = "//"
            elif is_single_arrow_runout and len(tall_ccs) <= 1:
                sym_hint = "↗"
            elif (len(tall_ccs) >= 2 or (med_bot_runs >= 2 and med_top_runs >= 2) or (med_mid_runs >= 2 and not is_single_arrow_runout)) and bot_row_max < 0.30 and mid_col_density < 0.48:
                sym_hint = "//"
            elif mid_row_density >= 0.10 and bot_row_max < 0.30 and top_row_max < 0.30 and mid_col_density < 0.48:
                # Single diagonal arrowhead '↗' vs two parallel diagonals '//' vs open upper arch '⌒'
                if is_single_arrow_runout:
                    sym_hint = "↗"
                else:
                    edges_c0 = (dark.astype(np.uint8)) * 255
                    hough_c0 = cv2.HoughLinesP(edges_c0, 1, np.pi / 180.0, threshold=max(6, ch // 4), minLineLength=max(6, ch // 3), maxLineGap=4)
                    diag_cnt = 0
                    if hough_c0 is not None:
                        diag_cnt = sum(
                            1 for ln in hough_c0.reshape(-1, 4)
                            if abs(ln[2] - ln[0]) >= 2 and abs(ln[3] - ln[1]) >= max(4, ch // 3)
                        )
                    if diag_cnt >= 2 and med_bot_runs >= 2:
                        sym_hint = "//"
                    elif abs(tl_ink - tr_ink) <= 0.35 * max(1, tr_ink) and bot_row_max < 0.22 and bl_ink > 0 and br_ink > 0:
                        sym_hint = "⌒"
                    else:
                        sym_hint = "//"
            if sym_hint == "?" and center_dot >= 0.16 and 0.12 <= mid_row_density <= 0.48 and bot_row_max < 0.35 and top_row_max < 0.35 and abs(tr_ink - tl_ink) <= 0.25 * max(1, tr_ink, tl_ink):
                sym_hint = "◎"

        uniq_fcfs.append({
            "bbox": [bx, by, bw, bh],
            "dividers": dividers,
            "symbol_hint": sym_hint,
        })

    if uniq_fcfs and uniq_pills:
        uniq_pills = [
            p for p in uniq_pills
            if not any(
                _bbox_iou_xywh(p["bbox"], f["bbox"]) > 0.20 or _bbox_contains_center(f["bbox"], p["bbox"], pad=1.0)
                for f in uniq_fcfs
            )
        ]

    # Reject adjacent side-by-side touching table-cell pairs (e.g. tolerance-table boxes touching edge-to-edge)
    if len(uniq_pills) >= 2:
        touching_drop: set[int] = set()
        for i in range(len(uniq_pills)):
            px1, py1, pw1, ph1 = uniq_pills[i]["bbox"]
            if ph1 > 34 or str(uniq_pills[i].get("style") or "") != "filled_endcaps":
                continue
            for j in range(i + 1, len(uniq_pills)):
                px2, py2, pw2, ph2 = uniq_pills[j]["bbox"]
                if ph2 > 34 or str(uniq_pills[j].get("style") or "") != "filled_endcaps":
                    continue
                if abs((py1 + ph1 / 2.0) - (py2 + ph2 / 2.0)) <= 4.0 and (
                    abs((px1 + pw1) - px2) <= 3.0 or abs((px2 + pw2) - px1) <= 3.0
                ):
                    touching_drop.add(i)
                    touching_drop.add(j)
        if touching_drop:
            uniq_pills = [p for idx, p in enumerate(uniq_pills) if idx not in touching_drop]

    return uniq_pills, uniq_fcfs


_ROUGHNESS_PROCESS_WORDS: frozenset[str] = ROUGHNESS_PROCESS_WORDS


def _detect_roughness_triangles(
    gray: np.ndarray,
    excluded_boxes: Sequence[Sequence[float]],
    sheet_border: Optional[Sequence[int]],
    views: Sequence[dict[str, Any]],
    inner_frames: Sequence[Sequence[float]] = (),
) -> list[dict[str, Any]]:
    """Detect hollow near-equilateral surface-roughness V-triangles on a drawing sheet."""
    H, W = gray.shape[:2]
    _, inv = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out: list[dict[str, Any]] = []
    margin_x = max(48.0, 0.018 * W)
    margin_y = max(48.0, 0.022 * H)

    for c in cnts:
        area = cv2.contourArea(c)
        if not (140.0 <= area <= 3500.0):
            continue
        rx, ry, rw, rh = cv2.boundingRect(c)
        if not (14 <= rw <= 85 and 14 <= rh <= 85):
            continue
        cx, cy = rx + rw / 2.0, ry + rh / 2.0
        if cx < margin_x or cx > (W - margin_x) or cy < margin_y or cy > (H - margin_y):
            continue
        tri_bb = [rx, ry, rw, rh]
        if any(_bbox_contains_center(ex, tri_bb, pad=4.0) for ex in excluded_boxes):
            continue
        if _is_in_sheet_border_zone(tri_bb, "1", gray.shape[:2], sheet_border, views, inner_frames=inner_frames):
            continue
        per = cv2.arcLength(c, True)
        if per <= 0.0:
            continue
        approx = cv2.approxPolyDP(c, 0.045 * per, True)
        if len(approx) != 3:
            continue
        pts = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
        sides = sorted(
            math.hypot(pts[i][0] - pts[(i + 1) % 3][0], pts[i][1] - pts[(i + 1) % 3][1])
            for i in range(3)
        )
        if sides[0] < 12.0 or (sides[2] / max(1e-6, sides[0])) > 1.18:
            continue
        mask = np.zeros((rh, rw), dtype=np.uint8)
        shifted = np.array([[[p[0] - rx, p[1] - ry]] for p in pts], dtype=np.int32)
        cv2.drawContours(mask, [shifted], -1, 255, -1)
        er = cv2.erode(mask, np.ones((5, 5), dtype=np.uint8), iterations=1)
        if int(np.sum(er > 0)) < 12:
            continue
        fill_ratio = float(np.mean(inv[ry : ry + rh, rx : rx + rw][er > 0] > 0))
        if fill_ratio > 0.22:
            continue
        if any(
            _bbox_iou_xywh(tri_bb, existing["bbox"]) > 0.35
            or math.hypot(cx - (existing["bbox"][0] + existing["bbox"][2] / 2.0), cy - (existing["bbox"][1] + existing["bbox"][3] / 2.0)) < 12.0
            for existing in out
        ):
            continue
        out.append({"bbox": tri_bb, "cx": cx, "cy": cy})
    return out


def _detect_vector_diameter_symbol(
    gray: np.ndarray,
    bbox: Sequence[float],
    *,
    _rotated: bool = False,
) -> bool:
    """Detect vector-drawn diameter symbol (circle + diagonal slash) immediately preceding numeric text."""
    bx, by, bw, bh = [int(v) for v in bbox[:4]]
    H, W = gray.shape[:2]
    # Handle vertical bottom-to-top callouts (rotated 90° CCW on sheet, e.g. vertical 'Ø20'):
    # extract a padded strip including space below the text, rotate 90° CW so Ø sits to the left,
    # erase thin full-width horizontal arrow lines, and reuse the horizontal detector.
    if not _rotated and bh >= int(round(1.35 * max(1, bw))) and bw >= 8:
        pad_x = max(12, int(round(0.65 * bw)))
        pad_below = max(46, int(round(2.4 * bw)))
        x0_v = max(0, bx - pad_x)
        x1_v = min(W, bx + bw + pad_x)
        y0_v = max(0, by - 8)
        y1_v = min(H, by + bh + pad_below)
        if (x1_v - x0_v) >= 12 and (y1_v - y0_v) >= 24:
            rot_v = cv2.rotate(gray[y0_v:y1_v, x0_v:x1_v], cv2.ROTATE_90_CLOCKWISE)
            _, r_inv = cv2.threshold(rot_v, 210, 255, cv2.THRESH_BINARY_INV)
            h_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(rot_v.shape[1] * 0.55)), 1))
            h_ln = cv2.dilate(cv2.morphologyEx(r_inv, cv2.MORPH_OPEN, h_k), np.ones((3, 1), np.uint8))
            rot_clean = rot_v.copy()
            rot_clean[h_ln > 0] = 255
            rot_clean = cv2.resize(rot_clean, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            new_bx = int(round((y1_v - (by + bh)) * 2.0))
            new_by = int(round((bx - x0_v) * 2.0))
            new_bw = int(round(bh * 2.0))
            new_bh = int(round(bw * 2.0))
            if _detect_vector_diameter_symbol(rot_clean, [new_bx, new_by, new_bw, new_bh], _rotated=True):
                return True
    line_bh = min(bh, 42)
    sym_w = max(46, int(2.0 * line_bh))
    x0 = max(0, bx - sym_w - 10)
    x1 = min(W, bx + 6)
    y0 = max(0, by - 6)
    y1 = min(H, by + bh + 6)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return False
    _, bin_inv = cv2.threshold(crop, 220, 255, cv2.THRESH_BINARY_INV)
    cnts, hier = cv2.findContours(bin_inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return False
    h_arr = hier[0]
    max_gap = max(24, int(0.85 * line_bh))
    for idx, c in enumerate(cnts):
        if int(h_arr[idx][3]) != -1:
            continue
        cx, cy, cw, ch = cv2.boundingRect(c)
        if cw < 8 or ch < 10:
            continue
        gap_to_text = (x1 - x0) - (cx + cw)
        if gap_to_text > max_gap:
            continue
        aspect = cw / float(max(1, ch))
        if not (0.62 <= aspect <= 1.35):
            continue
        if not (max(12, int(0.35 * line_bh)) <= ch <= max(44, int(1.35 * line_bh))):
            continue
        # Require circular outer geometry + closed interior hole(s) so section hatching never fakes Ø
        area_o = float(cv2.contourArea(c))
        per_o = cv2.arcLength(c, True)
        circ_o = (4.0 * math.pi * area_o / (per_o * per_o)) if per_o > 0 else 0.0
        child_idx = int(h_arr[idx][2])
        hole_areas: list[float] = []
        while child_idx != -1:
            ha = float(cv2.contourArea(cnts[child_idx]))
            if ha >= 5.0:
                hole_areas.append(ha)
            child_idx = int(h_arr[child_idx][0])
        if not hole_areas or sum(hole_areas) < 0.08 * float(cw * ch):
            continue
        if circ_o < 0.38 and len(hole_areas) < 2:
            continue
        sym_crop = bin_inv[cy : cy + ch, cx : cx + cw]
        inner_m = sym_crop[int(0.25 * ch) : int(0.75 * ch), int(0.25 * cw) : int(0.75 * cw)]
        center_density = float(np.mean(inner_m > 0)) if inner_m.size > 0 else 0.0
        total_density = float(np.mean(sym_crop > 0))
        if 0.05 <= total_density <= 0.60 and center_density >= 0.01:
            return True

    # Leader-touched Ø fallback: when a horizontal leader line touches the bottom/side of Ø,
    # the outer contour stretches wide, but the 2 closed semicircular D-holes inside Ø remain intact!
    for idx, c in enumerate(cnts):
        if int(h_arr[idx][3]) != -1:
            continue
        cx, cy, cw, ch = cv2.boundingRect(c)
        if cw <= int(1.35 * max(1, ch)):
            continue
        child_boxes: list[tuple[int, int, int, int, float]] = []
        child_idx = int(h_arr[idx][2])
        while child_idx != -1:
            ha = float(cv2.contourArea(cnts[child_idx]))
            if ha >= 8.0:
                hx, hy, hw, hh = cv2.boundingRect(cnts[child_idx])
                if 4 <= hw <= 40 and 4 <= hh <= 40 and ((x1 - x0) - (hx + hw)) <= max_gap + 6:
                    child_boxes.append((hx, hy, hw, hh, ha))
            child_idx = int(h_arr[child_idx][0])
        if len(child_boxes) >= 2:
            for ci in range(len(child_boxes)):
                for cj in range(ci + 1, len(child_boxes)):
                    a, b = child_boxes[ci], child_boxes[cj]
                    ux0 = min(a[0], b[0])
                    uy0 = min(a[1], b[1])
                    ux1 = max(a[0] + a[2], b[0] + b[2])
                    uy1 = max(a[1] + a[3], b[1] + b[3])
                    uw, uh = ux1 - ux0, uy1 - uy0
                    if (
                        max(10, int(0.32 * line_bh)) <= uh <= max(40, int(1.25 * line_bh))
                        and 0.62 <= (uw / float(max(1, uh))) <= 1.38
                        and ((x1 - x0) - ux1) <= max_gap + 4
                        and (a[4] + b[4]) >= 0.22 * float(uw * uh)
                    ):
                        return True

    # Fallback: OCR bbox sometimes wraps the leading Ø glyph internally without emitting 'Ø' in text.
    # Require a diagonally-bisected 2-hole Ø silhouette cleanly separated before the leading digit.
    x1_in = min(W, bx + min(bw - 4, int(1.45 * bh)))
    if x1_in > x1 + 6 and bw >= int(1.6 * bh):
        in_crop = gray[y0:y1, max(0, bx - 4) : x1_in]
        _, in_inv = cv2.threshold(in_crop, 220, 255, cv2.THRESH_BINARY_INV)
        icnts, ihier = cv2.findContours(in_inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if ihier is not None:
            ih_arr = ihier[0]
            for idx, c in enumerate(icnts):
                if int(ih_arr[idx][3]) != -1:
                    continue
                cx, cy, cw, ch = cv2.boundingRect(c)
                if cw < 10 or ch < max(12, int(0.45 * bh)) or ch > max(48, int(1.45 * bh)):
                    continue
                if cx + cw >= in_inv.shape[1] - 2:
                    continue
                aspect = cw / float(max(1, ch))
                if not (0.50 <= aspect <= 1.35):
                    continue
                # Verify clear whitespace column gap after this Ø glyph before next character
                gap_strip = in_inv[cy : cy + ch, cx + cw : min(in_inv.shape[1], cx + cw + 4)]
                if gap_strip.size > 0 and float(np.mean(gap_strip > 0)) > 0.02:
                    continue
                child_idx = int(ih_arr[idx][2])
                h_boxes: list[tuple[float, float, float]] = []
                while child_idx != -1:
                    ha = float(cv2.contourArea(icnts[child_idx]))
                    if ha >= 12.0:
                        hx, hy, hw, hh = cv2.boundingRect(icnts[child_idx])
                        h_boxes.append((hx + hw / 2.0, hy + hh / 2.0, ha))
                    child_idx = int(ih_arr[child_idx][0])
                if len(h_boxes) == 2:
                    h_boxes.sort(key=lambda t: t[0])
                    area_ratio = min(h_boxes[0][2], h_boxes[1][2]) / max(1.0, max(h_boxes[0][2], h_boxes[1][2]))
                    dx_h = abs(h_boxes[1][0] - h_boxes[0][0])
                    if area_ratio >= 0.40 and dx_h >= 0.14 * cw:
                        return True
    return False


def _detect_angle_degree_callout(
    gray: np.ndarray,
    bbox: Sequence[int],
    text: str,
    parsed: dict[str, Any],
    sub_bboxes: Sequence[Sequence[int]] | None = None,
) -> bool:
    """Return True if a parsed linear dimension has a vector hollow '°' circle or curved angle dimension arc."""
    if parsed.get("type") != "linear" or parsed.get("is_reference") or int(parsed.get("qty", 1)) != 1:
        return False
    nom = parsed.get("nominal")
    if nom is None or not (1.0 <= float(nom) <= 360.0):
        return False
    s_txt = text.strip()
    if "°" in s_txt or re.match(r"^(?:Ø|⌀|ø|∅|R|C|M\d)", s_txt, re.I):
        return False
    # Never mistake tiny superscript '0' in '+0.1'/'-0.05' or garbled OCR chars for a degree symbol
    if re.search(r"[+-]\s*0(?:[.,]\d+)?", s_txt) or re.search(r"[*':]", s_txt):
        return False
    H, W = gray.shape[:2]

    # Check 1: trailing/corner hollow vector degree circle right next to the nominal digit box
    check_boxes = list(sub_bboxes) if sub_bboxes else [list(bbox[:4])]
    for tb in check_boxes:
        bx, by, bw, bh = [int(v) for v in tb[:4]]
        if bw <= 0 or bh <= 0:
            continue
        pad = max(14, int(0.55 * min(bw, bh)))
        x0, y0 = max(0, bx - pad), max(0, by - pad)
        x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        _, inv = cv2.threshold(crop, 200, 255, cv2.THRESH_BINARY_INV)
        cnts, hier = cv2.findContours(inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is not None:
            char_h = min(bw, bh) if (bh > bw * 1.35 or bw > bh * 1.35) else max(bw, bh)
            is_vert = bh > 1.35 * bw
            for idx, c in enumerate(cnts):
                if hier[0][idx][2] == -1:
                    continue
                rx, ry, rw, rh = cv2.boundingRect(c)
                if not (5 <= rw <= 15 and 5 <= rh <= 15):
                    continue
                if not (0.70 <= rw / float(rh) <= 1.42):
                    continue
                if max(rw, rh) > 0.52 * max(char_h, 16):
                    continue
                area = cv2.contourArea(c)
                per = cv2.arcLength(c, True)
                circ = (4.0 * math.pi * area) / max(1e-6, per * per)
                if circ < 0.72:
                    continue
                gx, gy = x0 + rx, y0 + ry
                gcx, gcy = gx + rw / 2.0, gy + rh / 2.0
                inside_core = (bx + 2 <= gcx <= bx + bw - 2) and (by + 2 <= gcy <= by + bh - 2)
                if inside_core:
                    continue
                if is_vert:
                    near_end = (gcy <= by + 10.0) or (gcy >= by + bh - 10.0)
                    near_x = (bx - 12.0 <= gcx <= bx + bw + 12.0)
                    if near_end and near_x:
                        return True
                else:
                    near_right = (bx + bw - 10.0 <= gcx <= bx + bw + max(16.0, 0.5 * char_h))
                    near_y = (by - 8.0 <= gcy <= by + 0.55 * bh)
                    if near_right and near_y:
                        return True

    # Check 2: curved dimension arc with arrowheads / extension cue near integer-angle text
    if int(parsed.get("decimals", 0)) == 0 and 1.0 <= float(nom) <= 180.0 and re.fullmatch(r"\d+(?:\s*[±#+-]\s*\d+)?", s_txt):
        bx, by, bw, bh = [int(v) for v in bbox[:4]]
        pad_a = max(60, int(2.0 * max(bw, bh)))
        ax0, ay0 = max(0, bx - pad_a), max(0, by - pad_a)
        ax1, ay1 = min(W, bx + bw + pad_a), min(H, by + bh + pad_a)
        acrop = gray[ay0:ay1, ax0:ax1]
        if acrop.size > 0 and min(acrop.shape[:2]) >= 40:
            _, ainv = cv2.threshold(acrop, 200, 255, cv2.THRESH_BINARY_INV)
            # Clear text bbox interior so characters don't interfere with arc tracing
            tx0 = max(0, bx - ax0 - 2)
            ty0 = max(0, by - ay0 - 2)
            tx1 = min(acrop.shape[1], bx + bw - ax0 + 2)
            ty1 = min(acrop.shape[0], by + bh - ay0 + 2)
            ainv[ty0:ty1, tx0:tx1] = 0
            acnts, _ = cv2.findContours(ainv, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            tbox_cx, tbox_cy = bx + bw / 2.0 - ax0, by + bh / 2.0 - ay0
            for c in acnts:
                per = cv2.arcLength(c, False)
                if per < 45.0 or len(c) < 15:
                    continue
                crx, cry, crw, crh = cv2.boundingRect(c)
                carea = cv2.contourArea(c)
                if crw < 16 or crh < 10 or (carea / max(1.0, float(crw * crh))) >= 0.30:
                    continue
                pts = c.reshape(-1, 2).astype(np.float64)
                # Circle fit via farthest pair + midpoint sagitta test
                p_start = pts[0]
                d_from_start = np.hypot(pts[:, 0] - p_start[0], pts[:, 1] - p_start[1])
                p1 = pts[int(np.argmax(d_from_start))]
                d_from_p1 = np.hypot(pts[:, 0] - p1[0], pts[:, 1] - p1[1])
                p2 = pts[int(np.argmax(d_from_p1))]
                chord = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                if chord < 24.0:
                    continue
                ux, uy = (p2[0] - p1[0]) / chord, (p2[1] - p1[1]) / chord
                perp_dists = np.abs((pts[:, 0] - p1[0]) * (-uy) + (pts[:, 1] - p1[1]) * ux)
                sagitta = float(np.max(perp_dists))
                if sagitta < 5.0:
                    continue
                p_mid = pts[int(np.argmax(perp_dists))]
                # Circumcircle of (p1, p_mid, p2)
                ax_p, ay_p = p1
                bx_p, by_p = p_mid
                cx_p, cy_p = p2
                denom = 2.0 * (ax_p * (by_p - cy_p) + bx_p * (cy_p - ay_p) + cx_p * (ay_p - by_p))
                if abs(denom) < 1e-3:
                    continue
                ux_c = ((ax_p**2 + ay_p**2) * (by_p - cy_p) + (bx_p**2 + by_p**2) * (cy_p - ay_p) + (cx_p**2 + cy_p**2) * (ay_p - by_p)) / denom
                uy_c = ((ax_p**2 + ay_p**2) * (cx_p - bx_p) + (bx_p**2 + by_p**2) * (ax_p - cx_p) + (cx_p**2 + cy_p**2) * (bx_p - ax_p)) / denom
                rad = math.hypot(ax_p - ux_c, ay_p - uy_c)
                if not (35.0 <= rad <= 600.0):
                    continue
                radii_errs = np.abs(np.hypot(pts[:, 0] - ux_c, pts[:, 1] - uy_c) - rad)
                if float(np.mean(radii_errs)) > 2.2 or float(np.percentile(radii_errs, 90)) > 4.5:
                    continue
                min_t_dist = float(np.min(np.hypot(pts[:, 0] - tbox_cx, pts[:, 1] - tbox_cy)))
                if min_t_dist <= max(36.0, 0.9 * max(bw, bh)):
                    return True
    return False


def _assign_view(
    bbox: Sequence[float],
    views: Sequence[dict[str, Any]],
) -> tuple[Optional[int], Optional[str], bool]:
    """Match an item bbox to its enclosing or nearest view in `layout['views']`."""
    if not views:
        return None, None, False
    ix, iy, iw, ih = bbox[:4]
    cx, cy = ix + iw / 2.0, iy + ih / 2.0

    # 1. Strict containment first
    contained: list[tuple[int, dict[str, Any]]] = []
    for v in views:
        vx, vy, vw, vh = v["bbox"]
        if vx <= cx <= vx + vw and vy <= cy <= vy + vh:
            contained.append((vw * vh, v))
    if contained:
        contained.sort(key=lambda pair: pair[0])
        v = contained[0][1]
        return v.get("id"), v.get("label"), bool(v.get("ignore_for_inspection", False))

    # 2. Margin match for CAD dimensions drawn right outside a view outline
    best_dist = float("inf")
    best_view: Optional[dict[str, Any]] = None
    for v in views:
        vx, vy, vw, vh = v["bbox"]
        dx = max(vx - cx, 0.0, cx - (vx + vw))
        dy = max(vy - cy, 0.0, cy - (vy + vh))
        dist = math.hypot(dx, dy)
        margin = max(24.0, 0.22 * max(vw, vh))
        if dist <= margin and dist < best_dist:
            best_dist = dist
            best_view = v
    if best_view is not None:
        return (
            best_view.get("id"),
            best_view.get("label"),
            bool(best_view.get("ignore_for_inspection", False)),
        )
    return None, None, False


def _merge_gdt_and_prefix_callouts(
    tokens: Sequence[dict[str, Any]],
    callouts: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build enriched callout candidates by horizontally grouping GD&T frames or prefixes."""
    candidates: list[dict[str, Any]] = [dict(c) for c in callouts]

    # Collect standalone tokens not already centered inside a callout bbox
    unclaimed: list[dict[str, Any]] = []
    for tok in tokens:
        t_box = tok["bbox"]
        if any(_bbox_contains_center(c["bbox"], t_box, pad=2.0) for c in candidates):
            continue
        unclaimed.append(dict(tok))
    candidates.extend(unclaimed)

    # Also build horizontal GD&T clusters from raw tokens when a row has a GD&T symbol
    sorted_toks = sorted(tokens, key=lambda t: (t["bbox"][1], t["bbox"][0]))
    used_indices: set[int] = set()
    for i, t in enumerate(sorted_toks):
        if i in used_indices:
            continue
        txt = str(t.get("text", "")).strip()
        if not txt:
            continue
        has_gdt_start = (txt[0] in _GDT_LEAD_CHARS) or txt.startswith("//")
        if not has_gdt_start:
            continue
        tx, ty, tw, th = t["bbox"]
        row_group = [t]
        used_indices.add(i)
        cur_right = tx + tw
        cur_cy = ty + th / 2.0
        max_h = th
        for j in range(i + 1, len(sorted_toks)):
            if j in used_indices:
                continue
            nxt = sorted_toks[j]
            nx, ny, nw, nh = nxt["bbox"]
            n_cy = ny + nh / 2.0
            if abs(n_cy - cur_cy) <= max(10.0, 0.75 * max(max_h, nh)):
                gap = nx - cur_right
                if -6.0 <= gap <= max(35.0, 3.5 * max(max_h, nh)):
                    ntxt = str(nxt.get("text", "")).strip()
                    if len(ntxt) <= 24:
                        row_group.append(nxt)
                        used_indices.add(j)
                        cur_right = max(cur_right, nx + nw)
                        max_h = max(max_h, nh)
        if len(row_group) >= 2:
            x1 = min(r["bbox"][0] for r in row_group)
            y1 = min(r["bbox"][1] for r in row_group)
            x2 = max(r["bbox"][0] + r["bbox"][2] for r in row_group)
            y2 = max(r["bbox"][1] + r["bbox"][3] for r in row_group)
            merged_text = " ".join(str(r["text"]).strip() for r in row_group)
            candidates.append(
                {
                    "text": merged_text,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "confidence": min(float(r.get("confidence", 0.8)) for r in row_group),
                    "source": row_group[0].get("source", "ocr"),
                    "_priority_gdt": True,
                }
            )

    # Merge quantity prefixes ("2x", "4X", "2×", "QTY 4", "4 NOS", "4 PLCS") immediately left of a dimension token/callout
    _qty_prefix_re = QTY_PREFIX_RE
    sorted_all = sorted(tokens, key=lambda t: (t["bbox"][1], t["bbox"][0]))
    for idx_q, qtok in enumerate(sorted_all):
        qtxt = str(qtok.get("text", "")).strip()
        if not _qty_prefix_re.match(qtxt):
            continue
        qx, qy, qw, qh = qtok["bbox"]
        qcy = qy + qh / 2.0
        qright = qx + qw
        best_target = None
        best_gap = float("inf")
        for cand in list(candidates):
            cx, cy, cw, ch = cand["bbox"]
            if cx < qx:
                continue
            ccy = cy + ch / 2.0
            gap = cx - qright
            if abs(ccy - qcy) <= max(12.0, 0.8 * max(qh, ch)) and -4.0 <= gap <= max(28.0, 2.5 * max(qh, ch)):
                ctxt = str(cand.get("text", "")).strip()
                if ctxt and not _qty_prefix_re.match(ctxt) and gap < best_gap:
                    best_gap = gap
                    best_target = cand
        if best_target is not None:
            bx, by, bw, bh = best_target["bbox"]
            b_txt = str(best_target.get("text", "")).strip()
            # Check if best_target is one half of a vertically stacked limit pair next to the qty prefix
            # (e.g. "2X" centered beside "Ø72.49" / "71.75", "10X" beside "Ø74.37" / "73.63", "2X" beside "25.0°" / "15.0°")
            _lim_num_re = re.compile(r"^([Øø⌀R])?\s*(\d+(?:[.,]\d+)?)\s*(°)?$", re.I)
            m_b = _lim_num_re.fullmatch(b_txt)
            partner_tok = None
            m_p = None
            if m_b:
                vb = float(m_b.group(2).replace(",", "."))
                b_deg = bool(m_b.group(3))
                best_p_dy = float("inf")
                for p_cand in sorted_all:
                    if p_cand is qtok:
                        continue
                    ptxt = str(p_cand.get("text", "")).strip()
                    mp_c = _lim_num_re.fullmatch(ptxt)
                    if not mp_c:
                        continue
                    vp = float(mp_c.group(2).replace(",", "."))
                    if vb <= 0 or vp <= 0 or abs(vp - vb) <= 1e-6:
                        continue
                    p_is_rad = (m_b.group(1) or "").upper() == "R" or (mp_c.group(1) or "").upper() == "R"
                    max_rel = 0.72 if p_is_rad else (0.55 if vb <= 2.0 and vp <= 2.0 else 0.42 if (b_deg or mp_c.group(3)) else 0.15)
                    if abs(vp - vb) > max_rel * max(vp, vb):
                        continue
                    px_c, py_c, pw_c, ph_c = p_cand["bbox"]
                    if px_c < qright - 4:
                        continue
                    ov_x = min(bx + bw, px_c + pw_c) - max(bx, px_c)
                    if ov_x < 0.45 * min(bw, pw_c):
                        continue
                    dy_bp = abs(py_c - by)
                    if 0.25 * min(bh, ph_c) <= dy_bp <= 1.35 * max(bh, ph_c) and dy_bp < best_p_dy:
                        best_p_dy = dy_bp
                        partner_tok = p_cand
                        m_p = mp_c
            if partner_tok is not None and m_b is not None and m_p is not None:
                px_c, py_c, pw_c, ph_c = partner_tok["bbox"]
                vb = float(m_b.group(2).replace(",", "."))
                vp = float(m_p.group(2).replace(",", "."))
                lo, hi = (vb, vp) if vb < vp else (vp, vb)
                s1 = (m_b.group(1) or "").upper()
                s2 = (m_p.group(1) or "").upper()
                sym_l = "R" if ("R" in (s1, s2)) else ("Ø" if any(s in ("Ø", "ø", "⌀") for s in (s1, s2)) else "")
                deg_l = "°" if (m_b.group(3) or m_p.group(3)) else ""
                merged_txt = f"{qtxt.upper()} {sym_l}{lo:g}-{hi:g}{deg_l}"
                x1 = min(qx, bx, px_c)
                y1 = min(qy, by, py_c)
                x2 = max(qx + qw, bx + bw, px_c + pw_c)
                y2 = max(qy + qh, by + bh, py_c + ph_c)
                candidates.append(
                    {
                        "text": merged_txt,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "confidence": min(float(qtok.get("confidence", 0.8)), float(best_target.get("confidence", 0.8)), float(partner_tok.get("confidence", 0.8))),
                        "source": qtok.get("source", "ocr"),
                        "_priority_gdt": True,
                    }
                )
            else:
                x1 = min(qx, bx)
                y1 = min(qy, by)
                x2 = max(qx + qw, bx + bw)
                y2 = max(qy + qh, by + bh)
                candidates.append(
                    {
                        "text": f"{qtxt} {b_txt}",
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "confidence": min(float(qtok.get("confidence", 0.8)), float(best_target.get("confidence", 0.8))),
                        "source": qtok.get("source", "ocr"),
                        "_priority_gdt": True,
                    }
                )

    # Merge hole dimension callout + adjacent/stacked explicit depth token (e.g. "2x Ø10 ±0.1" + "↓15" / "15 DEEP")
    # Sort priority GD&T/prefixed clusters first, then inspect hole+depth pairing over enriched list
    hole_candidates = list(candidates)
    depth_toks = [
        t for t in sorted_all
        if _EXPLICIT_DEPTH_TOKEN_RE.search(str(t.get("text", "")).strip())
        and not _HOLE_CALLOUT_PREFIX_RE.match(str(t.get("text", "")).strip())
        and len(str(t.get("text", "")).strip()) <= 28
    ]
    for dtok in depth_toks:
        dx, dy, dw, dh = dtok["bbox"]
        dcx = dx + dw / 2.0
        dcy = dy + dh / 2.0
        dtxt = str(dtok.get("text", "")).strip()
        best_hole = None
        best_score = float("inf")
        for hc in hole_candidates:
            htxt = str(hc.get("text", "")).strip()
            if not _HOLE_CALLOUT_PREFIX_RE.match(htxt) or _EXPLICIT_DEPTH_TOKEN_RE.search(htxt):
                continue
            hx, hy, hw, hh = hc["bbox"]
            hcx = hx + hw / 2.0
            hright = hx + hw
            hbottom = hy + hh
            hcy = hy + hh / 2.0
            # Case 1: depth sits immediately to the right on the same line
            h_gap = dx - hright
            inline_ok = (
                abs(dcy - hcy) <= max(14.0, 0.9 * max(hh, dh))
                and -4.0 <= h_gap <= max(38.0, 3.0 * max(hh, dh))
            )
            # Case 2: depth sits stacked directly below the hole callout
            v_gap = dy - hbottom
            horiz_overlap = min(hx + hw, dx + dw) - max(hx, dx)
            stacked_ok = (
                -4.0 <= v_gap <= max(32.0, 2.5 * max(hh, dh))
                and (horiz_overlap > 0 or abs(dcx - hcx) <= max(45.0, 0.55 * max(hw, dw)))
            )
            if inline_ok or stacked_ok:
                score = abs(h_gap) if inline_ok else (v_gap + 0.5 * abs(dcx - hcx))
                if score < best_score:
                    best_score = score
                    best_hole = hc
        if best_hole is not None:
            hx, hy, hw, hh = best_hole["bbox"]
            x1 = min(hx, dx)
            y1 = min(hy, dy)
            x2 = max(hx + hw, dx + dw)
            y2 = max(hy + hh, dy + dh)
            candidates.append(
                {
                    "text": f"{str(best_hole.get('text', '')).strip()} {dtxt}",
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "confidence": min(float(best_hole.get("confidence", 0.85)), float(dtok.get("confidence", 0.85))),
                    "source": best_hole.get("source", "ocr"),
                    "_priority_gdt": True,
                }
            )

    # Merge standalone bilateral/unilateral tolerance tokens (e.g. "#1", "±0,2", "±1°", "0/-0,3", "+0,2/0")
    # stacked directly below/above or right of a bare numeric/diameter value (e.g. "Ø26", "Ø18,8", "Ø11", "1").
    def _is_leading_dot_in_tol(tok_s: str) -> bool:
        return bool(re.match(r"^[+-]\s*\.\d+$", str(tok_s or "").strip()))

    def _is_comma_mm_tol(tok_s: str) -> bool:
        return bool(re.search(r",\d+", str(tok_s or "").strip()))

    _bilat_tol_re = re.compile(r"^(?:[±#]\s*\d+(?:[.,]\d+)?\s*°?|[+-]?\d+(?:[.,]\d+)?\s*/\s*[+-]?\d+(?:[.,]\d+)?)$")
    _bare_nom_re = BARE_NOM_RE
    for tol_tok in sorted_all:
        ttxt = str(tol_tok.get("text", "")).strip()
        if not _bilat_tol_re.match(ttxt):
            continue
        tol_has_leading_dot = bool(re.search(r"(?:^|[/\s±#+-])\.\d+", ttxt))
        tx_t, ty_t, tw_t, th_t = tol_tok["bbox"]
        tcx_t = tx_t + tw_t / 2.0
        tcy_t = ty_t + th_t / 2.0
        best_base = None
        best_score_t = float("inf")
        for cand in list(candidates):
            btxt = str(cand.get("text", "")).strip()
            if not _bare_nom_re.match(btxt):
                continue
            # Never merge a leading-dot inch tolerance onto a comma-decimal/integer mm base (or vice versa)
            if tol_has_leading_dot and not re.match(r"^[Ø⌀ø∅RC]?\s*\.\d+", btxt) and ("," in btxt or "." not in btxt):
                continue
            bx_c, by_c, bw_c, bh_c = cand["bbox"]
            bcx_c = bx_c + bw_c / 2.0
            bcy_c = by_c + bh_c / 2.0
            tol_is_vert = th_t > 1.35 * tw_t
            both_vert = (bh_c > 1.35 * bw_c) and tol_is_vert
            if both_vert or (tol_is_vert and abs(tcx_t - bcx_c) <= max(10.0, 0.55 * max(bw_c, tw_t))):
                # Rotated vertical dimensions stack tolerances above/below in the same X column (including
                # single rotated digits like '1' whose bbox is wider than tall); never grab horizontally across neighbors
                v_below = ty_t - (by_c + bh_c)
                v_above = by_c - (ty_t + th_t)
                stacked_tol = (
                    abs(tcx_t - bcx_c) <= max(14.0, 0.85 * max(bw_c, tw_t))
                    and (-8.0 <= v_below <= max(28.0, 1.15 * max(bw_c, tw_t)) or -8.0 <= v_above <= max(28.0, 1.15 * max(bw_c, tw_t)))
                )
                inline_tol = False
            else:
                v_gap = ty_t - (by_c + bh_c)
                h_gap = tx_t - (bx_c + bw_c)
                stacked_tol = (
                    -6.0 <= v_gap <= max(28.0, 1.15 * max(bh_c, th_t))
                    and abs(tcx_t - bcx_c) <= max(48.0, 1.35 * max(bw_c, tw_t))
                )
                # Allow slight horizontal overlap (e.g. '26' + '±0,2' at -8px, 'Ø18,8' + '0/-0,3' at -16px)
                inline_tol = (
                    abs(tcy_t - bcy_c) <= max(14.0, 0.80 * max(bh_c, th_t))
                    and -20.0 <= h_gap <= max(32.0, 1.60 * max(bw_c, tw_t))
                    and tx_t >= bx_c + 0.25 * bw_c
                )
            if stacked_tol or inline_tol:
                sc_t = math.hypot(tcx_t - bcx_c, tcy_t - bcy_c)
                if sc_t < best_score_t:
                    best_score_t = sc_t
                    best_base = cand
        if best_base is not None:
            bx_c, by_c, bw_c, bh_c = best_base["bbox"]
            ux0 = min(bx_c, tx_t)
            uy0 = min(by_c, ty_t)
            ux1 = max(bx_c + bw_c, tx_t + tw_t)
            uy1 = max(by_c + bh_c, ty_t + th_t)
            sep_t = " " if "/" in ttxt else ""
            candidates.append(
                {
                    "text": f"{str(best_base.get('text', '')).strip()}{sep_t}{ttxt}",
                    "bbox": [ux0, uy0, ux1 - ux0, uy1 - uy0],
                    "confidence": min(float(best_base.get("confidence", 0.85)), float(tol_tok.get("confidence", 0.85))),
                    "source": best_base.get("source", "ocr"),
                    "_priority_gdt": True,
                    "_sub_bboxes": [list(best_base["bbox"][:4]), list(tol_tok["bbox"][:4])],
                }
            )

    # Merge stacked two-token unilateral tolerances (e.g. 'Ø18,8' + '0' / '-0,3' -> 'Ø18,8 +0/-0,3',
    # '11' + '+0,2' / '0' -> '11 +0,2/0') when upper/lower tolerance spans sit right of the base value.
    _uni_tok_re = re.compile(r"^[+-]?(?:0|\d+(?:[.,]\d+)?)$")
    for cand in list(candidates):
        btxt_u = str(cand.get("text") or "").strip()
        if not _bare_nom_re.match(btxt_u):
            continue
        bx_u, by_u, bw_u, bh_u = cand["bbox"]
        bcy_u = by_u + bh_u / 2.0
        # Collect small tolerance-sized tokens sitting directly to the right (allowing slight PDF overlap)
        r_tols = [
            tk for tk in sorted_all
            if tk is not cand
            and _uni_tok_re.match(str(tk.get("text") or "").strip())
            and tk["bbox"][3] <= max(24.0, 0.78 * bh_u)
            and (bx_u + 0.35 * bw_u) <= tk["bbox"][0] <= (bx_u + bw_u + max(18.0, 0.65 * bh_u))
            and (by_u - 10.0) <= (tk["bbox"][1] + tk["bbox"][3] / 2.0) <= (by_u + bh_u + 10.0)
        ]
        if len(r_tols) == 2:
            r_tols.sort(key=lambda t: t["bbox"][1])
            hi_t, lo_t = r_tols[0], r_tols[1]
            hi_s, lo_s = str(hi_t["text"]).strip(), str(lo_t["text"]).strip()
            # At least one must carry an explicit sign (+ or -) and they must be vertically stacked
            # Never mix a comma-decimal mm tolerance with a leading-dot inch tolerance (e.g. '-0,2' + '+.000')
            both_mixed_unit = (
                (_is_leading_dot_in_tol(hi_s) and _is_comma_mm_tol(lo_s))
                or (_is_leading_dot_in_tol(lo_s) and _is_comma_mm_tol(hi_s))
            )
            base_is_inch = bool(re.match(r"^[Ø⌀ø∅RC]?\s*\.\d+", btxt_u))
            tol_is_inch = _is_leading_dot_in_tol(hi_s) or _is_leading_dot_in_tol(lo_s)
            if (
                not both_mixed_unit
                and not (tol_is_inch and not base_is_inch and ("," in btxt_u or "." not in btxt_u))
                and (hi_s[0] in "+-" or lo_s[0] in "+-")
                and lo_t["bbox"][1] > hi_t["bbox"][1] + 0.35 * hi_t["bbox"][3]
                and abs((hi_t["bbox"][0] + hi_t["bbox"][2] / 2.0) - (lo_t["bbox"][0] + lo_t["bbox"][2] / 2.0)) <= max(28.0, 1.2 * max(hi_t["bbox"][2], lo_t["bbox"][2]))
            ):
                if hi_s == "0" and lo_s.startswith("-"):
                    hi_s = "+0"
                ux0 = min(bx_u, hi_t["bbox"][0], lo_t["bbox"][0])
                uy0 = min(by_u, hi_t["bbox"][1], lo_t["bbox"][1])
                ux1 = max(bx_u + bw_u, hi_t["bbox"][0] + hi_t["bbox"][2], lo_t["bbox"][0] + lo_t["bbox"][2])
                uy1 = max(by_u + bh_u, hi_t["bbox"][1] + hi_t["bbox"][3], lo_t["bbox"][1] + lo_t["bbox"][3])
                candidates.append(
                    {
                        "text": f"{btxt_u} {hi_s}/{lo_s}",
                        "bbox": [ux0, uy0, ux1 - ux0, uy1 - uy0],
                        "confidence": min(float(cand.get("confidence", 0.85)), float(hi_t.get("confidence", 0.85)), float(lo_t.get("confidence", 0.85))),
                        "source": cand.get("source", "ocr"),
                        "_priority_gdt": True,
                        "_sub_bboxes": [list(cand["bbox"][:4]), list(hi_t["bbox"][:4]), list(lo_t["bbox"][:4])],
                    }
                )

    # Merge diagonally or horizontally split R0./C0. prefix tokens (OCR splits rotated callouts at the decimal dot,
    # e.g. "RO" + "3" -> "R0.3", "RO" + "2MAX" -> "R0.2MAX", "CO." + "5" -> "C0.5")
    _rc_prefix_re = RC_PREFIX_RE
    _rc_tail_re = re.compile(r"^\.?(\d+(?:[.,]\d+)?)\s*(MAX|MIN|TYP)?$", re.I)
    consumed_rc_ids: set[int] = set()
    merged_rc_cands: list[dict[str, Any]] = []
    for p_tok in sorted_all:
        p_txt = str(p_tok.get("text") or "").strip()
        m_pre = _rc_prefix_re.match(p_txt)
        if not m_pre:
            continue
        px, py, pw, ph = [int(v) for v in p_tok["bbox"][:4]]
        p_right = px + pw
        p_cy = py + ph / 2.0
        best_tail: Optional[dict[str, Any]] = None
        best_tail_dist = float("inf")
        best_tail_m: Optional[re.Match[str]] = None
        for t_tok in sorted_all:
            if t_tok is p_tok or id(t_tok) in consumed_rc_ids:
                continue
            t_txt = str(t_tok.get("text") or "").strip()
            m_tail = _rc_tail_re.match(t_txt)
            if not m_tail:
                continue
            # Avoid bogus merges with unrelated bare multi-digit numbers far from the prefix
            if len(m_tail.group(1).replace(".", "").replace(",", "")) > 3 and not m_tail.group(2):
                continue
            tx, ty, tw, th = [int(v) for v in t_tok["bbox"][:4]]
            t_cy = ty + th / 2.0
            if tx <= px - 2:
                continue
            h_gap = tx - p_right
            v_gap = max(ty - (py + ph), py - (ty + th))
            if h_gap > max(20.0, 0.9 * max(pw, ph)) or h_gap < -max(24.0, 0.8 * pw):
                continue
            if v_gap > max(18.0, 0.9 * max(ph, th)):
                continue
            if abs(t_cy - p_cy) > max(42.0, 1.8 * max(ph, th)):
                continue
            dist_pt = math.hypot((tx + tw / 2.0) - (px + pw / 2.0), t_cy - p_cy)
            if dist_pt < best_tail_dist:
                best_tail_dist = dist_pt
                best_tail = t_tok
                best_tail_m = m_tail
        if best_tail is not None and best_tail_m is not None:
            tx, ty, tw, th = [int(v) for v in best_tail["bbox"][:4]]
            ux0 = min(px, tx)
            uy0 = min(py, ty)
            ux1 = max(px + pw, tx + tw)
            uy1 = max(py + ph, ty + th)
            prefix_ch = m_pre.group(1).upper()
            num_part = best_tail_m.group(1).replace(",", ".")
            suffix_part = f"{best_tail_m.group(2).upper()}" if best_tail_m.group(2) else ""
            # Restore dropped decimal point in "R0" + "3" -> "R0.3" or "R0" + "2MAX" -> "R0.2MAX"
            merged_txt = f"{prefix_ch}0.{num_part}{suffix_part}"
            merged_rc_cands.append(
                {
                    "text": merged_txt,
                    "bbox": [ux0, uy0, max(4, ux1 - ux0), max(4, uy1 - uy0)],
                    "confidence": min(float(p_tok.get("confidence", 0.85)), float(best_tail.get("confidence", 0.85))),
                    "source": p_tok.get("source", "ocr"),
                    "_priority_gdt": True,
                    "_sub_bboxes": [list(p_tok["bbox"][:4]), list(best_tail["bbox"][:4])],
                }
            )
            consumed_rc_ids.add(id(p_tok))
            consumed_rc_ids.add(id(best_tail))

    if merged_rc_cands:
        consumed_boxes = [sb for mc in merged_rc_cands for sb in mc.get("_sub_bboxes", [])]
        candidates = [
            c for c in candidates
            if not any(c.get("bbox") == cb and _rc_prefix_re.match(str(c.get("text") or "").strip()) or (c.get("bbox") == cb and _rc_tail_re.match(str(c.get("text") or "").strip())) for cb in consumed_boxes)
        ]
        candidates.extend(merged_rc_cands)

    # Sort priority GD&T/prefixed clusters first, then longer/wider callouts first
    candidates.sort(
        key=lambda c: (
            0 if c.get("_priority_gdt") else 1,
            -len(str(c.get("text") or "")),
            -(c["bbox"][2] * c["bbox"][3]),
            c["bbox"][1],
            c["bbox"][0],
        )
    )
    return candidates


def _is_mostly_letter_ocr_token(text: str) -> bool:
    """Return True for OCR-corrupted prose words containing stray digits (e.g. 'DESCR1PT10N', 'MATER1AL')."""
    s = str(text or "").strip()
    if not s:
        return False
    digits = sum(ch.isdigit() for ch in s)
    if digits == 0:
        return False
    alphas = sum(ch.isalpha() for ch in s)
    if alphas <= digits:
        return False
    # Preserve valid engineering codes like threads, fits, roughness, hardness, welds, sheet metal, DIN/ISO features
    if re.search(
        r"(?:^|\b)(?:M[Jj]?\d+(?:\.\d+)?(?:\s*[x×]|$)|Tr\d+|ACME|Rd\d+|Pg\d+|[HhGgKkMmNnPpRrSsJjFfEeDd]\d{1,2}(?:/[A-Za-z]{1,2}\d{1,2})?\b"
        r"|R(?:max|sm|mr|pk|vk|k|[aztqpmvkαΑ])?\s*\d|S[aqzpv]\s*\d|(?:RMS|AA)\s*\d|\d+\s*(?:HRC|HRB|HRA|HV\d*|HBW?|HSD)\b"
        r"|(?:THICKNESS|THK)\s*[:=]?\s*\d|(?:BSW|BSF|BSP|BSPP|BSPT|BA|UNC|UNF|UNEF|UNS|UNJ|UNR|UNM|NPT|NPTF|NPSC|NPSM|NPSL|PCD|DRILL|GAUGE|PLACES|ARC|CHORD|TAPER|SLOPE|DRAFT|MORSE|MT\d|CBORE|CSK|SLOT|KEYWAY|GROOVE|UNDERCUT|KNURL|BEND|WELD|FILLET|DIN\s*\d+|ISO\s*13715)\b)",
        s,
        re.I,
    ):
        return False
    if re.search(r"[±°Ø⌀ø∅]|(?:\d+\.\d+)", s) and digits >= 2 and not re.search(r"[A-Za-z]{4,}\d|\d[A-Za-z]{4,}", s):
        return False
    if re.search(r"[A-Za-z]\d+[A-Za-z]", s) and alphas >= 3:
        return True
    return alphas >= 2 * digits and alphas >= 4 and not re.search(
        r"\b(?:MM|CM|IN|MIN|MAX|TYP|REF|THRU|DEEP|DEPTH|UNC|UNF|UNEF|UNS|NPT|BSP|BSW|ISO)\b", s, re.I
    )


def _is_non_dimension_noise(text: str) -> bool:
    s = text.strip()
    if not s or len(s) > 64:
        return True
    if any(p.match(s) for p in _NON_DIM_PATTERNS):
        # Allow legitimate engineering standard feature callouts (ISO 13715 edge break, DIN 509/76/6885/471/472/82)
        if not re.match(r"^(?:ISO\s*13715\b|DIN\s*(?:509|76|6885|471|472|82)\b)", s, re.I):
            return True
    # Revision/grid delta markers (e.g. "C1", "C7", "C2BI", "B 1", "B2", "D01", "C01", "C03", "C5 B2", "D01 B11", "Ø01",
    # "17 KEY B05 D01", "Ø07 B04 14") and zero-padded fake integers ("006", "001")
    if re.fullmatch(
        r"[A-HJ-Z]0\d(?:\s+[A-Z]\d{1,2})?|[A-Z]\d\s+[A-Z]\d|[Ø⌀ø∅]0\d(?:\s+[A-Z]\d{1,2})?|0\d{1,4}",
        s,
        re.I,
    ):
        return True
    _parts_rev = s.split()
    if len(_parts_rev) >= 2 and any(re.fullmatch(r"[A-HJ-Z]0\d", pt, re.I) for pt in _parts_rev):
        if all(re.fullmatch(r"(?:[A-HJ-Z]0\d|[A-Z]\d{1,2}|[Ø⌀ø∅]0\d|\d{1,2}|KEY|SC|CC|SPC)", pt, re.I) for pt in _parts_rev):
            return True
    # PDF digital-signature timestamps & timezone offsets (e.g. "10:55:49 +03'00°")
    if re.search(r"\b\d{1,2}:\d{2}(?::\d{2})?\b|[+-]\d{2}'\d{2}", s):
        return True
    # Non-dimensional physical quantities from notes/specs (mass, weight, load, speed, pressure, duration)
    if re.search(r"\d\s*(?:kg|kgs|lb|lbs|oz|rpm|MPa|GPa|kN|N|hrs?|min|sec|mm2|cm2|cm³|mm³|°C|°F)\s*$", s, re.I):
        if not re.search(r"\b(?:MIN|MAX|DEEP|THRU|THROUGH)\s*$", s, re.I):
            return True
    if re.fullmatch(r"\d+(?:[.,]\d+)?\s*g", s, re.I):
        return True
    if not re.fullmatch(r"R\d+(?:[.,]\d+)?", s, re.I) and (_ZONE_DELTA_NOISE_RE.fullmatch(s) or _REVISION_MARKER_RE.fullmatch(s)):
        return True
    # Standalone quantity suffixes ("4 No.s", "2 No.s"), single digit + single letter OCR noise (e.g. "1L", "n5"),
    # bare quantity prefixes ("2X", "10X", "11X"), malformed double-dot/zero-decimal tolerance fragments ("..007", ".000"),
    # bare signed tolerance fragments ("+0.2", "-0.2", "0"), or standalone "@6 PLACES" count labels
    if re.fullmatch(
        r"\d+\s*no\.?'?s\.?|\d[A-Za-z]|[A-BD-LN-PQS-Z]\d|\d+\s*[xX×]|[+-]\s*(?:\d+(?:[.,]\d+)?|[.,]\d+)|0(?:[.,]0+)?|\.{2,}\d+|\.0+|@\s*\d{1,3}\s*(?:PLACES?|PLS\.?)",
        s,
        re.I,
    ):
        return True
    if _is_mostly_letter_ocr_token(s):
        return True
    # Pure alphabetic words without digits aren't dimensions
    if not any(ch.isdigit() for ch in s):
        return True
    # Multi-word prose sentence with spaces (>3 alphabetic words)
    alpha_words = re.findall(r"[A-Za-z]{3,}", s)
    if len(alpha_words) >= 3 and not ENGINEERING_KEYWORD_RE.search(s):
        return True
    return False


def _parse_dimension_with_hole_depth(
    text: str,
    *,
    default_unit: str = "mm",
    general_tolerance: Optional[GeneralToleranceLookup] = None,
) -> Optional[dict[str, Any]]:
    """Parse dimension while preserving inline hole diameter + depth metadata."""
    pdim = parse_dimension(text, default_unit=default_unit, general_tolerance=general_tolerance)
    note_str = str((pdim or {}).get("note") or "").lower()
    if pdim is not None and (pdim.get("depth") is not None or "unparsed suffix" not in note_str):
        return pdim

    m_hd = _HOLE_DEPTH_SPLIT_RE.match(text.strip())
    if m_hd:
        main_s = m_hd.group("main").strip(" /xX×,;:-")
        dep_s = re.sub(r"\bDP\.?\b", "DEPTH", m_hd.group("depth").strip(), flags=re.I)
        dep_s = re.sub(r"^((?:\d+(?:[.,]\d+)?|\.\d+))\s*DEPTH\b", r"\1 DEEP", dep_s, flags=re.I)
        if main_s and dep_s and re.search(r"\d", main_s):
            p_main = parse_dimension(main_s, default_unit=default_unit, general_tolerance=general_tolerance)
            if p_main is not None:
                p_dep = parse_dimension(dep_s, default_unit=p_main["unit"], general_tolerance=general_tolerance)
                if p_dep is not None and p_dep.get("nominal") is not None and float(p_dep["nominal"]) > 0.0:
                    merged = dict(p_main)
                    dep_val = round(float(p_dep["nominal"]), 4)
                    merged["depth"] = dep_val
                    merged["raw_text"] = text.strip()
                    if p_dep.get("tol_plus") is not None:
                        merged["depth_tol_plus"] = p_dep["tol_plus"]
                    if p_dep.get("tol_minus") is not None:
                        merged["depth_tol_minus"] = p_dep["tol_minus"]
                    if p_dep.get("needs_review"):
                        merged["needs_review"] = True
                    merged["confidence"] = round(min(float(merged.get("confidence", 0.9)), float(p_dep.get("confidence", 0.9))), 2)
                    dep_note = f"depth={dep_val:g} {p_dep['unit']}"
                    cur_note = str(merged.get("note") or "").strip()
                    if dep_note not in cur_note:
                        merged["note"] = f"{dep_note}; {cur_note}" if cur_note else dep_note
                    return merged
    return pdim


def _parse_frac_or_float(val_s: str) -> Optional[float]:
    s = str(val_s or "").strip().strip('"').strip("'")
    if "/" in s:
        parts = s.split("/", 1)
        try:
            den = float(parts[1])
            return round(float(parts[0]) / den, 6) if den != 0 else None
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def _extract_paragraph_callout_specs(
    text: str,
    *,
    default_unit: str = "mm",
    general_tolerance: Optional[GeneralToleranceLookup] = None,
) -> list[tuple[str, str, dict[str, Any]]]:
    """Extract embedded thread, PCD, hole-depth, and gauge-ball specs from multi-clause callout lines."""
    raw = str(text or "").strip()
    if not raw or not re.search(
        r"\b(?:DRILL|REAM|BORE|TAP|PCD|BSW|BSF|BSP|BSPP|BSPT|UNC|UNF|UNJ|UNR|NPT|MJ|TR|ACME|CBORE|C/?BORE|CSK|CSINK|C/?SINK|SF|SPOTFACE|SLOT|KEYWAY|GROOVE|UNDERCUT|HRC|HRB|HRA|HV\d*|HBW?|HSD|CASE\s+DEPTH|OVER)\b",
        raw,
        re.I,
    ):
        return []

    norm = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", raw)
    norm = re.sub(r"(?<=[\d°])\s*#\s*(?=\d+(?:[.,]\d+)?)", " ±", norm)
    norm = re.sub(r"\b(DRILL|REAM|BORE|TAP)\s+[nN]\s*(?=\d)", r"\1 Ø", norm, flags=re.I)
    norm = re.sub(r"\bTO\s+SU[I1]T\b", "TO SUIT", norm, flags=re.I)
    norm = re.sub(r"(?i)(\d+)\s*N[O0](?:'?\s*S)?\b", r"\1 NOS", norm)

    qty_para = 1
    m_qty_tail = re.search(r"(?:\s*[-/,]\s*|\s+)(\d+)\s*NOS?\.?\s*$", norm, re.I)
    if m_qty_tail:
        qty_para = int(m_qty_tail.group(1))
        norm = norm[:m_qty_tail.start()].strip()

    extracted: list[tuple[str, str, dict[str, Any]]] = []

    # 1. Imperial / Whitworth / Unified thread callouts inside prose (e.g. 'TO SUIT BSW 3/8"X5/8"')
    m_thr = re.search(
        r"\b(?P<std>BSW|BSP|BSPT|UNC|UNF|NPT)\s+(?P<dia>\d+(?:/\d+)?(?:\.\d+)?)\s*\"?"
        r"(?:\s*[xX×]\s*(?P<len>\d+(?:/\d+)?(?:\.\d+)?)\s*\"?)?",
        norm,
        re.I,
    )
    if m_thr:
        std_u = m_thr.group("std").upper()
        dia_s = m_thr.group("dia")
        len_s = m_thr.group("len")
        nom_v = _parse_frac_or_float(dia_s)
        len_v = _parse_frac_or_float(len_s) if len_s else None
        spec_lbl = f'{std_u} {dia_s}" x {len_s}"' if len_s else f'{std_u} {dia_s}"'
        if nom_v is not None:
            parsed_thr: dict[str, Any] = {
                "qty": qty_para,
                "type": "thread",
                "kind": "THREAD",
                "nominal": nom_v,
                "tol_plus": None,
                "tol_minus": None,
                "min": None,
                "max": None,
                "unit": "in" if ('"' in m_thr.group(0) or "/" in dia_s) else default_unit,
                "is_reference": False,
                "raw_text": raw,
                "confidence": 0.88,
                "needs_review": False,
                "note": f"extracted from callout ({std_u})",
                "thread_designation": spec_lbl,
                "depth": len_v,
            }
            extracted.append((_map_dimension_type_to_class(parsed_thr), spec_lbl, parsed_thr))

    # 2. Pitch Circle Diameter callouts (e.g. 'PCD 54±0.2')
    m_pcd = re.search(
        r"\bPCD\s*(?:Ø|DIA\.?)?\s*(?P<body>\d+(?:\.\d+)?(?:\s*[±+-]\s*\d+(?:\.\d+)?(?:\s*/\s*[+-]?\d+(?:\.\d+)?)?)?)",
        norm,
        re.I,
    )
    if m_pcd:
        pcd_body = re.sub(r"\s+", "", m_pcd.group("body"))
        p_pcd = _parse_dimension_with_hole_depth(
            f"Ø{pcd_body}",
            default_unit=default_unit,
            general_tolerance=general_tolerance,
        )
        if p_pcd is not None:
            p_pcd["qty"] = max(qty_para, int(p_pcd.get("qty") or 1))
            p_pcd["raw_text"] = raw
            cur_n = str(p_pcd.get("note") or "").strip()
            p_pcd["note"] = f"PCD; {cur_n}" if cur_n else "PCD"
            extracted.append((_map_dimension_type_to_class(p_pcd), f"PCD Ø{pcd_body}", p_pcd))

    # 3. Drill / Ream / Bore / Tap callouts (e.g. 'DRILL 9.5±0.1 X 18 DEEP')
    m_hole = re.search(
        r"\b(?P<verb>DRILL|REAM|BORE|TAP)\s+(?:Ø|DIA\.?)?\s*(?P<body>\d+(?:\.\d+)?(?:\s*[±+-]\s*\d+(?:\.\d+)?)?(?:\s*[xX×]\s*\d+(?:\.\d+)?\s*(?:DEEP|DEPTH|DP\.?))?(?:\s*(?:THRU|THROUGH))?)",
        norm,
        re.I,
    )
    if m_hole:
        verb_u = m_hole.group("verb").upper()
        hole_body = re.sub(r"\s+", " ", m_hole.group("body")).strip()
        cand_s = hole_body if verb_u == "TAP" else f"Ø{hole_body}"
        p_hole = _parse_dimension_with_hole_depth(
            cand_s,
            default_unit=default_unit,
            general_tolerance=general_tolerance,
        )
        if p_hole is not None:
            p_hole["qty"] = max(qty_para, int(p_hole.get("qty") or 1))
            p_hole["raw_text"] = raw
            cur_n = str(p_hole.get("note") or "").strip()
            p_hole["note"] = f"{verb_u}; {cur_n}" if cur_n else verb_u
            lbl = f"{verb_u} {cand_s}"
            extracted.append((_map_dimension_type_to_class(p_hole), lbl, p_hole))

    # 4. Gauge ball / pin diameter callouts (e.g. 'OVER 2.5±0.01 GAUGE BALL')
    m_gb = re.search(
        r"\bOVER\s+(?:Ø|DIA\.?)?\s*(?P<body>\d+(?:\.\d+)?(?:\s*[±+-]\s*\d+(?:\.\d+)?(?:\s*/\s*[+-]?\d+(?:\.\d+)?)?)?)\s+(?P<what>GAUGE\s+BALL|BALL|PIN|WIRES?)\b",
        norm,
        re.I,
    )
    if m_gb:
        gb_body = re.sub(r"\s+", "", m_gb.group("body"))
        what_u = re.sub(r"\s+", " ", m_gb.group("what")).upper()
        p_gb = _parse_dimension_with_hole_depth(
            f"Ø{gb_body}",
            default_unit=default_unit,
            general_tolerance=general_tolerance,
        )
        if p_gb is not None:
            p_gb["qty"] = max(qty_para, int(p_gb.get("qty") or 1))
            p_gb["raw_text"] = raw
            cur_n = str(p_gb.get("note") or "").strip()
            p_gb["note"] = f"OVER {what_u}; {cur_n}" if cur_n else f"OVER {what_u}"
            extracted.append((_map_dimension_type_to_class(p_gb), f"Ø{gb_body} ({what_u})", p_gb))

    # 5. Extended thread / hole feature / machining / hardness clauses inside multi-clause notes (strictly additive)
    _extra_clause_patterns = (
        r"\b(?:MJ|Tr|ACME|Rd|Pg|BSF|Rp|Rc)\s*\d+(?:\s*/\s*\d+|\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?(?:\s*[-–]\s*[0-9][A-Za-z](?:[0-9][A-Za-z])?)?",
        r"\b(?:CBORE|C/?BORE|CSK|CSINK|C/?SINK|SF|SPOT\s*FACE)\s*(?:Ø|DIA\.?)?\s*\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?\s*°?)?(?:\s*(?:[↓↧]|DEEP|DEPTH|DP\.?)\s*\d+(?:\.\d+)?)?",
        r"\b(?:SLOT|KEYWAY|GROOVE|UNDERCUT)\s*[:=]?\s*\d+(?:\.\d+)?(?:\s*[xX×]\s*\d+(?:\.\d+)?)?",
        r"\b\d+(?:\.\d+)?(?:\s*(?:[-–~]|TO)\s*\d+(?:\.\d+)?)?\s*(?:HRC|HRB|HRA|HV\d*|HBW?|HSD)\b",
        r"\bCASE\s+DEPTH\s*[:=]?\s*\d+(?:\.\d+)?(?:\s*(?:[-–~]|TO)\s*\d+(?:\.\d+)?)?\s*(?:mm|in)?",
    )
    seen_labels = {lbl.upper() for _, lbl, _ in extracted}
    for pat_ex in _extra_clause_patterns:
        for m_ex in re.finditer(pat_ex, norm, re.I):
            clause = m_ex.group(0).strip()
            if not clause or clause.upper() in seen_labels:
                continue
            p_ex_c = _parse_dimension_with_hole_depth(clause, default_unit=default_unit, general_tolerance=general_tolerance)
            if p_ex_c is not None:
                p_ex_c["qty"] = max(qty_para, int(p_ex_c.get("qty") or 1))
                p_ex_c["raw_text"] = raw
                extracted.append((_map_dimension_type_to_class(p_ex_c), clause, p_ex_c))
                seen_labels.add(clause.upper())

    return extracted


def _is_geometry_hallucinated_single_digit(gray: np.ndarray, bbox: Sequence[int | float], text: str) -> bool:
    """Detect CAD groove/corner geometry strokes misread as a bare single digit (e.g. '2')."""
    if not re.fullmatch(r"[1-9]", str(text or "").strip()):
        return False
    bx, by, bw, bh = [int(v) for v in bbox[:4]]
    if bw > 26 or bw < 4 or bh < 6:
        return False
    gh, gw = gray.shape[:2]
    pad = 12
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(gw, bx + bw + pad), min(gh, by + bh + pad)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    mask = (crop < 195).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl <= 1:
        return False
    in_x0, in_y0 = bx - x0, by - y0
    in_x1, in_y1 = in_x0 + bw, in_y0 + bh
    inner = labels[in_y0:in_y1, in_x0:in_x1]
    touching_ids = [
        int(v) for v in np.unique(inner)
        if v > 0 and int(stats[int(v), cv2.CC_STAT_AREA]) >= 8
    ]
    if not touching_ids:
        return False
    return any(
        int(stats[lid, cv2.CC_STAT_WIDTH]) >= bw + 20 or int(stats[lid, cv2.CC_STAT_HEIGHT]) >= bh + 20
        for lid in touching_ids
    )


_PROP_NOTICE_RE = CONFIDENTIAL_NOTICE_RE


def _collect_proprietary_notice_boxes(tokens: Sequence[dict[str, Any]]) -> list[list[int]]:
    """Detect bounding boxes of PROPRIETARY NOTICE / legal boilerplate blocks so they are excluded."""
    anchors: list[list[int]] = []
    for t in tokens:
        txt = str(t.get("text", "")).strip()
        tb = t.get("bbox")
        if not txt or not isinstance(tb, (list, tuple)) or len(tb) < 4:
            continue
        if _PROP_NOTICE_RE.search(txt):
            anchors.append([int(v) for v in tb[:4]])
    if not anchors:
        return []
    # Cluster nearby notice anchor lines into one box per notice block
    clusters: list[list[list[int]]] = []
    for ab in anchors:
        ax0, ay0, aw, ah = ab
        acx, acy = ax0 + aw / 2.0, ay0 + ah / 2.0
        placed = False
        for cl in clusters:
            cx0 = min(b[0] for b in cl)
            cy0 = min(b[1] for b in cl)
            cx1 = max(b[0] + b[2] for b in cl)
            cy1 = max(b[1] + b[3] for b in cl)
            if (cx0 - 220) <= acx <= (cx1 + 220) and (cy0 - 160) <= acy <= (cy1 + 220):
                cl.append(ab)
                placed = True
                break
        if not placed:
            clusters.append([ab])
    boxes: list[list[int]] = []
    for cl in clusters:
        x0 = min(b[0] for b in cl) - 60
        y0 = min(b[1] for b in cl) - 24
        x1 = max(b[0] + b[2] for b in cl) + 60
        y1 = max(b[1] + b[3] for b in cl) + 32
        boxes.append([max(0, x0), max(0, y0), max(1, x1 - max(0, x0)), max(1, y1 - max(0, y0))])
    return boxes


def _dashed_line_token_keys(tokens: Sequence[dict[str, Any]]) -> set[tuple[int, int, int, int]]:
    """Return bboxes of bare single-char stroke tokens forming collinear dashed/centerline runs (>=3 dashes)."""
    cands: list[tuple[tuple[int, int, int, int], float, float]] = []
    for t in tokens:
        txt = str(t.get("text", "")).strip()
        tb = t.get("bbox")
        if not tb or len(tb) < 4:
            continue
        bx, by, bw, bh = [int(v) for v in tb[:4]]
        if bw <= 24 and bh <= 26 and re.fullmatch(r"[1Il|0oO\-]", txt):
            cands.append(((bx, by, bw, bh), bx + bw / 2.0, by + bh / 2.0))
    if len(cands) < 3:
        return set()
    bad: set[tuple[int, int, int, int]] = set()
    n = len(cands)
    # Check vertical runs (same cx within 8px, y-gap <= 65px) and horizontal runs (same cy within 8px, x-gap <= 65px)
    for axis in (0, 1):
        adj: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            _, cxi, cyi = cands[i]
            for j in range(i + 1, n):
                _, cxj, cyj = cands[j]
                if axis == 0:
                    if abs(cxi - cxj) <= 8.0 and abs(cyi - cyj) <= 65.0:
                        adj[i].append(j)
                        adj[j].append(i)
                else:
                    if abs(cyi - cyj) <= 8.0 and abs(cxi - cxj) <= 65.0:
                        adj[i].append(j)
                        adj[j].append(i)
        seen = [False] * n
        for i in range(n):
            if seen[i] or not adj[i]:
                continue
            comp: list[int] = []
            stack = [i]
            seen[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(v)
            if len(comp) >= 3:
                for u in comp:
                    bad.add(cands[u][0])
    return bad


def _select_balloon_token(inner_tokens: Sequence[dict[str, Any]], radius: float) -> Optional[tuple[dict[str, Any], int | str]]:
    """Collapse overlapping multi-pass OCR tokens inside a balloon and validate single slot."""
    if not inner_tokens:
        return None

    # Group tokens by spatial overlap/proximity so duplicate OCR passes share one slot
    slots: list[list[dict[str, Any]]] = []
    for tok in inner_tokens:
        tx, ty, tw, th = tok["bbox"]
        tcx, tcy = tx + tw / 2.0, ty + th / 2.0
        placed = False
        for slot in slots:
            for s_tok in slot:
                sx, sy, sw, sh = s_tok["bbox"]
                scx, scy = sx + sw / 2.0, sy + sh / 2.0
                if (
                    _bbox_iou_xywh(tok["bbox"], s_tok["bbox"]) > 0.22
                    or math.hypot(tcx - scx, tcy - scy) <= max(10.0, 0.38 * radius)
                ):
                    slot.append(tok)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            slots.append([tok])

    if len(slots) != 1:
        # Filter to slots that actually contain at least one valid balloon number (ignoring 'KEY', 'SC', 'CC', 'C1' badges)
        valid_slots = [
            sl for sl in slots
            if any(
                (
                    re.sub(r"(?<=\d)\s+(?=\d)", "", re.sub(r"\s*-\s*", "-", str(t.get("text", "")).strip())) in _ENCLOSED_BALLOON_MAP
                    or _BALLOON_INT_RE.match(re.sub(r"(?<=\d)\s+(?=\d)", "", re.sub(r"\s*-\s*", "-", str(t.get("text", "")).strip())))
                )
                and not _REVISION_MARKER_RE.match(str(t.get("text", "")).strip())
                for t in sl
            )
        ]
        if len(valid_slots) != 1:
            return None
        slot = valid_slots[0]
    else:
        slot = slots[0]
    best_conf = max(float(t.get("confidence", 0.85)) for t in slot)
    # If an overlapping non-balloon dimension token (Ø/R/./±/°) competes strongly, this circle is part geometry
    for tok in slot:
        raw_s = str(tok.get("text", "")).strip()
        if any(ch in raw_s for ch in "Ø⌀ø∅±°.,/") and float(tok.get("confidence", 0.85)) >= 0.75 * best_conf:
            return None

    candidates: list[tuple[tuple[float, int, int], dict[str, Any], int | str]] = []
    for tok in slot:
        raw_orig = str(tok.get("text", "")).strip()
        if _REVISION_MARKER_RE.match(raw_orig):
            return None
        raw_t = re.sub(r"\s*-\s*", "-", raw_orig)
        raw_t = re.sub(r"(?<=\d)\s+(?=\d)", "", raw_t)
        b_num: Optional[int | str] = None
        if raw_t in _ENCLOSED_BALLOON_MAP:
            b_num = _ENCLOSED_BALLOON_MAP[raw_t]
        else:
            m = _BALLOON_INT_RE.match(raw_t)
            if m:
                b_num = _format_balloon_match(m)
        if b_num is not None:
            digits_only = re.sub(r"\D", "", raw_t)
            conf = float(tok.get("confidence", 0.85))
            # Downscaled OCR passes often drop trailing digits (e.g. '20' -> '2', '10' -> '6');
            # add a bounded multi-digit bonus while keeping high-confidence reads authoritative.
            score = conf + 0.04 * min(2, len(digits_only))
            area = int(tok["bbox"][2]) * int(tok["bbox"][3])
            candidates.append(((score, len(digits_only), area), {**tok, "text": raw_t}, b_num))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, chosen_tok, chosen_num = candidates[0]
    return chosen_tok, chosen_num


def _extract_pill_classification(
    pill_bbox: Sequence[int],
    tokens: Sequence[dict[str, Any]],
    pill_style: str = "hollow",
    legend: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    """Extract KEY / SC / CC classification from tokens inside/adjacent to a pill capsule or its style + legend."""
    px, py, pw, ph = [float(v) for v in pill_bbox[:4]]
    pcy = py + ph / 2.0
    for t in tokens:
        raw_s = str(t.get("text", "")).strip().upper()
        clean_s = re.sub(r"^[*米#\s]+|[*米#\s]+$", "", raw_s)
        if clean_s not in ("KEY", "SC", "CC", "SPC"):
            continue
        tx, ty, tw, th = [float(v) for v in t["bbox"][:4]]
        tcx, tcy = tx + tw / 2.0, ty + th / 2.0
        if abs(tcy - pcy) <= max(14.0, 0.75 * ph) and (px - 1.45 * pw) <= tcx <= (px + pw + 1.45 * pw):
            # Ignore legend rows where "CHARACTERISTIC" sits on the same line
            is_legend = any(
                "CHARACTERISTIC" in str(ot.get("text", "")).upper()
                and abs((ot["bbox"][1] + ot["bbox"][3] / 2.0) - tcy) <= max(14.0, 0.8 * ph)
                for ot in tokens
            )
            if not is_legend:
                return "KEY" if clean_s == "SPC" else clean_s

    style_map = (legend or {}).get("style_map") or {}
    if pill_style == "filled":
        return str(style_map.get("filled") or "KEY")
    if pill_style == "filled_endcaps" and style_map.get("filled_endcaps"):
        return str(style_map["filled_endcaps"])
    return None


def _extract_clean_pill_digit_crop(
    gray: np.ndarray,
    bbox: Sequence[int],
    style: str,
) -> tuple[Optional[np.ndarray], list[tuple[int, int, int, int, int]], list[tuple[int, int, int, int, int]], str]:
    """Extract, invert (if filled), border-clean, and contrast-normalize the interior digit crop of a pill."""
    px, py, pw, ph = [int(v) for v in bbox[:4]]
    H, W = gray.shape[:2]
    eff_style = style
    if eff_style == "hollow":
        x_trim = max(4, int(0.18 * ph))
    else:
        x_trim = max(4, int(0.34 * ph))
    if pw - 2 * x_trim < 14:
        x_trim = int(0.16 * pw)
    y_trim = max(2, int(0.08 * ph))
    x0, y0 = max(0, px + x_trim), max(0, py + y_trim)
    x1, y1 = min(W, px + pw - x_trim), min(H, py + ph - y_trim)
    patch = gray[y0:y1, x0:x1].copy()
    if patch.size == 0 or patch.shape[0] < 8 or patch.shape[1] < 10:
        return None, [], [], eff_style

    ph_p, pw_p = patch.shape[:2]
    mid_box = patch[int(0.15 * ph_p) : int(0.85 * ph_p), int(0.15 * pw_p) : int(0.85 * pw_p)]
    if eff_style == "filled" or (mid_box.size > 0 and float(np.mean(mid_box)) < 138.0):
        patch = 255 - patch
        eff_style = "filled"

    # Strip any remaining top/bottom capsule rails or left/right endcap walls
    while patch.shape[0] > 8 and float(np.mean(patch[0, :] < 180)) >= 0.45:
        patch = patch[1:, :]
    while patch.shape[0] > 8 and float(np.mean(patch[-1, :] < 180)) >= 0.45:
        patch = patch[:-1, :]
    while patch.shape[1] > 10 and float(np.mean(patch[:, 0] < 180)) >= 0.40:
        patch = patch[:, 1:]
    while patch.shape[1] > 10 and float(np.mean(patch[:, -1] < 180)) >= 0.40:
        patch = patch[:, :-1]

    ph_p, pw_p = patch.shape[:2]
    bg_level = float(np.percentile(patch, 85))
    p_min = float(np.min(patch))
    if bg_level - p_min < 8.0:
        return None, [], [], eff_style

    ink_margin = max(6.0, min(22.0, 0.22 * (bg_level - p_min)))
    thr = bg_level - ink_margin
    ink = (patch < thr).astype(np.uint8)
    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    clean = np.full_like(patch, 255)
    digit_comps: list[tuple[int, int, int, int, int]] = []
    hyphen_cands: list[tuple[int, int, int, int, int]] = []
    for k in range(1, num_l):
        cx, cy, cw, ch, area = [int(v) for v in stats[k]]
        if (cy == 0 or cy + ch == ph_p) and cw >= int(0.55 * pw_p):
            continue
        if (cx == 0 or cx + cw == pw_p) and ch >= int(0.75 * ph_p):
            continue
        if cw <= 2 and (cx <= 2 or cx + cw >= pw_p - 2):
            continue
        if area >= 2 and 1 <= ch <= max(6, int(0.27 * ph_p)) and cw >= max(3, int(1.6 * ch)):
            h_cy = cy + ch / 2.0
            if 0.28 * ph_p <= h_cy <= 0.72 * ph_p and 2 < cx and (cx + cw) < (pw_p - 2):
                hyphen_cands.append((cx, cy, cw, ch, area))
            continue
        if area < 4 or ch < max(4, int(0.18 * ph_p)):
            continue
        mask_k = lbls == k
        vals = patch[mask_k].astype(np.float32)
        rel = np.clip((vals - p_min) / max(10.0, (bg_level - p_min)), 0.0, 1.0)
        darkened = np.clip((rel ** 2.4) * 180.0, 0.0, 190.0).astype(np.uint8)
        clean[mask_k] = darkened
        digit_comps.append((cx, cy, cw, ch, area))

    if not digit_comps:
        return None, [], [], eff_style

    digit_comps.sort(key=lambda c: c[0])
    hyphen_comps: list[tuple[int, int, int, int, int]] = []
    if len(digit_comps) >= 2:
        d_left_x = digit_comps[0][0] + digit_comps[0][2]
        d_right_x = digit_comps[-1][0]
        for hc in hyphen_cands:
            hcx = hc[0] + hc[2] / 2.0
            if d_left_x - 2 <= hcx <= d_right_x + 2:
                hyphen_comps.append(hc)
                # Paint hyphen into clean image so OCR sees it too
                hx, hy, hw, hh, _ = hc
                clean[hy : hy + hh, hx : hx + hw] = 30

    all_c = digit_comps + hyphen_comps
    gx0 = max(0, min(c[0] for c in all_c) - 2)
    gy0 = max(0, min(c[1] for c in all_c) - 2)
    gx1 = min(pw_p, max(c[0] + c[2] for c in all_c) + 2)
    gy1 = min(ph_p, max(c[1] + c[3] for c in all_c) + 2)
    sub = clean[gy0:gy1, gx0:gx1]
    return sub, digit_comps, hyphen_comps, eff_style


def _normalize_rec_pill_text(raw_s: str, has_hyphen: bool = False) -> Optional[str]:
    """Normalize recognition-only text inside a confirmed pill contour into a valid balloon ID."""
    s = str(raw_s or "").strip()
    if not s:
        return None
    # Strip trailing/leading punctuation artifacts from pill edges
    s = s.strip(" .,:;~`'\"()[]{}<>）■●·—–_=")
    if not s:
        return None
    if s.upper() in ("KEY", "SC", "CC", "SPC", "REF", "MIN", "MAX", "TYP", "DIA", "RAD"):
        return None
    # Map common single-character digit confusions inside a numeric pill
    trans = str.maketrans({
        "I": "1",
        "l": "1",
        "|": "1",
        "!": "1",
        "O": "0",
        "o": "0",
        "Q": "0",
        "S": "5",
        "s": "5",
        "Z": "2",
        "z": "2",
    })
    s_tr = s.translate(trans)
    if _REVISION_MARKER_RE.match(s_tr):
        return None
    if has_hyphen:
        # e.g. '16 1' or '16-1' or '161' when a middle hyphen component exists between two digit groups
        m_sp = re.fullmatch(r"(\d{1,2})\s*[-—–\s]\s*(\d)", s_tr)
        if m_sp:
            return f"{m_sp.group(1)}-{m_sp.group(2)}"
        m_3d = re.fullmatch(r"(\d{2})(\d)", s_tr)
        if m_3d:
            return f"{m_3d.group(1)}-{m_3d.group(2)}"
    s_clean = re.sub(r"\s*[-—–]\s*", "-", s_tr)
    s_clean = re.sub(r"(?<=\d)\s+(?=\d)", "", s_clean)
    # Only allow trailing letter suffix (e.g. '3A', '25A') when raw text already begins with a digit
    m_b = _BALLOON_INT_RE.match(s_clean)
    if m_b and not _REVISION_MARKER_RE.match(s_clean):
        if m_b.group(3) and not s[0].isdigit():
            return None
        return s_clean
    return None


def _resolve_pill_balloon_number(
    gray: np.ndarray,
    pill: dict[str, Any],
    inner_tokens: list[dict[str, Any]],
    all_tokens: Sequence[dict[str, Any]],
    *,
    allow_crop_ocr: bool = True,
) -> Optional[tuple[dict[str, Any], int | str, str]]:
    """Resolve balloon number inside a pill contour using vector tokens or recognition-only interior crop OCR."""
    pb = pill["bbox"]
    px, py, pw, ph = [int(v) for v in pb[:4]]
    # Basic dimensions or numeric callouts enclosed in rectangles/boxes (e.g. "[ 3.0 ]")
    # must never be treated as balloon pills.
    for tok in inner_tokens:
        ttxt = str(tok.get("text", "")).strip()
        if re.search(r"\d+[.,]\d+|[Ø⌀ø∅°±]|x\s*\d+", ttxt, re.IGNORECASE):
            return None

    pill_style = str(pill.get("style") or "hollow")
    has_pdf_tokens = any(t.get("source") == "pymupdf" for t in inner_tokens)
    selected = _select_balloon_token(inner_tokens, pill["ry"]) if has_pdf_tokens else None

    if pw < 18 or ph < 12:
        if selected is None:
            selected = _select_balloon_token(inner_tokens, pill["ry"])
        if selected is None:
            return None
        return selected[0], selected[1], pill_style

    norm_sub, digit_comps, hyphen_comps, pill_style = _extract_clean_pill_digit_crop(gray, pb, pill_style)

    one_bars: list[tuple[int, int, int, int, int]] = []
    other_glyphs: list[tuple[int, int, int, int, int]] = []
    for cx, cy, cw_c, ch_c, area in digit_comps:
        aspect_c = cw_c / float(max(1, ch_c))
        fill_c = area / float(max(1, cw_c * ch_c))
        if 1 <= cw_c <= max(5, int(0.14 * ph)) and aspect_c <= 0.30 and fill_c >= 0.65:
            one_bars.append((cx, cy, cw_c, ch_c, area))
        else:
            other_glyphs.append((cx, cy, cw_c, ch_c, area))
    one_bars.sort(key=lambda c: c[0])
    other_glyphs.sort(key=lambda c: c[0])
    has_hyphen = len(hyphen_comps) > 0

    # D.1: On the raster path (or if PDF text layer missed a pill), read from the interior crop using recognition model ONLY
    should_crop_ocr = (not has_pdf_tokens) or (selected is None and (allow_crop_ocr or pill_style == "filled" or len(all_tokens) < 15))
    if selected is None and should_crop_ocr and norm_sub is not None and norm_sub.size > 0:
        try:
            from inspection.ingest import _run_rapidocr_rec_only

            best_txt: Optional[str] = None
            best_score = 0.0
            best_raw_conf = 0.0
            max_dc_h = max((c[3] for c in digit_comps), default=0)
            full_h_digits = [c for c in digit_comps if c[3] >= max(5, int(0.65 * max_dc_h))]
            # Prefer clean un-eroded upscaled crops (prevents closing loops on '4'/'5'/'33'), plus eroded fallback
            cand_crops: list[np.ndarray] = []
            for scale_f in (4.0, 3.0, 2.5):
                up = cv2.resize(norm_sub, None, fx=scale_f, fy=scale_f, interpolation=cv2.INTER_CUBIC)
                cand_crops.append(up)
                if scale_f in (2.5, 3.0):
                    cand_crops.append(cv2.erode(up, np.ones((2, 2), np.uint8), iterations=1))
            # Also include raw un-darkened grayscale interior crop to preserve thin anti-aliased strokes (e.g. '4', '5', '3')
            H_g, W_g = gray.shape[:2]
            raw_xt = max(10, int(0.50 * ph)) if pill_style == "filled_endcaps" else max(4, int(0.32 * ph))
            if pw - 2 * raw_xt < 12:
                raw_xt = int(0.18 * pw)
            raw_in = gray[max(0, py + 2) : min(H_g, py + ph - 2), max(0, px + raw_xt) : min(W_g, px + pw - raw_xt)]
            if raw_in.size > 0 and raw_in.shape[0] >= 8 and raw_in.shape[1] >= 10:
                if pill_style == "filled":
                    raw_in = 255 - raw_in
                cand_crops.append(cv2.resize(raw_in, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC))

            for cand_im in cand_crops:
                pad = cv2.copyMakeBorder(cand_im, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=255)
                rec_res = _run_rapidocr_rec_only(pad)
                for r_txt, r_conf in rec_res:
                    norm_t = _normalize_rec_pill_text(r_txt, has_hyphen=has_hyphen)
                    if norm_t is not None:
                        n_digits = len(re.sub(r"\D", "", norm_t))
                        # Strongly prefer multi-digit read when 2+ full-height digit components exist (e.g. '33' over '3')
                        if len(full_h_digits) >= 2 and n_digits >= 2:
                            bonus = 0.22
                        elif len(digit_comps) >= 2 and n_digits >= 2:
                            bonus = 0.08
                        else:
                            bonus = 0.0
                        # Slight penalty when a raw crop read had leading/trailing bracket junk like '[5' or '[3'
                        raw_clean_s = str(r_txt or "").strip()
                        if raw_clean_s != norm_t and not raw_clean_s.isdigit():
                            bonus -= 0.03
                        sc = r_conf + bonus
                        if sc > best_score:
                            best_score = sc
                            best_raw_conf = float(r_conf)
                            best_txt = norm_t
                if best_txt is not None and best_raw_conf >= 0.88 and (len(full_h_digits) < 2 or len(re.sub(r"\D", "", best_txt)) >= 2):
                    break

            if best_txt is not None and best_raw_conf >= 0.45:
                m_b = _BALLOON_INT_RE.match(best_txt)
                if m_b:
                    b_val: int | str = _format_balloon_match(m_b)
                    tok_rec = {
                        "text": best_txt,
                        "bbox": [px + 2, py + 2, max(4, pw - 4), max(4, ph - 4)],
                        "confidence": round(min(0.999, best_raw_conf), 4),
                        "source": "rapidocr_rec_crop",
                    }
                    selected = (tok_rec, b_val)
        except Exception:
            pass

    # Connected-component vertical-bar '1' / '11' recovery when CRNN output is non-numeric or very low-conf on thin 1px bars
    if selected is None and should_crop_ocr:
        if len(one_bars) == 1 and len(other_glyphs) == 0:
            tok_1 = {"text": "1", "bbox": [px + 2, py + 2, max(4, pw - 4), max(4, ph - 4)], "confidence": 0.88, "source": "rapidocr_rec_crop"}
            selected = (tok_1, 1)
        elif len(one_bars) == 2 and len(other_glyphs) == 0 and abs(one_bars[0][1] - one_bars[1][1]) <= 6:
            tok_11 = {"text": "11", "bbox": [px + 2, py + 2, max(4, pw - 4), max(4, ph - 4)], "confidence": 0.88, "source": "rapidocr_rec_crop"}
            selected = (tok_11, 11)

    # Fallback to inner_tokens if still None (e.g. synthetic unit tests with blank white gray image and mock OCR tokens)
    if selected is None and inner_tokens:
        selected = _select_balloon_token(inner_tokens, pill["ry"])

    if selected is None:
        return None

    chosen_tok, b_num = selected
    b_str = str(b_num)

    # Disambiguate '11' vs '17': thin '7' with a horizontal top bar & slanted stem is frequently misread as '1'
    if b_str == "11" and len(one_bars) == 1 and len(other_glyphs) == 1 and norm_sub is not None:
        c7_x, c7_y, c7_w, c7_h, c7_area = other_glyphs[0]
        if one_bars[0][0] < c7_x and c7_w >= 5 and (c7_area / float(max(1, c7_w * c7_h))) <= 0.72:
            # Verify component crop inside norm_sub has a wider top bar shifting left toward bottom
            # Note: digit_comps coords are in patch space; find glyph bbox inside norm_sub directly
            sub_bin = (norm_sub < 180).astype(np.uint8)
            n_sl, _, sl_stats, _ = cv2.connectedComponentsWithStats(sub_bin, connectivity=8)
            sl_boxes = sorted(
                [(int(sl_stats[k][0]), int(sl_stats[k][1]), int(sl_stats[k][2]), int(sl_stats[k][3]), int(sl_stats[k][4]))
                 for k in range(1, n_sl) if sl_stats[k][4] >= 6 and sl_stats[k][3] >= max(5, int(0.55 * norm_sub.shape[0]))],
                key=lambda c: c[0],
            )
            if len(sl_boxes) == 2:
                rx0, ry0, rw0, rh0, _ = sl_boxes[1]
                g7 = sub_bin[ry0 : ry0 + rh0, rx0 : rx0 + rw0]
                if g7.shape[0] >= 7 and g7.shape[1] >= 5:
                    top_band = g7[: max(2, rh0 // 4), :]
                    mid_band = g7[rh0 // 3 : max(rh0 // 3 + 2, (2 * rh0) // 3), :]
                    top_span = float(np.max(np.sum(top_band, axis=1)))
                    mid_mean = float(np.mean(np.sum(mid_band, axis=1)))
                    top_right_ink = int(np.sum(top_band[:, rw0 // 2 :]))
                    bot_right_ink = int(np.sum(g7[max(0, rh0 - max(2, rh0 // 4)) :, max(0, rw0 - max(1, rw0 // 3)) :]))
                    if top_span >= max(4.0, 1.45 * mid_mean) and top_right_ink >= 3 and bot_right_ink <= 1:
                        b_num = 17
                        chosen_tok = {**chosen_tok, "text": "17", "confidence": min(0.92, float(chosen_tok.get("confidence", 0.85)))}
                        b_str = "17"

    # Case C: Left vertical '1' bar + single right digit d ('0'..'9') where OCR missed the leading '1', or two '1' bars read as single '1'
    if b_str == "1" and len(one_bars) == 2 and len(other_glyphs) == 0 and abs(one_bars[0][1] - one_bars[1][1]) <= 6:
        b_num = 11
        chosen_tok = {**chosen_tok, "text": "11"}
        b_str = "11"
    elif len(b_str) == 1 and b_str.isdigit() and len(one_bars) == 1 and len(other_glyphs) == 1:
        if one_bars[0][0] + one_bars[0][2] <= other_glyphs[0][0] + 2:
            b_num = int("1" + b_str)
            chosen_tok = {**chosen_tok, "text": str(b_num)}
            b_str = str(b_num)
    elif (
        has_hyphen
        and "-" not in b_str
        and len(b_str) == 3
        and b_str.isdigit()
        and len(digit_comps) >= 2
    ):
        b_num = f"{b_str[:2]}-{b_str[2:]}"
        chosen_tok = {**chosen_tok, "text": b_num}
        b_str = str(b_num)

    # Case D: Disambiguate single-digit '6' vs '9' inside a horizontal pill using upright ink loop position
    if b_str in ("6", "9") and len(other_glyphs) == 1 and len(one_bars) == 0 and pw >= 1.4 * ph and norm_sub is not None:
        sub_ink = (norm_sub < 180).astype(np.uint8)
        gh_g, gw_g = sub_ink.shape[:2]
        if gh_g >= 8 and gw_g >= 5:
            tr_ink = float(np.mean(sub_ink[max(1, int(0.15 * gh_g)) : max(2, int(0.45 * gh_g)), max(0, int(0.55 * gw_g)) :]))
            bl_ink = float(np.mean(sub_ink[max(1, int(0.55 * gh_g)) : max(2, int(0.85 * gh_g)), : max(1, int(0.45 * gw_g))]))
            if bl_ink > tr_ink + 0.08 and b_str != "6":
                b_num = 6
                chosen_tok = {**chosen_tok, "text": "6"}
            elif tr_ink > bl_ink + 0.08 and b_str != "9":
                b_num = 9
                chosen_tok = {**chosen_tok, "text": "9"}

    return chosen_tok, b_num, pill_style


def _is_in_sheet_border_zone(
    bbox: Sequence[float],
    text: str,
    gray_shape: tuple[int, int],
    sheet_border: Optional[Sequence[int]],
    views: Sequence[dict[str, Any]],
    tokens: Sequence[dict[str, Any]] = (),
    inner_frames: Sequence[Sequence[float]] = (),
    *,
    is_confirmed_pill: bool = False,
) -> bool:
    """Return True for frame-zone labels, including sequential numeric grids, near the sheet border."""
    marker_text = text.strip().upper()
    is_zone_marker = bool(_BORDER_ZONE_MARKER_RE.fullmatch(marker_text))
    is_multi_digit = bool(re.fullmatch(r"\d{2,3}", marker_text))
    if not is_zone_marker and not is_multi_digit:
        return False

    cx_b = bbox[0] + bbox[2] / 2.0
    cy_b = bbox[1] + bbox[3] / 2.0
    sh_h, sh_w = gray_shape
    in_view = any(
        _bbox_contains_center(v["bbox"], bbox)
        for v in views
        if isinstance(v.get("bbox"), (list, tuple))
    )

    # Keep a wider frame band for grid labels, which are commonly printed just inside the sheet frame.
    strict_outer_edge = (
        cx_b < max(18.0, 0.020 * sh_w)
        or cx_b > sh_w - max(18.0, 0.020 * sh_w)
        or cy_b < max(18.0, 0.025 * sh_h)
        or cy_b > sh_h - max(18.0, 0.025 * sh_h)
        or bbox[0] <= 6
        or bbox[1] <= 6
        or (bbox[0] + bbox[2]) >= (sh_w - 6)
        or (bbox[1] + bbox[3]) >= (sh_h - 6)
    )
    # Confirmed stadium-pill balloon contours are NEVER sheet border zone rulers (which are bare characters
    # between outer frame ticks). Only reject a confirmed pill if it sits strictly outside the outer sheet margin.
    if is_confirmed_pill:
        if strict_outer_edge:
            return True
        if sheet_border and len(sheet_border) >= 4:
            sx_p, sy_p, sw_p, sh_p = [float(v) for v in sheet_border[:4]]
            if sw_p > 0.55 * sh_w and sh_p > 0.55 * sh_h:
                if cx_b < sx_p - 2.0 or cx_b > sx_p + sw_p + 2.0 or cy_b < sy_p - 2.0 or cy_b > sy_p + sh_p + 2.0:
                    return True
        return False

    # Outer image-edge strip fallback
    in_image_edge = (
        cx_b < max(16.0, 0.04 * sh_w)
        or cx_b > sh_w - max(16.0, 0.04 * sh_w)
        or cy_b < max(16.0, 0.04 * sh_h)
        or cy_b > sh_h - max(16.0, 0.04 * sh_h)
    )

    # Check if token actually sits near the sheet perimeter or an inner frame border BEFORE running zone-ruler peer check
    # (prevents interior vertically-aligned balloon columns like 1..24 at x=330/1730/2710 from ever being mistaken for border rulers!)
    near_outer_perimeter = (
        cx_b <= max(36.0, 0.055 * sh_w)
        or cx_b >= sh_w - max(36.0, 0.055 * sh_w)
        or cy_b <= max(36.0, 0.055 * sh_h)
        or cy_b >= sh_h - max(36.0, 0.055 * sh_h)
    )
    if not near_outer_perimeter and sheet_border and len(sheet_border) >= 4:
        sx_r, sy_r, sw_r, sh_r = [float(v) for v in sheet_border[:4]]
        if sw_r > 0 and sh_r > 0:
            pad_xr = max(24.0, 0.045 * sw_r)
            pad_yr = max(24.0, 0.045 * sh_r)
            if (
                cx_b <= sx_r + pad_xr
                or cx_b >= sx_r + sw_r - pad_xr
                or cy_b <= sy_r + pad_yr
                or cy_b >= sy_r + sh_r - pad_yr
            ):
                near_outer_perimeter = True
    if not near_outer_perimeter and inner_frames:
        for frame in inner_frames:
            if len(frame) < 4:
                continue
            fx, fy, fw, fh = [float(v) for v in frame[:4]]
            if fw <= 0 or fh <= 0:
                continue
            f_strip = max(24.0, 0.03 * min(fw, fh))
            if (
                (fy - f_strip <= cy_b <= fy + fh + f_strip and (abs(cx_b - fx) <= f_strip or abs(cx_b - (fx + fw)) <= f_strip))
                or (fx - f_strip <= cx_b <= fx + fw + f_strip and (abs(cy_b - fy) <= f_strip or abs(cy_b - (fy + fh)) <= f_strip))
            ):
                near_outer_perimeter = True
                break

    # Universal zone-ruler check: >=4 single-token zone labels aligned on the same perimeter row/col spanning >=32% of sheet
    if is_zone_marker and near_outer_perimeter and not in_view and tokens:
        row_peers = 0
        col_peers = 0
        row_xs: list[float] = []
        col_ys: list[float] = []
        for tk in tokens:
            tt = str(tk.get("text", "")).strip().upper()
            tb = tk.get("bbox")
            if not tb or len(tb) < 4 or not _BORDER_ZONE_MARKER_RE.fullmatch(tt):
                continue
            tcx = float(tb[0]) + float(tb[2]) / 2.0
            tcy = float(tb[1]) + float(tb[3]) / 2.0
            if abs(tcy - cy_b) <= max(8.0, 0.5 * float(bbox[3])):
                row_peers += 1
                row_xs.append(tcx)
            if abs(tcx - cx_b) <= max(8.0, 0.5 * float(bbox[2])):
                col_peers += 1
                col_ys.append(tcy)
        if row_peers >= 4 and row_xs and (max(row_xs) - min(row_xs)) >= 0.32 * sh_w:
            return True
        if col_peers >= 4 and col_ys and (max(col_ys) - min(col_ys)) >= 0.32 * sh_h:
            return True

    border_edges: list[tuple[str, float, float, float]] = []
    has_valid_sheet_border = False
    near_frame_line = False
    sx, sy, sw, sh = 0.0, 0.0, float(sh_w), float(sh_h)
    if sheet_border and len(sheet_border) >= 4:
        sx, sy, sw, sh = [float(v) for v in sheet_border[:4]]
        if sw > 0 and sh > 0:
            has_valid_sheet_border = True
            pad_x = max(16.0, 0.04 * sw)
            pad_y = max(16.0, 0.04 * sh)
            frame_tolerance = max(18.0, 0.025 * min(sh_w, sh_h))
            near_frame_line = (
                abs(cx_b - sx) <= frame_tolerance
                or abs(cx_b - (sx + sw)) <= frame_tolerance
                or abs(cy_b - sy) <= frame_tolerance
                or abs(cy_b - (sy + sh)) <= frame_tolerance
            )
            outside_border = (
                cx_b < sx + 2.0
                or cx_b > sx + sw - 2.0
                or cy_b < sy + 2.0
                or cy_b > sy + sh - 2.0
            )
            in_border_strip = (
                cx_b <= sx + pad_x
                or cx_b >= sx + sw - pad_x
                or cy_b <= sy + pad_y
                or cy_b >= sy + sh - pad_y
            )
            if cx_b <= sx + pad_x:
                border_edges.append(("left", sx + pad_x, sy, sh))
            if cx_b >= sx + sw - pad_x:
                border_edges.append(("right", sx + sw - pad_x, sy, sh))
            if cy_b <= sy + pad_y:
                border_edges.append(("top", sy + pad_y, sx, sw))
            if cy_b >= sy + sh - pad_y:
                border_edges.append(("bottom", sy + sh - pad_y, sx, sw))
            in_border = outside_border or in_border_strip or in_image_edge
        else:
            in_border = in_image_edge
    else:
        in_border = in_image_edge
        fallback_x = max(16.0, 0.04 * sh_w)
        fallback_y = max(16.0, 0.04 * sh_h)
        if cx_b <= fallback_x:
            border_edges.append(("left", fallback_x, 0.0, float(sh_h)))
        if cx_b >= sh_w - fallback_x:
            border_edges.append(("right", sh_w - fallback_x, 0.0, float(sh_h)))
        if cy_b <= fallback_y:
            border_edges.append(("top", fallback_y, 0.0, float(sh_w)))
        if cy_b >= sh_h - fallback_y:
            border_edges.append(("bottom", sh_h - fallback_y, 0.0, float(sh_w)))

    inner_border_band = False
    for frame in inner_frames:
        if len(frame) < 4:
            continue
        fx, fy, fw, fh = [float(v) for v in frame[:4]]
        if fw <= 0 or fh <= 0:
            continue
        frame_strip = max(24.0, 0.025 * min(fw, fh))
        within_vertical_span = fy - frame_strip <= cy_b <= fy + fh + frame_strip
        within_horizontal_span = fx - frame_strip <= cx_b <= fx + fw + frame_strip
        if within_vertical_span and abs(cx_b - fx) <= frame_strip:
            border_edges.append(("left", fx + frame_strip, fy, fh))
            near_frame_line = True
            inner_border_band = True
        if within_vertical_span and abs(cx_b - (fx + fw)) <= frame_strip:
            border_edges.append(("right", fx + fw - frame_strip, fy, fh))
            near_frame_line = True
            inner_border_band = True
        if within_horizontal_span and abs(cy_b - fy) <= frame_strip:
            border_edges.append(("top", fy + frame_strip, fx, fw))
            near_frame_line = True
            inner_border_band = True
        if within_horizontal_span and abs(cy_b - (fy + fh)) <= frame_strip:
            border_edges.append(("bottom", fy + fh - frame_strip, fx, fw))
            near_frame_line = True
            inner_border_band = True
    if inner_border_band:
        in_border = True

    if is_multi_digit and not is_zone_marker:
        if not tokens or (in_view and not near_frame_line) or not in_border or not border_edges:
            return False
        for edge, _, _, edge_length in border_edges:
            cross_limit = max(14.0, 0.012 * min(sh_w, sh_h))
            for token in tokens:
                token_text = str(token.get("text", "")).strip().upper()
                token_bbox = token.get("bbox")
                if (
                    not _BORDER_ZONE_MARKER_RE.fullmatch(token_text)
                    or not isinstance(token_bbox, (list, tuple))
                    or len(token_bbox) < 4
                    or not _is_in_sheet_border_zone(
                        token_bbox,
                        token_text,
                        gray_shape,
                        sheet_border,
                        views,
                        inner_frames=inner_frames,
                    )
                ):
                    continue
                tx, ty, tw, th = [float(v) for v in token_bbox[:4]]
                tcx, tcy = tx + tw / 2.0, ty + th / 2.0
                along_limit = max(28.0, 0.020 * edge_length)
                cross_limit = max(14.0, 0.012 * min(sh_w, sh_h))
                if edge in ("top", "bottom"):
                    aligned = abs(cy_b - tcy) <= cross_limit
                    nearby = abs(cx_b - tcx) <= along_limit
                else:
                    aligned = abs(cx_b - tcx) <= cross_limit
                    nearby = abs(cy_b - tcy) <= along_limit
                if aligned and nearby:
                    return True
            # Some drawing standards use long numeric grid sequences (for example 40–47)
            # instead of restarting the border coordinates at 1.
            edge_tokens: list[tuple[float, int, float]] = []
            for token in tokens:
                token_text = str(token.get("text", "")).strip()
                token_bbox = token.get("bbox")
                if (
                    not re.fullmatch(r"\d{2,3}", token_text)
                    or not isinstance(token_bbox, (list, tuple))
                    or len(token_bbox) < 4
                ):
                    continue
                tx, ty, tw, th = [float(v) for v in token_bbox[:4]]
                tcx, tcy = tx + tw / 2.0, ty + th / 2.0
                if edge in ("top", "bottom"):
                    aligned = abs(cy_b - tcy) <= cross_limit
                    position, orthogonal_size = tcx, th
                else:
                    aligned = abs(cx_b - tcx) <= cross_limit
                    position, orthogonal_size = tcy, tw
                if not aligned:
                    continue
                if edge in ("top", "bottom") and not (sx <= position <= sx + sw):
                    continue
                if edge in ("left", "right") and not (sy <= position <= sy + sh):
                    continue
                edge_tokens.append((position, int(token_text), orthogonal_size))

            edge_tokens.sort(key=lambda entry: entry[0])
            candidate_position = cx_b if edge in ("top", "bottom") else cy_b
            candidate_size = bbox[2] if edge in ("top", "bottom") else bbox[3]
            candidate_is_sequence_member = False
            for start in range(max(0, len(edge_tokens) - 2)):
                window = edge_tokens[start : start + 3]
                values = [entry[1] for entry in window]
                value_steps = [values[i + 1] - values[i] for i in range(2)]
                if value_steps[0] not in (-1, 1) or value_steps[1] != value_steps[0]:
                    continue
                positions = [entry[0] for entry in window]
                gaps = [positions[i + 1] - positions[i] for i in range(2)]
                if min(gaps) <= 0 or max(gaps) > 2.5 * min(gaps):
                    continue
                if any(
                    value == int(marker_text)
                    and abs(position - candidate_position) <= max(8.0, 0.75 * max(size, candidate_size))
                    for position, value, size in window
                ):
                    candidate_is_sequence_member = True
                    break
            if candidate_is_sequence_member:
                return True
        return False

    if strict_outer_edge:
        return True

    # Never suppress markers strictly enclosed inside a segmented view's geometry bbox
    if in_view:
        return is_zone_marker and near_frame_line

    return in_border if has_valid_sheet_border else (in_image_edge if views else False)


def _map_dimension_type_to_class(parsed_dim: dict[str, Any]) -> str:
    dtype = str(parsed_dim.get("type", "linear")).lower()
    sub_type = str(parsed_dim.get("sub_type", "")).lower()
    if sub_type in ("surface_finish", "roughness"):
        return "surface_finish"
    if sub_type in ("spherical_diameter", "counterbore", "countersink", "spotface"):
        return "diameter_dim"
    if sub_type in ("spherical_radius", "controlled_radius"):
        return "radius_dim"
    if sub_type in ("edge_break",):
        return "chamfer_dim"
    if sub_type in ("dms_angle", "taper", "slope", "morse_taper", "draft_angle", "sheet_metal_bend"):
        return "angle_dim"
    mapping = {
        "linear": "linear_dim",
        "depth": "linear_dim",
        "diameter": "diameter_dim",
        "thread": "diameter_dim",
        "radius": "radius_dim",
        "angle": "angle_dim",
        "chamfer": "chamfer_dim",
    }
    return mapping.get(dtype, "linear_dim")


def _split_fused_callouts(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split fused multi-callout PDF tokens (e.g. 'R.38 Ø.4', 'Ø11 R25', 'R.25 R.27', 'N8 38')
    and clean stray leader-tail prefixes ('-Q 3 THRU' -> 'Ø3 THRU', '-4X 7' -> '4X 7', '6Thru' -> '6 THRU').
    """
    _fused_pair_re = re.compile(
        r"^((?:S?Ø|⌀|ø|∅|SR|CR|R)\s*(?:\d+(?:[.,]\d+)?|[.,]\d+))"
        r"\s+"
        r"((?:S?Ø|⌀|ø|∅|SR|CR|R)\s*(?:\d+(?:[.,]\d+)?|[.,]\d+).*)$",
        re.I,
    )
    _dash_fused_re = re.compile(
        r"^(?:[—–-]\s*)?((?:S?[Ø0R]|⌀|ø|∅|SR|CR)?\s*(?:\d+(?:[.,]\d+)?|[.,]\d+))"
        r"\s*[—–]+\s*"
        r"((?:S[Ø0R]|Ø|⌀|ø|∅|SR|CR|R)\s*(?:\d+(?:[.,]\d+)?|[.,]\d+).*)$",
        re.I,
    )
    _glued_n_re = re.compile(r"^(N(?:1[0-2]|[1-9]))\s+(\d+(?:[.,]\d+)?(?:\s*±\s*\d+(?:[.,]\d+)?)?)$", re.I)
    out: list[dict[str, Any]] = []
    for c in candidates:
        txt = str(c.get("text") or "").strip()
        if not txt:
            out.append(c)
            continue
        # Clean stray leader-tail dash before Q/qty/R/C (e.g. '-Q 3 THRU', '-4X 7', '-10X C 0.5', '-3X R 1.5')
        cleaned = re.sub(r"^-\s*Q\s*(?=\d|\.\d)", "Ø", txt)
        cleaned = re.sub(r"^-\s*(?=\d+\s*[xX×]\s)", "", cleaned)
        cleaned = re.sub(r"^(\d+)(Thru|Through)\b", r"\1 \2", cleaned, flags=re.I)
        if cleaned != txt:
            c = dict(c)
            c["text"] = cleaned
            txt = cleaned
        m_n = _glued_n_re.match(txt)
        if m_n:
            x, y, w, h = [int(v) for v in c["bbox"][:4]]
            s1, s2 = m_n.group(1), m_n.group(2)
            frac = max(0.25, min(0.75, len(s1) / max(1, len(txt))))
            w1 = max(8, int(round(w * frac)))
            out.append({**c, "text": s1, "bbox": [x, y, w1, h]})
            out.append({**c, "text": s2, "bbox": [x + w1, y, max(8, w - w1), h]})
            continue
        m_df = _dash_fused_re.match(txt)
        if m_df:
            x, y, w, h = [int(v) for v in c["bbox"][:4]]
            s1, s2 = m_df.group(1).strip(), m_df.group(2).strip()
            frac = max(0.25, min(0.75, len(s1) / max(1, len(txt))))
            w1 = max(8, int(round(w * frac)))
            out.append({**c, "text": s1, "bbox": [x, y, w1, h]})
            out.append({**c, "text": s2, "bbox": [x + w1, y, max(8, w - w1), h]})
            continue
        m_fp = _fused_pair_re.match(txt)
        if m_fp and not re.search(r"\b(?:PCD|BCD|ON|TO|OVER)\b", txt, re.I):
            x, y, w, h = [int(v) for v in c["bbox"][:4]]
            s1, s2 = m_fp.group(1).strip(), m_fp.group(2).strip()
            frac = max(0.25, min(0.75, len(s1) / max(1, len(txt))))
            w1 = max(8, int(round(w * frac)))
            out.append({**c, "text": s1, "bbox": [x, y, w1, h]})
            out.append({**c, "text": s2, "bbox": [x + w1, y, max(8, w - w1), h]})
            continue
        out.append(c)
    return out


def _extract_general_tolerance_from_layout(layout: dict[str, Any] | None) -> tuple[Optional[GeneralToleranceLookup], str]:
    if not layout:
        return None, "mm"
    tb = layout.get("title_block") or {}
    md = tb.get("metadata") or {}
    default_unit = md.get("units") or "mm"
    if default_unit not in ("mm", "in"):
        default_unit = "mm"
    parts: list[str] = []
    gen_text = md.get("general_tolerance_text")
    if isinstance(gen_text, str) and gen_text.strip():
        parts.append(gen_text.strip())
    elif isinstance(md.get("general_tolerance"), dict):
        raw_t = md["general_tolerance"].get("raw_text") or ""
        if raw_t:
            parts.append(str(raw_t).strip())
    gt_tbl = layout.get("general_tolerance_table")
    if isinstance(gt_tbl, dict) and str(gt_tbl.get("raw_text") or "").strip():
        raw_tbl = str(gt_tbl["raw_text"]).strip()
        if raw_tbl not in "\n".join(parts):
            parts.append(raw_tbl)
    gen_tol: Optional[GeneralToleranceLookup] = parse_general_tolerance("\n".join(parts)) if parts else None
    return gen_tol, default_unit


def _collect_text_inside_bbox(tokens: Sequence[dict[str, Any]], bbox: Sequence[float]) -> tuple[str, float]:
    matched = [t for t in tokens if _bbox_contains_center(bbox, t["bbox"], pad=4.0)]
    if not matched:
        return "", 0.0
    matched.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))
    txt = " ".join(str(t.get("text", "")).strip() for t in matched).strip()
    conf = min(float(t.get("confidence", 0.8)) for t in matched)
    return txt, conf


def _rule_source_label(tokens: Sequence[dict[str, Any]], bbox: Sequence[float]) -> str:
    for t in tokens:
        if _bbox_contains_center(bbox, t["bbox"], pad=4.0):
            return "rule_pdf" if t.get("source") == "pymupdf" else "rule_ocr"
    return "rule_ocr"


def _is_dual_proximity(pri_bbox: Sequence[float], dual_bbox: Sequence[float]) -> tuple[bool, float]:
    """Return (True, score) when dual_bbox sits stacked below/above or next to pri_bbox."""
    px, py, pw, ph = [float(v) for v in pri_bbox[:4]]
    dx, dy, dw, dh = [float(v) for v in dual_bbox[:4]]
    max_h = max(ph, dh, 10.0)
    min_h = max(min(ph, dh), 10.0)
    max_w = max(pw, dw, 20.0)
    pcx, pcy = px + pw / 2.0, py + ph / 2.0
    dcx, dcy = dx + dw / 2.0, dy + dh / 2.0

    # Vertical edge distance
    v_gap_below = dy - (py + ph)
    horiz_ov = min(px + pw, dx + dw) - max(px, dx)
    horiz_gap = max(0.0, dx - (px + pw), px - (dx + dw))

    # Case 1: Stacked right below primary (standard CAD dual-dimensioning layout)
    max_v_gap = max(28.0, min(1.25 * min_h, 0.90 * max_h), 0.55 * max_h)
    stacked_ok = (
        dcy >= pcy - 0.15 * max_h
        and -0.60 * max_h <= v_gap_below <= max_v_gap
        and (horiz_ov >= -max(20.0, 0.45 * min_h) or horiz_gap <= max(40.0, 0.55 * max_w))
    )
    if stacked_ok:
        score = max(0.0, v_gap_below) + 0.35 * abs(dcx - pcx)
        return True, float(score)

    # Case 2: Side-by-side next to primary on same horizontal line
    h_gap_right = dx - (px + pw)
    h_gap_left = px - (dx + dw)
    h_gap = min(abs(h_gap_right), abs(h_gap_left))
    side_ok = (
        abs(dcy - pcy) <= max(14.0, 0.65 * max_h)
        and (-0.20 * max_w <= h_gap_right <= max(52.0, 2.5 * min_h) or -0.20 * max_w <= h_gap_left <= max(44.0, 2.0 * min_h))
    )
    if side_ok:
        score = max(0.0, h_gap) + 0.5 * abs(dcy - pcy) + 2.0
        return True, float(score)

    return False, float("inf")


def _cluster_dual_candidates(dual_toks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate overlapping multi-pass OCR dual tokens into clusters."""
    clusters: list[list[dict[str, Any]]] = []
    for dt in dual_toks:
        placed = False
        for cl in clusters:
            if any(
                _bbox_iou_xywh(dt["bbox"], x["bbox"]) > 0.20
                or _bbox_contains_center(x["bbox"], dt["bbox"], pad=2.0)
                or _bbox_contains_center(dt["bbox"], x["bbox"], pad=2.0)
                for x in cl
            ):
                cl.append(dt)
                placed = True
                break
        if not placed:
            clusters.append([dt])

    merged: list[dict[str, Any]] = []
    for cl in clusters:
        # Prefer full '[...]' brackets, then higher decimal precision, then confidence
        cl_sorted = sorted(
            cl,
            key=lambda x: (
                1 if x["dual"]["bracket_kind"] == "wrapped" else 0,
                int(x["dual"].get("decimals", 0)),
                float(x.get("confidence", 0.8)),
                int(x["bbox"][2]) * int(x["bbox"][3]),
            ),
            reverse=True,
        )
        best = dict(cl_sorted[0])
        best["cluster_bboxes"] = [list(x["bbox"][:4]) for x in cl]
        merged.append(best)
    return merged


def _apply_dual_to_item(
    item: DetectedItem,
    alt_val: float,
    alt_unit: str,
    alt_decimals: int,
    *,
    bracket_damaged: bool = False,
    dual_bbox: Sequence[int] | None = None,
) -> None:
    """Attach alt_value/alt_unit onto item and enforce dual-unit cross-check guardrails."""
    p = item.parsed
    p["alt_value"] = alt_val
    p["alt_unit"] = alt_unit
    item.alt_value = alt_val
    item.alt_unit = alt_unit
    if dual_bbox is not None:
        p["dual_bbox"] = [int(v) for v in dual_bbox[:4]]

    pri_val = p.get("value") if item.cls == "gdt_frame" else p.get("nominal")
    pri_unit = str(p.get("unit") or "mm")
    pri_dec = int(p.get("decimals", 1 if item.cls == "gdt_frame" else 0))

    notes: list[str] = [str(p["note"])] if p.get("note") else []
    if bracket_damaged:
        damaged_msg = "dual-dimension bracket partially OCR-damaged"
        if damaged_msg not in notes:
            notes.append(damaged_msg)
        item.needs_review = True
        p["needs_review"] = True
        item.confidence = round(max(0.1, min(item.confidence, 0.85) - 0.06), 4)

    if pri_val is not None:
        ok_dual, mismatch_msg = check_dual_unit_match(
            float(pri_val),
            pri_unit,
            pri_dec,
            float(alt_val),
            alt_unit,
            alt_decimals,
        )
        if not ok_dual and mismatch_msg:
            if mismatch_msg not in notes:
                notes.append(mismatch_msg)
            if "dual_unit_mismatch" not in item.validation_flags:
                item.validation_flags.append("dual_unit_mismatch")
            if mismatch_msg not in item.validation_messages:
                item.validation_messages.append(mismatch_msg)
            item.needs_review = True
            p["needs_review"] = True
            item.confidence = round(max(0.1, item.confidence - 0.20), 4)

    p["note"] = "; ".join(notes) if notes else None


def _collect_body_digit_tokens(
    tokens: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None,
    gray_shape: tuple[int, int],
) -> list[dict[str, Any]]:
    """Return digit-bearing OCR tokens strictly in drawing BODY (excluding tables, notes, border, mostly-letter noise)."""
    views = list((layout or {}).get("views") or [])
    sheet_border = (layout or {}).get("sheet_border")
    inner_frames = (layout or {}).get("inner_frames") or []
    excl: list[Sequence[float]] = []
    if isinstance(layout, dict):
        for key in ("title_block", "revision_table", "part_table", "notes_area"):
            reg = layout.get(key)
            if isinstance(reg, dict) and isinstance(reg.get("bbox"), (list, tuple)) and len(reg["bbox"]) >= 4:
                excl.append(reg["bbox"])
    excl.extend(_collect_proprietary_notice_boxes(tokens))
    dashed_keys = _dashed_line_token_keys(tokens)

    out: list[dict[str, Any]] = []
    for t in tokens:
        txt = str(t.get("text", "")).strip()
        if not txt or not re.search(r"\d", txt):
            continue
        tb = t.get("bbox")
        if tb and len(tb) >= 4 and tuple(int(v) for v in tb[:4]) in dashed_keys:
            continue
        if any(p.match(txt) for p in _NON_DIM_PATTERNS) or _ZONE_DELTA_NOISE_RE.fullmatch(txt):
            continue
        if re.search(r"\b[A-Z0-9]{4,}[-/][A-Z0-9]{2,}\b", txt):
            continue
        if _is_mostly_letter_ocr_token(txt):
            continue
        tb = t.get("bbox")
        if not tb or len(tb) < 4:
            continue
        if any(_bbox_contains_center(ex, tb, pad=10.0) for ex in excl):
            continue
        if _is_in_sheet_border_zone(tb, txt, gray_shape, sheet_border, views, tokens, inner_frames):
            continue
        out.append(dict(t))
    return out


def _compute_drawing_ink_check(
    gray: Optional[np.ndarray],
    items: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None,
    claimed_bboxes: Sequence[Sequence[float]],
    ignored_items: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure drawing-area foreground ink not accounted for by any callout, view, or note."""
    if gray is None or gray.size == 0:
        return {
            "ink_checked": False,
            "drawing_ink_pixels": 0,
            "unexplained_ink_pixels": 0,
            "unexplained_ink_ratio": 0.0,
            "unexplained_ink_components": 0,
        }
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    layout = layout or {}
    sb = layout.get("sheet_border")
    if isinstance(sb, (list, tuple)) and len(sb) >= 4:
        sx0 = max(0, int(sb[0]) + 4)
        sy0 = max(0, int(sb[1]) + 4)
        sx1 = min(W, int(sb[0] + sb[2]) - 4)
        sy1 = min(H, int(sb[1] + sb[3]) - 4)
    else:
        sx0, sy0, sx1, sy1 = int(0.02 * W), int(0.02 * H), int(0.98 * W), int(0.98 * H)

    ink_mask = np.zeros((H, W), dtype=np.uint8)
    if sx1 > sx0 and sy1 > sy0:
        ink_mask[sy0:sy1, sx0:sx1] = (gray[sy0:sy1, sx0:sx1] < 195).astype(np.uint8) * 255

    # Zero out non-drawing administrative regions (title blocks, revision tables, parts, legends, notes) and ignored views
    excl_keys = ("title_block", "revision_table", "part_table", "legend", "notes_area", "inner_title_block", "inner_revision", "inner_legend", "inner_notes")
    for k in excl_keys:
        blk = layout.get(k)
        bx = blk.get("bbox") if isinstance(blk, dict) else None
        if isinstance(bx, (list, tuple)) and len(bx) >= 4:
            x0, y0 = max(0, int(bx[0]) - 2), max(0, int(bx[1]) - 2)
            x1, y1 = min(W, int(bx[0] + bx[2]) + 2), min(H, int(bx[1] + bx[3]) + 2)
            if x1 > x0 and y1 > y0:
                ink_mask[y0:y1, x0:x1] = 0

    for v in layout.get("views") or []:
        if v.get("ignore_for_inspection") and isinstance(v.get("bbox"), (list, tuple)) and len(v["bbox"]) >= 4:
            vb = v["bbox"]
            x0, y0 = max(0, int(vb[0]) - 2), max(0, int(vb[1]) - 2)
            x1, y1 = min(W, int(vb[0] + vb[2]) + 2), min(H, int(vb[1] + vb[3]) + 2)
            if x1 > x0 and y1 > y0:
                ink_mask[y0:y1, x0:x1] = 0

    total_ink_px = int(np.count_nonzero(ink_mask))
    if total_ink_px == 0:
        return {
            "ink_checked": True,
            "drawing_ink_pixels": 0,
            "unexplained_ink_pixels": 0,
            "unexplained_ink_ratio": 0.0,
            "unexplained_ink_components": 0,
        }

    # Build accounted-for mask: all detected callouts, claims, notes, AND valid decomposed view boxes
    accounted_mask = np.zeros((H, W), dtype=np.uint8)

    def _paint_box(box: Sequence[float], pad: int = 4) -> None:
        if len(box) < 4:
            return
        x0 = max(0, int(box[0]) - pad)
        y0 = max(0, int(box[1]) - pad)
        x1 = min(W, int(box[0] + box[2]) + pad)
        y1 = min(H, int(box[1] + box[3]) + pad)
        if x1 > x0 and y1 > y0:
            accounted_mask[y0:y1, x0:x1] = 255

    for it in list(items) + list(ignored_items or []):
        vflags = it.get("validation_flags") or []
        if "possible_missed_callout" in vflags:
            continue
        if isinstance(it.get("bbox"), (list, tuple)):
            _paint_box(it["bbox"], pad=5)
        db = (it.get("parsed") or {}).get("dual_bbox")
        if isinstance(db, (list, tuple)):
            _paint_box(db, pad=4)
    for cb in claimed_bboxes:
        _paint_box(cb, pad=4)

    inner_frames = layout.get("inner_frames") or []
    sheet_area = float(max(W * H, 1))
    for v in layout.get("views") or []:
        if v.get("ignore_for_inspection"):
            continue
        vb = v.get("bbox")
        if not isinstance(vb, (list, tuple)) or len(vb) < 4:
            continue
        v_area = float(vb[2] * vb[3])
        # A giant unsplit whole-image view container only accounts for ink if real items exist inside it
        is_whole = any(_bbox_iou_xywh(vb, fb) >= 0.55 for fb in inner_frames) or v_area >= 0.52 * sheet_area
        if is_whole:
            has_items = any(
                it.get("view_id") == v.get("id") and it.get("cls") not in ("note", "balloon", "title_block", "revision_table")
                for it in items
            )
            if not has_items:
                continue
        _paint_box(vb, pad=6)

    unexplained = cv2.bitwise_and(ink_mask, cv2.bitwise_not(accounted_mask))
    unexp_px = int(np.count_nonzero(unexplained))
    ratio = round(unexp_px / float(total_ink_px), 4)
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(unexplained, connectivity=8)
    sig_ccs = 0
    for ci in range(1, n_cc):
        if int(stats_cc[ci, cv2.CC_STAT_AREA]) >= 12:
            sig_ccs += 1
    return {
        "ink_checked": True,
        "drawing_ink_pixels": total_ink_px,
        "unexplained_ink_pixels": unexp_px,
        "unexplained_ink_ratio": ratio,
        "unexplained_ink_components": sig_ccs,
    }


def compute_completeness_summary(
    items: Sequence[dict[str, Any]],
    tokens: Sequence[dict[str, Any]],
    layout: dict[str, Any] | None = None,
    *,
    claimed_bboxes: Sequence[Sequence[float]] | None = None,
    ignored_items: Sequence[dict[str, Any]] | None = None,
    gray_shape: tuple[int, int] | None = None,
    gray: Optional[np.ndarray] = None,
    embedded_images: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute Stage 1-3 extraction completeness strictly against body tokens, unread images, and drawing ink."""
    if gray is not None and gray.size > 0 and gray_shape is None:
        gray_shape = gray.shape[:2]
    if gray_shape is None:
        ss = (layout or {}).get("sheet_size") if isinstance(layout, dict) else None
        if isinstance(ss, (list, tuple)) and len(ss) >= 2:
            gray_shape = (int(ss[1]), int(ss[0]))
        else:
            max_x = max([int(t["bbox"][0] + t["bbox"][2]) for t in tokens if t.get("bbox")] + [1000])
            max_y = max([int(t["bbox"][1] + t["bbox"][3]) for t in tokens if t.get("bbox")] + [800])
            gray_shape = (max_y, max_x)

    all_boxes: list[list[float]] = []
    if claimed_bboxes:
        all_boxes.extend([list(b[:4]) for b in claimed_bboxes if len(b) >= 4])
    real_item_count = 0
    for it in list(items) + list(ignored_items or []):
        vflags = it.get("validation_flags") or []
        if "possible_missed_callout" in vflags:
            continue
        if it in (items or ()):
            real_item_count += 1
        if isinstance(it.get("bbox"), (list, tuple)) and len(it["bbox"]) >= 4:
            all_boxes.append([float(v) for v in it["bbox"][:4]])
        db = (it.get("parsed") or {}).get("dual_bbox")
        if isinstance(db, (list, tuple)) and len(db) >= 4:
            all_boxes.append([float(v) for v in db[:4]])

    def _is_claimed(tok: dict[str, Any]) -> bool:
        tb = tok.get("bbox")
        if not tb or len(tb) < 4:
            return False
        return any(
            _bbox_contains_center(cb, tb, pad=4.0) or _bbox_iou_xywh(cb, tb) > 0.25
            for cb in all_boxes
        )

    body_dig = _collect_body_digit_tokens(tokens, layout, gray_shape)
    body_claimed = sum(1 for t in body_dig if _is_claimed(t))
    body_total = len(body_dig)
    body_unclaimed = body_total - body_claimed
    body_ratio = round(body_unclaimed / float(body_total), 4) if body_total > 0 else 0.0

    # Check (a): any embedded image >= ~5% page coverage that was NOT OCR'd blocks "ok"
    emb_list = list(embedded_images if embedded_images is not None else ((layout or {}).get("embedded_images") or []))
    unread_cov = 0.0
    total_emb_cov = 0.0
    for emb in emb_list:
        ecov = float(emb.get("coverage") or 0.0)
        total_emb_cov += ecov
        if ecov >= 0.05 and not bool(emb.get("ocr_applied")):
            unread_cov += ecov
    total_emb_cov = round(min(1.0, total_emb_cov), 4)
    unread_cov = round(min(1.0, unread_cov), 4)
    image_content_not_read = unread_cov >= 0.05

    # Check (b): drawing-area foreground ink not accounted for by callouts, views, or notes
    ink_info = _compute_drawing_ink_check(gray, items, layout, all_boxes, ignored_items=ignored_items)

    n_items = real_item_count
    possibly_incomplete_tokens = bool(
        (body_total >= 3 and n_items == 0)
        or (n_items <= 6 and body_ratio >= 0.65 and body_unclaimed >= 8)
        or (n_items <= 8 and body_ratio >= 0.75 and body_unclaimed >= 15)
        or (body_total >= 25 and body_ratio >= 0.25 and body_unclaimed >= 15)
    )
    ink_incomplete = bool(
        ink_info.get("ink_checked")
        and (
            (float(ink_info.get("unexplained_ink_ratio", 0.0)) >= 0.35 and int(ink_info.get("unexplained_ink_components", 0)) >= 20 and n_items <= 6)
            or (float(ink_info.get("unexplained_ink_ratio", 0.0)) >= 0.16 and int(ink_info.get("unexplained_ink_components", 0)) >= 80 and body_unclaimed >= 10)
        )
    )
    possibly_incomplete = bool(image_content_not_read or possibly_incomplete_tokens or ink_incomplete)

    if image_content_not_read:
        status = "image content not read"
        reason = (
            f"image content not read: embedded raster image ({unread_cov:.1%} of page) was not OCR'd; "
            f"{n_items} items detected, {body_unclaimed}/{body_total} unclaimed body tokens (ratio={body_ratio:.2f})"
        )
    elif possibly_incomplete:
        status = "possibly incomplete"
        reason = (
            f"possibly incomplete: {n_items} items detected vs {body_unclaimed}/{body_total} "
            f"unclaimed body digit OCR tokens (ratio={body_ratio:.2f}); "
            f"unexplained ink ratio={ink_info['unexplained_ink_ratio']:.2f} ({ink_info['unexplained_ink_components']} CCs)"
        )
    else:
        status = "ok"
        reason = (
            f"{n_items} items detected; {body_unclaimed}/{body_total} unclaimed body digit OCR tokens (ratio={body_ratio:.2f}); "
            f"unexplained ink ratio={ink_info['unexplained_ink_ratio']:.2f}"
        )

    return {
        "items_detected": n_items,
        "body_digit_tokens": body_total,
        "body_unclaimed": body_unclaimed,
        "ratio": body_ratio,
        "digit_tokens_total": body_total,
        "digit_tokens_claimed": body_claimed,
        "unclaimed_digit_tokens": body_unclaimed,
        "unclaimed_ratio": body_ratio,
        "body_digit_tokens_total": body_total,
        "body_unclaimed_digit_tokens": body_unclaimed,
        "body_unclaimed_ratio": body_ratio,
        "embedded_image_coverage": total_emb_cov,
        "unread_image_coverage": unread_cov,
        "image_content_not_read": image_content_not_read,
        "unexplained_ink_ratio": ink_info["unexplained_ink_ratio"],
        "unexplained_ink_components": ink_info["unexplained_ink_components"],
        "drawing_ink_pixels": ink_info["drawing_ink_pixels"],
        "unexplained_ink_pixels": ink_info["unexplained_ink_pixels"],
        "ink_checked": ink_info["ink_checked"],
        "possibly_incomplete": possibly_incomplete,
        "status": status,
        "reason": reason,
    }


def _rescue_thru_counterbore_tail(
    gray: np.ndarray,
    bbox: Sequence[int | float],
    text_out: str,
    pdim: dict[str, Any],
    tokens: Sequence[dict[str, Any]],
    default_unit: str,
    gen_tol: GeneralToleranceLookup | None,
) -> tuple[str, dict[str, Any]]:
    """Recover counterbore/countersink diameter & depth on wide horizontal or vertical THRU callouts."""
    if not re.search(r"\bTHRU\b", text_out, re.I) or re.search(r"[⌴⌵↧]|CBORE|CSINK|DEEP|DEPTH", text_out, re.I):
        return text_out, pdim

    _bx, _by, _bw, _bh = [int(v) for v in bbox[:4]]
    is_vert = _bh > _bw
    _nums_cb: list[str] = []
    _m_suf = re.search(r"unparsed suffix:\s*([0-9]+(?:\.[0-9]+)?)\s+([0-9]+(?:\.[0-9]+)?)", str(pdim.get("note") or ""), re.I)
    if _m_suf:
        _nums_cb = [_m_suf.group(1), _m_suf.group(2)]
    else:
        nom_s = str(int(pdim["nominal"]) if float(pdim["nominal"]).is_integer() else pdim["nominal"])
        if is_vert:
            _bcx = _bx + _bw / 2.0
            _rtoks = [
                t for t in tokens
                if (_by - max(80, int(5.0 * _bw))) <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= (_by + _bh * 0.58)
                and abs((t["bbox"][0] + t["bbox"][2] / 2.0) - _bcx) <= max(10.0, 0.70 * _bw)
                and re.search(r"\d", str(t.get("text") or ""))
            ]
            _rtoks.sort(key=lambda t: -t["bbox"][1])
        else:
            _bcy = _by + _bh / 2.0
            _rtoks = [
                t for t in tokens
                if (_bx + _bw * 0.42) <= (t["bbox"][0] + t["bbox"][2] / 2.0) <= (_bx + _bw + max(80, int(5.0 * _bh)))
                and abs((t["bbox"][1] + t["bbox"][3] / 2.0) - _bcy) <= max(10.0, 0.70 * _bh)
                and re.search(r"\d", str(t.get("text") or ""))
            ]
            _rtoks.sort(key=lambda t: t["bbox"][0])

        for _rt in _rtoks:
            for _nm in re.findall(r"\d+(?:[.,]\d+)?", str(_rt.get("text") or "")):
                _nm_c = _nm.replace(",", ".")
                if _nm_c not in _nums_cb and _nm_c != nom_s:
                    _nums_cb.append(_nm_c)

        long_dim, short_dim = (_bh, _bw) if is_vert else (_bw, _bh)
        if not _nums_cb and long_dim >= max(60, int(3.2 * max(1, short_dim))):
            try:
                from inspection.ingest import _run_rapidocr, _run_rapidocr_rec_only
                if is_vert:
                    _rc = gray[max(0, _by - 4):min(gray.shape[0], _by + int(0.64 * _bh)), max(0, _bx - 3):min(gray.shape[1], _bx + _bw + 3)]
                    if _rc.size > 0:
                        _rc = cv2.rotate(_rc, cv2.ROTATE_90_CLOCKWISE)
                else:
                    _rc = gray[max(0, _by - 3):min(gray.shape[0], _by + _bh + 3), max(0, _bx + int(0.36 * _bw)):min(gray.shape[1], _bx + _bw + 4)]
                if _rc.size > 0 and _rc.shape[0] >= 8 and _rc.shape[1] >= 16:
                    _rup = cv2.resize(_rc, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                    _rpad = cv2.copyMakeBorder(_rup, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
                    _rres = _run_rapidocr(cv2.cvtColor(_rpad, cv2.COLOR_GRAY2BGR), page=1) or []
                    _rstr = " ".join(str(r.get("text") or "") for r in sorted(_rres, key=lambda r: r["bbox"][0]))
                    _nums_cb = [n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", _rstr) if n.replace(",", ".") != nom_s]
                    if not _nums_cb:
                        _rrec = _run_rapidocr_rec_only(cv2.cvtColor(_rup, cv2.COLOR_GRAY2BGR)) or []
                        _rstr2 = " ".join(str(t) for t, _ in _rrec)
                        _nums_cb = [n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", _rstr2) if n.replace(",", ".") != nom_s]
            except Exception:
                pass

    if not _nums_cb:
        return text_out, pdim

    _dia2 = _nums_cb[0]
    _dep2 = _nums_cb[1] if len(_nums_cb) >= 2 else None
    _cb_sym = "⌴"
    if is_vert:
        _gc = gray[max(0, _by + int(0.40 * _bh)):min(gray.shape[0], _by + int(0.62 * _bh)), max(0, _bx):min(gray.shape[1], _bx + _bw)]
        if _gc.size > 0:
            _gc = cv2.rotate(_gc, cv2.ROTATE_90_CLOCKWISE)
    else:
        _gc = gray[max(0, _by):min(gray.shape[0], _by + _bh), max(0, _bx + int(0.38 * _bw)):min(gray.shape[1], _bx + int(0.60 * _bw))]
    if _gc.size > 0 and _gc.shape[0] >= 8:
        _gd = (_gc < 175).astype(np.float32)
        _top_d = float(_gd[: max(2, _gc.shape[0] // 4), :].mean())
        _bot_d = float(_gd[-max(2, _gc.shape[0] // 4) :, :].mean())
        if _top_d > _bot_d + 0.14:
            _cb_sym = "⌵"

    _base_thru = re.sub(r"\s+(?:[LUQ]|\[_\]|\d+(?:\.\d+)?)(?:\s+(?:[LUQ]|\[_\]|\d+(?:\.\d+)?))*$", "", text_out.strip(), flags=re.I).strip()
    new_txt = f"{_base_thru} {_cb_sym} Ø{_dia2}" + (f" ↧ {_dep2}" if _dep2 else "")
    _pdim_cb = _parse_dimension_with_hole_depth(new_txt, default_unit=default_unit, general_tolerance=gen_tol)
    if _pdim_cb is not None:
        return new_txt, _pdim_cb
    return text_out, pdim


def detect_items(
    gray: np.ndarray,
    tokens: Sequence[dict[str, Any]],
    callouts: Sequence[dict[str, Any]] | None = None,
    layout: dict[str, Any] | None = None,
    *,
    yolo_model: Any = None,
    model_path: str | Path | None = None,
    use_remote_yolo: bool = False,
    yolo_conf: float = 0.25,
    include_ignored_views: bool = False,
    embedded_images: Sequence[dict[str, Any]] | None = None,
    vector_segments: Sequence[Sequence[float]] | None = None,
    project_id: str = "default",
    budget: Any = None,
    preferred_unit: Optional[str] = None,
) -> dict[str, Any]:
    """Detect all Stage 3 classes on a 2D drawing using YOLO + rule-based fallback.

    Returns:
        Dict with keys:
        - `items`: detected inspectable/annotation items (excluding isometric views unless `include_ignored_views=True`)
        - `ignored_items`: items inside ignored views (e.g. isometric views)
        - `yolo_status`: status dict explaining whether YOLO weights or fallback rules were used
        - `counts_by_class`: item counts per canonical class
    """
    if gray is None or gray.size == 0:
        raise ValueError("gray image is empty")
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

    layout = layout or {}
    dashed_keys = _dashed_line_token_keys(tokens)
    if dashed_keys:
        tokens = [
            t for t in tokens
            if not (isinstance(t.get("bbox"), (list, tuple)) and len(t["bbox"]) >= 4 and tuple(int(v) for v in t["bbox"][:4]) in dashed_keys)
        ]
    callouts = list(callouts) if callouts is not None else list(tokens)
    if dashed_keys:
        callouts = [
            t for t in callouts
            if not (isinstance(t.get("bbox"), (list, tuple)) and len(t["bbox"]) >= 4 and tuple(int(v) for v in t["bbox"][:4]) in dashed_keys)
        ]
    views: list[dict[str, Any]] = list(layout.get("views") or [])
    sheet_border: Optional[list[int]] = layout.get("sheet_border")
    inner_frames: list[Sequence[float]] = list(layout.get("inner_frames") or [])
    tb_bbox = (layout.get("title_block") or {}).get("bbox")
    rev = layout.get("revision_table")
    rev_bbox = rev.get("bbox") if isinstance(rev, dict) else None
    part_tbl = layout.get("part_table")
    part_bbox = part_tbl.get("bbox") if isinstance(part_tbl, dict) else None
    legend_info = layout.get("legend")
    legend_bbox = legend_info.get("bbox") if isinstance(legend_info, dict) else None
    notes_area = layout.get("notes_area") or {}
    notes_bbox = notes_area.get("bbox")
    inner_tb = layout.get("inner_title_block")
    inner_tb_bbox = inner_tb.get("bbox") if isinstance(inner_tb, dict) else None
    inner_rev = layout.get("inner_revision")
    inner_rev_bbox = inner_rev.get("bbox") if isinstance(inner_rev, dict) else None
    inner_legend = layout.get("inner_legend")
    inner_legend_bbox = inner_legend.get("bbox") if isinstance(inner_legend, dict) else None
    inner_notes_area = layout.get("inner_notes") or {}
    inner_notes_bbox = inner_notes_area.get("bbox") if isinstance(inner_notes_area, dict) else None

    excluded_for_chars: list[list[int]] = [
        b
        for b in (
            tb_bbox,
            rev_bbox,
            part_bbox,
            legend_bbox,
            inner_tb_bbox,
            inner_rev_bbox,
            inner_legend_bbox,
            (layout.get("general_tolerance_table") or {}).get("bbox") if isinstance(layout.get("general_tolerance_table"), dict) else None,
            *[t.get("bbox") for t in (layout.get("extra_excluded_tables") or []) if isinstance(t, dict)],
        )
        if isinstance(b, (list, tuple)) and len(b) >= 4
    ]
    excluded_for_chars.extend(_collect_proprietary_notice_boxes(tokens))
    excluded_for_shapes = list(excluded_for_chars)
    has_real_inner_notes = bool(
        isinstance(inner_notes_area, dict)
        and (
            inner_notes_area.get("numbered_notes")
            or any(len(str(c.get("text") or "").strip()) >= 2 for c in (inner_notes_area.get("cjk_notes") or []))
        )
    )
    for nb in (notes_bbox, inner_notes_bbox if has_real_inner_notes else None):
        if isinstance(nb, (list, tuple)) and len(nb) >= 4:
            excluded_for_shapes.append(list(nb))

    # Legend label anchors in either outer or inner title blocks so legend pills never become balloons
    _legend_anchor_rx = re.compile(
        r"\b(?:KEY|MINOR|TOOLING|CRITICAL|SPECIAL|SIGNIFICANT|SAFETY)\s*CHARACTERISTICS?\b"
        r"|\bCHARACTERISTIC\s+CONTROL\s+NO\.?\b"
        r"|\bCONTROL\s+CHARACTERISTICS?\b",
        re.I,
    )
    legend_text_boxes: list[list[int]] = [
        [int(v) for v in tk["bbox"][:4]]
        for tk in callouts + tokens
        if _legend_anchor_rx.search(str(tk.get("text", "")))
        and isinstance(tk.get("bbox"), (list, tuple))
        and len(tk["bbox"]) >= 4
    ]

    def _is_legend_pill_region(box: Sequence[float]) -> bool:
        bx_p, by_p, bw_p, bh_p = [float(v) for v in box[:4]]
        bcx, bcy = bx_p + bw_p / 2.0, by_p + bh_p / 2.0
        for eb in (legend_bbox, inner_legend_bbox, tb_bbox, inner_tb_bbox, rev_bbox, inner_rev_bbox):
            if isinstance(eb, (list, tuple)) and len(eb) >= 4:
                if (eb[0] - 8.0) <= bcx <= (eb[0] + eb[2] + 8.0) and (eb[1] - 8.0) <= bcy <= (eb[1] + eb[3] + 8.0):
                    return True
        for lb in legend_text_boxes:
            lx, ly, lw, lh = lb
            lcy = ly + lh / 2.0
            if (lx - max(150.0, 2.5 * bw_p)) <= bcx <= (lx + lw + 40.0) and abs(bcy - lcy) <= max(26.0, 0.9 * max(lh, bh_p)):
                return True
        return False

    gen_tol, default_unit = _extract_general_tolerance_from_layout(layout)
    _tb_explicit_u = str((((layout or {}).get("title_block") or {}).get("metadata") or {}).get("units") or "").strip().lower()
    if _tb_explicit_u not in ("mm", "in"):
        _imp_hits = 0
        _met_hits = 0
        for _tk_u in tokens:
            _tt_u = str(_tk_u.get("text") or "")
            if re.search(r'\b(?:UNC|UNF|NPT|PIPE\s*TAP|INCHES?)\b|#\s*\d{1,2}\s*[-–]\s*\d{2}\b|\d\s*["″]\s*(?:[A-Za-z]|$)|\bB\.?\s*C\.?\b', _tt_u, re.I):
                _imp_hits += 1
            if re.search(r"\b(?:mm|MM|ISO\s*2768|DIN\s*ISO)\b|\bM\d{1,2}\s*[x×]\s*\d", _tt_u):
                _met_hits += 1
        if _imp_hits >= 3 and _met_hits == 0:
            default_unit = "in"
    _pref_u = str(preferred_unit or "").strip().lower()
    _explicit_pref_u = _pref_u if _pref_u in ("mm", "in") else None
    target_unit = _explicit_pref_u or (_tb_explicit_u if _tb_explicit_u in ("mm", "in") else (default_unit if default_unit in ("mm", "in") else "mm"))
    _enforce_single_unit = bool(_explicit_pref_u or _tb_explicit_u in ("mm", "in"))
    yolo_raw, yolo_status = run_yolo_detection(
        gray,
        yolo_model=yolo_model,
        model_path=model_path,
        use_remote=use_remote_yolo,
        conf=yolo_conf,
    )

    items: list[DetectedItem] = []
    claimed_bboxes: list[list[int]] = []
    seq = 0

    def _next_id() -> str:
        nonlocal seq
        seq += 1
        return f"det_{seq:04d}"

    def _enrich_and_append(
        cls: str,
        bbox: list[int],
        text: str,
        conf: float,
        source: str,
        raw_class: Optional[str] = None,
        parsed: Optional[dict[str, Any]] = None,
        balloon_number: Optional[int | str] = None,
        balloon_source: Optional[str] = None,
    ) -> None:
        if cls != "note" and any(_bbox_contains_center(ex, bbox) for ex in excluded_for_chars):
            return
        view_id, view_label, in_iso = _assign_view(bbox, views)
        p = dict(parsed or {})
        needs_rev = bool(p.get("needs_review", False))
        vflags: list[str] = []
        vmsgs: list[str] = []
        p_note = str(p.get("note") or "")
        if cls == "gdt_frame" and ("symbol not recognised" in p_note.lower() or p.get("characteristic") == "unknown"):
            vflags.append("unrecognised_gdt_symbol")
            vmsgs.append("GD&T symbol not recognised")
            needs_rev = True
        if "dual-unit mismatch" in p_note.lower():
            vflags.append("dual_unit_mismatch")
            vmsgs.append(next((part.strip() for part in p_note.split(";") if "dual-unit mismatch" in part.lower()), "dual-unit mismatch"))
            needs_rev = True
        if "possible missed callout" in p_note.lower():
            vflags.append("possible_missed_callout")
            vmsgs.append("possible missed callout")
            needs_rev = True
        items.append(
            DetectedItem(
                id=_next_id(),
                cls=cls,
                bbox=[int(v) for v in bbox],
                text=text,
                confidence=round(float(conf), 4),
                source=source,
                raw_class=raw_class,
                view_id=view_id,
                view_label=view_label,
                in_ignored_view=in_iso,
                parsed=p,
                balloon_number=balloon_number,
                balloon_source=balloon_source,
                validation_flags=vflags,
                validation_messages=vmsgs,
                needs_review=needs_rev,
                alt_value=p.get("alt_value"),
                alt_unit=p.get("alt_unit"),
            )
        )
        claimed_bboxes.append([int(v) for v in bbox])

    # ------------------------------------------------------------------
    # Pass 1: Consume YOLO detections mapped onto DETECTION_CLASSES
    # ------------------------------------------------------------------
    for ydet in yolo_raw:
        cls = ydet.get("cls")
        if cls not in DETECTION_CLASSES:
            continue
        bbox = ydet["bbox"]
        if cls != "note" and any(_bbox_contains_center(ex, bbox) for ex in excluded_for_chars):
            continue
        txt, tok_conf = _collect_text_inside_bbox(tokens, bbox)
        conf = float(ydet["conf"]) if tok_conf == 0.0 else 0.6 * float(ydet["conf"]) + 0.4 * tok_conf
        parsed: dict[str, Any] = {}
        b_num: Optional[int] = None
        b_src: Optional[str] = None
        src = "yolo"

        if cls in ("linear_dim", "diameter_dim", "radius_dim", "angle_dim", "chamfer_dim") and txt:
            g_chk = parse_gdt_frame(txt, default_unit=default_unit)
            if g_chk is not None:
                parsed = g_chk
                cls = "gdt_frame"
                src = "yolo+rule"
            else:
                p = _parse_dimension_with_hole_depth(txt, default_unit=default_unit, general_tolerance=gen_tol)
                if p is not None:
                    txt, p = _rescue_thru_counterbore_tail(gray, bbox, txt, p, tokens, default_unit, gen_tol)
                    parsed = p
                    cls = _map_dimension_type_to_class(p)
                    src = "yolo+rule"
        elif cls == "gdt_frame" and txt:
            p = parse_gdt_frame(txt, default_unit=default_unit)
            if p is not None:
                parsed = p
                src = "yolo+rule"
        elif cls == "balloon":
            m = _BALLOON_INT_RE.match(txt.strip())
            if m:
                b_num = _format_balloon_match(m)
                b_src = "existing"
                parsed = {"balloon_number": b_num}
            elif txt.strip() in _ENCLOSED_BALLOON_MAP:
                b_num = _ENCLOSED_BALLOON_MAP[txt.strip()]
                b_src = "existing"
                parsed = {"balloon_number": b_num}
        elif cls == "datum_label" and txt:
            dm = _DATUM_HYPHEN_RE.match(txt) or _DATUM_SINGLE_LETTER_RE.match(txt.strip())
            if dm:
                parsed = {"datum": dm.group(1)}

        _enrich_and_append(
            cls=cls,
            bbox=bbox,
            text=txt,
            conf=conf,
            source=src,
            raw_class=ydet.get("raw_class"),
            parsed=parsed,
            balloon_number=b_num,
            balloon_source=b_src,
        )

    # ------------------------------------------------------------------
    # Pass 2: Partitioned FCFs first, then pill capsules, circles (excluding B1/B2 rev markers), and datum boxes
    # ------------------------------------------------------------------
    circles, datum_boxes = _detect_circle_and_box_contours(gray, excluded_for_shapes)
    # Do NOT exclude notes_area from FCF detection: inflated notes_area bboxes frequently overlap
    # real GD&T frames beside view edges (e.g. '↗ 0.25 A', '○ 0.010'). Tables/TB/rev remain excluded.
    pills, fcf_boxes = _detect_pill_and_fcf_contours(gray, excluded_for_chars, excluded_for_chars)
    roughness_tris = _detect_roughness_triangles(gray, excluded_for_shapes, sheet_border, views, inner_frames)
    revision_markers: list[dict[str, Any]] = []
    rev_marker_rows: dict[str, str] = (rev.get("marker_rows") or {}) if isinstance(rev, dict) else {}
    rev_all_rows: list[str] = (rev.get("rows") or []) if isinstance(rev, dict) else []

    def _link_revision_marker(marker_code: str, marker_bbox: list[int]) -> None:
        code_u = re.sub(r"\s+", "", marker_code.upper())
        linked_row = rev_marker_rows.get(code_u)
        if not linked_row and rev_all_rows:
            for r_item in rev_all_rows:
                r_txt = f"{r_item.get('rev', '')} {r_item.get('text', '')}".strip() if isinstance(r_item, dict) else str(r_item)
                if code_u in re.sub(r"\s+", "", r_txt.upper()):
                    linked_row = r_item
                    break
            if not linked_row:
                for r_item in rev_all_rows:
                    r_txt = f"{r_item.get('rev', '')} {r_item.get('text', '')}".strip() if isinstance(r_item, dict) else str(r_item)
                    if re.match(rf"^\s*{code_u[:1]}\b", r_txt.upper()):
                        linked_row = r_item
                        break
        revision_markers.append({
            "marker": code_u,
            "bbox": [int(v) for v in marker_bbox[:4]],
            "revision_row": linked_row,
            "linked_revision_row": linked_row,
        })
        claimed_bboxes.append([int(v) for v in marker_bbox[:4]])

    for fcf in fcf_boxes:
        fb = fcf["bbox"]
        if any(_bbox_iou_xywh(fb, cb) > 0.35 for cb in claimed_bboxes):
            continue
        fx, fy, fw, fh = fb
        raw_div0 = fcf["dividers"][0]
        # The symbol compartment C0 of an FCF is a left square (~1.0*fh wide); if raw_div0 > 1.45*fh,
        # the detected divider is the right-hand datum divider rather than the left symbol divider.
        div0 = raw_div0 if (len(fcf["dividers"]) == 1 or raw_div0 <= max(int(2.0 * fh), int(0.55 * fw))) else min(int(round(1.25 * fh)), int(0.45 * fw))
        c0_toks = [
            t for t in tokens
            if (fx - 2.0) <= (t["bbox"][0] + t["bbox"][2] / 2.0) <= (fx + div0 + 2.0)
            and (fy - 4.0) <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= (fy + fh + 4.0)
        ]
        c_rest_raw = [
            t for t in tokens
            if (fx + div0 - 2.0) < (t["bbox"][0] + t["bbox"][2] / 2.0) <= (fx + fw - 1.0)
            and (fy - 4.0) <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= (fy + fh + 4.0)
            and not any(_bbox_contains_center(cb, t["bbox"], pad=2.0) for cb in claimed_bboxes)
        ]
        # Drop full-frame OCR tokens spanning back into C0 (e.g. '=0,2B') when narrower cell tokens already cover that span
        c_rest_narrow = [t for t in c_rest_raw if float(t["bbox"][0]) >= (fx + div0 - 6.0)]
        if c_rest_narrow:
            c_rest = [
                t for t in c_rest_raw
                if float(t["bbox"][0]) >= (fx + div0 - 6.0)
                or not any(
                    min(float(t["bbox"][0]) + float(t["bbox"][2]), float(nt["bbox"][0]) + float(nt["bbox"][2]))
                    - max(float(t["bbox"][0]), float(nt["bbox"][0])) >= 0.35 * max(1.0, float(nt["bbox"][2]))
                    for nt in c_rest_narrow
                )
            ]
        else:
            c_rest = c_rest_raw
        c_rest = [
            t for t in c_rest
            if not any(
                nt is not t
                and len(str(nt.get("text", "")).strip()) > len(str(t.get("text", "")).strip())
                and min(float(t["bbox"][0]) + float(t["bbox"][2]), float(nt["bbox"][0]) + float(nt["bbox"][2]))
                - max(float(t["bbox"][0]), float(nt["bbox"][0])) >= 0.65 * max(1.0, float(t["bbox"][2]))
                for nt in c_rest
            )
        ]
        c_rest.sort(key=lambda t: t["bbox"][0])
        rest_str = " ".join(str(t.get("text", "")).strip() for t in c_rest if str(t.get("text", "")).strip())
        # Strip any trailing revision delta tag (e.g. 'C3', 'C4') or stray leading '=' / '-' before decimal tolerance
        rest_str = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", rest_str).strip()
        rest_str = re.sub(r"^\s*[=]+\s*(?=\d)", "", rest_str).strip()
        rest_str = re.sub(r"([ØΦ⌀ø∅])[pPdDoO]\s*(?=0?[.,]\d)", "Ø", rest_str)
        rest_str = re.sub(r"(^|\s)[DQ](?=\s*0?[.,]\d)", r"\1Ø", rest_str)
        try:
            from inspection.parser import normalize_gdt_frame_text

            rest_str = normalize_gdt_frame_text(rest_str)
        except Exception:
            pass
        sym_lead = fcf["symbol_hint"]
        if vector_segments:
            try:
                from inspection.vector_graph import classify_vector_gdt_symbol

                _vec_sym = classify_vector_gdt_symbol([fx, fy, div0, fh], vector_segments)
                if _vec_sym:
                    sym_lead = _vec_sym
            except Exception:
                pass
        c0_str = " ".join(str(t.get("text", "")).strip() for t in c0_toks if str(t.get("text", "")).strip())
        lead_prefix = c0_str if (c0_str and (c0_str[0] in _GDT_LEAD_CHARS or c0_str.startswith("//"))) else ("" if sym_lead == "?" else sym_lead)
        def _join_fcf(pref: str, body: str) -> str:
            b = body.strip()
            if not b:
                return ""
            if b.startswith("[") or b[0] in _GDT_LEAD_CHARS or b.startswith(("//", "||")):
                return b
            return f"{pref} {b}".strip() if pref else b
        init_txt = _join_fcf(lead_prefix, rest_str)
        init_gdt = parse_gdt_frame(init_txt, default_unit=default_unit) if (init_txt and re.search(r"\d", rest_str)) else None
        if init_gdt is not None:
            fcf_text = init_txt
        needs_crop = (
            len(tokens) >= 15
            and fh >= 16
            and (
                not c_rest
                or not re.search(r"\d", rest_str)
                or init_gdt is None
                or float(init_gdt.get("value") or 0.0) >= 1.0
                or not re.search(r"\d+[.,]\d+", rest_str)
            )
        )
        crop_used_toks: list[dict[str, Any]] = []
        fcf_text = ""
        gdt_fcf = None
        if needs_crop:
            try:
                from inspection.ingest import _run_rapidocr, _run_rapidocr_rec_only
                _fcf_lut = np.array(
                    [int(min(255, round(((v / 228.0) ** 1.8) * 220))) if v < 228 else 255 for v in range(256)],
                    dtype=np.uint8,
                )
                y_in0 = min(gray.shape[0] - 1, fy + max(3, int(round(0.11 * fh))))
                y_in1 = max(y_in0 + 2, fy + fh - max(3, int(round(0.11 * fh))))
                span_img = gray[y_in0:y_in1, max(0, fx + div0 + 3) : min(gray.shape[1], fx + fw - 3)]
                cand_gdt = None
                cand_crop_rest = ""
                cand_fcf_txt = ""
                if span_img.size > 0 and span_img.shape[1] >= 12:
                    span_lut = cv2.LUT(span_img, _fcf_lut)
                    span_up = cv2.resize(span_lut, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                    span_pad = cv2.copyMakeBorder(span_up, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
                    s_res = _run_rapidocr(cv2.cvtColor(span_pad, cv2.COLOR_GRAY2BGR), page=1)
                    if s_res:
                        s_res.sort(key=lambda r: r["bbox"][0])
                        cand_crop_rest = " ".join(str(r.get("text", "")).strip() for r in s_res if str(r.get("text", "")).strip() and str(r.get("text", "")).strip() not in ("|", "I", "l"))
                        cand_crop_rest = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", cand_crop_rest).strip()
                        if cand_crop_rest:
                            cand_fcf_txt = _join_fcf(lead_prefix, cand_crop_rest)
                            cand_gdt = parse_gdt_frame(cand_fcf_txt, default_unit=default_unit)
                            crop_used_toks.extend(s_res)
                    # Recognition-only fallback on the exact same borderless span recovers tiny decimal points
                    # that det=True frequently drops (e.g. '0 25 A' -> '0.25 A', '0 010' -> '0.010', '0 20 A B' -> '0.20 A B').
                    if (
                        cand_gdt is None
                        or not re.search(r"\d+[.,]\d+", cand_crop_rest)
                        or float(cand_gdt.get("value") or 0.0) >= 1.0
                    ):
                        rec_span = _run_rapidocr_rec_only(cv2.cvtColor(span_up, cv2.COLOR_GRAY2BGR))
                        rec_s_txt = " ".join(str(t).strip() for t, _ in (rec_span or []) if str(t).strip()).strip()
                        if rec_s_txt and re.search(r"\d+[.,]\d+", rec_s_txt):
                            # Separate glued datum letters after digits (e.g. '0.25A' -> '0.25 A', '0.20AB' -> '0.20 A B')
                            rec_s_txt = re.sub(r"(\d)([A-HJ-NP-Z])", r"\1 \2", rec_s_txt)
                            rec_s_txt = re.sub(r"\b([A-HJ-NP-Z])([A-HJ-NP-Z])\b", r"\1 \2", rec_s_txt)
                            rec_s_txt = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", rec_s_txt).strip()
                            rec_fcf_txt = _join_fcf(lead_prefix, rec_s_txt)
                            rec_gdt = parse_gdt_frame(rec_fcf_txt, default_unit=default_unit)
                            if rec_gdt is not None and float(rec_gdt.get("value") or 99.0) < 1.0:
                                cand_crop_rest = rec_s_txt
                                cand_fcf_txt = rec_fcf_txt
                                cand_gdt = rec_gdt
                                crop_used_toks.append({"text": rec_s_txt, "confidence": float(rec_span[0][1]) if rec_span else 0.90, "bbox": [fx + div0, y_in0, fw - div0, y_in1 - y_in0]})
                if (
                    cand_gdt is None
                    or float(cand_gdt.get("value") or 0.0) >= 1.0
                    or float(cand_gdt.get("value") or 0.0) <= 0.0
                    or not re.search(r"\d+[.,]\d+", cand_crop_rest)
                    or str(cand_gdt.get("characteristic", "")).lower() == "unknown"
                ):
                    divs = fcf["dividers"]
                    bounds = [div0] + [d for d in divs[1:] if d > div0 + 6] + [fw]
                    cell_parts: list[str] = []
                    for ci in range(len(bounds) - 1):
                        cx0 = fx + bounds[ci] + 3
                        cx1 = fx + bounds[ci + 1] - 3
                        if cx1 - cx0 < 8:
                            continue
                        cell_img = gray[y_in0:y_in1, max(0, cx0) : min(gray.shape[1], cx1)]
                        if cell_img.size == 0 or int(np.sum(cell_img < 220)) < 4:
                            continue
                        cell_lut = cv2.LUT(cell_img, _fcf_lut)
                        cell_up = cv2.resize(cell_lut, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                        cell_pad = cv2.copyMakeBorder(cell_up, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
                        cell_bgr = cv2.cvtColor(cell_pad, cv2.COLOR_GRAY2BGR)
                        c_res = _run_rapidocr(cell_bgr, page=1)
                        cell_txt = " ".join(
                            str(r.get("text", "")).strip()
                            for r in sorted(c_res or [], key=lambda r: r["bbox"][0])
                            if str(r.get("text", "")).strip()
                        )
                        # Tight borderless recognition-only fallback when det splits or drops tiny decimal points (e.g. "0.05", "0.1")
                        if not re.search(r"\d+[.,]\d+", cell_txt) and not re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", cell_txt):
                            rec_raw = _run_rapidocr_rec_only(cv2.cvtColor(cell_up, cv2.COLOR_GRAY2BGR))
                            rec_txt = " ".join(str(t).strip() for t, _ in rec_raw if str(t).strip()).strip()
                            if rec_txt and (re.search(r"\d+[.,]\d+", rec_txt) or re.fullmatch(r"[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?", rec_txt)):
                                cell_txt = rec_txt
                                c_res = [{"text": rec_txt, "confidence": float(rec_raw[0][1]) if rec_raw else 0.85, "bbox": [cx0, y_in0, cx1 - cx0, y_in1 - y_in0]}]
                        if cell_txt:
                            cell_parts.append(cell_txt)
                            crop_used_toks.extend(c_res or [])
                    if cell_parts:
                        cand_crop_rest2 = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", " ".join(cell_parts).strip()).strip()
                        cand_fcf_txt2 = _join_fcf(lead_prefix, cand_crop_rest2)
                        cand_gdt2 = parse_gdt_frame(cand_fcf_txt2, default_unit=default_unit)
                        if cand_gdt2 is not None and (
                            cand_gdt is None
                            or (str(cand_gdt.get("characteristic", "")).lower() == "unknown" and str(cand_gdt2.get("characteristic", "")).lower() != "unknown")
                            or float(cand_gdt2.get("value") or 99.0) < float(cand_gdt.get("value") or 99.0)
                        ):
                            cand_crop_rest = cand_crop_rest2
                            cand_fcf_txt = cand_fcf_txt2
                            cand_gdt = cand_gdt2
                if cand_gdt is not None and (
                    init_gdt is None
                    or (str(init_gdt.get("characteristic", "")).lower() == "unknown" and str(cand_gdt.get("characteristic", "")).lower() != "unknown")
                    or float(init_gdt.get("value") or 0.0) >= 1.0
                    or float(cand_gdt.get("value") or 99.0) < float(init_gdt.get("value") or 99.0)
                ):
                    rest_str = cand_crop_rest
                    fcf_text = cand_fcf_txt
                    gdt_fcf = cand_gdt
            except Exception:
                pass
        if not rest_str or not re.search(r"\d", rest_str):
            continue
        if _CJK_CHAR_RE.search(rest_str):
            continue
        raw_inner_txt = f"{c0_str} {rest_str}".strip()
        has_dec_or_datum = bool(re.search(r"(?:^|\s|Ø)0?[.,]\d+", rest_str)) or bool(re.search(r"\b[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?\b", rest_str))
        has_explicit_sym = bool(
            (c0_str and (c0_str[0] in _GDT_LEAD_CHARS or c0_str.startswith("//")))
            or any(ch in _GDT_LEAD_CHARS for ch in raw_inner_txt)
            or "//" in raw_inner_txt
            or (sym_lead != "?" and has_dec_or_datum)
        )
        raw_inner_clean = re.sub(r"[|\[\]()\s]+", " ", raw_inner_txt).strip()
        is_bare_number_fcf = bool(re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?(?:\s*-\s*\d+)?", raw_inner_clean))
        matches_pill_bbox = any(
            _bbox_iou_xywh(fb, p["bbox"]) > 0.35
            or _bbox_contains_center(p["bbox"], fb, pad=6.0)
            or _bbox_contains_center(fb, p["bbox"], pad=6.0)
            for p in pills
        )
        # Reject FCF candidate without a recognized GD&T symbol when bare numeric -> only claim as pill balloon on raster or matched pill bbox
        if not has_explicit_sym and is_bare_number_fcf:
            bm_fcf = _BALLOON_INT_RE.fullmatch(re.sub(r"\s*-\s*", "-", raw_inner_clean))
            is_raster_pill_box = (not any(t.get("source") == "pymupdf" for t in tokens)) and 14 <= fh <= 56 and 40 <= fw <= 145 and not re.search(r"[.,]", raw_inner_clean)
            if bm_fcf and (matches_pill_bbox or is_raster_pill_box):
                if not _is_legend_pill_region(fb):
                    b_num_f = _format_balloon_match(bm_fcf)
                    _enrich_and_append(
                        cls="balloon",
                        bbox=fb,
                        text=str(b_num_f),
                        conf=0.88,
                        source="opencv+ocr" if (not c_rest or c_rest[0].get("source") != "pymupdf") else "opencv+pdf",
                        parsed={"balloon_number": b_num_f},
                        balloon_number=b_num_f,
                        balloon_source="existing",
                    )
                continue
            pdim_unv = _parse_dimension_with_hole_depth(rest_str, default_unit=default_unit, general_tolerance=gen_tol)
            if pdim_unv is None and raw_inner_clean and raw_inner_clean != rest_str:
                pdim_unv = _parse_dimension_with_hole_depth(raw_inner_clean, default_unit=default_unit, general_tolerance=gen_tol)
            if pdim_unv is not None:
                pdim_unv = {**pdim_unv, "needs_review": True, "note": "GD&T symbol unverified"}
                src_toks_u = c_rest if c_rest else crop_used_toks
                unv_conf = min([float(t.get("confidence", 0.70)) for t in src_toks_u] + [0.60])
                _enrich_and_append(
                    cls=_map_dimension_type_to_class(pdim_unv),
                    bbox=fb,
                    text=rest_str,
                    conf=unv_conf,
                    source="opencv+ocr" if (not c_rest or c_rest[0].get("source") != "pymupdf") else "opencv+pdf",
                    parsed=pdim_unv,
                )
                items[-1].needs_review = True
                if "gdt_symbol_unverified" not in items[-1].validation_flags:
                    items[-1].validation_flags.append("gdt_symbol_unverified")
                if "GD&T symbol unverified" not in items[-1].validation_messages:
                    items[-1].validation_messages.append("GD&T symbol unverified")
            continue
        if gdt_fcf is None:
            fcf_text = init_txt
            gdt_fcf = init_gdt
        # If vector C0 symbol_hint matched, only promote to GD&T if GD&T structure is backed (datum or sub-integer tolerance)
        if gdt_fcf is not None and str(gdt_fcf.get("characteristic", "")).lower() == "unknown" and sym_lead != "?":
            has_datum_ev = bool(gdt_fcf.get("datums")) or bool(re.search(r"\b[A-HJ-NP-Z](?:-[A-HJ-NP-Z])?\b", rest_str))
            has_dec_tol = bool(re.search(r"(?:^|\s|Ø)0?[.,]\d+", rest_str))
            if has_datum_ev or has_dec_tol:
                up_txt = f"{sym_lead} {rest_str}".strip()
                up_gdt = parse_gdt_frame(up_txt, default_unit=default_unit)
                if up_gdt is not None and str(up_gdt.get("characteristic", "")).lower() != "unknown":
                    fcf_text = up_txt
                    gdt_fcf = up_gdt
        # Bare number without verified GD&T symbol & without datum/decimal GD&T structure must not be typed as gdt_frame
        if gdt_fcf is not None and not has_explicit_sym:
            g_char_l = str(gdt_fcf.get("characteristic", "")).lower()
            has_datums = bool(gdt_fcf.get("datums"))
            g_val_f = float(gdt_fcf.get("value") or 0.0)
            is_unverified_bare = (g_char_l == "unknown" and not has_datums) or (not has_datums and g_val_f >= 1.0 and "." not in rest_str)
            if is_unverified_bare:
                bm_fcf2 = _BALLOON_INT_RE.fullmatch(re.sub(r"\s*-\s*", "-", rest_str.strip()))
                is_raster_pill_box2 = (not any(t.get("source") == "pymupdf" for t in tokens)) and 14 <= fh <= 56 and 40 <= fw <= 145 and not re.search(r"[.,]", rest_str)
                if bm_fcf2 and (matches_pill_bbox or is_raster_pill_box2):
                    if not _is_legend_pill_region(fb):
                        b_num_f2 = _format_balloon_match(bm_fcf2)
                        _enrich_and_append(
                            cls="balloon",
                            bbox=fb,
                            text=str(b_num_f2),
                            conf=0.88,
                            source="opencv+ocr" if (not c_rest or c_rest[0].get("source") != "pymupdf") else "opencv+pdf",
                            parsed={"balloon_number": b_num_f2},
                            balloon_number=b_num_f2,
                            balloon_source="existing",
                        )
                    continue
                pdim_unv2 = _parse_dimension_with_hole_depth(rest_str, default_unit=default_unit, general_tolerance=gen_tol)
                if pdim_unv2 is not None:
                    pdim_unv2 = {**pdim_unv2, "needs_review": True, "note": "GD&T symbol unverified"}
                    _enrich_and_append(
                        cls=_map_dimension_type_to_class(pdim_unv2),
                        bbox=fb,
                        text=rest_str,
                        conf=0.55,
                        source="opencv+ocr" if (not c_rest or c_rest[0].get("source") != "pymupdf") else "opencv+pdf",
                        parsed=pdim_unv2,
                    )
                    items[-1].needs_review = True
                    items[-1].validation_flags.append("gdt_symbol_unverified")
                    items[-1].validation_messages.append("GD&T symbol unverified")
                continue
        if gdt_fcf is not None:
            from inspection.parser import normalize_gdt_frame_text

            fcf_text = normalize_gdt_frame_text(fcf_text)
            src_toks = c_rest if c_rest else crop_used_toks
            fcf_conf = min([float(t.get("confidence", 0.85)) for t in src_toks] + [float(gdt_fcf.get("confidence", 0.85))]) if src_toks else float(gdt_fcf.get("confidence", 0.85))
            _enrich_and_append(
                cls="gdt_frame",
                bbox=fb,
                text=fcf_text,
                conf=fcf_conf,
                source="opencv+ocr" if (not c_rest or c_rest[0].get("source") != "pymupdf") else "opencv+pdf",
                parsed=gdt_fcf,
            )

    pill_balloon_count = 0
    read_pill_entries: list[dict[str, Any]] = []
    unread_pill_entries: list[dict[str, Any]] = []
    for pill in pills:
        pb = pill["bbox"]
        if any(_bbox_iou_xywh(pb, cb) > 0.35 or _bbox_contains_center(cb, pb, pad=2.0) for cb in claimed_bboxes):
            continue
        if _is_legend_pill_region(pb):
            continue
        px, py, pw, ph = pb
        inner = [
            t
            for t in tokens
            if (px - 2.0) <= (t["bbox"][0] + t["bbox"][2] / 2.0) <= (px + pw + 2.0)
            and (py - 3.0) <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= (py + ph + 3.0)
            and t["bbox"][2] <= 1.15 * pw
            and t["bbox"][3] <= max(1.55 * ph, ph + 14.0)
        ]
        resolved = _resolve_pill_balloon_number(
            gray,
            pill,
            inner,
            tokens,
            allow_crop_ocr=(len(pills) >= 3),
        )
        if resolved is None:
            # Check if this unread pill contour has actual interior digit ink (and is not in excluded tables/border)
            norm_sub_u, d_comps_u, _, u_style = _extract_clean_pill_digit_crop(gray, pb, str(pill.get("style") or "hollow"))
            has_interior_ink = (norm_sub_u is not None and len(d_comps_u) >= 1) or u_style in ("filled_endcaps", "filled")
            if has_interior_ink and not _is_in_sheet_border_zone(pb, "1", gray.shape[:2], sheet_border, views, tokens, inner_frames, is_confirmed_pill=True):
                b_class_u = _extract_pill_classification(pb, tokens, pill_style=u_style, legend=legend_info if isinstance(legend_info, dict) else None)
                unread_pill_entries.append({
                    "pill": pill,
                    "bbox": [int(v) for v in pb],
                    "pill_style": u_style,
                    "classification": b_class_u,
                })
                if u_style in ("filled_endcaps", "filled"):
                    claimed_bboxes.append([int(v) for v in pb])
            continue
        chosen_tok, b_num, pill_style = resolved
        raw_t = str(chosen_tok.get("text", "")).strip()
        if _is_in_sheet_border_zone(pb, raw_t, gray.shape[:2], sheet_border, views, tokens, inner_frames, is_confirmed_pill=True):
            continue
        b_class = _extract_pill_classification(pb, tokens, pill_style=pill_style, legend=legend_info if isinstance(legend_info, dict) else None)
        read_pill_entries.append({
            "pill": pill,
            "bbox": [int(v) for v in pb],
            "chosen_tok": chosen_tok,
            "b_num": b_num,
            "raw_t": raw_t,
            "conf": float(chosen_tok.get("confidence", 0.85)),
            "source": "opencv+ocr" if chosen_tok.get("source") != "pymupdf" else "opencv+pdf",
            "pill_style": pill_style,
            "classification": b_class,
            "inferred": False,
        })
        claimed_bboxes.append([int(v) for v in pb])

    # D.3: Sequence constraint for unread (or duplicate/out-of-range OCR) pills on raster/hybrid pages
    has_ocr_tokens = any(t.get("source") != "pymupdf" for t in tokens)
    if len(read_pill_entries) >= 2:
        for u_ent in unread_pill_entries:
            claimed_bboxes.append(u_ent["bbox"])
    if has_ocr_tokens and len(read_pill_entries) >= 2 and (len(read_pill_entries) + len(unread_pill_entries)) >= 3:
        total_p = len(read_pill_entries) + len(unread_pill_entries)
        # Demote lower-confidence duplicate integer reads or out-of-range reads (> total_p + 2) to unread_pill_entries
        by_bstr: dict[str, list[dict[str, Any]]] = {}
        kept_reads: list[dict[str, Any]] = []
        for entry in read_pill_entries:
            bs = str(entry["b_num"])
            if bs.isdigit() and ((int(bs) > total_p + 2 and float(entry.get("conf", 0.0)) < 0.88) or int(bs) > 100):
                unread_pill_entries.append({
                    "pill": entry["pill"],
                    "bbox": entry["bbox"],
                    "pill_style": entry["pill_style"],
                    "classification": entry["classification"],
                })
                continue
            by_bstr.setdefault(bs, []).append(entry)
        for bs, group in by_bstr.items():
            if len(group) == 1:
                kept_reads.append(group[0])
            else:
                group.sort(key=lambda e: -e["conf"])
                primary_e = group[0]
                kept_reads.append(primary_e)
                p_box = primary_e["bbox"]
                p_cx = p_box[0] + p_box[2] / 2.0
                p_cy = p_box[1] + p_box[3] / 2.0
                p_in_notes = bool(
                    (notes_bbox and _bbox_contains_center(notes_bbox, p_box, pad=max(140.0, 2.8 * p_box[2])))
                    or (has_real_inner_notes and inner_notes_bbox and _bbox_contains_center(inner_notes_bbox, p_box, pad=max(140.0, 2.8 * p_box[2])))
                )
                for dup in group[1:]:
                    d_box = dup["bbox"]
                    d_cx = d_box[0] + d_box[2] / 2.0
                    d_cy = d_box[1] + d_box[3] / 2.0
                    d_in_notes = bool(
                        (notes_bbox and _bbox_contains_center(notes_bbox, d_box, pad=max(140.0, 2.8 * d_box[2])))
                        or (has_real_inner_notes and inner_notes_bbox and _bbox_contains_center(inner_notes_bbox, d_box, pad=max(140.0, 2.8 * d_box[2])))
                    )
                    # Preserve bilingual/dual-column note duplicates (e.g. Japanese & English notes sharing #28..#34,
                    # allowing vertical offset when one language wraps across extra lines)
                    is_bilingual_note_dup = (
                        (p_in_notes and d_in_notes)
                        and float(dup.get("conf", 0.0)) >= 0.85
                        and float(primary_e.get("conf", 0.0)) >= 0.85
                        and abs(d_cx - p_cx) >= max(120.0, 2.5 * p_box[2])
                        and abs(d_cy - p_cy) <= max(90.0, 4.5 * p_box[3])
                    ) or (
                        (p_in_notes or d_in_notes)
                        and float(dup.get("conf", 0.0)) >= 0.85
                        and float(primary_e.get("conf", 0.0)) >= 0.85
                        and abs(d_cx - p_cx) >= max(120.0, 2.5 * p_box[2])
                        and abs(d_cy - p_cy) <= max(28.0, 1.8 * p_box[3])
                    )
                    if is_bilingual_note_dup:
                        kept_reads.append(dup)
                    else:
                        unread_pill_entries.append({
                            "pill": dup["pill"],
                            "bbox": dup["bbox"],
                            "pill_style": dup["pill_style"],
                            "classification": dup["classification"],
                        })
        read_pill_entries = kept_reads

        if unread_pill_entries:
            used_base_ints: set[int] = set()
            for e in read_pill_entries:
                b_str = str(e["b_num"]).strip()
                m_sub = re.match(r"^(\d+)(?:[-_.]\d+|[A-HJ-NP-Z])?$", b_str)
                if m_sub:
                    used_base_ints.add(int(m_sub.group(1)))

            max_int = max(used_base_ints) if used_base_ints else 0
            internal_gaps = [n for n in range(1, max_int + 1) if n not in used_base_ints]

            missing_seq: list[int] = []
            num_unread = len(unread_pill_entries)
            take_internal = internal_gaps[:num_unread]
            missing_seq.extend(take_internal)
            leftover_unread = num_unread - len(take_internal)
            if leftover_unread > 0:
                for k in range(1, leftover_unread + 1):
                    missing_seq.append(max_int + k)

            rem_unread = list(unread_pill_entries)
            rem_missing = list(missing_seq)
            inferred_pairs: list[tuple[dict[str, Any], int]] = []

            # Step 1: Match unread pills stacked directly above/below an adjacent read pill in the same column
            changed_stack = True
            while changed_stack and rem_unread and rem_missing:
                changed_stack = False
                for u_ent in list(rem_unread):
                    up = u_ent["pill"]
                    ux, uy, uw, uh = u_ent["bbox"]
                    matched_n: Optional[int] = None
                    for r_ent in read_pill_entries:
                        if not str(r_ent["b_num"]).isdigit():
                            continue
                        rn = int(str(r_ent["b_num"]))
                        rp = r_ent["pill"]
                        if abs(up["cx"] - rp["cx"]) <= 0.75 * uw:
                            dy_stack = up["cy"] - rp["cy"]
                            if 0.7 * uh <= dy_stack <= 3.0 * uh and (rn + 1) in rem_missing:
                                matched_n = rn + 1
                                break
                            if -3.0 * uh <= dy_stack <= -0.7 * uh and (rn - 1) in rem_missing:
                                matched_n = rn - 1
                                break
                    if matched_n is not None:
                        rem_unread.remove(u_ent)
                        rem_missing.remove(matched_n)
                        inferred_pairs.append((u_ent, matched_n))
                        read_pill_entries.append({
                            "pill": u_ent["pill"],
                            "bbox": u_ent["bbox"],
                            "chosen_tok": {"text": str(matched_n), "confidence": 0.60, "source": "sequence_inferred"},
                            "b_num": matched_n,
                            "raw_t": str(matched_n),
                            "conf": 0.60,
                            "source": "opencv+ocr",
                            "pill_style": u_ent["pill_style"],
                            "classification": u_ent["classification"],
                            "inferred": True,
                        })
                        changed_stack = True
                        break

            # Step 2: Assign remaining missing numbers in positional order
            if rem_unread and len(rem_unread) == len(rem_missing):
                rem_unread.sort(
                    key=lambda u: (
                        1 if (notes_bbox and _bbox_contains_center(notes_bbox, u["bbox"], pad=25.0)) else 0,
                        round(u["pill"]["cy"] / max(24.0, float(u["bbox"][3]))),
                        u["pill"]["cx"],
                    )
                )
                rem_missing.sort()
                for u_ent, inf_n in zip(rem_unread, rem_missing):
                    read_pill_entries.append({
                        "pill": u_ent["pill"],
                        "bbox": u_ent["bbox"],
                        "chosen_tok": {"text": str(inf_n), "confidence": 0.60, "source": "sequence_inferred"},
                        "b_num": inf_n,
                        "raw_t": str(inf_n),
                        "conf": 0.60,
                        "source": "opencv+ocr",
                        "pill_style": u_ent["pill_style"],
                        "classification": u_ent["classification"],
                        "inferred": True,
                    })

    for entry in read_pill_entries:
        pill = entry["pill"]
        pb = entry["bbox"]
        b_num = entry["b_num"]
        pill_style = entry["pill_style"]
        b_class = entry["classification"]
        is_inf = bool(entry.get("inferred"))
        pill_balloon_count += 1
        p_dict: dict[str, Any] = {
            "balloon_number": b_num,
            "center": [pill["cx"], pill["cy"]],
            "pill": True,
            "pill_style": pill_style,
            "classification": b_class,
        }
        if is_inf:
            p_dict["inferred_from_sequence"] = True
            p_dict["note"] = "number inferred from sequence"
            p_dict["needs_review"] = True
        _enrich_and_append(
            cls="balloon",
            bbox=pb,
            text=entry["raw_t"],
            conf=entry["conf"],
            source=entry["source"],
            parsed=p_dict,
            balloon_number=b_num,
            balloon_source="existing",
        )
        if is_inf:
            if "number_inferred_from_sequence" not in items[-1].validation_flags:
                items[-1].validation_flags.append("number_inferred_from_sequence")
            if "number inferred from sequence" not in items[-1].validation_messages:
                items[-1].validation_messages.append("number inferred from sequence")
            items[-1].needs_review = True

    _filled_circ_ocr_calls = 0
    for circ in circles:
        if any(_bbox_iou_xywh(circ["bbox"], cb) > 0.20 or _bbox_contains_center(cb, circ["bbox"], pad=3.0) for cb in claimed_bboxes):
            continue
        r = circ["r"]
        inner = [
            t
            for t in tokens
            if math.hypot(
                (t["bbox"][0] + t["bbox"][2] / 2.0) - circ["cx"],
                (t["bbox"][1] + t["bbox"][3] / 2.0) - circ["cy"],
            )
            <= max(10.0, 0.72 * r)
            and max(t["bbox"][2], t["bbox"][3]) <= 2.6 * r
        ]
        # Solid filled dark circular balloons (e.g. blue/red/green bubbles with white digits):
        # invert interior crop and run fast recognition-only OCR when full-sheet OCR missed them.
        if not inner and circ.get("filled") and pill_balloon_count < 3 and _filled_circ_ocr_calls < 64:
            cx0, cy0, cw0, ch0 = [int(v) for v in circ["bbox"][:4]]
            ins = max(2, int(round(0.14 * min(cw0, ch0))))
            ccrop = gray[max(0, cy0 + ins) : min(gray.shape[0], cy0 + ch0 - ins), max(0, cx0 + ins) : min(gray.shape[1], cx0 + cw0 - ins)]
            if ccrop.size >= 36 and float(np.median(ccrop)) < 155.0:
                _filled_circ_ocr_calls += 1
                try:
                    from inspection.ingest import _run_rapidocr_rec_only
                    # Mask outer corners to background gray so dark-disk inversion isolates only white digits
                    ch_c, cw_c = ccrop.shape[:2]
                    yy_c, xx_c = np.ogrid[:ch_c, :cw_c]
                    dn_c = np.sqrt(((xx_c - cw_c / 2.0) / max(1.0, cw_c / 2.0)) ** 2 + ((yy_c - ch_c / 2.0) / max(1.0, ch_c / 2.0)) ** 2)
                    clean_c = ccrop.copy()
                    bg_val = int(round(float(np.median(ccrop[dn_c <= 0.85])))) if np.any(dn_c <= 0.85) else 100
                    clean_c[dn_c > 0.90] = bg_val
                    inv = 255 - clean_c
                    cup = cv2.resize(inv, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
                    _, cbin = cv2.threshold(cup, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    cpad = cv2.copyMakeBorder(cbin, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
                    rec_c = _run_rapidocr_rec_only(cv2.cvtColor(cpad, cv2.COLOR_GRAY2BGR), use_crop_cache=True)
                    for rtxt_c, rconf_c in (rec_c or []):
                        rt_s = str(rtxt_c or "").strip()
                        if re.fullmatch(r"\d{1,3}", rt_s) and 1 <= int(rt_s) <= 200 and float(rconf_c or 0.0) >= 0.55:
                            inner = [{"text": rt_s, "bbox": circ["bbox"], "confidence": float(rconf_c), "source": "rapidocr_filled_circle"}]
                            break
                except Exception:
                    pass
        # Check if this round circle is a B1/B2 revision marker -> link to revision table row instead of balloon!
        rev_hit = next(
            (str(t.get("text", "")).strip() for t in inner if _REVISION_MARKER_RE.match(str(t.get("text", "")).strip())),
            None,
        )
        if rev_hit is not None:
            _link_revision_marker(rev_hit, circ["bbox"])
            continue
        # On drawings that use stadium pill capsules (>= 3 pills detected), round circles are part geometry or revision markers
        if pill_balloon_count >= 3:
            continue
        selected = _select_balloon_token(inner, r)
        if selected is None:
            continue
        chosen_tok, b_num = selected
        raw_t = str(chosen_tok.get("text", "")).strip()
        if _is_in_sheet_border_zone(circ["bbox"], raw_t, gray.shape[:2], sheet_border, views, tokens, inner_frames) or _is_legend_pill_region(circ["bbox"]):
            continue
        _enrich_and_append(
            cls="balloon",
            bbox=circ["bbox"],
            text=raw_t,
            conf=float(chosen_tok.get("confidence", 0.85)),
            source="opencv+ocr" if chosen_tok.get("source") != "pymupdf" else "opencv+pdf",
            parsed={"balloon_number": b_num, "center": [circ["cx"], circ["cy"]], "radius": r},
            balloon_number=b_num,
            balloon_source="existing",
        )

    # Filter a lone high-numbered false-positive balloon (e.g. '#72' on an unballooned drawing where #1..#35 do not exist)
    detected_balloons_p2 = [it for it in items if it.cls == "balloon" and not it.in_ignored_view]
    if len(detected_balloons_p2) == 1 and len(tokens) >= 10:
        lone_b = detected_balloons_p2[0]
        m_lone = re.match(r"^(\d+)", str(lone_b.balloon_number or "").strip())
        lone_num = int(m_lone.group(1)) if m_lone else 1
        if lone_num > 35:
            items = [it for it in items if it.id != lone_b.id]

    _datum_ocr_calls = 0
    for db in datum_boxes:
        bx = db["bbox"]
        if any(_bbox_iou_xywh(bx, cb) > 0.35 or _bbox_contains_center(cb, bx, pad=4.0) for cb in claimed_bboxes):
            continue
        if any(_bbox_contains_center(f["bbox"], bx, pad=6.0) or _bbox_iou_xywh(bx, f["bbox"]) > 0.10 for f in fcf_boxes):
            continue
        inner = [t for t in tokens if _bbox_contains_center(bx, t["bbox"], pad=3.0)]
        is_digit_confusion = len(inner) == 1 and bool(re.fullmatch(r"[0-9]", str(inner[0].get("text", "")).strip()))
        if (not inner or is_digit_confusion) and len(tokens) >= 15 and db.get("kind") == "square" and _datum_ocr_calls < 16:
            # Datum letter inside small square box missed/misread (e.g. '8' for 'B'): read via fast rec-only first, then padded crop-OCR
            dx0, dy0, dw0, dh0 = [int(v) for v in bx[:4]]
            if dw0 > 120 or dh0 > 120:
                continue
            dcrop = gray[max(0, dy0 + 2) : min(gray.shape[0], dy0 + dh0 - 2), max(0, dx0 + 2) : min(gray.shape[1], dx0 + dw0 - 2)]
            if dcrop.size > 0 and min(dcrop.shape[:2]) >= 8 and int(np.sum(dcrop < 175)) >= 5:
                _datum_ocr_calls += 1
                try:
                    from inspection.ingest import _run_rapidocr, _run_rapidocr_rec_only
                    for dc_img in ([dcrop, 255 - dcrop] if float(np.mean(dcrop)) < 155.0 else [dcrop]):
                        dup = cv2.resize(dc_img, None, fx=2.8, fy=2.8, interpolation=cv2.INTER_CUBIC)
                        dpad = cv2.copyMakeBorder(dup, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                        d_bgr = cv2.cvtColor(dpad, cv2.COLOR_GRAY2BGR)
                        rescued: list[dict[str, Any]] = []
                        # Fast recognition-only pass skips the slow text detector network on tiny datum boxes
                        rec_d = _run_rapidocr_rec_only(d_bgr, use_crop_cache=True)
                        for rtxt_d, rconf_d in (rec_d or []):
                            dt_s = str(rtxt_d or "").strip(" -|[]()")
                            if _DATUM_SINGLE_LETTER_RE.match(dt_s) and float(rconf_d or 0.0) >= 0.72:
                                rescued = [{"text": dt_s, "bbox": bx, "confidence": float(rconf_d), "source": "rapidocr_rec_crop"}]
                                break
                        if not rescued:
                            d_res = _run_rapidocr(d_bgr, page=1)
                            for dt in d_res:
                                dt_s = str(dt.get("text", "")).strip(" -|[]()")
                                if _DATUM_SINGLE_LETTER_RE.match(dt_s):
                                    rescued = [{"text": dt_s, "bbox": bx, "confidence": float(dt.get("confidence", 0.85)), "source": "rapidocr_crop"}]
                                    break
                        if rescued:
                            inner = rescued
                            break
                except Exception:
                    pass
        if len(inner) != 1:
            continue
        raw_t = str(inner[0].get("text", "")).strip()
        if _is_in_sheet_border_zone(bx, raw_t, gray.shape[:2], sheet_border, views, tokens, inner_frames):
            continue
        m = _DATUM_SINGLE_LETTER_RE.match(raw_t) or _DATUM_HYPHEN_RE.match(raw_t)
        if m:
            _enrich_and_append(
                cls="datum_label",
                bbox=bx,
                text=raw_t,
                conf=float(inner[0].get("confidence", 0.85)),
                source="opencv+ocr" if inner[0].get("source") != "pymupdf" else "opencv+pdf",
                parsed={"datum": m.group(1), "box_kind": db["kind"]},
            )

    # ------------------------------------------------------------------
    # Pass 2b: Recover diagonally angled callouts (±45 deg, e.g. C0.5, (4.29), R2, R0.2MAX) in compact active views
    # ------------------------------------------------------------------
    active_compact_views = [
        v for v in (views or [])
        if not v.get("is_ignored")
        and isinstance(v.get("bbox"), (list, tuple))
        and len(v["bbox"]) >= 4
        and 80 <= v["bbox"][2] <= 1200
        and 80 <= v["bbox"][3] <= 1200
        and (v["bbox"][2] * v["bbox"][3]) <= 550_000
    ]
    if active_compact_views and len(active_compact_views) <= 8 and any(t.get("source") != "pymupdf" for t in tokens):
        try:
            from inspection.ingest import _run_rapidocr
            _diag_lut = np.array(
                [int(min(255, round(((v / 228.0) ** 1.8) * 220))) if v < 228 else 255 for v in range(256)],
                dtype=np.uint8,
            )
            _diag_skip_re = re.compile(r"^(?:SCALE|SECTION|DETAIL|VIEW|NO\s+BURRS?|NATURAL)\b", re.I)
            _rot_scale = 1.6
            raw_diag_cands: list[dict[str, Any]] = []
            for v_info in active_compact_views:
                vx, vy, vw, vh = [int(z) for z in v_info["bbox"][:4]]
                vx0, vy0 = max(0, vx), max(0, vy)
                vx1, vy1 = min(gray.shape[1], vx + vw), min(gray.shape[0], vy + vh)
                cw_v, ch_v = vx1 - vx0, vy1 - vy0
                if cw_v < 60 or ch_v < 60:
                    continue
                vcrop_d = cv2.LUT(gray[vy0:vy1, vx0:vx1], _diag_lut)
                # Cap rotated canvas <= 920px so RapidOCR stays fast and hits the disk crop cache
                eff_scale = min(_rot_scale, max(0.75, 888.0 / max(1.0, math.hypot(cw_v, ch_v))))
                vcrop_up = cv2.resize(vcrop_d, None, fx=eff_scale, fy=eff_scale, interpolation=cv2.INTER_CUBIC)
                uh_v, uw_v = vcrop_up.shape[:2]
                side_d = int(math.hypot(uw_v, uh_v)) + 32
                for ang in (-45.0, 45.0):
                    M_d = cv2.getRotationMatrix2D((uw_v / 2.0, uh_v / 2.0), ang, 1.0)
                    M_d[0, 2] += (side_d - uw_v) / 2.0
                    M_d[1, 2] += (side_d - uh_v) / 2.0
                    M_inv = cv2.invertAffineTransform(M_d)
                    rc_d = cv2.warpAffine(vcrop_up, M_d, (side_d, side_d), borderValue=255)
                    for rt in _run_rapidocr(cv2.cvtColor(rc_d, cv2.COLOR_GRAY2BGR), page=1) or []:
                        rtxt = str(rt.get("text") or "").strip()
                        rconf = float(rt.get("confidence") or 0.0)
                        if rconf < 0.78 or not rtxt or not re.search(r"\d", rtxt) or _diag_skip_re.search(rtxt):
                            continue
                        if re.fullmatch(r"\d", rtxt) or _CJK_CHAR_RE.search(rtxt):
                            continue
                        # Normalize full-width parens and clipped leading parens on recovered tokens
                        rtxt = rtxt.replace("（", "(").replace("）", ")")
                        rx, ry, rw, rh = [float(z) for z in rt["bbox"][:4]]
                        corners_r = np.array(
                            [[rx, ry, 1.0], [rx + rw, ry, 1.0], [rx + rw, ry + rh, 1.0], [rx, ry + rh, 1.0]],
                            dtype=np.float64,
                        )
                        pts_orig = (corners_r @ M_inv.T) / eff_scale
                        ox0 = max(vx0, int(round(float(np.min(pts_orig[:, 0])) + vx0)))
                        oy0 = max(vy0, int(round(float(np.min(pts_orig[:, 1])) + vy0)))
                        ox1 = min(vx1, int(round(float(np.max(pts_orig[:, 0])) + vx0)))
                        oy1 = min(vy1, int(round(float(np.max(pts_orig[:, 1])) + vy0)))
                        obox = [ox0, oy0, max(6, ox1 - ox0), max(6, oy1 - oy0)]
                        if obox[2] * obox[3] > 28000:
                            continue
                        if any(_bbox_contains_center(ex, obox, pad=2.0) for ex in excluded_for_chars):
                            continue
                        if any(_bbox_contains_center(cb, obox, pad=4.0) or _bbox_iou_xywh(cb, obox) > 0.18 for cb in claimed_bboxes):
                            continue
                        p_diag = _parse_dimension_with_hole_depth(rtxt, default_unit=default_unit, general_tolerance=gen_tol)
                        if p_diag is None:
                            continue
                        # Reject garbled angled OCR candidates that themselves contain flattened stacked-tolerance junk
                        # or unparsed suffixes so they never swallow/delete clean vertical or horizontal dimensions.
                        from inspection.stacked_tol_ocr import looks_like_stacked_tol_artifact
                        if looks_like_stacked_tol_artifact(rtxt, p_diag) or "unparsed suffix" in str(p_diag.get("note") or "").lower():
                            continue
                        clean_bonus = 1
                        pref_bonus = 2 if re.match(r"^(?:\(|[RCØ])", rtxt, re.I) else 0
                        raw_diag_cands.append({
                            "text": rtxt,
                            "bbox": obox,
                            "confidence": rconf,
                            "source": "ocr_rot45",
                            "_score": (clean_bonus, pref_bonus, len(rtxt), rconf),
                        })

            raw_diag_cands.sort(key=lambda c: c["_score"], reverse=True)
            _accepted_diag: list[dict[str, Any]] = []
            for dc in raw_diag_cands:
                obox = dc["bbox"]
                rtxt = dc["text"]
                if any(_bbox_iou_xywh(ad["bbox"], obox) > 0.15 or _bbox_contains_center(ad["bbox"], obox, pad=4.0) for ad in _accepted_diag):
                    continue
                # Check overlapping horizontal/vertical tokens: only skip if existing token parses cleanly & is at least as complete
                overlap_idxs = [
                    idx_t for idx_t, et in enumerate(tokens)
                    if re.search(r"\d", str(et.get("text") or ""))
                    and (
                        _bbox_iou_xywh(et["bbox"], obox) > 0.15
                        or _bbox_contains_center(et["bbox"], obox, pad=4.0)
                        or _bbox_contains_center(obox, et["bbox"], pad=4.0)
                    )
                ]
                should_skip_diag = False
                replace_idxs: list[int] = []
                for idx_t in overlap_idxs:
                    et_txt = str(tokens[idx_t].get("text") or "").strip()
                    p_ex = _parse_dimension_with_hole_depth(et_txt, default_unit=default_unit, general_tolerance=gen_tol)
                    ex_is_weak = (
                        p_ex is None
                        or "unparsed suffix" in str(p_ex.get("note") or "").lower()
                        or (re.fullmatch(r"\d+(?:[.,]\d+)?!?", et_txt) and len(rtxt) > len(et_txt))
                    )
                    if ex_is_weak and len(rtxt) > len(et_txt):
                        replace_idxs.append(idx_t)
                    else:
                        should_skip_diag = True
                        break
                if should_skip_diag:
                    continue
                for ridx in sorted(replace_idxs, reverse=True):
                    tokens.pop(ridx)
                tok_new = {"text": rtxt, "bbox": obox, "confidence": dc["confidence"], "source": "ocr_rot45"}
                tokens.append(tok_new)
                _accepted_diag.append(tok_new)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Pass 3: Rule-based classification over callouts + tokens
    # ------------------------------------------------------------------
    candidates = _split_fused_callouts(_merge_gdt_and_prefix_callouts(tokens, callouts))
    # Suppress bare single/short numeric sub-fragments strictly inside a wider candidate on the same baseline
    # (prevents redundant '5' inside '3XR0.25' from leaving '3XR0.25' and '5 +0.18/0' split)
    filtered_cands: list[dict[str, Any]] = []
    for idx_c, c_it in enumerate(candidates):
        ct_s = str(c_it.get("text", "")).strip()
        cb_s = c_it.get("bbox") or [0, 0, 0, 0]
        if len(ct_s) <= 3 and re.fullmatch(r"[\d.]+", ct_s) and len(cb_s) >= 4:
            c_cx = float(cb_s[0]) + float(cb_s[2]) / 2.0
            c_cy = float(cb_s[1]) + float(cb_s[3]) / 2.0
            if any(
                idx_o != idx_c
                and len(str(o_it.get("text", "")).strip()) > len(ct_s) + 1
                and ct_s in str(o_it.get("text", "")).strip()
                and (o_it["bbox"][0] - 4) <= c_cx <= (o_it["bbox"][0] + o_it["bbox"][2] + 4)
                and (o_it["bbox"][1] - 4) <= c_cy <= (o_it["bbox"][1] + o_it["bbox"][3] + 4)
                for idx_o, o_it in enumerate(candidates)
                if isinstance(o_it.get("bbox"), (list, tuple)) and len(o_it["bbox"]) >= 4
            ):
                continue
        filtered_cands.append(c_it)
    candidates = filtered_cands
    dual_raw_candidates: list[dict[str, Any]] = []
    pending_over_qualifiers: list[dict[str, Any]] = []

    for cand in candidates:
        bbox = [int(v) for v in cand["bbox"][:4]]
        text = str(cand.get("text", "")).strip()
        if not text:
            continue
        # Fix common CAD OCR confusions before CJK/dimension filters (e.g. '15±0.丨' -> '15±0.1', '40°±1 O' -> '40°±1°')
        text = re.sub(r"(?<=[\d.])丨|丨(?=[\d.])", "1", text)
        text = re.sub(r"(°\s*[±+-]\s*\d+(?:\.\d+)?)\s*[Oo]\b", r"\1°", text)
        text = re.sub(r"\b(R\d+(?:[.,]\d+)?)\s*MA\b", r"\1 MAX", text, flags=re.I)
        text = re.sub(r"^(\(?\s*)[gq9]\s*(?=\d+(?:[.,]\d+)?\s*(?:MAX|MIN))", r"\1Ø", text, flags=re.I)
        text = re.sub(r"^R[1o]\s*(0\.8|1\.6|3\.2|6\.3|12\.5|25)/?$", r"Ra\1", text)
        text = re.sub(r"^(0[:.]?8|1[:.]?6|3[:.]?2|6[:.]?3|12[:.]?5)/$", lambda m: "Ra " + m.group(1).replace(":", "."), text)
        if re.fullmatch(r"D(\d)", text):
            bx_d8, by_d8, bw_d8, bh_d8 = bbox
            has_dual_d8 = any(
                re.search(r"0?\.\d{2,4}", str(tk.get("text", "")))
                and abs((tk["bbox"][0] + tk["bbox"][2] / 2.0) - (bx_d8 + bw_d8 / 2.0)) <= max(90.0, 2.5 * bw_d8)
                and -10.0 <= (tk["bbox"][1] - (by_d8 + bh_d8)) <= max(36.0, 1.5 * bh_d8)
                for tk in tokens
            )
            if has_dual_d8 or _detect_vector_diameter_symbol(gray, bbox):
                text = f"Ø{text[1:]}"

        text = re.sub(r"^(?:[Ø⌀ø∅]?\s*\d,\d\s+)?[pg](?=\d+(?:[.,]\d+)?\b)", "Ø", text)
        text = re.sub(r"\bOVER\s+[gp](?=\d+(?:[.,]\d+)?\b)", "OVER Ø", text, flags=re.I)

        # Skip sheet-border zone markers (1..8, A..H) near/outside `layout['sheet_border']`, inner frames, or outer edges
        if _is_in_sheet_border_zone(bbox, text, gray.shape[:2], sheet_border, views, tokens, inner_frames):
            continue

        # Skip title block / revision table / legend / notes body / CJK text (CJK kept only in notes)
        if any(_bbox_contains_center(ex, bbox, pad=10.0) for ex in excluded_for_chars):
            continue
        in_active_view = any(
            not v.get("ignore_for_inspection") and v.get("bbox") and _bbox_contains_center(v["bbox"], bbox)
            for v in (views or [])
        )
        if notes_bbox and _bbox_contains_center(notes_bbox, bbox):
            _in_outer_note_line = any(
                isinstance(ne.get("bbox"), (list, tuple)) and len(ne["bbox"]) >= 4
                and _bbox_contains_center(ne["bbox"], bbox, pad=10.0)
                for ne in (notes_area.get("numbered_notes") or [])
            )
            _is_clean_outer_dim = (
                _parse_dimension_with_hole_depth(text, default_unit=default_unit, general_tolerance=gen_tol) is not None
                and not _is_non_dimension_noise(text)
            )
            if not (_is_clean_outer_dim and (in_active_view or (not _in_outer_note_line and bool(notes_area.get("numbered_notes"))))):
                continue
        if has_real_inner_notes and inner_notes_bbox and _bbox_contains_center(inner_notes_bbox, bbox):
            _in_w, _in_h = inner_notes_bbox[2], inner_notes_bbox[3]
            _is_giant_inner_union = (_in_w > 0.35 * gray.shape[1] and _in_h > 0.30 * gray.shape[0])
            if not _is_giant_inner_union:
                _in_actual_note_line = any(
                    isinstance(ne.get("bbox"), (list, tuple)) and len(ne["bbox"]) >= 4
                    and _bbox_contains_center(ne["bbox"], bbox, pad=10.0)
                    for ne in (
                        list(inner_notes_area.get("numbered_notes") or [])
                        + list(inner_notes_area.get("cjk_notes") or [])
                    )
                )
                _is_clean_dim_tok = _parse_dimension_with_hole_depth(text, default_unit=default_unit, general_tolerance=gen_tol) is not None
                if not (_is_clean_dim_tok and (in_active_view or not _in_actual_note_line)):
                    continue
        if _CJK_CHAR_RE.search(text):
            continue

        # Separate balloon numbers from diagram values: never treat text inside any detected balloon as a dimension
        if any(
            it.cls == "balloon" and _bbox_contains_center(it.bbox, bbox, pad=4.0)
            for it in items
        ):
            continue

        # Skip if already claimed (unless priority GD&T replacing single tokens)
        if any(
            _bbox_iou_xywh(bbox, cb) > 0.45 or _bbox_contains_center(cb, bbox, pad=2.0)
            for cb in claimed_bboxes
        ):
            continue

        conf = float(cand.get("confidence", 0.85))
        src = "rule_pdf" if cand.get("source") == "pymupdf" else "rule_ocr"

        # 3a0. Revision marker token e.g. "B 1", "B2" -> link to revision table row instead of balloon or dimension
        if _REVISION_MARKER_RE.match(text):
            _link_revision_marker(text, bbox)
            continue

        # 3a. Enclosed Unicode balloon symbols (① .. ㉟) even without outer contour (never legend pills)
        if text in _ENCLOSED_BALLOON_MAP:
            if _is_legend_pill_region(bbox):
                continue
            b_num = _ENCLOSED_BALLOON_MAP[text]
            _enrich_and_append(
                cls="balloon",
                bbox=bbox,
                text=text,
                conf=conf,
                source=src,
                parsed={"balloon_number": b_num},
                balloon_number=b_num,
                balloon_source="existing",
            )
            continue

        # 3b. Explicit hyphenated/bracketed datum label e.g. `-A-` or boxed single datum letter inside view
        dm = _DATUM_HYPHEN_RE.match(text)
        if dm:
            _enrich_and_append(
                cls="datum_label",
                bbox=bbox,
                text=text,
                conf=conf,
                source=src,
                parsed={"datum": dm.group(1), "box_kind": "hyphenated"},
            )
            continue
        dm_s = _DATUM_SINGLE_LETTER_RE.match(text)
        in_any_fcf = any(
            _bbox_contains_center(f["bbox"], bbox, pad=8.0) or _bbox_iou_xywh(f["bbox"], bbox) > 0.05
            for f in fcf_boxes
        )
        has_left_num_on_row = any(
            re.search(r"\d", str(ot.get("text", "")))
            and abs((ot["bbox"][1] + ot["bbox"][3] / 2.0) - (bbox[1] + bbox[3] / 2.0)) <= max(14.0, 0.8 * bbox[3])
            and 0.0 <= (bbox[0] - (ot["bbox"][0] + ot["bbox"][2])) <= max(65.0, 3.0 * bbox[3])
            for ot in tokens
        )
        if dm_s and not in_any_fcf and not has_left_num_on_row and views and any(_bbox_contains_center(v["bbox"], bbox) for v in views if isinstance(v.get("bbox"), (list, tuple))):
            bx, by, bw, bh = bbox
            pad_d = max(14, int(0.85 * max(bw, bh)))
            y0d, y1d = max(0, by - pad_d), min(gray.shape[0], by + bh + pad_d)
            x0d, x1d = max(0, bx - pad_d), min(gray.shape[1], bx + bw + pad_d)
            patch = gray[y0d:y1d, x0d:x1d]
            if patch.size > 0 and patch.shape[0] > bh + 6 and patch.shape[1] > bw + 6:
                dark_p = patch < 185
                lx_lo = max(0, (bx - 4) - x0d)
                lx_hi = min(dark_p.shape[1], (bx + bw + 4) - x0d)
                ly_lo = max(0, (by - 4) - y0d)
                ly_hi = min(dark_p.shape[0], (by + bh + 4) - y0d)
                top_b = float(np.max(np.mean(dark_p[: max(3, (by - y0d)), lx_lo:lx_hi], axis=1))) if (by > y0d and lx_hi > lx_lo) else 0.0
                bot_b = float(np.max(np.mean(dark_p[max(0, by + bh - y0d) :, lx_lo:lx_hi], axis=1))) if (y1d > by + bh and lx_hi > lx_lo) else 0.0
                lft_b = float(np.max(np.mean(dark_p[ly_lo:ly_hi, : max(3, (bx - x0d))], axis=0))) if (bx > x0d and ly_hi > ly_lo) else 0.0
                rgt_b = float(np.max(np.mean(dark_p[ly_lo:ly_hi, max(0, bx + bw - x0d) :], axis=0))) if (x1d > bx + bw and ly_hi > ly_lo) else 0.0
                if top_b >= 0.65 and bot_b >= 0.65 and lft_b >= 0.65 and rgt_b >= 0.65:
                    _enrich_and_append(
                        cls="datum_label",
                        bbox=[bx - 4, by - 4, bw + 8, bh + 8],
                        text=dm_s.group(1),
                        conf=conf,
                        source=src,
                        parsed={"datum": dm_s.group(1), "box_kind": "square"},
                    )
                    continue

        # 3c. GD&T feature control frame (including missed-symbol candidates such as "00,2 [.008] A")
        text_gdt_cand = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", text).strip()
        text_gdt_cand = re.sub(r"(?:^|(?<=[\s|]))[DQ](?=\s*0?[.,]\d)", "Ø", text_gdt_cand)
        has_explicit_sym_3c = bool(
            text_gdt_cand.startswith("//")
            or "//" in text_gdt_cand
            or any(ch in _GDT_LEAD_CHARS for ch in text_gdt_cand)
        )
        raw_clean_3c = re.sub(r"[|\[\]()\s]+", " ", text_gdt_cand).strip()
        is_bare_num_3c = bool(re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?(?:\s*-\s*\d+)?", raw_clean_3c))
        is_bare_sub1_fcf_cand = bool(not has_explicit_sym_3c and re.fullmatch(r"0[.,]\d{1,3}", raw_clean_3c))
        gdt = (
            None
            if (not has_explicit_sym_3c and is_bare_num_3c and not is_bare_sub1_fcf_cand)
            else parse_gdt_frame(text_gdt_cand, default_unit=default_unit)
        )
        # If vector symbol in C0 wasn't caught by contour FCF pass, inspect left external C0 crop OR inner left cell (when FCF box spans C0)
        if gdt is not None and str(gdt.get("characteristic", "")).lower() == "unknown":
            bx_g, by_g, bw_g, bh_g = [int(v) for v in bbox[:4]]
            c0_w = max(14, int(round(1.45 * max(bh_g, 20))))
            c0_y0 = max(0, by_g - 8)
            c0_y1 = min(gray.shape[0], by_g + bh_g + 8)
            c0_x0 = max(0, bx_g - c0_w - 8)
            c0_x1 = max(c0_x0 + 6, bx_g - 2)
            patch_l = gray[c0_y0:c0_y1, c0_x0:c0_x1]
            patch_in = gray[c0_y0:c0_y1, bx_g : min(gray.shape[1], bx_g + min(bw_g // 2, c0_w + 4))]
            in_c0 = None
            has_left_box = False
            if patch_l.size > 0 and patch_l.shape[0] >= 12 and patch_l.shape[1] >= 10:
                if float(np.mean(patch_l[:5, :] < 210)) >= 0.40 and float(np.mean(patch_l[-5:, :] < 210)) >= 0.40:
                    in_c0 = patch_l[3:-3, 2:-2]
                    has_left_box = True
            if in_c0 is None and not is_bare_sub1_fcf_cand and patch_in.size > 0 and patch_in.shape[0] >= 12 and patch_in.shape[1] >= 12:
                # Inner left cell inside merged FCF box (e.g. "// | 0.3 | A | B" merged as "[2728, 337, 131, 36]")
                in_c0 = patch_in[3:-3, 2:-2]
            if in_c0 is not None and in_c0.size > 0 and in_c0.shape[0] >= 6 and in_c0.shape[1] >= 6:
                # Trim any outer horizontal box lines & stop at the internal vertical divider before tolerance value
                raw_d = in_c0 < 205
                r_dk = np.mean(raw_d, axis=1)
                open_rows = [ri for ri, rv in enumerate(r_dk) if rv < 0.35]
                if len(open_rows) >= 6:
                    raw_d = raw_d[open_rows[0] : open_rows[-1] + 1, :]
                if raw_d.shape[1] >= 12:
                    c_dk = np.mean(raw_d, axis=0)
                    v_divs = [ci for ci, cv in enumerate(c_dk) if cv >= 0.65 and ci >= 12]
                    if v_divs:
                        raw_d = raw_d[:, : v_divs[0]]
                d_c0 = raw_d
                if int(np.sum(d_c0)) < 6:
                    d_c0 = cv2.adaptiveThreshold(in_c0, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5) > 0
                ch_l, cw_l = d_c0.shape
                t_rm = float(np.max(np.mean(d_c0[: max(2, int(0.32 * ch_l)), :], axis=1)))
                b_rm = float(np.max(np.mean(d_c0[int(0.68 * ch_l) :, :], axis=1)))
                m_c = float(np.max(np.mean(d_c0[:, max(0, cw_l // 2 - 6) : min(cw_l, cw_l // 2 + 7)], axis=0)))
                m_r = float(np.mean(d_c0[int(0.28 * ch_l) : int(0.72 * ch_l), :]))
                q_tr = float(np.mean(d_c0[: max(1, ch_l // 2), cw_l // 2 :])) if cw_l >= 4 else 0.0
                q_bl = float(np.mean(d_c0[ch_l // 2 :, : max(1, cw_l // 2)])) if cw_l >= 4 else 0.0
                q_tl = float(np.mean(d_c0[: max(1, ch_l // 2), : max(1, cw_l // 2)])) if cw_l >= 4 else 0.0
                q_br = float(np.mean(d_c0[ch_l // 2 :, cw_l // 2 :])) if cw_l >= 4 else 0.0
                inferred_sym = None
                has_gdt_datums = bool(gdt.get("datums"))
                if (
                    q_tr >= 1.28 * max(q_bl, 0.04)
                    and q_tr >= 1.40 * max(q_tl, q_br, 0.04)
                    and (q_tr + q_bl) > 1.20 * (q_tl + q_br)
                ):
                    inferred_sym = "↗"
                elif b_rm >= 0.30 and m_c >= 0.34 and t_rm < 0.24:
                    inferred_sym = "⊥"
                elif t_rm >= 0.32 and b_rm >= 0.32 and m_c < 0.45 and not has_gdt_datums:
                    inferred_sym = "▱"
                elif m_r >= 0.08 and (has_gdt_datums or (b_rm < 0.35 and t_rm < 0.35)) and m_c < 0.48:
                    inferred_sym = "//"
                if inferred_sym and (not is_bare_num_3c or (is_bare_sub1_fcf_cand and has_left_box)) and "[" not in text_gdt_cand:
                    up_c = parse_gdt_frame(f"{inferred_sym} {text_gdt_cand}", default_unit=default_unit)
                    if up_c is not None and str(up_c.get("characteristic", "")).lower() != "unknown":
                        gdt = up_c
                        text_gdt_cand = f"{inferred_sym} {text_gdt_cand}"
            if is_bare_sub1_fcf_cand and (gdt is None or str(gdt.get("characteristic", "")).lower() == "unknown"):
                gdt = None
        if gdt is not None:
            if str(gdt.get("characteristic", "")).lower() == "unknown" and not gdt.get("datums"):
                pdim_3c = _parse_dimension_with_hole_depth(raw_clean_3c, default_unit=default_unit, general_tolerance=gen_tol)
                if pdim_3c is not None:
                    pdim_3c = {**pdim_3c, "needs_review": True, "note": "GD&T symbol unverified"}
                    _enrich_and_append(
                        cls=_map_dimension_type_to_class(pdim_3c),
                        bbox=bbox,
                        text=raw_clean_3c,
                        conf=min(conf, 0.55),
                        source=src,
                        parsed=pdim_3c,
                    )
                    items[-1].needs_review = True
                    items[-1].validation_flags.append("gdt_symbol_unverified")
                    items[-1].validation_messages.append("GD&T symbol unverified")
                continue
            from inspection.parser import normalize_gdt_frame_text

            text_gdt_cand = normalize_gdt_frame_text(text_gdt_cand)
            _enrich_and_append(
                cls="gdt_frame",
                bbox=bbox,
                text=text_gdt_cand,
                conf=min(conf, float(gdt.get("confidence", conf))),
                source=src,
                parsed=gdt,
            )
            continue

        # 3d. Surface finish (ISO 1302 / ISO 21920 / ASME B46.1 / JIS)
        sf_match = _SURFACE_FINISH_RE.search(text)
        if sf_match:
            parsed_sf = extract_surface_finish_info(sf_match.group(0))
            parsed_sf["raw_text"] = text
            _enrich_and_append(
                cls="surface_finish",
                bbox=bbox,
                text=text,
                conf=conf,
                source=src,
                parsed=parsed_sf,
            )
            continue

        # 3d-tri. Bare roughness value (or '/ 1.6' OCR-clipped leg) directly beside a hollow equilateral V-triangle -> surface_finish
        if roughness_tris and re.fullmatch(r"[/\\]?\s*\d+(?:[.,]\d+)?", text):
            try:
                val_tri = float(re.sub(r"^[/\\]\s*", "", text).replace(",", "."))
            except ValueError:
                val_tri = -1.0
            if 0.01 <= val_tri <= 50.0:
                bx_r, by_r, bw_r, bh_r = [int(v) for v in bbox[:4]]
                matched_tri = None
                best_tri_dist = float("inf")
                for tri in roughness_tris:
                    trx, try_, trw, trh = tri["bbox"]
                    dx_g = max(0, trx - (bx_r + bw_r), bx_r - (trx + trw))
                    dy_g = max(0, try_ - (by_r + bh_r), by_r - (try_ + trh))
                    dist_g = math.hypot(dx_g, dy_g)
                    h_ov = min(bx_r + bw_r, trx + trw) - max(bx_r, trx)
                    v_ov = min(by_r + bh_r, try_ + trh) - max(by_r, try_)
                    vert_pair = (h_ov > -12) and (dy_g <= max(24.0, 0.85 * trh))
                    horiz_pair = (v_ov > -12) and (dx_g <= max(24.0, 0.85 * trw))
                    if dist_g <= max(26.0, 0.90 * max(trw, trh)) and (vert_pair or horiz_pair):
                        if dist_g < best_tri_dist:
                            best_tri_dist = dist_g
                            matched_tri = tri
                if matched_tri is not None:
                    trx, try_, trw, trh = matched_tri["bbox"]
                    proc_tok = None
                    best_p_dist = float("inf")
                    for tok in tokens:
                        tw_u = str(tok.get("text", "")).strip().upper()
                        if tw_u not in _ROUGHNESS_PROCESS_WORDS:
                            continue
                        tbb = tok["bbox"]
                        if any(_bbox_contains_center(ex, tbb) for ex in excluded_for_chars):
                            continue
                        tx_p, ty_p, tw_p, th_p = [int(v) for v in tbb[:4]]
                        dx_b = max(0, tx_p - (bx_r + bw_r), bx_r - (tx_p + tw_p))
                        dy_b = max(0, ty_p - (by_r + bh_r), by_r - (ty_p + th_p))
                        d_b = math.hypot(dx_b, dy_b)
                        dx_t = max(0, tx_p - (trx + trw), trx - (tx_p + tw_p))
                        dy_t = max(0, ty_p - (try_ + trh), try_ - (ty_p + th_p))
                        d_t = math.hypot(dx_t, dy_t)
                        d_min = min(d_b, d_t)
                        if d_min <= max(75.0, 2.2 * max(bw_r, bh_r)) and d_min < best_p_dist:
                            best_p_dist = d_min
                            proc_tok = tok
                    proc_word = str(proc_tok.get("text", "")).strip() if proc_tok else None
                    sf_text = f"Ra {val_tri:g} {proc_word}" if proc_word else f"Ra {val_tri:g}"
                    sf_bbox = list(bbox)
                    if proc_tok is not None:
                        px_p, py_p, pw_p, ph_p = [int(v) for v in proc_tok["bbox"][:4]]
                        claimed_bboxes.append([px_p, py_p, pw_p, ph_p])
                        ux0 = min(bx_r, px_p)
                        uy0 = min(by_r, py_p)
                        ux1 = max(bx_r + bw_r, px_p + pw_p)
                        uy1 = max(by_r + bh_r, py_p + ph_p)
                        dx_bp = max(0, px_p - (bx_r + bw_r), bx_r - (px_p + pw_p))
                        dy_bp = max(0, py_p - (by_r + bh_r), by_r - (py_p + ph_p))
                        if (
                            math.hypot(dx_bp, dy_bp) <= max(36.0, 1.2 * max(bw_r, bh_r))
                            and (ux1 - ux0) <= 190
                            and (uy1 - uy0) <= 145
                        ):
                            sf_bbox = [ux0, uy0, ux1 - ux0, uy1 - uy0]
                    parsed_sf = {
                        "parameter": "Ra",
                        "value": val_tri,
                        "roughness_ra": val_tri,
                        "unit": "um",
                        "raw_text": sf_text,
                        **({"process": proc_word} if proc_word else {}),
                    }
                    _enrich_and_append(
                        cls="surface_finish",
                        bbox=sf_bbox,
                        text=sf_text,
                        conf=conf,
                        source=src,
                        parsed=parsed_sf,
                    )
                    continue

        # 3d2. Hold bracketed / half-bracketed secondary-unit tokens aside so they attach to their primary
        # callout instead of spawning separate characteristics (e.g. "[1.20]", "20]", "4 . 724]", ".197]")
        ts_clean = text.strip()
        is_pure_bracket = ts_clean.startswith("[") or (ts_clean.endswith("]") and "[" not in ts_clean and not re.search(r"\s\S+\]$", ts_clean))
        if is_pure_bracket:
            dual_cand = parse_dual_token(ts_clean, primary_unit=default_unit, require_bracket=True)
            if dual_cand is not None:
                dual_raw_candidates.append({"bbox": bbox, "confidence": conf, "text": ts_clean, "dual": dual_cand})
                continue

        # 3e. Dimension (linear, diameter, radius, angle, chamfer) — keeping depth on hole callouts
        # Allow genuine small chamfer callouts (e.g. "C1", "C2") only when NOT a revision marker, NOT inside a triangle delta, and sole row target of a balloon
        allow_chamfer_c = False
        if re.fullmatch(r"C[1-5]", text.strip(), re.I):
            c_code_u = text.strip().upper()
            bcy_c = bbox[1] + bbox[3] / 2.0
            in_tri = any(
                db.get("kind") == "triangle" and _bbox_contains_center(db["bbox"], bbox, pad=6.0)
                for db in datum_boxes
            )
            in_rev_tbl = c_code_u in rev_marker_rows
            if not in_tri and not in_rev_tbl:
                allow_chamfer_c = any(
                    it.cls == "balloon"
                    and abs((it.bbox[1] + it.bbox[3] / 2.0) - bcy_c) <= 24.0
                    and 4.0 <= (bbox[0] - (it.bbox[0] + it.bbox[2])) <= 135.0
                    and not any(
                        other.cls not in ("balloon", "note")
                        and abs((other.bbox[1] + other.bbox[3] / 2.0) - bcy_c) <= 24.0
                        for other in items
                    )
                    for it in items
                )
        # Skip fragment like "0.05 C3" when a revision code C2..C9 is trailed onto a small float
        if re.fullmatch(r"\d+[.,]\d+\s+[BC][1-9]", text.strip(), re.I):
            continue
        # Dark grey/black filled circular balloon on raster sheets (require white corner halo so cross-hatching/boxes never match)
        bm_dark = _BALLOON_INT_RE.fullmatch(re.sub(r"\s*-\s*", "-", text.strip()))
        if (not any(t.get("source") == "pymupdf" for t in tokens)) and src != "rule_pdf" and bm_dark and 14 <= bbox[3] <= 90 and 14 <= bbox[2] <= 115:
            bx_b, by_b, bw_b, bh_b = bbox
            patch_b = gray[max(0, by_b - 6) : min(gray.shape[0], by_b + bh_b + 6), max(0, bx_b - 6) : min(gray.shape[1], bx_b + bw_b + 6)]
            if patch_b.size > 0 and patch_b.shape[0] >= 12 and patch_b.shape[1] >= 12:
                mid_grey = float(np.mean((patch_b >= 40) & (patch_b <= 165)))
                white_frac = float(np.mean(patch_b > 205))
                corners = np.array([patch_b[0, 0], patch_b[0, -1], patch_b[-1, 0], patch_b[-1, -1]])
                white_corners = int(np.sum(corners > 195)) >= 3
                if mid_grey >= 0.55 and white_frac <= 0.35 and white_corners:
                    if not _is_legend_pill_region(bbox):
                        b_num_d = _format_balloon_match(bm_dark)
                        _enrich_and_append(
                            cls="balloon",
                            bbox=[max(0, bx_b - 4), max(0, by_b - 4), bw_b + 8, bh_b + 8],
                            text=str(b_num_d),
                            conf=conf,
                            source="opencv+ocr",
                            parsed={"balloon_number": b_num_d},
                            balloon_number=b_num_d,
                            balloon_source="existing",
                        )
                    continue
        # Attach "OVER Ø2.5 [GAGE BALL]" qualifier (whether merged as "OVER Ø2.5" or split as "OVER" + "Ø2.5" + "GAGE BALL")
        # onto the primary dimension directly above instead of creating a separate row (#17).
        bx_o, by_o, bw_o, bh_o = bbox
        ocx = bx_o + bw_o / 2.0
        ocy = by_o + bh_o / 2.0
        has_over_left = any(
            str(tk.get("text", "")).strip().upper() == "OVER"
            and abs((tk["bbox"][1] + tk["bbox"][3] / 2.0) - ocy) <= max(8.0, 0.40 * bh_o)
            and -6.0 <= (bx_o - (tk["bbox"][0] + tk["bbox"][2])) <= 55.0
            for tk in tokens
        )
        # Only match standalone 'GAGE BALL' below a small pin/ball value (NOT when 'OVER <val> GAUGE BALL' is a complete line below a large pulley OD!)
        has_gage_below = False
        m_small_ball = re.match(r"^\s*[Øgø⌀∅p]?\s*(\d+(?:[.,]\d+)?)\s*$", text)
        if m_small_ball and float(m_small_ball.group(1).replace(",", ".")) <= 25.0:
            has_gage_below = any(
                re.search(r"\bGAU?GE\s*BALLS?\b|\bGAU?GE\b|\bBALL\b", str(tk.get("text", "")).strip(), re.I)
                and -6.0 <= (tk["bbox"][1] - (by_o + bh_o)) <= 38.0
                and abs((tk["bbox"][0] + tk["bbox"][2] / 2.0) - ocx) <= max(110.0, bw_o * 1.5)
                and not any(
                    str(ot.get("text", "")).strip().upper() == "OVER"
                    and abs((ot["bbox"][1] + ot["bbox"][3] / 2.0) - (tk["bbox"][1] + tk["bbox"][3] / 2.0)) <= max(10.0, 0.50 * tk["bbox"][3])
                    and abs(ot["bbox"][0] - tk["bbox"][0]) <= 260.0
                    for ot in tokens
                )
                for tk in tokens
            )
        if re.match(r"^\s*OVER\s+[Øgø⌀∅p]?\s*\d+(?:[.,]\d+)?", text, re.I) or (
            re.match(r"^\s*[Øgø⌀∅p]?\s*\d+(?:[.,]\d+)?(?:\s*[±#+\-]\s*\d+(?:[.,]\d+)?)?\s*$", text)
            and (has_over_left or has_gage_below)
        ):
            over_clean = re.sub(r"\bOVER\s+[gp](?=\d)", "OVER Ø", text.strip(), flags=re.I)
            over_clean = re.sub(r"(?<=\d)\s*#\s*(?=\d)", "±", over_clean)
            if not over_clean.upper().startswith("OVER"):
                over_clean = f"OVER {over_clean}"
            pending_over_qualifiers.append({"bbox": list(bbox), "text": over_clean})
            continue
        # Skip short stray numeric tokens sitting right on the padded title-block border (e.g. "3" / ".3")
        _tb_box_pad = (layout.get("title_block") or {}).get("bbox")
        if _tb_box_pad and len(text.strip()) <= 4 and re.fullmatch(r"[.\d]+", text.strip()):
            if _bbox_contains_center(_tb_box_pad, bbox, pad=26.0):
                continue
        if _is_non_dimension_noise(text) and not allow_chamfer_c:
            continue
        # Skip split '@6' count prefix when 'PLACES'/'PLS' sits directly to its right on the same row
        if re.fullmatch(r"@\s*\d{1,3}", text.strip()):
            bx_a, by_a, bw_a, bh_a = bbox
            cy_a = by_a + bh_a / 2.0
            if any(
                re.fullmatch(r"PLACES?\.?|PLS\.?", str(tk.get("text", "")).strip(), re.I)
                and abs((tk["bbox"][1] + tk["bbox"][3] / 2.0) - cy_a) <= max(12.0, 0.70 * bh_a)
                and -6.0 <= (tk["bbox"][0] - (bx_a + bw_a)) <= max(55.0, 2.5 * bh_a)
                for tk in tokens
            ):
                continue
        if re.fullmatch(r"\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?", text.strip()):
            bx_s, by_s, bw_s, bh_s = bbox
            cx_s = bx_s + bw_s / 2.0
            cy_s = by_s + bh_s / 2.0
            if any(
                re.fullmatch(r"(?:SCALE|SHEET|REV\.?)", str(tk.get("text", "")).strip(), re.I)
                and (
                    (
                        abs((tk["bbox"][1] + tk["bbox"][3] / 2.0) - cy_s) <= max(14.0, 0.85 * bh_s)
                        and -4.0 <= bx_s - (tk["bbox"][0] + tk["bbox"][2]) <= max(115.0, 4.0 * bh_s)
                    )
                    or (
                        re.fullmatch(r"SCALE", str(tk.get("text", "")).strip(), re.I)
                        and abs((tk["bbox"][0] + tk["bbox"][2] / 2.0) - cx_s) <= max(55.0, 1.8 * bw_s)
                        and -4.0 <= by_s - (tk["bbox"][1] + tk["bbox"][3]) <= max(40.0, 1.8 * bh_s)
                    )
                )
                for tk in tokens
            ):
                continue
        pdim = _parse_dimension_with_hole_depth(text, default_unit=default_unit, general_tolerance=gen_tol)
        # Re-read CRNN-flattened stacked superscript/subscript tolerances (e.g. 3.5.8.1, 22:0:9, 3x68:89)
        # by splitting the crop into nominal + upper tolerance + lower tolerance strips.
        if src != "rule_pdf":
            from inspection.stacked_tol_ocr import (
                looks_like_stacked_tol_artifact,
                read_stacked_tolerance_crop,
            )

            if looks_like_stacked_tol_artifact(text, pdim) or "±" in text or "*" in text:
                _stk = read_stacked_tolerance_crop(
                    gray,
                    bbox,
                    raw_text=text,
                    default_unit=default_unit,
                    general_tolerance=gen_tol,
                )
                if _stk is not None:
                    text = _stk["text"]
                    pdim = _stk["parsed"]
                    conf = max(conf, float(_stk["confidence"]))
                    src = "stacked_tol_crop_ocr"
        if pdim is not None:
            text_out = re.sub(r"(?<=[\d°A-Za-z])\s*-\s*$", "", text.strip())
            text_out = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text_out)
            text_out = re.sub(r"(\d)\.,(\d)", r"\1.\2", text_out)
            text_out = re.sub(r"(?<=\d)\s*\$(?=\s|$|[±+\-/#])", "°", text_out)
            text_out = re.sub(r"°\s*[$°]+", "°", text_out)
            text_out = re.sub(r"(?<=\d)\s*'(?=\s*$)", "°", text_out)
            text_out = re.sub(r"(?<=[\d°])\s*#\s*(?=\d+(?:[.,]\d+)?)", " ±", text_out)
            text_out = re.sub(r"(?<=\d)\s*\*\s*(?=(?:0[.,]\d+|[.,]\d+))", "±", text_out)
            text_out = re.sub(r"^(\d+)\.0\.(\d{1,2})$", r"\1 +0/-0.\2", text_out)
            text_out = re.sub(r"^(\d+(?:[.,]\d+)?)\s*[xX×]\s*450\s*$", r"\1x45°", text_out)
            text_out = re.sub(r"^①\s*(?=\d)", "Ø", text_out)
            if not re.search(r"\b(?:PLACES?|PLS\.?)\b", text_out, re.I):
                text_out = re.sub(r"^((?:\d+\s*[xX×]\s*)?)[@Qβ]\s*(?=\d|[.,]\d)", r"\1Ø", text_out)
            else:
                text_out = re.sub(r"^((?:\d+\s*[xX×]\s*)?)[Qβ](?=\d|[.,]\d)", r"\1Ø", text_out)
            text_out = re.sub(r"^(\d+\s*[xX×]\s*)D(?=\d)", r"\1Ø", text_out)
            if not re.match(r"^D\d{1,3}(?:-\d{1,2})?\s+\(?[SLR⌴⌵-]", text_out):
                text_out = re.sub(r"^D(?=\d{2,3}(?:[.,]\d+)?(?:\s|$|[±+\-/]))", "Ø", text_out)
            text_out = re.sub(r"^((?:\d+\s*[xX×]\s*)?)0(?=[1-9]\d*(?:[.,]\d+)?)", r"\1Ø", text_out)
            if pdim.get("type") == "linear" and not pdim.get("is_thickness") and not re.search(
                r"^\s*(?:[Ø⌀ø∅ΦφR°]|\d+\s*[xX×]\s*R\s*\d)|\bDIA\b", text, re.I
            ):
                # Never mistake the '0' in an adjacent split 'R0.' / 'C0.' token for a 'Ø' diameter symbol
                _has_rc_zero_left = any(
                    re.fullmatch(r"[RC][O0o][.,]?", str(tk.get("text") or "").strip(), re.I)
                    and -12.0 <= (bbox[0] - (tk["bbox"][0] + tk["bbox"][2])) <= 24.0
                    and abs((tk["bbox"][1] + tk["bbox"][3] / 2.0) - (bbox[1] + bbox[3] / 2.0)) <= max(24.0, 1.3 * bbox[3])
                    for tk in tokens
                )
                if not _has_rc_zero_left and _detect_vector_diameter_symbol(gray, bbox):
                    if text_out.lstrip().startswith("("):
                        text_out = re.sub(r"^(\s*\(\s*)", r"\1Ø", text_out, count=1)
                    else:
                        text_out = f"Ø{text_out}"
                    pdim_dia = _parse_dimension_with_hole_depth(text_out, default_unit=default_unit, general_tolerance=gen_tol)
                    if pdim_dia is not None and pdim_dia.get("type") == "diameter":
                        pdim = pdim_dia
            text_out, pdim = _rescue_thru_counterbore_tail(gray, bbox, text_out, pdim, tokens, default_unit, gen_tol)
            if re.search(r"\bQ\s+\d+\s*(?:SF|CBORE|C/?BORE|CSK|C/?SINK)\b", text_out, re.I):
                text_out = re.sub(r"\bQ\s+(?=\d)", "Ø", text_out)
            if pdim.get("type") == "linear" and _detect_angle_degree_callout(
                gray,
                bbox,
                text,
                pdim,
                sub_bboxes=cand.get("_sub_bboxes"),
            ):
                m_nom_a = re.match(r"^\s*(\d+(?:[.,]\d+)?)", text.strip())
                nom_s_a = m_nom_a.group(1) if m_nom_a else f"{float(pdim['nominal']):g}"
                has_explicit_tol = (
                    pdim.get("tol_plus") is not None
                    and "general tolerance" not in str(pdim.get("note") or "").lower()
                )
                if has_explicit_tol and abs(float(pdim["tol_plus"]) - float(pdim.get("tol_minus") or 0.0)) <= 1e-6:
                    text_out = f"{nom_s_a}° ±{float(pdim['tol_plus']):g}°"
                elif has_explicit_tol:
                    text_out = re.sub(r"^(\s*\d+(?:[.,]\d+)?)\s*", r"\1° ", text.strip(), count=1)
                else:
                    text_out = text.strip() if text.strip().endswith("°") else f"{text.strip()}°"
                text_out = re.sub(r"°\s*[$°]+", "°", text_out)
                pdim_ang = _parse_dimension_with_hole_depth(text_out, default_unit=default_unit, general_tolerance=gen_tol)
                if pdim_ang is not None and pdim_ang.get("type") == "angle":
                    pdim = pdim_ang
            cls_dim = _map_dimension_type_to_class(pdim)
            bx_d, by_d, bw_d, bh_d = [int(v) for v in bbox[:4]]
            # Reject giant rotated/outlined hub stamping marks (e.g. '1610' inside part bore)
            if (
                bw_d >= 62
                and bh_d >= 62
                and 0.55 <= (bh_d / max(1, bw_d)) <= 1.85
                and re.fullmatch(r"\d+(?:[.,]\d+)?", text_out.strip())
            ):
                continue
            # Reject continuous CAD geometry corners hallucinated as bare single digits (e.g. '2'),
            # unless a bracketed dual-unit token (e.g. '[.16]') sits directly beneath/beside it.
            has_adj_dual_bracket = (
                bool(re.fullmatch(r"[1-9]", text_out.strip()))
                and any(
                    (
                        str(tk.get("text") or "").strip().startswith("[")
                        or str(tk.get("text") or "").strip().endswith("]")
                    )
                    and _is_dual_proximity(bbox, tk["bbox"])[0]
                    for tk in tokens
                )
            )
            if not has_adj_dual_bracket and _is_geometry_hallucinated_single_digit(gray, bbox, text_out):
                continue
            bcy_d = by_d + bh_d / 2.0
            nom_d = pdim.get("nominal")
            dup_richer_exists = nom_d is not None and any(
                ex.cls not in ("balloon", "note", "datum_label", "gdt_frame", "surface_finish")
                and "pcd" in str((ex.parsed or {}).get("note") or "").lower()
                and abs((ex.bbox[1] + ex.bbox[3] / 2.0) - bcy_d) <= max(14.0, 0.8 * bh_d)
                and min(bx_d + bw_d, ex.bbox[0] + ex.bbox[2]) >= max(bx_d, ex.bbox[0]) - 20
                and (ex.parsed or {}).get("nominal") is not None
                and abs(float((ex.parsed or {}).get("nominal")) - float(nom_d)) <= 1e-4
                for ex in items
            )
            if not dup_richer_exists:
                _enrich_and_append(
                    cls=cls_dim,
                    bbox=bbox,
                    text=text_out,
                    conf=min(conf, float(pdim.get("confidence", conf))),
                    source=src,
                    parsed=pdim,
                )
        else:
            para_specs = _extract_paragraph_callout_specs(
                text,
                default_unit=default_unit,
                general_tolerance=gen_tol,
            )
            bx_p, by_p, bw_p, bh_p = [int(v) for v in bbox[:4]]
            # Include trailing '- 1 NO' / '- 2 NO's' token on the right of the paragraph line if OCR split it
            for tk_no in tokens:
                tb_no = tk_no.get("bbox")
                if not tb_no:
                    continue
                if abs((tb_no[1] + tb_no[3] / 2.0) - (by_p + bh_p / 2.0)) <= max(12.0, 0.7 * bh_p):
                    if -25 <= (tb_no[0] - (bx_p + bw_p)) <= max(140, int(4.5 * bh_p)):
                        if re.search(r"N[O0](?:'?\s*S)?\.?\s*$", str(tk_no.get("text") or "").strip(), re.I):
                            bw_p = max(bw_p, int(tb_no[0] + tb_no[2]) - bx_p)
            bcy_p = by_p + bh_p / 2.0
            n_specs = len(para_specs)
            split_idx_char = text.upper().find(" ON ")
            if split_idx_char < 0:
                split_idx_char = text.upper().find("PCD")
            frac_sp = max(0.38, min(0.68, (split_idx_char + 3) / float(max(len(text), 1)))) if split_idx_char > 0 else 0.54
            for idx_sp, (spec_cls, spec_txt, spec_parsed) in enumerate(para_specs):
                if n_specs == 2:
                    left_w = max(24, int(round(bw_p * frac_sp)))
                    sub_box = (
                        [bx_p, by_p, left_w, bh_p]
                        if idx_sp == 0
                        else [bx_p + left_w + 4, by_p, max(20, bw_p - left_w - 4), bh_p]
                    )
                elif n_specs > 2:
                    slice_w = max(20, bw_p // n_specs)
                    sub_box = [
                        bx_p + idx_sp * slice_w,
                        by_p,
                        (bw_p - idx_sp * slice_w) if idx_sp == n_specs - 1 else max(16, slice_w - 4),
                        bh_p,
                    ]
                else:
                    sub_box = [bx_p, by_p, bw_p, bh_p]
                spec_nom = spec_parsed.get("nominal")
                spec_kind = spec_parsed.get("kind")
                dup_idx: Optional[int] = None
                if spec_nom is not None and spec_kind != "THREAD":
                    for idx_ex, ex in enumerate(items):
                        if ex.cls in ("balloon", "note", "datum_label", "gdt_frame", "surface_finish"):
                            continue
                        ex_b = ex.bbox
                        ex_cy = ex_b[1] + ex_b[3] / 2.0
                        if abs(ex_cy - bcy_p) <= max(14.0, 0.8 * bh_p):
                            if min(bx_p + bw_p, ex_b[0] + ex_b[2]) >= max(bx_p, ex_b[0]) - 20:
                                ex_nom = (ex.parsed or {}).get("nominal")
                                if ex_nom is not None and abs(float(ex_nom) - float(spec_nom)) <= 1e-4:
                                    dup_idx = idx_ex
                                    break
                if dup_idx is not None:
                    # Keep the richer PCD / prefixed callout and remove the bare duplicate token
                    items[dup_idx].cls = spec_cls
                    items[dup_idx].text = spec_txt
                    items[dup_idx].parsed = spec_parsed
                    items[dup_idx].bbox = list(sub_box)
                    continue
                _enrich_and_append(
                    cls=spec_cls,
                    bbox=sub_box,
                    text=spec_txt,
                    conf=min(conf, float(spec_parsed.get("confidence", conf))),
                    source=src,
                    parsed=spec_parsed,
                )

    # 3g-0. Attach held "OVER <val> [GAUGE/GAGE BALL]" qualifiers onto the primary dimension directly above
    # (done after Pass 3e so candidate ordering never breaks attachment, e.g. "Ø146.03±0.35" + "OVER 2.5 ±0.01 GAUGE BALL")
    for ov in pending_over_qualifiers:
        bx_o, by_o, bw_o, bh_o = [int(v) for v in ov["bbox"][:4]]
        ocx = bx_o + bw_o / 2.0
        over_clean = ov["text"]
        best_parent = None
        best_p_sc = 1e9
        for it in items:
            if it.in_ignored_view or it.cls not in ("diameter_dim", "linear_dim"):
                continue
            if by_o <= it.bbox[1] + 2:
                continue
            dy_p = by_o - (it.bbox[1] + it.bbox[3])
            dx_p = abs(ocx - (it.bbox[0] + it.bbox[2] / 2.0))
            if -18 <= dy_p <= 55 and dx_p <= max(165.0, bw_o * 2.0):
                sc_p = abs(dy_p) * 2.0 + dx_p
                if sc_p < best_p_sc:
                    best_p_sc = sc_p
                    best_parent = it
        if best_parent is not None:
            if "OVER" not in best_parent.text.upper():
                best_parent.text = f"{best_parent.text} {over_clean}".strip()
                if isinstance(best_parent.parsed, dict):
                    best_parent.parsed["raw_text"] = best_parent.text
            ux0 = min(best_parent.bbox[0], bx_o)
            uy0 = min(best_parent.bbox[1], by_o)
            ux1 = max(best_parent.bbox[0] + best_parent.bbox[2], bx_o + bw_o)
            uy1 = max(best_parent.bbox[1] + best_parent.bbox[3], by_o + bh_o)
            best_parent.bbox = [ux0, uy0, ux1 - ux0, uy1 - uy0]
            claimed_bboxes.append(ov["bbox"])

    # 3g-1. Attach stacked "+upper / lower" tolerance fragments directly right of tolerance-missing OR
    # general-tolerance-assumed nominals (e.g. "31.3" + "+0.1" + "0", "2X Ø85,41" + "+0,72" + "+0,37", "2X Ø85" + "+0.035" + "+0,013")
    _signed_tol_re = re.compile(r"^[+-]\s*(?:\d+(?:[.,]\d+)?|[.,]\d+)\s*°?$")
    _lower_tol_re = re.compile(r"^(?:[+-]\s*(?:\d+(?:[.,]\d+)?|[.,]\d+)|0(?:[.,]0+)?)\s*°?$")
    _fit_paren_re = re.compile(r"^\(\s*([A-HJ-NP-Za-hj-np-z]{1,2}(?:[3-9]|1[0-8]))\s*\)$")
    balloon_only_boxes = [it.bbox for it in items if it.cls == "balloon"]
    fit_ref_remove_ids: set[str] = set()
    for it in items:
        if it.in_ignored_view or it.cls in ("balloon", "note", "datum_label", "gdt_frame", "surface_finish"):
            continue
        p_it = it.parsed or {}
        if p_it.get("nominal") is None or p_it.get("is_reference"):
            continue
        _note_l = str(p_it.get("note") or "").lower()
        _has_explicit_tol = (
            (p_it.get("tol_plus") is not None or p_it.get("tol_minus") is not None)
            and "general tolerance" not in _note_l
        )
        if _has_explicit_tol:
            continue
        bx_i, by_i, bw_i, bh_i = [int(v) for v in it.bbox[:4]]
        bcy_i = by_i + bh_i / 2.0
        up_tok = None
        best_up_key: tuple[float, float] = (1e9, 1e9)
        for tk in tokens:
            ts = re.sub(r"(?<=[.,])\s+(?=\d)", "", str(tk.get("text") or "").strip())
            if not _signed_tol_re.fullmatch(ts):
                continue
            tb = tk["bbox"]
            if any(_bbox_contains_center(bb_b, tb, pad=4.0) for bb_b in balloon_only_boxes):
                continue
            tx, ty, tw, th = [int(v) for v in tb[:4]]
            dx = tx - (bx_i + bw_i)
            tcy = ty + th / 2.0
            _dx_min = -48 if (it.cls == "angle_dim" and ts.endswith("°")) else -32
            if _dx_min <= dx <= max(32, int(1.4 * bh_i)) and (by_i - bh_i) <= tcy <= (by_i + int(0.85 * bh_i)):
                # Never glue a leading-dot inch tolerance token (e.g. "+.000", "-.007") onto an mm base callout
                _it_u = str(p_it.get("unit") or default_unit).lower()
                if _it_u == "mm" and re.match(r"^[+-]\s*\.\d+$", ts):
                    continue
                # Prefer the UPPER tolerance in a stacked pair when horizontally aligned (e.g. +0.035 over +0,013)
                up_key = (float(ty), float(abs(dx)))
                if up_key < best_up_key:
                    best_up_key = up_key
                    up_tok = tk
        if up_tok is None:
            continue
        ux, uy, uw, uh = [int(v) for v in up_tok["bbox"][:4]]
        up_s = re.sub(r"\s+", "", str(up_tok["text"]).strip()).replace(",", ".")
        low_tok = None
        best_low_dy = 1e9
        for tk in tokens:
            if tk is up_tok:
                continue
            ts = re.sub(r"(?<=[.,])\s+(?=\d)", "", str(tk.get("text") or "").strip())
            if not _lower_tol_re.fullmatch(ts):
                continue
            tb = tk["bbox"]
            tx, ty, tw, th = [int(v) for v in tb[:4]]
            dy = ty - uy
            if abs(tx - ux) <= max(34, uw + 16) and 2 <= dy <= max(38, int(1.9 * uh)):
                if dy < best_low_dy:
                    best_low_dy = dy
                    low_tok = tk
        if low_tok is not None:
            lw_s = re.sub(r"\s+", "", str(low_tok["text"]).strip()).replace(",", ".")
            _it_u_low = str(p_it.get("unit") or default_unit).lower()
            if _it_u_low == "mm" and re.match(r"^[+-]\s*\.\d+$", lw_s):
                low_tok = None
                merged_txt = f"{it.text} {up_s}"
                low_b = None
            else:
                merged_txt = f"{it.text} {up_s}/{lw_s}"
                low_b = [int(v) for v in low_tok["bbox"][:4]]
        else:
            merged_txt = f"{it.text} {up_s}"
            low_b = None
        new_p = _parse_dimension_with_hole_depth(merged_txt, default_unit=default_unit, general_tolerance=gen_tol)
        if new_p is not None and (new_p.get("tol_plus") is not None or new_p.get("tol_minus") is not None):
            nx0 = min(bx_i, ux, low_b[0] if low_b else ux)
            ny0 = min(by_i, uy)
            nx1 = max(bx_i + bw_i, ux + uw, (low_b[0] + low_b[2]) if low_b else (ux + uw))
            ny1 = max(by_i + bh_i, uy + uh, (low_b[1] + low_b[3]) if low_b else (uy + uh))
            it.text = merged_txt
            it.bbox = [nx0, ny0, max(1, nx1 - nx0), max(1, ny1 - ny0)]
            it.parsed = new_p
            it.validation_flags = [f for f in it.validation_flags if f != "tolerance_missing"]
            claimed_bboxes.append(list(up_tok["bbox"]))
            if low_tok is not None:
                claimed_bboxes.append(list(low_tok["bbox"]))

            # Attach adjacent parenthesized ISO 286 fit grade (e.g. "(m6)", "(H7)") on the same row
            for f_tk in tokens:
                fm = _fit_paren_re.fullmatch(str(f_tk.get("text") or "").strip())
                if not fm:
                    continue
                fx, fy, fw, fh = [int(v) for v in f_tk["bbox"][:4]]
                fcy = fy + fh / 2.0
                if abs(fcy - (ny0 + (ny1 - ny0) / 2.0)) <= max(26, int(0.65 * (ny1 - ny0))) and -10 <= (fx - nx1) <= max(260, int(2.6 * (ny1 - ny0))):
                    fit_code = fm.group(1)
                    it.parsed["fit_class"] = fit_code
                    it.text = f"{it.text} ({fit_code})"
                    claimed_bboxes.append(list(f_tk["bbox"]))
                    for ref_it in items:
                        if ref_it is not it and str(ref_it.text or "").strip().lower() == f"({fit_code.lower()})" and _bbox_iou_xywh(ref_it.bbox, [fx, fy, fw, fh]) > 0.35:
                            fit_ref_remove_ids.add(ref_it.id)
                    break

    if fit_ref_remove_ids:
        items = [it for it in items if it.id not in fit_ref_remove_ids]

    # 3g-2. Rescue orphan stacked tolerance callouts whose nominal digit to the left was missed by full-sheet OCR (e.g. "8 +0.03/0")
    gh_img, gw_img = gray.shape[:2]
    for tk in tokens:
        ts = str(tk.get("text") or "").strip()
        if not _signed_tol_re.fullmatch(ts):
            continue
        tb = [int(v) for v in tk["bbox"][:4]]
        if _is_in_sheet_border_zone(
            tb,
            ts,
            (gh_img, gw_img),
            sheet_border,
            views,
            tokens,
            layout.get("inner_frames") or [],
        ):
            continue
        if any(_bbox_contains_center(ex, tb) for ex in excluded_for_chars):
            continue
        if notes_bbox and _bbox_contains_center(notes_bbox, tb):
            continue
        if any(_bbox_contains_center(cb, tb, pad=6.0) or _bbox_iou_xywh(cb, tb) > 0.15 for cb in claimed_bboxes):
            continue
        # Never steal a digit from an existing primary dimension bbox sitting immediately left of '+tol'
        tx, ty, tw, th = tb
        tcx_t, tcy_t = tx + tw / 2.0, ty + th / 2.0
        _near_existing_dim = any(
            ex_i.cls in ("linear_dim", "diameter_dim", "radius_dim", "chamfer_dim", "angle_dim")
            and not ex_i.in_ignored_view
            and (
                _bbox_iou_xywh(ex_i.bbox, tb) > 0.05
                or (
                    -36.0 <= (tx - (ex_i.bbox[0] + ex_i.bbox[2])) <= 28.0
                    and (ex_i.bbox[1] - ex_i.bbox[3]) <= tcy_t <= (ex_i.bbox[1] + ex_i.bbox[3] * 1.1)
                )
            )
            for ex_i in items
        )
        if _near_existing_dim:
            continue
        in_active_view = any(
            not v.get("ignore_for_inspection")
            and len(v.get("bbox") or []) >= 4
            and v["bbox"][0] <= tcx_t <= v["bbox"][0] + v["bbox"][2]
            and v["bbox"][1] <= tcy_t <= v["bbox"][1] + v["bbox"][3]
            for v in (layout.get("views") or [])
        )
        if not in_active_view:
            continue

        # Isolate immediate left nominal digit strip just left of '+tol'
        cx0 = max(0, tx - max(28, int(1.4 * th)))
        cx1 = max(cx0 + 4, tx - 1)
        cy0 = max(0, ty - 4)
        cy1 = min(gh_img, ty + int(2.0 * th))
        lcrop = gray[cy0:cy1, cx0:cx1]
        if lcrop.size == 0 or lcrop.shape[0] < 10 or lcrop.shape[1] < 8 or int(np.sum(lcrop < 190)) < 8:
            continue
        nom_s_rescued: Optional[str] = None
        try:
            from inspection.ingest import _run_rapidocr
            lup = cv2.resize(lcrop, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
            lpad = cv2.copyMakeBorder(lup, 24, 24, 24, 24, cv2.BORDER_CONSTANT, value=255)
            lres = _run_rapidocr(cv2.cvtColor(lpad, cv2.COLOR_GRAY2BGR), page=1)
            for lt in lres:
                lts = re.sub(r"\s+", "", str(lt.get("text") or "").strip()).replace(",", ".")
                if re.fullmatch(r"\d+(?:\.\d+)?", lts) and float(lt.get("confidence", 0.0)) >= 0.70 and float(lts) > 0.0:
                    nom_s_rescued = lts
                    break
        except Exception:
            nom_s_rescued = None
        if not nom_s_rescued:
            continue

        up_s = re.sub(r"\s+", "", ts).replace(",", ".")
        low_tok2 = None
        best_low_dy2 = 1e9
        for otk in tokens:
            if otk is tk:
                continue
            ots = str(otk.get("text") or "").strip()
            if not _lower_tol_re.fullmatch(ots):
                continue
            ob = otk["bbox"]
            dy2 = int(ob[1]) - ty
            if abs(int(ob[0]) - tx) <= max(34, tw + 16) and 2 <= dy2 <= max(38, int(1.9 * th)):
                if dy2 < best_low_dy2:
                    best_low_dy2 = dy2
                    low_tok2 = otk
        lw_s2 = re.sub(r"\s+", "", str(low_tok2["text"]).strip()).replace(",", ".") if low_tok2 is not None else ""
        comb_txt = f"{nom_s_rescued} {up_s}/{lw_s2}" if lw_s2 else f"{nom_s_rescued} {up_s}"
        p_res = _parse_dimension_with_hole_depth(comb_txt, default_unit=default_unit, general_tolerance=gen_tol)
        if p_res is not None:
            lb2 = [int(v) for v in low_tok2["bbox"][:4]] if low_tok2 is not None else tb
            rbox = [
                cx0,
                min(ty, lb2[1]),
                max(tx + tw, lb2[0] + lb2[2]) - cx0,
                max(ty + th, lb2[1] + lb2[3]) - min(ty, lb2[1]),
            ]
            _enrich_and_append(
                cls=_map_dimension_type_to_class(p_res),
                bbox=rbox,
                text=comb_txt,
                conf=float(tk.get("confidence", 0.85)),
                source=_rule_source_label(tokens, rbox),
                parsed=p_res,
            )
            if low_tok2 is not None:
                claimed_bboxes.append(list(low_tok2["bbox"]))

    # 3g-3. Attach "@6 PLACES" / "05 PLACES" and "IN ALL GROOVES / RADIALLY & LATERALLY" sub-lines directly underneath dimensions / GD&T
    _places_re = re.compile(r"^[@0O]?\s*(\d{1,2})\s*(?:PLACES?|PLS)\.?$", re.I)
    _subline_cands = sorted(
        list(callouts) + list(tokens),
        key=lambda t: (t["bbox"][1], t["bbox"][0]),
    )
    for it in items:
        if it.in_ignored_view or it.cls in ("balloon", "note", "datum_label", "surface_finish"):
            continue
        ix, iy, iw, ih = [int(v) for v in it.bbox[:4]]
        for tk in _subline_cands:
            ts = str(tk.get("text") or "").strip()
            if not ts:
                continue
            tb = [int(v) for v in tk["bbox"][:4]]
            tx, ty, tw, th = tb
            if ty <= iy + 2:
                continue
            v_gap = ty - (iy + ih)
            h_center_diff = abs((tx + tw / 2.0) - (ix + iw / 2.0))
            if (
                h_center_diff > max(95.0, 1.35 * max(iw, tw))
                or not (-max(14, int(0.55 * ih)) <= v_gap <= max(34, int(1.8 * ih)))
            ):
                continue
            m_pl = _places_re.fullmatch(ts)
            if m_pl and it.cls != "gdt_frame":
                qty_pl = int(m_pl.group(1))
                if 2 <= qty_pl <= 50:
                    it.parsed["qty"] = max(qty_pl, int(it.parsed.get("qty") or 1))
                    if f"{qty_pl} PLACES" not in it.text.upper():
                        it.text = f"{it.text} ({qty_pl} PLACES)"
                        if isinstance(it.parsed, dict):
                            it.parsed["raw_text"] = it.text
                    nx0, ny0 = min(ix, tx), min(iy, ty)
                    nx1, ny1 = max(ix + iw, tx + tw), max(iy + ih, ty + th)
                    it.bbox = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                    ix, iy, iw, ih = it.bbox
                    claimed_bboxes.append(tb)
            elif it.cls == "gdt_frame" and re.search(
                r"\b(?:IN\s*ALL|GROOVES|RADIALLY|LATERALLY|BOTH\s*SIDES)\b",
                re.sub(r"(?i)INALL", "IN ALL ", ts),
                re.I,
            ):
                ts_norm = re.sub(r"(?i)\bINALL\b", "IN ALL", ts).strip()
                nx0, ny0 = min(ix, tx), min(iy, ty)
                nx1, ny1 = max(ix + iw, tx + tw), max(iy + ih, ty + th)
                it.bbox = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                ix, iy, iw, ih = it.bbox
                cur_gn = str(it.parsed.get("note") or "").strip()
                if ts_norm.upper() not in cur_gn.upper():
                    it.parsed["note"] = f"{cur_gn}; {ts_norm}" if cur_gn else ts_norm
                claimed_bboxes.append(tb)

    # 3f. Also scan raw tokens for explicit bracketed/half-bracketed duals missed by callout merge, then attach to primary items
    for tok in tokens:
        t_txt = str(tok.get("text", "")).strip()
        if not t_txt:
            continue
        ts_clean = t_txt.strip()
        if not (ts_clean.startswith("[") or (ts_clean.endswith("]") and "[" not in ts_clean and not re.search(r"\s\S+\]$", ts_clean))):
            continue
        t_box = [int(v) for v in tok["bbox"][:4]]
        if _is_in_sheet_border_zone(
            t_box,
            ts_clean,
            gray.shape[:2],
            sheet_border,
            views,
            tokens,
            layout.get("inner_frames") or [],
        ):
            continue
        if any(_bbox_contains_center(ex, t_box) for ex in excluded_for_chars):
            continue
        if notes_bbox and _bbox_contains_center(notes_bbox, t_box):
            continue
        dual_cand = parse_dual_token(ts_clean, primary_unit=default_unit, require_bracket=True)
        if dual_cand is not None:
            dual_raw_candidates.append({"bbox": t_box, "confidence": float(tok.get("confidence", 0.85)), "text": ts_clean, "dual": dual_cand})

    # 3f-pre. First merge bracketless secondary-unit items (OCR dropped both '[' and ']', e.g. ". 039+.039", ". 8760*.0008", "6.378*.000")
    # when they sit in dual proximity and convert accurately within rounding (so mismatched orphan brackets later don't steal them)
    attachable_types = {"linear_dim", "diameter_dim", "radius_dim", "chamfer_dim", "gdt_frame"}
    to_remove_ids: set[str] = set()
    for sec in items:
        if sec.id in to_remove_ids or sec.in_ignored_view or sec.cls != "linear_dim" or sec.alt_value is not None:
            continue
        sec_p = sec.parsed
        if int(sec_p.get("qty", 1)) != 1 or sec_p.get("is_reference"):
            continue
        sec_val = sec_p.get("nominal")
        if sec_val is None or float(sec_val) <= 0.0:
            continue
        sec_dec = int(sec_p.get("decimals", 0))

        best_pri: Optional[DetectedItem] = None
        best_score_b: float | None = None
        for pri in items:
            if pri.id == sec.id or pri.id in to_remove_ids or pri.in_ignored_view:
                continue
            if pri.cls not in attachable_types or pri.alt_value is not None:
                continue
            ok_prox, prox_score = _is_dual_proximity(pri.bbox, sec.bbox)
            if not ok_prox:
                continue
            pri_val = pri.parsed.get("value") if pri.cls == "gdt_frame" else pri.parsed.get("nominal")
            pri_unit = str(pri.parsed.get("unit") or default_unit)
            pri_dec = int(pri.parsed.get("decimals", 1 if pri.cls == "gdt_frame" else 0))
            if pri_val is None:
                continue
            opp_unit = "in" if pri_unit in ("mm", "cm") else "mm"
            conv_ok, _ = check_dual_unit_match(float(pri_val), pri_unit, pri_dec, float(sec_val), opp_unit, sec_dec)
            if conv_ok and (best_score_b is None or prox_score < best_score_b):
                best_score_b = prox_score
                best_pri = pri

        if best_pri is not None:
            opp_unit = "in" if str(best_pri.parsed.get("unit") or default_unit) in ("mm", "cm") else "mm"
            _apply_dual_to_item(
                best_pri,
                float(sec_val),
                opp_unit,
                sec_dec,
                bracket_damaged=True,
                dual_bbox=sec.bbox,
            )
            claimed_bboxes.append(list(sec.bbox))
            to_remove_ids.add(sec.id)

    if to_remove_ids:
        items = [it for it in items if it.id not in to_remove_ids]

    # 3f-pre-clean: Strip accidental cross-unit leading-dot inch tolerance glued onto a primary mm item
    # (e.g. "162 -0,2/+.000" -> "162 -0,2" re-parsed cleanly in mm) AND shrink bbox back to the clean primary token!
    if default_unit == "mm":
        for it in items:
            if it.in_ignored_view or it.cls not in attachable_types:
                continue
            txt_c = str(it.text or "").strip()
            m_xlink = re.match(r"^(.+?\d)\s*/\s*([+-]\.\d{2,})\s*$", txt_c)
            if m_xlink and not re.match(r"^\s*[Øø⌀R]?\s*\.\d+", txt_c):
                clean_t = m_xlink.group(1).strip()
                p_clean = _parse_dimension_with_hole_depth(clean_t, default_unit="mm", general_tolerance=gen_tol)
                if p_clean is not None and p_clean.get("nominal") is not None:
                    it.text = clean_t
                    it.parsed = p_clean
                    it.validation_flags = [f for f in it.validation_flags if f != "unit_mismatch_with_drawing"]
                    clean_norm = re.sub(r"\s+", "", clean_t).lower()
                    for tok_c in tokens:
                        t_norm = re.sub(r"\s+", "", str(tok_c.get("text") or "")).lower()
                        if t_norm == clean_norm and _bbox_iou_xywh(it.bbox, tok_c["bbox"]) > 0.25:
                            it.bbox = [int(v) for v in tok_c["bbox"][:4]]
                            break

    # 3f-pre+: Fold broken/OCR-damaged secondary-unit fragments sitting in dual proximity to a primary item
    # (e.g. ". 039 +.039/-.019" under "2X R1", "3465 +.0013" & "0+.0006" under "2X Ø85", ". 007" under "161 -0,2")
    # so dual-dimensioned drawings NEVER emit both mm and inches as separate balloons.
    _pri_base_u = default_unit if default_unit in ("mm", "in") else "mm"
    _opp_base_u = "in" if _pri_base_u == "mm" else "mm"

    def _is_broken_dual_fragment(sec_it: DetectedItem, pri_it: DetectedItem) -> bool:
        s_txt = str(sec_it.text or "").strip()
        s_p = sec_it.parsed or {}
        s_u = str(s_p.get("unit") or "").lower()
        p_p = pri_it.parsed or {}
        p_val = p_p.get("value") if pri_it.cls == "gdt_frame" else p_p.get("nominal")
        if _pri_base_u == "mm":
            if re.match(r"^\s*(?:[Øø⌀R])?\s*\.\s*\d+", s_txt):
                return True
            if re.search(r"[+-]\s*\.\d{2,}", s_txt):
                return True
            if s_u == "in":
                return True
            # Truncated fractional inch suffix (e.g. '3465' from '3.3465' for 85 mm)
            if p_val is not None and re.fullmatch(r"\d{3,4}(?:\s*[+-]\s*\.?\d+)?", s_txt):
                digs = re.match(r"(\d{3,4})", s_txt).group(1)
                in_str = f"{float(p_val) / 25.4:.4f}"
                if in_str.endswith(digs):
                    return True
        else:
            if s_u == "mm":
                return True
        return False

    frag_remove_ids: set[str] = set()
    for sec in items:
        if sec.id in frag_remove_ids or sec.in_ignored_view or sec.cls != "linear_dim":
            continue
        sec_p = sec.parsed or {}
        if sec_p.get("is_reference") or int(sec_p.get("qty") or 1) != 1:
            continue
        sx, sy, sw, sh = [float(v) for v in sec.bbox[:4]]
        scy = sy + sh / 2.0
        best_parent_d: Optional[DetectedItem] = None
        best_prox_d = float("inf")
        for pri in items:
            if pri.id == sec.id or pri.id in frag_remove_ids or pri.in_ignored_view:
                continue
            if pri.cls not in attachable_types:
                continue
            pri_p = pri.parsed or {}
            pri_u = str(pri_p.get("unit") or _pri_base_u).lower()
            if pri_u != _pri_base_u:
                continue
            # Also allow slightly wider vertical window when a broken dual tol sits 2 lines below a primary callout
            px, py, pw, ph = [float(v) for v in pri.bbox[:4]]
            pcy = py + ph / 2.0
            if scy < pcy - 0.10 * ph:
                continue
            ok_prox, p_sc = _is_dual_proximity(pri.bbox, sec.bbox)
            v_gap_ext = sy - (py + ph)
            h_ov_ext = min(px + pw, sx + sw) - max(px, sx)
            ext_stacked = (
                -8.0 <= v_gap_ext <= max(95.0, 2.8 * max(ph, sh))
                and (h_ov_ext >= -25.0 or abs((px + pw / 2.0) - (sx + sw / 2.0)) <= max(160.0, 1.3 * max(pw, sw)))
            )
            if not (ok_prox or ext_stacked):
                continue
            if not _is_broken_dual_fragment(sec, pri):
                continue
            if pri.alt_value is not None and not re.search(r"[+-]\s*\.\d{2,}|^\s*\.\s*\d+", str(sec.text or "")):
                continue
            sc_eff = p_sc if ok_prox else (max(0.0, v_gap_ext) + 0.5 * abs((px + pw / 2.0) - (sx + sw / 2.0)) + 20.0)
            if sc_eff < best_prox_d:
                best_prox_d = sc_eff
                best_parent_d = pri
        if best_parent_d is not None:
            if best_parent_d.alt_value is None and sec_p.get("nominal") is not None and float(sec_p["nominal"]) > 0:
                p_nom_b = best_parent_d.parsed.get("value") if best_parent_d.cls == "gdt_frame" else best_parent_d.parsed.get("nominal")
                if p_nom_b is not None:
                    ok_cv, _ = check_dual_unit_match(
                        float(p_nom_b),
                        _pri_base_u,
                        int(best_parent_d.parsed.get("decimals", 1)),
                        float(sec_p["nominal"]),
                        _opp_base_u,
                        int(sec_p.get("decimals", 2)),
                    )
                    if ok_cv:
                        _apply_dual_to_item(
                            best_parent_d,
                            float(sec_p["nominal"]),
                            _opp_base_u,
                            int(sec_p.get("decimals", 2)),
                            bracket_damaged=True,
                            dual_bbox=sec.bbox,
                        )
            claimed_bboxes.append(list(sec.bbox))
            frag_remove_ids.add(sec.id)
    if frag_remove_ids:
        items = [it for it in items if it.id not in frag_remove_ids]

    dual_clusters = _cluster_dual_candidates(dual_raw_candidates)
    for dc in dual_clusters:
        # Skip if already inside a primary item that parsed an inline dual (e.g. "2X R1 [.039]" or "30.4 [1.20]")
        if any(
            it.cls in attachable_types and it.alt_value is not None and _bbox_contains_center(it.bbox, dc["bbox"], pad=4.0)
            for it in items
        ):
            claimed_bboxes.extend(dc["cluster_bboxes"])
            continue

        best_item: Optional[DetectedItem] = None
        best_rank: tuple[int, int, float] | None = None
        dv = dc["dual"]["alt_value"]
        da_dec = dc["dual"]["decimals"]
        for it in items:
            if it.in_ignored_view or it.cls not in attachable_types or it.alt_value is not None:
                continue
            ok_prox, prox_score = _is_dual_proximity(it.bbox, dc["bbox"])
            if not ok_prox:
                continue
            pri_val = it.parsed.get("value") if it.cls == "gdt_frame" else it.parsed.get("nominal")
            pri_unit = str(it.parsed.get("unit") or default_unit)
            pri_dec = int(it.parsed.get("decimals", 1 if it.cls == "gdt_frame" else 0))
            alt_unit_for_pri = "mm" if pri_unit == "in" else ("in" if pri_unit in ("mm", "cm") else dc["dual"]["alt_unit"])
            matches_conv = False
            if pri_val is not None:
                matches_conv, _ = check_dual_unit_match(float(pri_val), pri_unit, pri_dec, float(dv), alt_unit_for_pri, da_dec)
            rank = (1 if matches_conv else 0, 1 if it.parsed.get("is_reference") is False else 0, -prox_score)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_item = it

        if best_item is not None:
            pri_unit = str(best_item.parsed.get("unit") or default_unit)
            eff_alt_unit = dc["dual"]["alt_unit"]
            if pri_unit == "in" and eff_alt_unit == "in":
                eff_alt_unit = "mm"
            elif pri_unit in ("mm", "cm") and eff_alt_unit == pri_unit:
                eff_alt_unit = "in"
            _apply_dual_to_item(
                best_item,
                dc["dual"]["alt_value"],
                eff_alt_unit,
                dc["dual"]["decimals"],
                bracket_damaged=bool(dc["dual"].get("bracket_damaged")),
                dual_bbox=dc["bbox"],
            )
            claimed_bboxes.extend(dc["cluster_bboxes"])
        else:
            # 3f-rescue: Orphan bracketed dual token (e.g. "[.16]") whose small primary nominal ("4") directly above was missed by OCR.
            # Crop directly above the dual bracket, run upscaled OCR (+ single-glyph rec fallback), and require exact unit conversion match!
            dbx, dby, dbw, dbh = [int(v) for v in dc["bbox"][:4]]
            if (
                float(dv or 0.0) > 0.0
                and dbw >= 14
                and dbh >= 8
                and not any(_bbox_contains_center(ex, dc["bbox"]) for ex in excluded_for_chars)
                and not (notes_bbox and _bbox_contains_center(notes_bbox, dc["bbox"]))
            ):
                rx0 = max(0, dbx - max(18, int(0.45 * dbw)))
                rx1 = min(gw_img, dbx + dbw + max(18, int(0.45 * dbw)))
                ry0 = max(0, dby - max(42, int(2.4 * dbh)))
                ry1 = max(ry0 + 6, dby + 2)
                rcrop = gray[ry0:ry1, rx0:rx1]
                if rcrop.size > 0 and rcrop.shape[0] >= 8 and rcrop.shape[1] >= 10 and int(np.sum(rcrop < 190)) >= 8:
                    try:
                        from inspection.ingest import _run_rapidocr, _run_rapidocr_rec_only
                        cand_txts: list[tuple[str, float]] = []
                        rup = cv2.resize(rcrop, None, fx=3.5, fy=3.5, interpolation=cv2.INTER_CUBIC)
                        rpad = cv2.copyMakeBorder(rup, 22, 22, 22, 22, cv2.BORDER_CONSTANT, value=255)
                        for rt in _run_rapidocr(cv2.cvtColor(rpad, cv2.COLOR_GRAY2BGR), page=1) or []:
                            t_r = str(rt.get("text") or "").strip()
                            if t_r:
                                cand_txts.append((t_r, float(rt.get("confidence") or 0.78)))
                        # Also isolate the tight dark ink blob centered above the bracket for single-digit recognition (e.g. '4')
                        ink_m = (rcrop < 190).astype(np.uint8)
                        n_cc_r, _, stats_r, cents_r = cv2.connectedComponentsWithStats(ink_m, connectivity=8)
                        rc_mid_x = rcrop.shape[1] / 2.0
                        glyph_ccs = []
                        for ci in range(1, n_cc_r):
                            cw_i = int(stats_r[ci, cv2.CC_STAT_WIDTH])
                            ch_i = int(stats_r[ci, cv2.CC_STAT_HEIGHT])
                            ca_i = int(stats_r[ci, cv2.CC_STAT_AREA])
                            cx_i = int(stats_r[ci, cv2.CC_STAT_LEFT])
                            cy_i = int(stats_r[ci, cv2.CC_STAT_TOP])
                            if ca_i >= 8 and 3 <= cw_i <= int(0.85 * rcrop.shape[1]) and 6 <= ch_i <= max(36, int(1.6 * dbh)):
                                if abs(float(cents_r[ci][0]) - rc_mid_x) <= max(28.0, 0.55 * dbw):
                                    glyph_ccs.append((cx_i, cy_i, cx_i + cw_i, cy_i + ch_i))
                        if glyph_ccs:
                            gx0 = max(0, min(g[0] for g in glyph_ccs) - 3)
                            gy0 = max(0, min(g[1] for g in glyph_ccs) - 3)
                            gx1 = min(rcrop.shape[1], max(g[2] for g in glyph_ccs) + 3)
                            gy1 = min(rcrop.shape[0], max(g[3] for g in glyph_ccs) + 3)
                            gcrop = rcrop[gy0:gy1, gx0:gx1]
                            if gcrop.size > 0 and gcrop.shape[0] >= 6 and gcrop.shape[1] >= 4:
                                gup = cv2.resize(gcrop, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
                                gpad = cv2.copyMakeBorder(gup, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
                                rec_txt, rec_conf = _run_rapidocr_rec_only(cv2.cvtColor(gpad, cv2.COLOR_GRAY2BGR))
                                if rec_txt:
                                    cand_txts.append((str(rec_txt).strip(), float(rec_conf or 0.78)))
                        eff_alt_u = "mm" if default_unit == "in" else ("in" if default_unit in ("mm", "cm") else dc["dual"]["alt_unit"])
                        for c_txt, c_conf in cand_txts:
                            if c_conf < 0.55 or _is_non_dimension_noise(c_txt):
                                continue
                            p_resc = _parse_dimension_with_hole_depth(c_txt, default_unit=default_unit, general_tolerance=gen_tol)
                            if p_resc is None or p_resc.get("nominal") is None:
                                continue
                            p_nom = float(p_resc["nominal"])
                            p_u = str(p_resc.get("unit") or default_unit)
                            p_dec = int(p_resc.get("decimals", 0))
                            opp_u = "mm" if p_u == "in" else ("in" if p_u in ("mm", "cm") else eff_alt_u)
                            ok_conv, _ = check_dual_unit_match(p_nom, p_u, p_dec, float(dv), opp_u, da_dec)
                            if ok_conv:
                                resc_box = [dbx, max(0, dby - max(22, int(1.3 * dbh))), dbw, max(16, int(1.25 * dbh))]
                                _enrich_and_append(
                                    cls=_map_dimension_type_to_class(p_resc),
                                    bbox=resc_box,
                                    text=c_txt,
                                    conf=min(0.88, c_conf),
                                    source="ocr_dual_rescue",
                                    parsed=p_resc,
                                )
                                _apply_dual_to_item(
                                    items[-1],
                                    dc["dual"]["alt_value"],
                                    opp_u,
                                    dc["dual"]["decimals"],
                                    bracket_damaged=bool(dc["dual"].get("bracket_damaged")),
                                    dual_bbox=dc["bbox"],
                                )
                                claimed_bboxes.extend(dc["cluster_bboxes"])
                                break
                    except Exception:
                        pass

    # ------------------------------------------------------------------
    # Pass 4: Notes from Stage 2 `notes_area["numbered_notes"]` & `inner_notes`
    # ------------------------------------------------------------------
    def _clean_proe_note_text(s_raw: str) -> str:
        s_out = re.sub(r"(?<=[\d°a-zA-Z])\s*#\s*(?=\d+(?:[.,]\d+)?)", " ±", s_raw)
        s_out = re.sub(r"(?<=\d)\s*\$(?=\s|$|[.,;:])", "°", s_out)
        s_out = re.sub(r"\b(DRILL|REAM|BORE|TAP)\s+[nN]\s*(?=\d)", r"\1 Ø", s_out, flags=re.I)
        return re.sub(r"\s+", " ", s_out).strip()

    def _order_tokens_as_lines(tok_list: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        if not tok_list:
            return []
        ordered = sorted(tok_list, key=lambda t: (t["bbox"][1] + t["bbox"][3] / 2.0, t["bbox"][0]))
        grouped_l: list[list[dict[str, Any]]] = []
        for tk in ordered:
            tcy = tk["bbox"][1] + tk["bbox"][3] / 2.0
            th = max(8.0, float(tk["bbox"][3]))
            if grouped_l:
                prev_l = grouped_l[-1]
                pcy = sum(p["bbox"][1] + p["bbox"][3] / 2.0 for p in prev_l) / len(prev_l)
                ph = max(8.0, max(float(p["bbox"][3]) for p in prev_l))
                if abs(tcy - pcy) <= 0.48 * max(th, ph):
                    prev_l.append(tk)
                    continue
            grouped_l.append([tk])
        for ln in grouped_l:
            ln.sort(key=lambda t: t["bbox"][0])
        return grouped_l

    pill_balloons_for_notes = [it for it in items if it.cls == "balloon" and not it.in_ignored_view]
    _view_hdr_only_re = re.compile(
        r"^(?:SCALE\s+\d+\s*:\s*\d+|(?:SECTION|DETAIL|VIEW)\s+[A-Z0-9]{1,3}(?:\s*[-–/]\s*[A-Z0-9]{1,3})?(?:\s+SCALE\s+\d+\s*:\s*\d+)?|群[细釉糖細])$",
        re.I,
    )
    accepted_note_bboxes: list[list[int]] = []
    claimed_note_pill_ids: set[str] = set()
    balloon_guided_note_regions: list[list[int]] = []

    # Pass 4-pre: Balloon-guided note grouping.
    # When >= 2 printed balloons form a vertical column along the left margin of a notes region,
    # group all non-header note tokens into one clean band per balloon instead of relying on brittle
    # line-gap heuristics that split multi-line notes or merge adjacent notes.
    _candidate_note_regions: list[list[int]] = []
    if notes_bbox and len(notes_bbox) >= 4:
        _candidate_note_regions.append([int(v) for v in notes_bbox[:4]])
    if has_real_inner_notes and inner_notes_bbox and len(inner_notes_bbox) >= 4:
        _in_w0, _in_h0 = int(inner_notes_bbox[2]), int(inner_notes_bbox[3])
        if not (_in_w0 > 0.35 * gray.shape[1] and _in_h0 > 0.30 * gray.shape[0]):
            _candidate_note_regions.append([int(v) for v in inner_notes_bbox[:4]])

    for nb_reg in _candidate_note_regions:
        rx, ry, rw, rh = nb_reg
        col_pills = [
            pb for pb in pill_balloons_for_notes
            if pb.id not in claimed_note_pill_ids
            and (rx - max(130.0, 2.5 * pb.bbox[2])) <= (pb.bbox[0] + pb.bbox[2] / 2.0) <= (rx + max(180.0, 0.50 * rw))
            and (ry - 24.0) <= (pb.bbox[1] + pb.bbox[3] / 2.0) <= (ry + rh + 24.0)
        ]
        if len(col_pills) >= 2:
            # Pick the dominant vertical pill column (most aligned pills) rather than median, which breaks
            # when an inflated notes_area bbox includes a couple of stray drawing pills on its left edge.
            best_col: list[DetectedItem] = []
            for seed_pb in col_pills:
                scx = seed_pb.bbox[0] + seed_pb.bbox[2] / 2.0
                sbw = max(24.0, float(seed_pb.bbox[2]))
                grp_pb = [p for p in col_pills if abs((p.bbox[0] + p.bbox[2] / 2.0) - scx) <= max(55.0, 1.15 * sbw)]
                if len(grp_pb) > len(best_col):
                    best_col = grp_pb
            col_pills = best_col
            col_pills.sort(key=lambda pb: pb.bbox[1])
            # Split across a large vertical gap ONLY when a notes-section header (e.g. 'NOTES:' or
            # 'UNLESS OTHERWISE SPECIFIED:') sits inside the gap, OR when the gap exceeds 380px.
            # This keeps multi-line notes (like a tall durability-test note between 30 and 31) intact
            # while still excluding view balloons (like 20/20B/20A) sitting above the notes header.
            med_ph = float(np.median([pb.bbox[3] for pb in col_pills]))
            split_gap = max(180.0, 6.5 * med_ph)
            sub_cols: list[list[DetectedItem]] = [[col_pills[0]]]
            for pb_c in col_pills[1:]:
                prev_bot_c = sub_cols[-1][-1].bbox[1] + sub_cols[-1][-1].bbox[3]
                vgap_c = pb_c.bbox[1] - prev_bot_c
                if vgap_c > split_gap:
                    gap_hdr_txt = " ".join(
                        str(tk.get("text") or "").strip()
                        for tk in tokens
                        if (rx - 10) <= (tk["bbox"][0] + tk["bbox"][2] / 2.0) <= (rx + rw + 20)
                        and (prev_bot_c - 6) <= (tk["bbox"][1] + tk["bbox"][3] / 2.0) <= (pb_c.bbox[1] + 6)
                    )
                    has_notes_hdr = bool(re.search(r"(?:UNLESS\s+OTHERWISE\s+SPECIFIED|\bGENERAL\s+NOTES\b|\bNOTES\s*:)", gap_hdr_txt, re.I))
                    if has_notes_hdr or vgap_c > max(380.0, 14.0 * med_ph):
                        sub_cols.append([pb_c])
                    else:
                        sub_cols[-1].append(pb_c)
                else:
                    sub_cols[-1].append(pb_c)
            if len(sub_cols) > 1:
                col_pills = max(sub_cols, key=lambda g: (len(g), g[0].bbox[1]))
            med_cx = float(np.median([pb.bbox[0] + pb.bbox[2] / 2.0 for pb in col_pills]))
            med_bw = float(np.median([pb.bbox[2] for pb in col_pills]))
        if len(col_pills) < 2:
            continue
        col_pills.sort(key=lambda pb: pb.bbox[1])
        # For bilingual side-by-side notes columns, cap this column's x-right before the next pill column
        col_max_x = float(rx + rw + 40)
        for other_pb in pill_balloons_for_notes:
            ob_cx = other_pb.bbox[0] + other_pb.bbox[2] / 2.0
            ob_cy = other_pb.bbox[1] + other_pb.bbox[3] / 2.0
            if (
                ob_cx > med_cx + max(120.0, 2.5 * med_bw)
                and (ry - 24.0) <= ob_cy <= (ry + rh + 24.0)
            ):
                col_max_x = min(col_max_x, float(other_pb.bbox[0] - 8))
        # Collect all candidate non-balloon tokens inside this notes region (excluding TB/rev/part tables)
        reg_toks = [
            tk for tk in tokens
            if (rx - 10) <= (tk["bbox"][0] + tk["bbox"][2] / 2.0) <= col_max_x
            and (ry - 16) <= (tk["bbox"][1] + tk["bbox"][3] / 2.0) <= (ry + rh + 24)
            and not any(_bbox_contains_center(ex, tk["bbox"]) for ex in excluded_for_chars)
            and not any(_bbox_contains_center(pb.bbox, tk["bbox"], pad=5.0) for pb in pill_balloons_for_notes)
        ]
        emitted_in_reg = 0
        for pi_idx, pb_it in enumerate(col_pills):
            px_b, py_b, pw_b, ph_b = pb_it.bbox
            band_y0 = py_b - max(8, int(0.45 * ph_b))
            if pi_idx > 0:
                prev_p = col_pills[pi_idx - 1]
                prev_bot = prev_p.bbox[1] + prev_p.bbox[3]
                if (py_b - prev_bot) <= max(6, int(0.40 * ph_b)):
                    # Tightly stacked pills: never reach up into the previous pill's row
                    band_y0 = max(band_y0, int(round((prev_bot + py_b) / 2.0)) - 1)
            if pi_idx + 1 < len(col_pills):
                nxt_p = col_pills[pi_idx + 1]
                if (nxt_p.bbox[1] - (py_b + ph_b)) <= max(6, int(0.40 * ph_b)):
                    band_y1 = int(round((py_b + ph_b + nxt_p.bbox[1]) / 2.0))
                else:
                    band_y1 = nxt_p.bbox[1] - max(4, int(0.28 * nxt_p.bbox[3]))
            else:
                band_y1 = ry + rh + 20
            band_toks = [
                tk for tk in reg_toks
                if (tk["bbox"][0] + tk["bbox"][2] / 2.0) >= (px_b + pw_b - 6.0)
                and band_y0 <= (tk["bbox"][1] + tk["bbox"][3] / 2.0) <= band_y1
            ]
            # Remove pure "NOTES:" header tokens sitting above/at the top of the first note
            band_toks = [
                tk for tk in band_toks
                if not re.fullmatch(r"(?:GENERAL\s+)?NOTES?\s*[:.]?", str(tk.get("text") or "").strip(), re.I)
            ]
            if not band_toks:
                continue
            band_lines = _order_tokens_as_lines(band_toks)
            # For the last pill in the column, stop before any large vertical blank gap (e.g. sheet footer)
            if pi_idx + 1 == len(col_pills) and len(band_lines) >= 2:
                trimmed_lines = [band_lines[0]]
                for ln_cur in band_lines[1:]:
                    prev_y1 = max(t["bbox"][1] + t["bbox"][3] for t in trimmed_lines[-1])
                    prev_h = max(12, max(t["bbox"][3] for t in trimmed_lines[-1]))
                    cur_y0 = min(t["bbox"][1] for t in ln_cur)
                    if (cur_y0 - prev_y1) > max(68, int(3.2 * prev_h)):
                        break
                    cur_ln_txt = " ".join(str(t.get("text") or "").strip() for t in ln_cur)
                    if re.search(r"\b(?:KEY|MINOR|TOOLING)\s+CHARACTERISTIC\b", cur_ln_txt, re.I):
                        break
                    trimmed_lines.append(ln_cur)
                band_lines = trimmed_lines
            kept_toks = [t for ln in band_lines for t in ln]
            raw_ntxt = " ".join(
                " ".join(str(t.get("text") or "").strip() for t in ln if str(t.get("text") or "").strip())
                for ln in band_lines
            )
            ntext_clean = _clean_proe_note_text(raw_ntxt)
            ntext_clean = re.sub(r"^\s*(?:GENERAL\s+)?NOTES?\s*[:.]?\s*", "", ntext_clean, flags=re.I).strip()
            # Strip leading bullet/index token ONLY when it duplicates the balloon number or looks like "1." / "1)"
            if pb_it.balloon_number is not None:
                ntext_clean = re.sub(rf"^\s*{re.escape(str(pb_it.balloon_number))}\s*[.):\-]\s*", "", ntext_clean).strip()
            if sum(ch.isalnum() for ch in ntext_clean) < 3:
                continue
            nx0 = min(int(t["bbox"][0]) for t in kept_toks)
            ny0 = min(int(t["bbox"][1]) for t in kept_toks)
            nx1 = max(int(t["bbox"][0] + t["bbox"][2]) for t in kept_toks)
            ny1 = max(int(t["bbox"][1] + t["bbox"][3]) for t in kept_toks)
            n_box = [nx0, ny0, max(4, nx1 - nx0), max(4, ny1 - ny0)]
            note_parsed: dict[str, Any] = {
                "note_number": pb_it.balloon_number,
                "text": ntext_clean,
            }
            if "number_inferred_from_sequence" in pb_it.validation_flags:
                note_parsed["inferred_from_sequence"] = True
                note_parsed["note"] = "number inferred from sequence"
                note_parsed["needs_review"] = True
            _enrich_and_append(
                cls="note",
                bbox=n_box,
                text=ntext_clean,
                conf=0.92,
                source=_rule_source_label(tokens, n_box),
                parsed=note_parsed,
                balloon_number=pb_it.balloon_number,
                balloon_source="existing" if pb_it.balloon_number is not None else None,
            )
            if "number_inferred_from_sequence" in pb_it.validation_flags:
                if "number_inferred_from_sequence" not in items[-1].validation_flags:
                    items[-1].validation_flags.append("number_inferred_from_sequence")
                if "number inferred from sequence" not in items[-1].validation_messages:
                    items[-1].validation_messages.append("number inferred from sequence")
                items[-1].needs_review = True
            claimed_note_pill_ids.add(pb_it.id)
            accepted_note_bboxes.append(n_box)
            emitted_in_reg += 1
        if emitted_in_reg >= 2:
            balloon_guided_note_regions.append(nb_reg)

    raw_note_entries = (
        list(notes_area.get("numbered_notes") or [])
        + list(inner_notes_area.get("numbered_notes") or [])
        + list(inner_notes_area.get("cjk_notes") or [])
    )
    # Process larger/fuller note paragraphs first so overlapping sub-line OCR fragments are skipped cleanly
    all_note_entries = sorted(
        raw_note_entries,
        key=lambda e: (
            -((int(e["bbox"][2]) * int(e["bbox"][3])) if e.get("bbox") and len(e["bbox"]) >= 4 else 0),
            -len(str(e.get("text") or "")),
        ),
    )
    for note_entry in all_note_entries:
        nb = note_entry.get("bbox")
        ntext = _clean_proe_note_text(str(note_entry.get("text", "")).strip())
        if not nb or not ntext:
            continue
        if _view_hdr_only_re.fullmatch(" ".join(ntext.split())):
            continue
        bbox = [int(v) for v in nb[:4]]
        # Reject title-block boilerplate headers/cells leaked as notes (while keeping real mass/weight callouts)
        if tb_bbox and len(tb_bbox) >= 4 and _bbox_contains_center(tb_bbox, bbox, pad=10.0):
            _tb_keep = bool(re.search(r"\b(?:CALCULATED\s+MASS|ESTIMATED\s+WEIGHT|MASS\s*:\s*\d|WEIGHT\s*:\s*\d)", ntext, re.I))
            _tb_boiler = bool(re.search(
                r"(?:UNLESS\s+OTHERWISE\s+SPECIFIED|DIMENSIONS\s+ARE\s+IN|ACCORDANCE\s+(?:REF:?\s*)?WITH\s+ASME|THIRD\s+ANGLE\s+PROJECTION|TOLERANCE\s+ON|CAD\s+SYSTEM|DRAWING\s+NUMBER|PROPRIETARY|CONFIDENTIAL)",
                ntext,
                re.I,
            )) or bool(re.fullmatch(r"(?:ANGLE|SCALE|SHEET|SIZE|REV|DATE|WEIGHT|MASS|DRAWN|CHECKED|APPROVED)[.:]?", ntext.strip(), re.I))
            if _tb_boiler and not _tb_keep:
                continue
        if any(_bbox_contains_center(bg_r, bbox, pad=12.0) for bg_r in balloon_guided_note_regions):
            continue
        if any(_bbox_iou_xywh(bbox, cb) > 0.45 for cb in claimed_bboxes):
            continue
        # Skip overlapping sub-row/duplicate OCR note fragments contained inside an already-accepted note box
        bx_n, by_n, bw_n, bh_n = bbox
        is_dup_frag = False
        for ab in accepted_note_bboxes:
            ax, ay, aw, ah = ab
            ox = max(0, min(bx_n + bw_n, ax + aw) - max(bx_n, ax))
            oy = max(0, min(by_n + bh_n, ay + ah) - max(by_n, ay))
            if ox >= 0.60 * max(1, min(bw_n, aw)) and oy >= 0.60 * max(1, min(bh_n, ah)):
                is_dup_frag = True
                break
        if is_dup_frag:
            continue
        nx, ny, nw, nh = bbox
        matched_note_pill: Optional[DetectedItem] = None
        best_np_d = float("inf")
        for pb_it in pill_balloons_for_notes:
            if pb_it.id in claimed_note_pill_ids:
                continue
            bx_p, by_p, bw_p, bh_p = pb_it.bbox
            bcy_p = by_p + bh_p / 2.0
            dx_np = nx - (bx_p + bw_p)
            if -24.0 <= dx_np <= max(140.0, 2.8 * bw_p) and (ny - 4.0) <= bcy_p <= (ny + nh + 4.0):
                if abs(dx_np) < best_np_d:
                    best_np_d = abs(dx_np)
                    matched_note_pill = pb_it
        if matched_note_pill is not None:
            claimed_note_pill_ids.add(matched_note_pill.id)
        has_any_note_pills = any(
            (ny - 60.0) <= (pb.bbox[1] + pb.bbox[3] / 2.0) <= (ny + nh + 60.0)
            and -24.0 <= (nx - (pb.bbox[0] + pb.bbox[2])) <= max(180.0, 3.5 * pb.bbox[2])
            for pb in pill_balloons_for_notes
        )
        note_num = matched_note_pill.balloon_number if matched_note_pill is not None else None
        note_parsed: dict[str, Any] = {
            "note_number": matched_note_pill.balloon_number if matched_note_pill is not None else note_entry.get("number"),
            "text": ntext,
        }
        if matched_note_pill is not None and "number_inferred_from_sequence" in matched_note_pill.validation_flags:
            note_parsed["inferred_from_sequence"] = True
            note_parsed["note"] = "number inferred from sequence"
            note_parsed["needs_review"] = True
        _enrich_and_append(
            cls="note",
            bbox=bbox,
            text=ntext,
            conf=0.90,
            source=_rule_source_label(tokens, bbox),
            parsed=note_parsed,
            balloon_number=note_num,
            balloon_source="existing" if note_num is not None else None,
        )
        accepted_note_bboxes.append(bbox)
        if matched_note_pill is not None and "number_inferred_from_sequence" in matched_note_pill.validation_flags:
            if "number_inferred_from_sequence" not in items[-1].validation_flags:
                items[-1].validation_flags.append("number_inferred_from_sequence")
            if "number inferred from sequence" not in items[-1].validation_messages:
                items[-1].validation_messages.append("number inferred from sequence")
            items[-1].needs_review = True

    # Pass 4c (run before 4b so BOM row pills are cleanly claimed first): Extract BOM / Part Table data rows
    part_tbl = layout.get("part_table") if isinstance(layout.get("part_table"), dict) else None
    pt_box = part_tbl.get("bbox") if part_tbl else None
    if pt_box and len(pt_box) >= 4:
        ptx, pty, ptw, pth = [int(v) for v in pt_box[:4]]
        if ptw >= 120 and pth >= 45:
            x_sl0, x_sl1 = max(0, ptx + 6), min(gray.shape[1], ptx + int(0.65 * ptw))
            y_sl0, y_sl1 = max(0, pty), min(gray.shape[0], pty + pth)
            h_ys: list[int] = [y_sl0]
            if x_sl1 > x_sl0 + 20 and y_sl1 > y_sl0 + 20:
                row_dark = np.mean(gray[y_sl0:y_sl1, x_sl0:x_sl1] < 190, axis=1)
                for idx_y, val_d in enumerate(row_dark):
                    yy = y_sl0 + idx_y
                    if val_d >= 0.42 and (yy - h_ys[-1]) >= 14:
                        h_ys.append(yy)
            if (y_sl1 - h_ys[-1]) >= 14:
                h_ys.append(y_sl1)
            row_bands: list[tuple[int, int]] = [(h_ys[i], h_ys[i + 1]) for i in range(len(h_ys) - 1) if (h_ys[i + 1] - h_ys[i]) >= 16]
            pt_toks = [
                t for t in tokens
                if ptx - 4 <= (t["bbox"][0] + t["bbox"][2] / 2.0) <= ptx + ptw + 4
                and pty - 4 <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= pty + pth + 4
            ]
            for ry0, ry1 in row_bands:
                row_t = [t for t in pt_toks if ry0 - 3 <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= ry1 + 3]
                # Order left-to-right across visual lines inside each row (prevents multi-line cells interleaving)
                row_lines = _order_tokens_as_lines(row_t)
                row_txt = " ".join(
                    " ".join(str(t.get("text") or "").strip() for t in ln if str(t.get("text") or "").strip())
                    for ln in row_lines
                ).strip()
                if re.search(r"\b(?:S\.?\s*NO|ITEM|PART\s*NO|DESCRIPTION)\b", row_txt, re.I) and re.search(
                    r"(?:QTY|MATERIAL|WEIGHT|SURFACE\s*FINISH|FINISH|COMMENTS)", row_txt, re.I
                ):
                    continue
                has_desc = any(t["bbox"][0] <= ptx + 0.45 * ptw and sum(ch.isalpha() for ch in str(t.get("text") or "")) >= 4 for t in row_t)
                has_cols = bool(BOM_MATERIAL_TOKEN_RE.search(row_txt))
                if not has_desc or not has_cols:
                    rcrop = gray[max(0, ry0 + 2) : min(gray.shape[0], ry1 - 2), max(0, ptx + 3) : min(gray.shape[1], ptx + int(0.66 * ptw))]
                    if rcrop.size > 0 and rcrop.shape[0] >= 12 and rcrop.shape[1] >= 40 and int(np.sum(rcrop < 190)) >= 20:
                        try:
                            from inspection.ingest import _run_rapidocr
                            rup = cv2.resize(rcrop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
                            rpad = cv2.copyMakeBorder(rup, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
                            rres = _run_rapidocr(cv2.cvtColor(rpad, cv2.COLOR_GRAY2BGR), page=1)
                            left_s = " ".join(str(rt.get("text") or "").strip() for rt in sorted(rres, key=lambda x: x["bbox"][0]) if str(rt.get("text") or "").strip())
                            right_toks = [t for t in row_t if t["bbox"][0] >= ptx + int(0.66 * ptw) - 10]
                            right_s = " ".join(str(t.get("text") or "").strip() for t in right_toks if str(t.get("text") or "").strip())
                            comb_s = f"{left_s} {right_s}".strip()
                            if comb_s and len(comb_s) > len(row_txt):
                                row_txt = comb_s
                        except Exception:
                            pass
                if sum(ch.isalnum() for ch in row_txt) < 4:
                    continue
                r_box = [ptx + 3, ry0 + 2, max(20, ptw - 6), max(12, ry1 - ry0 - 4)]
                matched_bom_pill: Optional[DetectedItem] = None
                best_bp_d = float("inf")
                for pb_it in pill_balloons_for_notes:
                    if pb_it.id in claimed_note_pill_ids:
                        continue
                    bx_p, by_p, bw_p, bh_p = pb_it.bbox
                    bcy_p = by_p + bh_p / 2.0
                    dx_bp = r_box[0] - (bx_p + bw_p)
                    if -20.0 <= dx_bp <= max(140.0, 2.8 * bw_p) and (ry0 - 4.0) <= bcy_p <= (ry1 + 4.0):
                        if abs(dx_bp) < best_bp_d:
                            best_bp_d = abs(dx_bp)
                            matched_bom_pill = pb_it
                if matched_bom_pill is not None:
                    claimed_note_pill_ids.add(matched_bom_pill.id)
                bom_bnum = matched_bom_pill.balloon_number if matched_bom_pill is not None else None
                _enrich_and_append(
                    cls="note",
                    bbox=r_box,
                    text=row_txt,
                    conf=0.88,
                    source=_rule_source_label(tokens, r_box),
                    parsed={
                        "is_bom_row": True,
                        "text": row_txt,
                        **({"note_number": bom_bnum} if bom_bnum is not None else {}),
                    },
                    balloon_number=bom_bnum,
                    balloon_source="existing" if bom_bnum is not None else None,
                )

    # Pass 4b: Recover balloon-pointed prose callouts AND multi-line engineering specification blocks
    # (e.g. "AREA FOR ASSEMBLY DATE CODE & ...", or multi-line "BUSH HALF OF HOLE ... DRILL Ø9.5 ... PCD 54±0.2")
    balloon_items_snapshot = [it for it in items if it.cls == "balloon" and not it.in_ignored_view]
    items_to_remove_4b: set[str] = set()
    for b_it in balloon_items_snapshot:
        if b_it.id in claimed_note_pill_ids:
            continue
        bx, by, bw, bh = b_it.bbox
        bcy = by + bh / 2.0
        # Check if there is already a simple single-line non-balloon item immediately right/left of this balloon
        # (do NOT skip if it's part of a multi-line engineering prose+spec paragraph like BUSH HALF OF HOLE...)
        direct_right_items = [
            other for other in items
            if other.id not in items_to_remove_4b
            and other.cls != "balloon"
            and not other.in_ignored_view
            and -14.0 <= (other.bbox[0] - (bx + bw)) <= max(180.0, 4.0 * bw)
            and abs((other.bbox[1] + other.bbox[3] / 2.0) - bcy) <= max(20.0, 0.90 * bh)
        ]
        if direct_right_items:
            continue
        # Search tokens on the balloon's horizontal row (tight vertical tolerance so stacked lines don't interleave).
        # Filter only the NEAREST token by max_gap_px, then chain the full contiguous line so wide left-aligned
        # callout lines (e.g. 'BUSH HALF OF HOLE THREADED THRU') are never truncated.
        def _find_seed_row(allow_claimed: bool, max_gap_px: float) -> tuple[list[dict[str, Any]], bool]:
            for is_right in (True, False):
                cands_r = []
                for t in tokens:
                    tb = t["bbox"]
                    tcy = tb[1] + tb[3] / 2.0
                    if abs(tcy - bcy) > max(12.0, 0.62 * max(bh, tb[3])):
                        continue
                    if is_right:
                        if tb[0] < bx + bw - 6.0:
                            continue
                    else:
                        if tb[0] + tb[2] > bx + 6.0:
                            continue
                    if any(_bbox_contains_center(ex, tb) for ex in excluded_for_chars):
                        continue
                    if not allow_claimed and any(_bbox_contains_center(cb, tb, pad=2.0) for cb in claimed_bboxes):
                        continue
                    if any(ob.cls == "balloon" and _bbox_contains_center(ob.bbox, tb, pad=4.0) for ob in balloon_items_snapshot):
                        continue
                    cands_r.append(t)
                if not cands_r:
                    continue
                seed_lines = _order_tokens_as_lines(cands_r)
                best_ln = min(
                    seed_lines,
                    key=lambda ln: abs((sum(t["bbox"][1] + t["bbox"][3] / 2.0 for t in ln) / len(ln)) - bcy),
                )
                # Enforce max_gap_px strictly on the token closest to the balloon, then chain all contiguous words on that line
                if is_right:
                    if (best_ln[0]["bbox"][0] - (bx + bw)) > max_gap_px:
                        continue
                    chained = [best_ln[0]]
                    cur_edge = best_ln[0]["bbox"][0] + best_ln[0]["bbox"][2]
                    for rt in best_ln[1:]:
                        if (rt["bbox"][0] - cur_edge) > max(65.0, 3.2 * bh):
                            break
                        if any(
                            ob.cls == "balloon"
                            and abs((ob.bbox[1] + ob.bbox[3] / 2.0) - bcy) <= max(18.0, 0.85 * bh)
                            and cur_edge - 4.0 <= ob.bbox[0] <= rt["bbox"][0] + 4.0
                            for ob in balloon_items_snapshot
                        ):
                            break
                        chained.append(rt)
                        cur_edge = max(cur_edge, rt["bbox"][0] + rt["bbox"][2])
                else:
                    if (bx - (best_ln[-1]["bbox"][0] + best_ln[-1]["bbox"][2])) > max_gap_px:
                        continue
                    chained = [best_ln[-1]]
                    cur_edge = best_ln[-1]["bbox"][0]
                    for rt in reversed(best_ln[:-1]):
                        if (cur_edge - (rt["bbox"][0] + rt["bbox"][2])) > max(65.0, 3.2 * bh):
                            break
                        if any(
                            ob.cls == "balloon"
                            and abs((ob.bbox[1] + ob.bbox[3] / 2.0) - bcy) <= max(18.0, 0.85 * bh)
                            and rt["bbox"][0] - 4.0 <= ob.bbox[0] <= cur_edge + 4.0
                            for ob in balloon_items_snapshot
                        ):
                            break
                        chained.append(rt)
                        cur_edge = min(cur_edge, rt["bbox"][0])
                    chained.reverse()
                blk_x0 = min(bx + bw, chained[0]["bbox"][0]) if is_right else min(chained[-1]["bbox"][0] + chained[-1]["bbox"][2], bx)
                blk_x1 = max(bx + bw, chained[0]["bbox"][0]) if is_right else max(chained[-1]["bbox"][0] + chained[-1]["bbox"][2], bx)
                if any(
                    ob is not b_it
                    and abs((ob.bbox[1] + ob.bbox[3] / 2.0) - bcy) <= max(20.0, 0.9 * bh)
                    and blk_x0 + 4.0 <= (ob.bbox[0] + ob.bbox[2] / 2.0) <= blk_x1 - 4.0
                    for ob in balloon_items_snapshot
                ):
                    continue
                return chained, is_right
            return [], True

        # First try unclaimed prose lines within normal stub distance; then allow wider gap (up to 280px)
        # ONLY for multi-line engineering prose paragraphs pointed to by a horizontal leader (e.g. Balloons 13 & 15)
        chained, is_right_of_balloon = _find_seed_row(allow_claimed=False, max_gap_px=max(135.0, 2.8 * bw))
        allow_multiline_consolidation = False
        if not chained:
            chained_w, is_right_w = _find_seed_row(allow_claimed=True, max_gap_px=max(280.0, 4.6 * bw))
            if chained_w:
                cand_ltxt = _clean_proe_note_text(" ".join(str(t.get("text") or "").strip() for t in chained_w))
                if len(re.findall(r"[A-Za-z]{3,}", cand_ltxt)) >= 2:
                    chained, is_right_of_balloon = chained_w, is_right_w
                    allow_multiline_consolidation = True
        else:
            # If the unclaimed seed sits on a row that also has claimed tokens immediately to its left/right
            # (e.g. Balloon 15 sitting right of 'HUB HALF OF HOLE THREADED THRU'), expand across the full visual row
            # when checking for multi-line block consolidation so the left edge isn't clipped!
            chained_full, _ = _find_seed_row(allow_claimed=True, max_gap_px=max(280.0, 4.6 * bw))
            if chained_full and len(chained_full) > len(chained):
                full_seed_x0 = min(int(t["bbox"][0]) for t in chained_full)
                cur_seed_x0 = min(int(t["bbox"][0]) for t in chained)
                if full_seed_x0 < cur_seed_x0 - 30:
                    chained = chained_full
        if not chained:
            continue

        seed_txt = _clean_proe_note_text(" ".join(str(t.get("text", "")).strip() for t in chained if str(t.get("text", "")).strip()))
        seed_txt = re.sub(r"^\s*(?:GENERAL\s+)?NOTES\s*[:.]?\s*", "", seed_txt, flags=re.I).strip()
        if re.fullmatch(r"(?:APPROVED|CHECKED|DRAWN|STAND|APPR\.?|DATE|SCALE|PRODUCTION|PROTOTYPE|RELEASE)", seed_txt, re.I) or re.fullmatch(r"SCALE\s+[0-9Il|]+\s*:\s*[0-9Il|]+", seed_txt, re.I):
            continue
        # Reject classification + revision bubble clusters (e.g. "KEY B05 D01", "B06", "D03") so they never steal a balloon from its dimension
        _seed_parts = seed_txt.split()
        if _seed_parts and all(
            re.fullmatch(r"(?:KEY|SC|CC|SPC|[A-HJ-Z]0\d|[A-Z]\d{1,2})", pt, re.I)
            for pt in _seed_parts
        ):
            continue
        if sum(ch.isalpha() for ch in seed_txt) < 4 or _view_hdr_only_re.fullmatch(" ".join(seed_txt.split())):
            continue

        # Collect tightly-aligned continuation lines BOTH ABOVE and BELOW the seed line!
        # Group all candidate tokens in the horizontal band around the seed line into visual lines first.
        nx0 = min(int(t["bbox"][0]) for t in chained)
        ny0 = min(int(t["bbox"][1]) for t in chained)
        nx1 = max(int(t["bbox"][0] + t["bbox"][2]) for t in chained)
        ny1 = max(int(t["bbox"][1] + t["bbox"][3]) for t in chained)
        seed_h = max(12, max(int(t["bbox"][3]) for t in chained))
        seed_cy = (ny0 + ny1) / 2.0

        # Check whether neighboring lines directly above/below contain prose lines (multi-line block)
        def _gather_aligned_block(include_claimed: bool) -> list[list[dict[str, Any]]]:
            cand_pool = [
                t for t in tokens
                if (nx0 - 45) <= t["bbox"][0] <= (nx1 + 260)
                and (ny0 - 260) <= t["bbox"][1] <= (ny1 + 260)
                and not any(_bbox_contains_center(ex, t["bbox"]) for ex in excluded_for_chars)
                and (include_claimed or not any(_bbox_contains_center(cl, t["bbox"], pad=2.0) for cl in claimed_bboxes))
                and not any(ob.cls == "balloon" and _bbox_contains_center(ob.bbox, t["bbox"], pad=4.0) for ob in balloon_items_snapshot)
            ]
            if not cand_pool:
                return [list(chained)]
            all_vlines = _order_tokens_as_lines(cand_pool)
            # Keep only tokens on each visual line that stay horizontally contiguous with the paragraph's x-range
            filtered_vlines: list[list[dict[str, Any]]] = []
            for ln in all_vlines:
                sub = [t for t in ln if (nx0 - 45) <= t["bbox"][0] <= (nx1 + 220)]
                if not sub:
                    continue
                # Stop at large horizontal gaps from the block's left anchor so unrelated callouts on the same row aren't pulled in
                sub.sort(key=lambda t: t["bbox"][0])
                kept_sub = [sub[0]]
                for st in sub[1:]:
                    if (st["bbox"][0] - (kept_sub[-1]["bbox"][0] + kept_sub[-1]["bbox"][2])) > max(70.0, 2.4 * max(seed_h, st["bbox"][3])):
                        break
                    kept_sub.append(st)
                # Left edge must be roughly aligned with the block's left margin (or centered for marking labels)
                lx0 = kept_sub[0]["bbox"][0]
                lx1 = kept_sub[-1]["bbox"][0] + kept_sub[-1]["bbox"][2]
                if lx0 <= nx1 + 15 and lx1 >= nx0 - 15 and abs(lx0 - nx0) <= max(180, int(0.65 * max(nx1 - nx0, 120))):
                    txt_l = " ".join(str(t.get("text") or "").strip() for t in kept_sub)
                    if sum(ch.isalpha() for ch in txt_l) >= 3:
                        filtered_vlines.append(kept_sub)
            if not filtered_vlines:
                return [list(chained)]
            # Find index of the seed line
            seed_idx = min(
                range(len(filtered_vlines)),
                key=lambda idx_l: abs((sum(t["bbox"][1] + t["bbox"][3] / 2.0 for t in filtered_vlines[idx_l]) / len(filtered_vlines[idx_l])) - seed_cy),
            )
            block_lns = [filtered_vlines[seed_idx]]
            # Walk UPWARD
            cur_y0 = min(t["bbox"][1] for t in block_lns[0])
            cur_h_u = max(12, max(t["bbox"][3] for t in block_lns[0]))
            for ui in range(seed_idx - 1, -1, -1):
                uln = filtered_vlines[ui]
                uy0 = min(t["bbox"][1] for t in uln)
                uy1 = max(t["bbox"][1] + t["bbox"][3] for t in uln)
                uh = max(12, max(t["bbox"][3] for t in uln))
                vgap_u = cur_y0 - uy1
                if uy0 >= cur_y0 - 4 or not (-max(14, int(0.55 * cur_h_u)) <= vgap_u <= max(18, int(0.85 * max(cur_h_u, uh)))):
                    break
                block_lns.insert(0, uln)
                cur_y0 = uy0
                cur_h_u = uh
            # Walk DOWNWARD
            cur_y1 = max(t["bbox"][1] + t["bbox"][3] for t in block_lns[-1])
            cur_h_d = max(12, max(t["bbox"][3] for t in block_lns[-1]))
            for di in range(seed_idx + 1, len(filtered_vlines)):
                dln = filtered_vlines[di]
                dy0 = min(t["bbox"][1] for t in dln)
                dy1 = max(t["bbox"][1] + t["bbox"][3] for t in dln)
                dh = max(12, max(t["bbox"][3] for t in dln))
                vgap_d = dy0 - cur_y1
                if dy1 <= cur_y1 + 4 or not (-max(14, int(0.55 * cur_h_d)) <= vgap_d <= max(18, int(0.85 * max(cur_h_d, dh)))):
                    break
                block_lns.append(dln)
                cur_y1 = dy1
                cur_h_d = dh
            return block_lns

        # Check if this sits in a multi-line engineering paragraph that also contains extracted paragraph-callout specs
        full_block_lns = _gather_aligned_block(include_claimed=True)
        bx0_f = min(int(t["bbox"][0]) for ln in full_block_lns for t in ln)
        by0_f = min(int(t["bbox"][1]) for ln in full_block_lns for t in ln)
        bx1_f = max(int(t["bbox"][0] + t["bbox"][2]) for ln in full_block_lns for t in ln)
        by1_f = max(int(t["bbox"][1] + t["bbox"][3]) for ln in full_block_lns for t in ln)
        full_box_f = [bx0_f, by0_f, max(4, bx1_f - bx0_f), max(4, by1_f - by0_f)]

        # Count how many balloons point into this vertical block span
        other_balloons_on_block = [
            ob for ob in balloon_items_snapshot
            if ob is not b_it
            and (by0_f - 10) <= (ob.bbox[1] + ob.bbox[3] / 2.0) <= (by1_f + 10)
            and (
                (is_right_of_balloon and abs(ob.bbox[0] - bx) <= max(65.0, 1.5 * bw))
                or (not is_right_of_balloon and abs(ob.bbox[0] - bx) <= max(65.0, 1.5 * bw))
            )
        ]
        # Existing parsed dimension items inside this multi-line block (e.g., BSW, PCD, DRILL extracted by Pass 3e)
        embedded_items = [
            it for it in items
            if it.id not in items_to_remove_4b
            and it.cls not in ("balloon", "note", "datum_label", "gdt_frame", "surface_finish")
            and not it.in_ignored_view
            and _bbox_contains_center(full_box_f, it.bbox, pad=8.0)
        ]
        prose_line_count = sum(
            1 for ln in full_block_lns
            if len(re.findall(r"[A-Za-z]{3,}", " ".join(str(t.get("text") or "") for t in ln))) >= 2
        )

        if (
            len(full_block_lns) >= 3
            and prose_line_count >= 2
            and embedded_items
            and not other_balloons_on_block
            and not any(
                nt_e.cls == "note" and _bbox_iou_xywh(full_box_f, nt_e.bbox) > 0.20
                for nt_e in items
            )
            and len(" ".join(" ".join(str(t.get("text") or "") for t in ln) for ln in full_block_lns).split()) <= 32
        ):
            # Consolidate this entire multi-line engineering specification block (e.g. Balloons 13 & 15) under this sole balloon!
            line_strs = [
                _clean_proe_note_text(" ".join(str(t.get("text") or "").strip() for t in ln if str(t.get("text") or "").strip()))
                for ln in full_block_lns
            ]
            full_txt = "; ".join(ls for ls in line_strs if ls)
            # Pick the primary numeric drill/PCD spec (preferring DRILL/hole or PCD over thread) for structured tolerance reporting
            primary_emb = next(
                (it for it in embedded_items if "DRILL" in it.text.upper() or "REAM" in it.text.upper() or "BORE" in it.text.upper()),
                next((it for it in embedded_items if "PCD" in it.text.upper()), embedded_items[0]),
            )
            merged_parsed = dict(primary_emb.parsed or {})
            merged_parsed["raw_text"] = full_txt
            merged_parsed["sub_specs"] = [
                {"text": it.text, "cls": it.cls, "parsed": dict(it.parsed or {})}
                for it in embedded_items
            ]
            merged_parsed["is_multiline_callout"] = True
            for emb_it in embedded_items:
                items_to_remove_4b.add(emb_it.id)
            _enrich_and_append(
                cls=primary_emb.cls,
                bbox=full_box_f,
                text=full_txt,
                conf=0.90,
                source=_rule_source_label(tokens, full_box_f),
                parsed=merged_parsed,
                balloon_number=b_it.balloon_number,
                balloon_source="existing" if b_it.balloon_number is not None else None,
            )
            claimed_note_pill_ids.add(b_it.id)
            continue

        if allow_multiline_consolidation:
            # Wide-gap match was only allowed for multi-line engineering spec consolidation above
            continue

        # Standard unclaimed prose callout block (e.g. Balloon 2 marking callout, T43064 #3 coating area note)
        uncl_block_lns = _gather_aligned_block(include_claimed=False)
        line_strs_u = [
            _clean_proe_note_text(" ".join(str(t.get("text") or "").strip() for t in ln if str(t.get("text") or "").strip()))
            for ln in uncl_block_lns
        ]
        line_txt = " ".join(ls for ls in line_strs_u if ls).strip()
        line_txt = re.sub(r"^\s*(?:GENERAL\s+)?NOTES\s*[:.]?\s*", "", line_txt, flags=re.I).strip()
        if sum(ch.isalpha() for ch in line_txt) >= 4 and not _view_hdr_only_re.fullmatch(" ".join(line_txt.split())):
            ux0 = min(int(t["bbox"][0]) for ln in uncl_block_lns for t in ln)
            uy0 = min(int(t["bbox"][1]) for ln in uncl_block_lns for t in ln)
            ux1 = max(int(t["bbox"][0] + t["bbox"][2]) for ln in uncl_block_lns for t in ln)
            uy1 = max(int(t["bbox"][1] + t["bbox"][3]) for ln in uncl_block_lns for t in ln)
            nb_box = [ux0, uy0, max(4, ux1 - ux0), max(4, uy1 - uy0)]
            _enrich_and_append(
                cls="note",
                bbox=nb_box,
                text=line_txt,
                conf=0.88,
                source=_rule_source_label(tokens, nb_box),
                parsed={"note_number": b_it.balloon_number, "text": line_txt},
                balloon_number=b_it.balloon_number,
                balloon_source="existing" if b_it.balloon_number is not None else None,
            )
            claimed_note_pill_ids.add(b_it.id)

    if items_to_remove_4b:
        items = [it for it in items if it.id not in items_to_remove_4b]

    # Remove bare numeric linear_dim duplicates completely contained inside an 'UNLESS OTHERWISE SPECIFIED'
    # general finish/radius note (e.g. '3.2' duplicated inside '3.2 UNLESS OTHERWISE SPECIFIED').
    _uos_notes = [
        nt_u for nt_u in items
        if nt_u.cls == "note" and re.search(r"UNLESS\s+OTHERWISE\s+SPECIFIED", str(nt_u.text or ""), re.I)
    ]
    if _uos_notes:
        items = [
            it_u for it_u in items
            if not (
                it_u.cls == "linear_dim"
                and re.fullmatch(r"\d+(?:[.,]\d+)?", str(it_u.text or "").strip())
                and any(_bbox_contains_center(nt_u.bbox, it_u.bbox, pad=4.0) for nt_u in _uos_notes)
            )
        ]

    # Pass 4c-2: Suppress bare note-index numbers (e.g. "3.") inside NOTES block AND
    # general default surface roughness (e.g. "Ra 6.3") directly right of "UNLESS OTHERWISE SPECIFIED, SURFACE ROUGHNESS:"
    _notes_area_obj = layout.get("notes_area") or {}
    _notes_box_4c = _notes_area_obj.get("bbox")
    _numbered_notes_4c = _notes_area_obj.get("numbered_notes") or []
    _uos_rough_lines = [
        t["bbox"] for t in tokens
        if re.search(r"UNLESS\s+OTHERWISE\s+SPECIFIED", str(t.get("text") or ""), re.I)
        and re.search(r"(?:SURFACE\s+ROUGHNESS|ROUGHNESS|FINISH)", str(t.get("text") or ""), re.I)
        and isinstance(t.get("bbox"), (list, tuple)) and len(t["bbox"]) >= 4
    ]
    if _notes_box_4c or _uos_rough_lines or _numbered_notes_4c:
        _kept_4c: list[DetectedItem] = []
        for it_n in items:
            if it_n.in_ignored_view:
                _kept_4c.append(it_n)
                continue
            ibx, iby, ibw, ibh = [float(v) for v in it_n.bbox[:4]]
            icx, icy = ibx + ibw / 2.0, iby + ibh / 2.0
            it_txt_n = str(it_n.text or "").strip()
            # 1) Bare note index digit ("1".."99") inside notes box or immediately left of a numbered note line
            if it_n.cls == "linear_dim" and re.fullmatch(r"\d{1,2}\.?", it_txt_n):
                in_notes_box = bool(
                    _notes_box_4c and len(_notes_box_4c) >= 4
                    and (_notes_box_4c[0] - 12) <= icx <= (_notes_box_4c[0] + _notes_box_4c[2] + 12)
                    and (_notes_box_4c[1] - 12) <= icy <= (_notes_box_4c[1] + _notes_box_4c[3] + 12)
                )
                left_of_note = any(
                    len(nn.get("bbox") or []) >= 4
                    and abs(icy - (nn["bbox"][1] + nn["bbox"][3] / 2.0)) <= max(24.0, float(nn["bbox"][3]) * 0.9)
                    and -10.0 <= (nn["bbox"][0] - (ibx + ibw)) <= 120.0
                    for nn in _numbered_notes_4c
                )
                if in_notes_box or left_of_note:
                    continue
            # 2) Global default surface finish directly right of "UNLESS OTHERWISE SPECIFIED, SURFACE ROUGHNESS:"
            if it_n.cls == "surface_finish" and _uos_rough_lines:
                is_uos_sf = any(
                    abs(icy - (nb[1] + nb[3] / 2.0)) <= max(36.0, float(nb[3]) * 1.1)
                    and -20.0 <= (ibx - (nb[0] + nb[2])) <= 180.0
                    for nb in _uos_rough_lines
                )
                if is_uos_sf:
                    continue
            _kept_4c.append(it_n)
        items = _kept_4c

    # Pass 4d: Rescue diagonal (±45°) or vertical (±90°) callouts next to otherwise unlinked existing balloons
    _notes_bx = (layout.get("notes_area") or {}).get("bbox")
    _inotes_bx = (layout.get("inner_notes") or {}).get("bbox")
    _unlinked_balloons_4d = []
    for b_it in [it for it in items if it.cls == "balloon" and not it.in_ignored_view]:
        bx_u, by_u, bw_u, bh_u = [int(v) for v in b_it.bbox[:4]]
        bcx_u, bcy_u = bx_u + bw_u / 2.0, by_u + bh_u / 2.0
        if _notes_bx and len(_notes_bx) >= 4:
            if (_notes_bx[0] - 40) <= bcx_u <= (_notes_bx[0] + _notes_bx[2] + 30) and (_notes_bx[1] - 20) <= bcy_u <= (_notes_bx[1] + _notes_bx[3] + 20):
                continue
        if _inotes_bx and len(_inotes_bx) >= 4:
            if (_inotes_bx[0] - 60) <= bcx_u <= (_inotes_bx[0] + _inotes_bx[2] + 30) and (_inotes_bx[1] - 20) <= bcy_u <= (_inotes_bx[1] + _inotes_bx[3] + 20):
                continue
        has_near = any(
            o.cls not in ("balloon", "note", "datum_label", "title_block", "revision_table")
            and not o.in_ignored_view
            and not bool((o.parsed or {}).get("is_reference") or (o.parsed or {}).get("kind") == "REFERENCE")
            and max(0.0, max(o.bbox[0] - (bx_u + bw_u), bx_u - (o.bbox[0] + o.bbox[2]))) <= max(42.0, 0.85 * bw_u)
            and abs((o.bbox[1] + o.bbox[3] / 2.0) - bcy_u) <= max(16.0, 0.85 * bh_u)
            for o in items
        )
        if not has_near:
            _unlinked_balloons_4d.append(b_it)

    if _unlinked_balloons_4d and len(tokens) >= 15:
        try:
            from inspection.ingest import _run_rapidocr
            _h_g, _w_g = gray.shape[:2]
            _all_balloons_4d = [it for it in items if it.cls == "balloon" and not it.in_ignored_view]
            for b_it in _unlinked_balloons_4d[:16]:
                bx_u, by_u, bw_u, bh_u = [int(v) for v in b_it.bbox[:4]]
                b_num_str = str(b_it.balloon_number or "").strip()
                # Check horizontal (0° right/left), vertical side/below/above strips (±90°), and diagonal right/left strips (±45°)
                probe_specs = [
                    ([max(0, bx_u + bw_u - 4), max(0, by_u - 10), min(115, _w_g - max(0, bx_u + bw_u - 4)), min(44, _h_g - max(0, by_u - 10))], [0], "horiz"),
                    ([max(0, bx_u - 115), max(0, by_u - 10), min(115, bx_u), min(44, _h_g - max(0, by_u - 10))], [0], "horiz"),
                    ([max(0, bx_u - 6), max(0, by_u + bh_u - 2), min(bw_u + 12, _w_g - max(0, bx_u - 6)), min(95, _h_g - max(0, by_u + bh_u - 2))], [-90, 90], "vert_adj"),
                    ([max(0, bx_u - 6), max(0, by_u - 95), min(bw_u + 12, _w_g - max(0, bx_u - 6)), min(95, by_u)], [-90, 90], "vert_adj"),
                    ([max(0, bx_u - 58), max(0, by_u - 22), max(12, min(58, bx_u)), min(_h_g - max(0, by_u - 22), bh_u + 44)], [-90, 90], "vert"),
                    ([max(0, bx_u + bw_u - 4), max(0, by_u - 8), min(110, _w_g - max(0, bx_u + bw_u - 4)), min(66, _h_g - max(0, by_u - 8))], [45, -45], "diag"),
                    ([max(0, bx_u - 110), max(0, by_u - 8), min(110, bx_u), min(66, _h_g - max(0, by_u - 8))], [-45, 45], "diag"),
                ]
                found_4d = False
                for pbox, degs, pkind in probe_specs:
                    if found_4d:
                        break
                    if any(ob is not b_it and _bbox_contains_center(pbox, ob.bbox, pad=4.0) for ob in _all_balloons_4d):
                        continue
                    px, py, pw, ph = pbox
                    if pw < 14 or ph < 14:
                        continue
                    pcrop = gray[py : py + ph, px : px + pw]
                    if pcrop.size == 0 or int(np.sum(pcrop < 185)) < 12:
                        continue
                    for deg in degs:
                        if deg == 0:
                            rc = pcrop
                        elif deg == 90:
                            rc = cv2.rotate(pcrop, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        elif deg == -90:
                            rc = cv2.rotate(pcrop, cv2.ROTATE_90_CLOCKWISE)
                        else:
                            M_r = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), deg, 1.0)
                            cos_r, sin_r = abs(M_r[0, 0]), abs(M_r[0, 1])
                            nw_r, nh_r = int(ph * sin_r + pw * cos_r), int(ph * cos_r + pw * sin_r)
                            M_r[0, 2] += nw_r / 2.0 - pw / 2.0
                            M_r[1, 2] += nh_r / 2.0 - ph / 2.0
                            rc = cv2.warpAffine(pcrop, M_r, (nw_r, nh_r), flags=cv2.INTER_CUBIC, borderValue=255)
                        up_r = cv2.resize(rc, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                        pad_r = cv2.copyMakeBorder(up_r, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)
                        res_r = _run_rapidocr(cv2.cvtColor(pad_r, cv2.COLOR_GRAY2BGR), page=1) or []
                        for tr in res_r:
                            ttxt = str(tr.get("text") or "").strip()
                            tconf = float(tr.get("confidence") or 0.0)
                            if not ttxt or ttxt == b_num_str or _is_non_dimension_noise(ttxt):
                                continue
                            ttxt_n = re.sub(r"^([CR])[O0][.,]", r"\g<1>0.", ttxt, flags=re.I)
                            ttxt_n = re.sub(r"(?<=\d),(?=\d)", ".", ttxt_n)
                            # Reject truncated/artifact OCR fragments seen on non-vertical/leader crops
                            _tt_s = ttxt_n.strip()
                            if re.fullmatch(r"(?:\.\d+|\d+\.|[rc]\d+|\d+\s*MM)", _tt_s, re.I):
                                continue
                            if pkind != "vert_adj" and re.fullmatch(r"\d{2,}", _tt_s):
                                continue
                            # Allow bare 2-digit numbers ONLY on vertical probes directly above/below an unlinked balloon
                            # when OCR read it with high confidence (>= 0.90) — e.g. vertical 'Ø20' read as '20' under balloon 18
                            if re.fullmatch(r"\d{1,2}", ttxt_n.strip()):
                                if pkind == "vert_adj" and len(ttxt_n.strip()) == 2 and tconf >= 0.90:
                                    # Check for leading 'Ø' glyph circle inside rotated strip (RapidOCR often drops Ø
                                    # or includes its area inside the returned bbox for '20')
                                    tb_r = tr.get("bbox")
                                    if isinstance(tb_r, (list, tuple)) and len(tb_r) >= 4:
                                        tb_1x = [
                                            max(0, int(round((float(tb_r[0]) - 14.0) / 2.5))),
                                            max(0, int(round((float(tb_r[1]) - 14.0) / 2.5))),
                                            max(4, int(round(float(tb_r[2]) / 2.5))),
                                            max(4, int(round(float(tb_r[3]) / 2.5))),
                                        ]
                                        tb_1x_digits = [
                                            tb_1x[0] + int(round(0.42 * tb_1x[2])),
                                            tb_1x[1],
                                            max(4, int(round(0.58 * tb_1x[2]))),
                                            tb_1x[3],
                                        ]
                                        if (
                                            _detect_vector_diameter_symbol(rc, tb_1x)
                                            or _detect_vector_diameter_symbol(rc, tb_1x_digits)
                                            or _detect_vector_diameter_symbol(pad_r, [int(v) for v in tb_r[:4]])
                                        ):
                                            ttxt_n = f"Ø{ttxt_n.strip()}"
                                else:
                                    continue
                            elif pkind == "vert_adj" and re.fullmatch(r"0(\d{2})0", ttxt_n.strip()) and tconf < 0.75:
                                # Skip low-confidence ccw90 misread of 'Ø20' as '0200' when cw90 reads '20' cleanly
                                continue
                            pdim_r = _parse_dimension_with_hole_depth(ttxt_n, default_unit=default_unit, general_tolerance=gen_tol)
                            if pdim_r is None or pdim_r.get("nominal") is None:
                                continue
                            if pdim_r.get("is_reference") or pdim_r.get("kind") == "REFERENCE":
                                continue
                            if any(_bbox_contains_center(ob.bbox, pbox, pad=8.0) or _bbox_iou_xywh(ob.bbox, pbox) > 0.15 for ob in _all_balloons_4d):
                                continue
                            if any(_bbox_iou_xywh(pbox, cb) > 0.40 for cb in claimed_bboxes):
                                continue
                            # Map tight OCR box back to original sheet coords for vert_adj strips so adjacent dimensions aren't swallowed
                            emit_box = list(pbox)
                            tb_r = tr.get("bbox")
                            if pkind == "vert_adj" and deg in (90, -90) and isinstance(tb_r, (list, tuple)) and len(tb_r) >= 4:
                                rx0 = (float(tb_r[0]) - 14.0) / 2.5
                                ry0 = (float(tb_r[1]) - 14.0) / 2.5
                                rw0 = float(tb_r[2]) / 2.5
                                rh0 = float(tb_r[3]) / 2.5
                                if deg == 90:
                                    ox0 = px + (pw - (ry0 + rh0))
                                    oy0 = py + rx0
                                    ow0, oh0 = rh0, rw0
                                else:
                                    ox0 = px + ry0
                                    oy0 = py + (ph - (rx0 + rw0))
                                    ow0, oh0 = rh0, rw0
                                ox0 = max(px, min(px + pw - 8, ox0 - 4))
                                oy0 = max(py, min(py + ph - 8, oy0 - 12))
                                ox1 = min(px + pw, ox0 + ow0 + 8)
                                oy1 = min(py + ph, oy0 + oh0 + 24)
                                emit_box = [int(round(ox0)), int(round(oy0)), max(12, int(round(ox1 - ox0))), max(12, int(round(oy1 - oy0)))]
                            # Never hallucinate rotated text overlapping an already-detected dimension/GD&T box
                            if any(
                                o.cls not in ("balloon", "note", "datum_label", "title_block", "revision_table")
                                and not o.in_ignored_view
                                and (_bbox_iou_xywh(emit_box, o.bbox) > 0.06 or _bbox_contains_center(o.bbox, emit_box, pad=4.0))
                                for o in items
                            ):
                                continue
                            _enrich_and_append(
                                cls=_map_dimension_type_to_class(pdim_r),
                                bbox=emit_box,
                                text=ttxt_n,
                                conf=max(0.72, tconf),
                                source="ocr_rot_rescue",
                                parsed=pdim_r,
                            )
                            claimed_bboxes.append(emit_box)
                            found_4d = True
                            break
                        if found_4d:
                            break
        except Exception:
            pass

    # Generic safeguard: a view carrying >= 2 real parsed dimension/GD&T/finish callouts is never ignored as "undimensioned oblique"
    # (For "exploded" views, exclude bare single-digit integers 1..9 without decimal/tolerance/symbol so BOM item circles don't trigger un-ignore.)
    view_callout_counts: dict[Any, int] = {}
    view_strong_callout_counts: dict[Any, int] = {}
    for it in items:
        if it.view_id is None:
            continue
        if it.cls in ("balloon", "note", "datum_label", "title_block", "revision_table"):
            continue
        if not it.parsed:
            continue
        if it.cls in ("gdt_frame", "surface_finish") or it.parsed.get("nominal") is not None:
            view_callout_counts[it.view_id] = view_callout_counts.get(it.view_id, 0) + 1
            is_bare_single = bool(re.fullmatch(r"[1-9]", str(it.text or "").strip()))
            if not is_bare_single:
                view_strong_callout_counts[it.view_id] = view_strong_callout_counts.get(it.view_id, 0) + 1

    unignored_view_labels: dict[Any, str] = {}
    scale_ignored_vids: set[Any] = set()
    for v in layout.get("views") or []:
        vid = v.get("id")
        reason_l = str(v.get("ignore_reason") or "").lower()
        administrative_ignore = reason_l.startswith("administrative")
        if v.get("ignore_for_inspection") and "scale label" in reason_l:
            scale_ignored_vids.add(vid)
        is_exploded_lbl = "exploded" in str(v.get("label") or "").lower()
        req_count = view_strong_callout_counts.get(vid, 0) if is_exploded_lbl else view_callout_counts.get(vid, 0)
        if (
            v.get("ignore_for_inspection")
            and not administrative_ignore
            and req_count >= 2
        ):
            v["ignore_for_inspection"] = False
            lbl_l = str(v.get("label") or "").lower()
            if v.get("view_type") == "isometric" and ("auto-detected" in lbl_l or "oblique" in reason_l or not reason_l or is_exploded_lbl):
                v["view_type"] = "view"
                v["label"] = f"View {vid}"
            v["ignore_reason"] = None
            unignored_view_labels[vid] = str(v.get("label") or f"View {vid}")

    if unignored_view_labels or scale_ignored_vids:
        for it in items:
            if it.view_id in unignored_view_labels:
                it.in_ignored_view = False
                it.view_label = unignored_view_labels[it.view_id]
            elif it.cls == "balloon" and it.view_id in scale_ignored_vids:
                # Never hide a confirmed printed balloon just because it sat near an administrative SCALE label
                it.in_ignored_view = False
                it.view_id = None
                it.view_label = None

    # Prune pseudo-views that wrap only standalone balloon(s) + leader line with zero inspectable callouts
    raw_views = list(layout.get("views") or [])
    if len(raw_views) > 1:
        insp_classes = ("linear_dim", "diameter_dim", "radius_dim", "angle_dim", "chamfer_dim", "gdt_frame", "surface_finish")
        pseudo_vids: set[Any] = set()
        for v in raw_views:
            vid = v.get("id")
            vtype = str(v.get("view_type") or "view").lower()
            vlbl = str(v.get("label") or "")
            if vtype in ("section", "detail") or not re.match(r"^(?:View\s+\d+|Front|Top|Side|Bottom|End|Plan)\b", vlbl, re.I):
                continue
            vb = v.get("bbox")
            if not vb or len(vb) < 4:
                continue
            vw, vh = max(1.0, float(vb[2])), max(1.0, float(vb[3]))
            has_insp_inside = any(
                (it.view_id == vid or _bbox_contains_center(vb, it.bbox, pad=4.0))
                and it.cls in insp_classes
                for it in items
            )
            if has_insp_inside:
                continue
            balloons_inside = [
                it for it in items
                if it.cls == "balloon" and _bbox_contains_center(vb, it.bbox, pad=6.0)
            ]
            if balloons_inside:
                b_area = sum(float(b.bbox[2] * b.bbox[3]) for b in balloons_inside)
                max_bh = max(float(b.bbox[3]) for b in balloons_inside)
                if b_area >= 0.22 * (vw * vh) or max_bh >= 0.50 * vh:
                    pseudo_vids.add(vid)
        if pseudo_vids and len(pseudo_vids) < len(raw_views):
            kept_views = [v for v in raw_views if v.get("id") not in pseudo_vids]
            layout["views"] = kept_views
            views = kept_views
            for it in items:
                if it.view_id in pseudo_vids:
                    n_vid, n_vlbl, n_iso = _assign_view(it.bbox, views)
                    it.view_id = n_vid
                    it.view_label = n_vlbl
                    it.in_ignored_view = n_iso

    active_pre: list[dict[str, Any]] = []
    ignored_pre: list[dict[str, Any]] = []
    for it in items:
        d = it.to_dict()
        if it.in_ignored_view and not include_ignored_views:
            ignored_pre.append(d)
        else:
            active_pre.append(d)

    completeness = compute_completeness_summary(
        active_pre,
        tokens,
        layout,
        claimed_bboxes=claimed_bboxes,
        ignored_items=ignored_pre,
        gray_shape=gray.shape[:2],
        gray=gray,
        embedded_images=embedded_images,
    )

    # ------------------------------------------------------------------
    # Pass 5: Unclaimed digit-bearing BODY tokens -> "possible missed callout" candidates
    # ------------------------------------------------------------------
    body_tokens = _collect_body_digit_tokens(tokens, layout, gray.shape[:2])
    unclaimed_body: list[dict[str, Any]] = []
    for bt in body_tokens:
        tb = bt["bbox"]
        if any(_bbox_contains_center(cb, tb, pad=4.0) or _bbox_iou_xywh(cb, tb) > 0.25 for cb in claimed_bboxes):
            continue
        if any(
            _bbox_contains_center(dc["bbox"], tb, pad=4.0) or _bbox_iou_xywh(dc["bbox"], tb) > 0.25
            for dc in dual_raw_candidates
        ):
            continue
        unclaimed_body.append(bt)

    # Merge touching horizontal unclaimed body fragments on the same row
    unclaimed_body.sort(key=lambda t: (t["bbox"][1], t["bbox"][0]))
    merged_unclaimed: list[dict[str, Any]] = []
    for bt in unclaimed_body:
        tb = bt["bbox"]
        cy = tb[1] + tb[3] / 2.0
        merged = False
        if merged_unclaimed:
            prev = merged_unclaimed[-1]
            pb = prev["bbox"]
            pcy = pb[1] + pb[3] / 2.0
            hgap = tb[0] - (pb[0] + pb[2])
            if abs(cy - pcy) <= max(10.0, 0.55 * min(tb[3], pb[3])) and -4.0 <= hgap <= max(14.0, 0.8 * min(tb[3], pb[3])):
                nx0 = min(pb[0], tb[0])
                ny0 = min(pb[1], tb[1])
                nx1 = max(pb[0] + pb[2], tb[0] + tb[2])
                ny1 = max(pb[1] + pb[3], tb[1] + tb[3])
                prev["bbox"] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
                prev["text"] = f"{prev['text']} {bt['text']}".strip()
                prev["confidence"] = min(float(prev.get("confidence", 0.7)), float(bt.get("confidence", 0.7)))
                merged = True
        if not merged:
            merged_unclaimed.append(dict(bt))

    if completeness["possibly_incomplete"]:
        for ub in merged_unclaimed:
            u_txt = str(ub.get("text", "")).strip()
            u_box = [int(v) for v in ub["bbox"][:4]]
            if any(_bbox_contains_center(cb, u_box, pad=4.0) or _bbox_iou_xywh(cb, u_box) > 0.25 for cb in claimed_bboxes):
                continue
            u_conf = min(0.55, float(ub.get("confidence", 0.7)))
            u_src = "rule_pdf" if ub.get("source") == "pymupdf" else "rule_ocr"
            _enrich_and_append(
                cls="linear_dim",
                bbox=u_box,
                text=u_txt,
                conf=u_conf,
                source=u_src,
                parsed={
                    "raw_text": u_txt,
                    "nominal": None,
                    "unit": default_unit,
                    "note": "possible missed callout",
                    "needs_review": True,
                },
            )

    # P1 Hint-and-Snap view sweep when completeness check flags missing callouts or high unclaimed raster ratio
    high_unclaimed_raster = (
        not any(t.get("source") == "pymupdf" for t in tokens)
        and int(completeness.get("body_unclaimed", 0) or 0) >= 5
        and float(completeness.get("body_unclaimed_ratio", 0.0) or 0.0) >= 0.25
    )
    if completeness["possibly_incomplete"] or high_unclaimed_raster:
        try:
            from app.gemini_client import vision_enabled
            from inspection.ai_assist import hint_and_snap_view_sweep
            from inspection.ingest import _run_rapidocr

            if vision_enabled() and views:
                def _snap_ocr_fn(patch_gray: np.ndarray) -> list[dict[str, Any]]:
                    bgr = cv2.cvtColor(patch_gray, cv2.COLOR_GRAY2BGR)
                    return _run_rapidocr(bgr, page=1, use_crop_cache=False)

                for vw in views:
                    if vw.get("ignore_for_inspection") or not vw.get("bbox"):
                        continue
                    v_items = [it.to_dict() for it in items if it.view_id == vw.get("id")]
                    snapped = hint_and_snap_view_sweep(
                        gray,
                        vw["bbox"],
                        v_items,
                        ocr_patch_fn=_snap_ocr_fn,
                        project_id=project_id,
                        budget=budget,
                    )
                    for sc in snapped:
                        sb = sc["snapped_bbox"]
                        if any(_bbox_contains_center(eb, sb, pad=6.0) for eb in excluded_for_chars):
                            continue
                        def _is_claimed_or_covered(cb_box: Sequence[float], sb_box: Sequence[float]) -> bool:
                            if _bbox_iou_xywh(cb_box, sb_box) > 0.30:
                                return True
                            if _bbox_contains_center(sb_box, cb_box, pad=4.0) or _bbox_contains_center(cb_box, sb_box, pad=4.0):
                                return True
                            ix0 = max(float(cb_box[0]), float(sb_box[0]))
                            iy0 = max(float(cb_box[1]), float(sb_box[1]))
                            ix1 = min(float(cb_box[0]) + float(cb_box[2]), float(sb_box[0]) + float(sb_box[2]))
                            iy1 = min(float(cb_box[1]) + float(cb_box[3]), float(sb_box[1]) + float(sb_box[3]))
                            if ix1 > ix0 and iy1 > iy0:
                                inter = (ix1 - ix0) * (iy1 - iy0)
                                min_area = max(1.0, min(float(cb_box[2]) * float(cb_box[3]), float(sb_box[2]) * float(sb_box[3])))
                                if inter / min_area > 0.45:
                                    return True
                            return False
                        if any(_is_claimed_or_covered(cb, sb) for cb in claimed_bboxes):
                            continue
                        stxt = sc.get("ocr_snapped_text") or sc.get("hint_text") or ""
                        if not stxt:
                            continue
                        if re.match(r"^\s*OVER\s+", stxt, re.I) or re.search(r"\bGAGE\s*BALLS?\b", stxt, re.I):
                            continue
                        # Skip if stxt duplicates an existing item's nominal/alt_value nearby (e.g. dual-unit [inch] or re-snapped mm)
                        p_snap_pre = _parse_dimension_with_hole_depth(stxt, default_unit=default_unit, general_tolerance=gen_tol)
                        if p_snap_pre and p_snap_pre.get("nominal") is not None:
                            s_nom = float(p_snap_pre["nominal"])
                            scx = float(sb[0]) + float(sb[2]) / 2.0
                            scy = float(sb[1]) + float(sb[3]) / 2.0
                            dup_nom_nearby = False
                            for ex_it in items:
                                if ex_it.cls in ("balloon", "note", "datum_label", "gdt_frame", "surface_finish"):
                                    continue
                                ex_cx = float(ex_it.bbox[0]) + float(ex_it.bbox[2]) / 2.0
                                ex_cy = float(ex_it.bbox[1]) + float(ex_it.bbox[3]) / 2.0
                                if abs(ex_cx - scx) <= 140.0 and abs(ex_cy - scy) <= 90.0:
                                    ex_nom = (ex_it.parsed or {}).get("nominal")
                                    ex_alt = ex_it.alt_value
                                    if (ex_nom is not None and abs(float(ex_nom) - s_nom) <= 0.05) or (
                                        ex_alt is not None and abs(float(ex_alt) - s_nom) <= 0.05
                                    ):
                                        dup_nom_nearby = True
                                        break
                            if dup_nom_nearby:
                                continue
                        sf_snap = _SURFACE_FINISH_RE.search(stxt)
                        m_root_snap = re.fullmatch(r"(?:Rmax|Rsm|Ra|Rz|Rt|Rq|RMS|AA)?\s*(\d+(?:[.,]\d+)?)\s*(?:µm|um|µin|uin)?\s*[√✓]", stxt, re.I)
                        if sf_snap or m_root_snap:
                            parsed_sf_s = extract_surface_finish_info(sf_snap.group(0) if sf_snap else stxt)
                            parsed_sf_s["raw_text"] = stxt
                            _enrich_and_append(
                                cls="surface_finish",
                                bbox=sb,
                                text=stxt,
                                conf=float(sc.get("confidence", 0.75)),
                                source="vlm_hint_snap",
                                parsed=parsed_sf_s,
                            )
                        else:
                            p_snap = _parse_dimension_with_hole_depth(stxt, default_unit=default_unit, general_tolerance=gen_tol)
                            s_cls = _map_dimension_type_to_class(p_snap) if p_snap else "linear_dim"
                            _enrich_and_append(
                                cls=s_cls,
                                bbox=sb,
                                text=stxt,
                                conf=float(sc.get("confidence", 0.7)),
                                source="vlm_hint_snap",
                                parsed=p_snap or {"raw_text": stxt, "nominal": None, "unit": default_unit, "needs_review": True},
                            )
                        items[-1].source = "vlm_hint_snap"
                        if hasattr(items[-1], "parsed") and isinstance(items[-1].parsed, dict):
                            items[-1].parsed["ai_provenance"] = sc.get("provenance")
        except Exception as exc:
            logger.debug("Hint-and-snap view sweep skipped: %s", exc)

    # Enforce single-unit output (only 'mm' or only 'in' based on user preferred_unit or explicit title-block unit)
    _CONVERTIBLE_CLS = {"linear_dim", "diameter_dim", "radius_dim", "chamfer_dim", "gdt_frame"}
    _unit_scale = {"mm": 1.0, "cm": 10.0, "in": 25.4}
    _round_dp = 3 if target_unit == "mm" else 4
    for it in (items if _enforce_single_unit else ()):
        if it.cls not in _CONVERTIBLE_CLS:
            continue
        p = it.parsed
        if not isinstance(p, dict):
            continue
        cur_u = str(p.get("unit") or default_unit).strip().lower()
        if cur_u not in _unit_scale or cur_u == target_unit:
            continue
        # Leave explicit thread designations, hardness, and Morse tapers in their native standard unit
        if str(p.get("type") or "").lower() == "thread" or str(p.get("sub_type") or "").lower() in ("hardness", "morse_taper"):
            continue
        factor = _unit_scale[cur_u] / _unit_scale[target_unit]
        if p.get("alt_value") is None:
            orig_val = p.get("value") if it.cls == "gdt_frame" else p.get("nominal")
            if orig_val is not None:
                p["alt_value"] = round(float(orig_val), 4)
                p["alt_unit"] = cur_u
                it.alt_value = p["alt_value"]
                it.alt_unit = cur_u
        for num_k in ("nominal", "tol_plus", "tol_minus", "min", "max", "depth", "value"):
            if p.get(num_k) is not None:
                try:
                    p[num_k] = round(float(p[num_k]) * factor, _round_dp)
                except (TypeError, ValueError):
                    pass
        p["unit"] = target_unit
        if it.validation_flags:
            it.validation_flags = [f for f in it.validation_flags if f != "unit_mismatch_with_drawing"]

    active_items: list[dict[str, Any]] = []
    ignored_items: list[dict[str, Any]] = []
    for it in items:
        d = it.to_dict()
        if it.in_ignored_view and not include_ignored_views:
            ignored_items.append(d)
        else:
            active_items.append(d)

    counts: dict[str, int] = {cls: 0 for cls in DETECTION_CLASSES}
    for d in active_items:
        if d["cls"] in counts:
            counts[d["cls"]] += 1

    if completeness["possibly_incomplete"]:
        logger.warning("Completeness signal: %s", completeness["reason"])
    else:
        logger.info("Completeness signal: %s", completeness["reason"])

    return {
        "items": active_items,
        "ignored_items": ignored_items,
        "revision_markers": revision_markers,
        "yolo_status": yolo_status,
        "counts_by_class": counts,
        "completeness": completeness,
        "preferred_unit": target_unit,
    }


__all__ = [
    "DETECTION_CLASSES",
    "YOLO_TAXONOMY_ALIASES",
    "DetectedItem",
    "compute_completeness_summary",
    "normalize_yolo_class",
    "discover_yolo_weights",
    "run_yolo_detection",
    "detect_items",
]
