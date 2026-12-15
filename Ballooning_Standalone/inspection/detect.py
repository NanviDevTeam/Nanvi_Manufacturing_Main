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
from app.drawing_data_policy import DRAWING_DATA_LOCAL_ONLY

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

_GDT_LEAD_CHARS = set("⊕⌖⌒⌓⏥▱⊥∠∥◎⌯↗⌰○⌭⎯")
_CJK_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_SURFACE_FINISH_RE = re.compile(
    r"(?:^|\b)(?:"
    r"(?:R[aztqαΑ]|Sa|Sq)\s*[=:]?\s*\d+(?:\s*[.,]\s*\d+)?(?:\s*(?:µm|um|μm|µin|uin))?"
    r"|\bN(?:1[0-2]|[1-9])\b"
    r"|[▽√]\s*\d+(?:[.,]\d+)?"
    r"|\b(?:0\.4|0\.8|1\.6|3\.2|6\.3|12\.5|25)\s*(?:µm|um|μm|µin|uin)\b"
    r")",
    re.IGNORECASE,
)
_ENCLOSED_BALLOON_MAP: dict[str, int] = {
    **{chr(0x2460 + i): i + 1 for i in range(20)},  # ① .. ⑳
    **{chr(0x3251 + i): 21 + i for i in range(15)},  # ㉑ .. ㉟
}
_BALLOON_INT_RE = re.compile(r"^#?([1-9][0-9]{0,2})(?:-([1-9][0-9]?))?$")
_REVISION_MARKER_RE = re.compile(r"^B\s*([1-9][0-9]{0,2})$", re.IGNORECASE)
_ZONE_DELTA_NOISE_RE = re.compile(r"^[A-HJ-NP-Z][1-9](?:[A-Z]{1,3})?$")
_DATUM_HYPHEN_RE = re.compile(r"^\s*[-|\[(\{]\s*([A-HJ-NP-Z])\s*[-|\])\}]\s*$")
_DATUM_SINGLE_LETTER_RE = re.compile(r"^\s*([A-HJ-NP-Z])\s*$")
_BORDER_ZONE_MARKER_RE = re.compile(r"^(?:[0-9]|1[0-2]|[A-HJ-NP-Z])$")
_EXPLICIT_DEPTH_TOKEN_RE = re.compile(r"(?:[↓↧]|\bDEPTH\b|\bDEEP\b|\bDP\.?\b)", re.I)
_HOLE_CALLOUT_PREFIX_RE = re.compile(r"^(?:\d+\s*[xX×]\s*)?(?:Ø|⌀|ø|∅|DIA\.?|M\d+)", re.I)
_HOLE_DEPTH_SPLIT_RE = re.compile(
    r"^(?P<main>.+?)\s*(?:[/,;x×]|(?<=[°\dA-Za-z)\]\"])\s+|\s+-\s+)\s*"
    r"(?P<depth>(?:[↓↧]\s*\.?\d+(?:[.,]\d+)?|\b(?:DEPTH|DP\.?)\s*[:=]?\s*\.?\d+(?:[.,]\d+)?|\d*(?:[.,]\d+)?\s*\b(?:DEEP|DP\.?|DEPTH)\b)(?:[^A-Za-z\n]{0,20})?)$",
    re.I,
)
_NON_DIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:SCALE|SHEET|REV|REVISION|DWG|DRAWING|PAGE|DATE|ISO|ASME|DIN|ANSI|ASTM)\b", re.I),
    re.compile(r"^(?:SECTION|DETAIL|VIEW|PROJECTION|THIRD|FIRST|ANGLE)\b", re.I),
    re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$"),  # dates like 05/07/15
    re.compile(r"^\d+\s*:\s*\d+$"),  # pure scale 1:2, 2:1 (no units/tolerance/symbol)
    re.compile(r"^[A-Z]{2,}\d*[-_]\d+$"),  # drawing codes
    re.compile(r"^(?:WEIGHT|MASS|MAT(?:ERIAL)?|FINISH|COATING|TOLERANCE)\b", re.I),
)
_JAPANESE_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_EXPLICIT_DIMENSION_EVIDENCE_RE = re.compile(
    r"(?:[Ø⌀ø∅Φφ±°]|\b(?:MM|CM|IN|INCH(?:ES)?|THRU|THROUGH|DEEP|DEPTH|TYP)\b"
    r"|\b[MR]\s*\d+(?:[.,]\d+)?|\d+\s*[xX×]|\d+[.,]\d+)",
    re.I,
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
    if use_remote and not DRAWING_DATA_LOCAL_ONLY:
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
    elif use_remote:
        status["message"] = "Remote YOLO disabled by the local-only drawing data policy."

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
    cnts_b, _ = cv2.findContours(binary_ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = list(cnts_a) + list(cnts_b)

    min_r = max(7.0, min_dim * 0.0055)
    max_r = max(36.0, min_dim * 0.045)
    min_box = max(12.0, min_dim * 0.009)
    max_box = max(75.0, min_dim * 0.065)

    circles: list[dict[str, Any]] = []
    boxes: list[dict[str, Any]] = []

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

        # Balloon candidate: round closed ring (never match 4-corner square datum boxes like [B])
        rect_extent = area / float(max(bw * bh, 1))
        is_square_poly = len(approx) == 4 and rect_extent >= 0.72 and 0.72 <= (bw / max(1, bh)) <= 1.38
        if not is_square_poly and 0.68 <= (bw / max(1, bh)) <= 1.45 and circularity >= 0.66:
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if min_r <= r <= max_r and (area / (math.pi * r * r)) >= 0.70:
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

    # Deduplicate nested circles (concentric outer/inner ink borders of the same ring)
    circles.sort(key=lambda c: -c["r"])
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
    _, binary_ink = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
    cnts_a, _ = cv2.findContours(binary_adap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts_b, _ = cv2.findContours(binary_ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Morphological H+V grid to isolate rectangular FCF frames even when a pill or leader touches their exterior
    h_fcf_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(36, int(min_dim * 0.022)), 1))
    v_fcf_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(14, int(min_dim * 0.008))))
    fcf_grid = cv2.bitwise_or(
        cv2.morphologyEx(binary_ink, cv2.MORPH_OPEN, h_fcf_k),
        cv2.morphologyEx(binary_ink, cv2.MORPH_OPEN, v_fcf_k),
    )
    cnts_fcf_grid, _ = cv2.findContours(fcf_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_pill_h = max(12.0, min_dim * 0.0055)
    max_pill_h = max(90.0, min_dim * 0.065)
    min_fcf_w = max(55.0, min_dim * 0.032)
    min_fcf_h = max(18.0, min_dim * 0.010)
    max_fcf_h = max(95.0, min_dim * 0.055)

    pills: list[dict[str, Any]] = []
    fcf_raw: list[list[int]] = []

    for c in list(cnts_fcf_grid):
        x, y, bw, bh = cv2.boundingRect(c)
        if not (bw >= min_fcf_w and min_fcf_h <= bh <= max_fcf_h and 1.85 <= (bw / float(max(1, bh))) <= 14.0):
            continue
        if any(_bbox_contains_center(ex, [x, y, bw, bh]) for ex in excluded_for_shapes):
            continue
        pad_y = max(2, int(round(0.08 * bh)))
        inner_fcf = gray[y + pad_y : y + bh - pad_y, x : x + bw]
        top_rail = float(np.mean(gray[max(0, y) : min(h, y + 4), x : x + bw] < 210)) if bh >= 8 else 0.0
        bot_rail = float(np.mean(gray[max(0, y + bh - 4) : min(h, y + bh), x : x + bw] < 210)) if bh >= 8 else 0.0
        if inner_fcf.size > 0 and inner_fcf.shape[0] >= 6 and top_rail >= 0.58 and bot_rail >= 0.58:
            ink_col = np.mean(inner_fcf < 208, axis=0)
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
        area = cv2.contourArea(c)
        if area < 120:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bh <= 0 or bw <= 0:
            continue
        aspect = bw / float(bh)
        extent = area / float(bw * bh)
        peri = cv2.arcLength(c, True)
        if peri <= 0:
            continue
        circ = 4.0 * math.pi * area / (peri * peri)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)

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
        if 1.15 <= aspect <= 5.2 and min_pill_h <= bh <= max_pill_h and extent >= 0.60 and 0.38 <= circ <= 0.89:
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
        top_rail = gray[py_p : min(h, py_p + band_h), mx0:mx1]
        bot_rail = gray[max(0, py_p + ph_p - band_h) : min(h, py_p + ph_p), mx0:mx1]
        if top_rail.size == 0 or bot_rail.size == 0:
            return False
        tc = float(np.mean(np.min(top_rail, axis=0) < 195))
        bc = float(np.mean(np.min(bot_rail, axis=0) < 195))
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

        c_sz = max(2, int(round(0.11 * ph_p)))
        corners = [
            gray[py_p : min(h, py_p + c_sz), px_p : min(w, px_p + c_sz)],
            gray[py_p : min(h, py_p + c_sz), max(0, px_p + pw_p - c_sz) : min(w, px_p + pw_p)],
            gray[max(0, py_p + ph_p - c_sz) : min(h, py_p + ph_p), px_p : min(w, px_p + c_sz)],
            gray[max(0, py_p + ph_p - c_sz) : min(h, py_p + ph_p), max(0, px_p + pw_p - c_sz) : min(w, px_p + pw_p)],
        ]
        white_corners = sum(1 for cp in corners if cp.size > 0 and float(np.mean(cp < 170)) <= 0.15)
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

    def _is_pill_or_obround_contour(bx: int, by: int, bw: int, bh: int) -> bool:
        """Return True if candidate box is a filled, filled_endcaps, or obround pill capsule rather than a sharp FCF."""
        fb_cand = [bx, by, bw, bh]
        for up in uniq_pills:
            up_style = str(up.get("style") or "hollow")
            if up_style in ("filled_endcaps", "filled"):
                if (
                    _bbox_iou_xywh(fb_cand, up["bbox"]) > 0.25
                    or _bbox_contains_center(up["bbox"], fb_cand, pad=2.0)
                    or _bbox_contains_center(fb_cand, up["bbox"], pad=2.0)
                ):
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

        # Classify geometric symbol inside compartment C0 (clamp width to ~square FCF symbol cell <= 1.25*bh)
        c0_x1 = min(dividers[0] - 2, max(12, int(round(1.25 * bh))))
        c0_roi = gray[by + 3 : by + bh - 3, bx + 3 : bx + max(6, c0_x1)]
        sym_hint = "?"
        if c0_roi.size > 0 and c0_roi.shape[0] >= 8 and c0_roi.shape[1] >= 8:
            dark = c0_roi < 208
            if int(np.sum(dark)) < 6:
                dark = cv2.adaptiveThreshold(c0_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5) > 0
            ch, cw = dark.shape
            top_row_max = float(np.max(np.mean(dark[: max(2, int(0.32 * ch)), :], axis=1)))
            bot_row_max = float(np.max(np.mean(dark[int(0.68 * ch) :, :], axis=1)))
            mid_col_band = dark[:, max(0, cw // 2 - 6) : min(cw, cw // 2 + 7)]
            mid_col_density = float(np.max(np.mean(mid_col_band, axis=0))) if mid_col_band.size > 0 else 0.0
            mid_row_density = float(np.mean(dark[int(0.28 * ch) : int(0.72 * ch), :]))
            center_dot = float(np.mean(dark[int(0.36 * ch) : int(0.64 * ch), int(0.36 * cw) : int(0.64 * cw)]))
            # Check diagonal parallel strokes ('//') via connected components or oblique edges inside C0
            n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8) * 255)
            tall_ccs = [
                stats_cc[k] for k in range(1, n_cc)
                if stats_cc[k, cv2.CC_STAT_HEIGHT] >= int(0.42 * ch)
                and stats_cc[k, cv2.CC_STAT_WIDTH] >= 2
                and stats_cc[k, cv2.CC_STAT_AREA] >= 6
            ]
            # Check closed circular/cylindricity contour in C0:
            # - /○/ (cylindricity '⌭': circle + 2 diagonal parallel lines) produces 2 or 3 enclosed child holes
            # - ○ (circularity) produces 1 circular enclosed child hole
            c0_circ_sym = "?"
            cnts_c0, hier_c0 = cv2.findContours((dark.astype(np.uint8)) * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier_c0 is not None:
                for ci_0, cc_0 in enumerate(cnts_c0):
                    if int(hier_c0[0][ci_0][3]) != -1:
                        continue
                    rx0, ry0, rw0, rh0 = cv2.boundingRect(cc_0)
                    if rw0 < max(8, int(0.32 * cw)) or rh0 < max(8, int(0.36 * ch)):
                        continue
                    if not (0.58 <= (rw0 / float(max(1, rh0))) <= 1.48):
                        continue
                    holes_0: list[tuple[float, float]] = []
                    ch_idx = int(hier_c0[0][ci_0][2])
                    while ch_idx != -1:
                        ha = float(cv2.contourArea(cnts_c0[ch_idx]))
                        if ha >= 4.0:
                            hp = cv2.arcLength(cnts_c0[ch_idx], True)
                            hc = (4.0 * math.pi * ha / (hp * hp)) if hp > 0 else 0.0
                            holes_0.append((ha, hc))
                        ch_idx = int(hier_c0[0][ch_idx][0])
                    if len(holes_0) >= 3:
                        c0_circ_sym = "⌭"
                        break
                    if len(holes_0) == 1 and holes_0[0][1] >= 0.55 and holes_0[0][0] >= 0.12 * (rw0 * rh0):
                        per_o = cv2.arcLength(cc_0, True)
                        circ_o = (4.0 * math.pi * float(cv2.contourArea(cc_0)) / (per_o * per_o)) if per_o > 0 else 0.0
                        if circ_o >= 0.52:
                            c0_circ_sym = "○"
                            break

            if bot_row_max >= 0.30 and mid_col_density >= 0.34 and top_row_max < 0.24:
                sym_hint = "⊥"
            elif top_row_max >= 0.32 and bot_row_max >= 0.32 and mid_col_density < 0.45:
                sym_hint = "▱"
            else:
                # Handle compact vertically centered '▱' flatness parallelograms (e.g. 7pt glyph inside 20pt cell)
                ink_rows = np.where(np.any(dark, axis=1))[0]
                if len(ink_rows) >= 5:
                    iy0, iy1 = int(ink_rows[0]), int(ink_rows[-1]) + 1
                    sub_d = dark[iy0:iy1, :]
                    sh_i = max(1, sub_d.shape[0])
                    sub_top = float(np.max(np.mean(sub_d[: max(1, sh_i // 3), :], axis=1)))
                    sub_bot = float(np.max(np.mean(sub_d[-max(1, sh_i // 3) :, :], axis=1)))
                    if sub_top >= 0.32 and sub_bot >= 0.32 and mid_col_density < 0.38:
                        sym_hint = "▱"
            if sym_hint == "?" and c0_circ_sym != "?":
                sym_hint = c0_circ_sym
            elif sym_hint == "?" and len(tall_ccs) >= 2 and bot_row_max < 0.30 and mid_col_density < 0.48:
                sym_hint = "//"
            elif sym_hint == "?" and mid_row_density >= 0.10 and bot_row_max < 0.28 and top_row_max < 0.28 and mid_col_density < 0.48:
                # Check oblique strokes via HoughLinesP on C0
                edges_c0 = (dark.astype(np.uint8)) * 255
                hough_c0 = cv2.HoughLinesP(edges_c0, 1, np.pi / 180.0, threshold=max(6, ch // 4), minLineLength=max(6, ch // 3), maxLineGap=4)
                if hough_c0 is not None:
                    diag_cnt = sum(
                        1 for ln in hough_c0.reshape(-1, 4)
                        if abs(ln[2] - ln[0]) >= 2 and abs(ln[3] - ln[1]) >= max(4, ch // 3)
                    )
                    if diag_cnt >= 2:
                        sym_hint = "//"
                if sym_hint == "?":
                    sym_hint = "//"
            if sym_hint == "?" and center_dot >= 0.16 and 0.12 <= mid_row_density <= 0.48:
                sym_hint = "◎"

        uniq_fcfs.append({
            "bbox": [bx, by, bw, bh],
            "dividers": dividers,
            "symbol_hint": sym_hint,
        })

    return uniq_pills, uniq_fcfs


_ROUGHNESS_PROCESS_WORDS: frozenset[str] = frozenset(
    {
        "GRINDED",
        "GROUND",
        "LAPPED",
        "HONED",
        "POLISHED",
        "REAMED",
        "TURNED",
        "MILLED",
        "SUPERFINISHED",
        "BUFFED",
        "BROACHED",
    }
)


def _detect_roughness_triangles(
    gray: np.ndarray,
    excluded_boxes: Sequence[Sequence[float]],
    sheet_border: Optional[Sequence[int]],
    views: Sequence[dict[str, Any]],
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
        if _is_in_sheet_border_zone(tri_bb, "1", gray.shape[:2], sheet_border, views):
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


_STANDARD_RA_VALUES = frozenset(
    {"0.025", "0.05", "0.1", "0.2", "0.4", "0.8", "1.0", "1.6", "3.2", "6.3", "12.5", "25", "50"}
)


def _detect_open_roughness_checkmark(
    gray: Optional[np.ndarray],
    bbox: Sequence[float],
) -> bool:
    """Detect an open V-checkmark roughness symbol directly below/overlapping a standard Ra number."""
    if gray is None or len(bbox) < 4:
        return False
    H, W = gray.shape[:2]
    bx, by, bw, bh = [int(round(v)) for v in bbox[:4]]
    x0 = max(0, bx - 6)
    x1 = min(W, bx + bw + 32)
    y0 = max(0, by + int(0.55 * bh))
    y1 = min(H, by + bh + max(42, int(0.75 * bh)))
    if x1 - x0 < 18 or y1 - y0 < 18:
        return False
    sub = gray[y0:y1, x0:x1]
    _, inv = cv2.threshold(sub, 195, 255, cv2.THRESH_BINARY_INV)
    # Require strokes descending well below text bottom (at least +14px past by+bh)
    below_y0 = max(0, (by + bh + 2) - y0)
    if below_y0 >= inv.shape[0] - 8:
        return False
    below_ink = inv[below_y0:, :]
    ink_ratio = float(np.mean(below_ink > 0))
    if not (0.015 <= ink_ratio <= 0.28):
        return False
    # Check V-checkmark contours descending from near the digit base to a vertex tip
    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        cx_r, cy_r, cw_r, ch_r = cv2.boundingRect(c)
        if cw_r < 16 or ch_r < 14:
            continue
        if (y0 + cy_r + ch_r) < (by + bh + 12):
            continue
        if cw_r > max(120, int(1.9 * bw)):
            continue
        # Reject dense block / horizontal dimension bar
        c_fill = float(cv2.contourArea(c)) / float(max(1, cw_r * ch_r))
        if c_fill <= 0.45:
            return True
    return False


def _detect_vector_diameter_symbol(
    gray: np.ndarray,
    bbox: Sequence[float],
    *,
    text: str = "",
    sub_bboxes: Sequence[Sequence[float]] | None = None,
) -> bool:
    """Detect vector-drawn diameter symbol (circle + diagonal slash) preceding or after qty prefix of numeric text."""
    H, W = gray.shape[:2]
    probe_boxes: list[Sequence[float]] = [bbox]
    if sub_bboxes:
        sb0 = sub_bboxes[0]
        if len(sb0) >= 4 and list(sb0[:4]) != list(bbox[:4]):
            probe_boxes.append(sb0)

    has_qty_prefix = bool(re.match(r"^\s*\d+\s*[xX×]\s*(?=\d|\.\d)", text or ""))

    for pbox in probe_boxes:
        bx, by, bw, bh = [int(v) for v in pbox[:4]]
        if bw <= 0 or bh <= 0:
            continue
        sym_w = max(50, int(2.4 * bh))
        x0 = max(0, bx - sym_w - 14)
        x1 = min(W, bx + 6)
        y0 = max(0, by - 8)
        y1 = min(H, by + bh + 8)
        crop = gray[y0:y1, x0:x1]
        if crop.size > 0 and crop.shape[0] >= 8 and crop.shape[1] >= 8:
            _, bin_inv = cv2.threshold(crop, 220, 255, cv2.THRESH_BINARY_INV)
            cnts, hier = cv2.findContours(bin_inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None:
                h_arr = hier[0]
                max_gap = max(36, int(1.25 * bh))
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
                    if not (0.55 <= aspect <= 1.55):
                        continue
                    if not (max(12, int(0.35 * bh)) <= ch <= max(48, int(1.50 * bh))):
                        continue
                    child_idx = int(h_arr[idx][2])
                    hole_areas: list[float] = []
                    while child_idx != -1:
                        ha = float(cv2.contourArea(cnts[child_idx]))
                        if ha >= 5.0:
                            hole_areas.append(ha)
                        child_idx = int(h_arr[child_idx][0])
                    if not hole_areas or sum(hole_areas) < 0.05 * float(cw * ch):
                        continue
                    sym_crop = bin_inv[cy : cy + ch, cx : cx + cw]
                    inner_m = sym_crop[int(0.25 * ch) : int(0.75 * ch), int(0.25 * cw) : int(0.75 * cw)]
                    center_density = float(np.mean(inner_m > 0)) if inner_m.size > 0 else 0.0
                    total_density = float(np.mean(sym_crop > 0))
                    if 0.05 <= total_density <= 0.60 and center_density >= 0.01:
                        return True

        # Fallback: OCR bbox wraps the leading Ø (or internal Ø after qty prefix like '2X Ø85').
        # Require a diagonally-bisected 2-hole Ø silhouette cleanly separated from surrounding glyphs.
        in_x0 = max(0, bx + (int(0.10 * bw) if has_qty_prefix else -4))
        x1_in = min(W, bx + (max(12, bw - 4) if has_qty_prefix else min(bw - 4, int(1.45 * bh))))
        if x1_in > in_x0 + 10 and bw >= int(1.4 * bh):
            in_crop = gray[y0:y1, in_x0:x1_in]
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
                    gap_strip = in_inv[cy : cy + ch, cx + cw : min(in_inv.shape[1], cx + cw + 4)]
                    if gap_strip.size > 0 and float(np.mean(gap_strip > 0)) > 0.02:
                        continue
                    child_idx = int(ih_arr[idx][2])
                    h_boxes: list[tuple[float, float, float]] = []
                    while child_idx != -1:
                        ha = float(cv2.contourArea(icnts[child_idx]))
                        if ha >= 8.0:
                            hx, hy, hw, hh = cv2.boundingRect(icnts[child_idx])
                            h_boxes.append((hx + hw / 2.0, hy + hh / 2.0, ha))
                        child_idx = int(ih_arr[child_idx][0])
                    if len(h_boxes) == 2:
                        h_boxes.sort(key=lambda t: t[0])
                        area_ratio = min(h_boxes[0][2], h_boxes[1][2]) / max(1.0, max(h_boxes[0][2], h_boxes[1][2]))
                        dx_h = abs(h_boxes[1][0] - h_boxes[0][0])
                        if area_ratio >= 0.40 and dx_h >= 0.12 * cw:
                            return True

        # Vertical rotated dimension text support (e.g. 90-degree CCW ISO Ø54,95-54,98 or vertical Ø25):
        # scan leading vertical end after stripping continuous straight dimension/extension lines.
        if bh >= max(40, int(1.30 * bw)):
            sym_h = max(44, int(1.75 * bw))
            rot_specs = (
                (
                    max(0, by + bh - int(1.65 * bw) - 6),
                    min(H, by + bh + sym_h),
                    cv2.ROTATE_90_CLOCKWISE,
                ),
                (
                    max(0, by - sym_h),
                    min(H, by + int(1.65 * bw) + 6),
                    cv2.ROTATE_90_COUNTERCLOCKWISE,
                ),
            )
            vx0 = max(0, bx - 8)
            vx1 = min(W, bx + bw + 8)
            for vy0, vy1, rot_code in rot_specs:
                if vy1 - vy0 < 16 or vx1 - vx0 < 12:
                    continue
                vcrop = gray[vy0:vy1, vx0:vx1]
                vrot = cv2.rotate(vcrop, rot_code)
                _, vbin = cv2.threshold(vrot, 220, 255, cv2.THRESH_BINARY_INV)
                line_len = max(18, min(vbin.shape[1] - 2, int(0.45 * vbin.shape[1])))
                if line_len >= 12:
                    hline = cv2.morphologyEx(
                        vbin,
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)),
                    )
                    vbin = cv2.subtract(vbin, cv2.dilate(hline, np.ones((2, 2), np.uint8)))
                vcnts, vhier = cv2.findContours(vbin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                if vhier is None:
                    continue
                vh_arr = vhier[0]
                for idx, c in enumerate(vcnts):
                    if int(vh_arr[idx][3]) != -1:
                        continue
                    cx, cy, cw, ch = cv2.boundingRect(c)
                    if cw < 8 or ch < max(10, int(0.40 * bw)) or ch > max(50, int(1.45 * bw)):
                        continue
                    aspect = cw / float(max(1, ch))
                    if not (0.50 <= aspect <= 1.55):
                        continue
                    if cx + 0.5 * cw > 0.72 * vbin.shape[1]:
                        continue
                    gap_strip = vbin[cy : cy + ch, min(vbin.shape[1], cx + cw) : min(vbin.shape[1], cx + cw + 3)]
                    if gap_strip.size > 0 and float(np.mean(gap_strip > 0)) > 0.08:
                        continue
                    child_idx = int(vh_arr[idx][2])
                    h_boxes = []
                    while child_idx != -1:
                        ha = float(cv2.contourArea(vcnts[child_idx]))
                        if ha >= 4.0:
                            hx, hy, hw, hh = cv2.boundingRect(vcnts[child_idx])
                            h_boxes.append((hx + hw / 2.0, hy + hh / 2.0, ha))
                        child_idx = int(vh_arr[child_idx][0])
                    if len(h_boxes) == 2:
                        h_boxes.sort(key=lambda t: t[0])
                        area_ratio = min(h_boxes[0][2], h_boxes[1][2]) / max(1.0, max(h_boxes[0][2], h_boxes[1][2]))
                        dx_h = abs(h_boxes[1][0] - h_boxes[0][0])
                        if area_ratio >= 0.35 and dx_h >= 0.14 * cw:
                            return True
    return False


def _detect_vector_depth_symbol(
    gray: np.ndarray,
    bbox: Sequence[float],
    text: str,
) -> bool:
    """Return True only when an ambiguous OCR 'T' between diameter and number matches a downward ↧ glyph."""
    if not re.search(r"^\s*(?:\d+\s*[xX×]\s*)?(?:Ø|ø|⌀|DIA\.?|0\d+(?:[.,]\d+)?)\s*T\s*(?=\d|\.\d)", text or ""):
        return False
    bx, by, bw, bh = [int(v) for v in bbox[:4]]
    if bw < 32 or bh < 10 or bh > bw:
        return False
    H, W = gray.shape[:2]
    x0, x1 = max(0, bx), min(W, bx + bw)
    y0, y1 = max(0, by - 4), min(H, by + bh + 4)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    _, inv = cv2.threshold(crop, 200, 255, cv2.THRESH_BINARY_INV)
    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        rx, ry, rw, rh = cv2.boundingRect(c)
        if rw < 8 or rh < max(10, int(0.55 * bh)):
            continue
        cx_frac = (rx + 0.5 * rw) / float(max(1, crop.shape[1]))
        if not (0.20 <= cx_frac <= 0.82):
            continue
        sub = inv[ry : ry + rh, rx : rx + rw] > 0
        widths = [int(np.where(sub[r])[0][-1] - np.where(sub[r])[0][0] + 1) if np.any(sub[r]) else 0 for r in range(rh)]
        top_w = max(widths[: max(2, rh // 4)])
        neck_w = min(widths[max(1, rh // 6) : max(3, rh // 2)])
        mid_hi = min(rh, max(4, (4 * rh) // 5))
        flare_w = max(widths[max(2, rh // 3) : mid_hi])
        bot_w = widths[-1]
        if (
            top_w >= 0.70 * rw
            and neck_w <= 0.45 * rw
            and flare_w >= max(2.0 * max(1, neck_w), 0.55 * rw)
            and bot_w <= 0.50 * flare_w
        ):
            return True
    return False


def _detect_angle_degree_callout(
    gray: np.ndarray,
    bbox: Sequence[int],
    text: str,
    parsed: dict[str, Any],
    sub_bboxes: Sequence[Sequence[int]] | None = None,
    nearby_tokens: Sequence[dict[str, Any]] | None = None,
) -> bool:
    """Return True if a parsed linear dimension has a vector hollow '°' circle or curved angle dimension arc."""
    if parsed.get("type") != "linear" or parsed.get("is_reference") or int(parsed.get("qty", 1)) != 1:
        return False
    nom = parsed.get("nominal")
    if nom is None or not (1.0 <= float(nom) <= 360.0):
        return False
    if parsed.get("alt_value") is not None:
        return False
    s_txt = text.strip()
    if "°" in s_txt or re.match(r"^(?:Ø|⌀|ø|∅|R|C|M\d)", s_txt, re.I):
        return False
    # Never promote a metric/inch linear dimension to an angle when a matching dual-unit bracket sits adjacent
    if nearby_tokens:
        pri_unit = str(parsed.get("unit") or "mm")
        pri_dec = int(parsed.get("decimals", 0))
        opp_unit = "in" if pri_unit in ("mm", "cm") else "mm"
        for nt in nearby_tokens:
            ntxt = str(nt.get("text") or "").strip()
            if not ntxt or ("[" not in ntxt and "]" not in ntxt):
                continue
            nb = nt.get("bbox")
            if not nb or len(nb) < 4:
                continue
            ok_p, _ = _is_dual_proximity(bbox, nb)
            if not ok_p:
                continue
            dp = parse_dual_token(ntxt, primary_unit=pri_unit, require_bracket=False)
            if dp is not None and dp.get("alt_value") is not None:
                conv_ok, _ = check_dual_unit_match(
                    float(nom), pri_unit, pri_dec, float(dp["alt_value"]), opp_unit, int(dp.get("decimals", 0))
                )
                if conv_ok:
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
                    # Degree circle is strictly superscript (top ~60% of box), never in an adjacent lower line like '[1.39]'
                    near_y = (by - 8.0 <= gcy <= by + 0.58 * bh)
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
    gray: Optional[np.ndarray] = None,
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
    best_detail_view: Optional[dict[str, Any]] = None
    best_detail_dist = float("inf")

    for v in views:
        vx, vy, vw, vh = v["bbox"]
        dx = max(vx - cx, 0.0, cx - (vx + vw))
        dy = max(vy - cy, 0.0, cy - (vy + vh))
        dist = math.hypot(dx, dy)
        margin = max(24.0, 0.22 * max(vw, vh))
        if dist <= margin and dist < best_dist:
            best_dist = dist
            best_view = v

        # Detail views often have outer/above callouts with extension or oblique leader lines
        if v.get("view_type") == "detail" and not v.get("ignore_for_inspection"):
            det_margin = max(24.0, 0.42 * max(vw, vh), 1.05 * min(vw, vh) if vy <= cy <= vy + vh else 0.0)
            if dist <= det_margin and dist < best_detail_dist:
                best_detail_dist = dist
                best_detail_view = v

    if gray is not None and best_detail_view is not None and best_detail_view is not best_view:
        H, W = gray.shape[:2]
        dvx, dvy, dvw, dvh = [int(round(x)) for x in best_detail_view["bbox"]]
        ix0, iy0, iw0, ih0 = [int(round(x)) for x in (ix, iy, iw, ih)]
        # Case A: Dimension stacked directly above a Detail view inside its horizontal span
        if cy < dvy and dvx <= cx <= dvx + dvw and (dvy - cy) <= max(280.0, 0.42 * max(dvw, dvh)):
            ext_x0 = max(dvx, ix0 - 40)
            ext_x1 = min(dvx + dvw, ix0 + iw0 + 60)
            ext_ink = int(np.sum(gray[max(0, iy0 + ih0 + 2) : max(0, dvy), ext_x0:ext_x1] < 180)) if ext_x1 > ext_x0 and dvy > iy0 + ih0 + 2 else 0
            if best_view is not None:
                bv_y2 = int(round(best_view["bbox"][1] + best_view["bbox"][3]))
                band_y0 = max(0, bv_y2 - 110)
                band_y1 = min(H, max(band_y0 + 1, min(iy0 - 4, bv_y2 - 30)))
                above_gap_ink = int(np.sum(gray[band_y0:band_y1, max(0, ix0) : min(W, ix0 + iw0)] < 180)) if band_y1 > band_y0 else 999
            else:
                above_gap_ink = int(np.sum(gray[max(0, iy0 - 70) : max(0, iy0 - 4), max(0, ix0) : min(W, ix0 + iw0)] < 180)) if iy0 > 10 else 999
            if ext_ink >= 12 and above_gap_ink <= 4:
                best_view = best_detail_view
        # Case B: Radius/chamfer callouts immediately left of a Detail view within its vertical span
        elif dvy <= cy <= dvy + dvh and 0.0 < (dvx - (ix + iw)) <= max(280.0, 0.90 * max(dvw, dvh)):
            ldr_y0 = max(dvy, iy0 - 10)
            ldr_y1 = min(dvy + dvh, iy0 + ih0 + 35)
            ldr_x0 = max(0, ix0 + iw0 + 2)
            ldr_ink = int(np.sum(gray[ldr_y0:ldr_y1, ldr_x0:dvx] < 180)) if dvx > ldr_x0 and ldr_y1 > ldr_y0 else 0
            if ldr_ink >= 18:
                best_view = best_detail_view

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

    # Merge quantity prefixes ("2x", "4X", "2 x") immediately left of a dimension token/callout
    _qty_prefix_re = re.compile(r"^\d+\s*[xX]$")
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
            x1 = min(qx, bx)
            y1 = min(qy, by)
            x2 = max(qx + qw, bx + bw)
            y2 = max(qy + qh, by + bh)
            candidates.append(
                {
                    "text": f"{qtxt} {str(best_target.get('text', '')).strip()}",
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

    # Merge standalone bilateral tolerance tokens (e.g. "#1", "±0.1", "±1°") stacked directly below or right of a bare numeric value (e.g. "56")
    _bilat_tol_re = re.compile(r"^[±#]\s*\d+(?:[.,]\d+)?\s*°?$")
    _bare_nom_re = re.compile(r"^\d+(?:[.,]\d+)?\s*°?$")
    for tol_tok in sorted_all:
        ttxt = str(tol_tok.get("text", "")).strip()
        if not _bilat_tol_re.match(ttxt):
            continue
        tx_t, ty_t, tw_t, th_t = tol_tok["bbox"]
        tcx_t = tx_t + tw_t / 2.0
        tcy_t = ty_t + th_t / 2.0
        best_base = None
        best_score_t = float("inf")
        for cand in list(candidates):
            btxt = str(cand.get("text", "")).strip()
            if not _bare_nom_re.match(btxt):
                continue
            bx_c, by_c, bw_c, bh_c = cand["bbox"]
            bcx_c = bx_c + bw_c / 2.0
            bcy_c = by_c + bh_c / 2.0
            v_gap = ty_t - (by_c + bh_c)
            h_gap = tx_t - (bx_c + bw_c)
            stacked_tol = (
                -6.0 <= v_gap <= max(28.0, 1.15 * max(bh_c, th_t))
                and abs(tcx_t - bcx_c) <= max(48.0, 1.35 * max(bw_c, tw_t))
            )
            inline_tol = (
                abs(tcy_t - bcy_c) <= max(14.0, 0.80 * max(bh_c, th_t))
                and -4.0 <= h_gap <= max(32.0, 1.60 * max(bw_c, tw_t))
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
            candidates.append(
                {
                    "text": f"{str(best_base.get('text', '')).strip()} {ttxt}",
                    "bbox": [ux0, uy0, ux1 - ux0, uy1 - uy0],
                    "confidence": min(float(best_base.get("confidence", 0.85)), float(tol_tok.get("confidence", 0.85))),
                    "source": best_base.get("source", "ocr"),
                    "_priority_gdt": True,
                    "_sub_bboxes": [list(best_base["bbox"][:4]), list(tol_tok["bbox"][:4])],
                }
            )

    # Sort priority GD&T/prefixed clusters first, then longer callouts first
    candidates.sort(
        key=lambda c: (
            0 if c.get("_priority_gdt") else 1,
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
    # Preserve valid engineering codes like threads (M10x1.5), fits (H7), roughness (Ra3.2/Rz6.3), thickness, explicit dimensions
    if re.search(r"(?:^|\b)(?:M\d+(?:\.\d+)?(?:\s*[x×]|$)|[HhGg]\d{1,2}\b|R[aztqαΑ]?\s*\d|(?:THICKNESS|THK)\s*[:=]?\s*\d)", s, re.I):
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
    if _JAPANESE_SCRIPT_RE.search(s) and not _EXPLICIT_DIMENSION_EVIDENCE_RE.search(s):
        return True
    if any(p.match(s) for p in _NON_DIM_PATTERNS):
        return True
    # Revision/grid delta markers (e.g. "C1", "C7", "C2BI", "B 1", "B2") without decimal, angle, or qty
    if _ZONE_DELTA_NOISE_RE.fullmatch(s) or _REVISION_MARKER_RE.fullmatch(s):
        return True
    # Single digit + single letter OCR noise (e.g. "1L") or bare signed tolerance fragment ("+0.2", "-0.2", "0")
    if re.fullmatch(r"\d[A-Za-z]|[+-]\s*(?:\d+(?:[.,]\d+)?|[.,]\d+)|0(?:[.,]0+)?", s):
        return True
    if _is_mostly_letter_ocr_token(s):
        return True
    # Pure alphabetic words without digits aren't dimensions
    if not any(ch.isdigit() for ch in s):
        return True
    # Multi-word prose sentence with spaces (>3 alphabetic words)
    alpha_words = re.findall(r"[A-Za-z]{3,}", s)
    if len(alpha_words) >= 3 and not any(
        kw in s.upper() for kw in ("MAX", "MIN", "DEEP", "DEPTH", "THRU", "THROUGH", "TYP", "DRILL", "CBORE", "CSINK")
    ):
        return True
    return False


def _has_adjacent_vertical_dimension_line(gray: np.ndarray, bbox: Sequence[float]) -> bool:
    x, y, w, h = [float(v) for v in bbox[:4]]
    if w <= 0.0 or h <= 0.0:
        return False

    height, width = gray.shape[:2]
    margin = max(4, int(round(0.65 * h)))
    x_left = max(0, int(x) - margin)
    x_right = min(width, int(np.ceil(x + w)) + margin)
    y_top = max(0, int(y - 0.55 * h))
    y_bottom = min(height, int(np.ceil(y + 1.55 * h)))
    min_line_height = max(8, int(round(1.2 * h)))
    if y_bottom - y_top < min_line_height:
        return False

    ink = (gray[y_top:y_bottom, x_left:x_right] < 200).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_line_height))
    box_left = max(0, int(x) - x_left)
    box_right = min(ink.shape[1], int(np.ceil(x + w)) - x_left)
    outside_box = np.zeros_like(ink)
    outside_box[:, :box_left] = ink[:, :box_left]
    outside_box[:, box_right:] = ink[:, box_right:]
    vertical_lines = cv2.morphologyEx(outside_box, cv2.MORPH_OPEN, kernel)
    return bool(np.any(vertical_lines))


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
                b_num = f"{m.group(1)}-{m.group(2)}" if m.group(2) else int(m.group(1))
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
    x_trim = max(int(0.20 * pw), int(0.36 * ph))
    if pw - 2 * x_trim < 14:
        x_trim = int(0.18 * pw)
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
    if _BALLOON_INT_RE.match(s_clean) and not _REVISION_MARKER_RE.match(s_clean):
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
    has_pdf_tokens = any(t.get("source") in ("pymupdf", "dxf") for t in inner_tokens)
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
            best_conf = 0.0
            for scale_f in (2.5, 3.0):
                up = cv2.resize(norm_sub, None, fx=scale_f, fy=scale_f, interpolation=cv2.INTER_CUBIC)
                up_er = cv2.erode(up, np.ones((2, 2), np.uint8), iterations=1)
                for cand_im in (up_er, up):
                    pad = cv2.copyMakeBorder(cand_im, 14, 14, 22, 22, cv2.BORDER_CONSTANT, value=255)
                    rec_res = _run_rapidocr_rec_only(pad)
                    for r_txt, r_conf in rec_res:
                        norm_t = _normalize_rec_pill_text(r_txt, has_hyphen=has_hyphen)
                        if norm_t is not None:
                            # Prefer multi-digit read when 2+ digit components exist
                            bonus = 0.08 if (len(digit_comps) >= 2 and len(re.sub(r"\D", "", norm_t)) >= 2) else 0.0
                            if r_conf + bonus > best_conf:
                                best_conf = r_conf + bonus
                                best_txt = norm_t
                if best_txt is not None and best_conf >= 0.78 and (len(digit_comps) == 1 or len(re.sub(r"\D", "", best_txt)) >= 2):
                    break

            if best_txt is not None:
                m_b = _BALLOON_INT_RE.match(best_txt)
                if m_b:
                    b_val: int | str = f"{m_b.group(1)}-{m_b.group(2)}" if m_b.group(2) else int(m_b.group(1))
                    tok_rec = {
                        "text": best_txt,
                        "bbox": [px + 2, py + 2, max(4, pw - 4), max(4, ph - 4)],
                        "confidence": round(min(0.99, best_conf), 4),
                        "source": "rapidocr_rec_crop",
                    }
                    selected = (tok_rec, b_val)
        except Exception:
            pass

    # Connected-component vertical-bar '1' / '11' recovery when CRNN output is non-numeric on thin 1px bars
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
) -> bool:
    """Return True if a zone marker (1..8, A..H) sits on/outside the sheet border frame strip."""
    if not _BORDER_ZONE_MARKER_RE.fullmatch(text.strip().upper()):
        return False

    cx_b = bbox[0] + bbox[2] / 2.0
    cy_b = bbox[1] + bbox[3] / 2.0
    sh_h, sh_w = gray_shape

    # Extreme outer perimeter margin (relative to sheet size so small crops never clobber real y~40 callouts)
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
    if strict_outer_edge:
        return True

    # Never suppress markers strictly enclosed inside a segmented view's geometry bbox
    if any(_bbox_contains_center(v["bbox"], bbox) for v in views if isinstance(v.get("bbox"), (list, tuple))):
        return False

    # Outer image-edge strip fallback
    in_image_edge = (
        cx_b < max(16.0, 0.025 * sh_w)
        or cx_b > sh_w - max(16.0, 0.025 * sh_w)
        or cy_b < max(16.0, 0.032 * sh_h)
        or cy_b > sh_h - max(16.0, 0.032 * sh_h)
    )

    if sheet_border and len(sheet_border) >= 4:
        sx, sy, sw, sh = [float(v) for v in sheet_border[:4]]
        if sw > 0 and sh > 0:
            pad_x = max(16.0, 0.022 * sw)
            pad_y = max(16.0, 0.028 * sh)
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
            return outside_border or in_border_strip or in_image_edge

    return in_image_edge if views else False


def _map_dimension_type_to_class(parsed_dim: dict[str, Any]) -> str:
    dtype = str(parsed_dim.get("type", "linear")).lower()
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


def _extract_general_tolerance_from_layout(layout: dict[str, Any] | None) -> tuple[Optional[GeneralToleranceLookup], str]:
    if not layout:
        return None, "mm"
    tb = layout.get("title_block") or {}
    md = tb.get("metadata") or {}
    default_unit = md.get("units") or "mm"
    if default_unit not in ("mm", "in"):
        default_unit = "mm"
    gen_tol: Optional[GeneralToleranceLookup] = None
    gen_text = md.get("general_tolerance_text")
    if isinstance(gen_text, str) and gen_text.strip():
        gen_tol = parse_general_tolerance(gen_text)
    elif isinstance(md.get("general_tolerance"), dict):
        raw_t = md["general_tolerance"].get("raw_text") or ""
        if raw_t:
            gen_tol = parse_general_tolerance(raw_t)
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
            return "rule_dxf" if t.get("source") == "dxf" else ("rule_pdf" if t.get("source") == "pymupdf" else "rule_ocr")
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
    excl: list[Sequence[float]] = []
    if isinstance(layout, dict):
        for key in ("title_block", "revision_table", "part_table", "notes_area"):
            reg = layout.get(key)
            if isinstance(reg, dict) and isinstance(reg.get("bbox"), (list, tuple)) and len(reg["bbox"]) >= 4:
                excl.append(reg["bbox"])

    scale_kw_boxes: list[tuple[float, float, float, float]] = []
    for t in tokens:
        kw = str(t.get("text", "")).strip().upper().rstrip(":=")
        if kw == "SCALE":
            bb = t.get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) >= 4:
                scale_kw_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))

    out: list[dict[str, Any]] = []
    for t in tokens:
        txt = str(t.get("text", "")).strip()
        if not txt or not re.search(r"\d", txt):
            continue
        if any(p.match(txt) for p in _NON_DIM_PATTERNS) or _ZONE_DELTA_NOISE_RE.fullmatch(txt):
            continue
        bb = t.get("bbox")
        if scale_kw_boxes and isinstance(bb, (list, tuple)) and len(bb) >= 4:
            x_t, y_t, w_t, h_t = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            cy_t = y_t + 0.5 * h_t
            if any(
                abs(cy_t - (y_s + 0.5 * h_s)) <= max(14.0, 0.8 * max(h_t, h_s))
                and 0.0 <= (x_t - (x_s + w_s)) <= max(180.0, 3.0 * w_s)
                for x_s, y_s, w_s, h_s in scale_kw_boxes
            ):
                continue
        if re.search(r"\b[A-Z0-9]{4,}[-/][A-Z0-9]{2,}\b", txt):
            continue
        if _is_mostly_letter_ocr_token(txt):
            continue
        tb = t.get("bbox")
        if not tb or len(tb) < 4:
            continue
        if any(_bbox_contains_center(ex, tb, pad=2.0) for ex in excl):
            continue
        if _is_in_sheet_border_zone(tb, txt, gray_shape, sheet_border, views):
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
    )
    ink_incomplete = bool(
        ink_info.get("ink_checked")
        and float(ink_info.get("unexplained_ink_ratio", 0.0)) >= 0.35
        and int(ink_info.get("unexplained_ink_components", 0)) >= 20
        and n_items <= 6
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
    callouts = list(callouts) if callouts is not None else list(tokens)
    views: list[dict[str, Any]] = list(layout.get("views") or [])
    sheet_border: Optional[list[int]] = layout.get("sheet_border")
    ignored_annotation_boxes = [
        c["bbox"]
        for c in callouts
        if _JAPANESE_SCRIPT_RE.search(str(c.get("text") or ""))
        and not _EXPLICIT_DIMENSION_EVIDENCE_RE.search(str(c.get("text") or ""))
        and isinstance(c.get("bbox"), (list, tuple))
        and len(c["bbox"]) >= 4
    ]

    def _is_ignored_ocr_token(token: dict[str, Any]) -> bool:
        text = str(token.get("text") or "").strip()
        if not text:
            return True
        if _JAPANESE_SCRIPT_RE.search(text) and not _EXPLICIT_DIMENSION_EVIDENCE_RE.search(text):
            return True
        bbox = token.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            if _is_in_sheet_border_zone(bbox, text, gray.shape[:2], sheet_border, views):
                return True
            if any(_bbox_contains_center(box, bbox, pad=2.0) for box in ignored_annotation_boxes):
                return True
        return False

    tokens = [token for token in tokens if not _is_ignored_ocr_token(token)]
    callouts = [callout for callout in callouts if not _is_ignored_ocr_token(callout)]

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
        list(b)
        for b in (
            tb_bbox,
            rev_bbox,
            part_bbox,
            legend_bbox,
            inner_tb_bbox,
            inner_rev_bbox,
            inner_legend_bbox,
            *(layout.get("non_view_exclusions") or ()),
        )
        if isinstance(b, (list, tuple)) and len(b) >= 4
    ]
    excluded_for_shapes = list(excluded_for_chars)
    for nb in (notes_bbox, inner_notes_bbox):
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
            if (
                lx - max(130.0, 1.5 * bw_p) <= bcx <= lx + lw + max(130.0, 1.5 * bw_p)
                and ly - max(45.0, 1.5 * bh_p) <= bcy <= ly + lh + max(85.0, 1.5 * bh_p)
            ):
                return True
        return False

    gen_tol, default_unit = _extract_general_tolerance_from_layout(layout)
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
        view_id, view_label, in_iso = _assign_view(bbox, views, gray=gray)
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
        if "leading ocr minus may be dimension-line artifact" in p_note.lower():
            vflags.append("ocr_sign_repaired")
            vmsgs.append("leading OCR minus may be dimension-line artifact; verify value")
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
                b_num = int(m.group(1))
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
    pills, fcf_boxes = _detect_pill_and_fcf_contours(gray, excluded_for_chars, excluded_for_shapes)
    roughness_tris = _detect_roughness_triangles(gray, excluded_for_shapes, sheet_border, views)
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
        div0 = raw_div0 if raw_div0 <= max(int(1.45 * fh), int(0.42 * fw)) else min(int(round(fh)), int(0.35 * fw))
        c0_toks = [
            t for t in tokens
            if (fx - 2.0) <= (t["bbox"][0] + t["bbox"][2] / 2.0) <= (fx + div0 + 2.0)
            and (fy - 4.0) <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= (fy + fh + 4.0)
        ]
        c_rest = [
            t for t in tokens
            if (fx + div0 - 2.0) < (t["bbox"][0] + t["bbox"][2] / 2.0) <= (fx + fw - 1.0)
            and (fy - 4.0) <= (t["bbox"][1] + t["bbox"][3] / 2.0) <= (fy + fh + 4.0)
            and not any(_bbox_contains_center(cb, t["bbox"], pad=2.0) for cb in claimed_bboxes)
        ]
        c_rest.sort(key=lambda t: t["bbox"][0])
        rest_str = " ".join(str(t.get("text", "")).strip() for t in c_rest if str(t.get("text", "")).strip())
        # Strip any trailing revision delta tag (e.g. 'C3', 'C4') that bled into the right edge of the FCF
        rest_str = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", rest_str).strip()
        sym_lead = fcf["symbol_hint"]
        c0_str = " ".join(str(t.get("text", "")).strip() for t in c0_toks if str(t.get("text", "")).strip())
        lead_prefix = c0_str if (c0_str and (c0_str[0] in _GDT_LEAD_CHARS or c0_str.startswith("//"))) else ("" if sym_lead == "?" else sym_lead)
        init_txt = f"{lead_prefix} {rest_str}".strip() if rest_str else ""
        init_gdt = parse_gdt_frame(init_txt, default_unit=default_unit) if (init_txt and re.search(r"\d", rest_str)) else None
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
                from inspection.ingest import _run_rapidocr
                span_img = gray[max(0, fy + 2) : min(gray.shape[0], fy + fh - 2), max(0, fx + div0 + 2) : min(gray.shape[1], fx + fw - 2)]
                cand_gdt = None
                cand_crop_rest = ""
                cand_fcf_txt = ""
                if span_img.size > 0 and span_img.shape[1] >= 12:
                    span_up = cv2.resize(span_img, None, fx=2.8, fy=2.8, interpolation=cv2.INTER_CUBIC)
                    span_up = cv2.copyMakeBorder(span_up, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
                    s_res = _run_rapidocr(cv2.cvtColor(span_up, cv2.COLOR_GRAY2BGR), page=1)
                    if s_res:
                        s_res.sort(key=lambda r: r["bbox"][0])
                        cand_crop_rest = " ".join(str(r.get("text", "")).strip() for r in s_res if str(r.get("text", "")).strip() and str(r.get("text", "")).strip() not in ("|", "I", "l"))
                        cand_crop_rest = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", cand_crop_rest).strip()
                        if cand_crop_rest:
                            cand_fcf_txt = f"{lead_prefix} {cand_crop_rest}".strip() if lead_prefix else cand_crop_rest
                            cand_gdt = parse_gdt_frame(cand_fcf_txt, default_unit=default_unit)
                            crop_used_toks.extend(s_res)
                if (
                    cand_gdt is None
                    or float(cand_gdt.get("value") or 0.0) >= 1.0
                    or str(cand_gdt.get("characteristic", "")).lower() == "unknown"
                ):
                    divs = fcf["dividers"]
                    bounds = [div0] + [d for d in divs[1:] if d > div0 + 6] + [fw]
                    cell_parts: list[str] = []
                    for ci in range(len(bounds) - 1):
                        cx0 = fx + bounds[ci] + 2
                        cx1 = fx + bounds[ci + 1] - 2
                        if cx1 - cx0 < 8:
                            continue
                        cell_img = gray[max(0, fy + 2) : min(gray.shape[0], fy + fh - 2), max(0, cx0) : min(gray.shape[1], cx1)]
                        if cell_img.size == 0 or int(np.sum(cell_img < 205)) < 4:
                            continue
                        cell_up = cv2.resize(cell_img, None, fx=2.8, fy=2.8, interpolation=cv2.INTER_CUBIC)
                        cell_up = cv2.copyMakeBorder(cell_up, 18, 18, 18, 18, cv2.BORDER_CONSTANT, value=255)
                        c_res = _run_rapidocr(cv2.cvtColor(cell_up, cv2.COLOR_GRAY2BGR), page=1)
                        if c_res:
                            c_res.sort(key=lambda r: r["bbox"][0])
                            cell_txt = " ".join(str(r.get("text", "")).strip() for r in c_res if str(r.get("text", "")).strip())
                            if cell_txt:
                                cell_parts.append(cell_txt)
                                crop_used_toks.extend(c_res)
                    if cell_parts:
                        cand_crop_rest2 = re.sub(r"\s+\b[BC][1-9]\b\s*$", "", " ".join(cell_parts).strip()).strip()
                        cand_fcf_txt2 = f"{lead_prefix} {cand_crop_rest2}".strip() if lead_prefix else cand_crop_rest2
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
        # Reject FCF candidate without a recognized GD&T symbol when bare numeric -> emit needs_review unverified instead of gdt_frame
        if not has_explicit_sym and is_bare_number_fcf:
            pdim_unv = _parse_dimension_with_hole_depth(rest_str, default_unit=default_unit, general_tolerance=gen_tol)
            if pdim_unv is not None:
                pdim_unv = {**pdim_unv, "needs_review": True, "note": "GD&T symbol unverified"}
                src_toks_u = c_rest if c_rest else crop_used_toks
                unv_conf = min([float(t.get("confidence", 0.70)) for t in src_toks_u] + [0.60])
                _enrich_and_append(
                    cls=_map_dimension_type_to_class(pdim_unv),
                    bbox=fb,
                    text=rest_str,
                    conf=unv_conf,
                    source="opencv+dxf" if (c_rest and c_rest[0].get("source") == "dxf") else ("opencv+pdf" if (c_rest and c_rest[0].get("source") == "pymupdf") else "opencv+ocr"),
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
            has_dec_tol = bool(re.search(r"(?:^|\s|Ø)0?\.\d+", rest_str))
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
                pdim_unv2 = _parse_dimension_with_hole_depth(rest_str, default_unit=default_unit, general_tolerance=gen_tol)
                if pdim_unv2 is not None:
                    pdim_unv2 = {**pdim_unv2, "needs_review": True, "note": "GD&T symbol unverified"}
                    _enrich_and_append(
                        cls=_map_dimension_type_to_class(pdim_unv2),
                        bbox=fb,
                        text=rest_str,
                        conf=0.55,
                        source="opencv+dxf" if (c_rest and c_rest[0].get("source") == "dxf") else ("opencv+pdf" if (c_rest and c_rest[0].get("source") == "pymupdf") else "opencv+ocr"),
                        parsed=pdim_unv2,
                    )
                    items[-1].needs_review = True
                    items[-1].validation_flags.append("gdt_symbol_unverified")
                    items[-1].validation_messages.append("GD&T symbol unverified")
                continue
        if gdt_fcf is not None:
            src_toks = c_rest if c_rest else crop_used_toks
            fcf_conf = min([float(t.get("confidence", 0.85)) for t in src_toks] + [float(gdt_fcf.get("confidence", 0.85))]) if src_toks else float(gdt_fcf.get("confidence", 0.85))
            _enrich_and_append(
                cls="gdt_frame",
                bbox=fb,
                text=fcf_text,
                conf=fcf_conf,
                source="opencv+dxf" if (c_rest and c_rest[0].get("source") == "dxf") else ("opencv+pdf" if (c_rest and c_rest[0].get("source") == "pymupdf") else "opencv+ocr"),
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
            and t["bbox"][3] <= 1.25 * ph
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
            if has_interior_ink and not _is_in_sheet_border_zone(pb, "1", gray.shape[:2], sheet_border, views):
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
        if _is_in_sheet_border_zone(pb, raw_t, gray.shape[:2], sheet_border, views):
            continue
        b_class = _extract_pill_classification(pb, tokens, pill_style=pill_style, legend=legend_info if isinstance(legend_info, dict) else None)
        read_pill_entries.append({
            "pill": pill,
            "bbox": [int(v) for v in pb],
            "chosen_tok": chosen_tok,
            "b_num": b_num,
            "raw_t": raw_t,
            "conf": float(chosen_tok.get("confidence", 0.85)),
            "source": "opencv+dxf" if chosen_tok.get("source") == "dxf" else ("opencv+pdf" if chosen_tok.get("source") == "pymupdf" else "opencv+ocr"),
            "pill_style": pill_style,
            "classification": b_class,
            "inferred": False,
        })
        claimed_bboxes.append([int(v) for v in pb])

    # D.3: Sequence constraint for unread (or duplicate/out-of-range OCR) pills on raster/hybrid pages
    has_ocr_tokens = any(t.get("source") not in ("pymupdf", "dxf") for t in tokens)
    if len(read_pill_entries) >= 2:
        for u_ent in unread_pill_entries:
            claimed_bboxes.append(u_ent["bbox"])
    if has_ocr_tokens and (len(read_pill_entries) + len(unread_pill_entries)) >= 3:
        total_p = len(read_pill_entries) + len(unread_pill_entries)
        # Demote lower-confidence duplicate integer reads or out-of-range reads (> total_p + 2) to unread_pill_entries
        by_bstr: dict[str, list[dict[str, Any]]] = {}
        kept_reads: list[dict[str, Any]] = []
        for entry in read_pill_entries:
            bs = str(entry["b_num"])
            if bs.isdigit() and int(bs) > total_p + 2:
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
                kept_reads.append(group[0])
                for dup in group[1:]:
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
                m_sub = re.match(r"^(\d+)(?:[-_.]\d+)?$", b_str)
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
        if _is_in_sheet_border_zone(circ["bbox"], raw_t, gray.shape[:2], sheet_border, views) or _is_legend_pill_region(circ["bbox"]):
            continue
        _enrich_and_append(
            cls="balloon",
            bbox=circ["bbox"],
            text=raw_t,
            conf=float(chosen_tok.get("confidence", 0.85)),
            source="opencv+dxf" if chosen_tok.get("source") == "dxf" else ("opencv+pdf" if chosen_tok.get("source") == "pymupdf" else "opencv+ocr"),
            parsed={"balloon_number": b_num, "center": [circ["cx"], circ["cy"]], "radius": r},
            balloon_number=b_num,
            balloon_source="existing",
        )

    # Filter a lone high-numbered false-positive balloon (e.g. '#72' on an unballooned drawing where #1..#35 do not exist)
    detected_balloons_p2 = [it for it in items if it.cls == "balloon" and not it.in_ignored_view]
    if len(detected_balloons_p2) == 1 and len(tokens) >= 10:
        lone_b = detected_balloons_p2[0]
        try:
            lone_num = int(str(lone_b.balloon_number).split("-")[0])
        except (TypeError, ValueError):
            lone_num = 1
        if lone_num > 35:
            items = [it for it in items if it.id != lone_b.id]

    for db in datum_boxes:
        bx = db["bbox"]
        if any(_bbox_iou_xywh(bx, cb) > 0.35 or _bbox_contains_center(cb, bx, pad=4.0) for cb in claimed_bboxes):
            continue
        if any(_bbox_contains_center(f["bbox"], bx, pad=6.0) or _bbox_iou_xywh(bx, f["bbox"]) > 0.10 for f in fcf_boxes):
            continue
        inner = [t for t in tokens if _bbox_contains_center(bx, t["bbox"], pad=3.0)]
        is_digit_confusion = len(inner) == 1 and bool(re.fullmatch(r"[0-9]", str(inner[0].get("text", "")).strip()))
        if (not inner or is_digit_confusion) and len(tokens) >= 15 and db.get("kind") == "square":
            # Datum letter inside small square box missed/misread (e.g. '8' for 'B'): read via padded crop-OCR
            dx0, dy0, dw0, dh0 = [int(v) for v in bx[:4]]
            dcrop = gray[max(0, dy0 + 2) : min(gray.shape[0], dy0 + dh0 - 2), max(0, dx0 + 2) : min(gray.shape[1], dx0 + dw0 - 2)]
            if dcrop.size > 0 and min(dcrop.shape[:2]) >= 8 and int(np.sum(dcrop < 175)) >= 5:
                try:
                    from inspection.ingest import _run_rapidocr
                    for dc_img in ([dcrop, 255 - dcrop] if float(np.mean(dcrop)) < 155.0 else [dcrop]):
                        dup = cv2.resize(dc_img, None, fx=2.8, fy=2.8, interpolation=cv2.INTER_CUBIC)
                        dpad = cv2.copyMakeBorder(dup, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
                        d_res = _run_rapidocr(cv2.cvtColor(dpad, cv2.COLOR_GRAY2BGR), page=1)
                        rescued: list[dict[str, Any]] = []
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
        if _is_in_sheet_border_zone(bx, raw_t, gray.shape[:2], sheet_border, views):
            continue
        m = _DATUM_SINGLE_LETTER_RE.match(raw_t) or _DATUM_HYPHEN_RE.match(raw_t)
        if m:
            _enrich_and_append(
                cls="datum_label",
                bbox=bx,
                text=raw_t,
                conf=float(inner[0].get("confidence", 0.85)),
                source="opencv+dxf" if inner[0].get("source") == "dxf" else ("opencv+pdf" if inner[0].get("source") == "pymupdf" else "opencv+ocr"),
                parsed={"datum": m.group(1), "box_kind": db["kind"]},
            )

    # ------------------------------------------------------------------
    # Pass 3: Rule-based classification over callouts + tokens
    # ------------------------------------------------------------------
    candidates = _merge_gdt_and_prefix_callouts(tokens, callouts)
    dual_raw_candidates: list[dict[str, Any]] = []

    for cand in candidates:
        bbox = [int(v) for v in cand["bbox"][:4]]
        text = str(cand.get("text", "")).strip()
        if not text:
            continue
        if _JAPANESE_SCRIPT_RE.search(text) and _EXPLICIT_DIMENSION_EVIDENCE_RE.search(text):
            text = _JAPANESE_SCRIPT_RE.sub("", text).strip()

        # Skip sheet-border zone markers (1..8, A..H) near/outside `layout['sheet_border']`, inner frames, or outer edges
        if _is_in_sheet_border_zone(bbox, text, gray.shape[:2], sheet_border, views):
            continue
        inner_frames_list = layout.get("inner_frames") or []
        if inner_frames_list and _BORDER_ZONE_MARKER_RE.fullmatch(text.strip().upper()):
            bcx_z, bcy_z = bbox[0] + bbox[2] / 2.0, bbox[1] + bbox[3] / 2.0
            in_inner_zone_strip = False
            for ifr in inner_frames_list:
                if len(ifr) < 4:
                    continue
                ifx, ify, ifw, ifh = [float(v) for v in ifr[:4]]
                strip_m = max(24.0, 0.025 * min(ifw, ifh))
                if (ifx - 6.0 <= bcx_z <= ifx + ifw + 6.0 and ify - 6.0 <= bcy_z <= ify + ifh + 6.0) and (
                    bcx_z <= ifx + strip_m or bcx_z >= ifx + ifw - strip_m or bcy_z <= ify + strip_m or bcy_z >= ify + ifh - strip_m
                ):
                    in_inner_zone_strip = True
                    break
            if in_inner_zone_strip:
                continue

        # Skip title block / revision table / legend / notes body / CJK text (CJK kept only in notes)
        if any(_bbox_contains_center(ex, bbox) for ex in excluded_for_chars):
            continue
        if notes_bbox and _bbox_contains_center(notes_bbox, bbox):
            continue
        if inner_notes_bbox and _bbox_contains_center(inner_notes_bbox, bbox):
            continue
        if _CJK_CHAR_RE.search(text):
            continue

        # Skip if already claimed (unless priority GD&T replacing single tokens)
        if any(
            _bbox_iou_xywh(bbox, cb) > 0.45 or _bbox_contains_center(cb, bbox, pad=2.0)
            for cb in claimed_bboxes
        ):
            continue

        conf = float(cand.get("confidence", 0.85))
        src = "rule_dxf" if cand.get("source") == "dxf" else ("rule_pdf" if cand.get("source") == "pymupdf" else "rule_ocr")
        ocr_minus_raw: Optional[str] = None
        if (
            src == "rule_ocr"
            and re.fullmatch(r"-\s*\d+(?:[.,]\d+)?", text)
            and _has_adjacent_vertical_dimension_line(gray, bbox)
        ):
            ocr_minus_raw = text
            text = re.sub(r"^-\s*", "", text)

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
        has_explicit_sym_3c = bool(
            text_gdt_cand.startswith("//")
            or "//" in text_gdt_cand
            or any(ch in _GDT_LEAD_CHARS for ch in text_gdt_cand)
        )
        raw_clean_3c = re.sub(r"[|\[\]()\s]+", " ", text_gdt_cand).strip()
        is_bare_num_3c = bool(re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?(?:\s*-\s*\d+)?", raw_clean_3c))
        gdt = (
            None
            if (not has_explicit_sym_3c and is_bare_num_3c)
            else parse_gdt_frame(text_gdt_cand, default_unit=default_unit)
        )
        # If vector symbol in C0 wasn't caught by contour FCF pass (e.g. "0.1 A" inside a ruled box with "//" or "⊥" strokes left of bbox), check left C0 crop
        if gdt is not None and str(gdt.get("characteristic", "")).lower() == "unknown":
            bx_g, by_g, bw_g, bh_g = [int(v) for v in bbox[:4]]
            c0_w = max(14, int(round(1.15 * max(bh_g, 20))))
            c0_y0 = max(0, by_g - 5)
            c0_y1 = min(gray.shape[0], by_g + bh_g + 5)
            c0_x0 = max(0, bx_g - c0_w - 6)
            c0_x1 = max(c0_x0 + 6, bx_g - 2)
            patch_l = gray[c0_y0:c0_y1, c0_x0:c0_x1]
            if patch_l.size > 0 and patch_l.shape[0] >= 12 and patch_l.shape[1] >= 10:
                p_top = float(np.mean(patch_l[:3, :] < 210))
                p_bot = float(np.mean(patch_l[-3:, :] < 210))
                if p_top >= 0.45 and p_bot >= 0.45:
                    in_c0 = patch_l[3:-3, 2:-2]
                    if in_c0.size > 0 and in_c0.shape[0] >= 6 and in_c0.shape[1] >= 6:
                        d_c0 = in_c0 < 208
                        if int(np.sum(d_c0)) < 6:
                            d_c0 = cv2.adaptiveThreshold(in_c0, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 5) > 0
                        ch_l, cw_l = d_c0.shape
                        t_rm = float(np.max(np.mean(d_c0[: max(2, int(0.32 * ch_l)), :], axis=1)))
                        b_rm = float(np.max(np.mean(d_c0[int(0.68 * ch_l) :, :], axis=1)))
                        m_c = float(np.max(np.mean(d_c0[:, max(0, cw_l // 2 - 6) : min(cw_l, cw_l // 2 + 7)], axis=0)))
                        m_r = float(np.mean(d_c0[int(0.28 * ch_l) : int(0.72 * ch_l), :]))
                        inferred_sym = None
                        if b_rm >= 0.30 and m_c >= 0.34 and t_rm < 0.24:
                            inferred_sym = "⊥"
                        elif t_rm >= 0.32 and b_rm >= 0.32 and m_c < 0.45:
                            inferred_sym = "▱"
                        elif m_r >= 0.10 and b_rm < 0.30 and t_rm < 0.30 and m_c < 0.48:
                            inferred_sym = "//"
                        if inferred_sym and not is_bare_num_3c:
                            up_c = parse_gdt_frame(f"{inferred_sym} {text_gdt_cand}", default_unit=default_unit)
                            if up_c is not None and str(up_c.get("characteristic", "")).lower() != "unknown":
                                gdt = up_c
                                text_gdt_cand = f"{inferred_sym} {text_gdt_cand}"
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
            _enrich_and_append(
                cls="gdt_frame",
                bbox=bbox,
                text=text_gdt_cand,
                conf=min(conf, float(gdt.get("confidence", conf))),
                source=src,
                parsed=gdt,
            )
            continue

        # 3d. Surface finish
        sf_match = _SURFACE_FINISH_RE.search(text)
        if sf_match:
            val_m = re.search(r"(\d+(?:[.,]\d+)?)", sf_match.group(0))
            param_m = re.search(r"(R[aztq]|Sa|Sq|N)", sf_match.group(0), re.I)
            val_sf = float(val_m.group(1).replace(",", ".")) if val_m else None
            parsed_sf = {
                "parameter": param_m.group(1) if param_m else "Ra",
                "value": val_sf,
                "roughness_ra": val_sf,
                "unit": "um",
                "raw_text": text,
            }
            _enrich_and_append(
                cls="surface_finish",
                bbox=bbox,
                text=text,
                conf=conf,
                source=src,
                parsed=parsed_sf,
            )
            continue

        # 3d-tri. Bare roughness value directly beside a hollow equilateral V-triangle OR open V-checkmark -> surface_finish
        norm_ra_txt = text.strip().replace(",", ".")
        has_open_check = (
            norm_ra_txt in _STANDARD_RA_VALUES
            and _detect_open_roughness_checkmark(gray, bbox)
        )
        if (roughness_tris or has_open_check) and re.fullmatch(r"\d+(?:[.,]\d+)?", text):
            try:
                val_tri = float(text.replace(",", "."))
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
                if matched_tri is not None or has_open_check:
                    proc_tok = None
                    if matched_tri is not None:
                        trx, try_, trw, trh = matched_tri["bbox"]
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
                    # Capture adjacent '*' roughness footnote marker if present
                    star_tok = next(
                        (
                            tok for tok in tokens
                            if str(tok.get("text", "")).strip() == "*"
                            and 0.0 <= (tok["bbox"][0] - (bx_r + bw_r)) <= 50.0
                            and abs((tok["bbox"][1] + tok["bbox"][3] / 2.0) - (by_r + bh_r / 2.0)) <= max(24.0, 0.55 * bh_r)
                        ),
                        None,
                    )
                    if star_tok is not None:
                        claimed_bboxes.append([int(v) for v in star_tok["bbox"][:4]])
                    val_str = text.strip().replace(",", ".") if re.fullmatch(r"\d+\.\d+", text.strip().replace(",", ".")) else f"{val_tri:g}"
                    sf_text = f"Ra {val_str} {proc_word}" if proc_word else f"Ra {val_str}"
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
                        **({"note": "*"} if star_tok is not None else {}),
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
        if _is_non_dimension_noise(text) and not allow_chamfer_c:
            continue
        ocr_depth_raw: Optional[str] = None
        if _detect_vector_depth_symbol(gray, bbox, text):
            ocr_depth_raw = text
            text = re.sub(
                r"^(\s*(?:\d+\s*[xX×]\s*)?(?:Ø|ø|⌀|DIA\.?|0\d+(?:[.,]\d+)?))\s*T\s*(?=\d|\.\d)",
                r"\1 ↧ ",
                text,
                count=1,
            )
        pdim = _parse_dimension_with_hole_depth(text, default_unit=default_unit, general_tolerance=gen_tol)
        if pdim is not None:
            if ocr_depth_raw is not None:
                existing_note_d = str(pdim.get("note") or "").strip()
                pdim = {
                    **pdim,
                    "raw_text": ocr_depth_raw,
                    "normalized_text": text.strip(),
                    "ocr_original_text": ocr_depth_raw,
                    "note": "; ".join(
                        part
                        for part in (
                            existing_note_d,
                            "depth ↧ corroborated by vector symbol",
                        )
                        if part
                    ),
                }
            if ocr_minus_raw is not None:
                existing_note = str(pdim.get("note") or "").strip()
                pdim = {
                    **pdim,
                    "confidence": min(float(pdim.get("confidence", conf)), 0.65),
                    "needs_review": True,
                    "note": "; ".join(
                        part
                        for part in (
                            existing_note,
                            "leading OCR minus may be dimension-line artifact; verify value",
                        )
                        if part
                    ),
                    "ocr_original_text": ocr_minus_raw,
                    "ocr_sign_repaired": True,
                }
            text_out = re.sub(r"(?<=[\d°A-Za-z])\s*-\s*$", "", text.strip())
            text_out = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", text_out)
            if pdim.get("type") == "linear" and not pdim.get("is_thickness") and not re.search(
                r"^\s*(?:(?:\d+\s*[xX×]\s*)?[Ø⌀ø∅ΦφR°]|\d+\s*[xX×]\s*R\s*\d)|\bDIA\b", text, re.I
            ):
                if _detect_vector_diameter_symbol(gray, bbox, text=text_out, sub_bboxes=cand.get("_sub_bboxes")):
                    orig_before_dia = str(pdim.get("ocr_original_text") or text_out)
                    text_out = re.sub(
                        r"^(\s*\d+\s*[xX×]\s*)?",
                        lambda m: f"{m.group(1) or ''}Ø",
                        text_out,
                        count=1,
                    )
                    pdim_dia = _parse_dimension_with_hole_depth(text_out, default_unit=default_unit, general_tolerance=gen_tol)
                    if pdim_dia is not None and pdim_dia.get("type") == "diameter":
                        pdim = {
                            **pdim_dia,
                            "ocr_original_text": orig_before_dia,
                            "normalized_text": text_out,
                        }
            if re.search(r"\bQ\s+\d+\s*(?:SF|CBORE|C/?BORE|CSK|C/?SINK)\b", text_out, re.I):
                text_out = re.sub(r"\bQ\s+(?=\d)", "Ø", text_out)
            if pdim.get("type") == "linear" and _detect_angle_degree_callout(
                gray,
                bbox,
                text,
                pdim,
                sub_bboxes=cand.get("_sub_bboxes"),
                nearby_tokens=tokens,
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
                    text_out = f"{text.strip()}°"
                pdim_ang = _parse_dimension_with_hole_depth(text_out, default_unit=default_unit, general_tolerance=gen_tol)
                if pdim_ang is not None and pdim_ang.get("type") == "angle":
                    pdim = pdim_ang
            cls_dim = _map_dimension_type_to_class(pdim)
            _enrich_and_append(
                cls=cls_dim,
                bbox=bbox,
                text=text_out,
                conf=min(conf, float(pdim.get("confidence", conf))),
                source=src,
                parsed=pdim,
            )

    # 3f. Also scan raw tokens for explicit bracketed/half-bracketed duals missed by callout merge, then attach to primary items
    for tok in tokens:
        t_txt = str(tok.get("text", "")).strip()
        if not t_txt:
            continue
        ts_clean = t_txt.strip()
        if not (ts_clean.startswith("[") or (ts_clean.endswith("]") and "[" not in ts_clean and not re.search(r"\s\S+\]$", ts_clean))):
            continue
        t_box = [int(v) for v in tok["bbox"][:4]]
        if _is_in_sheet_border_zone(t_box, ts_clean, gray.shape[:2], sheet_border, views):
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

    # Attach parenthesized inspection qualifier tokens (e.g. "(measured on Ø10)", "(SHAFT)") sitting directly below an item
    for tok in tokens:
        qtxt = str(tok.get("text", "")).strip()
        if not re.fullmatch(r"\([^)]{2,36}\)", qtxt):
            continue
        qbb = [int(v) for v in tok["bbox"][:4]]
        if any(_bbox_contains_center(ex, qbb) for ex in excluded_for_chars) or any(_bbox_contains_center(cb, qbb, pad=2.0) for cb in claimed_bboxes):
            continue
        # Only attach text qualifiers containing letters, not standalone numeric reference dims like "(46,3)"
        if not re.search(r"[A-Za-z]{2,}", qtxt):
            continue
        qcx = qbb[0] + qbb[2] / 2.0
        qy0 = qbb[1]
        best_q_item: Optional[DetectedItem] = None
        best_q_dy = float("inf")
        for it in items:
            if it.in_ignored_view or it.cls in ("balloon", "note", "datum_label", "title_block", "revision_table"):
                continue
            ix_q, iy_q, iw_q, ih_q = it.bbox
            icx_q = ix_q + iw_q / 2.0
            dy_q = qy0 - (iy_q + ih_q)
            qcy_q = qbb[1] + qbb[3] / 2.0
            icy_q = iy_q + ih_q / 2.0
            if -32.0 <= dy_q <= 45.0 and qcy_q > icy_q and abs(qcx - icx_q) <= max(90.0, 0.75 * max(iw_q, qbb[2])):
                if abs(dy_q) < best_q_dy:
                    best_q_dy = abs(dy_q)
                    best_q_item = it
        if best_q_item is not None:
            best_q_item.parsed.setdefault("qualifier", qtxt)
            prev_n = str(best_q_item.parsed.get("note") or "").strip()
            if qtxt not in prev_n:
                best_q_item.parsed["note"] = f"{prev_n}; {qtxt}".strip("; ")
            claimed_bboxes.append(qbb)

    # ------------------------------------------------------------------
    # Pass 4: Notes from Stage 2 `notes_area["numbered_notes"]` & `inner_notes`
    # ------------------------------------------------------------------
    pill_balloons_for_notes = [it for it in items if it.cls == "balloon" and not it.in_ignored_view]
    all_note_entries = (
        list(notes_area.get("numbered_notes") or [])
        + list(inner_notes_area.get("numbered_notes") or [])
        + list(inner_notes_area.get("cjk_notes") or [])
    )
    for note_entry in all_note_entries:
        nb = note_entry.get("bbox")
        ntext = str(note_entry.get("text", "")).strip()
        if not nb or not ntext:
            continue
        bbox = [int(v) for v in nb[:4]]
        if any(_bbox_iou_xywh(bbox, cb) > 0.45 for cb in claimed_bboxes):
            continue
        nx, ny, nw, nh = bbox
        matched_note_pill: Optional[DetectedItem] = None
        best_np_d = float("inf")
        for pb_it in pill_balloons_for_notes:
            bx_p, by_p, bw_p, bh_p = pb_it.bbox
            bcy_p = by_p + bh_p / 2.0
            dx_np = nx - (bx_p + bw_p)
            if -24.0 <= dx_np <= max(200.0, 4.2 * bw_p) and (ny - 14.0) <= bcy_p <= (ny + nh + 14.0):
                if abs(dx_np) < best_np_d:
                    best_np_d = abs(dx_np)
                    matched_note_pill = pb_it
        note_num = matched_note_pill.balloon_number if matched_note_pill is not None else note_entry.get("number")
        note_parsed: dict[str, Any] = {"note_number": note_num, "text": ntext}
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
        if matched_note_pill is not None and "number_inferred_from_sequence" in matched_note_pill.validation_flags:
            if "number_inferred_from_sequence" not in items[-1].validation_flags:
                items[-1].validation_flags.append("number_inferred_from_sequence")
            if "number inferred from sequence" not in items[-1].validation_messages:
                items[-1].validation_messages.append("number inferred from sequence")
            items[-1].needs_review = True

    # Pass 4b: Recover balloon-pointed row notes / prose callouts where the number is inside a pill
    # immediately adjacent (right or left) to an unclaimed multi-line/single-line prose callout
    _p4b_excl_rx = re.compile(
        r"^(?:(?:TOOLING|MINOR|SIGNIFICANT|CRITICAL|KEY|SAFETY)\s*CHARACTERISTICS?|ISOMETRIC\s*VIEW|DETAIL|SECTION|FRONT|TOP|SIDE|SC|CC|[YZ])$",
        re.I,
    )
    balloon_items_snapshot = [it for it in items if it.cls == "balloon" and not it.in_ignored_view]
    for b_it in balloon_items_snapshot:
        bx, by, bw, bh = b_it.bbox
        bcy = by + bh / 2.0
        # Skip if an already-detected non-balloon item sits right beside the balloon with no closer prose words
        close_right_item = next(
            (
                other for other in items
                if other.cls != "balloon"
                and -14.0 <= (other.bbox[0] - (bx + bw)) <= max(125.0, 1.5 * bw)
                and abs((other.bbox[1] + other.bbox[3] / 2.0) - bcy) <= max(20.0, 0.90 * bh)
            ),
            None,
        )
        if close_right_item is not None:
            continue

        def _eligible_prose_tok(t: dict[str, Any]) -> bool:
            tbb = t["bbox"]
            tt = str(t.get("text", "")).strip()
            if not tt or _p4b_excl_rx.fullmatch(tt):
                return False
            if any(_bbox_contains_center(ex, tbb) for ex in excluded_for_chars):
                return False
            b_own = [int(v) for v in b_it.bbox]
            has_alpha2 = bool(re.search(r"[A-Za-z]{2,}", tt))
            if any(
                not (has_alpha2 and list(cb) == b_own) and _bbox_contains_center(cb, tbb, pad=2.0)
                for cb in claimed_bboxes
            ):
                return False
            # Do not exclude alphabetic words merely touching a balloon's leader tail, only numeric/other-balloon digits
            tcx_t = tbb[0] + tbb[2] / 2.0
            tcy_t = tbb[1] + tbb[3] / 2.0
            for ob in balloon_items_snapshot:
                if ob is not b_it and _bbox_contains_center(ob.bbox, tbb, pad=4.0):
                    return False
                if ob is b_it and not re.search(r"[A-Za-z]{2,}", tt):
                    if ob.bbox[0] <= tcx_t <= ob.bbox[0] + ob.bbox[2] and ob.bbox[1] <= tcy_t <= ob.bbox[1] + ob.bbox[3]:
                        return False
            # Skip tiny outer border-zone coordinates
            H_img, W_img = gray.shape[:2]
            if tcx_t < 0.03 * W_img or tcx_t > 0.97 * W_img or tcy_t < 0.03 * H_img or tcy_t > 0.96 * H_img:
                return False
            return True

        all_prose_toks = [t for t in tokens if _eligible_prose_tok(t)]

        def _collect_multiline_prose(anchor_toks: list[dict[str, Any]], col_x0: int, side: str) -> list[dict[str, Any]]:
            if not anchor_toks:
                return []
            lh_est = max(24.0, float(max(t["bbox"][3] for t in anchor_toks)))
            # Exclude tokens already belonging to anchor_toks and constrain horizontal span
            anc_set = {id(t) for t in anchor_toks}
            used_tok_ids: set[int] = set(anc_set)
            cands = [
                t for t in all_prose_toks
                if id(t) not in anc_set
                and (side != "right" or t["bbox"][0] >= col_x0 - max(95.0, 2.0 * lh_est))
                and (side != "left" or (t["bbox"][0] + t["bbox"][2]) <= bx + bw * 0.85)
            ]
            cands.sort(key=lambda t: (t["bbox"][1] + t["bbox"][3] / 2.0, t["bbox"][0]))
            rows: list[list[dict[str, Any]]] = []
            for tk in cands:
                tcy = tk["bbox"][1] + tk["bbox"][3] / 2.0
                if not rows:
                    rows.append([tk])
                    continue
                prev_r = rows[-1]
                prev_cy = sum(x["bbox"][1] + x["bbox"][3] / 2.0 for x in prev_r) / len(prev_r)
                if abs(tcy - prev_cy) <= max(12.0, 0.36 * lh_est):
                    prev_r.append(tk)
                else:
                    rows.append([tk])
            for r in rows:
                r.sort(key=lambda t: t["bbox"][0])

            def _row_segment(r: list[dict[str, Any]], seed_x0: int, seed_x1: int) -> list[dict[str, Any]]:
                near_r = [
                    x for x in r
                    if id(x) not in used_tok_ids
                    and not _p4b_excl_rx.fullmatch(str(x.get("text", "")).strip())
                    and (x["bbox"][0] <= seed_x1 + max(180.0, 4.5 * lh_est))
                    and (x["bbox"][0] + x["bbox"][2] >= seed_x0 - max(95.0, 2.0 * lh_est))
                ]
                near_r.sort(key=lambda t: t["bbox"][0])
                if not near_r:
                    return []
                seg = [near_r[0]]
                cur_e = near_r[0]["bbox"][0] + near_r[0]["bbox"][2]
                for x in near_r[1:]:
                    if x["bbox"][0] - cur_e > max(65.0, 3.2 * lh_est):
                        break
                    seg.append(x)
                    cur_e = max(cur_e, x["bbox"][0] + x["bbox"][2])
                seg_txt = " ".join(str(x.get("text", "")).strip() for x in seg)
                if _p4b_excl_rx.search(seg_txt) or re.search(r"\bCHARACTERISTICS?\b", seg_txt, re.I):
                    return []
                return seg

            chosen_rows: list[list[dict[str, Any]]] = [anchor_toks]
            a_x0 = min(t["bbox"][0] for t in anchor_toks)
            a_x1 = max(t["bbox"][0] + t["bbox"][2] for t in anchor_toks)
            a_cy = sum(t["bbox"][1] + t["bbox"][3] / 2.0 for t in anchor_toks) / len(anchor_toks)

            # Expand UP by row center distance (supports overlapping Pro/E bbox padding)
            up_cy, up_x0, up_x1 = a_cy, a_x0, a_x1
            up_candidates = sorted(
                ((sum(x["bbox"][1] + x["bbox"][3] / 2.0 for x in r) / len(r), r) for r in rows),
                key=lambda pr: pr[0],
                reverse=True,
            )
            for rcy, r in up_candidates:
                if rcy >= up_cy - max(16.0, 0.36 * lh_est):
                    continue
                if (up_cy - rcy) > max(65.0, 1.35 * lh_est):
                    break
                seg = _row_segment(r, up_x0, up_x1)
                if not seg:
                    continue
                rx0 = min(t["bbox"][0] for t in seg)
                rx1 = max(t["bbox"][0] + t["bbox"][2] for t in seg)
                if abs(rx0 - up_x0) > max(85.0, 2.2 * lh_est):
                    continue
                if sum(sum(c.isalpha() for c in str(t.get("text", ""))) for t in seg) < 2:
                    continue
                chosen_rows.insert(0, seg)
                used_tok_ids.update(id(t) for t in seg)
                up_cy, up_x0, up_x1 = rcy, min(up_x0, rx0), max(up_x1, rx1)

            # Expand DOWN by row center distance
            dn_cy, dn_x0, dn_x1 = a_cy, a_x0, a_x1
            dn_candidates = sorted(
                ((sum(x["bbox"][1] + x["bbox"][3] / 2.0 for x in r) / len(r), r) for r in rows),
                key=lambda pr: pr[0],
            )
            for rcy, r in dn_candidates:
                if rcy <= dn_cy + max(16.0, 0.36 * lh_est):
                    continue
                if (rcy - dn_cy) > max(65.0, 1.35 * lh_est):
                    break
                if any(ob is not b_it and abs((ob.bbox[1] + ob.bbox[3] / 2.0) - rcy) <= 0.65 * ob.bbox[3] and abs(ob.bbox[0] - bx) <= 120 for ob in balloon_items_snapshot):
                    break
                seg = _row_segment(r, dn_x0, dn_x1)
                if not seg:
                    continue
                rx0 = min(t["bbox"][0] for t in seg)
                rx1 = max(t["bbox"][0] + t["bbox"][2] for t in seg)
                if abs(rx0 - dn_x0) > max(85.0, 2.2 * lh_est):
                    continue
                if sum(sum(c.isalpha() for c in str(t.get("text", ""))) for t in seg) < 2:
                    continue
                chosen_rows.append(seg)
                used_tok_ids.update(id(t) for t in seg)
                dn_cy, dn_x0, dn_x1 = rcy, min(dn_x0, rx0), max(dn_x1, rx1)

            return [t for r in chosen_rows for t in r]

        # Try RIGHT of balloon first (tight single-line y-band so multi-line rows don't interleave)
        chained: list[dict[str, Any]] = []
        row_right = [
            t for t in all_prose_toks
            if (bx + bw - 6.0) <= t["bbox"][0]
            and abs((t["bbox"][1] + t["bbox"][3] / 2.0) - bcy) <= max(14.0, 0.40 * bh)
        ]
        if row_right:
            row_right.sort(key=lambda t: t["bbox"][0])
            if (row_right[0]["bbox"][0] - (bx + bw)) <= max(125.0, 2.8 * bw):
                anchor_seg = [row_right[0]]
                cur_x1 = row_right[0]["bbox"][0] + row_right[0]["bbox"][2]
                for rt in row_right[1:]:
                    if rt["bbox"][0] - cur_x1 > max(65.0, 3.2 * bh):
                        break
                    if any(
                        ob.cls == "balloon"
                        and abs((ob.bbox[1] + ob.bbox[3] / 2.0) - bcy) <= max(18.0, 0.85 * bh)
                        and cur_x1 - 4.0 <= ob.bbox[0] <= rt["bbox"][0] + 4.0
                        for ob in balloon_items_snapshot
                    ):
                        break
                    anchor_seg.append(rt)
                    cur_x1 = max(cur_x1, rt["bbox"][0] + rt["bbox"][2])
                if sum(ch.isalpha() for ch in " ".join(str(t.get("text", "")) for t in anchor_seg)) >= 4:
                    chained = _collect_multiline_prose(anchor_seg, anchor_seg[0]["bbox"][0], "right")

        # Fallback: check immediately LEFT of balloon if no right prose matched and no right non-balloon item exists within 2.0*bw
        if not chained:
            has_any_near_right = any(
                other.cls != "balloon"
                and -14.0 <= (other.bbox[0] - (bx + bw)) <= max(200.0, 2.2 * bw)
                and abs((other.bbox[1] + other.bbox[3] / 2.0) - bcy) <= max(20.0, 0.90 * bh)
                for other in items
            )
            if not has_any_near_right:
                row_left = [
                    t for t in all_prose_toks
                    if (t["bbox"][0] + t["bbox"][2]) <= (bx + 0.45 * bw)
                    and t["bbox"][0] < bx + 30.0
                    and abs((t["bbox"][1] + t["bbox"][3] / 2.0) - bcy) <= max(14.0, 0.40 * bh)
                ]
                if row_left:
                    row_left.sort(key=lambda t: t["bbox"][0] + t["bbox"][2], reverse=True)
                    if (bx - (row_left[0]["bbox"][0] + row_left[0]["bbox"][2])) <= max(110.0, 1.5 * bw):
                        anchor_left = [row_left[0]]
                        cur_x0 = row_left[0]["bbox"][0]
                        for lt in row_left[1:]:
                            if cur_x0 - (lt["bbox"][0] + lt["bbox"][2]) > max(65.0, 3.2 * bh):
                                break
                            anchor_left.insert(0, lt)
                            cur_x0 = min(cur_x0, lt["bbox"][0])
                        if sum(ch.isalpha() for ch in " ".join(str(t.get("text", "")) for t in anchor_left)) >= 4:
                            chained = _collect_multiline_prose(anchor_left, anchor_left[0]["bbox"][0], "left")

        if not chained:
            continue
        line_txt = " ".join(str(t.get("text", "")).strip() for t in chained if str(t.get("text", "")).strip()).strip()
        line_txt = re.sub(r"^\s*(?:GENERAL\s+)?NOTES\s*[:.]?\s*", "", line_txt, flags=re.I).strip()
        if sum(ch.isalpha() for ch in line_txt) >= 4:
            nx0 = min(t["bbox"][0] for t in chained)
            ny0 = min(t["bbox"][1] for t in chained)
            nx1 = max(t["bbox"][0] + t["bbox"][2] for t in chained)
            ny1 = max(t["bbox"][1] + t["bbox"][3] for t in chained)
            nb_box = [int(nx0), int(ny0), max(4, int(nx1 - nx0)), max(4, int(ny1 - ny0))]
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

    # Generic safeguard: a view carrying >= 2 real parsed dimension/GD&T/finish callouts is never ignored as "undimensioned oblique"
    view_callout_counts: dict[Any, int] = {}
    for it in items:
        if it.view_id is None:
            continue
        if it.cls in ("balloon", "note", "datum_label", "title_block", "revision_table"):
            continue
        if not it.parsed:
            continue
        if it.cls in ("gdt_frame", "surface_finish") or it.parsed.get("nominal") is not None:
            view_callout_counts[it.view_id] = view_callout_counts.get(it.view_id, 0) + 1

    unignored_view_labels: dict[Any, str] = {}
    for v in layout.get("views") or []:
        vid = v.get("id")
        if v.get("ignore_for_inspection") and view_callout_counts.get(vid, 0) >= 2:
            v["ignore_for_inspection"] = False
            reason_l = str(v.get("ignore_reason") or "").lower()
            lbl_l = str(v.get("label") or "").lower()
            if v.get("view_type") == "isometric" and ("auto-detected" in lbl_l or "oblique" in reason_l or not reason_l):
                v["view_type"] = "view"
                v["label"] = f"View {vid}"
            v["ignore_reason"] = None
            unignored_view_labels[vid] = str(v.get("label") or f"View {vid}")

    if unignored_view_labels:
        for it in items:
            if it.view_id in unignored_view_labels:
                it.in_ignored_view = False
                it.view_label = unignored_view_labels[it.view_id]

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
                    n_vid, n_vlbl, n_iso = _assign_view(it.bbox, views, gray=gray)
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
            u_src = "rule_dxf" if ub.get("source") == "dxf" else ("rule_pdf" if ub.get("source") == "pymupdf" else "rule_ocr")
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
