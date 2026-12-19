"""Stage 5 feedback persistence in YOLO object-detection format under `/feedback/`.

Stores every user review correction (edit, add, delete) with:
- Cropped region PNG in `feedback/images/<id>.png`
- Normalized YOLO label `.txt` in `feedback/labels/<id>.txt` (`class_id cx cy w h`)
- Full structured correction audit JSON in `feedback/records/<id>.json`
- Up-to-date `feedback/classes.txt` and `feedback/data.yaml` matching `DETECTION_CLASSES`
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

from inspection.detect import DETECTION_CLASSES

logger = logging.getLogger(__name__)

CLASS_TO_ID: dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(DETECTION_CLASSES)}

# Map UI report `type` strings or canonical classes back onto `DETECTION_CLASSES`
_TYPE_TO_CLASS: dict[str, str] = {
    "linear": "linear_dim",
    "depth": "linear_dim",
    "linear_dim": "linear_dim",
    "diameter": "diameter_dim",
    "diameter_dim": "diameter_dim",
    "radius": "radius_dim",
    "radius_dim": "radius_dim",
    "angle": "angle_dim",
    "angle_dim": "angle_dim",
    "chamfer": "chamfer_dim",
    "chamfer_dim": "chamfer_dim",
    "gdt": "gdt_frame",
    "gdt_frame": "gdt_frame",
    "datum": "datum_label",
    "datum_label": "datum_label",
    "balloon": "balloon",
    "surface_finish": "surface_finish",
    "note": "note",
}


def default_feedback_dir() -> Path:
    env_dir = os.getenv("FEEDBACK_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent.parent / "feedback"


def resolve_detection_class(cls_or_type: str | None) -> str:
    raw = str(cls_or_type or "").strip().lower()
    if raw.startswith("gdt:"):
        return "gdt_frame"
    return _TYPE_TO_CLASS.get(raw, "linear_dim")


def ensure_feedback_dataset(feedback_dir: str | Path | None = None) -> Path:
    """Create `/feedback/` YOLO dataset scaffolding (`images/`, `labels/`, `classes.txt`, `data.yaml`)."""
    root = Path(feedback_dir) if feedback_dir else default_feedback_dir()
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    (root / "records").mkdir(parents=True, exist_ok=True)

    classes_txt = root / "classes.txt"
    classes_txt.write_text("\n".join(DETECTION_CLASSES) + "\n", encoding="utf-8")

    names_lines = "\n".join(f"  {idx}: {cls_name}" for idx, cls_name in enumerate(DETECTION_CLASSES))
    yaml_content = (
        f"path: {root.resolve().as_posix()}\n"
        f"train: images\n"
        f"val: images\n"
        f"nc: {len(DETECTION_CLASSES)}\n"
        f"names:\n"
        f"{names_lines}\n"
    )
    (root / "data.yaml").write_text(yaml_content, encoding="utf-8")
    return root


def _compute_padded_crop_and_yolo_box(
    sheet_shape: tuple[int, int],
    bbox_xywh: Sequence[float],
) -> tuple[tuple[int, int, int, int], tuple[float, float, float, float]]:
    """Compute a padded context crop `[x0, y0, x1, y1]` and normalized YOLO `(cx, cy, bw, bh)`."""
    h, w = sheet_shape
    bx, by, bw, bh = [float(v) for v in bbox_xywh[:4]]
    bx = max(0.0, min(float(w - 2), bx))
    by = max(0.0, min(float(h - 2), by))
    bw = max(4.0, min(float(w) - bx, bw))
    bh = max(4.0, min(float(h) - by, bh))

    pad_x = max(24.0, 0.45 * bw)
    pad_y = max(24.0, 0.65 * bh)
    x0 = max(0, int(round(bx - pad_x)))
    y0 = max(0, int(round(by - pad_y)))
    x1 = min(w, int(round(bx + bw + pad_x)))
    y1 = min(h, int(round(by + bh + pad_y)))

    crop_w = max(1, x1 - x0)
    crop_h = max(1, y1 - y0)

    cx_norm = ((bx - x0) + bw / 2.0) / float(crop_w)
    cy_norm = ((by - y0) + bh / 2.0) / float(crop_h)
    w_norm = bw / float(crop_w)
    h_norm = bh / float(crop_h)

    cx_norm = max(0.0, min(1.0, cx_norm))
    cy_norm = max(0.0, min(1.0, cy_norm))
    w_norm = max(0.001, min(1.0, w_norm))
    h_norm = max(0.001, min(1.0, h_norm))
    return (x0, y0, x1, y1), (cx_norm, cy_norm, w_norm, h_norm)


def save_correction(
    image: np.ndarray | str | Path | None,
    *,
    action: str,  # "edit" | "add" | "delete"
    corrected_values: dict[str, Any],
    old_values: dict[str, Any] | None = None,
    bbox: Sequence[float] | None = None,
    corrected_class: str | None = None,
    old_class: str | None = None,
    drawing_name: str = "",
    project_id: str = "",
    feedback_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Persist a single user review correction (crop + YOLO `.txt` label + values JSON)."""
    root = ensure_feedback_dataset(feedback_dir)
    corr_id = f"fb_{dt.datetime.now(dt.timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"

    img_arr: Optional[np.ndarray] = None
    if isinstance(image, (str, Path)) and Path(image).is_file():
        img_arr = cv2.imread(str(image))
    elif isinstance(image, np.ndarray) and image.size > 0:
        img_arr = image

    canon_new_cls = resolve_detection_class(
        corrected_class or corrected_values.get("cls") or corrected_values.get("type")
    )
    class_id = CLASS_TO_ID[canon_new_cls]

    crop_path: Optional[Path] = None
    label_path: Optional[Path] = None
    yolo_line = ""
    crop_rect: Optional[list[int]] = None

    valid_bbox = bbox is not None and len(bbox) >= 4 and float(bbox[2]) > 1 and float(bbox[3]) > 1
    if img_arr is not None and valid_bbox:
        h, w = img_arr.shape[:2]
        (x0, y0, x1, y1), (cx_n, cy_n, w_n, h_n) = _compute_padded_crop_and_yolo_box((h, w), bbox)  # type: ignore[arg-type]
        crop = img_arr[y0:y1, x0:x1]
        if crop.size > 0:
            crop_path = root / "images" / f"{corr_id}.png"
            label_path = root / "labels" / f"{corr_id}.txt"
            cv2.imwrite(str(crop_path), crop)
            crop_rect = [x0, y0, x1 - x0, y1 - y0]
            if action == "delete":
                # Empty label file marks this false positive as a negative sample in YOLO
                label_path.write_text("", encoding="utf-8")
                yolo_line = ""
            else:
                yolo_line = f"{class_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f}"
                label_path.write_text(yolo_line + "\n", encoding="utf-8")

    record = {
        "correction_id": corr_id,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "project_id": project_id,
        "drawing_name": drawing_name,
        "action": action,
        "old_class": resolve_detection_class(old_class) if old_class else None,
        "corrected_class": canon_new_cls,
        "class_id": class_id,
        "bbox_sheet_xywh": [int(round(v)) for v in bbox[:4]] if valid_bbox else None,
        "crop_rect_xywh": crop_rect,
        "yolo_label": yolo_line,
        "crop_image_path": str(crop_path) if crop_path else None,
        "yolo_label_path": str(label_path) if label_path else None,
        "old_values": old_values or {},
        "corrected_values": corrected_values,
    }
    record_path = root / "records" / f"{corr_id}.json"
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    record["record_path"] = str(record_path)
    return record


def list_feedback_records(feedback_dir: str | Path | None = None, limit: int = 100) -> dict[str, Any]:
    """Summarize stored feedback corrections and YOLO samples."""
    root = Path(feedback_dir) if feedback_dir else default_feedback_dir()
    if not root.exists():
        return {"feedback_dir": str(root), "total_records": 0, "yolo_images": 0, "yolo_labels": 0, "records": []}
    rec_files = sorted((root / "records").glob("*.json"), reverse=True)
    records = []
    for rf in rec_files[:limit]:
        try:
            records.append(json.loads(rf.read_text(encoding="utf-8")))
        except Exception:
            pass
    img_count = len(list((root / "images").glob("*.*"))) if (root / "images").exists() else 0
    lbl_count = len(list((root / "labels").glob("*.txt"))) if (root / "labels").exists() else 0
    return {
        "feedback_dir": str(root),
        "data_yaml": str(root / "data.yaml") if (root / "data.yaml").exists() else None,
        "total_records": len(rec_files),
        "yolo_images": img_count,
        "yolo_labels": lbl_count,
        "records": records,
    }


def export_confirmed_vlm_correction(
    image: np.ndarray | str | Path | None,
    *,
    item: dict[str, Any],
    confirmed_by: str = "human+vlm",
    drawing_name: str = "",
    project_id: str = "",
    feedback_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Export a human/VLM-confirmed correction (e.g., Ø, GD&T frame, stacked tolerance)
    into the YOLO training dataset under `/feedback/` for model distillation."""
    parsed = item.get("parsed") or {}
    prov = item.get("ai_provenance") or parsed.get("ai_provenance") or {}
    txt = str(item.get("text") or "").strip()
    tags: list[str] = []
    if "Ø" in txt or "⌀" in txt or item.get("cls") == "diameter_dim":
        tags.append("diameter_symbol")
    if item.get("cls") == "gdt_frame" or "gdt" in str(parsed.get("kind") or "").lower():
        tags.append("gdt_frame")
    if parsed.get("tol_plus") is not None and parsed.get("tol_minus") is not None:
        tags.append("stacked_tolerance")

    return save_correction(
        image,
        action="edit",
        corrected_values={
            "text": txt,
            "parsed": parsed,
            "confirmed_by": confirmed_by,
            "distillation_tags": tags,
            "ai_provenance": prov,
        },
        old_values={"ocr_reading": prov.get("ocr_reading")} if prov.get("ocr_reading") else None,
        bbox=item.get("bbox"),
        corrected_class=item.get("cls"),
        drawing_name=drawing_name,
        project_id=project_id,
        feedback_dir=feedback_dir,
    )


__all__ = [
    "CLASS_TO_ID",
    "default_feedback_dir",
    "resolve_detection_class",
    "ensure_feedback_dataset",
    "save_correction",
    "export_confirmed_vlm_correction",
    "list_feedback_records",
]
