"""FastAPI router for Stage 5 Interactive Inspection Review & YOLO Feedback Loop."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import DrawingProject, get_db
from app.modules.drawing_to_3d import services
from inspection.associate import associate_characteristics
from inspection.build3d import build_solid_from_features
from inspection.detect import detect_items
from inspection.features import (
    extract_features,
    parse_table_characteristic_text,
    refresh_edited_feature_spec,
)
from inspection.feedback import list_feedback_records, resolve_detection_class, save_correction
from inspection.ingest import _run_rapidocr, ingest_drawing, merge_nearby_tokens
from inspection.layout import analyze_layout
from inspection.parser import parse_dimension, parse_gdt_frame
from inspection.report import build_report_rows, generate_inspection_reports
from inspection.validate import render_debug_overlay, validate_items
from inspection.validate3d import validate_3d_model
from inspection.views import analyze_views

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/inspection", tags=["inspection-report"])


def _project_or_404(db: Session, pid: str) -> DrawingProject:
    proj = db.get(DrawingProject, pid)
    if not proj:
        raise HTTPException(status_code=404, detail="Drawing project not found")
    return proj


def _inspection_dir(pid: str) -> Path:
    d = services.OUTPUTS / pid / "inspection"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _namespace_page_state(page_state: dict[str, Any], page_num: int, namespace: bool) -> dict[str, Any]:
    state = copy.deepcopy(page_state)
    layout = state.get("layout") or {}
    views = list(layout.get("views") or [])
    view_ids = {
        str(view.get("id")): f"p{page_num}_{view.get('id')}"
        for view in views
        if view.get("id") is not None
    } if namespace else {}
    validated = state.get("validated") or {}
    all_items = list(validated.get("all_items") or [])
    item_ids = {
        str(item.get("id")): f"p{page_num}_{item.get('id')}"
        for item in all_items
        if item.get("id") is not None
    } if namespace else {}

    def update_item(item: dict[str, Any]) -> None:
        if item.get("id") is not None:
            item["id"] = item_ids.get(str(item["id"]), item["id"])
        if item.get("view_id") is not None:
            item["view_id"] = view_ids.get(str(item["view_id"]), item["view_id"])
        if item.get("linked_to_id") is not None:
            item["linked_to_id"] = item_ids.get(str(item["linked_to_id"]), item["linked_to_id"])
        item["page"] = page_num

    for view in views:
        old_id = view.get("id")
        if old_id is not None:
            view["id"] = view_ids.get(str(old_id), old_id)
        view["page"] = page_num
        for link in view.get("linked_views") or []:
            linked_id = link.get("view_id")
            if linked_id is not None:
                link["view_id"] = view_ids.get(str(linked_id), linked_id)

    for item in state.get("detected_items") or []:
        update_item(item)
    for key in ("characteristics", "reference_items", "balloons", "datum_links", "notes", "all_items"):
        for item in validated.get(key) or []:
            update_item(item)
    state["page"] = page_num
    state["layout"] = layout
    state["validated"] = validated
    for key in ("tokens", "ocr_callouts"):
        for token in state.get(key) or []:
            token["page"] = page_num
    return state


def _combine_page_states(page_states: list[dict[str, Any]]) -> dict[str, Any]:
    if not page_states:
        raise ValueError("At least one processed drawing page is required")
    page_states.sort(key=lambda page: int(page.get("page") or 1))
    first = page_states[0]
    layout = copy.deepcopy(first.get("layout") or {})
    layout["views"] = [
        view
        for page in page_states
        for view in (page.get("layout") or {}).get("views", [])
    ]
    validated = copy.deepcopy(first.get("validated") or {})
    list_keys = ("characteristics", "reference_items", "balloons", "datum_links", "notes", "all_items")
    for key in list_keys:
        validated[key] = [
            item
            for page in page_states
            for item in (page.get("validated") or {}).get(key, [])
        ]

    flag_counts: dict[str, int] = {}
    missing_balloons: list[Any] = []
    sequence_warnings: list[str] = []
    total_items = 0
    review_count = 0
    confidence_weighted = 0.0
    completeness_pages: list[dict[str, Any]] = []
    numeric_completeness_keys = (
        "items_detected", "body_digit_tokens", "digit_tokens_total", "digit_tokens_claimed",
        "unclaimed_digit_tokens", "body_digit_tokens_total", "body_unclaimed_digit_tokens",
        "drawing_ink_pixels", "unexplained_ink_pixels", "unexplained_ink_components",
    )
    completeness: dict[str, Any] = {key: 0 for key in numeric_completeness_keys}
    for page in page_states:
        page_val = page.get("validated") or {}
        summary = page_val.get("validation_summary") or {}
        total_items += int(summary.get("total_items") or 0)
        review_count += int(summary.get("needs_review_count") or 0)
        confidence_weighted += float(summary.get("overall_confidence") or 0.0) * max(1, int(summary.get("total_items") or 0))
        for flag, count in (summary.get("flag_counts") or {}).items():
            flag_counts[flag] = flag_counts.get(flag, 0) + int(count)
        missing_balloons.extend(page_val.get("missing_balloons") or [])
        sequence_warnings.extend(
            f"Sheet {page.get('page', 1)}: {warning}"
            for warning in page_val.get("balloon_sequence_warnings") or []
        )
        comp = page_val.get("completeness") or {}
        completeness_pages.append({"page": page.get("page", 1), **comp})
        for key in numeric_completeness_keys:
            completeness[key] += int(comp.get(key) or 0)
        for key in ("unread_image_coverage", "embedded_image_coverage", "unexplained_ink_ratio"):
            completeness[key] = max(float(completeness.get(key) or 0.0), float(comp.get(key) or 0.0))
        completeness["image_content_not_read"] = bool(completeness.get("image_content_not_read")) or bool(comp.get("image_content_not_read"))
        completeness["possibly_incomplete"] = bool(completeness.get("possibly_incomplete")) or bool(comp.get("possibly_incomplete"))
    digit_total = completeness["digit_tokens_total"]
    completeness["unclaimed_ratio"] = completeness["unclaimed_digit_tokens"] / digit_total if digit_total else 0.0
    completeness["ratio"] = completeness["unclaimed_ratio"]
    completeness["pages"] = completeness_pages
    if completeness["image_content_not_read"]:
        completeness["status"] = "image content not read"
    elif completeness["possibly_incomplete"]:
        completeness["status"] = "possibly incomplete"
    else:
        completeness["status"] = "ok"
    validated["completeness"] = completeness
    validated["missing_balloons"] = sorted(set(missing_balloons), key=lambda value: str(value))
    validated["balloon_sequence_warnings"] = sequence_warnings
    validated["validation_summary"] = {
        "total_items": total_items,
        "needs_review_count": review_count,
        "flag_counts": flag_counts,
        "missing_balloons": validated["missing_balloons"],
        "balloon_sequence_warnings": sequence_warnings,
        "overall_confidence": confidence_weighted / max(1, total_items),
        "overall_confidence_pct": int(round(100.0 * confidence_weighted / max(1, total_items))),
        "completeness": completeness,
    }

    drawing_info = copy.deepcopy(first.get("drawing_info") or {})
    drawing_info["page_count"] = len(page_states)
    drawing_info["pages"] = [
        {
            "page": page.get("page", 1),
            "width": (page.get("drawing_info") or {}).get("width"),
            "height": (page.get("drawing_info") or {}).get("height"),
            "ocr_engine": (page.get("drawing_info") or {}).get("ocr_engine"),
            "has_text_layer": (page.get("drawing_info") or {}).get("has_text_layer"),
            "page_kind": (page.get("drawing_info") or {}).get("page_kind"),
            "embedded_image_coverage": (page.get("drawing_info") or {}).get("embedded_image_coverage", 0.0),
        }
        for page in page_states
    ]
    drawing_info["completeness"] = completeness
    drawing_info["ocr_image_callout_count"] = sum(
        int((page.get("drawing_info") or {}).get("ocr_image_callout_count") or 0)
        for page in page_states
    )
    drawing_info["embedded_images"] = [
        {"page": page.get("page", 1), **image}
        for page in page_states
        for image in (page.get("drawing_info") or {}).get("embedded_images") or []
    ]

    return {
        **first,
        "layout": layout,
        "validated": validated,
        "tokens": [token for page in page_states for token in (page.get("tokens") or [])],
        "ocr_callouts": [token for page in page_states for token in (page.get("ocr_callouts") or [])],
        "detected_items": [item for page in page_states for item in (page.get("detected_items") or [])],
        "drawing_info": drawing_info,
        "pages": page_states,
    }


def _source_image_for_page(data: dict[str, Any], page_num: int, *, color: bool = True) -> Path:
    page_state = next(
        (page for page in data.get("pages") or [] if int(page.get("page") or 1) == int(page_num)),
        None,
    )
    path_key = "color_path" if color else "gray_path"
    page_path = Path(page_state[path_key]) if page_state and page_state.get(path_key) else None
    if page_path and page_path.is_file():
        return page_path
    out_dir = _inspection_dir(str(data.get("project_id") or ""))
    fallback = out_dir / ("sheet_color.png" if color else "sheet_gray.png")
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"Inspection image for sheet {page_num} is unavailable")


def _read_color_page(src_file: Path, page_num: int, width: int, height: int) -> np.ndarray:
    ext = src_file.suffix.lower()
    if ext == ".pdf":
        import pymupdf

        with pymupdf.open(str(src_file)) as document:
            page = document.load_page(page_num - 1)
            rect = page.rect
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(width / rect.width, height / rect.height),
                colorspace=pymupdf.csRGB,
                alpha=False,
            )
            rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height, pixmap.width, pixmap.n
            )
        if rgb.shape[:2] != (height, width):
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if ext in {".tif", ".tiff"}:
        from PIL import Image

        with Image.open(src_file) as image:
            image.seek(page_num - 1)
            rgb = np.asarray(image.convert("RGB"))
        if rgb.shape[:2] != (height, width):
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if page_num == 1:
        color = cv2.imread(str(src_file))
        if color is not None:
            if color.shape[:2] != (height, width):
                color = cv2.resize(color, (width, height), interpolation=cv2.INTER_AREA)
            return color
    raise FileNotFoundError(f"Color image for drawing sheet {page_num} is unavailable")


def _replace_validated_pages(
    data: dict[str, Any],
    associated: dict[str, Any],
) -> dict[str, Any]:
    page_states = data.get("pages") or []
    if not page_states:
        layout = data.get("layout") or {}
        data["validated"] = validate_items(
            associated,
            layout,
            tokens=data.get("tokens"),
            completeness=(data.get("drawing_info") or {}).get("completeness"),
        )
        return data

    updated_pages = []
    for page_state in page_states:
        page_num = int(page_state.get("page") or 1)
        local_assoc = {
            key: [
                item for item in associated.get(key) or []
                if int(item.get("page") or 1) == page_num
            ]
            for key in ("characteristics", "reference_items", "balloons", "datum_links", "notes", "all_items")
        }
        local_assoc["has_existing_balloons"] = bool(
            (page_state.get("validated") or {}).get("has_existing_balloons")
        )
        local_assoc["missing_balloons"] = (page_state.get("validated") or {}).get("missing_balloons") or []
        local_assoc["balloon_sequence_warnings"] = (
            page_state.get("validated") or {}
        ).get("balloon_sequence_warnings") or []
        page_state["validated"] = validate_items(
            local_assoc,
            page_state.get("layout") or {},
            tokens=page_state.get("tokens") or [],
            completeness=(page_state.get("drawing_info") or {}).get("completeness"),
        )
        updated_pages.append(page_state)

    merged = _combine_page_states(updated_pages)
    for key in ("project_id", "drawing_name", "settings"):
        if key in data:
            merged[key] = data[key]
    merged["drawing_info"]["pipeline_version"] = _INSPECTION_PIPELINE_VERSION
    return merged


def _reassociate_pages(
    data: dict[str, Any],
    *,
    numbering_order: str,
    unballooned_dimensions: str,
) -> dict[str, Any]:
    page_states = data.get("pages") or []
    if not page_states:
        return data
    for page_state in page_states:
        gray_path = Path(page_state.get("gray_path") or "")
        gray = cv2.imread(str(gray_path), cv2.IMREAD_GRAYSCALE) if gray_path.is_file() else None
        if gray is None:
            raise FileNotFoundError(f"Inspection raster for sheet {page_state.get('page', 1)} is unavailable")
        comp = (page_state.get("drawing_info") or {}).get("completeness")
        assoc = associate_characteristics(
            gray,
            page_state.get("detected_items") or [],
            page_state.get("layout") or {},
            completeness=comp,
            numbering_order=numbering_order,
            unballooned_dimensions=unballooned_dimensions,
        )
        page_state["validated"] = validate_items(
            assoc,
            page_state.get("layout") or {},
            completeness=comp,
            tokens=page_state.get("tokens") or [],
        )
    merged = _combine_page_states(page_states)
    for key in ("project_id", "drawing_name", "settings"):
        if key in data:
            merged[key] = data[key]
    merged["drawing_info"]["pipeline_version"] = _INSPECTION_PIPELINE_VERSION
    return merged


def _resolve_project_drawing_file(p: DrawingProject) -> Path:
    folder = services.get_project_folder(p)
    for cand in sorted(folder.glob("original.*")):
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    if p.original_file and Path(p.original_file).is_file():
        return Path(p.original_file)
    for name in ("preview.png", "enhanced.png", "page_1.png", "annotated.png"):
        cand = folder / name
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    raise HTTPException(status_code=404, detail="Drawing source image/PDF not found for project")


_PROJECT_LOCKS_GUARD = threading.Lock()
_PROJECT_LOCKS: dict[str, threading.RLock] = {}


def _project_lock(pid: str) -> threading.RLock:
    with _PROJECT_LOCKS_GUARD:
        lock = _PROJECT_LOCKS.get(pid)
        if lock is None:
            lock = threading.RLock()
            _PROJECT_LOCKS[pid] = lock
        return lock


def _atomic_replace(src: Path, dst: Path, retries: int = 8) -> None:
    """Replace destination file with short backoff for transient Windows file locks."""
    for attempt in range(retries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(0.03 * (attempt + 1))


def _atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(text, encoding=encoding)
        _atomic_replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_ocr_readings(
    data: dict[str, Any],
    validated: dict[str, Any],
) -> list[dict[str, Any]]:
    if data.get("pages"):
        return [
            reading
            for page in data["pages"]
            for reading in _build_ocr_readings(page, page.get("validated") or {})
        ]
    callouts = data.get("ocr_callouts")
    if not isinstance(callouts, list) or not callouts:
        callouts = merge_nearby_tokens(data.get("tokens") or [])

    layout = data.get("layout") if isinstance(data.get("layout"), dict) else {}
    administrative_boxes: list[list[float]] = []
    sheet_margin_boxes: list[list[float]] = []
    sheet_border = layout.get("sheet_border")
    if isinstance(sheet_border, (list, tuple)) and len(sheet_border) >= 4:
        try:
            sx, sy, sw, sh = [float(v) for v in sheet_border[:4]]
            if sw > 0 and sh > 0:
                pad_x = max(12.0, 0.035 * sw)
                pad_y = max(12.0, 0.035 * sh)
                sheet_margin_boxes.extend(
                    [
                        [sx, sy, sw, pad_y],
                        [sx, sy + sh - pad_y, sw, pad_y],
                        [sx, sy, pad_x, sh],
                        [sx + sw - pad_x, sy, pad_x, sh],
                    ]
                )
        except (TypeError, ValueError):
            pass

    for region_name in (
        "title_block",
        "revision_table",
        "part_table",
        "legend",
        "notes_area",
        "inner_title_block",
        "inner_revision",
        "inner_legend",
        "inner_notes",
    ):
        region = layout.get(region_name)
        if not isinstance(region, dict):
            continue
        bbox = region.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
            try:
                administrative_boxes.append([float(v) for v in bbox[:4]])
            except (TypeError, ValueError):
                continue

    items = list(validated.get("all_items") or [])
    readings: list[dict[str, Any]] = []
    for callout in callouts:
        text = str(callout.get("text") or "").strip()
        bbox = callout.get("bbox")
        if not text or not re.search(r"\d", text) or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        try:
            x, y, width, height = [int(round(float(value))) for value in bbox[:4]]
        except (TypeError, ValueError):
            continue
        if width <= 0 or height <= 0:
            continue
        cx, cy = x + width / 2.0, y + height / 2.0
        if any(
            bx <= cx <= bx + bw and by <= cy <= by + bh
            for bx, by, bw, bh in administrative_boxes
        ):
            continue
        if any(
            bx <= cx <= bx + bw and by <= cy <= by + bh
            for bx, by, bw, bh in sheet_margin_boxes
        ):
            continue

        callout_area = float(width * height)
        best_match: dict[str, Any] | None = None
        best_overlap = 0.0
        for item in items:
            if item.get("page", 1) != callout.get("page", 1):
                continue
            if item.get("in_ignored_view"):
                continue
            item_bbox = item.get("bbox")
            if not isinstance(item_bbox, (list, tuple)) or len(item_bbox) < 4:
                continue
            try:
                ix, iy, iw, ih = [float(value) for value in item_bbox[:4]]
            except (TypeError, ValueError):
                continue
            if iw <= 0 or ih <= 0:
                continue
            ix1, iy1 = max(x, ix), max(y, iy)
            ix2, iy2 = min(x + width, ix + iw), min(y + height, iy + ih)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            overlap = intersection / min(callout_area, iw * ih)
            if overlap >= 0.6 and overlap > best_overlap:
                best_match = item
                best_overlap = overlap

        confidence = callout.get("confidence", 0.0)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.0
        if best_match is None:
            continue
        elif confidence < 0.7 or best_match.get("needs_review"):
            status = "needs_review"
            messages = best_match.get("validation_messages") or []
            review_reason = "; ".join(str(message) for message in messages) or "Confirm this OCR value against the drawing."
        else:
            status = "recognized"
            review_reason = ""

        readings.append(
            {
                "id": f"ocr_{len(readings) + 1:04d}",
                "text": text,
                "bbox": [x, y, width, height],
                "confidence": round(confidence, 4),
                "source": str(callout.get("source") or "unknown"),
                "status": status,
                "review_reason": review_reason,
                "matched_item_id": best_match.get("id") if best_match else None,
                "matched_class": best_match.get("cls") if best_match else None,
                "matched_item_needs_review": bool(best_match and best_match.get("needs_review")),
                "page": int(callout.get("page") or 1),
            }
        )

    readings.sort(key=lambda reading: (reading.get("page", 1), reading["bbox"][1], reading["bbox"][0]))
    return readings


def _render_and_save_reports(
    pid: str,
    p: DrawingProject,
    state_data: dict[str, Any],
    *,
    rotational_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with _project_lock(pid):
        out_dir = _inspection_dir(pid)
        sheet_path = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
        val_result = state_data["validated"]
        layout = state_data["layout"]
        drawing_info = state_data.get("drawing_info") or {}
        if rotational_profile is None:
            rotational_profile = state_data.get("rotational_profile")
        if rotational_profile is None:
            stage3d_cache = out_dir / "stage6_to_8.json"
            if stage3d_cache.is_file():
                try:
                    cached_3d = json.loads(stage3d_cache.read_text(encoding="utf-8"))
                    rotational_profile = (
                        (cached_3d.get("validation3d") or {}).get("rotational_profile")
                        or (cached_3d.get("feature_spec") or {}).get("rotational_profile")
                    )
                except Exception:
                    rotational_profile = None

        overlay_path = out_dir / "overlay.png"
        page_states = state_data.get("pages") or []
        if page_states:
            for page_state in page_states:
                page_num = int(page_state.get("page") or 1)
                page_gray_path = Path(page_state.get("gray_path") or "")
                page_gray = cv2.imread(str(page_gray_path), cv2.IMREAD_GRAYSCALE) if page_gray_path.is_file() else None
                if page_gray is None:
                    raise FileNotFoundError(f"Inspection raster for sheet {page_num} is missing: {page_gray_path}")
                page_overlay = out_dir / f"overlay_page_{page_num}.png"
                tmp_page_overlay = out_dir / f".overlay_page_{page_num}.{uuid.uuid4().hex}.tmp.png"
                page_data = {
                    "ocr_callouts": page_state.get("ocr_callouts") or [],
                    "layout": page_state.get("layout") or {},
                }
                page_readings = _build_ocr_readings(page_data, page_state.get("validated") or {})
                try:
                    render_debug_overlay(
                        page_gray,
                        page_state.get("validated") or {},
                        layout=page_state.get("layout") or {},
                        out_path=tmp_page_overlay,
                        title=f"{p.drawing_name} | Sheet {page_num}",
                        review_readings=page_readings,
                    )
                    _atomic_replace(tmp_page_overlay, page_overlay)
                    if page_num == 1:
                        tmp_default_overlay = out_dir / f".overlay.{uuid.uuid4().hex}.tmp.png"
                        shutil.copy2(page_overlay, tmp_default_overlay)
                        _atomic_replace(tmp_default_overlay, overlay_path)
                except Exception:
                    tmp_page_overlay.unlink(missing_ok=True)
                    raise
        elif gray is not None:
            tmp_ov = out_dir / f".overlay.{uuid.uuid4().hex}.tmp.png"
            try:
                ocr_readings = _build_ocr_readings(state_data, val_result)
                render_debug_overlay(
                    gray,
                    val_result,
                    layout=layout,
                    out_path=tmp_ov,
                    title=f"{p.drawing_name} | Inspection Review ({len(val_result.get('characteristics', []))} chars)",
                    review_readings=ocr_readings,
                )
                _atomic_replace(tmp_ov, overlay_path)
            except Exception:
                tmp_ov.unlink(missing_ok=True)
                raise

        try:
            report_overlays = [
                out_dir / f"overlay_page_{int(page.get('page') or 1)}.png"
                for page in page_states
            ]
            report_overlay_input: Any = (
                report_overlays
                if report_overlays and all(path.is_file() for path in report_overlays)
                else (overlay_path if overlay_path.is_file() else None)
            )
            rep = generate_inspection_reports(
                val_result,
                layout,
                output_dir=out_dir,
                stem="inspection_report",
                overlay_image=report_overlay_input,
                drawing_name=p.drawing_name or pid,
                drawing_info=drawing_info,
                run_libreoffice=True,
                rotational_profile=rotational_profile,
            )
            state_data["reports"] = rep
            state_data["report_error"] = None
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Report generation failed for project %s: %s", pid, err_msg)
            state_data["report_error"] = err_msg
            state_data["reports"] = {
                "xlsx_path": None,
                "pdf_path": None,
                "json_path": None,
                "recalculation": {},
                "assumptions": [],
                "error": err_msg,
            }

        state_data["rows"] = build_report_rows(val_result, layout)
        state_data["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _atomic_write_text(
            out_dir / "inspection_state.json",
            json.dumps(state_data, indent=2, ensure_ascii=False, default=str),
        )
        return state_data


def _project_settings(data: dict[str, Any] | None) -> dict[str, str]:
    raw = (data or {}).get("settings") if isinstance((data or {}).get("settings"), dict) else {}
    order = str(raw.get("numbering_order") or "reading").strip().lower()
    if order not in ("reading", "clockwise"):
        order = "reading"
    unb = str(raw.get("unballooned_dimensions") or "auto_add").strip().lower()
    if unb not in ("suggest", "auto_add", "add"):
        unb = "auto_add"
    vmode = str(raw.get("value_mode") or "nominal").strip().lower()
    if vmode not in ("nominal", "min", "max", "mean"):
        vmode = "nominal"
    return {
        "numbering_order": order,
        "unballooned_dimensions": unb,
        "value_mode": vmode,
    }


_INSPECTION_PIPELINE_VERSION = 10
_STAGE3D_BUILDER_VERSION = 19


def _ensure_project_inspection(db: Session, pid: str, *, force: bool = False) -> tuple[DrawingProject, dict[str, Any]]:
    p = _project_or_404(db, pid)
    with _project_lock(pid):
        out_dir = _inspection_dir(pid)
        state_file = out_dir / "inspection_state.json"

        saved_settings = _project_settings(None)
        if state_file.is_file():
            try:
                cached_data = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(cached_data, dict):
                    saved_settings = _project_settings(cached_data)
                cache_ver = int((cached_data.get("drawing_info") or {}).get("pipeline_version") or 0) if isinstance(cached_data, dict) else 0
                if not force and cache_ver == _INSPECTION_PIPELINE_VERSION:
                    xlsx_path = out_dir / "inspection_report.xlsx"
                    pdf_path = out_dir / "inspection_report.pdf"
                    if xlsx_path.is_file() and zipfile.is_zipfile(xlsx_path) and pdf_path.is_file():
                        return p, cached_data
                    if cached_data.get("report_error"):
                        return p, cached_data
                    if isinstance(cached_data, dict) and cached_data.get("validated") is not None and cached_data.get("layout") is not None:
                        logger.info("Regenerating missing/corrupt reports for project %s from cached state", pid)
                        cached_data = _render_and_save_reports(pid, p, cached_data)
                        return p, cached_data
            except Exception:
                pass

        src_file = _resolve_project_drawing_file(p)
        from app.modules.drawing_to_3d.ingest import IngestError

        try:
            pages = ingest_drawing(src_file, max_pages=None)
        except (IngestError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not pages:
            raise HTTPException(status_code=500, detail="Failed to ingest drawing")
        page_states: list[dict[str, Any]] = []
        is_raster_upload = src_file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
        for pg in pages:
            page_num = int(pg.page)
            gray_path = out_dir / f"sheet_page_{page_num}_gray.png"
            color_path = out_dir / f"sheet_page_{page_num}_color.png"
            cv2.imwrite(str(gray_path), pg.gray_image)
            if is_raster_upload or src_file.suffix.lower() == ".pdf":
                color_page = _read_color_page(src_file, page_num, pg.width, pg.height)
            elif getattr(pg.gray_image, "ndim", 0) == 2:
                color_page = cv2.cvtColor(pg.gray_image, cv2.COLOR_GRAY2BGR)
            else:
                color_page = pg.gray_image
            cv2.imwrite(str(color_path), color_page)

            layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts, embedded_images=pg.embedded_images)
            det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout, embedded_images=pg.embedded_images)
            assoc = associate_characteristics(
                pg.gray_image,
                det["items"],
                layout,
                completeness=det.get("completeness"),
                numbering_order=saved_settings["numbering_order"],
                unballooned_dimensions=saved_settings["unballooned_dimensions"],
            )
            val = validate_items(assoc, layout, completeness=det.get("completeness"), tokens=pg.tokens)
            for item in val.get("all_items") or []:
                if not item.get("original_value"):
                    item["original_value"] = str(item.get("raw_text") or item.get("text") or "").strip()

            det_ocr_count = sum(
                1
                for item in det.get("items") or []
                if not item.get("in_ignored_view")
                and item.get("cls") not in ("balloon", "note", "datum_label", "title_block", "revision_table")
                and "ocr" in str(item.get("source") or "").lower()
            )
            drawing_info = {
                "ocr_engine": pg.ocr_engine,
                "has_text_layer": pg.has_text_layer,
                "page_kind": pg.page_kind,
                "embedded_images": pg.embedded_images,
                "embedded_image_coverage": pg.embedded_image_coverage,
                "ocr_image_callout_count": det_ocr_count if det_ocr_count > 0 else int(pg.ocr_image_callout_count or 0),
                "ocr_image_raw_callouts": int(pg.ocr_image_callout_count or 0),
                "width": pg.width,
                "height": pg.height,
                "yolo_status": det["yolo_status"],
                "completeness": det.get("completeness"),
            }
            page_states.append(_namespace_page_state({
                "tokens": pg.tokens,
                "ocr_callouts": pg.callouts,
                "layout": layout,
                "detected_items": det["items"],
                "validated": val,
                "drawing_info": drawing_info,
                "gray_path": str(gray_path),
                "color_path": str(color_path),
            }, page_num, namespace=len(pages) > 1))

        # Preserve the legacy aliases for callers that expect the first sheet at these paths.
        first_page = page_states[0]
        first_gray = cv2.imread(first_page["gray_path"], cv2.IMREAD_GRAYSCALE)
        first_color = cv2.imread(first_page["color_path"])
        if first_gray is None or first_color is None:
            raise HTTPException(status_code=500, detail="Failed to persist first drawing sheet")
        cv2.imwrite(str(out_dir / "sheet_gray.png"), first_gray)
        cv2.imwrite(str(out_dir / "sheet_color.png"), first_color)

        state_data = _combine_page_states(page_states)
        state_data.update({
            "project_id": pid,
            "drawing_name": p.drawing_name,
            "settings": saved_settings,
        })
        state_data["drawing_info"]["pipeline_version"] = _INSPECTION_PIPELINE_VERSION
        state_data = _render_and_save_reports(pid, p, state_data)
        return p, state_data


def _compute_stage3d_input_fingerprint(data: dict[str, Any], value_mode: str) -> str:
    """Compute a stable hash of Step 3 table values, title block metadata, and value_mode."""
    val = data.get("validated") or {}
    layout = data.get("layout") or {}
    md = ((layout.get("title_block") or {}).get("metadata") or {})
    chars_sig = []
    for c in val.get("characteristics") or []:
        p = c.get("parsed") or {}
        chars_sig.append(
            {
                "id": c.get("id"),
                "page": int(c.get("page") or 1),
                "cls": c.get("cls"),
                "type": c.get("type"),
                "text": c.get("text"),
                "unit": c.get("unit"),
                "view_id": c.get("view_id"),
                "view_label": c.get("view_label"),
                "category": c.get("category"),
                "balloon_number": c.get("balloon_number"),
                "parsed": {
                    k: p.get(k)
                    for k in (
                        "type",
                        "nominal",
                        "tol_plus",
                        "tol_minus",
                        "min",
                        "max",
                        "unit",
                        "qty",
                        "depth",
                        "thru",
                        "role_axis",
                        "base_profile",
                        "is_thickness",
                        "is_reference",
                        "kind",
                        "chamfer_angle",
                        "thread_designation",
                        "pitch",
                    )
                },
            }
        )
    rows_sig = [
        {
            k: r.get(k)
            for k in (
                "id",
                "page",
                "type",
                "characteristic",
                "unit",
                "nominal",
                "tol_plus",
                "tol_minus",
                "min",
                "max",
                "view",
                "category",
                "needs_review",
            )
        }
        for r in (data.get("rows") or [])
    ]
    payload = {
        "builder_version": _STAGE3D_BUILDER_VERSION,
        "value_mode": str(value_mode or "nominal").strip().lower(),
        "title_block": {
            "units": md.get("units"),
            "material": md.get("material"),
            "weight": md.get("weight"),
        },
        "characteristics": chars_sig,
        "rows": rows_sig,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_cached_stage3d(
    pid: str,
    *,
    data: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    cache_p = _inspection_dir(pid) / "stage6_to_8.json"
    if not cache_p.is_file():
        return None
    try:
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if not (
            isinstance(cached, dict)
            and cached.get("build3d")
            and cached.get("builder_version") == _STAGE3D_BUILDER_VERSION
        ):
            return None
        if data is not None:
            expected_mode = _project_settings(data).get("value_mode", "nominal")
            cached_mode = (
                cached.get("value_mode")
                or (cached.get("feature_spec") or {}).get("value_mode")
                or "nominal"
            )
            if str(cached_mode).strip().lower() != str(expected_mode).strip().lower():
                return None
            expected_fp = _compute_stage3d_input_fingerprint(data, expected_mode)
            if cached.get("input_fingerprint") != expected_fp:
                return None
        return cached
    except Exception:
        return None
    return None


def _public_response(
    pid: str,
    data: dict[str, Any],
    feedback_saved: int = 0,
    stage3d: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    val = data.get("validated") or {}
    reps = data.get("reports") or {}
    layout = data.get("layout") or {}
    di = data.get("drawing_info") or {}
    stamp = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    sheet_size = layout.get("sheet_size") or [di.get("width") or 0, di.get("height") or 0]
    s3d = stage3d if stage3d is not None else _load_cached_stage3d(pid, data=data)
    comp_out = val.get("completeness") or (val.get("validation_summary") or {}).get("completeness") or di.get("completeness") or {}
    emb_cov = float(di.get("embedded_image_coverage") or comp_out.get("embedded_image_coverage") or 0.0)
    page_kind = str(di.get("page_kind") or ("HYBRID" if (di.get("has_text_layer") and emb_cov >= 0.05) else ("VECTOR" if di.get("has_text_layer") else "RASTER"))).upper()
    ocr_cnt = int(di.get("ocr_image_callout_count") or 0)
    hybrid_banner: Optional[str] = None
    if (page_kind == "HYBRID" or (di.get("has_text_layer") and emb_cov >= 0.05)) and emb_cov >= 0.05:
        pct_i = int(round(emb_cov * 100.0))
        if comp_out.get("image_content_not_read") or str(comp_out.get("status") or "").lower() == "image content not read":
            hybrid_banner = f"This PDF contains a raster image ({pct_i}% of the page). Warning: image content not read by OCR."
        else:
            hybrid_banner = f"This PDF contains a raster image ({pct_i}% of the page). Content read by OCR: {ocr_cnt} callouts."

    return {
        "project_id": pid,
        "drawing_name": data.get("drawing_name", ""),
        "drawing_size": sheet_size,
        "pages": [
            {
                "page": int(page.get("page") or 1),
                "width": int((page.get("drawing_info") or {}).get("width") or 0),
                "height": int((page.get("drawing_info") or {}).get("height") or 0),
            }
            for page in data.get("pages") or []
        ],
        "title_block": (layout.get("title_block") or {}).get("metadata") or {},
        "notes": (val.get("notes") or layout.get("notes_area", {}).get("numbered_notes") or []),
        "layout": {
            "views": layout.get("views") or [],
            "legend": layout.get("legend") or {},
            "revision_table": layout.get("revision_table") or {},
            "title_block": {"bbox": (layout.get("title_block") or {}).get("bbox")},
            "notes_area": {"bbox": (layout.get("notes_area") or {}).get("bbox")},
            "inner_title_block": layout.get("inner_title_block"),
            "inner_revision": layout.get("inner_revision"),
            "inner_notes": layout.get("inner_notes"),
        },
        "validation_summary": val.get("validation_summary") or {},
        "completeness": comp_out,
        "drawing_info": {
            "ocr_engine": di.get("ocr_engine"),
            "has_text_layer": di.get("has_text_layer"),
            "page_kind": page_kind,
            "embedded_image_coverage": emb_cov,
            "embedded_images": di.get("embedded_images") or [],
            "ocr_image_callout_count": ocr_cnt,
            "hybrid_banner": hybrid_banner,
        },
        "hybrid_banner": hybrid_banner,
        "yolo_status": di.get("yolo_status") or val.get("yolo_status"),
        "missing_balloons": list(val.get("missing_balloons") or []),
        "balloon_sequence_warnings": list(val.get("balloon_sequence_warnings") or []),
        "recalculation": reps.get("recalculation") or {},
        "assumptions": reps.get("assumptions") or [],
        "report_error": data.get("report_error"),
        "settings": _project_settings(data),
        "rows": data.get("rows") or [],
        "items": val.get("all_items") or [],
        "ocr_readings": _build_ocr_readings(data, val),
        "feedback_saved": feedback_saved,
        "stage3d": _stage3d_response(pid, s3d, feedback_saved=feedback_saved) if s3d else None,
        "urls": {
            "overlay": f"/api/inspection/projects/{pid}/download/overlay?page=1&t={stamp}",
            "original": f"/api/inspection/projects/{pid}/download/original?page=1&t={stamp}",
            "xlsx": f"/api/inspection/projects/{pid}/download/xlsx?t={stamp}",
            "pdf": f"/api/inspection/projects/{pid}/download/pdf?t={stamp}",
            "json": f"/api/inspection/projects/{pid}/download/json?t={stamp}",
        },
    }


@router.post("/upload")
def upload_inspection_drawing(file: UploadFile = File(...), db: Session = Depends(get_db)) -> dict[str, Any]:
    """Fast Stage 1-5 upload endpoint creating a DrawingProject and running inspection BoC."""
    from app.modules.drawing_to_3d import ingest as legacy_ingest

    filename = file.filename or "drawing.png"
    data = file.file.read()
    ext = legacy_ingest.validate_upload(filename, len(data))
    pid = uuid.uuid4().hex[:12]
    folder = services.UPLOADS / pid
    folder.mkdir(parents=True, exist_ok=True)
    orig = folder / f"original{ext}"
    orig.write_bytes(data)

    proj = DrawingProject(
        id=pid,
        drawing_name=Path(filename).name,
        original_file=str(orig),
        file_type=ext.lstrip("."),
        processing_status="inspected",
    )
    db.add(proj)
    db.commit()
    _, state_data = _ensure_project_inspection(db, pid, force=True)
    return _public_response(pid, state_data)


class InspectionSettingsBody(BaseModel):
    numbering_order: Optional[str] = None
    unballooned_dimensions: Optional[str] = None
    value_mode: Optional[str] = None


def _apply_inspection_settings(
    db: Session,
    pid: str,
    *,
    numbering_order: Optional[str] = None,
    unballooned_dimensions: Optional[str] = None,
    value_mode: Optional[str] = None,
    force_refresh: bool = False,
) -> tuple[DrawingProject, dict[str, Any]]:
    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, force=force_refresh)
        cur = _project_settings(data)
        updated = dict(cur)
        if numbering_order is not None:
            ord_clean = str(numbering_order).strip().lower()
            if ord_clean not in ("reading", "clockwise"):
                raise HTTPException(status_code=422, detail="numbering_order must be 'reading' or 'clockwise'")
            updated["numbering_order"] = ord_clean
        if unballooned_dimensions is not None:
            unb_clean = str(unballooned_dimensions).strip().lower()
            if unb_clean not in ("suggest", "auto_add"):
                raise HTTPException(status_code=422, detail="unballooned_dimensions must be 'suggest' or 'auto_add'")
            updated["unballooned_dimensions"] = unb_clean
        if value_mode is not None:
            vm_clean = str(value_mode).strip().lower()
            if vm_clean not in ("nominal", "min", "max", "mean"):
                raise HTTPException(status_code=422, detail="value_mode must be 'nominal', 'min', 'max', or 'mean'")
            updated["value_mode"] = vm_clean
        if updated != cur or "settings" not in data:
            out_dir = _inspection_dir(pid)
            layout = data.get("layout") or {}
            comp = (data.get("drawing_info") or {}).get("completeness")
            data["settings"] = updated
            assoc_changed = (
                updated["numbering_order"] != cur["numbering_order"]
                or updated["unballooned_dimensions"] != cur["unballooned_dimensions"]
            )
            if data.get("pages") and assoc_changed:
                data = _reassociate_pages(
                    data,
                    numbering_order=updated["numbering_order"],
                    unballooned_dimensions=updated["unballooned_dimensions"],
                )
                data["settings"] = updated
                data = _render_and_save_reports(pid, p, data)
            elif assoc_changed:
                sheet_path = out_dir / "sheet_gray.png"
                gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
                raw_items = data.get("detected_items")
                if raw_items is None:
                    raw_items = (data.get("validated") or {}).get("all_items") or []
                if gray is not None:
                    assoc = associate_characteristics(
                        gray,
                        raw_items,
                        layout,
                        completeness=comp,
                        numbering_order=updated["numbering_order"],
                        unballooned_dimensions=updated["unballooned_dimensions"],
                    )
                    data["validated"] = validate_items(assoc, layout, tokens=data.get("tokens"), completeness=comp)
                    data = _render_and_save_reports(pid, p, data)
            else:
                _atomic_write_text(
                    out_dir / "inspection_state.json",
                    json.dumps(data, indent=2, ensure_ascii=False, default=str),
                )
            if (updated["value_mode"] != cur["value_mode"] or (assoc_changed and (out_dir / "stage6_to_8.json").is_file())):
                try:
                    _run_stage6_to_8(pid, p, data, db=db)
                except Exception as exc:
                    logger.warning("3D rebuild after settings update skipped for %s: %s", pid, exc)
        return p, data


@router.get("/projects/{pid}")
def get_inspection_project(
    pid: str,
    refresh: bool = False,
    numbering_order: Optional[str] = None,
    unballooned_dimensions: Optional[str] = None,
    value_mode: Optional[str] = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run (or load cached) Stages 1-4 inspection pipeline for an uploaded drawing."""
    if numbering_order is not None or unballooned_dimensions is not None or value_mode is not None:
        _, data = _apply_inspection_settings(
            db,
            pid,
            numbering_order=numbering_order,
            unballooned_dimensions=unballooned_dimensions,
            value_mode=value_mode,
            force_refresh=refresh,
        )
    else:
        _, data = _ensure_project_inspection(db, pid, force=refresh)
    return _public_response(pid, data)


@router.post("/projects/{pid}/settings")
def update_inspection_settings(
    pid: str,
    body: InspectionSettingsBody,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Update inspection numbering / association / 3D value basis settings without re-OCR."""
    _, data = _apply_inspection_settings(
        db,
        pid,
        numbering_order=body.numbering_order,
        unballooned_dimensions=body.unballooned_dimensions,
        value_mode=body.value_mode,
    )
    return _public_response(pid, data)


class EditableRow(BaseModel):
    id: Optional[str] = None
    page: Optional[int] = None
    balloon: Any = None
    source: Optional[str] = None  # existing | auto | added | user | none
    classification: Optional[str] = None  # KEY | SC | CC | none
    view: str = "Front View"
    type: str = "linear"
    characteristic: str = ""
    unit: str = "mm"
    nominal: Optional[float] = None
    tol_plus: Optional[float] = None
    tol_minus: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    measured: Optional[float] = None
    notes: str = ""
    category: str = "inspectable"  # inspectable | reference | datum | note
    confidence: float = 1.0
    needs_review: bool = False
    bbox: Optional[list[int]] = None
    balloon_bbox: Optional[list[int]] = None
    action: Optional[str] = None  # optional explicit client hint: edit | add | move | renumber


class ReviewUpdateBody(BaseModel):
    rows: list[EditableRow] = Field(default_factory=list)
    deleted_ids: list[str] = Field(default_factory=list)
    save_feedback: bool = True
    rebuild_3d: bool = True
    value_mode: Optional[str] = None


class CropOcrBody(BaseModel):
    bbox: list[float]  # [x, y, w, h] in sheet image pixel coordinates
    page: int = 1
    next_balloon: Optional[int] = None


def _cls_from_type(row_type: str, category: str) -> str:
    t = str(row_type or "").strip().lower()
    if category == "datum" or t == "datum":
        return "datum_label"
    if category == "note" or t == "note":
        return "note"
    if t.startswith("gdt"):
        return "gdt_frame"
    return {
        "diameter": "diameter_dim",
        "thread": "diameter_dim",
        "radius": "radius_dim",
        "angle": "angle_dim",
        "chamfer": "chamfer_dim",
        "surface_finish": "surface_finish",
        "linear": "linear_dim",
        "depth": "linear_dim",
    }.get(t, "linear_dim")


def _parse_balloon_numbers(val: Any) -> list[int]:
    if val in (None, "", "REF"):
        return []
    if isinstance(val, int) and not isinstance(val, bool):
        return [val]
    if isinstance(val, (list, tuple)):
        out: list[int] = []
        for x in val:
            out.extend(_parse_balloon_numbers(x))
        return out
    return [int(m) for m in re.findall(r"\d+", str(val))]


def _next_balloon_number(rows: list[dict[str, Any]]) -> int:
    max_b = 0
    for r in rows:
        for bn in _parse_balloon_numbers(r.get("balloon_numbers") or r.get("balloon")):
            if bn > max_b:
                max_b = bn
    return max_b + 1


def _view_for_bbox(bbox: list[int], layout: dict[str, Any]) -> str:
    cx = bbox[0] + bbox[2] / 2.0
    cy = bbox[1] + bbox[3] / 2.0
    for v in layout.get("views") or []:
        vb = v.get("bbox")
        if vb and len(vb) >= 4:
            vx, vy, vw, vh = [float(x) for x in vb[:4]]
            if vx <= cx <= vx + vw and vy <= cy <= vy + vh:
                return str(v.get("label") or "Front View")
    return "Sheet"


def _parsed_type_from_row(row_type: str, cls_name: str) -> Optional[str]:
    t = str(row_type or "").strip().lower()
    if t in ("diameter", "thread") or cls_name == "diameter_dim":
        return "diameter"
    if t == "chamfer" or cls_name == "chamfer_dim":
        return "chamfer"
    if t == "radius" or cls_name == "radius_dim":
        return "radius"
    if t == "angle" or cls_name == "angle_dim":
        return "angle"
    if t == "depth":
        return "depth"
    if t == "linear" or cls_name == "linear_dim":
        return "linear"
    return None


def _row_to_item(
    row: EditableRow,
    orig_item: Optional[dict[str, Any]],
    *,
    orig_row: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    it = copy.deepcopy(orig_item) if orig_item else {
        "id": row.id or f"usr_{uuid.uuid4().hex[:8]}",
        "bbox": [int(round(float(v))) for v in row.bbox[:4]] if row.bbox and len(row.bbox) >= 4 else [20, 20, 80, 24],
        "source": "user_review",
        "parsed": {},
    }
    if row.bbox and len(row.bbox) >= 4:
        it["bbox"] = [int(round(float(v))) for v in row.bbox[:4]]
    if row.balloon_bbox and len(row.balloon_bbox) >= 4:
        it["balloon_bbox"] = [int(round(float(v))) for v in row.balloon_bbox[:4]]

    cls_name = _cls_from_type(row.type, row.category)
    it["cls"] = cls_name
    if orig_item is not None and not it.get("original_value"):
        it["original_value"] = str(orig_item.get("raw_text") or orig_item.get("text") or row.characteristic or "").strip()
    elif orig_item is None and not it.get("original_value"):
        it["original_value"] = str(row.characteristic or "").strip()
    it["text"] = row.characteristic
    if orig_item is None or (orig_row is not None and str(row.view or "").strip() != str(orig_row.get("view", "") or "").strip()):
        it["view_id"] = None
        it.pop("view_assignment", None)
        it.pop("associated_view_id", None)
    it["view_label"] = row.view
    it["page"] = int(row.page or (orig_item or {}).get("page") or 1)
    it["unit"] = row.unit or "mm"
    it["in_ignored_view"] = False

    bnums = _parse_balloon_numbers(row.balloon) if row.category in ("inspectable", "note") else []
    it["balloon_numbers"] = bnums
    it["balloon_number"] = bnums[0] if bnums else None

    if row.source and row.source not in ("none", ""):
        it["balloon_source"] = str(row.source)
    elif bnums and not it.get("balloon_source"):
        it["balloon_source"] = "added" if orig_item is None else "existing"
    elif not bnums:
        it["balloon_source"] = "none"

    # Rebuild / update parsed structure from edited fields
    parsed = dict(it.get("parsed") or {})
    if row.classification is not None:
        c_tag = str(row.classification).strip().upper()
        parsed["classification"] = c_tag if c_tag in ("KEY", "SC", "CC") else None

    if row.category == "reference":
        parsed["is_reference"] = True
        parsed["kind"] = "REFERENCE"
    else:
        parsed["is_reference"] = False
        if parsed.get("kind") == "REFERENCE":
            parsed["kind"] = "DIMENSION"

    if cls_name == "gdt_frame":
        gdt_try = parse_gdt_frame(row.characteristic, default_unit=row.unit or "mm")
        if gdt_try:
            cls_keep = parsed.get("classification")
            parsed.update(gdt_try)
            if cls_keep is not None:
                parsed["classification"] = cls_keep
        if row.tol_plus is not None:
            parsed["value"] = float(row.tol_plus)
        elif row.max is not None:
            parsed["value"] = float(row.max)
    elif cls_name == "surface_finish":
        if row.tol_plus is not None:
            parsed["value"] = float(row.tol_plus)
        elif row.max is not None:
            parsed["value"] = float(row.max)
    elif cls_name not in ("datum_label", "note"):
        char_changed = (
            orig_row is not None
            and str(row.characteristic or "").strip() != str(orig_row.get("characteristic", "") or "").strip()
        )
        type_unchanged = (
            orig_row is not None
            and str(row.type or "").strip().lower() == str(orig_row.get("type", "") or "").strip().lower()
        )
        num_unchanged = (
            orig_row is not None
            and row.nominal == orig_row.get("nominal")
            and row.tol_plus == orig_row.get("tol_plus")
            and row.tol_minus == orig_row.get("tol_minus")
            and (row.min is None or row.min == orig_row.get("min"))
            and (row.max is None or row.max == orig_row.get("max"))
        )
        dim_try = (
            parse_table_characteristic_text(row.characteristic, default_unit=row.unit or "mm")
            if row.characteristic
            else None
        )
        if dim_try and (char_changed or orig_item is None):
            # Always refresh structural metadata & geometric class from edited Characteristic text
            cls_keep = parsed.get("classification")
            for k_struct in (
                "qty",
                "thru",
                "depth",
                "chamfer_angle",
                "is_thickness",
                "role_axis",
                "base_profile",
                "note",
                "kind",
                "thread_designation",
                "pitch",
            ):
                if k_struct in dim_try:
                    parsed[k_struct] = dim_try[k_struct]
                elif k_struct in parsed and char_changed and k_struct in ("thru", "depth", "chamfer_angle", "is_thickness", "role_axis", "base_profile"):
                    parsed[k_struct] = False if isinstance(parsed.get(k_struct), bool) else None
            if cls_keep is not None:
                parsed["classification"] = cls_keep
            dt_t = str(dim_try.get("type") or "").lower()
            cur_row_t = str(row.type or "").strip().lower()
            should_sync_type = (
                (type_unchanged and (dt_t != "linear" or cur_row_t in ("linear", "")))
                or (orig_item is None and cur_row_t == "linear" and dt_t != "linear")
            )
            if should_sync_type and dt_t in ("diameter", "thread", "radius", "chamfer", "angle", "linear", "depth", "surface_finish"):
                cls_name = _cls_from_type(dt_t, row.category)
                it["cls"] = cls_name
                parsed["type"] = dt_t

        should_use_parsed_nums = bool(dim_try) and (
            (row.nominal is None and row.min is None and row.max is None)
            or (char_changed and num_unchanged)
        )
        if should_use_parsed_nums and dim_try:
            cls_keep = parsed.get("classification")
            explicit_non_linear = cls_name in ("diameter_dim", "radius_dim", "chamfer_dim", "angle_dim") and str(row.type or "").strip().lower() != "linear"
            parsed.update(dim_try)
            if explicit_non_linear and str(dim_try.get("type") or "").lower() == "linear":
                parsed["type"] = str(row.type or "").strip().lower()
            if cls_keep is not None:
                parsed["classification"] = cls_keep
            if orig_row is not None and row.unit and str(row.unit) != str(orig_row.get("unit", "")):
                parsed["unit"] = row.unit
        else:
            parsed["unit"] = row.unit or "mm"
            parsed["nominal"] = float(row.nominal) if row.nominal is not None else None
            min_edited = (
                orig_row is not None
                and row.min is not None
                and row.min != orig_row.get("min")
                and row.nominal == orig_row.get("nominal")
                and row.tol_minus == orig_row.get("tol_minus")
            )
            max_edited = (
                orig_row is not None
                and row.max is not None
                and row.max != orig_row.get("max")
                and row.nominal == orig_row.get("nominal")
                and row.tol_plus == orig_row.get("tol_plus")
            )
            if min_edited:
                parsed["min"] = float(row.min)
                if parsed["nominal"] is not None:
                    parsed["tol_minus"] = round(float(parsed["nominal"]) - float(row.min), 6)
                else:
                    parsed["tol_minus"] = float(row.tol_minus) if row.tol_minus is not None else None
            else:
                parsed["tol_minus"] = float(row.tol_minus) if row.tol_minus is not None else None
                if parsed["nominal"] is not None:
                    tm = float(parsed["tol_minus"] or 0.0) if parsed["tol_minus"] is not None else None
                    parsed["min"] = (float(parsed["nominal"]) - tm) if tm is not None else row.min
                else:
                    parsed["min"] = float(row.min) if row.min is not None else None

            if max_edited:
                parsed["max"] = float(row.max)
                if parsed["nominal"] is not None:
                    parsed["tol_plus"] = round(float(row.max) - float(parsed["nominal"]), 6)
                else:
                    parsed["tol_plus"] = float(row.tol_plus) if row.tol_plus is not None else None
            else:
                parsed["tol_plus"] = float(row.tol_plus) if row.tol_plus is not None else None
                if parsed["nominal"] is not None:
                    tp = float(parsed["tol_plus"] or 0.0) if parsed["tol_plus"] is not None else None
                    parsed["max"] = (float(parsed["nominal"]) + tp) if tp is not None else row.max
                else:
                    parsed["max"] = float(row.max) if row.max is not None else None

        effective_type_hint = row.type if not type_unchanged else (parsed.get("type") or row.type)
        ptype = _parsed_type_from_row(str(effective_type_hint or ""), cls_name)
        if ptype:
            parsed["type"] = ptype

    it["unit"] = str(parsed.get("unit") or row.unit or "mm")
    it["parsed"] = parsed
    # User explicitly reviewed/edited row; raise confidence cleanly unless invalid values re-flag in validate_items
    it["confidence"] = float(row.confidence if row.confidence is not None else 1.0)
    it["needs_review"] = bool(row.needs_review)
    if row.notes:
        it["validation_messages"] = [row.notes] if not orig_item else list(it.get("validation_messages") or [])
    return it


@router.post("/projects/{pid}/crop-ocr")
def crop_ocr_callout(pid: str, body: CropOcrBody, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Run OCR on a user-drawn image box and parse it into a ready-to-add balloon row."""
    _, data = _ensure_project_inspection(db, pid)
    out_dir = _inspection_dir(pid)
    page_num = int(body.page or 1)
    if page_num < 1 or page_num > len(data.get("pages") or [None]):
        raise HTTPException(status_code=404, detail=f"Drawing sheet {page_num} not found")
    page_state = next((page for page in data.get("pages") or [] if int(page.get("page") or 1) == page_num), None)
    sheet_path = Path(page_state["gray_path"]) if page_state else out_dir / "sheet_gray.png"
    gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
    if gray is None or gray.size == 0:
        raise HTTPException(status_code=404, detail="Drawing sheet raster image not found")

    if not body.bbox or len(body.bbox) < 4:
        raise HTTPException(status_code=400, detail="bbox must have [x, y, w, h]")

    img_h, img_w = gray.shape[:2]
    rx, ry, rw, rh = [float(v) for v in body.bbox[:4]]
    x0 = max(0, min(img_w - 2, int(round(rx))))
    y0 = max(0, min(img_h - 2, int(round(ry))))
    x1 = max(x0 + 2, min(img_w, int(round(rx + rw))))
    y1 = max(y0 + 2, min(img_h, int(round(ry + rh))))
    bw, bh = x1 - x0, y1 - y0
    crop = gray[y0:y1, x0:x1]

    def _ocr_patch(patch_gray: np.ndarray) -> list[dict[str, Any]]:
        scale = max(2.5, min(5.0, 96.0 / max(1, min(patch_gray.shape[:2]))))
        up = cv2.resize(patch_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(up, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
        bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
        return _run_rapidocr(bgr, page=1, use_crop_cache=False)

    toks = _ocr_patch(crop)
    if not toks:
        toks = _ocr_patch(255 - crop)
    toks_sorted = sorted(toks, key=lambda t: (round((t.get("bbox") or [0, 0])[1] / 25.0), (t.get("bbox") or [0, 0])[0]))
    raw_text = " ".join(str(t.get("text") or "").strip() for t in toks_sorted if str(t.get("text") or "").strip()).strip()
    avg_conf = round(sum(float(t.get("confidence", 0.8)) for t in toks_sorted) / len(toks_sorted), 4) if toks_sorted else 0.0

    layout = (page_state or {}).get("layout") or data.get("layout") or {}
    default_unit = str(((layout.get("title_block") or {}).get("metadata") or {}).get("units") or "mm")
    view_label = _view_for_bbox([x0, y0, bw, bh], layout)

    cls_tag = "none"
    up_txt = raw_text.upper()
    if re.search(r"\b(KEY|K\.C\.?)\b", up_txt):
        cls_tag = "KEY"
    elif re.search(r"\b(SC|S\.C\.?)\b", up_txt):
        cls_tag = "SC"
    elif re.search(r"\b(CC|C\.C\.?)\b", up_txt):
        cls_tag = "CC"

    next_b = int(body.next_balloon) if body.next_balloon and body.next_balloon > 0 else _next_balloon_number(data.get("rows") or [])
    gdt_parsed = parse_gdt_frame(raw_text, default_unit=default_unit) if raw_text else None
    dim_parsed = None if gdt_parsed or not raw_text else parse_dimension(raw_text, default_unit=default_unit)

    row_type = "linear"
    nominal = None
    tol_plus = None
    tol_minus = None
    min_v = None
    max_v = None
    unit = default_unit
    category = "inspectable"
    parsed_ok = False

    if gdt_parsed:
        parsed_ok = True
        g_char = str(gdt_parsed.get("characteristic") or "gdt").strip().lower()
        row_type = g_char if g_char.startswith("gdt") else f"gdt_{g_char}"
        tol_val = gdt_parsed.get("tolerance")
        nominal = 0.0
        tol_plus = float(tol_val) if tol_val is not None else None
        tol_minus = 0.0
        min_v = 0.0
        max_v = float(tol_val) if tol_val is not None else None
        unit = str(gdt_parsed.get("unit") or default_unit)
    elif dim_parsed:
        parsed_ok = True
        t_raw = str(dim_parsed.get("type") or "linear").lower()
        row_type = t_raw if t_raw in ("diameter", "thread", "radius", "angle", "chamfer", "surface_finish", "linear", "depth") else "linear"
        nominal = dim_parsed.get("nominal")
        tol_plus = dim_parsed.get("tol_plus")
        tol_minus = dim_parsed.get("tol_minus")
        min_v = dim_parsed.get("min")
        max_v = dim_parsed.get("max")
        unit = str(dim_parsed.get("unit") or default_unit)
        if dim_parsed.get("is_reference") or dim_parsed.get("kind") == "REFERENCE":
            category = "reference"

    row_payload = {
        "id": f"usr_{uuid.uuid4().hex[:8]}",
        "balloon": "REF" if category == "reference" else next_b,
        "source": "added" if category == "inspectable" else "none",
        "classification": cls_tag,
        "view": view_label,
        "type": row_type,
        "characteristic": raw_text or "Manual callout",
        "unit": unit,
        "nominal": nominal,
        "tol_plus": tol_plus,
        "tol_minus": tol_minus,
        "min": min_v,
        "max": max_v,
        "category": category,
        "confidence": avg_conf if parsed_ok else 0.4,
        "needs_review": not parsed_ok,
        "bbox": [x0, y0, bw, bh],
        "page": page_num,
        "action": "add",
    }
    return {
        "text": raw_text,
        "bbox": [x0, y0, bw, bh],
        "ocr_confidence": avg_conf,
        "parsed_ok": parsed_ok,
        "row": row_payload,
        "page": page_num,
    }


@router.put("/projects/{pid}/report")
def update_inspection_report(
    pid: str,
    body: ReviewUpdateBody,
    feedback_dir: Optional[str] = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Apply user edits/adds/deletes/moves/renumbers, persist YOLO feedback crops/labels, and regenerate Excel/PDF/JSON."""
    with _project_lock(pid):
        return _update_inspection_report_locked(pid=pid, body=body, feedback_dir=feedback_dir, db=db)


def _update_inspection_report_locked(
    pid: str,
    body: ReviewUpdateBody,
    feedback_dir: Optional[str] = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    p, data = _ensure_project_inspection(db, pid)
    out_dir = _inspection_dir(pid)

    old_val = data["validated"]
    old_items_by_id = {it["id"]: it for it in (old_val.get("all_items") or []) if it.get("id")}
    old_rows_by_id = {r["id"]: r for r in (data.get("rows") or []) if r.get("id")}

    new_chars: list[dict[str, Any]] = []
    new_refs: list[dict[str, Any]] = []
    new_datums: list[dict[str, Any]] = []
    new_notes: list[dict[str, Any]] = []
    balloons = list(old_val.get("balloons") or [])
    fb_count = 0

    if body.value_mode is not None:
        vm = str(body.value_mode).strip().lower()
        if vm in ("nominal", "min", "max", "mean"):
            settings = _project_settings(data)
            settings["value_mode"] = vm
            data["settings"] = settings

    for row in body.rows:
        orig_item = old_items_by_id.get(row.id or "")
        orig_row = old_rows_by_id.get(row.id or "")
        row_page = int(row.page or (orig_item or {}).get("page") or 1)
        if data.get("pages") and row_page not in {
            int(page.get("page") or 1) for page in data["pages"]
        }:
            raise HTTPException(status_code=422, detail=f"Drawing sheet {row_page} does not exist")
        updated_item = _row_to_item(row, orig_item, orig_row=orig_row)

        if orig_item is None:
            updated_item["confidence"] = 1.0
            updated_item["needs_review"] = False
            if body.save_feedback:
                save_correction(
                    _source_image_for_page(data, int(updated_item.get("page") or 1)),
                    action=row.action or "add",
                    corrected_values=row.model_dump(),
                    old_values={},
                    bbox=updated_item.get("bbox"),
                    corrected_class=updated_item["cls"],
                    drawing_name=p.drawing_name or "",
                    project_id=pid,
                    feedback_dir=feedback_dir,
                )
                fb_count += 1
        elif orig_row is not None:
            old_bbox = [int(round(float(v))) for v in (orig_item.get("bbox") or [])[:4]]
            new_bbox = [int(round(float(v))) for v in (row.bbox or [])[:4]] if row.bbox and len(row.bbox) >= 4 else old_bbox
            moved = bool(old_bbox and new_bbox != old_bbox)
            renumbered = str(orig_row.get("balloon") if orig_row.get("balloon") is not None else "") != str(row.balloon if row.balloon is not None else "")
            core_changed = (
                str(orig_row.get("characteristic", "")) != str(row.characteristic)
                or str(orig_row.get("type", "")) != str(row.type)
                or orig_row.get("nominal") != row.nominal
                or orig_row.get("tol_plus") != row.tol_plus
                or orig_row.get("tol_minus") != row.tol_minus
                or (row.min is not None and orig_row.get("min") != row.min)
                or (row.max is not None and orig_row.get("max") != row.max)
                or str(orig_row.get("unit", "")) != str(row.unit)
                or str(orig_row.get("view", "")) != str(row.view)
            )
            meta_changed = (
                (row.classification not in (None, "") and str(orig_row.get("classification", "none")) != str(row.classification))
                or (row.source not in (None, "") and str(orig_row.get("source", "")) != str(row.source))
            )
            changed = core_changed or moved or renumbered or meta_changed
            if changed:
                updated_item["confidence"] = 1.0
                updated_item["needs_review"] = False
                updated_item["validation_flags"] = []
                updated_item["validation_messages"] = []
                fb_action = row.action or (
                    "move" if moved and not (core_changed or renumbered)
                    else ("renumber" if renumbered and not (core_changed or moved) else "edit")
                )
                if body.save_feedback:
                    save_correction(
                        _source_image_for_page(data, int(updated_item.get("page") or 1)),
                        action=fb_action,
                        corrected_values=row.model_dump(),
                        old_values=orig_row,
                        bbox=updated_item.get("bbox"),
                        corrected_class=updated_item["cls"],
                        old_class=orig_item.get("cls"),
                        drawing_name=p.drawing_name or "",
                        project_id=pid,
                        feedback_dir=feedback_dir,
                    )
                    fb_count += 1

        if row.category == "reference":
            new_refs.append(updated_item)
        elif row.category == "datum":
            new_datums.append(updated_item)
        elif row.category == "note":
            new_notes.append(updated_item)
        else:
            new_chars.append(updated_item)

    # Record deleted rows as negative samples in YOLO `/feedback/`
    deleted_set = set(body.deleted_ids)
    kept_ids = {r.id for r in body.rows if r.id}
    for old_id, old_row in old_rows_by_id.items():
        if old_id in deleted_set or old_id not in kept_ids:
            orig_item = old_items_by_id.get(old_id)
            if body.save_feedback and orig_item:
                save_correction(
                    _source_image_for_page(data, int(orig_item.get("page") or 1)),
                    action="delete",
                    corrected_values={"deleted": True},
                    old_values=old_row,
                    bbox=orig_item.get("bbox"),
                    corrected_class=orig_item.get("cls"),
                    old_class=orig_item.get("cls"),
                    drawing_name=p.drawing_name or "",
                    project_id=pid,
                    feedback_dir=feedback_dir,
                )
                fb_count += 1

    rebuilt_assoc = {
        "characteristics": new_chars,
        "reference_items": new_refs,
        "balloons": balloons,
        "datum_links": new_datums,
        "notes": new_notes,
        "has_existing_balloons": bool(old_val.get("has_existing_balloons")) or any(
            c.get("balloon_source") == "existing" for c in new_chars
        ),
        "all_items": new_chars + new_refs + balloons + new_datums + new_notes,
    }
    data = _replace_validated_pages(data, rebuilt_assoc)
    data = _render_and_save_reports(pid, p, data)
    stage3d: Optional[dict[str, Any]] = None
    if body.rebuild_3d:
        try:
            stage3d = _run_stage6_to_8(pid, p, data, db=db)
        except Exception as exc:
            err_msg = f"CAD rebuild failed: {exc}"
            logger.warning("3D rebuild after table update failed for %s: %s", pid, exc)
            for ext_name in ("inspection_model.step", "inspection_model.stl", "inspection_model.glb"):
                (out_dir / ext_name).unlink(missing_ok=True)
            expected_mode = _project_settings(data).get("value_mode", "nominal")
            stage3d = {
                "builder_version": _STAGE3D_BUILDER_VERSION,
                "input_fingerprint": _compute_stage3d_input_fingerprint(data, expected_mode),
                "build_mode": "value_based",
                "source_table": "editable_characteristics",
                "views": {"views": [], "part_classification": {"part_class": "UNKNOWN", "needs_review": True}},
                "feature_spec": {
                    "part_class": "UNKNOWN",
                    "unit": ((data.get("layout") or {}).get("title_block") or {}).get("metadata", {}).get("units") or "mm",
                    "value_mode": expected_mode,
                    "features": [],
                    "build_warnings": [err_msg],
                },
                "build3d": {
                    "ok": False,
                    "backend": "cadquery",
                    "build_warnings": [err_msg],
                    "features_applied": [],
                    "step_path": None,
                    "stl_path": None,
                },
                "validation3d": {
                    "needs_review": True,
                    "checks": [],
                    "messages": [err_msg],
                    "glb_path": None,
                },
                "value_mode": expected_mode,
                "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            }
            _atomic_write_text(
                out_dir / "stage6_to_8.json",
                json.dumps(stage3d, indent=2, ensure_ascii=False, default=str),
            )
    else:
        cache_p = out_dir / "stage6_to_8.json"
        if cache_p.is_file():
            cache_p.unlink(missing_ok=True)
    return _public_response(pid, data, feedback_saved=fb_count, stage3d=stage3d)


def _sync_rows_to_d3_project(
    db: Session,
    p: DrawingProject,
    data: dict[str, Any],
    stage3d: dict[str, Any],
) -> None:
    """Keep legacy DrawingProject.dimensions & last_gen view_measurements in sync with edited BoC table."""
    rows = data.get("rows") or []
    value_mode = _project_settings(data).get("value_mode", "nominal")
    view_meas: list[dict[str, Any]] = []
    for r in rows:
        if r.get("category") in ("datum", "note"):
            continue
        nom = r.get("nominal")
        mn = r.get("min")
        mx = r.get("max")
        chosen = nom
        if value_mode == "min" and mn is not None:
            chosen = mn
        elif value_mode == "max" and mx is not None:
            chosen = mx
        elif value_mode == "mean" and mn is not None and mx is not None:
            chosen = round((float(mn) + float(mx)) / 2.0, 4)
        view_meas.append(
            {
                "view": r.get("view") or "Sheet",
                "feature": r.get("characteristic") or r.get("type") or "",
                "value": chosen,
                "unit": r.get("unit") or "mm",
                "type": r.get("type") or "linear",
                "nominal": nom,
                "tol_plus": r.get("tol_plus"),
                "tol_minus": r.get("tol_minus"),
                "min": mn,
                "max": mx,
                "value_basis": value_mode,
                "balloon": r.get("balloon"),
            }
        )
    try:
        analysis = json.loads(p.analysis_json) if p.analysis_json else {}
        if not isinstance(analysis, dict):
            analysis = {}
        last_gen = analysis.get("last_gen")
        if isinstance(last_gen, dict):
            rep = last_gen.get("report")
            if isinstance(rep, dict):
                rep["view_measurements"] = view_meas
                rep["table_value_mode"] = value_mode
                rep["inspection_build3d_ok"] = bool((stage3d.get("build3d") or {}).get("ok"))
            p.analysis_json = json.dumps(analysis)
            db.add(p)
            db.commit()
    except Exception as exc:
        logger.debug("Non-critical sync of DrawingProject.analysis_json failed for %s: %s", p.id, exc)


def _characteristics_from_measurement_feasibility(
    db: Optional[Session],
    pid: str,
    val: dict[str, Any],
) -> list[dict[str, Any]]:
    """Retained for backward compatibility; `_run_stage6_to_8` uses `validated['characteristics']` exclusively.

    DrawingParameter rows store immutable original OCR specs and must never re-inject deleted/edited
    Step 3 Editable Characteristics values into 3D CAD reconstruction.
    """
    chars = [dict(c) for c in (val.get("characteristics") or [])]
    if db is None:
        return chars
    try:
        from app.db import DrawingParameter

        params = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == pid).all()
    except Exception:
        return chars

    known_ids = {str(c.get("id") or "") for c in chars if c.get("id")}
    known_specs = {
        str(c.get("original_value") or c.get("characteristic") or c.get("text") or "").strip().lower()
        for c in chars
    }
    for dp in params:
        spec = str(dp.original_value or "").strip()
        if not spec or spec.lower() in known_specs:
            continue
        if dp.inspection_row_id and dp.inspection_row_id in known_ids:
            continue
        interp: dict[str, Any] = {}
        try:
            interp = json.loads(dp.interpreted_value) if dp.interpreted_value else {}
        except Exception:
            interp = {}
        unit = str(interp.get("unit") or "mm")
        pdim = parse_dimension(spec, default_unit=unit)
        if pdim is None and interp.get("nominal") is not None:
            nom_v = float(interp["nominal"])
            pdim = {"type": "linear", "nominal": nom_v, "unit": unit, "qty": 1}
        if pdim is None:
            continue
        p_cls = str(dp.category or pdim.get("type") or "linear").lower()
        cls_name = (
            "diameter_dim" if "dia" in p_cls
            else "radius_dim" if "rad" in p_cls or "fillet" in p_cls
            else "chamfer_dim" if "chamfer" in p_cls
            else "angle_dim" if "ang" in p_cls
            else "linear_dim"
        )
        chars.append({
            "id": f"mf_{dp.id}",
            "cls": cls_name,
            "type": pdim.get("type") or p_cls,
            "text": spec,
            "characteristic": spec,
            "original_value": spec,
            "unit": pdim.get("unit") or unit,
            "view_label": "Front View",
            "parsed": pdim,
        })
        known_specs.add(spec.lower())
    return chars


def _norm_multipage_family(family: str) -> str:
    fam = str(family or "").strip().lower()
    if fam in ("shaft", "stepped_shaft"):
        return "shaft"
    if fam in ("sleeve", "bushing"):
        return "sleeve"
    if fam in ("bracket", "l_bracket"):
        return "bracket"
    return fam


def _detect_multipage_component_mismatch(
    page_states: Sequence[dict[str, Any]],
    page_view_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Detect when multi-page PDF/TIFF sheets depict distinct components rather than views of one part."""
    per_page: list[dict[str, Any]] = []
    if len(page_view_results) <= 1:
        return {"detected": False, "status": "single_sheet", "reasons": [], "per_page": per_page}

    vr_by_page = {int(vr.get("page") or idx + 1): vr for idx, vr in enumerate(page_view_results)}
    for idx, ps in enumerate(page_states):
        pg_num = int(ps.get("page") or idx + 1)
        vr = vr_by_page.get(pg_num) or {}
        pc = vr.get("part_classification") or {}
        md = ((ps.get("layout") or {}).get("title_block") or {}).get("metadata") or {}
        raw_dno = str(md.get("drawing_no") or "").strip().upper()
        dno = "" if raw_dno in ("", "N/A", "NA", "NONE", "-", "—") else raw_dno
        raw_unit = str(md.get("units") or vr.get("unit") or "").strip().lower()
        norm_unit = "inch" if raw_unit in ("in", "inch", "inches") else ("mm" if raw_unit in ("mm", "millimeter", "millimeters") else "")
        chars = (ps.get("validated") or {}).get("characteristics") or []
        per_page.append(
            {
                "page": pg_num,
                "part_class": str(pc.get("part_class") or "UNKNOWN").upper(),
                "component_family": str(pc.get("component_family") or "unknown").lower(),
                "component_family_needs_review": bool(pc.get("component_family_needs_review")),
                "drawing_no": dno,
                "unit": norm_unit,
                "char_count": len(chars),
            }
        )

    active = [p for p in per_page if p["char_count"] > 0 or p["part_class"] != "UNKNOWN"]
    reasons: list[str] = []
    if len(active) >= 2:
        classes = sorted({p["part_class"] for p in active if p["part_class"] in ("TURNED", "PRISMATIC")})
        if len(classes) > 1:
            reasons.append(f"conflicting part classes across sheets ({', '.join(classes)})")
        dnos = sorted({p["drawing_no"] for p in active if p["drawing_no"]})
        if len(dnos) > 1:
            reasons.append(f"distinct title-block drawing numbers ({', '.join(dnos)})")
        fams = sorted({
            _norm_multipage_family(p["component_family"])
            for p in active
            if p["component_family"] not in ("", "unknown")
            and not p["component_family_needs_review"]
            and p["char_count"] >= 2
        })
        if len(fams) > 1:
            reasons.append(f"distinct component families across sheets ({', '.join(fams)})")
        units = sorted({p["unit"] for p in active if p["unit"]})
        if len(units) > 1:
            reasons.append(f"mixed sheet units ({', '.join(units)})")

    detected = bool(reasons)
    return {
        "detected": detected,
        "status": "different_components" if detected else "consistent_sheets",
        "reasons": reasons,
        "per_page": per_page,
        "action_required": (
            "Upload or isolate each component sheet separately before 3D CAD reconstruction."
            if detected
            else None
        ),
    }


def _run_stage6_to_8(
    pid: str,
    p: DrawingProject,
    data: dict[str, Any],
    *,
    feature_spec_override: dict[str, Any] | None = None,
    prev_feature_spec: dict[str, Any] | None = None,
    rotational_edited: bool = False,
    db: Optional[Session] = None,
) -> dict[str, Any]:
    out_dir = _inspection_dir(pid)
    sheet_path = out_dir / "sheet_gray.png"
    gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
    layout = data.get("layout") or {}
    val = data.get("validated") or {}
    tokens = data.get("tokens") or []
    value_mode = _project_settings(data).get("value_mode", "nominal")

    views_file = out_dir / "views.json"
    page_states = data.get("pages") or []
    if page_states:
        page_view_results: list[dict[str, Any]] = []
        for page_state in page_states:
            page_num = int(page_state.get("page") or 1)
            page_path = Path(page_state.get("gray_path") or "")
            page_gray = cv2.imread(str(page_path), cv2.IMREAD_GRAYSCALE) if page_path.is_file() else None
            page_view_result = analyze_views(
                page_state.get("validated") or {},
                layout=page_state.get("layout") or {},
                gray=page_gray,
                tokens=page_state.get("tokens") or [],
            )
            for view in page_view_result.get("views") or []:
                view["page"] = page_num
            page_view_result["page"] = page_num
            page_view_results.append(page_view_result)

        classification_candidates = [
            result.get("part_classification") or {}
            for result in page_view_results
            if (result.get("part_classification") or {}).get("part_class") != "UNKNOWN"
        ] or [result.get("part_classification") or {} for result in page_view_results]
        best_classification = max(
            classification_candidates,
            key=lambda result: float(result.get("confidence") or 0.0),
            default={},
        )
        agg_proj_matches: list[dict[str, Any]] = []
        agg_proj_unmatched: list[dict[str, Any]] = []
        agg_proj_conflicts: list[dict[str, Any]] = []
        agg_proj_pages: list[dict[str, Any]] = []
        agg_dim_dups: list[dict[str, Any]] = []
        agg_dim_conflicts: list[dict[str, Any]] = []
        agg_cv_consistency: list[dict[str, Any]] = []
        agg_cv_pages: list[dict[str, Any]] = []
        for result in page_view_results:
            pg_num = result["page"]
            pm = result.get("projection_matches") or {}
            for m in pm.get("matches") or []:
                agg_proj_matches.append({"page": pg_num, **m} if "page" not in m else dict(m))
            for u in pm.get("unmatched") or []:
                agg_proj_unmatched.append({"page": pg_num, **u} if "page" not in u else dict(u))
            for c in pm.get("conflicts") or []:
                agg_proj_conflicts.append({"page": pg_num, **c} if "page" not in c else dict(c))
            agg_proj_pages.append({
                "page": pg_num,
                "projection": pm.get("projection") or result.get("projection") or "unknown",
                "summary": pm.get("summary") or {},
                "manual_review_required": bool(pm.get("manual_review_required")),
            })
            for dup in result.get("dimension_duplicates") or []:
                agg_dim_dups.append({"page": pg_num, **dup} if "page" not in dup else dict(dup))
            for conf in result.get("dimension_conflicts") or []:
                agg_dim_conflicts.append({"page": pg_num, **conf} if "page" not in conf else dict(conf))
            for cons in result.get("cross_view_consistency") or []:
                agg_cv_consistency.append({"page": pg_num, **cons} if "page" not in cons else dict(cons))
            agg_cv_pages.append({
                "page": pg_num,
                "duplicates": result.get("dimension_duplicates") or [],
                "conflicts": result.get("dimension_conflicts") or [],
                "manual_review_required": bool(result.get("cross_view_review_required")),
            })

        pm_review_req = any(
            bool((result.get("projection_matches") or {}).get("manual_review_required"))
            for result in page_view_results
        )
        pm_summary = {
            "match_count": len(agg_proj_matches),
            "high_confidence_count": sum(
                1 for m in agg_proj_matches if float(m.get("confidence") or 0.0) >= 0.75 and not m.get("manual_review")
            ),
            "low_confidence_count": sum(1 for m in agg_proj_matches if m.get("manual_review")),
            "unmatched_count": len(agg_proj_unmatched),
            "conflict_count": len(agg_proj_conflicts),
        }
        cv_review_req = any(bool(result.get("cross_view_review_required")) for result in page_view_results)
        multi_sheet_check = _detect_multipage_component_mismatch(page_states, page_view_results)
        proj_std = page_view_results[0].get("projection") if page_view_results else "unknown"
        views_res = {
            "schema_version": "1.0",
            "projection": proj_std,
            "unit": (page_view_results[0].get("unit") if page_view_results else "mm"),
            "title_block_scale": (page_view_results[0].get("title_block_scale") if page_view_results else None),
            "part_classification": best_classification,
            "multi_sheet_check": multi_sheet_check,
            "cutting_planes": [
                {"page": result["page"], **plane}
                for result in page_view_results
                for plane in result.get("cutting_planes") or []
            ],
            "detail_callouts": [
                {"page": result["page"], **callout}
                for result in page_view_results
                for callout in result.get("detail_callouts") or []
            ],
            "views": [view for result in page_view_results for view in result.get("views") or []],
            "dimension_duplicates": agg_dim_dups,
            "dimension_conflicts": agg_dim_conflicts,
            "cross_view_consistency": agg_cv_consistency,
            "cross_view_review_required": cv_review_req,
            "cross_view": {
                "duplicates": agg_dim_dups,
                "conflicts": agg_dim_conflicts,
                "consistency": agg_cv_consistency,
                "manual_review_required": cv_review_req,
                "pages": agg_cv_pages,
            },
            "projection_matches": {
                "schema_version": "1.0",
                "projection": proj_std,
                "matches": agg_proj_matches,
                "unmatched": agg_proj_unmatched,
                "conflicts": agg_proj_conflicts,
                "summary": pm_summary,
                "manual_review_required": pm_review_req,
                "pages": agg_proj_pages,
            },
            "projection_match_summary": pm_summary,
            "projection_match_manual_review": pm_review_req,
            "pages": [
                {
                    "page": result["page"],
                    "part_classification": result.get("part_classification") or {},
                    "projection": result.get("projection"),
                    "unit": result.get("unit"),
                    "projection_matches": result.get("projection_matches") or {},
                    "dimension_duplicates": result.get("dimension_duplicates") or [],
                    "dimension_conflicts": result.get("dimension_conflicts") or [],
                    "cross_view_review_required": bool(result.get("cross_view_review_required")),
                }
                for result in page_view_results
            ],
        }
        _atomic_write_text(views_file, json.dumps(views_res, indent=2, ensure_ascii=False, default=str))
    else:
        views_res = analyze_views(val, layout=layout, gray=gray, tokens=tokens, out_path=views_file)

    table_chars = list(val.get("characteristics") or [])
    multi_sheet_check = dict(views_res.get("multi_sheet_check") or {})
    if feature_spec_override is not None:
        feat_spec = refresh_edited_feature_spec(
            feature_spec_override,
            views_res,
            table_chars,
            prev_spec=prev_feature_spec,
            value_mode=value_mode,
            rotational_edited=rotational_edited,
        )
    elif multi_sheet_check.get("detected"):
        mismatch_msg = (
            "Multi-page drawing warning: sheets appear to depict different components ("
            + "; ".join(multi_sheet_check.get("reasons") or ["cross-sheet mismatch"])
            + "). Unrelated sheet dimensions were not merged; upload each component separately to build 3D CAD."
        )
        feat_spec = {
            "schema_version": "1.0",
            "part_class": "UNKNOWN",
            "component_family": "unknown",
            "component_family_confidence": 0.0,
            "unit": str(views_res.get("unit") or "mm"),
            "value_mode": value_mode,
            "part_classification": {
                **(views_res.get("part_classification") or {}),
                "needs_review": True,
                "review_reason": mismatch_msg,
            },
            "rotational_profile": None,
            "features": [],
            "visual_feature_candidates": [],
            "build_warnings": [mismatch_msg],
            "excluded_characteristics": [],
            "diagnostics": {"multi_sheet_check": multi_sheet_check},
            "multi_sheet_check": multi_sheet_check,
            "feature_view_associations": [],
            "cross_view": views_res.get("cross_view") or {},
            "dimension_duplicates": views_res.get("dimension_duplicates") or [],
            "dimension_conflicts": views_res.get("dimension_conflicts") or [],
            "cross_view_consistency": views_res.get("cross_view_consistency") or [],
            "cross_view_review_required": True,
            "feature_correspondences": {"schema_version": "1.0", "associations": [], "unmatched": [], "manual_review_required": True},
            "projection_matches": views_res.get("projection_matches") or {},
        }
    else:
        # Build 3D strictly and exclusively from Editable Characteristics & 3D Build Values Table
        feat_spec = extract_features(
            views_res,
            table_chars,
            layout=layout,
            gray=gray if len(page_states) <= 1 else None,
            value_mode=value_mode,
        )
        if multi_sheet_check:
            feat_spec["multi_sheet_check"] = multi_sheet_check
    for index, feature in enumerate(feat_spec.get("features") or [], start=1):
        if isinstance(feature, dict) and not feature.get("feature_id"):
            feature["feature_id"] = f"F{index:03d}"

    for ext_name in ("inspection_model.step", "inspection_model.stl", "inspection_model.glb"):
        (out_dir / ext_name).unlink(missing_ok=True)

    if multi_sheet_check.get("detected") and feature_spec_override is None:
        build_res = {
            "ok": False,
            "validation_status": "unsupported_geometry",
            "backend": None,
            "part_class": "UNKNOWN",
            "component_family": "unknown",
            "unit_source": str(feat_spec.get("unit") or "mm"),
            "cad_unit": "mm",
            "build_warnings": list(feat_spec.get("build_warnings") or []),
            "features_applied": [],
            "skipped_features": [],
            "step_path": None,
            "stl_path": None,
        }
    else:
        build_res = build_solid_from_features(feat_spec, out_dir=out_dir, stem="inspection_model")
    if not build_res.get("ok"):
        for ext_name in ("inspection_model.step", "inspection_model.stl", "inspection_model.glb"):
            (out_dir / ext_name).unlink(missing_ok=True)
    val3d = validate_3d_model(
        build_res,
        feat_spec,
        views_result=views_res,
        layout=layout,
        gray=gray,
        out_dir=out_dir,
        stem="inspection_model",
    )
    if val3d.get("validation_status") in ("failed", "unsupported_geometry"):
        for ext_name in ("inspection_model.step", "inspection_model.stl", "inspection_model.glb"):
            (out_dir / ext_name).unlink(missing_ok=True)
        build_res["ok"] = False
        build_res["step_path"] = None
        build_res["stl_path"] = None
        build_res["validation_status"] = val3d["validation_status"]
        val3d["glb_path"] = None
    else:
        build_res["validation_status"] = val3d.get("validation_status")
    if multi_sheet_check:
        val3d["multi_sheet_check"] = multi_sheet_check

    stage3d = {
        "builder_version": _STAGE3D_BUILDER_VERSION,
        "input_fingerprint": _compute_stage3d_input_fingerprint(data, value_mode),
        "build_mode": "value_based",
        "source_table": "editable_characteristics",
        "views": views_res,
        "feature_spec": feat_spec,
        "build3d": build_res,
        "validation3d": val3d,
        "value_mode": value_mode,
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _atomic_write_text(
        out_dir / "stage6_to_8.json",
        json.dumps(stage3d, indent=2, ensure_ascii=False, default=str),
    )
    rot_for_report = val3d.get("rotational_profile") or feat_spec.get("rotational_profile")
    if rot_for_report is not None and (out_dir / "inspection_state.json").is_file() and data.get("validated"):
        try:
            _render_and_save_reports(pid, p, data, rotational_profile=rot_for_report)
        except Exception as exc:
            logger.warning("Report refresh with rotational_profile skipped for %s: %s", pid, exc)
    if db is not None:
        _sync_rows_to_d3_project(db, p, data, stage3d)
    return stage3d


def _stage3d_response(pid: str, stage3d: dict[str, Any], feedback_saved: int = 0) -> dict[str, Any]:
    stamp = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    val3d = stage3d.get("validation3d") or {}
    val_status = val3d.get("validation_status")
    build_ok = bool((stage3d.get("build3d") or {}).get("ok")) and val_status not in ("failed", "unsupported_geometry")
    return {
        "project_id": pid,
        "validation_status": val_status,
        "views": stage3d["views"],
        "feature_spec": stage3d["feature_spec"],
        "build3d": stage3d["build3d"],
        "validation3d": val3d,
        "feedback_saved": feedback_saved,
        "urls": {
            "glb": f"/api/inspection/projects/{pid}/download/glb?t={stamp}" if build_ok and (stage3d.get("validation3d") or {}).get("glb_path") else None,
            "step": f"/api/inspection/projects/{pid}/download/step?t={stamp}" if build_ok and (stage3d.get("build3d") or {}).get("step_path") else None,
            "stl": f"/api/inspection/projects/{pid}/download/stl?t={stamp}" if build_ok and (stage3d.get("build3d") or {}).get("stl_path") else None,
            "views": f"/api/inspection/projects/{pid}/download/views?t={stamp}",
            "xlsx": f"/api/inspection/projects/{pid}/download/xlsx?t={stamp}",
            "pdf": f"/api/inspection/projects/{pid}/download/pdf?t={stamp}",
            "json": f"/api/inspection/projects/{pid}/download/json?t={stamp}",
        },
    }


@router.post("/projects/{pid}/build3d")
def build_inspection_3d(
    pid: str,
    refresh: bool = False,
    value_mode: Optional[str] = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run Stages 6-8 (views -> features -> STEP/STL/GLB -> bounding-box/weight validation)."""
    if value_mode is not None:
        p, data = _apply_inspection_settings(db, pid, value_mode=value_mode)
    else:
        p, data = _ensure_project_inspection(db, pid)
    out_dir = _inspection_dir(pid)
    expected_mode = _project_settings(data).get("value_mode", "nominal")
    if not refresh:
        cached = _load_cached_stage3d(pid, data=data)
        if cached is not None:
            return _stage3d_response(pid, cached)
    stage3d = _run_stage6_to_8(pid, p, data, db=db)
    return _stage3d_response(pid, stage3d)


class FeaturesUpdateBody(BaseModel):
    features: list[dict[str, Any]] = Field(default_factory=list)
    part_class: Optional[str] = None
    unit: Optional[str] = None
    save_feedback: bool = True


@router.put("/projects/{pid}/features")
def update_inspection_features(
    pid: str,
    body: FeaturesUpdateBody,
    feedback_dir: Optional[str] = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Rebuild 3D CAD & re-validate from user-edited features, syncing reports and saving /feedback/."""
    p, data = _ensure_project_inspection(db, pid)
    out_dir = _inspection_dir(pid)
    color_sheet = out_dir / "sheet_color.png"
    sheet_img = color_sheet if color_sheet.is_file() else (out_dir / "sheet_gray.png")
    cache_p = out_dir / "stage6_to_8.json"
    prev_3d = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.is_file() else _run_stage6_to_8(pid, p, data)
    prev_spec = prev_3d.get("feature_spec") or {}
    prev_feats = list(prev_spec.get("features") or [])

    new_feats = list(body.features)
    val = data.get("validated") or {}
    all_chars = list(val.get("characteristics") or [])
    chars_by_id = {c["id"]: c for c in all_chars if c.get("id")}
    fb_count = 0

    prev_by_id = {f.get("feature_id"): f for f in prev_feats if f.get("feature_id")}
    rotational_edited = len(new_feats) != len(prev_feats)
    chars_synced = False

    def _sync_char_nominal(dim_key: Any, new_val: float) -> bool:
        item = chars_by_id.get(dim_key)
        if item is None:
            return False
        parsed = dict(item.get("parsed") or {})
        parsed["nominal"] = float(new_val)
        tp = float(parsed.get("tol_plus") or 0.0) if parsed.get("tol_plus") is not None else None
        tm = float(parsed.get("tol_minus") or 0.0) if parsed.get("tol_minus") is not None else None
        if tp is not None:
            parsed["max"] = float(new_val) + tp
        if tm is not None:
            parsed["min"] = float(new_val) - tm
        item["parsed"] = parsed
        item["confidence"] = 1.0
        item["needs_review"] = False
        return True

    for idx_f, nf in enumerate(new_feats):
        fid = nf.get("feature_id")
        old_f = prev_by_id.get(fid) if (fid and fid in prev_by_id) else (prev_feats[idx_f] if idx_f < len(prev_feats) else {})
        changed_keys = [
            k for k in ("diameter", "length", "width", "thickness", "depth", "size", "radius", "qty")
            if nf.get(k) != old_f.get(k)
        ]
        if not changed_keys:
            continue
        if (nf.get("type") or old_f.get("type")) in ("outer_cylinder", "shaft_segment", "step", "taper"):
            rotational_edited = True
        dim_id = nf.get("source_dim_id") or old_f.get("source_dim_id")
        src_item = chars_by_id.get(dim_id)
        if body.save_feedback:
            save_correction(
                sheet_img,
                action="edit",
                corrected_values=nf,
                old_values=old_f,
                bbox=(src_item or {}).get("bbox") or [20, 20, 80, 24],
                corrected_class=resolve_detection_class((src_item or {}).get("cls") or nf.get("type")),
                old_class=(src_item or {}).get("cls"),
                drawing_name=p.drawing_name or "",
                project_id=pid,
                feedback_dir=feedback_dir,
            )
            fb_count += 1
        # Keep characteristic table/Excel/PDF synced with user's 3D feature edit
        for primary_k in ("diameter", "length", "size", "radius", "depth"):
            if nf.get(primary_k) is not None and primary_k in changed_keys:
                target_dim_id = (
                    (nf.get("length_source_dim_id") or old_f.get("length_source_dim_id"))
                    if primary_k == "length" and (nf.get("length_source_dim_id") or old_f.get("length_source_dim_id"))
                    else (
                        (nf.get("depth_source_dim_id") or old_f.get("depth_source_dim_id"))
                        if primary_k == "depth" and (nf.get("depth_source_dim_id") or old_f.get("depth_source_dim_id"))
                        else dim_id
                    )
                )
                if _sync_char_nominal(target_dim_id, float(nf[primary_k])):
                    chars_synced = True
                break

    if fb_count > 0 or chars_synced:
        data["validated"] = validate_items(
            val,
            data.get("layout"),
            tokens=data.get("tokens"),
            completeness=(data.get("drawing_info") or {}).get("completeness"),
        )
        data = _render_and_save_reports(pid, p, data)

    new_spec = {
        "schema_version": "1.0",
        "part_class": (body.part_class or prev_spec.get("part_class") or "PRISMATIC").upper(),
        "unit": body.unit or prev_spec.get("unit") or "mm",
        "value_mode": prev_spec.get("value_mode") or "nominal",
        "part_classification": prev_spec.get("part_classification") or {},
        "features": new_feats,
        "build_warnings": [],
    }
    stage3d = _run_stage6_to_8(
        pid,
        p,
        data,
        feature_spec_override=new_spec,
        prev_feature_spec=prev_spec,
        rotational_edited=rotational_edited,
    )
    return _stage3d_response(pid, stage3d, feedback_saved=fb_count)


@router.get("/projects/{pid}/download/{kind}")
def download_inspection_artifact(
    pid: str,
    kind: str,
    page: int = 1,
    db: Session = Depends(get_db),
) -> FileResponse:
    """Download regenerated Excel, PDF, JSON, STEP, STL, GLB, views.json, overlay or re-projection image."""
    with _project_lock(pid):
        p, _ = _ensure_project_inspection(db, pid)
        out_dir = _inspection_dir(pid)
        if page < 1:
            raise HTTPException(status_code=400, detail="page must be a positive sheet number")
        base_name = Path(p.drawing_name or pid).stem
        mapping = {
            "xlsx": (
                out_dir / "inspection_report.xlsx",
                f"{base_name}_inspection_report.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
            "pdf": (
                out_dir / "inspection_report.pdf",
                f"{base_name}_inspection_report.pdf",
                "application/pdf",
            ),
            "json": (
                out_dir / "inspection_report.json",
                f"{base_name}_inspection_report.json",
                "application/json",
            ),
            "views": (
                out_dir / "views.json",
                f"{base_name}_views.json",
                "application/json",
            ),
            "step": (
                out_dir / "inspection_model.step",
                f"{base_name}_model.step",
                "application/step",
            ),
            "stl": (
                out_dir / "inspection_model.stl",
                f"{base_name}_model.stl",
                "model/stl",
            ),
            "glb": (
                out_dir / "inspection_model.glb",
                f"{base_name}_model.glb",
                "model/gltf-binary",
            ),
            "overlay": (
                out_dir / "overlay.png",
                f"{base_name}_balloons_overlay.png",
                "image/png",
            ),
            "original": (
                out_dir / "sheet_color.png" if (out_dir / "sheet_color.png").is_file() else (out_dir / "sheet_gray.png"),
                f"{base_name}_sheet.png",
                "image/png",
            ),
        }
        if kind not in mapping:
            raise HTTPException(status_code=400, detail="Unsupported download kind")
        fpath, fname, media = mapping[kind]
        if kind in ("overlay", "original"):
            page_suffix = f"_page_{page}"
            page_path = (
                out_dir / f"overlay_page_{page}.png"
                if kind == "overlay"
                else out_dir / f"sheet_page_{page}_color.png"
            )
            if not page_path.is_file() and kind == "original" and page == 1:
                page_path = out_dir / "sheet_color.png"
            if not page_path.is_file():
                raise HTTPException(status_code=404, detail=f"Inspection sheet {page} is unavailable")
            fpath = page_path
            fname = f"{base_name}{page_suffix}_{'balloons' if kind == 'overlay' else 'sheet'}.png"
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail=f"Inspection {kind} file not generated yet")
        if kind == "xlsx" and not zipfile.is_zipfile(fpath):
            raise HTTPException(status_code=503, detail="Inspection Excel report is unavailable or corrupted")
        return FileResponse(fpath, filename=fname, media_type=media, headers={"Cache-Control": "no-store"})


@router.get("/feedback")
def get_feedback_summary(feedback_dir: Optional[str] = None) -> dict[str, Any]:
    """List saved YOLO feedback crops, labels, and user correction records."""
    return list_feedback_records(feedback_dir=feedback_dir)
