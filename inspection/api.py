"""FastAPI router for Stage 5 Interactive Inspection Review & YOLO Feedback Loop."""

from __future__ import annotations

import copy
import datetime as dt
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
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import DrawingProject, get_db, record_activity
from app.modules.drawing_to_3d import services
from inspection.associate import associate_characteristics
from inspection.build3d import build_solid_from_features
from inspection.cad_program import write_parametric_program
from inspection.detect import detect_items
from inspection.features import extract_features
from inspection.feedback import list_feedback_records, resolve_detection_class, save_correction
from inspection.ingest import _run_rapidocr, ingest_drawing
from inspection.layout import analyze_layout
from inspection.parser import parse_dimension, parse_gdt_frame
from inspection.report import build_report_rows, generate_inspection_reports
from inspection.reconstruction import apply_feature_answers, tree_to_feature_spec
from inspection.validate import render_debug_overlay, render_printable_balloon_sheet, validate_items, verify_and_recover_results
from inspection.validate3d import validate_3d_model
from inspection.views import analyze_views

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/inspection", tags=["inspection-report"])


def _insp_session(request: Request | None, db: Session) -> dict | None:
    if request is None or not hasattr(request, "headers"):
        return None
    from app.modules.drawing_to_3d.routes import optional_authenticated_session
    return optional_authenticated_session(request=request, db=db)


def _require_insp_step(sess: dict | None, step) -> None:
    if sess is None:
        return
    from app.modules.drawing_to_3d.routes import require_step_access
    require_step_access(sess, step)


def _project_or_404(db: Session, pid: str, sess: dict | None = None) -> DrawingProject:
    proj = db.get(DrawingProject, pid)
    if not proj:
        raise HTTPException(status_code=404, detail="Drawing project not found")
    owner = (getattr(proj, "owner_user_id", "") or "").strip()
    if sess:
        if owner != sess.get("user_id"):
            raise HTTPException(status_code=403, detail="Access denied: this drawing belongs to another user workspace.")
    else:
        if owner:
            raise HTTPException(status_code=403, detail="Authentication required to access this user workspace.")
    return proj


def _inspection_dir(pid: str) -> Path:
    d = services.OUTPUTS / pid / "inspection"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _resolve_project_drawing_file(p: DrawingProject) -> Path:
    folder = services.get_project_folder(p)
    for cand in sorted(folder.glob("original.*")):
        if cand.is_file() and cand.stat().st_size > 0 and cand.suffix.lower() not in {".dxf", ".dwg"}:
            return cand
    if p.original_file and Path(p.original_file).is_file():
        op = Path(p.original_file)
        if op.suffix.lower() not in {".dxf", ".dwg"}:
            return op
    for name in ("dxf_render.png", "preview.png", "enhanced.png", "page_1.png", "annotated.png"):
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


def _render_and_save_reports(
    pid: str,
    p: DrawingProject,
    state_data: dict[str, Any],
) -> dict[str, Any]:
    with _project_lock(pid):
        out_dir = _inspection_dir(pid)
        sheet_path = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
        val_result = state_data["validated"]
        layout = state_data["layout"]
        drawing_info = state_data.get("drawing_info") or {}

        overlay_path = out_dir / "overlay.png"
        printable_path = out_dir / "printable_sheet.png"
        printable_pdf_path = out_dir / "printable_sheet.pdf"
        if gray is not None:
            tmp_ov = out_dir / f".overlay.{uuid.uuid4().hex}.tmp.png"
            tmp_pr = out_dir / f".printable.{uuid.uuid4().hex}.tmp.png"
            tmp_pr_pdf = out_dir / f".printable.{uuid.uuid4().hex}.tmp.pdf"
            try:
                cur_cfg = _project_settings(state_data)
                render_debug_overlay(
                    gray,
                    val_result,
                    layout=layout,
                    out_path=tmp_ov,
                    title=f"{p.drawing_name} | Inspection Review ({len(val_result.get('characteristics', []))} chars)",
                    settings=cur_cfg,
                )
                _atomic_replace(tmp_ov, overlay_path)

                render_printable_balloon_sheet(
                    gray,
                    val_result,
                    layout=layout,
                    out_path=tmp_pr,
                    title=str(p.drawing_name or pid),
                    settings=cur_cfg,
                )
                _atomic_replace(tmp_pr, printable_path)

                try:
                    from PIL import Image as _PILImage
                    with _PILImage.open(printable_path) as _pim:
                        _pim.convert("RGB").save(tmp_pr_pdf, "PDF", resolution=300.0)
                    _atomic_replace(tmp_pr_pdf, printable_pdf_path)
                except Exception as exc_pdf:
                    tmp_pr_pdf.unlink(missing_ok=True)
                    logger.warning("Printable PDF export skipped for %s: %s", pid, exc_pdf)
            except Exception:
                tmp_ov.unlink(missing_ok=True)
                tmp_pr.unlink(missing_ok=True)
                tmp_pr_pdf.unlink(missing_ok=True)
                raise

        try:
            rep = generate_inspection_reports(
                val_result,
                layout,
                output_dir=out_dir,
                stem="inspection_report",
                overlay_image=overlay_path if overlay_path.is_file() else None,
                drawing_name=p.drawing_name or pid,
                drawing_info=drawing_info,
                run_libreoffice=True,
                settings=_project_settings(state_data),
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
        state_data["rows_schema_version"] = _ROWS_SCHEMA_VERSION
        state_data["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _atomic_write_text(
            out_dir / "inspection_state.json",
            json.dumps(state_data, indent=2, ensure_ascii=False, default=str),
        )
        return state_data


def _clean_hex_color(val: Any, default: str) -> str:
    s = str(val or "").strip()
    if len(s) == 7 and s.startswith("#") and all(c in "0123456789abcdefABCDEF" for c in s[1:]):
        return s.lower()
    if len(s) == 4 and s.startswith("#") and all(c in "0123456789abcdefABCDEF" for c in s[1:]):
        return f"#{s[1]*2}{s[2]*2}{s[3]*2}".lower()
    return default


def _project_settings(data: dict[str, Any] | None) -> dict[str, str]:
    raw = (data or {}).get("settings") if isinstance((data or {}).get("settings"), dict) else {}
    order = str(raw.get("numbering_order") or "reading").strip().lower()
    if order not in ("reading", "clockwise"):
        order = "reading"
    unb = str(raw.get("unballooned_dimensions") or "suggest").strip().lower()
    if unb not in ("suggest", "auto_add", "add"):
        unb = "auto_add"
    vmode = str(raw.get("value_mode") or "nominal").strip().lower()
    if vmode not in ("nominal", "min", "max", "mean"):
        vmode = "nominal"
    bmode = str(raw.get("balloon_mode") or "preserve_existing").strip().lower()
    if bmode not in ("fresh", "preserve_existing"):
        bmode = "preserve_existing"
    bstyle = str(raw.get("balloon_style") or "outline_glow").strip().lower()
    if bstyle not in ("outline_glow", "in_place_only", "solid"):
        bstyle = "outline_glow"
    bshape = str(raw.get("badge_shape") or "auto_cls").strip().lower()
    if bshape not in ("auto_cls", "endcaps", "capsule"):
        bshape = "auto_cls"
    return {
        "numbering_order": order,
        "unballooned_dimensions": unb,
        "value_mode": vmode,
        "balloon_mode": bmode,
        "balloon_style": bstyle,
        "badge_shape": bshape,
        "dim_color": _clean_hex_color(raw.get("dim_color"), "#1d4ed8"),
        "gdt_color": _clean_hex_color(raw.get("gdt_color"), "#0f766e"),
        "ref_color": _clean_hex_color(raw.get("ref_color"), "#475569"),
        "review_color": _clean_hex_color(raw.get("review_color"), "#dc2626"),
    }


_INSPECTION_PIPELINE_VERSION = 53
_ROWS_SCHEMA_VERSION = 3
_INSPECTION_BUILDER_VERSION = 22


def _ensure_project_inspection(db: Session, pid: str, *, force: bool = False, sess: dict | None = None) -> tuple[DrawingProject, dict[str, Any]]:
    p = _project_or_404(db, pid, sess=sess)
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
                cache_rows_ver = int(cached_data.get("rows_schema_version") or 0) if isinstance(cached_data, dict) else 0
                if not force and cache_ver == _INSPECTION_PIPELINE_VERSION:
                    xlsx_path = out_dir / "inspection_report.xlsx"
                    pdf_path = out_dir / "inspection_report.pdf"
                    if (
                        cache_rows_ver == _ROWS_SCHEMA_VERSION
                        and xlsx_path.is_file()
                        and zipfile.is_zipfile(xlsx_path)
                        and pdf_path.is_file()
                    ):
                        return p, cached_data
                    if cached_data.get("report_error"):
                        return p, cached_data
                    if isinstance(cached_data, dict) and cached_data.get("validated") is not None and cached_data.get("layout") is not None:
                        logger.info("Regenerating missing/corrupt/outdated reports for project %s from cached state", pid)
                        cached_data = _render_and_save_reports(pid, p, cached_data)
                        return p, cached_data
            except Exception:
                pass

        src_file = _resolve_project_drawing_file(p)
        pages = ingest_drawing(src_file, max_pages=1)
        if not pages:
            raise HTTPException(status_code=500, detail="Failed to ingest drawing")
        pg = pages[0]
        cv2.imwrite(str(out_dir / "sheet_gray.png"), pg.gray_image)

        # Also store clean color drawing copy when input is bitmap
        color_copy = out_dir / "sheet_color.png"
        if src_file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
            im_bgr = cv2.imread(str(src_file))
            if im_bgr is not None:
                cv2.imwrite(str(color_copy), im_bgr)
            else:
                cv2.imwrite(str(color_copy), pg.gray_image)
        else:
            cv2.imwrite(str(color_copy), pg.gray_image)

        from app.gemini_client import DrawingBudgetTracker

        budget = DrawingBudgetTracker(project_id=pid)
        layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts, embedded_images=pg.embedded_images)
        tb_meta = (layout.get("title_block") or {}).get("metadata") or {}
        if pg.page_kind != "VECTOR" and (not tb_meta.get("weight") or not tb_meta.get("projection") or not tb_meta.get("general_tolerance")):
            try:
                from inspection.ai_assist import extract_title_block_with_gemini
                from inspection.parser import parse_general_tolerance

                vlm_tb = extract_title_block_with_gemini(pg.gray_image, layout=layout, project_id=pid, budget=budget)
                if vlm_tb and vlm_tb.get("metadata"):
                    vm = vlm_tb["metadata"]
                    if not tb_meta.get("weight") and vm.get("weight_grams"):
                        tb_meta["weight"] = f"{float(vm['weight_grams']):g} g"
                    if not tb_meta.get("projection") and vm.get("projection") in ("first_angle", "third_angle"):
                        tb_meta["projection"] = vm["projection"]
                    if (not tb_meta.get("general_tolerance") or not tb_meta.get("general_tolerance_text")) and vm.get("general_tolerance_text"):
                        tb_meta["general_tolerance_text"] = vm["general_tolerance_text"]
                        parsed_gt = parse_general_tolerance(tb_meta["general_tolerance_text"])
                        if parsed_gt is not None and (parsed_gt.iso_class or parsed_gt.place_tolerances or parsed_gt.angular_tolerance is not None):
                            tb_meta["general_tolerance"] = parsed_gt.to_dict()
                            tb_meta["general_tolerance_status"] = "applied"
                    if not tb_meta.get("drawing_number") and vm.get("drawing_number"):
                        tb_meta["drawing_number"] = vm["drawing_number"]
                    if not tb_meta.get("material") and vm.get("material"):
                        tb_meta["material"] = vm["material"]
                    tb_meta["ai_provenance"] = vlm_tb.get("provenance")
                    layout.setdefault("title_block", {})["metadata"] = tb_meta
            except Exception as exc:
                logger.debug("Gemini title-block fallback skipped: %s", exc)
        det = detect_items(
            pg.gray_image,
            pg.tokens,
            pg.callouts,
            layout,
            embedded_images=pg.embedded_images,
            project_id=pid,
            budget=budget,
        )
        assoc = associate_characteristics(
            pg.gray_image,
            det["items"],
            layout,
            completeness=det.get("completeness"),
            numbering_order=saved_settings["numbering_order"],
            unballooned_dimensions=saved_settings["unballooned_dimensions"],
            ignore_existing_balloons=(saved_settings["balloon_mode"] == "fresh"),
            vector_segments=getattr(pg, "vector_segments", None),
            page_kind=pg.page_kind,
            project_id=pid,
            budget=budget,
        )
        val = validate_items(assoc, layout, completeness=det.get("completeness"), tokens=pg.tokens)
        val = verify_and_recover_results(
            val,
            det["items"],
            pg.tokens,
            layout,
            pg.gray_image,
            image_clarity=pg.image_clarity,
            project_id=pid,
            budget=budget,
        )
        for _it in val.get("all_items") or []:
            if not _it.get("original_value"):
                _it["original_value"] = str(_it.get("raw_text") or _it.get("text") or "").strip()

        det_ocr_count = sum(
            1
            for it in det.get("items") or []
            if not it.get("in_ignored_view")
            and it.get("cls") not in ("balloon", "note", "datum_label", "title_block", "revision_table")
            and "ocr" in str(it.get("source") or "").lower()
        )
        drawing_info = {
            "pipeline_version": _INSPECTION_PIPELINE_VERSION,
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
            "image_clarity": pg.image_clarity,
            "verification": val.get("verification"),
            "ai_budget": budget.summary(),
        }
        state_data: dict[str, Any] = {
            "project_id": pid,
            "drawing_name": p.drawing_name,
            "tokens": pg.tokens,
            "layout": layout,
            "detected_items": det["items"],
            "settings": saved_settings,
            "validated": val,
            "drawing_info": drawing_info,
        }
        state_data = _render_and_save_reports(pid, p, state_data)
        return p, state_data


def _load_cached_stage3d(pid: str) -> Optional[dict[str, Any]]:
    cache_p = _inspection_dir(pid) / "stage6_to_8.json"
    if not cache_p.is_file():
        return None
    try:
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        if (
            isinstance(cached, dict)
            and cached.get("build3d")
            and cached.get("builder_version") == _INSPECTION_BUILDER_VERSION
        ):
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
    s3d = stage3d if stage3d is not None else _load_cached_stage3d(pid)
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

    clarity = val.get("image_clarity") or di.get("image_clarity") or {"is_clear": True, "quality": "clear", "message": ""}
    clarity_warning: Optional[str] = None
    if isinstance(clarity, dict) and not clarity.get("is_clear", True):
        clarity_warning = str(
            clarity.get("message")
            or "Image is not clear enough for reliable inspection — please upload a clear image."
        )
    verification = val.get("verification") or di.get("verification") or {}

    return {
        "project_id": pid,
        "drawing_name": data.get("drawing_name", ""),
        "drawing_size": sheet_size,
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
            "image_clarity": clarity,
            "clarity_warning": clarity_warning,
            "verification": verification,
        },
        "image_clarity": clarity,
        "clarity_warning": clarity_warning,
        "verification": verification,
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
        "feedback_saved": feedback_saved,
        "stage3d": _stage3d_response(pid, s3d, feedback_saved=feedback_saved) if s3d else None,
        "urls": {
            "overlay": f"/api/inspection/projects/{pid}/download/overlay?t={stamp}",
            "printable": f"/api/inspection/projects/{pid}/download/printable?t={stamp}",
            "printable_pdf": f"/api/inspection/projects/{pid}/download/printable_pdf?t={stamp}",
            "original": f"/api/inspection/projects/{pid}/download/original?t={stamp}",
            "xlsx": f"/api/inspection/projects/{pid}/download/xlsx?t={stamp}",
            "pdf": f"/api/inspection/projects/{pid}/download/pdf?t={stamp}",
            "json": f"/api/inspection/projects/{pid}/download/json?t={stamp}",
        },
    }


@router.post("/upload")
def upload_inspection_drawing(file: UploadFile = File(...), db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Fast Stage 1-5 upload endpoint creating a DrawingProject and running inspection BoC."""
    from app.modules.drawing_to_3d import ingest as legacy_ingest

    sess = _insp_session(request, db)
    _require_insp_step(sess, 1)
    owner_user_id = (sess.get("user_id") or "") if sess else ""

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
        owner_user_id=owner_user_id,
    )
    db.add(proj)
    db.commit()
    _, state_data = _ensure_project_inspection(db, pid, force=True, sess=sess)
    pub = _public_response(pid, state_data)
    record_activity(
        db=db,
        sess=sess,
        category="Inspection",
        action="INSPECTION_UPLOAD",
        project_id=pid,
        file_name=proj.drawing_name,
        status="success",
        summary=f"Inspection upload '{proj.drawing_name}' -> {len(pub.get('items') or pub.get('rows') or [])} inspection items",
        details={"project_id": pid, "drawing_name": proj.drawing_name, "summary": pub.get("summary")},
    )
    return pub


class InspectionSettingsBody(BaseModel):
    numbering_order: Optional[str] = None
    unballooned_dimensions: Optional[str] = None
    value_mode: Optional[str] = None
    balloon_mode: Optional[str] = None
    balloon_style: Optional[str] = None
    badge_shape: Optional[str] = None
    dim_color: Optional[str] = None
    gdt_color: Optional[str] = None
    ref_color: Optional[str] = None
    review_color: Optional[str] = None


def _apply_inspection_settings(
    db: Session,
    pid: str,
    *,
    numbering_order: Optional[str] = None,
    unballooned_dimensions: Optional[str] = None,
    value_mode: Optional[str] = None,
    balloon_mode: Optional[str] = None,
    balloon_style: Optional[str] = None,
    badge_shape: Optional[str] = None,
    dim_color: Optional[str] = None,
    gdt_color: Optional[str] = None,
    ref_color: Optional[str] = None,
    review_color: Optional[str] = None,
    force_refresh: bool = False,
    sess: dict | None = None,
) -> tuple[DrawingProject, dict[str, Any]]:
    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, force=force_refresh, sess=sess)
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
        if balloon_mode is not None:
            bm_clean = str(balloon_mode).strip().lower()
            if bm_clean not in ("fresh", "preserve_existing"):
                raise HTTPException(status_code=422, detail="balloon_mode must be 'fresh' or 'preserve_existing'")
            updated["balloon_mode"] = bm_clean
        if balloon_style is not None:
            bs_clean = str(balloon_style).strip().lower()
            if bs_clean not in ("outline_glow", "in_place_only", "solid"):
                raise HTTPException(status_code=422, detail="balloon_style must be 'outline_glow', 'in_place_only', or 'solid'")
            updated["balloon_style"] = bs_clean
        if badge_shape is not None:
            bsh_clean = str(badge_shape).strip().lower()
            if bsh_clean not in ("auto_cls", "endcaps", "capsule"):
                raise HTTPException(status_code=422, detail="badge_shape must be 'auto_cls', 'endcaps', or 'capsule'")
            updated["badge_shape"] = bsh_clean
        for c_key, c_val in (
            ("dim_color", dim_color),
            ("gdt_color", gdt_color),
            ("ref_color", ref_color),
            ("review_color", review_color),
        ):
            if c_val is not None:
                updated[c_key] = _clean_hex_color(c_val, cur[c_key])
        if updated != cur or "settings" not in data:
            out_dir = _inspection_dir(pid)
            sheet_path = out_dir / "sheet_gray.png"
            gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
            raw_items = data.get("detected_items")
            if raw_items is None:
                raw_items = (data.get("validated") or {}).get("all_items") or []
            layout = data.get("layout") or {}
            comp = (data.get("drawing_info") or {}).get("completeness")
            data["settings"] = updated
            assoc_changed = (
                updated["numbering_order"] != cur["numbering_order"]
                or updated["unballooned_dimensions"] != cur["unballooned_dimensions"]
                or updated["balloon_mode"] != cur["balloon_mode"]
            )
            visual_changed = any(
                updated[k] != cur[k]
                for k in ("balloon_style", "badge_shape", "dim_color", "gdt_color", "ref_color", "review_color")
            )
            if gray is not None and assoc_changed:
                assoc = associate_characteristics(
                    gray,
                    raw_items,
                    layout,
                    completeness=comp,
                    numbering_order=updated["numbering_order"],
                    unballooned_dimensions=updated["unballooned_dimensions"],
                    ignore_existing_balloons=(updated["balloon_mode"] == "fresh"),
                )
                val2 = validate_items(assoc, layout, tokens=data.get("tokens"), completeness=comp)
                clarity_d = (data.get("drawing_info") or {}).get("image_clarity")
                val2 = verify_and_recover_results(val2, raw_items, data.get("tokens"), layout, gray, image_clarity=clarity_d)
                data["validated"] = val2
                data.setdefault("drawing_info", {})["verification"] = val2.get("verification")
                data = _render_and_save_reports(pid, p, data)
            elif visual_changed:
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
    balloon_mode: Optional[str] = None,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Run (or load cached) Stages 1-4 inspection pipeline for an uploaded drawing."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    if numbering_order is not None or unballooned_dimensions is not None or value_mode is not None or balloon_mode is not None:
        _, data = _apply_inspection_settings(
            db,
            pid,
            numbering_order=numbering_order,
            unballooned_dimensions=unballooned_dimensions,
            value_mode=value_mode,
            balloon_mode=balloon_mode,
            force_refresh=refresh,
            sess=sess,
        )
    else:
        _, data = _ensure_project_inspection(db, pid, force=refresh, sess=sess)
    return _public_response(pid, data)


@router.post("/projects/{pid}/settings")
def update_inspection_settings(
    pid: str,
    body: InspectionSettingsBody,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Update inspection numbering / association / 3D value basis settings without re-OCR."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    _, data = _apply_inspection_settings(
        db,
        pid,
        numbering_order=body.numbering_order,
        unballooned_dimensions=body.unballooned_dimensions,
        value_mode=body.value_mode,
        balloon_mode=body.balloon_mode,
        balloon_style=body.balloon_style,
        badge_shape=body.badge_shape,
        dim_color=body.dim_color,
        gdt_color=body.gdt_color,
        ref_color=body.ref_color,
        review_color=body.review_color,
        sess=sess,
    )
    return _public_response(pid, data)


class ItemStyleBody(BaseModel):
    badge_shape: Optional[str] = None  # "" | "endcaps" | "capsule"
    balloon_color: Optional[str] = None  # "" | "#rrggbb"


@router.post("/projects/{pid}/items/{item_id}/style")
def update_inspection_item_style(
    pid: str,
    item_id: str,
    body: ItemStyleBody,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Customize a single balloon's badge shape and/or color without affecting other balloons."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, force=False, sess=sess)
        val = data.get("validated") or {}
        found = False
        for bucket in ("all_items", "items", "characteristics", "reference_items", "notes", "datum_links"):
            for it in val.get(bucket) or []:
                if isinstance(it, dict) and str(it.get("id") or "") == item_id:
                    found = True
                    parsed = it.setdefault("parsed", {})
                    if body.badge_shape is not None:
                        bs = str(body.badge_shape).strip().lower()
                        if bs not in ("", "auto", "endcaps", "capsule"):
                            raise HTTPException(status_code=422, detail="badge_shape must be '', 'endcaps', or 'capsule'")
                        bs_clean = "" if bs in ("", "auto") else bs
                        it["badge_shape"] = bs_clean
                        parsed["badge_shape"] = bs_clean
                    if body.balloon_color is not None:
                        bc_raw = str(body.balloon_color).strip()
                        bc_clean = "" if not bc_raw else _clean_hex_color(bc_raw, "")
                        it["balloon_color"] = bc_clean
                        parsed["balloon_color"] = bc_clean
        if not found:
            raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
        data = _render_and_save_reports(pid, p, data)
    return _public_response(pid, data)


class EditableRow(BaseModel):
    id: Optional[str] = None
    balloon: Any = None
    parameter: Optional[str] = None
    part_description: Optional[str] = None
    specification: Optional[str] = None
    source: Optional[str] = None  # existing | auto | added | user | none
    classification: Optional[str] = None  # KEY | SC | CC | none
    badge_shape: Optional[str] = None  # "" | endcaps | capsule
    balloon_color: Optional[str] = None  # "" | #rrggbb
    view: Optional[str] = None
    type: str = "linear"
    characteristic: str = ""
    unit: str = "mm"
    nominal: Optional[float] = None
    tol_plus: Optional[float] = None
    tol_minus: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    measured: Optional[float] = None
    description: Optional[str] = None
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

    spec_text = row.characteristic if row.characteristic != "" else (row.specification or "")
    cls_name = _cls_from_type(row.type, row.category)
    it["cls"] = cls_name
    if orig_item is not None and not it.get("original_value"):
        it["original_value"] = str(orig_item.get("raw_text") or orig_item.get("text") or spec_text or "").strip()
    elif orig_item is None and not it.get("original_value"):
        it["original_value"] = str(row.parameter if row.parameter not in (None, "") else spec_text).strip()
    it["text"] = spec_text
    if row.parameter is not None:
        it["parameter"] = str(row.parameter).strip()
    elif orig_item is None and "parameter" not in it:
        it["parameter"] = it["original_value"]
    if row.part_description is not None:
        it["part_description"] = str(row.part_description).strip()
    if row.view is not None:
        view_clean = str(row.view).strip()
        if orig_row is not None and view_clean != str(orig_row.get("view", "")):
            it["view_id"] = None
        it["view_label"] = view_clean
    elif orig_item is None and "view_label" not in it:
        it["view_label"] = ""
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
    if row.badge_shape is not None:
        bs_r = str(row.badge_shape).strip().lower()
        bs_clean = bs_r if bs_r in ("endcaps", "capsule") else ""
        it["badge_shape"] = bs_clean
        parsed["badge_shape"] = bs_clean
    if row.balloon_color is not None:
        bc_r = str(row.balloon_color).strip()
        bc_clean = _clean_hex_color(bc_r, "") if bc_r else ""
        it["balloon_color"] = bc_clean
        parsed["balloon_color"] = bc_clean

    if row.category == "reference":
        parsed["is_reference"] = True
        parsed["kind"] = "REFERENCE"
    else:
        parsed["is_reference"] = False
        if parsed.get("kind") == "REFERENCE":
            parsed["kind"] = "DIMENSION"

    if cls_name == "gdt_frame":
        gdt_try = parse_gdt_frame(spec_text, default_unit=row.unit or "mm")
        if gdt_try:
            cls_keep = parsed.get("classification")
            parsed.update(gdt_try)
            if cls_keep is not None:
                parsed["classification"] = cls_keep
        rt_low = str(row.type or "").strip().lower()
        if ":" in rt_low:
            explicit_gdt = rt_low.split(":", 1)[1].strip()
            if explicit_gdt and (not parsed.get("characteristic") or parsed.get("characteristic") == "unknown"):
                parsed["characteristic"] = explicit_gdt
        elif rt_low.startswith("gdt_"):
            explicit_gdt = rt_low[4:].strip()
            if explicit_gdt and (not parsed.get("characteristic") or parsed.get("characteristic") == "unknown"):
                parsed["characteristic"] = explicit_gdt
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
            and str(spec_text or "").strip() != str(orig_row.get("characteristic", "") or "").strip()
        )
        num_unchanged = (
            orig_row is not None
            and row.nominal == orig_row.get("nominal")
            and row.tol_plus == orig_row.get("tol_plus")
            and row.tol_minus == orig_row.get("tol_minus")
            and (row.min is None or row.min == orig_row.get("min"))
            and (row.max is None or row.max == orig_row.get("max"))
        )
        should_parse_text = (
            (row.nominal is None and row.min is None and row.max is None and bool(spec_text))
            or (char_changed and num_unchanged and bool(spec_text))
        )
        if should_parse_text:
            dim_try = parse_dimension(spec_text, default_unit=row.unit or "mm")
            if dim_try:
                cls_keep = parsed.get("classification")
                parsed.update(dim_try)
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

        ptype = _parsed_type_from_row(row.type, cls_name)
        if ptype:
            parsed["type"] = ptype

    it["unit"] = str(parsed.get("unit") or row.unit or "mm")
    it["parsed"] = parsed
    # User explicitly reviewed/edited row; raise confidence cleanly unless invalid values re-flag in validate_items
    it["confidence"] = float(row.confidence if row.confidence is not None else 1.0)
    it["needs_review"] = bool(row.needs_review)
    if row.description is not None:
        desc_clean = str(row.description).strip()
        orig_desc = str(
            orig_row.get("description") if (orig_row and orig_row.get("description") is not None)
            else (orig_row.get("notes", "") if orig_row else "")
        ).strip()
        if orig_row is None or desc_clean != orig_desc or "description" in it:
            it["description"] = desc_clean
    elif row.notes:
        notes_clean = str(row.notes).strip()
        orig_notes = str(orig_row.get("notes", "") if orig_row else "").strip()
        if orig_row is None or notes_clean != orig_notes:
            it["description"] = notes_clean
        if not orig_item:
            it["validation_messages"] = [notes_clean]
    return it


@router.post("/projects/{pid}/crop-ocr")
def crop_ocr_callout(pid: str, body: CropOcrBody, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Run OCR on a user-drawn image box and parse it into a ready-to-add balloon row."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    _, data = _ensure_project_inspection(db, pid, sess=sess)
    out_dir = _inspection_dir(pid)
    sheet_path = out_dir / "sheet_gray.png"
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

    layout = data.get("layout") or {}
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

    ai_provenance = None
    if (not raw_text) or (avg_conf < 0.75) or (gdt_parsed is None and dim_parsed is None):
        try:
            from inspection.ai_assist import recover_callout_crop_with_gemini

            vlm_res = recover_callout_crop_with_gemini(
                crop,
                ocr_text=raw_text,
                ocr_parsed=gdt_parsed or dim_parsed,
                default_unit=default_unit,
                project_id=pid,
                item_id="crop_ocr",
            )
            if vlm_res:
                ai_provenance = vlm_res.get("provenance")
                if not vlm_res.get("shadow_only"):
                    xchk = vlm_res.get("cross_check") or {}
                    vlm_txt = str(xchk.get("vlm_reading") or "").strip()
                    if vlm_txt and vlm_txt not in ("illegible", "not_a_dimension"):
                        v_gdt = parse_gdt_frame(vlm_txt, default_unit=default_unit)
                        v_dim = None if v_gdt else parse_dimension(vlm_txt, default_unit=default_unit)
                        if v_gdt or v_dim:
                            raw_text = vlm_txt
                            gdt_parsed = v_gdt
                            dim_parsed = v_dim
                            avg_conf = max(avg_conf, float(ai_provenance.get("confidence") or 0.8))
        except Exception as exc:
            logger.debug("Gemini crop-ocr assist skipped: %s", exc)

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
        "parameter": raw_text or "Manual callout",
        "part_description": "",
        "classification": cls_tag,
        "key_parameter": "" if cls_tag == "none" else cls_tag,
        "view": view_label,
        "type": row_type,
        "characteristic": raw_text or "Manual callout",
        "specification": raw_text or "Manual callout",
        "unit": unit,
        "nominal": nominal,
        "tol_plus": tol_plus,
        "tol_minus": tol_minus,
        "min": min_v,
        "max": max_v,
        "description": "",
        "notes": "",
        "category": category,
        "confidence": avg_conf if parsed_ok else 0.4,
        "needs_review": not parsed_ok,
        "bbox": [x0, y0, bw, bh],
        "action": "add",
        **({"ai_provenance": ai_provenance} if ai_provenance else {}),
    }
    return {
        "text": raw_text,
        "bbox": [x0, y0, bw, bh],
        "ocr_confidence": avg_conf,
        "parsed_ok": parsed_ok,
        "row": row_payload,
    }


@router.put("/projects/{pid}/report")
def update_inspection_report(
    pid: str,
    body: ReviewUpdateBody,
    feedback_dir: Optional[str] = None,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Apply user edits/adds/deletes/moves/renumbers, persist YOLO feedback crops/labels, and regenerate Excel/PDF/JSON."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    with _project_lock(pid):
        return _update_inspection_report_locked(pid=pid, body=body, feedback_dir=feedback_dir, db=db, sess=sess)


def _update_inspection_report_locked(
    pid: str,
    body: ReviewUpdateBody,
    feedback_dir: Optional[str] = None,
    db: Session = Depends(get_db),
    sess: dict | None = None,
) -> dict[str, Any]:
    p, data = _ensure_project_inspection(db, pid, sess=sess)
    out_dir = _inspection_dir(pid)
    color_sheet = out_dir / "sheet_color.png"
    sheet_img = color_sheet if color_sheet.is_file() else (out_dir / "sheet_gray.png")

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
        updated_item = _row_to_item(row, orig_item, orig_row=orig_row)

        if orig_item is None:
            updated_item["confidence"] = 1.0
            updated_item["needs_review"] = False
            if body.save_feedback:
                save_correction(
                    sheet_img,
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
            spec_val = row.characteristic if row.characteristic != "" else (row.specification or "")
            core_changed = (
                str(orig_row.get("characteristic", "")) != str(spec_val)
                or str(orig_row.get("type", "")) != str(row.type)
                or orig_row.get("nominal") != row.nominal
                or orig_row.get("tol_plus") != row.tol_plus
                or orig_row.get("tol_minus") != row.tol_minus
                or (row.min is not None and orig_row.get("min") != row.min)
                or (row.max is not None and orig_row.get("max") != row.max)
                or str(orig_row.get("unit", "")) != str(row.unit)
                or (row.view is not None and str(orig_row.get("view", "")) != str(row.view))
            )
            meta_changed = (
                (row.classification not in (None, "") and str(orig_row.get("classification", "none")) != str(row.classification))
                or (row.source not in (None, "") and str(orig_row.get("source", "")) != str(row.source))
                or (
                    row.parameter is not None
                    and str(orig_row.get("parameter") if orig_row.get("parameter") is not None else orig_row.get("original_value", "")) != str(row.parameter)
                )
                or (row.part_description is not None and str(orig_row.get("part_description", "")) != str(row.part_description))
                or (
                    row.description is not None
                    and str(orig_row.get("description") if orig_row.get("description") is not None else orig_row.get("notes", "")) != str(row.description)
                )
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
                        sheet_img,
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
                    sheet_img,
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
    data["validated"] = validate_items(
        rebuilt_assoc,
        data.get("layout"),
        tokens=data.get("tokens"),
        completeness=(data.get("drawing_info") or {}).get("completeness"),
    )
    data = _render_and_save_reports(pid, p, data)
    try:
        from app.modules.drawing_to_3d import feasibility_service as _feas_svc
        _feas_svc.propagate_universal_sync(db, p)
    except Exception as exc:
        logger.debug("Universal feasibility sync after inspection review update skipped for %s: %s", pid, exc)
    stage3d: Optional[dict[str, Any]] = None
    if body.rebuild_3d:
        try:
            stage3d = _run_stage6_to_8(pid, p, data, db=db)
        except Exception as exc:
            logger.warning("3D rebuild after table update skipped for %s: %s", pid, exc)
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
    """Build 3D input characteristics strictly from Measurement Feasibility / 2D Diagram detections."""
    chars = [dict(c) for c in (val.get("characteristics") or [])]
    if db is None:
        return chars
    try:
        from app.db import DrawingParameter

        params = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == pid).all()
        if not params and not chars:
            from app.modules.drawing_to_3d.feasibility_service import sync_project_parameters
            sync_project_parameters(db, _project_or_404(db, pid))
            params = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == pid).all()
    except Exception:
        return chars

    known_ids = {str(c.get("id") or "") for c in chars if c.get("id")}
    known_specs = {
        str(c.get("original_value") or c.get("characteristic") or c.get("text") or "").strip().lower()
        for c in chars
    }
    has_boc_chars = len(chars) > 0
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
        # When Stage 1-5 BoC inspection rows exist, ignore stale legacy dim_* or old inspection_row_id
        # rows unless DXF vector or manually added/edited by the user.
        loc_str = str(interp.get("source_location") or getattr(dp, "source_location", "") or "").lower()
        if has_boc_chars and dp.inspection_row_id and "manual" not in loc_str:
            continue
        if has_boc_chars and str(dp.parameter_key or "").startswith("dim_"):
            if "dxf" not in loc_str and "manual" not in loc_str:
                continue
        unit = str(interp.get("unit") or "mm")
        pdim = parse_dimension(spec, default_unit=unit)
        nom_fallback = interp.get("nominal") if interp.get("nominal") is not None else interp.get("numeric_value")
        if pdim is None and nom_fallback is not None:
            nom_v = float(nom_fallback)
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


def _run_stage6_to_8(
    pid: str,
    p: DrawingProject,
    data: dict[str, Any],
    *,
    feature_spec_override: dict[str, Any] | None = None,
    db: Optional[Session] = None,
) -> dict[str, Any]:
    out_dir = _inspection_dir(pid)
    sheet_path = out_dir / "sheet_gray.png"
    gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
    layout = data.get("layout") or {}
    val = data.get("validated") or {}
    tokens = data.get("tokens") or []
    value_mode = _project_settings(data).get("value_mode", "nominal")

    from app.gemini_client import DrawingBudgetTracker

    budget = DrawingBudgetTracker(project_id=pid)
    views_file = out_dir / "views.json"
    views_res = analyze_views(val, layout=layout, gray=gray, tokens=tokens, out_path=views_file, project_id=pid, budget=budget)

    if feature_spec_override is not None:
        feat_spec = feature_spec_override
    else:
        mf_chars = _characteristics_from_measurement_feasibility(db, pid, val)
        try:
            src_drawing_path: Optional[Path] = _resolve_project_drawing_file(p)
        except Exception:
            src_drawing_path = None
        feat_spec = extract_features(
            views_res,
            mf_chars,
            layout=layout,
            gray=gray,
            value_mode=value_mode,
            drawing_name=p.drawing_name,
            source_path=src_drawing_path,
            project_id=pid,
            budget=budget,
        )

    build_res = build_solid_from_features(feat_spec, out_dir=out_dir, stem="inspection_model")
    model_spec = tree_to_feature_spec(build_res["feature_tree"]) if build_res.get("feature_tree") else feat_spec
    cad_program = write_parametric_program(model_spec, out_dir)
    val3d = validate_3d_model(
        build_res,
        feat_spec,
        views_result=views_res,
        layout=layout,
        gray=gray,
        out_dir=out_dir,
        stem="inspection_model",
        project_id=pid,
        budget=budget,
    )

    stage3d = {
        "builder_version": _INSPECTION_BUILDER_VERSION,
        "views": views_res,
        "feature_spec": feat_spec,
        "build3d": build_res,
        "cad_program": cad_program,
        "validation3d": val3d,
        "value_mode": value_mode,
        "ai_budget": budget.summary(),
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    _atomic_write_text(
        out_dir / "stage6_to_8.json",
        json.dumps(stage3d, indent=2, ensure_ascii=False, default=str),
    )
    if db is not None:
        _sync_rows_to_d3_project(db, p, data, stage3d)
    return stage3d


def _stage3d_response(pid: str, stage3d: dict[str, Any], feedback_saved: int = 0) -> dict[str, Any]:
    stamp = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    return {
        "project_id": pid,
        "views": stage3d["views"],
        "feature_spec": stage3d["feature_spec"],
        "build3d": stage3d["build3d"],
        "cad_program": stage3d.get("cad_program", {}),
        "validation3d": stage3d["validation3d"],
        "feedback_saved": feedback_saved,
        "urls": {
            "glb": f"/api/inspection/projects/{pid}/download/glb?t={stamp}",
            "step": f"/api/inspection/projects/{pid}/download/step?t={stamp}",
            "stl": f"/api/inspection/projects/{pid}/download/stl?t={stamp}",
            "reprojection": f"/api/inspection/projects/{pid}/download/reprojection?t={stamp}",
            "views": f"/api/inspection/projects/{pid}/download/views?t={stamp}",
            "xlsx": f"/api/inspection/projects/{pid}/download/xlsx?t={stamp}",
            "pdf": f"/api/inspection/projects/{pid}/download/pdf?t={stamp}",
            "json": f"/api/inspection/projects/{pid}/download/json?t={stamp}",
            "cad_source": f"/api/inspection/projects/{pid}/download/cad-source?t={stamp}",
            "cad_params": f"/api/inspection/projects/{pid}/download/cad-params?t={stamp}",
            "cad_features": f"/api/inspection/projects/{pid}/download/cad-features?t={stamp}",
        },
    }


@router.post("/projects/{pid}/build3d")
def build_inspection_3d(
    pid: str,
    refresh: bool = False,
    value_mode: Optional[str] = None,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Run Stages 6-8 (views -> features -> STEP/STL/GLB -> bounding-box/weight/re-projection validation)."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    if value_mode is not None:
        p, data = _apply_inspection_settings(db, pid, value_mode=value_mode, sess=sess)
    else:
        p, data = _ensure_project_inspection(db, pid, sess=sess)
    out_dir = _inspection_dir(pid)
    cache_p = out_dir / "stage6_to_8.json"
    expected_mode = _project_settings(data).get("value_mode", "nominal")
    if cache_p.is_file() and not refresh:
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            cached_mode = cached.get("value_mode") or (cached.get("feature_spec") or {}).get("value_mode") or "nominal"
            if (
                cached.get("build3d")
                and cached_mode == expected_mode
                and cached.get("builder_version") == _INSPECTION_BUILDER_VERSION
            ):
                return _stage3d_response(pid, cached)
        except Exception:
            pass
    stage3d = _run_stage6_to_8(pid, p, data, db=db)
    out3d = _stage3d_response(pid, stage3d)
    record_activity(
        db=db,
        sess=sess,
        category="3D CAD",
        action="INSPECTION_BUILD_3D",
        project_id=pid,
        file_name=p.drawing_name,
        status="success",
        summary=f"Built Stage 6-8 3D CAD & validation for '{p.drawing_name}'",
        details={"project_id": pid, "value_mode": expected_mode, "validation": (out3d.get("build3d") or {}).get("validation")},
    )
    return out3d


class FeaturesUpdateBody(BaseModel):
    features: list[dict[str, Any]] = Field(default_factory=list)
    part_class: Optional[str] = None
    unit: Optional[str] = None
    save_feedback: bool = True


class FeatureTreeAnswersBody(BaseModel):
    """Structured edits from the guided 3D review panel."""

    answers: list[dict[str, Any]] = Field(default_factory=list)


@router.put("/projects/{pid}/features")
def update_inspection_features(
    pid: str,
    body: FeaturesUpdateBody,
    feedback_dir: Optional[str] = None,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Rebuild 3D CAD & re-validate from user-edited features, syncing reports and saving /feedback/."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p, data = _ensure_project_inspection(db, pid, sess=sess)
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

    for idx_f, nf in enumerate(new_feats):
        old_f = prev_feats[idx_f] if idx_f < len(prev_feats) else {}
        changed_keys = [
            k
            for k in (
                "diameter", "major_diameter", "pitch", "tap_drill_diameter",
                "length", "width", "thickness", "depth", "size", "radius",
                "across_flats", "start_diameter", "end_diameter",
                "groove_diameter", "module", "teeth", "qty",
            )
            if nf.get(k) != old_f.get(k)
        ]
        if not changed_keys:
            continue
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
        if src_item is not None:
            parsed = dict(src_item.get("parsed") or {})
            for primary_k in ("diameter", "length", "size", "radius", "depth"):
                if nf.get(primary_k) is not None and primary_k in changed_keys:
                    parsed["nominal"] = float(nf[primary_k])
                    tp = float(parsed.get("tol_plus") or 0.0) if parsed.get("tol_plus") is not None else None
                    tm = float(parsed.get("tol_minus") or 0.0) if parsed.get("tol_minus") is not None else None
                    if tp is not None:
                        parsed["max"] = float(nf[primary_k]) + tp
                    if tm is not None:
                        parsed["min"] = float(nf[primary_k]) - tm
                    break
            src_item["parsed"] = parsed
            src_item["confidence"] = 1.0
            src_item["needs_review"] = False

    if fb_count > 0:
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
        "part_classification": prev_spec.get("part_classification") or {},
        "features": new_feats,
        "build_warnings": [],
    }
    stage3d = _run_stage6_to_8(pid, p, data, feature_spec_override=new_spec)
    return _stage3d_response(pid, stage3d, feedback_saved=fb_count)


@router.get("/projects/{pid}/feature-tree")
def get_inspection_feature_tree(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Return the stable, reviewable CAD feature tree and open questions."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p, data = _ensure_project_inspection(db, pid, sess=sess)
    stage3d = _load_cached_stage3d(pid) or _run_stage6_to_8(pid, p, data, db=db)
    build = stage3d.get("build3d") or {}
    return {
        "project_id": pid,
        "feature_tree": build.get("feature_tree"),
        "review_questions": build.get("review_questions") or [],
        "build3d": build,
    }


@router.post("/projects/{pid}/feature-tree/answers")
def answer_inspection_feature_tree(
    pid: str,
    body: FeatureTreeAnswersBody,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Apply guided feature answers, rebuild deterministically, and revalidate."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p, data = _ensure_project_inspection(db, pid, sess=sess)
    stage3d = _load_cached_stage3d(pid) or _run_stage6_to_8(pid, p, data, db=db)
    old_tree = (stage3d.get("build3d") or {}).get("feature_tree")
    if not isinstance(old_tree, dict):
        raise HTTPException(status_code=409, detail="No feature tree is available for this drawing")
    new_tree = apply_feature_answers(old_tree, body.answers)
    rebuilt_spec = tree_to_feature_spec(new_tree)
    rebuilt = _run_stage6_to_8(pid, p, data, feature_spec_override=rebuilt_spec, db=db)
    return _stage3d_response(pid, rebuilt)


@router.get("/projects/{pid}/download/{kind}")
def download_inspection_artifact(pid: str, kind: str, db: Session = Depends(get_db), request: Request = None) -> FileResponse:
    """Download reports, generated parametric CAD source, CAD files, views, or overlays."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    with _project_lock(pid):
        p, _ = _ensure_project_inspection(db, pid, sess=sess)
        out_dir = _inspection_dir(pid)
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
            "cad-source": (
                out_dir / "inspection_model.py",
                f"{base_name}_parametric_model.py",
                "text/x-python",
            ),
            "cad-params": (
                out_dir / "inspection_model_params.json",
                f"{base_name}_cad_parameters.json",
                "application/json",
            ),
            "cad-features": (
                out_dir / "inspection_model_features.json",
                f"{base_name}_cad_features.json",
                "application/json",
            ),
            "overlay": (
                out_dir / "overlay.png",
                f"{base_name}_balloons_overlay.png",
                "image/png",
            ),
            "printable": (
                out_dir / "printable_sheet.png",
                f"{base_name}_shopfloor_print.png",
                "image/png",
            ),
            "printable_pdf": (
                out_dir / "printable_sheet.pdf",
                f"{base_name}_shopfloor_print.pdf",
                "application/pdf",
            ),
            "reprojection": (
                out_dir / "inspection_model_reprojection_overlay.png",
                f"{base_name}_reprojection_overlay.png",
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
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail=f"Inspection {kind} file not generated yet")
        if kind == "xlsx" and not zipfile.is_zipfile(fpath):
            raise HTTPException(status_code=503, detail="Inspection Excel report is unavailable or corrupted")
        return FileResponse(fpath, filename=fname, media_type=media, headers={"Cache-Control": "no-store"})


@router.get("/feedback")
def get_feedback_summary(feedback_dir: Optional[str] = None) -> dict[str, Any]:
    """List saved YOLO feedback crops, labels, and user correction records."""
    return list_feedback_records(feedback_dir=feedback_dir)
