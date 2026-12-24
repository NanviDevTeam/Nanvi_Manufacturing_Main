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
from inspection import drawto3d_balloon_assist
from inspection import drawto3d_engine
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


def _resolve_drawto3d_drawing_file(p: DrawingProject) -> Path:
    """Resolve the true source drawing file for DrawTo3D (supports PDF, DXF, PNG, JPG, TIF, BMP)."""
    supported = {".pdf", ".dxf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    folder = services.get_project_folder(p)
    for cand in sorted(folder.glob("original.*")):
        if cand.is_file() and cand.stat().st_size > 0 and cand.suffix.lower() in supported:
            return cand
    if p.original_file:
        op = Path(p.original_file)
        if op.is_file() and op.stat().st_size > 0 and op.suffix.lower() in supported:
            return op
    for name in ("dxf_render.png", "preview.png", "enhanced.png", "page_1.png", "annotated.png"):
        cand = folder / name
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    raise HTTPException(status_code=404, detail="Drawing source file not found for DrawTo3D conversion")


def _project_drawto3d_settings(data: Optional[dict[str, Any]]) -> dict[str, Any]:
    raw = (data or {}).get("drawto3d_settings")
    if not isinstance(raw, dict):
        raw = {}
    vals = raw.get("values")
    clean_vals: dict[str, float] = {}
    if isinstance(vals, dict):
        for k, v in vals.items():
            try:
                clean_vals[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
    return {
        "material": str(raw.get("material") or "Polished steel"),
        "values": clean_vals,
        "manual_part": raw.get("manual_part") if isinstance(raw.get("manual_part"), dict) else None,
    }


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
                    tokens=state_data.get("tokens") or [],
                    show_review_status=True,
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
            try:
                from inspection.as9102_export import export_as9102_excel, export_vector_ballooned_pdf

                as9102_path = out_dir / "inspection_as9102.xlsx"
                as_meta = export_as9102_excel(
                    val_result,
                    layout,
                    out_path=as9102_path,
                    drawing_name=p.drawing_name or pid,
                    settings=_project_settings(state_data),
                    sheet_count=int(drawing_info.get("page_count") or 1),
                )
                state_data["reports"]["as9102_xlsx_path"] = str(as9102_path)
                state_data["export_gate"] = as_meta["export_gate"]

                src_f = _resolve_project_drawing_file(p)
                if gray is not None and src_f.is_file():
                    bp_path = out_dir / "ballooned_vector.pdf"
                    export_vector_ballooned_pdf(
                        src_f,
                        val_result,
                        image_size=(gray.shape[1], gray.shape[0]),
                        out_path=bp_path,
                        mode="released" if as_meta["export_gate"]["can_release"] else "draft",
                    )
                    state_data["reports"]["ballooned_pdf_path"] = str(bp_path)
            except Exception as _as_exc:
                logger.debug("AS9102/vector PDF export skipped for %s: %s", pid, _as_exc)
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
    upref = str(raw.get("unit_preference") or "auto").strip().lower()
    if upref not in ("auto", "mm", "in"):
        upref = "auto"
    return {
        "numbering_order": order,
        "unballooned_dimensions": unb,
        "value_mode": vmode,
        "balloon_mode": bmode,
        "balloon_style": bstyle,
        "badge_shape": bshape,
        "unit_preference": upref,
        "dim_color": _clean_hex_color(raw.get("dim_color"), "#1d4ed8"),
        "gdt_color": _clean_hex_color(raw.get("gdt_color"), "#0f766e"),
        "ref_color": _clean_hex_color(raw.get("ref_color"), "#475569"),
        "review_color": _clean_hex_color(raw.get("review_color"), "#dc2626"),
    }


_INSPECTION_PIPELINE_VERSION = 57
_ROWS_SCHEMA_VERSION = 3
_INSPECTION_BUILDER_VERSION = 29


def _load_drawto3d_settings_file(pid: str) -> dict[str, Any]:
    path = _inspection_dir(pid) / "drawto3d_settings.json"
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return _project_drawto3d_settings({"drawto3d_settings": raw})
        except Exception:
            pass
    return {"material": "Polished steel", "values": {}, "manual_part": None}


def _save_drawto3d_settings_file(pid: str, **updates: Any) -> dict[str, Any]:
    cur = _load_drawto3d_settings_file(pid)
    for k, v in updates.items():
        if v is not None:
            cur[k] = v
    _atomic_write_text(
        _inspection_dir(pid) / "drawto3d_settings.json",
        json.dumps(cur, indent=2, ensure_ascii=False, default=str),
    )
    return cur


def _project_for_drawto3d(db: Session, pid: str, sess: dict | None = None) -> DrawingProject:
    """Fetch project ownership only — DrawTo3D does NOT depend on Stage 1-5 inspection/OCR/BoC state."""
    return _project_or_404(db, pid, sess=sess)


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
        pages = ingest_drawing(src_file, max_pages=25)
        if not pages:
            raise HTTPException(status_code=500, detail="Failed to ingest drawing")
        pg = pages[0]
        sheets_meta = [
            {
                "page": int(sp.page),
                "width": int(sp.width),
                "height": int(sp.height),
                "page_kind": sp.page_kind,
                "token_count": len(sp.tokens or []),
                "ocr_engine": sp.ocr_engine,
            }
            for sp in pages
        ]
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
            vector_segments=getattr(pg, "vector_segments", None),
            project_id=pid,
            budget=budget,
            preferred_unit=None if saved_settings["unit_preference"] == "auto" else saved_settings["unit_preference"],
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
        # Additive DrawTo3D precision cross-check (keeps GD&T, surface finish, notes & balloons intact).
        try:
            _src_for_xc = _resolve_drawto3d_drawing_file(p)
            val, d23_xc = drawto3d_balloon_assist.cross_check_ballooning(
                _src_for_xc,
                val,
                page_size=(pg.width, pg.height),
            )
        except Exception as _xc_exc:
            logger.debug("DrawTo3D ballooning cross-check skipped for %s: %s", pid, _xc_exc)
            d23_xc = {"ok": False, "skipped": True, "reason": str(_xc_exc)}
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
            "page_count": len(pages),
            "sheets": sheets_meta,
            "yolo_status": det["yolo_status"],
            "completeness": det.get("completeness"),
            "image_clarity": pg.image_clarity,
            "verification": val.get("verification"),
            "drawto3d_crosscheck": d23_xc,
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


def _is_usable_drawto3d_cache(cached: Any) -> bool:
    """Return True if a saved `stage6_to_8.json` is a valid DrawTo3D result ready to open from history."""
    if not isinstance(cached, dict) or not isinstance(cached.get("build3d"), dict):
        return False
    is_d23 = cached.get("engine") == "drawto3d" or isinstance(cached.get("drawto3d"), dict)
    if not is_d23:
        return False
    b3d = cached["build3d"]
    if b3d.get("ok"):
        glb = b3d.get("glb_path")
        if glb and not Path(glb).is_file():
            return False
    return True


def _load_cached_stage3d(pid: str) -> Optional[dict[str, Any]]:
    cache_p = _inspection_dir(pid) / "stage6_to_8.json"
    if not cache_p.is_file():
        return None
    try:
        cached = json.loads(cache_p.read_text(encoding="utf-8"))
        # Always serve saved DrawTo3D history straight from disk — never force a re-run when opening from history.
        if _is_usable_drawto3d_cache(cached):
            return cached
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
            "drawto3d_prepass": di.get("drawto3d_prepass"),
            "drawto3d_crosscheck": di.get("drawto3d_crosscheck") or val.get("drawto3d_crosscheck"),
        },
        "image_clarity": clarity,
        "clarity_warning": clarity_warning,
        "verification": verification,
        "hybrid_banner": hybrid_banner,
        "yolo_status": di.get("yolo_status") or val.get("yolo_status"),
        "missing_balloons": list(val.get("missing_balloons") or []),
        "missing_tail_balloons": list(val.get("missing_tail_balloons") or []),
        "balloon_sequence_warnings": list(val.get("balloon_sequence_warnings") or []),
        "handwritten_redlines": list(val.get("handwritten_redlines") or []),
        "targeted_recheck": val.get("targeted_recheck"),
        "export_gate": data.get("export_gate") or val.get("export_gate") or {},
        "page_count": int(di.get("page_count") or 1),
        "sheets": list(di.get("sheets") or []),
        "applied_profile": layout.get("applied_profile"),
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
            "as9102_xlsx": f"/api/inspection/projects/{pid}/download/as9102-xlsx?t={stamp}",
            "ballooned_pdf": f"/api/inspection/projects/{pid}/download-ballooned-pdf?mode={'released' if (data.get('export_gate') or val.get('export_gate') or {}).get('can_release') else 'draft'}&t={stamp}",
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
    unit_preference: Optional[str] = None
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
    unit_preference: Optional[str] = None,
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
        if unit_preference is not None:
            up_clean = str(unit_preference).strip().lower()
            if up_clean not in ("auto", "mm", "in"):
                raise HTTPException(status_code=422, detail="unit_preference must be 'auto', 'mm', or 'in'")
            updated["unit_preference"] = up_clean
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
                or updated["unit_preference"] != cur["unit_preference"]
            )
            visual_changed = any(
                updated[k] != cur[k]
                for k in ("balloon_style", "badge_shape", "dim_color", "gdt_color", "ref_color", "review_color")
            )
            if gray is not None and assoc_changed:
                if updated["unit_preference"] != cur["unit_preference"]:
                    _pref_u = None if updated["unit_preference"] == "auto" else updated["unit_preference"]
                    _det_u = detect_items(
                        gray,
                        data.get("tokens") or [],
                        [],
                        layout,
                        project_id=pid,
                        preferred_unit=_pref_u,
                    )
                    raw_items = _det_u["items"]
                    comp = _det_u.get("completeness") or comp
                    data.setdefault("drawing_info", {})["preferred_unit"] = _det_u.get("preferred_unit")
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
        unit_preference=body.unit_preference,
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
    data: Optional[dict[str, Any]] = None,
    *,
    feature_spec_override: dict[str, Any] | None = None,
    db: Optional[Session] = None,
    values: Optional[dict[str, float]] = None,
    material_name: Optional[str] = None,
    remember_choices: bool = False,
    manual_part: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run DrawTo3D top-to-bottom solely from the uploaded drawing file. Legacy 3D logic is disconnected."""
    if feature_spec_override is not None:
        raise HTTPException(
            status_code=410,
            detail="Legacy 3D feature builder is disconnected. Use DrawTo3D endpoints instead.",
        )
    out_dir = _inspection_dir(pid)
    d23_cfg = _load_drawto3d_settings_file(pid)
    active_material = material_name if material_name is not None else d23_cfg["material"]
    active_values = values if values is not None else (d23_cfg["values"] or None)
    src_path = _resolve_drawto3d_drawing_file(p)

    if manual_part is not None:
        stage3d = drawto3d_engine.build_manual_part(
            src_path,
            manual_part,
            out_dir=out_dir,
            stem="inspection_model",
            material_name=active_material,
        )
    else:
        stage3d = drawto3d_engine.convert_with_drawto3d(
            src_path,
            out_dir=out_dir,
            stem="inspection_model",
            values=active_values,
            material_name=active_material,
            remember_choices=remember_choices,
        )
    stage3d["builder_version"] = _INSPECTION_BUILDER_VERSION
    stage3d["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    _atomic_write_text(
        out_dir / "stage6_to_8.json",
        json.dumps(stage3d, indent=2, ensure_ascii=False, default=str),
    )
    return stage3d


def _stage3d_response(pid: str, stage3d: dict[str, Any], feedback_saved: int = 0) -> dict[str, Any]:
    stamp = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    return {
        "project_id": pid,
        "engine": "drawto3d",
        "views": stage3d["views"],
        "feature_spec": stage3d["feature_spec"],
        "build3d": stage3d["build3d"],
        "cad_program": stage3d.get("cad_program", {}),
        "validation3d": stage3d["validation3d"],
        "drawto3d": stage3d.get("drawto3d"),
        "feedback_saved": feedback_saved,
        "urls": {
            "glb": f"/api/inspection/projects/{pid}/drawto3d/download/glb?t={stamp}",
            "cutaway_glb": f"/api/inspection/projects/{pid}/drawto3d/download/cutaway-glb?t={stamp}",
            "step": f"/api/inspection/projects/{pid}/drawto3d/download/step?t={stamp}",
            "stl": f"/api/inspection/projects/{pid}/drawto3d/download/stl?t={stamp}",
            "reprojection": f"/api/inspection/projects/{pid}/drawto3d/download/reprojection?t={stamp}",
            "cutaway": f"/api/inspection/projects/{pid}/drawto3d/download/cutaway?t={stamp}",
            "drawto3d_report": f"/api/inspection/projects/{pid}/drawto3d/download/drawto3d-report?t={stamp}",
            "sheet_image": f"/api/inspection/projects/{pid}/drawto3d/sheet-image?t={stamp}",
            "views": f"/api/inspection/projects/{pid}/download/views?t={stamp}",
            "xlsx": f"/api/inspection/projects/{pid}/download/xlsx?t={stamp}",
            "pdf": f"/api/inspection/projects/{pid}/download/pdf?t={stamp}",
            "json": f"/api/inspection/projects/{pid}/download/json?t={stamp}",
        },
    }


class Build3dRequestBody(BaseModel):
    values: Optional[dict[str, float]] = None
    material: Optional[str] = None
    remember_choices: bool = False


class DrawTo3DValidateValuesBody(BaseModel):
    values: dict[str, Any] = Field(default_factory=dict)
    last_key: Optional[str] = None


class DrawTo3DManualBuildBody(BaseModel):
    outside: list[dict[str, float]] = Field(default_factory=list)
    inside: list[dict[str, float]] = Field(default_factory=list)
    bore_offset: float = 0.0
    cuts: list[dict[str, Any]] = Field(default_factory=list)
    edges: dict[str, Any] = Field(default_factory=dict)
    material: Optional[str] = None


class DrawTo3DMaterialBody(BaseModel):
    material: str = "Polished steel"


@router.post("/projects/{pid}/build3d")
def build_inspection_3d(
    pid: str,
    refresh: bool = False,
    material: Optional[str] = None,
    body: Optional[Build3dRequestBody] = None,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Run DrawTo3D top-to-bottom solely from the uploaded drawing file (zero system-input dependency)."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    chosen_material = (body.material if body and body.material else None) or material
    chosen_values = body.values if body and body.values is not None else None
    remember_choices = bool(body.remember_choices) if body else False

    if chosen_material is not None or chosen_values is not None:
        with _project_lock(pid):
            _save_drawto3d_settings_file(
                pid,
                material=chosen_material,
                values=chosen_values,
            )

    out_dir = _inspection_dir(pid)
    cache_p = out_dir / "stage6_to_8.json"
    if cache_p.is_file() and not refresh and chosen_values is None and chosen_material is None:
        try:
            cached = json.loads(cache_p.read_text(encoding="utf-8"))
            if _is_usable_drawto3d_cache(cached):
                resp = _stage3d_response(pid, cached)
                resp["from_history"] = True
                return resp
        except Exception:
            pass
    try:
        stage3d = _run_stage6_to_8(
            pid,
            p,
            db=db,
            values=chosen_values,
            material_name=chosen_material,
            remember_choices=remember_choices,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    out3d = _stage3d_response(pid, stage3d)
    record_activity(
        db=db,
        sess=sess,
        category="3D CAD",
        action="DRAWTO3D_BUILD",
        project_id=pid,
        file_name=p.drawing_name,
        status="success" if (out3d.get("build3d") or {}).get("ok") else "warning",
        summary=f"Built DrawTo3D model for '{p.drawing_name}' ({(out3d.get('drawto3d') or {}).get('verdict', '-')})",
        details={"project_id": pid, "engine": "drawto3d", "validation": (out3d.get("build3d") or {}).get("validation")},
    )
    return out3d


@router.get("/projects/{pid}/drawto3d/materials")
def get_drawto3d_materials(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """List DrawTo3D's 14 materials and the project's currently selected appearance."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    _project_for_drawto3d(db, pid, sess=sess)
    return {
        "project_id": pid,
        "selected": _load_drawto3d_settings_file(pid)["material"],
        "materials": drawto3d_engine.list_materials(),
    }


@router.get("/projects/{pid}/drawto3d/open-sizes")
def get_drawto3d_open_sizes(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Return DrawTo3D open tolerance sizes, limits, chain constraints, and remembered values."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    src = _resolve_drawto3d_drawing_file(p)
    res = drawto3d_engine.get_open_sizes(src)
    res["project_id"] = pid
    res["saved_values"] = _load_drawto3d_settings_file(pid)["values"]
    return res


@router.post("/projects/{pid}/drawto3d/validate-values")
def validate_drawto3d_values(
    pid: str,
    body: DrawTo3DValidateValuesBody,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Check user-chosen open sizes against limits and tolerance chains via DrawTo3D `OpenSizes.fit`."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    src = _resolve_drawto3d_drawing_file(p)
    try:
        return drawto3d_engine.validate_open_sizes(src, body.values, last_key=body.last_key)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/projects/{pid}/drawto3d/manual-suggestion")
def get_drawto3d_manual_suggestion(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Suggest initial steps/holes/edges for DrawTo3D's manual part entry form."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    src = _resolve_drawto3d_drawing_file(p)
    res = drawto3d_engine.suggest_manual_part(src)
    res["project_id"] = pid
    return res


@router.post("/projects/{pid}/drawto3d/manual-build")
def build_drawto3d_manual_part(
    pid: str,
    body: DrawTo3DManualBuildBody,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Build a revolved/bored/cut part entered by hand via DrawTo3D `core.manual.build_by_hand`."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    payload = body.model_dump()
    material_name = body.material or _load_drawto3d_settings_file(pid)["material"]
    with _project_lock(pid):
        _save_drawto3d_settings_file(pid, material=material_name, manual_part=payload)
    try:
        stage3d = _run_stage6_to_8(
            pid,
            p,
            db=db,
            material_name=material_name,
            manual_part=payload,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _stage3d_response(pid, stage3d)


@router.post("/projects/{pid}/drawto3d/material")
def set_drawto3d_material(
    pid: str,
    body: DrawTo3DMaterialBody,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Set DrawTo3D appearance material and re-export colored STEP AP214 instantly (zero OCR/rebuild)."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    mat_name = body.material or "Polished steel"
    with _project_lock(pid):
        cfg = _save_drawto3d_settings_file(pid, material=mat_name)
    out_dir = _inspection_dir(pid)
    cached = _load_cached_stage3d(pid)
    step_path = out_dir / "inspection_model.step"
    if cached and (cached.get("build3d") or {}).get("ok") and step_path.is_file():
        reexported = drawto3d_engine.reexport_step_with_material(step_path, mat_name)
        if reexported:
            cached.setdefault("drawto3d", {})["appearance"] = mat_name
            _atomic_write_text(
                out_dir / "stage6_to_8.json",
                json.dumps(cached, indent=2, ensure_ascii=False, default=str),
            )
            return _stage3d_response(pid, cached)
    manual_saved = cfg["manual_part"] if (cached and (cached.get("drawto3d") or {}).get("mode") == "manual") else None
    stage3d = _run_stage6_to_8(
        pid,
        p,
        db=db,
        material_name=mat_name,
        manual_part=manual_saved,
    )
    return _stage3d_response(pid, stage3d)


@router.get("/projects/{pid}/drawto3d/face-info")
def get_drawto3d_face_info(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Return DrawTo3D per-face metadata linked to drawing dimensions."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    stage3d = _load_cached_stage3d(pid) or _run_stage6_to_8(pid, p, db=db)
    d23 = stage3d.get("drawto3d") or {}
    return {
        "project_id": pid,
        "face_info": d23.get("face_info") or [],
        "annotations": d23.get("annotations"),
        "dimension_use": d23.get("dimension_use") or [],
    }


@router.post("/projects/{pid}/drawto3d/crosscheck-balloons")
def crosscheck_balloons_with_drawto3d(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Run DrawTo3D precision cross-check on an existing project's ballooning characteristics."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p, data = _ensure_project_inspection(db, pid, sess=sess)
    src = _resolve_drawto3d_drawing_file(p)
    di = data.get("drawing_info") or {}
    val = data.get("validated") or {}
    page_size = (float(di.get("width") or 0.0), float(di.get("height") or 0.0))
    val, d23_xc = drawto3d_balloon_assist.cross_check_ballooning(src, val, page_size=page_size)
    data["validated"] = val
    data.setdefault("drawing_info", {})["drawto3d_crosscheck"] = d23_xc
    data = _render_and_save_reports(pid, p, data)
    return _public_response(pid, data)


@router.get("/projects/{pid}/drawto3d/text-overlay")
def get_drawto3d_text_overlay(pid: str, db: Session = Depends(get_db), request: Request = None) -> FileResponse:
    """Return PNG with every DrawTo3D-extracted text value written directly above its detected box."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    out_dir = _inspection_dir(pid)
    overlay_p = out_dir / "drawto3d_text_overlay.png"
    if not overlay_p.is_file():
        src = _resolve_drawto3d_drawing_file(p)
        sheet_p = out_dir / "sheet_gray.png"
        if not sheet_p.is_file():
            drawto3d_engine.render_sheet_png(src, sheet_p)
        gray = cv2.imread(str(sheet_p), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            drawto3d_balloon_assist.prepass_override_tokens(
                src,
                [],
                gray_image=gray,
                page_size=(gray.shape[1], gray.shape[0]),
                overlay_path=overlay_p,
            )
    if not overlay_p.is_file():
        raise HTTPException(status_code=404, detail="DrawTo3D text overlay not available")
    return FileResponse(overlay_p, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/projects/{pid}/drawto3d/sheet-image")
def get_drawto3d_sheet_image(pid: str, db: Session = Depends(get_db), request: Request = None) -> FileResponse:
    """Render the raw uploaded drawing sheet directly for DrawTo3D's PartDialog preview."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 2)
    p = _project_for_drawto3d(db, pid, sess=sess)
    src = _resolve_drawto3d_drawing_file(p)
    out_png = _inspection_dir(pid) / "drawto3d_sheet_preview.png"
    if not out_png.is_file() or out_png.stat().st_mtime < src.stat().st_mtime:
        drawto3d_engine.render_sheet_png(src, out_png)
    return FileResponse(out_png, media_type="image/png", headers={"Cache-Control": "no-store"})


@router.get("/projects/{pid}/drawto3d/download/{kind}")
def download_drawto3d_artifact(pid: str, kind: str, db: Session = Depends(get_db), request: Request = None) -> FileResponse:
    """Download DrawTo3D artifacts directly without depending on Stage 1-5 inspection state."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    p = _project_for_drawto3d(db, pid, sess=sess)
    out_dir = _inspection_dir(pid)
    base_name = Path(p.drawing_name or pid).stem
    mapping = {
        "step": (out_dir / "inspection_model.step", f"{base_name}_model.step", "application/step"),
        "stl": (out_dir / "inspection_model.stl", f"{base_name}_model.stl", "model/stl"),
        "glb": (out_dir / "inspection_model.glb", f"{base_name}_model.glb", "model/gltf-binary"),
        "cutaway-glb": (out_dir / "inspection_model_cutaway.glb", f"{base_name}_cutaway.glb", "model/gltf-binary"),
        "cutaway": (out_dir / "inspection_model_cutaway.png", f"{base_name}_cutaway.png", "image/png"),
        "drawto3d-report": (out_dir / "inspection_model_drawto3d_report.json", f"{base_name}_drawto3d_report.json", "application/json"),
        "report": (out_dir / "inspection_model_drawto3d_report.json", f"{base_name}_drawto3d_report.json", "application/json"),
        "reprojection": (out_dir / "inspection_model_reprojection_overlay.png", f"{base_name}_reprojection_overlay.png", "image/png"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=400, detail="Unsupported DrawTo3D download kind")
    fpath, fname, media = mapping[kind]
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail=f"DrawTo3D {kind} file not generated yet")
    return FileResponse(fpath, filename=fname, media_type=media, headers={"Cache-Control": "no-store"})


@router.post("/drawto3d/convert")
async def standalone_drawto3d_convert(
    file: UploadFile = File(...),
    material: Optional[str] = None,
) -> dict[str, Any]:
    """Standalone DrawTo3D conversion straight from an uploaded file (no project/OCR/BoC dependency)."""
    run_id = f"d23_{uuid.uuid4().hex[:12]}"
    out_dir = _inspection_dir(run_id)
    suffix = Path(file.filename or "drawing.pdf").suffix.lower() or ".pdf"
    src_path = out_dir / f"original{suffix}"
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    src_path.write_bytes(raw)
    stage3d = drawto3d_engine.convert_with_drawto3d(
        src_path,
        out_dir=out_dir,
        stem="inspection_model",
        material_name=material or "Polished steel",
    )
    stage3d["project_id"] = run_id
    return stage3d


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
    """Disconnected: legacy 3D feature builder is disabled while DrawTo3D is active."""
    raise HTTPException(
        status_code=410,
        detail="Legacy 3D feature builder is disconnected. Use DrawTo3D (/build3d or /drawto3d/manual-build).",
    )


@router.get("/projects/{pid}/feature-tree")
def get_inspection_feature_tree(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Disconnected: legacy feature tree is disabled while DrawTo3D is active."""
    raise HTTPException(
        status_code=410,
        detail="Legacy 3D feature tree is disconnected. Use DrawTo3D (/drawto3d/open-sizes and /drawto3d/face-info).",
    )


@router.post("/projects/{pid}/feature-tree/answers")
def answer_inspection_feature_tree(
    pid: str,
    body: FeatureTreeAnswersBody,
    db: Session = Depends(get_db),
    request: Request = None,
) -> dict[str, Any]:
    """Disconnected: legacy feature tree answers are disabled while DrawTo3D is active."""
    raise HTTPException(
        status_code=410,
        detail="Legacy 3D feature tree is disconnected. Use DrawTo3D (/build3d with values).",
    )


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
            "as9102-xlsx": (
                out_dir / "inspection_as9102.xlsx",
                f"{base_name}_AS9102_inspection.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            ),
            "ballooned-pdf": (
                out_dir / "ballooned_vector.pdf",
                f"{base_name}_ballooned.pdf",
                "application/pdf",
            ),
            "reprojection": (
                out_dir / "inspection_model_reprojection_overlay.png",
                f"{base_name}_reprojection_overlay.png",
                "image/png",
            ),
            "cutaway": (
                out_dir / "inspection_model_cutaway.png",
                f"{base_name}_cutaway.png",
                "image/png",
            ),
            "drawto3d-report": (
                out_dir / "inspection_model_drawto3d_report.json",
                f"{base_name}_drawto3d_report.json",
                "application/json",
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


class ProfileSaveBody(BaseModel):
    name: str
    notes: str = ""
    project_id: Optional[str] = None
    units: Optional[str] = None
    general_tolerance_text: Optional[str] = None


class RegionOverrideBody(BaseModel):
    region: str  # title_block | revision_table | notes_area | legend
    bbox: list[float]  # [x, y, w, h] in sheet image pixels


@router.get("/profiles")
def get_layout_profiles(request: Request = None, db: Session = Depends(get_db)) -> dict[str, Any]:
    """List reusable per-company JSON drawing layout profiles (zero code per customer)."""
    _ = (_insp_session(request, db), )
    from inspection.template_profiles import list_profiles

    return {"profiles": list_profiles()}


@router.post("/profiles")
def create_or_update_layout_profile(
    body: ProfileSaveBody,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Save a company's layout regions, units, and general tolerance as a reusable JSON profile."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    from inspection.template_profiles import save_profile_from_layout

    layout: dict[str, Any] = {}
    img_sz = (1.0, 1.0)
    settings: dict[str, Any] = {}
    if body.project_id:
        _, data = _ensure_project_inspection(db, body.project_id, sess=sess)
        layout = dict(data.get("layout") or {})
        di = data.get("drawing_info") or {}
        ss = layout.get("sheet_size") or [di.get("width") or 1, di.get("height") or 1]
        img_sz = (float(ss[0] or 1), float(ss[1] or 1))
        settings = _project_settings(data)
    if body.units or body.general_tolerance_text:
        tb = dict(layout.get("title_block") or {})
        md = dict(tb.get("metadata") or {})
        if body.units:
            md["units"] = body.units
        if body.general_tolerance_text:
            md["general_tolerance_text"] = body.general_tolerance_text
        tb["metadata"] = md
        layout["title_block"] = tb
    try:
        rec = save_profile_from_layout(body.name, layout, img_size=img_sz, settings=settings, notes=body.notes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return {"profile": rec}


@router.delete("/profiles/{profile_id}")
def remove_layout_profile(profile_id: str, request: Request = None, db: Session = Depends(get_db)) -> dict[str, Any]:
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    from inspection.template_profiles import delete_profile

    if not delete_profile(profile_id):
        raise HTTPException(status_code=404, detail="Profile not found")
    return {"ok": True, "deleted": profile_id}


def _rerun_from_layout(pid: str, p: DrawingProject, data: dict[str, Any], new_layout: dict[str, Any]) -> dict[str, Any]:
    """Re-run detection, association, validation, and report generation with user-defined layout regions."""
    out_dir = _inspection_dir(pid)
    gray_p = out_dir / "sheet_gray.png"
    gray = cv2.imread(str(gray_p), cv2.IMREAD_GRAYSCALE) if gray_p.is_file() else None
    if gray is None:
        raise HTTPException(status_code=404, detail="Sheet image missing")
    tokens = data.get("tokens") or []
    cur_cfg = _project_settings(data)
    di = data.get("drawing_info") or {}
    det = detect_items(gray, tokens, [], new_layout, embedded_images=di.get("embedded_images") or [], project_id=pid)
    assoc = associate_characteristics(
        gray,
        det["items"],
        new_layout,
        completeness=det.get("completeness"),
        numbering_order=cur_cfg["numbering_order"],
        unballooned_dimensions=cur_cfg["unballooned_dimensions"],
        ignore_existing_balloons=(cur_cfg["balloon_mode"] == "fresh"),
        page_kind=str(di.get("page_kind") or "RASTER"),
        project_id=pid,
    )
    val = validate_items(assoc, new_layout, completeness=det.get("completeness"), tokens=tokens)
    val = verify_and_recover_results(val, det["items"], tokens, new_layout, gray, image_clarity=di.get("image_clarity"), project_id=pid)
    data["layout"] = new_layout
    data["detected_items"] = det["items"]
    data["validated"] = val
    data.setdefault("drawing_info", {})["completeness"] = det.get("completeness")
    data["drawing_info"]["verification"] = val.get("verification")
    data["export_gate"] = val.get("export_gate")
    return _render_and_save_reports(pid, p, data)


@router.post("/projects/{pid}/region-override")
def override_project_region(
    pid: str,
    body: RegionOverrideBody,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Manually set Title Block / Rev Table / Notes / Legend box for ANY unfamiliar drawing layout and re-run."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    from inspection.template_profiles import REGION_KEYS

    rk = str(body.region or "").strip().lower()
    if rk not in REGION_KEYS:
        raise HTTPException(status_code=422, detail=f"region must be one of {list(REGION_KEYS)}")
    if not body.bbox or len(body.bbox) < 4:
        raise HTTPException(status_code=422, detail="bbox must be [x, y, w, h]")
    labels = {
        "title_block": "TITLE BLOCK",
        "revision_table": "REVISION / APPROVAL TABLE",
        "notes_area": "NOTES BLOCK",
        "legend": "CHARACTERISTIC LEGEND",
    }
    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        new_layout = dict(data.get("layout") or {})
        node = dict(new_layout.get(rk) or {})
        node["bbox"] = [max(0, int(round(float(v)))) for v in body.bbox[:4]]
        node["label"] = labels[rk]
        node["source"] = "user_override"
        new_layout[rk] = node
        data = _rerun_from_layout(pid, p, data, new_layout)
    return _public_response(pid, data)


@router.post("/projects/{pid}/apply-profile/{profile_id}")
def apply_layout_profile_to_project(
    pid: str,
    profile_id: str,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Apply a saved company JSON layout profile to this project and re-run ballooning."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    from inspection.template_profiles import apply_profile_to_layout, get_profile

    prof = get_profile(profile_id)
    if prof is None:
        raise HTTPException(status_code=404, detail="Profile not found")
    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        di = data.get("drawing_info") or {}
        ss = (data.get("layout") or {}).get("sheet_size") or [di.get("width") or 1, di.get("height") or 1]
        cur_cfg = _project_settings(data)
        if prof.get("balloon_mode") in ("fresh", "preserve_existing"):
            cur_cfg["balloon_mode"] = prof["balloon_mode"]
        if prof.get("numbering_order") in ("reading", "clockwise", "top_down"):
            cur_cfg["numbering_order"] = prof["numbering_order"]
        data["settings"] = cur_cfg
        new_layout = apply_profile_to_layout(data.get("layout"), prof, img_size=(float(ss[0] or 1), float(ss[1] or 1)))
        data = _rerun_from_layout(pid, p, data, new_layout)
    return _public_response(pid, data)


@router.post("/projects/{pid}/items/{item_id}/verify")
def mark_item_human_verified(
    pid: str,
    item_id: str,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Mark a flagged balloon/characteristic as human_verified and recompute the export gate."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    from inspection.sheet_zones import count_unresolved_critical_flags

    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        val = data.get("validated") or {}
        found = False
        for bucket in ("characteristics", "reference_items", "datum_links", "notes", "all_items"):
            for it in val.get(bucket) or []:
                if it.get("id") == item_id:
                    it["review_status"] = "human_verified"
                    it["needs_review"] = False
                    it["confidence"] = 1.0
                    found = True
        if not found:
            raise HTTPException(status_code=404, detail=f"Item {item_id} not found")
        gate = count_unresolved_critical_flags(val)
        val["export_gate"] = gate
        if isinstance(val.get("verification"), dict):
            val["verification"]["export_gate"] = gate
        data["validated"] = val
        data["export_gate"] = gate
        data = _render_and_save_reports(pid, p, data)
    return _public_response(pid, data)


def _render_overlay_and_save_state(
    pid: str,
    p: DrawingProject,
    state_data: dict[str, Any],
) -> dict[str, Any]:
    """Fast overlay-only save used during interactive batch rescans.

    Avoids regenerating Excel / LibreOffice PDF / AS9102 / printable PDF on every click
    while keeping `overlay.png`, `rows`, and `inspection_state.json` 100% up to date.
    """
    with _project_lock(pid):
        out_dir = _inspection_dir(pid)
        sheet_path = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
        val_result = state_data["validated"]
        layout = state_data["layout"]
        overlay_path = out_dir / "overlay.png"
        if gray is not None:
            tmp_ov = out_dir / f".overlay.{uuid.uuid4().hex}.tmp.png"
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
            except Exception:
                tmp_ov.unlink(missing_ok=True)
                raise
        state_data["rows"] = build_report_rows(val_result, layout)
        state_data["rows_schema_version"] = _ROWS_SCHEMA_VERSION
        state_data["reports_stale"] = True
        state_data["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _atomic_write_text(
            out_dir / "inspection_state.json",
            json.dumps(state_data, ensure_ascii=False, default=str),
        )
        return state_data


class RescanRegionBody(BaseModel):
    bbox: list[int]
    use_multi_angle: bool = True
    fast_mode: bool = True
    generate_reports: bool = False


class RescanRegionsBody(BaseModel):
    bboxes: list[list[int]]
    use_multi_angle: bool = True
    fast_mode: bool = True
    generate_reports: bool = False


@router.post("/projects/{pid}/rescan-region")
def rescan_project_region(
    pid: str,
    body: RescanRegionBody,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Re-extract and replace ONLY the balloons/values inside a user-drawn box."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    if not body.bbox or len(body.bbox) < 4:
        raise HTTPException(status_code=422, detail="bbox must contain [x, y, w, h]")
    from inspection.rescanner import merge_rescanned_region, rescan_region_items
    from inspection.sheet_zones import count_unresolved_critical_flags

    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        out_dir = _inspection_dir(pid)
        gray_p = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(gray_p), cv2.IMREAD_GRAYSCALE) if gray_p.is_file() else None
        if gray is None:
            raise HTTPException(status_code=404, detail="Drawing sheet image not found")
        cur_cfg = _project_settings(data)
        pref_u = None if cur_cfg.get("unit_preference") in (None, "auto") else cur_cfg.get("unit_preference")
        cur_val = data.get("validated") or {}
        cur_di = data.get("drawing_info") or {}
        scan_res = rescan_region_items(
            gray,
            body.bbox,
            existing_tokens=data.get("tokens") or [],
            existing_balloons=cur_val.get("balloons") or [],
            layout=data.get("layout") or {},
            page_kind=cur_di.get("page_kind"),
            preferred_unit=pref_u,
            use_multi_angle=bool(body.use_multi_angle),
            fast_escalate=bool(body.fast_mode),
            project_id=pid,
        )
        val, merge_summary = merge_rescanned_region(
            cur_val,
            scan_res["items"],
            scan_res["bbox"],
            has_existing_balloons=bool(cur_val.get("has_existing_balloons")),
            discovered_balloons=scan_res.get("discovered_balloons") or [],
        )
        gate = count_unresolved_critical_flags(val)
        val["export_gate"] = gate
        if isinstance(val.get("verification"), dict):
            val["verification"]["export_gate"] = gate
        data["validated"] = val
        data["export_gate"] = gate
        summary = {
            **merge_summary,
            "angles_run": scan_res["angles_run"],
            "engines_used": scan_res.get("engines_used") or [],
            "masked_balloons": scan_res.get("masked_balloons", 0),
            "used_vector_tokens": scan_res["used_vector_tokens"],
            "token_count": scan_res["token_count"],
            "skipped_too_large": bool(scan_res.get("skipped_too_large")),
            "items_text": [str(it.get("text") or "") for it in scan_res["items"]],
        }
        data.setdefault("audit_events", []).append(
            {
                "action": "rescan_region",
                "bbox": scan_res["bbox"],
                "removed_count": summary["removed_count"],
                "added_count": summary["added_count"],
                "assigned_balloons": summary["assigned_balloons"],
            }
        )
        data = _render_and_save_reports(pid, p, data) if body.generate_reports else _render_overlay_and_save_state(pid, p, data)
    resp = _public_response(pid, data)
    resp["rescan_summary"] = summary
    return resp


@router.post("/projects/{pid}/rescan-regions")
def rescan_project_regions_batch(
    pid: str,
    body: RescanRegionsBody,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Batch rescan multiple user-drawn boxes in ONE request and rebuild overlay/reports once."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    valid_boxes = [b for b in (body.bboxes or []) if isinstance(b, list) and len(b) >= 4]
    if not valid_boxes:
        raise HTTPException(status_code=422, detail="bboxes must contain at least one [x, y, w, h] box")
    from inspection.rescanner import merge_rescanned_region, rescan_region_items
    from inspection.sheet_zones import count_unresolved_critical_flags

    t0 = time.perf_counter()
    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        out_dir = _inspection_dir(pid)
        gray_p = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(gray_p), cv2.IMREAD_GRAYSCALE) if gray_p.is_file() else None
        if gray is None:
            raise HTTPException(status_code=404, detail="Drawing sheet image not found")
        cur_cfg = _project_settings(data)
        pref_u = None if cur_cfg.get("unit_preference") in (None, "auto") else cur_cfg.get("unit_preference")
        cur_val = data.get("validated") or {}
        cur_di = data.get("drawing_info") or {}
        has_pre = bool(cur_val.get("has_existing_balloons"))
        tokens = data.get("tokens") or []
        layout = data.get("layout") or {}

        per_box: list[dict[str, Any]] = []
        total_added = 0
        total_removed = 0
        all_assigned: list[Any] = []
        all_skipped_unballooned: list[str] = []
        for idx, bx in enumerate(valid_boxes, start=1):
            try:
                scan_res = rescan_region_items(
                    gray,
                    bx,
                    existing_tokens=tokens,
                    existing_balloons=cur_val.get("balloons") or [],
                    layout=layout,
                    page_kind=cur_di.get("page_kind"),
                    preferred_unit=pref_u,
                    use_multi_angle=bool(body.use_multi_angle),
                    fast_escalate=bool(body.fast_mode),
                    project_id=pid,
                )
                cur_val, merge_summary = merge_rescanned_region(
                    cur_val,
                    scan_res["items"],
                    scan_res["bbox"],
                    has_existing_balloons=has_pre,
                    discovered_balloons=scan_res.get("discovered_balloons") or [],
                )
                box_sm = {
                    **merge_summary,
                    "box_index": idx,
                    "mode": scan_res.get("mode", "dimension"),
                    "skipped_too_large": bool(scan_res.get("skipped_too_large")),
                    "engines_used": scan_res.get("engines_used") or [],
                    "items_text": [str(it.get("text") or "") for it in scan_res["items"]],
                }
                total_added += int(box_sm.get("added_count") or 0)
                total_removed += int(box_sm.get("removed_count") or 0)
                all_assigned.extend(box_sm.get("assigned_balloons") or [])
                all_skipped_unballooned.extend(box_sm.get("skipped_unballooned") or [])
                data.setdefault("audit_events", []).append(
                    {
                        "action": "rescan_region",
                        "bbox": scan_res["bbox"],
                        "removed_count": box_sm["removed_count"],
                        "added_count": box_sm["added_count"],
                        "assigned_balloons": box_sm["assigned_balloons"],
                    }
                )
                per_box.append(box_sm)
            except Exception as exc:
                per_box.append({"box_index": idx, "bbox": bx, "error": str(exc), "added_count": 0, "removed_count": 0})

        gate = count_unresolved_critical_flags(cur_val)
        cur_val["export_gate"] = gate
        if isinstance(cur_val.get("verification"), dict):
            cur_val["verification"]["export_gate"] = gate
        data["validated"] = cur_val
        data["export_gate"] = gate
        data = _render_and_save_reports(pid, p, data) if body.generate_reports else _render_overlay_and_save_state(pid, p, data)

    resp = _public_response(pid, data)
    resp["rescan_batch_summary"] = {
        "box_count": len(valid_boxes),
        "total_added": total_added,
        "total_removed": total_removed,
        "assigned_balloons": all_assigned,
        "skipped_unballooned": all_skipped_unballooned,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "reports_rebuilt": bool(body.generate_reports),
        "boxes": per_box,
    }
    return resp


def _crop_to_data_url(gray: np.ndarray, bbox: list[int], max_w: int = 340) -> str:
    import base64

    sh, sw = gray.shape[:2]
    x, y, w, h = [int(round(float(v))) for v in bbox[:4]]
    x0, y0 = max(0, x - 6), max(0, y - 6)
    x1, y1 = min(sw, x + max(4, w) + 6), min(sh, y + max(4, h) + 6)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return ""
    if crop.shape[1] > max_w:
        scale = float(max_w) / float(crop.shape[1])
        crop = cv2.resize(crop, (max_w, max(20, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", crop)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _cls_to_ui_type(cls: str, parsed: dict[str, Any] | None = None) -> str:
    c = str(cls or "").lower()
    if c == "gdt_frame":
        return "gdt:frame"
    if c in ("diameter_dim", "diameter"):
        return "diameter"
    if c in ("radius_dim", "radius"):
        return "radius"
    if c in ("angle_dim", "angle"):
        return "angle"
    if c in ("chamfer_dim", "chamfer"):
        return "chamfer"
    if c == "surface_finish":
        return "surface_finish"
    if c == "note":
        return "note"
    if c == "reference":
        return "reference"
    return "linear"


def _ui_type_to_cls(ui_type: str) -> str:
    t = str(ui_type or "linear").lower().strip()
    if t.startswith("gdt"):
        return "gdt_frame"
    return {
        "diameter": "diameter_dim",
        "radius": "radius_dim",
        "angle": "angle_dim",
        "chamfer": "chamfer_dim",
        "surface_finish": "surface_finish",
        "note": "note",
        "reference": "reference",
    }.get(t, "linear_dim")


class RescanApplyItem(BaseModel):
    balloon_number: Optional[str] = ""
    value: str
    type: str = "linear"
    bbox: list[int]
    balloon_bbox: Optional[list[int]] = None


class RescanApplyBox(BaseModel):
    bbox: list[int]
    items: list[RescanApplyItem] = []
    discovered_balloons: list[dict[str, Any]] = []


class RescanApplyBody(BaseModel):
    boxes: list[RescanApplyBox]
    generate_reports: bool = False


@router.post("/projects/{pid}/rescan-preview")
def rescan_project_regions_preview(
    pid: str,
    body: RescanRegionsBody,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """100% offline preview: scan queued boxes and return ALL candidates + thumbnails WITHOUT modifying state."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    valid_boxes = [b for b in (body.bboxes or []) if isinstance(b, list) and len(b) >= 4]
    if not valid_boxes:
        raise HTTPException(status_code=422, detail="bboxes must contain at least one [x, y, w, h] box")
    from inspection.rescanner import _center_in_bbox, _pair_items_with_balloons, rescan_region_items

    t0 = time.perf_counter()
    with _project_lock(pid):
        _, data = _ensure_project_inspection(db, pid, sess=sess)
        out_dir = _inspection_dir(pid)
        gray_p = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(gray_p), cv2.IMREAD_GRAYSCALE) if gray_p.is_file() else None
        if gray is None:
            raise HTTPException(status_code=404, detail="Drawing sheet image not found")
        cur_cfg = _project_settings(data)
        pref_u = None if cur_cfg.get("unit_preference") in (None, "auto") else cur_cfg.get("unit_preference")
        cur_val = data.get("validated") or {}
        cur_di = data.get("drawing_info") or {}
        has_pre = bool(cur_val.get("has_existing_balloons"))
        tokens = data.get("tokens") or []
        layout = data.get("layout") or {}
        existing_bals = cur_val.get("balloons") or []
        existing_chars = cur_val.get("characteristics") or []

        preview_boxes: list[dict[str, Any]] = []
        for idx, bx in enumerate(valid_boxes, start=1):
            bx_t0 = time.perf_counter()
            scan_res = rescan_region_items(
                gray,
                bx,
                existing_tokens=tokens,
                existing_balloons=existing_bals,
                layout=layout,
                page_kind=cur_di.get("page_kind"),
                preferred_unit=pref_u,
                use_multi_angle=bool(body.use_multi_angle),
                fast_escalate=bool(body.fast_mode),
                use_vlm_fallback=False,
                project_id=pid,
            )
            clamped = scan_res["bbox"]
            disc_bals = list(scan_res.get("discovered_balloons") or [])
            # Build effective in-box balloons (discovered/split + existing inside box).
            if disc_bals:
                in_box_bals = [dict(b) for b in disc_bals]
            else:
                in_box_bals = [
                    dict(b)
                    for b in existing_bals
                    if b.get("balloon_number") not in (None, "") and _center_in_bbox(b.get("bbox"), clamped, pad=6.0)
                ]
            # Existing replaced chars inside box (for unballooned or tight single-value boxes).
            in_box_chars = sorted(
                [c for c in existing_chars if _center_in_bbox(c.get("bbox"), clamped, pad=4.0)],
                key=lambda x: str(x.get("balloon_number") or "zzz"),
            )

            items = list(scan_res.get("items") or [])
            pairs, _ = _pair_items_with_balloons(items, in_box_bals) if in_box_bals else ({}, items)
            fallback_pool = [
                c.get("balloon_number")
                for c in in_box_chars
                if c.get("balloon_number") not in (None, "")
            ]
            # Deduplicate fallback pool preserving order
            seen_fb: set[str] = set()
            fb_unique = []
            for bn in fallback_pool:
                if str(bn) not in seen_fb:
                    seen_fb.add(str(bn))
                    fb_unique.append(bn)

            suggested: list[dict[str, Any]] = []
            for i_idx, it in enumerate(items):
                b = pairs.get(i_idx)
                bal_num = ""
                bal_bb = None
                unmatched = False
                if b is not None:
                    bal_num = str(b.get("balloon_number") or "")
                    if isinstance(b.get("bbox"), (list, tuple)) and len(b["bbox"]) >= 4:
                        bal_bb = [int(round(float(v))) for v in b["bbox"][:4]]
                elif fb_unique:
                    bal_num = str(fb_unique.pop(0))
                else:
                    unmatched = True
                suggested.append(
                    {
                        "id": str(it.get("id") or f"prev_{idx}_{i_idx + 1}"),
                        "balloon_number": bal_num,
                        "value": str(it.get("text") or ""),
                        "type": _cls_to_ui_type(str(it.get("cls") or ""), it.get("parsed")),
                        "cls": str(it.get("cls") or "linear_dim"),
                        "bbox": [int(round(float(v))) for v in (it.get("bbox") or clamped)[:4]],
                        "balloon_bbox": bal_bb,
                        "confidence": round(float(it.get("confidence") or 0.0), 3),
                        "consensus_votes": int(it.get("consensus_votes") or 1),
                        "unmatched": unmatched,
                    }
                )

            preview_boxes.append(
                {
                    "box_index": idx,
                    "bbox": clamped,
                    "mode": scan_res.get("mode", "dimension"),
                    "engines_used": scan_res.get("engines_used") or [],
                    "elapsed_seconds": round(time.perf_counter() - bx_t0, 2),
                    "skipped_too_large": bool(scan_res.get("skipped_too_large")),
                    "crop_data_url": "" if scan_res.get("skipped_too_large") else _crop_to_data_url(gray, clamped),
                    "in_box_balloons": [
                        {"balloon_number": str(b.get("balloon_number")), "bbox": b.get("bbox")}
                        for b in in_box_bals
                        if b.get("balloon_number") not in (None, "")
                    ],
                    "discovered_balloons": disc_bals,
                    "suggested_items": suggested,
                }
            )

    return {
        "has_existing_balloons": has_pre,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "boxes": preview_boxes,
    }


@router.post("/projects/{pid}/rescan-apply")
def rescan_project_regions_apply(
    pid: str,
    body: RescanApplyBody,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Apply user-reviewed/edited Rescan Preview items directly (zero silent drops!)."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    if not body.boxes:
        raise HTTPException(status_code=422, detail="boxes must not be empty")
    from inspection.parser import parse_dimension, parse_gdt_frame
    from inspection.rescanner import _center_in_bbox
    from inspection.sheet_zones import count_unresolved_critical_flags

    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        cur_cfg = _project_settings(data)
        def_u = "in" if cur_cfg.get("unit_preference") == "in" else str((((data.get("layout") or {}).get("title_block") or {}).get("metadata") or {}).get("units") or "mm")
        cur_val = dict(data.get("validated") or {})
        chars = list(cur_val.get("characteristics") or [])
        refs = list(cur_val.get("reference_items") or [])
        notes = list(cur_val.get("notes") or [])
        balloons = [dict(b) for b in (cur_val.get("balloons") or [])]

        total_added = 0
        total_removed = 0
        all_assigned: list[Any] = []

        for bx_idx, bx in enumerate(body.boxes, start=1):
            rb = [int(round(float(v))) for v in bx.bbox[:4]]
            if bx.discovered_balloons:
                kept_bals = [b for b in balloons if not _center_in_bbox(b.get("bbox"), rb, pad=6.0)]
                balloons = kept_bals + [dict(db_item) for db_item in bx.discovered_balloons]

            clean_items = [it for it in (bx.items or []) if str(it.value or "").strip()]
            if not clean_items:
                # Never wipe existing items if user left a box empty in preview.
                continue

            # Remove only items centered inside this box (plus exact stale `linked_to_id` for balloons we're updating).
            in_box_bals = [b for b in balloons if _center_in_bbox(b.get("bbox"), rb, pad=6.0)]
            bal_by_num = {str(b.get("balloon_number")): b for b in in_box_bals if b.get("balloon_number") not in (None, "")}
            stale_links = {
                str(bal_by_num[str(it.balloon_number).strip()].get("linked_to_id"))
                for it in clean_items
                if str(it.balloon_number or "").strip() in bal_by_num
                and bal_by_num[str(it.balloon_number).strip()].get("linked_to_id")
            }

            removed_here: list[dict[str, Any]] = []
            kept_chars: list[dict[str, Any]] = []
            for c in chars:
                if _center_in_bbox(c.get("bbox"), rb, pad=4.0) or (c.get("id") and str(c.get("id")) in stale_links):
                    removed_here.append(c)
                else:
                    kept_chars.append(c)
            chars = kept_chars
            refs = [r for r in refs if not _center_in_bbox(r.get("bbox"), rb, pad=4.0)]
            notes = [n for n in notes if not _center_in_bbox(n.get("bbox"), rb, pad=4.0)]
            total_removed += len(removed_here)

            box_assigned: list[Any] = []
            for i_idx, it in enumerate(clean_items, start=1):
                val_txt = str(it.value).strip()
                ui_type = str(it.type or "linear").strip()
                cls = _ui_type_to_cls(ui_type)
                bn_raw = str(it.balloon_number or "").strip()
                bn: Any = int(bn_raw) if bn_raw.isdigit() else (bn_raw if bn_raw else None)
                parsed: dict[str, Any] | None = None
                if cls == "note":
                    parsed = {"type": "note", "text": val_txt}
                elif cls == "gdt_frame":
                    parsed = parse_gdt_frame(val_txt, default_unit=def_u) or {"kind": "GDT", "raw_text": val_txt, "unit": def_u}
                else:
                    parsed = parse_dimension(val_txt, default_unit=def_u) or {"type": ui_type, "raw_text": val_txt, "unit": def_u}
                item_id = f"rescan_{rb[0]}_{rb[1]}_{bx_idx}_{i_idx}"
                matched_bal = bal_by_num.get(bn_raw) if bn_raw else None
                bal_bb = (
                    [int(round(float(v))) for v in it.balloon_bbox[:4]]
                    if isinstance(it.balloon_bbox, list) and len(it.balloon_bbox) >= 4
                    else ([int(round(float(v))) for v in matched_bal["bbox"][:4]] if matched_bal and isinstance(matched_bal.get("bbox"), list) and len(matched_bal["bbox"]) >= 4 else None)
                )
                new_char: dict[str, Any] = {
                    "id": item_id,
                    "cls": cls,
                    "category": "note" if cls == "note" else ("reference" if cls == "reference" else "inspectable"),
                    "bbox": [int(round(float(v))) for v in (it.bbox or rb)[:4]],
                    "text": val_txt,
                    "original_value": val_txt,
                    "confidence": 0.99,
                    "source": "rescan_region",
                    "parsed": parsed,
                    "balloon_number": bn,
                    "balloon_numbers": [bn] if bn is not None else [],
                    "balloon_source": "existing" if matched_bal is not None else ("rescan_region" if bn is not None else "not_ballooned"),
                    "balloon_bbox": bal_bb,
                    "rescanned_bbox": rb,
                    "needs_review": False,
                    "validation_flags": [],
                    "validation_messages": ["Confirmed via offline Rescan Preview"],
                }
                if matched_bal is not None:
                    matched_bal["linked_to_id"] = item_id
                    matched_bal["association_method"] = "rescan_region"
                chars.append(new_char)
                total_added += 1
                if bn is not None:
                    box_assigned.append(bn)
                    all_assigned.append(bn)

            data.setdefault("audit_events", []).append(
                {
                    "action": "rescan_apply",
                    "bbox": rb,
                    "removed_count": len(removed_here),
                    "added_count": len(clean_items),
                    "assigned_balloons": box_assigned,
                }
            )

        cur_val["characteristics"] = chars
        cur_val["reference_items"] = refs
        cur_val["notes"] = notes
        cur_val["balloons"] = balloons
        cur_val["all_items"] = list(chars) + list(refs) + list(notes)
        if isinstance(cur_val.get("validation_summary"), dict):
            vs = dict(cur_val["validation_summary"])
            vs["total_items"] = len(cur_val["all_items"])
            vs["needs_review_count"] = sum(1 for c in chars if c.get("needs_review"))
            fcounts: dict[str, int] = {}
            for c in chars:
                for fl in c.get("validation_flags") or []:
                    fcounts[str(fl)] = fcounts.get(str(fl), 0) + 1
            vs["flag_counts"] = fcounts
            cur_val["validation_summary"] = vs

        gate = count_unresolved_critical_flags(cur_val)
        cur_val["export_gate"] = gate
        if isinstance(cur_val.get("verification"), dict):
            cur_val["verification"]["export_gate"] = gate
        data["validated"] = cur_val
        data["export_gate"] = gate
        data = _render_and_save_reports(pid, p, data) if body.generate_reports else _render_overlay_and_save_state(pid, p, data)

    resp = _public_response(pid, data)
    resp["rescan_apply_summary"] = {
        "total_added": total_added,
        "total_removed": total_removed,
        "assigned_balloons": all_assigned,
        "reports_rebuilt": bool(body.generate_reports),
    }
    return resp


# BEGIN OPTIONAL TARGETED_RECHECK ROUTE (removable)
@router.post("/projects/{pid}/targeted-recheck")
def run_project_targeted_recheck(
    pid: str,
    request: Request = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Run targeted post-table recheck ONLY for missing or duplicate balloon numbers."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    from inspection.sheet_zones import count_unresolved_critical_flags
    from inspection.targeted_recheck import run_targeted_recheck

    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        out_dir = _inspection_dir(pid)
        gray_p = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(gray_p), cv2.IMREAD_GRAYSCALE) if gray_p.is_file() else None
        val, summary = run_targeted_recheck(
            data.get("validated") or {},
            gray,
            layout=data.get("layout"),
            tokens=data.get("tokens") or [],
        )
        gate = count_unresolved_critical_flags(val)
        val["export_gate"] = gate
        if isinstance(val.get("verification"), dict):
            val["verification"]["export_gate"] = gate
        data["validated"] = val
        data["export_gate"] = gate
        data = _render_and_save_reports(pid, p, data)
    resp = _public_response(pid, data)
    resp["targeted_recheck"] = summary
    return resp
# END OPTIONAL TARGETED_RECHECK ROUTE


@router.get("/projects/{pid}/export-gate")
def get_export_gate(pid: str, db: Session = Depends(get_db), request: Request = None) -> dict[str, Any]:
    """Return zero-guess export gate status (RELEASED vs DRAFT + unresolved blockers)."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    from inspection.sheet_zones import count_unresolved_critical_flags

    with _project_lock(pid):
        _, data = _ensure_project_inspection(db, pid, sess=sess)
        return count_unresolved_critical_flags(data.get("validated"))


@router.get("/projects/{pid}/download-ballooned-pdf")
def download_gated_ballooned_pdf(
    pid: str,
    mode: str = "draft",
    db: Session = Depends(get_db),
    request: Request = None,
) -> FileResponse:
    """Download vector-overlay ballooned PDF with hard HTTP 409 gate on unapproved RELEASED exports."""
    sess = _insp_session(request, db)
    _require_insp_step(sess, 4)
    mode_c = str(mode or "draft").strip().lower()
    if mode_c not in ("draft", "released", "clean"):
        raise HTTPException(status_code=422, detail="mode must be 'draft', 'released', or 'clean'")
    from inspection.as9102_export import export_vector_ballooned_pdf
    from inspection.sheet_zones import count_unresolved_critical_flags

    with _project_lock(pid):
        p, data = _ensure_project_inspection(db, pid, sess=sess)
        gate = count_unresolved_critical_flags(data.get("validated"))
        if mode_c == "released" and not gate["can_release"]:
            raise HTTPException(
                status_code=409,
                detail={
                    "message": f"Cannot export RELEASED PDF while {gate['unresolved_count']} unresolved review item(s)/redline(s) remain.",
                    "export_gate": gate,
                },
            )
        out_dir = _inspection_dir(pid)
        sheet_path = out_dir / "sheet_gray.png"
        gray = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE) if sheet_path.is_file() else None
        if gray is None:
            raise HTTPException(status_code=404, detail="Sheet image missing")
        src_f = _resolve_project_drawing_file(p)
        target_pdf = out_dir / f"ballooned_vector_{mode_c}.pdf"
        export_vector_ballooned_pdf(
            src_f,
            data["validated"],
            image_size=(gray.shape[1], gray.shape[0]),
            out_path=target_pdf,
            mode=mode_c,
        )
        base_name = Path(p.drawing_name or pid).stem
        return FileResponse(target_pdf, filename=f"{base_name}_ballooned_{mode_c}.pdf", media_type="application/pdf", headers={"Cache-Control": "no-store"})


@router.get("/feedback")
def get_feedback_summary(feedback_dir: Optional[str] = None) -> dict[str, Any]:
    """List saved YOLO feedback crops, labels, and user correction records."""
    return list_feedback_records(feedback_dir=feedback_dir)
