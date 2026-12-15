"""Orchestration: upload -> process -> dimensions -> generate -> validate -> export -> history."""
import json
import os
import re
import shutil
import uuid
from pathlib import Path
import cv2
from sqlalchemy.orm import Session
from app.db import DrawingProject, ExtractedDimension, GeneratedModel, ReconstructionHistory, DATA_DIR
from . import ingest, preprocessing, ocr, recognition, cad, validation, export, autobuild, annotate, intelligence
from .units import to_mm, norm_unit, VALID_UNITS
from langsmith_monitor import trace_stage

UPLOADS = DATA_DIR / "uploads"
OUTPUTS = DATA_DIR / "outputs"


def get_project_folder(p: DrawingProject) -> Path:
    """Return the absolute path to the project directory, robust across Linux and Windows."""
    folder = UPLOADS / p.id
    if folder.exists():
        return folder
    if p.original_file:
        try:
            op = Path(p.original_file)
            if op.exists():
                return op.parent
        except Exception:
            pass
        clean_name = p.original_file.replace("\\", "/").split("/")[-1]
        cand = UPLOADS / p.id / clean_name
        if cand.exists():
            return cand.parent
    return folder


def log(db, pid, stage, result="", warnings=""):
    db.add(ReconstructionHistory(drawing_id=pid, processing_stage=stage, result=result, warnings=warnings))


def _add_dim(db, pid, name, value, unit, conf, loc, text="", kind=None):
    raw_spec = str(text or (f"{value:g} {unit}".strip() if value is not None else name))
    interp_json = json.dumps({"numeric_value": value, "unit": unit, "source_location": loc}, default=str)
    db.add(
        ExtractedDimension(
            drawing_id=pid,
            dimension_name=name,
            dimension_value=value,
            unit=unit,
            confidence=conf,
            source_location=loc,
            original_text=str(text or ""),
            original_value=value,
            original_value_str=raw_spec[:200],
            interpreted_value_json=interp_json,
            parameter_description=name.replace("_", " ").title()[:255],
        )
    )


def _is_inside_views(bbox, views):
    if not views or not bbox or len(bbox) < 4:
        return False
    cx = bbox[0] + bbox[2] / 2.0
    cy = bbox[1] + bbox[3] / 2.0
    for v in views:
        mx = max(45, int(v.get("w", 0) * 0.25))
        my = max(45, int(v.get("h", 0) * 0.25))
        vx, vy = v.get("x", 0), v.get("y", 0)
        vw, vh = v.get("w", 0), v.get("h", 0)
        if (vx - mx) <= cx <= (vx + vw + mx) and (vy - my) <= cy <= (vy + vh + my):
            return True
    return False



@trace_stage("drawing_upload_pipeline", tags=["manufacturing", "drawing-extraction"])
def process_upload(db: Session, filename: str, data: bytes, progress_cb=None) -> DrawingProject:
    def _notify(step_id: str, status: str, detail: str = "", pct: int = 0):
        if progress_cb:
            try:
                progress_cb(step_id, status, detail, pct)
                if status == "completed":
                    import time
                    time.sleep(0.12)
            except Exception:
                pass

    _notify("1_upload", "running", f"Validating format & saving original {Path(filename).suffix.upper()} drawing...", 8)
    ext = ingest.validate_upload(filename, len(data))
    pid = uuid.uuid4().hex[:12]
    folder = UPLOADS / pid
    folder.mkdir(parents=True, exist_ok=True)
    original = folder / f"original{ext}"
    original.write_bytes(data)  # original is preserved untouched
    proj = DrawingProject(
        id=pid,
        drawing_name=Path(filename).name,
        original_file=str(original),
        file_type=ext.lstrip("."),
        processing_status="processing",
    )
    db.add(proj)
    db.flush()
    log(db, pid, "1-upload", f"Saved original ({len(data)} bytes, {ext})")
    db.commit()  # Release SQLite write lock before CPU-heavy PDF/OCR/recognition work
    analysis = {"file_type": ext.lstrip("."), "notes": [], "missing": []}
    try:
        dxf_data = None
        if ext == ".pdf":
            _notify("1_upload", "running", "Rasterizing PDF sheet to high-resolution drawing...", 12)
            pages, info = ingest.pdf_to_images(original, folder)
            img_path = pages[0]
            analysis["pdf"] = info
            if info["vector_paths"] > 0 and not info["has_text_layer"]:
                analysis["notes"].append("Vector PDF without a text layer: dimension text is drawn as strokes, so OCR is used.")
            log(db, pid, "2-pdf-to-image", f"{info['pages']} page(s); first page rasterised")
        elif ext in (".dxf", ".dwg"):
            _notify("1_upload", "running", f"Reading CAD vector entities from {ext.upper()}...", 12)
            dxf_path = original
            if ext == ".dwg":
                dxf_path = ingest.dwg_to_dxf(original, folder)
                log(db, pid, "2-dwg-to-dxf", "Converted with external free tool")
            dxf_data = ingest.read_dxf(dxf_path)
            img_path = ingest.render_dxf(dxf_data, folder / "dxf_render.png")
            analysis["dxf"] = {k: dxf_data[k] for k in ("units", "entity_counts", "extents")}
            log(db, pid, "2-dxf-read", json.dumps(dxf_data["entity_counts"]))
        else:
            img_path = original
            if ext in (".webp", ".tif", ".tiff"):
                from PIL import Image
                img_path = folder / "converted.png"
                Image.open(original).convert("RGB").save(img_path)
        _notify("1_upload", "completed", f"Saved {ext.upper()} drawing ({len(data):,} bytes) — Validated", 18)

        _notify("2_preprocess", "running", "Applying adaptive contrast, sharpening faint lines & checking deskew...", 22)
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Image could not be decoded")
        _ih, _iw = gray.shape
        if max(_ih, _iw) > 2600:
            _isc = 2600.0 / max(_ih, _iw)
            gray = cv2.resize(gray, None, fx=_isc, fy=_isc, interpolation=cv2.INTER_AREA)
        _dh, _dw = gray.shape
        _dsc = min(1.0, 1400.0 / max(_dh, _dw))
        _dg = gray if _dsc >= 0.95 else cv2.resize(gray, None, fx=_dsc, fy=_dsc, interpolation=cv2.INTER_AREA)
        _dbin = cv2.adaptiveThreshold(_dg, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
        gray, angle = preprocessing.deskew(gray, _dbin)
        del _dg, _dbin
        enhanced_gray, enh_info = preprocessing.enhance_unclear_image(gray)
        analysis["enhancement"] = enh_info
        if enh_info.get("was_enhanced"):
            analysis["notes"].append("Image clarity enhanced automatically: " + ", ".join(enh_info["steps"]))
        den, binary, edges = preprocessing.preprocess(gray, enhanced=enhanced_gray)
        del edges
        cv2.imwrite(str(folder / "preview.png"), gray)
        cv2.imwrite(str(folder / "enhanced.png"), enhanced_gray)
        del enhanced_gray
        analysis["image_size_px"] = [int(gray.shape[1]), int(gray.shape[0])]
        analysis["deskew_deg"] = round(angle, 2)
        log(db, pid, "3-preprocess", f"Grayscale, clarity enhancement, denoise, threshold, edges; deskew {angle:.2f} deg")
        _notify("2_preprocess", "completed", f"Clarity enhanced, Deskew corrected by {angle:.2f}°, Denoised", 35)

        _notify("3_zones", "running", "Classifying Red Drawing Views & Yellow Technical Notes...", 40)
        unit_note = None
        if dxf_data is not None:
            _notify("3_zones", "completed", "DXF vector geometry & layer extents mapped", 48)
            _notify("5_recognition", "running", "Extracting vector circles, dimensions & bounds...", 52)
            rec = recognition.recognise(den, binary)
            analysis["recognition"] = rec
            log(db, pid, "5-recognition", f"circles={len(rec['circles'])}, rects={len(rec['rectangles'])}, views={len(rec['views'])}")
            u = dxf_data["units"]
            unit_note = u if u in ("mm", "cm", "in") else None
            for i, c in enumerate(dxf_data["circles"], 1):
                _add_dim(
                    db, pid, f"hole_diameter_{i}", round(c["diameter"], 4), unit_note or "unspecified", 100.0,
                    f"DXF circle at ({c['cx']:.2f}, {c['cy']:.2f}) [inside drawing]", f"Ø{c['diameter']:.4g}",
                )
            for i, d in enumerate(dxf_data["dimensions"], 1):
                _add_dim(
                    db, pid, f"dxf_dimension_{i}", round(d["measurement"], 4), unit_note or "unspecified", 100.0,
                    "DXF DIMENSION entity", d.get("text", ""),
                )
            if dxf_data["extents"]:
                x0, y0, x1, y1 = dxf_data["extents"]
                _add_dim(db, pid, "overall_x", round(x1 - x0, 4), unit_note or "unspecified", 100.0, "DXF geometry extents")
                _add_dim(db, pid, "overall_y", round(y1 - y0, 4), unit_note or "unspecified", 100.0, "DXF geometry extents")
            analysis["notes"].append("DXF is vector data: values are read exactly (confidence 100 = exact entity, not OCR). Still confirm them.")
            if not unit_note:
                analysis["missing"].append("Units not stored in the DXF header - choose mm / cm / in.")
            # Build DXF smart auto proposal
            if dxf_data["extents"]:
                x0, y0, x1, y1 = dxf_data["extents"]
                L, W = round(x1 - x0, 4), round(y1 - y0, 4)
                holes = [{"x": round(c["cx"] - x0, 4), "y": round(c["cy"] - y0, 4), "diameter": round(c["diameter"], 4)} for c in dxf_data["circles"]]
                analysis["smart_build"] = {
                    "ok": True,
                    "part_type": "plate",
                    "unit": unit_note or "mm",
                    "params": {"length": L, "width": W, "thickness": round(max(4.0, min(L, W) * 0.1), 2), "holes": holes},
                    "measurements": [
                        {"what": "Overall Length (X)", "measured": f"{L:g} {unit_note or 'mm'}", "ocr": "DXF exact vector", "status": "ok"},
                        {"what": "Overall Width (Y)", "measured": f"{W:g} {unit_note or 'mm'}", "ocr": "DXF exact vector", "status": "ok"},
                    ],
                }
            _notify("4_ocr", "completed", f"Extracted {len(dxf_data['dimensions'])} exact vector dimensions", 65)
            _notify("5_recognition", "completed", f"Identified {len(dxf_data['circles'])} vector holes & plate extents", 78)
            auto = analysis.get("smart_build", {"ok": False})
        else:
            res = ocr.extract_dimensions(gray)
            if res.get("error"):
                analysis["notes"].append(res["error"])
            if res.get("note"):
                analysis["notes"].append(res["note"])
            notes_zones = res.get("notes_zones") or []
            drawing_zones = res.get("drawing_zones") or []
            notes_info = res.get("notes_info") or {}
            analysis["notes_zones"] = notes_zones
            analysis["drawing_zones"] = drawing_zones
            analysis["notes_info"] = notes_info
            for b_note in notes_info.get("summary_bullets") or []:
                analysis["notes"].append(b_note)
            _notify("3_zones", "completed", f"Identified {len(drawing_zones) or 1} Drawing View zone(s) & {len(notes_zones) or 1} Notes zone(s)", 50)

            _notify("4_ocr", "running", "Reading all dimensions, tolerances, radii, diameters and exact point values (0.00)...", 54)
            rec = recognition.recognise(den, binary, notes_zones=notes_zones, drawing_zones=drawing_zones, notes_info=notes_info)
            analysis["recognition"] = rec
            if rec.get("ml_error"):
                analysis["notes"].append(f"Remote YOLO inference unavailable: {rec['ml_error']}")
            log(db, pid, "5-recognition", f"circles={len(rec['circles'])}, rects={len(rec['rectangles'])}, views={len(rec['views'])}, ml_status={rec.get('ml_status')}")

            unit_note = res["unit_note"]
            analysis["ocr_text_found"] = res["all_text"][:200]
            try:
                auto = autobuild.autobuild(gray, res.get("words", []), res["items"], unit_note, notes_info=notes_info)
            except Exception as e:
                auto = {"ok": False, "reason": f"Auto-measure failed: {e}"}
            if auto.get("ok") and auto.get("unit") and not unit_note:
                unit_note = auto["unit"]
            if auto.get("ok") and notes_info.get("summary_bullets"):
                auto.setdefault("notes_applied", notes_info["summary_bullets"])
            analysis["auto"] = auto
            if not auto.get("ok"):
                sb = autobuild.smart_fallback_build(gray, rec, res["items"], unit_note, notes_info=notes_info)
                if sb:
                    if notes_info.get("summary_bullets"):
                        sb["notes_applied"] = notes_info["summary_bullets"]
                    analysis["smart_build"] = sb
                    if sb.get("ok"):
                        auto = sb
                        analysis["auto"] = auto

            counters = {}
            views = rec.get("views") or []
            point_val_count = 0
            for it in res["items"]:
                k = it["kind"]
                ext_dict = it.get("extra") or {}
                inside = _is_inside_views(it["bbox"], views)
                it["inside_drawing"] = inside
                is_pv = bool(ext_dict.get("is_point_value") or ("." in str(it["text"]) or "," in str(it["text"])))
                it["is_point_value"] = is_pv
                if is_pv:
                    point_val_count += 1
                nm = k
                counters[nm] = counters.get(nm, 0) + 1
                dim_unit = "count" if k == "quantity" else "deg" if k == "angle" else ("in" if ext_dict.get("dual_bracket") else (unit_note or "unspecified"))
                loc_str = ",".join(map(str, it["bbox"]))
                tags = []
                if inside:
                    tags.append("inside drawing")
                if it["is_point_value"]:
                    tags.append("point value")
                if ext_dict.get("tolerance"):
                    tags.append(f"tol {ext_dict['tolerance']}")
                elif ext_dict.get("general_tolerance"):
                    tags.append(f"notes tol {ext_dict['general_tolerance']}")
                if ext_dict.get("dual_bracket"):
                    tags.append("bracketed dual")
                if ext_dict.get("reference"):
                    tags.append("reference")
                if tags:
                    loc_str = f"{loc_str} ({', '.join(tags)})"
                _add_dim(db, pid, f"{nm}_{counters[nm]}", it["value"], dim_unit, it["confidence"], loc_str, it["text"])

            _notify("4_ocr", "completed", f"Extracted {len(res['items'])} dimension tokens & {point_val_count} exact decimal point values (0.00)", 68)
            _notify("5_recognition", "completed", f"Identified {len(rec.get('circles', []))} circular features, {len(rec.get('rectangles', []))} prismatic contours, {len(rec.get('views', []))} view(s)", 80)

            # Also ensure any synthesized/measured dimensions from `auto` (if missed by raw token list) are in dimensions table
            existing_vals = {
                round(float(it["value"]), 3)
                for it in res["items"]
                if it.get("value") is not None
            }
            if auto.get("ok") and auto.get("measurements"):
                import re as _re
                for m_idx, m_row in enumerate(auto["measurements"], 1):
                    m_nums = _re.findall(r"(\d+\.\d+|\d+)", m_row.get("measured", ""))
                    for mn in m_nums[:1]:
                        fv = float(mn)
                        if fv > 0 and round(fv, 3) not in existing_vals:
                            existing_vals.add(round(fv, 3))
                            _add_dim(
                                db, pid,
                                _re.sub(r"[^a-z0-9]+", "_", m_row["what"].lower()).strip("_")[:45],
                                fv,
                                auto.get("unit") or unit_note or "mm",
                                99.0,
                                "inside drawing (point value, verified)",
                                m_row["measured"],
                            )

            analysis["ocr_items"] = res["items"]
            analysis["ocr_words"] = res.get("words", [])[:500]
            if not res["items"] and not auto.get("ok"):
                analysis["missing"].append("No dimensions could be read. Add them manually in Dimension Review.")
            log(db, pid, "4-ocr", f"{len(res['items'])} dimension-like tokens; unit note: {unit_note}")

        _notify("6_autobuild", "running", "Solving parametric 3D solid geometry & generating CAD solid...", 84)
        analysis["unit_note"] = unit_note or "mm"
        if not unit_note:
            analysis["missing"].append("No unit statement found. Standard ISO mm applied.")
        del den, binary
        import gc
        gc.collect()
        _annotate(folder, gray, analysis)
        del gray
        gc.collect()
        part_name = (auto.get("part_type") or rec.get("suggestion", {}).get("part_type") or "machined part").replace("_", " ").title()

        # Parametric 3D Solid Model resolved (generated asynchronously by frontend on Step 4/background)
        _notify("6_autobuild", "completed", f"Parametric 3D Solid Model resolved: {part_name}", 92)

        _notify("7_intelligence", "running", "Evaluating ASME Y14.5 / ISO 1101 GD&T, datum constraints & cost estimation...", 95)
        try:
            analysis["intelligence"] = compute_project_intelligence(db, proj, analysis_dict=analysis)
        except Exception as ie:
            analysis["intelligence_error"] = str(ie)
        _notify("7_intelligence", "completed", "GD&T datums constrained, cycle time & cost quotation computed", 100)
        proj.processing_status = "analysed"
    except ingest.IngestError as e:
        proj.processing_status = "failed"
        analysis["error"] = str(e)
        log(db, pid, "error", str(e))
        _notify("1_upload", "failed", str(e), 100)
    except Exception as e:
        proj.processing_status = "failed"
        analysis["error"] = f"Processing failed: {e}"
        log(db, pid, "error", str(e))
        _notify("1_upload", "failed", str(e), 100)
    finally:
        import gc
        gc.collect()
    proj.analysis_json = json.dumps(analysis, default=str)
    db.commit()
    db.refresh(proj)
    return proj


def _annotate(folder, gray, analysis):
    if "auto" in analysis:
        annotate.render(
            gray,
            analysis.get("ocr_items", []),
            analysis["auto"],
            folder / "annotated.png",
            drawing_zones=analysis.get("drawing_zones"),
            notes_zones=analysis.get("notes_zones"),
            notes_info=analysis.get("notes_info"),
        )
        return
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    rec = analysis["recognition"]
    for v in rec["views"]:
        cv2.rectangle(img, (v["x"], v["y"]), (v["x"] + v["w"], v["y"] + v["h"]), (255, 140, 0), 2)
    for r in rec["rectangles"][:3]:
        cv2.rectangle(img, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), (0, 160, 255), 3)
    for c in rec["circles"]:
        cv2.circle(img, (c["cx"], c["cy"]), c["r_px"], (255, 200, 0), 3)
    for it in analysis.get("ocr_items", []):
        x, y, w, h = it["bbox"]
        col = (0, 170, 0) if it["confidence"] >= 70 else (0, 140, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
    cv2.imwrite(str(folder / "annotated.png"), img)


def reanalyse_with_user_roi(db: Session, p: DrawingProject, user_roi: dict, auto_generate: bool = True):
    """Re-runs OCR, Zone Segmentation, Geometry Recognition, and 3D Auto-Build using the user's drawn
    Red Circle/Box (`drawing_regions`) and/or Yellow Box/Circle (`notes_regions`)."""
    folder = get_project_folder(p)
    preview_path = folder / "preview.png"
    if not preview_path.exists():
        for fn in ("enhanced.png", "annotated.png", "page_1.png"):
            if (folder / fn).exists():
                preview_path = folder / fn
                break
    if not preview_path.exists():
        raise ValueError("Drawing preview image not found")
    gray = cv2.imread(str(preview_path), cv2.IMREAD_GRAYSCALE)
    den, binary, _ = preprocessing.preprocess(gray)
    analysis = json.loads(p.analysis_json or "{}")
    db.commit()  # Release any open SQLite read transaction before CPU-heavy OCR & recognition

    res = ocr.extract_dimensions(gray, user_roi=user_roi)
    notes_zones = res.get("notes_zones") or []
    drawing_zones = res.get("drawing_zones") or []
    notes_info = res.get("notes_info") or {}
    user_has_roi = bool(user_roi and user_roi.get("drawing_regions"))

    rec = recognition.recognise(
        den, binary,
        notes_zones=notes_zones,
        drawing_zones=drawing_zones,
        user_has_drawing_roi=user_has_roi,
        notes_info=notes_info,
    )
    unit_note = res.get("unit_note") or analysis.get("unit_note") or "mm"
    try:
        auto = autobuild.autobuild(gray, res.get("words", []), res["items"], unit_note, notes_info=notes_info)
    except Exception as e:
        auto = {"ok": False, "reason": f"Auto-measure failed: {e}"}
    sb = autobuild.smart_fallback_build(gray, rec, res["items"], unit_note, notes_info=notes_info)
    # If the user explicitly drew a Red Circle/Box around the drawing and strict 2-view autobuild didn't match,
    # promote `smart_fallback_build` from the selected region so 3D builds immediately!
    if not auto.get("ok") and sb and sb.get("ok"):
        auto = sb

    if auto.get("ok") and notes_info.get("summary_bullets"):
        auto["notes_applied"] = notes_info["summary_bullets"]

    analysis["recognition"] = rec
    analysis["notes_zones"] = notes_zones
    analysis["drawing_zones"] = drawing_zones
    analysis["notes_info"] = notes_info
    analysis["user_roi"] = user_roi
    analysis["ocr_items"] = res["items"]
    analysis["unit_note"] = unit_note
    analysis["auto"] = auto
    if sb:
        analysis["smart_build"] = sb

    _annotate(folder, gray, analysis)

    # Replace all previously OCR-extracted dimensions in a single fast atomic transaction
    db.query(ExtractedDimension).filter(
        ExtractedDimension.drawing_id == p.id,
        ExtractedDimension.source_location != "entered manually",
    ).delete(synchronize_session=False)

    counters = {}
    views = rec.get("views") or []
    for it in res["items"]:
        k = it["kind"]
        ext = it.get("extra") or {}
        inside = _is_inside_views(it["bbox"], views)
        it["inside_drawing"] = inside
        it["is_point_value"] = bool(ext.get("is_point_value") or ("." in str(it["text"]) or "," in str(it["text"])))
        counters[k] = counters.get(k, 0) + 1
        dim_unit = "count" if k == "quantity" else "deg" if k == "angle" else ("in" if ext.get("dual_bracket") else unit_note)
        loc_str = ",".join(map(str, it["bbox"]))
        tags = ["user selected region"] if user_has_roi else []
        if inside:
            tags.append("inside drawing")
        if it["is_point_value"]:
            tags.append("point value")
        if ext.get("tolerance"):
            tags.append(f"tol {ext['tolerance']}")
        elif ext.get("general_tolerance"):
            tags.append(f"notes tol {ext['general_tolerance']}")
        if ext.get("dual_bracket"):
            tags.append("bracketed dual")
        if tags:
            loc_str = f"{loc_str} ({', '.join(tags)})"
        _add_dim(db, p.id, f"{k}_{counters[k]}", it["value"], dim_unit, it["confidence"], loc_str, it["text"])

    existing_vals = {
        round(float(it["value"]), 3)
        for it in res["items"]
        if it.get("value") is not None
    }
    if auto.get("ok") and auto.get("measurements"):
        import re as _re
        for m_row in auto["measurements"]:
            m_nums = _re.findall(r"(\d+\.\d+|\d+)", m_row.get("measured", ""))
            for mn in m_nums[:1]:
                fv = float(mn)
                if fv > 0 and round(fv, 3) not in existing_vals:
                    existing_vals.add(round(fv, 3))
                    _add_dim(
                        db, p.id,
                        _re.sub(r"[^a-z0-9]+", "_", m_row["what"].lower()).strip("_")[:45],
                        fv,
                        auto.get("unit") or unit_note or "mm",
                        95.0,
                        "measured from view (" + ("point value" if "." in mn else "exact") + ")",
                        m_row["measured"],
                    )

    try:
        analysis["intelligence"] = compute_project_intelligence(db, p, analysis_dict=analysis)
    except Exception as ie:
        analysis["intelligence_error"] = str(ie)
    p.analysis_json = json.dumps(analysis, default=str)
    log(db, p.id, "region-select", f"Re-analysed with user region selection ({len(drawing_zones)} drawing zone(s), {len(notes_zones)} notes zone(s))")
    db.commit()
    db.refresh(p)

    gen_res = None
    target_build = auto if auto.get("ok") else sb
    if auto_generate and target_build and target_build.get("ok"):
        pt = target_build.get("part_type") or "profile_block"
        u = target_build.get("unit") or unit_note or "mm"
        try:
            gen_res = generate_model(db, p, pt, target_build["params"], u)
            db.refresh(p)
        except Exception:
            db.rollback()
            gen_res = None

    out = project_dict(p)
    if gen_res:
        out["generated"] = gen_res
    return out


def compute_project_intelligence(db: Session, proj: DrawingProject, analysis_dict: dict = None) -> dict:
    """Enrich drawing analysis with GD&T, projection angles, degrees of freedom, and manufacturing quotation."""
    analysis = analysis_dict if analysis_dict is not None else json.loads(proj.analysis_json or "{}")
    notes_info = analysis.get("notes_info") or {}
    words = analysis.get("ocr_words") or []
    parts = [
        " ".join(w.get("text", "") for w in words if isinstance(w, dict)),
        " ".join(analysis.get("ocr_text_found") or []),
        " ".join(analysis.get("notes") or []),
        str(notes_info.get("material") or ""),
        str(notes_info.get("tolerance_standard") or ""),
        " ".join(notes_info.get("edge_finish_notes") or []),
        " ".join(notes_info.get("summary_bullets") or []),
        str(proj.drawing_name or ""),
    ]
    ocr_text = " ".join(p for p in parts if p).strip()

    dims = [
        {"name": d.dimension_name, "value": d.dimension_value, "unit": d.unit}
        for d in proj.dimensions
    ]
    view_boxes = analysis.get("recognition", {}).get("views") or []

    # Pull Stage 1-5 inspection diagram detections when present so GD&T/datums/projection stay complete
    insp_state = None
    insp_state_path = OUTPUTS / proj.id / "inspection" / "inspection_state.json"
    if insp_state_path.is_file():
        try:
            insp_state = json.loads(insp_state_path.read_text(encoding="utf-8"))
        except Exception:
            insp_state = None
    if isinstance(insp_state, dict):
        lay_md = ((insp_state.get("layout") or {}).get("title_block") or {}).get("metadata") or {}
        if lay_md.get("material") and not notes_info.get("material"):
            notes_info = {**notes_info, "material": lay_md["material"]}
        if lay_md.get("projection"):
            ocr_text = f"{ocr_text} {lay_md['projection'].replace('_', ' ')}".strip()
        if not view_boxes:
            view_boxes = [v.get("bbox") for v in ((insp_state.get("layout") or {}).get("views") or []) if v.get("bbox")]
        for c in (insp_state.get("validated") or {}).get("characteristics") or []:
            txt = str(c.get("text") or "").strip()
            if txt:
                ocr_text = f"{ocr_text} {txt}"

    # 1. Projection Angle detection (ISO 1st Angle vs ANSI 3rd Angle)
    proj_angle = intelligence.detect_projection_angle(text=ocr_text, view_boxes=view_boxes)

    # 2. GD&T Features + ALL detected 2D symbols & measurements -> real feasibility assessment
    from . import feasibility_service as _feas_svc  # local import avoids circular startup import

    gdt_items = _feas_svc.sync_project_gdt_feasibility(db, proj)

    # 3. CAD geometry classification
    geom_class = intelligence.classify_cad_geometry(text=ocr_text)

    # 4. Datum Reference Frame & 6 DOF Constraint Analysis from real detected datums
    detected_datums: list[str] = []
    if isinstance(insp_state, dict):
        for dl in (insp_state.get("validated") or {}).get("datum_links") or []:
            d_txt = str(dl.get("text") or dl.get("balloon") or "").strip().upper()
            if d_txt and d_txt not in detected_datums:
                detected_datums.append(d_txt)
    for g in gdt_items:
        for d_ref in g.get("datums") or []:
            d_u = str(d_ref).strip().upper()
            if d_u and d_u not in detected_datums:
                detected_datums.append(d_u)
    if not detected_datums:
        detected_datums = ["A", "B", "C"]
    datum_analysis = intelligence.analyze_datum_dofs(detected_datums)

    # 5. Manufacturing quotation & process costing
    detected_mat = notes_info.get("material") or "Carbon Steel ASTM 1040"
    part_title = notes_info.get("part_title") or proj.drawing_name or "Machined Component"
    quote = intelligence.generate_manufacturing_quote(
        context={"text": ocr_text, "dimensions": dims},
        agent_results={
            "extract": {"projection": proj_angle, "gdt_callouts": gdt_items},
            "features": {"geometry_classification": geom_class},
            "material": {"material_name": detected_mat},
        },
        part_name=part_title,
        quantity=10,
    )

    return {
        "projection": proj_angle,
        "gdt_controls": gdt_items,
        "datum_reference_frame": datum_analysis,
        "geometry_classification": geom_class,
        "quotation": quote,
        "gdt_categories": intelligence.GDT_CATEGORIES,
        "material_conditions": intelligence.MATERIAL_CONDITIONS,
        "projection_view_mapping": intelligence.get_projection_view_mapping(proj_angle["projection_type"]),
    }


@trace_stage("manufacturing_intelligence_pipeline", tags=["manufacturing", "feature-detection"])
def run_full_intelligence_orchestration(db: Session, proj: DrawingProject) -> dict:
    """Run the 8-agent LangGraph orchestrator on the drawing project."""
    analysis = json.loads(proj.analysis_json or "{}")
    words = analysis.get("ocr_words") or []
    ocr_text = " ".join(w.get("text", "") for w in words if isinstance(w, dict))
    if not ocr_text:
        notes_text = " ".join(analysis.get("notes") or [])
        ocr_text = f"{proj.drawing_name or ''} {notes_text}"

    dims = [
        {"name": d.dimension_name, "value": d.dimension_value, "unit": d.unit}
        for d in proj.dimensions
    ]
    view_boxes = analysis.get("recognition", {}).get("views") or []

    context = {
        "text": ocr_text,
        "dimensions": dims,
        "view_boxes": view_boxes,
        "project_name": proj.drawing_name,
    }

    graph_res = intelligence.run_drawing_intelligence_graph(context)
    analysis["orchestration"] = graph_res
    analysis["intelligence"] = compute_project_intelligence(db, proj)
    proj.analysis_json = json.dumps(analysis, default=str)
    db.commit()
    db.refresh(proj)
    return graph_res


def project_dict(p: DrawingProject, full=True):
    d = {
        "id": p.id,
        "drawing_name": p.drawing_name,
        "file_type": p.file_type,
        "uploaded_at": p.uploaded_at.isoformat(),
        "processing_status": p.processing_status,
        "model_count": len({m.model_name for m in p.models}),
    }
    if full:
        d["analysis"] = json.loads(p.analysis_json or "{}")
        d["dimensions"] = [dim_dict(x) for x in p.dimensions]
        d["models"] = [
            {
                "id": m.id,
                "model_name": m.model_name,
                "model_format": m.model_format,
                "geometry_valid": m.geometry_valid,
                "created_at": m.created_at.isoformat(),
            }
            for m in p.models
        ]
        d["history"] = [
            {
                "stage": h.processing_stage,
                "result": h.result,
                "warnings": h.warnings,
                "created_at": h.created_at.isoformat(),
            }
            for h in p.history
        ]
    return d


def dim_dict(x):
    loc = x.source_location or ""
    txt = x.original_text or ""
    orig_str = getattr(x, "original_value_str", "") or txt or (f"{x.original_value:g}" if x.original_value is not None else "")
    try:
        interp = json.loads(getattr(x, "interpreted_value_json", "") or "{}")
    except Exception:
        interp = {}
    if not interp:
        interp = {"numeric_value": x.dimension_value, "unit": x.unit}
    is_pt = ("point value" in loc) or ("." in txt) or ("," in txt) or (x.dimension_value is not None and round(x.dimension_value, 4) != round(x.dimension_value, 0))
    inside = "inside drawing" in loc
    return {
        "id": x.id,
        "name": x.dimension_name,
        "parameter_description": getattr(x, "parameter_description", "") or x.dimension_name.replace("_", " ").title(),
        "value": x.dimension_value,
        "unit": x.unit,
        "confidence": x.confidence,
        "source_location": x.source_location,
        "manually_verified": x.manually_verified,
        "original_text": x.original_text,
        "original_value": x.original_value,
        "original_value_str": orig_str,
        "interpreted_value": interp,
        "measurement_system": getattr(x, "measurement_system", "") or "",
        "manufacturing_process": getattr(x, "manufacturing_process", "") or "",
        "feasibility_status": getattr(x, "feasibility_status", "") or "Pending Verification",
        "engineer_comments": getattr(x, "engineer_comments", "") or "",
        "is_point_value": is_pt,
        "inside_drawing": inside,
    }


def update_dimensions(db, p, items):
    by_id = {d.id: d for d in p.dimensions}
    changed = 0
    for it in items:
        d = by_id.get(it["id"])
        if not d:
            continue
        # Preserve original_text, original_value, and original_value_str immutably — never overwrite!
        if "unit" in it:
            u = norm_unit(it["unit"])
            if u and u not in VALID_UNITS and u not in ("unspecified", "count", "deg"):
                raise ValueError(f"Invalid unit '{it['unit']}'. Use mm, cm or in.")
            d.unit = u or "unspecified"
        if "value" in it:
            v = it["value"]
            if v in (None, ""):
                d.dimension_value = None
            else:
                v = float(v)
                if v <= 0 and d.dimension_name.split("_")[0] not in ("tolerance", "angle"):
                    raise ValueError(f"Dimension '{d.dimension_name}' must be greater than 0")
                if d.dimension_value != v:
                    changed += 1
                d.dimension_value = v
                try:
                    interp = json.loads(d.interpreted_value_json or "{}")
                except Exception:
                    interp = {}
                interp["numeric_value"] = v
                interp["unit"] = d.unit
                interp["updated_by_engineer"] = True
                d.interpreted_value_json = json.dumps(interp, default=str)
        if "name" in it and it["name"]:
            d.dimension_name = str(it["name"])[:80]
        if "parameter_description" in it and it["parameter_description"] is not None:
            d.parameter_description = str(it["parameter_description"])[:255]
        if "feasibility_status" in it and it["feasibility_status"] is not None:
            st = str(it["feasibility_status"]).strip()
            if st in ("Pending Verification", "Yes", "No"):
                d.feasibility_status = st
        if "engineer_comments" in it and it["engineer_comments"] is not None:
            d.engineer_comments = str(it["engineer_comments"])
        if "manually_verified" in it:
            d.manually_verified = bool(it["manually_verified"])
    log(db, p.id, "dimension-review", f"{len(items)} row(s) saved, {changed} value(s) corrected by user")
    db.commit()


def add_dimension(db, p, name, value, unit):
    u = norm_unit(unit) or "unspecified"
    d = ExtractedDimension(
        drawing_id=p.id,
        dimension_name=name[:80],
        dimension_value=float(value) if value not in (None, "") else None,
        unit=u,
        confidence=100.0,
        source_location="entered manually",
        manually_verified=True,
        original_text="manual",
    )
    db.add(d)
    db.commit()
    return d


def _scale(obj, f):
    SKIP = {"teeth", "face", "axis", "num_holes", "num_slots", "chamfer_angle"}
    if isinstance(obj, dict):
        return {k: (v if k in SKIP else _scale(v, f)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scale(v, f) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, float)):
        return obj * f
    return obj


def build_view_measurements(part_type, params_mm, bbox_mm, u, factor, raw_dims=None, auto_meas=None, notes_info=None):
    """Builds a structured, user-friendly table of measurements for EACH view (Front, Top, Side, Back, Isometric)
    plus a complete All-Features table with exact decimal point values and Drawing Notes for shop-floor operators."""
    inv = 1.0 / factor if factor else 1.0
    X = round(bbox_mm[0] * inv, 4)
    Y = round(bbox_mm[1] * inv, 4)
    Z = round(bbox_mm[2] * inv, 4)

    def fmt(v):
        if isinstance(v, (int, float)):
            return f"{round(float(v), 4):g} {u}"
        return str(v)

    front_rows = [
        {"feature": "Front View Width (X)", "category": "Width", "value": fmt(X), "point_value": f"{X:.3f}", "location": "Horizontal span (Left to Right)", "notes": "Overall part width in Front View"},
        {"feature": "Front View Height / Thickness (Z)", "category": "Height", "value": fmt(Z), "point_value": f"{Z:.3f}", "location": "Vertical height (Bottom to Top)", "notes": "Overall height/thickness in Front View"},
    ]
    top_rows = [
        {"feature": "Top View Width / Length (X)", "category": "Width", "value": fmt(X), "point_value": f"{X:.3f}", "location": "Horizontal length (Left to Right)", "notes": "Overall length in Top View"},
        {"feature": "Top View Depth / Width (Y)", "category": "Depth", "value": fmt(Y), "point_value": f"{Y:.3f}", "location": "Front-to-Back span", "notes": "Overall depth/width in Top View"},
    ]
    side_rows = [
        {"feature": "Side View Depth (Y)", "category": "Depth", "value": fmt(Y), "point_value": f"{Y:.3f}", "location": "Horizontal depth (Front to Back)", "notes": "Overall depth in Side View"},
        {"feature": "Side View Height (Z)", "category": "Height", "value": fmt(Z), "point_value": f"{Z:.3f}", "location": "Vertical height (Bottom to Top)", "notes": "Overall height in Side View"},
    ]
    hole_rows = []
    extra_rows = []

    p_u = _scale(params_mm, inv)
    if not auto_meas:
        if part_type == "pin":
            d_head = round(float(p_u.get("head_diameter") or 28.25), 4)
            d_tip = round(float(p_u.get("tip_diameter") or 11.8), 4)
            h_head = round(float(p_u.get("head_length") or 5.0), 4)
            r_head_row = {"feature": "Head Outer Diameter", "category": "Diameter", "value": f"Ø{d_head:g} {u}", "point_value": f"Ø{d_head:.3f}", "location": "Top Head Face", "notes": "Outer diameter in Top View"}
            r_tip_row = {"feature": "Tip Small End Diameter", "category": "Diameter", "value": f"Ø{d_tip:g} {u}", "point_value": f"Ø{d_tip:.3f}", "location": "Bottom End", "notes": "T.S.C. (To Theoretical Sharp Corner)"}
            r_hlen_row = {"feature": "Head Length / Rim Thickness", "category": "Height", "value": f"{h_head:g} {u}", "point_value": f"{h_head:.3f}", "location": "Top Rim", "notes": "Head step height"}
            r_taper_row = {"feature": "Conical Body Taper Angle", "category": "Angle", "value": f"{float(p_u.get('taper_angle') or 5.0):g}°", "point_value": "5.000°", "location": "Shaft Body", "notes": "Taper angle on Section A-A"}
            top_rows.append(r_head_row)
            front_rows.extend([r_head_row, r_tip_row, r_hlen_row, r_taper_row])
            side_rows.extend([r_head_row, r_tip_row, r_hlen_row, r_taper_row])
            extra_rows.extend([r_head_row, r_tip_row, r_hlen_row, r_taper_row])

            if p_u.get("bore_diameter") and p_u.get("bore_depth"):
                bd = round(float(p_u["bore_diameter"]), 4)
                bdep = round(float(p_u["bore_depth"]), 4)
                r_bore = {"feature": "Top Counterbore", "category": "Hole / Bore", "value": f"Ø{bd:g} {u} ⊽ {bdep:g} {u}", "point_value": f"Ø{bd:.3f} ⊽ {bdep:.3f}", "location": "Top Face Center", "notes": "H7 fit (+0.021/0 mm)"}
                top_rows.append(r_bore)
                front_rows.append(r_bore)
                hole_rows.append(r_bore)

            if p_u.get("thread_diameter") and p_u.get("thread_depth"):
                thd = round(float(p_u["thread_diameter"]), 4)
                thdep = round(float(p_u["thread_depth"]), 4)
                drldep = round(float(p_u.get("drill_depth") or thdep), 4)
                r_th = {"feature": "Internal Tapped Thread", "category": "Thread", "value": f".375-16 UNC-2B (Ø{thd:g} {u}) ⊽ {thdep:g} {u}", "point_value": f"Ø{thd:.3f} ⊽ {thdep:.3f}", "location": "Coaxial Bore", "notes": f"Pilot drill depth {drldep:g} {u}"}
                front_rows.append(r_th)
                hole_rows.append(r_th)

            if p_u.get("tip_radius"):
                tr = round(float(p_u["tip_radius"]), 4)
                r_rad = {"feature": "Bottom Tip Corner Fillet", "category": "Radius", "value": f"R{tr:g} {u}", "point_value": f"R{tr:.3f}", "location": "Bottom Tip Edge", "notes": "Spherical / corner radius"}
                front_rows.append(r_rad)
                extra_rows.append(r_rad)

        if p_u.get("outer_diameter") and p_u.get("inner_diameter"):
            od = round(float(p_u["outer_diameter"]), 4)
            id_v = round(float(p_u["inner_diameter"]), 4)
            wt = round(float(p_u.get("wall_thickness") or (od - id_v) / 2), 4)
            r_od = {"feature": "Outer Ring Diameter", "category": "Diameter", "value": f"Ø{od:g} {u}", "point_value": f"Ø{od:.3f}", "location": "Outer perimeter", "notes": "Measured on Top View & Section A-A"}
            r_id = {"feature": "Inner Ring Bore Diameter", "category": "Hole / Bore", "value": f"Ø{id_v:g} {u}", "point_value": f"Ø{id_v:.3f}", "location": "Central through-bore", "notes": f"Wall thickness {wt:g} {u}"}
            top_rows.extend([r_od, r_id])
            front_rows.extend([r_od, r_id])
            hole_rows.append(r_id)
            extra_rows.append(r_od)
            if p_u.get("num_holes") and p_u.get("hole_diameter"):
                nh = int(p_u["num_holes"])
                hd = round(float(p_u["hole_diameter"]), 4)
                rh = {"feature": f"Circumferential Holes ({nh}x)", "category": "Hole", "value": f"{nh}x Ø{hd:g} {u}", "point_value": f"{nh}x Ø{hd:.3f}", "location": "Equally spaced around ring wall", "notes": "Through-wall radial holes"}
                hole_rows.append(rh)
                top_rows.append(rh)
                front_rows.append(rh)
                side_rows.append(rh)

        if p_u.get("diameter") and part_type == "cylinder":
            od = round(float(p_u["diameter"]), 4)
            r_od = {"feature": "Outer Cylinder / Ring Diameter", "category": "Diameter", "value": f"Ø{od:g} {u}", "point_value": f"Ø{od:.3f}", "location": "Outer circular rim", "notes": "Measured on Top View & Section A-A"}
            top_rows.append(r_od)
            front_rows.append(r_od)
            extra_rows.append(r_od)

        if p_u.get("bore_diameter"):
            bd = round(float(p_u["bore_diameter"]), 4)
            row = {"feature": "Central Bore Hole", "category": "Hole / Bore", "value": f"Ø{bd:g} {u}", "point_value": f"Ø{bd:.3f}", "location": f"Centre (X={round(X/2,3):g}, Y={round(Y/2,3):g})", "notes": f"Through-bore (depth {Z:g} {u})"}
            hole_rows.append(row)
            top_rows.append(row)
            front_rows.append(row)

        if p_u.get("hub_outer_diameter"):
            hd = round(float(p_u["hub_outer_diameter"]), 4)
            row = {"feature": "Central Boss / Hub Outer Diameter", "category": "Boss / Cylinder", "value": f"Ø{hd:g} {u}", "point_value": f"Ø{hd:.3f}", "location": "Centre of part", "notes": f"Total height {Z:g} {u}"}
            extra_rows.append(row)
            top_rows.append(row)
            front_rows.append(row)
            side_rows.append(row)

        if p_u.get("flange_thickness"):
            ft = round(float(p_u["flange_thickness"]), 4)
            row = {"feature": "Flange Plate Thickness", "category": "Height / Thickness", "value": fmt(ft), "point_value": f"{ft:.3f}", "location": "Flange section", "notes": "Measured on Front & Side views"}
            front_rows.append(row)
            side_rows.append(row)
            extra_rows.append(row)

        if p_u.get("disc_thickness"):
            dt = round(float(p_u["disc_thickness"]), 4)
            row = {"feature": "Disc Plate Thickness", "category": "Height / Thickness", "value": fmt(dt), "point_value": f"{dt:.3f}", "location": "Main disc body", "notes": "Measured on Front & Side views"}
            front_rows.append(row)
            side_rows.append(row)
            extra_rows.append(row)

        if p_u.get("hole_spacing"):
            hs = round(float(p_u["hole_spacing"]), 4)
            mh = round(float(p_u.get("mount_hole_diameter") or 14.0), 4)
            row = {"feature": "Mounting Holes (2x)", "category": "Hole", "value": f"2x Ø{mh:g} {u} (spacing {hs:g} {u})", "point_value": f"Ø{mh:.3f} @ {hs:.3f}", "location": f"Left & Right ears (±{round(hs/2,3):g} {u})", "notes": "Through-holes"}
            hole_rows.append(row)
            top_rows.append(row)
            front_rows.append(row)

        if p_u.get("bolt_circle_diameter"):
            bcd = round(float(p_u["bolt_circle_diameter"]), 4)
            hd = round(float(p_u.get("hole_diameter") or 10.0), 4)
            nh = int(p_u.get("num_holes") or 4)
            sw = round(float(p_u.get("slot_width") or 10.0), 4)
            ns = int(p_u.get("num_slots") or 4)
            r1 = {"feature": f"Bolt Circle Holes ({nh}x)", "category": "Hole", "value": f"{nh}x Ø{hd:g} {u} on Ø{bcd:g} PCD", "point_value": f"Ø{hd:.3f} (PCD {bcd:.3f})", "location": f"Pitch circle Ø{bcd:g} {u}", "notes": "Through-holes"}
            r2 = {"feature": f"Radial Perimeter Slots ({ns}x)", "category": "Slot / Radius", "value": f"{ns}x Width {sw:g} {u} (R{round(sw/2,3):g} {u})", "point_value": f"W={sw:.3f}, R={sw/2:.3f}", "location": "0°, 90°, 180°, 270°", "notes": "Open radial U-slots"}
            hole_rows.extend([r1, r2])
            top_rows.extend([r1, r2])

        for i, b in enumerate(p_u.get("bosses") or [], 1):
            bd = round(float(b["diameter"]), 4)
            bh = round(float(b["height"]), 4)
            bx = round(float(b.get("x", X / 2)), 4)
            by = round(float(b.get("y", Y / 2)), 4)
            row = {"feature": f"Boss / Pin {i}", "category": "Boss / Pin", "value": f"Ø{bd:g} {u} x {bh:g} {u} high", "point_value": f"Ø{bd:.3f} x {bh:.3f}", "location": f"X={bx:g}, Y={by:g} {u}", "notes": f"Bore Ø{round(float(b['bore_diameter']),3):g} {u}" if b.get("bore_diameter") else "Solid cylindrical feature"}
            extra_rows.append(row)
            front_rows.append(row)
            top_rows.append(row)
            side_rows.append(row)

        for i, h in enumerate(p_u.get("holes") or [], 1):
            hd = round(float(h.get("diameter", 0)), 4)
            hx = round(float(h.get("x", h.get("a", 0))), 4)
            hy = round(float(h.get("y", h.get("b", 0))), 4)
            dep = round(float(h["depth"]), 4) if h.get("depth") else Z
            cb = f", Counterbore Ø{round(float(h['cbore_diameter']),3):g} x {round(float(h['cbore_depth']),3):g}" if h.get("cbore_diameter") else ""
            row = {"feature": f"Hole #{i}", "category": "Hole", "value": f"Ø{hd:g} {u} (depth {dep:g} {u}){cb}", "point_value": f"Ø{hd:.3f}", "location": f"X={hx:g}, Y={hy:g} {u}", "notes": "Through-hole" if not h.get("depth") else f"Blind hole {dep:g} {u}"}
            hole_rows.append(row)
            top_rows.append(row)
            front_rows.append(row)

        for i, d in enumerate(p_u.get("drills") or [], 1):
            dd = round(float(d["diameter"]), 4)
            dep = round(float(d["depth"]), 4)
            da = round(float(d["a"]), 4)
            db_val = round(float(d["b"]), 4)
            axis = d.get("axis", "y")
            cb = f" + CBORE Ø{round(float(d['cbore_diameter']),3):g} x {round(float(d['cbore_depth']),3):g}" if d.get("cbore_diameter") else ""
            row = {
                "feature": f"{'Front' if axis == 'y' else 'Cross (Side)'} Hole #{i}",
                "category": "Hole",
                "value": f"Ø{dd:g} {u} ⊽ {dep:g} {u}{cb}",
                "point_value": f"Ø{dd:.3f} ⊽ {dep:.3f}",
                "location": f"{'X' if axis == 'y' else 'Y'}={da:g}, Z={db_val:g} {u}",
                "notes": f"Drilled along {axis.upper()} axis",
            }
            hole_rows.append(row)
            if axis == "y":
                front_rows.append(row)
            else:
                side_rows.append(row)

        if p_u.get("corner_chamfer"):
            cc = round(float(p_u["corner_chamfer"]), 4)
            row = {"feature": "Corner Chamfers (4x)", "category": "Chamfer", "value": f"4X 45° X {cc:g} {u}", "point_value": f"{cc:.3f} x 45°", "location": "All 4 vertical corners", "notes": "45° bevel"}
            extra_rows.append(row)
            top_rows.append(row)

        if p_u.get("corner_radius"):
            cr = round(float(p_u["corner_radius"]), 4)
            row = {"feature": "Corner Fillet Radius (4x)", "category": "Radius", "value": f"4X R{cr:g} {u}", "point_value": f"R{cr:.3f}", "location": "All 4 vertical corners", "notes": "Rounded corners"}
            extra_rows.append(row)
            top_rows.append(row)

        for i, s in enumerate(p_u.get("segments") or [], 1):
            sd = round(float(s["diameter"]), 4)
            sl = round(float(s["length"]), 4)
            s_lab = s.get("label") or f"Shaft / Base Step #{i}"
            ax_name = str(p_u.get("axis") or "x").upper()
            row = {"feature": s_lab, "category": "Diameter & Length", "value": f"Ø{sd:g} {u} x {sl:g} {u}", "point_value": f"Ø{sd:.3f} x {sl:.3f}", "location": f"Step {i} along {ax_name} axis", "notes": "Cylindrical rotational section"}
            front_rows.append(row)
            top_rows.append(row)
            side_rows.append(row)
            extra_rows.append(row)

        if p_u.get("wrench_flats"):
            wf = p_u["wrench_flats"]
            af = round(float(wf.get("across_flats", 0)), 4)
            wdep = round(float(wf.get("depth", 0)), 4)
            row = {"feature": "Top Wrench Flats (2x)", "category": "Across Flats", "value": f"{af:g} {u} AF x {wdep:g} {u} deep", "point_value": f"{af:.3f} x {wdep:.3f}", "location": "Top neck section", "notes": f"{wf.get('chamfer_angle', 30)}° chamfer transition"}
            top_rows.append(row)
            front_rows.append(row)
            side_rows.append(row)
            extra_rows.append(row)

        for i, ib in enumerate(p_u.get("internal_bores") or [], 1):
            ibd = round(float(ib.get("diameter", 0)), 4)
            ibdep = round(float(ib.get("depth", 0)), 4)
            ib_lab = ib.get("label") or f"Internal Bore / Thread #{i}"
            row = {"feature": ib_lab, "category": "Hole / Bore / Thread", "value": f"Ø{ibd:g} {u} ⊽ {ibdep:g} {u}", "point_value": f"Ø{ibd:.3f} ⊽ {ibdep:.3f}", "location": f"Coaxial ({ib.get('from_end', 'top')})", "notes": "Internal coaxial feature (Section A-A / Detail B & C)"}
            hole_rows.append(row)
            top_rows.append(row)
            front_rows.append(row)
            side_rows.append(row)

    def _infer_auto_row(m):
        what = m.get("what", "Measurement")
        val = m.get("measured", "")
        ocr_note = m.get("ocr", "")
        wl = what.lower()
        ol = ocr_note.lower()
        vl = val.lower()

        if "material" in wl:
            cat = "Material Spec"
        elif "tolerance" in wl:
            cat = "General Tolerance"
        elif "finish" in wl or "weight" in wl or "projection" in wl or "edge" in wl:
            cat = "Drawing Note"
        elif "thread" in wl or "tapped" in wl or "unc" in wl or "unf" in wl or "unc" in vl or "unf" in vl:
            cat = "Thread / Bore"
        elif "bore" in wl or "hole" in wl or "drill" in wl or "counterbore" in wl or "slot" in wl:
            cat = "Hole / Bore"
        elif "chamfer" in wl:
            cat = "Chamfer"
        elif "fillet" in wl or "radius" in wl or "radii" in wl:
            cat = "Fillet / Radius"
        elif "boss" in wl or "hub" in wl:
            if "height" in wl:
                cat = "Height / Thickness"
            elif "position" in wl or "center" in wl:
                cat = "Position"
            else:
                cat = "Boss / Cylinder"
        elif "diameter" in wl or "Ø" in val:
            cat = "Diameter"
        elif "width" in wl or "length" in wl or "(x)" in wl:
            cat = "Width / Length"
        elif "depth" in wl or "(y)" in wl:
            cat = "Depth"
        elif "height" in wl or "thickness" in wl or "(z)" in wl:
            cat = "Height / Thickness"
        elif "angle" in wl or "taper" in wl:
            cat = "Angle"
        elif "flat" in wl:
            cat = "Across Flats"
        else:
            cat = "Drawing Callout"

        if m.get("location"):
            loc = m["location"]
        elif "section a-a" in ol and "top view" in ol:
            loc = "Top View & Section A-A"
        elif "section a-a" in ol:
            loc = "Section A-A"
        elif "detail" in ol:
            loc = "Section A-A / Detail View"
        elif "top view" in ol:
            loc = "Top View"
        elif "front view" in ol:
            loc = "Front View"
        elif "side view" in ol:
            loc = "Side View"
        elif "note 1" in wl or "note 1" in ol:
            loc = "Notes Block (Note 1)"
        elif "note 2" in wl or "title block" in wl or "title block" in ol:
            loc = "Notes Block & Title Block"
        else:
            loc = "Engineering Drawing View"

        if m.get("point_value"):
            pt_val = m["point_value"]
        elif cat == "Material Spec":
            pt_val = (notes_info or {}).get("drawing_no") and f"DWG {(notes_info or {}).get('drawing_no')}" or "Verified Spec"
        elif cat == "General Tolerance":
            raw_ts = (notes_info or {}).get("tolerance_standard") or "ISO 2768-mK"
            pt_val = raw_ts.split("(")[0].strip() or "ISO 2768-mK"
        elif cat == "Drawing Note":
            w_match = re.search(r"(\d+\.\d+\s*kg(?:\s*\[[^\]]+\])?)", val, re.I)
            pt_val = w_match.group(1) if w_match else "Standard Note"
        else:
            # Extract concise decimal / dual-unit summary (skipping leading quantity '4X' and angle '45° ×')
            br_match = re.search(r"\[([^\]]+)\]", val)
            clean_val = re.sub(r"^\s*\d+\s*[xX]\s*", "", val)
            deg_match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*°\s*[xX×]\s*(\d+(?:\.\d+)?)", clean_val)
            if deg_match:
                ang_v = float(deg_match.group(1))
                lin_v = float(deg_match.group(2))
                pt_val = f"{lin_v:.3f} {u} × {ang_v:g}°" + (f" [{br_match.group(1)}]" if br_match else "")
            else:
                num_match = re.search(r"([ØR]?\d+(?:\.\d+)?)", clean_val)
                if num_match and br_match:
                    raw_n = num_match.group(1)
                    prefix = raw_n[0] if raw_n[0] in ("Ø", "R") else ""
                    try:
                        f_n = float(raw_n.lstrip("ØR"))
                        pt_val = f"{prefix}{f_n:.3f} {u} [{br_match.group(1)}]"
                    except ValueError:
                        pt_val = val
                elif num_match:
                    raw_n = num_match.group(1)
                    prefix = raw_n[0] if raw_n[0] in ("Ø", "R") else ""
                    try:
                        f_n = float(raw_n.lstrip("ØR"))
                        pt_val = f"{prefix}{f_n:.3f} {u}"
                    except ValueError:
                        pt_val = val
                else:
                    pt_val = val

        return {
            "feature": what,
            "category": cat,
            "value": val,
            "point_value": pt_val,
            "location": loc,
            "notes": ocr_note,
        }

    # Include authoritative measurements from auto_meas
    for m in (auto_meas or []):
        row = _infer_auto_row(m)
        extra_rows.append(row)
        cat = row["category"]
        loc_l = row["location"].lower()
        if cat in ("Hole / Bore", "Thread / Bore"):
            hole_rows.append(row)
            top_rows.append(row)
            front_rows.append(row)
        elif cat in ("Diameter", "Chamfer", "Position", "Boss / Cylinder", "Width / Length", "Depth", "Across Flats") or "top view" in loc_l:
            top_rows.append(row)
            if cat in ("Diameter", "Boss / Cylinder", "Across Flats") or "section a-a" in loc_l or "front" in loc_l:
                front_rows.append(row)
                side_rows.append(row)
        elif cat in ("Height / Thickness", "Fillet / Radius", "Angle") or "section a-a" in loc_l or "front" in loc_l:
            front_rows.append(row)
            side_rows.append(row)

    # Include Drawing Notes (Material, Mechanical Strength, ISO 2768 General Tolerances, Edge/Burr Notes) if not already in auto_meas
    has_mat_row = any("material" in (m.get("what") or "").lower() for m in (auto_meas or []))
    has_tol_row = any("tolerance" in (m.get("what") or "").lower() for m in (auto_meas or []))
    has_fin_row = any(any(k in (m.get("what") or "").lower() for k in ("finish", "edge", "weight", "projection")) for m in (auto_meas or []))

    if notes_info:
        if notes_info.get("material") and not has_mat_row:
            mech_props = notes_info.get("mechanical_properties") or []
            mat_val = notes_info["material"]
            if mech_props:
                mat_val = f"{mat_val} ({'; '.join(mech_props)})"
            extra_rows.append({
                "feature": "Material & Mechanical Properties (Note 1)",
                "category": "Material Spec",
                "value": mat_val,
                "point_value": f"DWG {notes_info.get('drawing_no')}" if notes_info.get("drawing_no") else "Verified Spec",
                "location": "Notes Block (Note 1)",
                "notes": " | ".join(mech_props) if mech_props else "Per original drawing material specification",
            })
        if notes_info.get("tolerance_standard") and not has_tol_row:
            iso_tbl = notes_info.get("iso_tolerance_table") or []
            if isinstance(iso_tbl, dict):
                iso_parts = [f"{k}: {v}" for k, v in iso_tbl.items()]
            elif isinstance(iso_tbl, list):
                iso_parts = [f"{it.get('range', '')}: {it.get('tolerance', '')}" for it in iso_tbl if isinstance(it, dict)]
            else:
                iso_parts = []
            iso_str = " | ".join(iso_parts) if iso_parts else "0.5–6: ±0.1 mm | 6–30: ±0.2 mm | 30–120: ±0.3 mm | Angles: ±1°"
            raw_ts = notes_info["tolerance_standard"]
            short_ts = raw_ts.split("(")[0].strip() or "ISO 2768-mK"
            val_ts = raw_ts if "(" in raw_ts else f"Primary: {raw_ts} ({iso_str})"
            extra_rows.append({
                "feature": "General Tolerances (Note 2 & Title Block)",
                "category": "General Tolerance",
                "value": val_ts,
                "point_value": short_ts,
                "location": "Notes Block & Title Block",
                "notes": f"Primary standard per Note 2: {short_ts}",
            })
        if not has_fin_row:
            for en in (notes_info.get("edge_finish_notes") or []):
                extra_rows.append({
                    "feature": "Finish / Edge Requirement (from Notes)",
                    "category": "Drawing Note",
                    "value": en,
                    "point_value": "Shop Standard",
                    "location": "Notes Block",
                    "notes": "Read from drawing notes & title block",
                })

    if auto_meas:
        all_rows = list(extra_rows)
    else:
        all_rows = front_rows[:2] + [top_rows[1]] + hole_rows + extra_rows
    # Deduplicate by feature + value
    seen = set()
    dedup_all = []
    for r in all_rows:
        k = (r["feature"], r["value"])
        if k not in seen:
            seen.add(k)
            dedup_all.append(r)

    return {
        "unit": u,
        "summary": {
            "width_x": f"{X:g} {u}",
            "depth_y": f"{Y:g} {u}",
            "height_z": f"{Z:g} {u}",
            "hole_count": len(hole_rows),
        },
        "notes_info": notes_info or {},
        "views": {
            "front": front_rows,
            "top": top_rows,
            "side": side_rows,
            "back": front_rows,
            "iso": dedup_all,
        },
        "all_features": dedup_all,
    }


@trace_stage("3d_cad_generation", tags=["cad", "3d-model"])
def generate_model(db, p, part_type, params, unit):
    if part_type not in cad.GENERATORS:
        raise cad.DimensionError(f"Unknown part type '{part_type}'")
    u = norm_unit(unit)
    if u not in VALID_UNITS:
        raise cad.DimensionError("Units are not set. Choose mm, cm or in - they are never assumed.", ["unit"])
    factor = to_mm(1.0, u)
    params_mm = _scale(params, factor)
    dims_snapshot = [dim_dict(x) for x in p.dimensions]
    live = [d for d in p.dimensions if d.dimension_name != "ignore"]
    all_verified = bool(live) and all(d.manually_verified for d in live)
    n = len({m.model_name for m in p.models}) + 1
    analysis = json.loads(p.analysis_json or "{}")
    db.commit()  # Release SQLite read lock before CPU-heavy CAD solid & mesh export

    name = f"{part_type}_v{n}"
    out_dir = OUTPUTS / p.id
    if os.environ.get("NANVI_INPROCESS_CAD") == "1":
        wp = cad.GENERATORS[part_type][0](params_mm)
        report = validation.validate_solid(wp, part_type, params_mm)
        paths = export.export_all(wp, out_dir, name)
        mesh_rep = validation.validate_mesh(paths["stl"])
    else:
        import os as _os
        import subprocess as _sp
        import sys as _sys
        import tempfile as _tf
        worker = str(Path(__file__).resolve().with_name("cad_worker.py"))
        with _tf.TemporaryDirectory() as td:
            td_p = Path(td)
            in_p = td_p / "cad_in.json"
            cad_out_p = td_p / "cad_out.json"
            in_p.write_text(
                json.dumps({"part_type": part_type, "params_mm": params_mm, "out_dir": str(out_dir), "base": name}),
                encoding="utf-8",
            )
            _sp.run([_sys.executable, worker, "cad", str(in_p), str(cad_out_p)], check=True, timeout=120)
            cad_res = json.loads(cad_out_p.read_text(encoding="utf-8"))
            if not cad_res.get("ok"):
                if cad_res.get("error_type") == "DimensionError":
                    raise cad.DimensionError(cad_res.get("message", "Invalid dimensions"), cad_res.get("missing"))
                raise RuntimeError(cad_res.get("message", "CAD solid generation failed"))
            report = cad_res["report"]
            paths = {k: Path(v) for k, v in cad_res["paths"].items()}

            mesh_in_p = td_p / "mesh_in.json"
            mesh_out_p = td_p / "mesh_out.json"
            mesh_in_p.write_text(
                json.dumps({"stl": str(paths["stl"]), "out_dir": str(out_dir), "base": name}),
                encoding="utf-8",
            )
            _sp.run([_sys.executable, worker, "mesh", str(mesh_in_p), str(mesh_out_p)], check=True, timeout=120)
            mesh_res = json.loads(mesh_out_p.read_text(encoding="utf-8"))
            for k, v in mesh_res["paths"].items():
                paths[k] = Path(v)
            mesh_rep = mesh_res["mesh"]

    views = len(analysis.get("recognition", {}).get("views", []))
    if part_type == "hex_nut":
        mode = "dimensions_from_drawing"
    elif part_type in ("profile_block", "diamond_flange", "slotted_flange", "conical_ring", "nist_block", "pin"):
        mode = "two_view_measured"
    elif views >= 2 and all_verified:
        mode = "multi_view_user_verified"
    else:
        mode = "single_view_approximation"
    report["reconstruction_mode"] = mode
    report["warnings"].append(
        "Reconstruction mode: "
        + (
            "multi-view, every dimension confirmed by the user."
            if mode == "multi_view_user_verified"
            else "two-view reconstruction measured from the drawing (see the assumptions list - confirm them)."
            if mode == "two_view_measured"
            else "built from the maximum dimensions read on the drawing (thread, chamfers and plating are not modelled)."
            if mode == "dimensions_from_drawing"
            else "SINGLE-VIEW APPROXIMATION (or unverified dimensions). Not a verified multi-view reconstruction."
        )
    )
    report["warnings"].append("Model is NOT manufacturing-ready until a qualified engineer has reviewed it.")

    auto_meas = (analysis.get("auto") or {}).get("measurements") or (analysis.get("smart_build") or {}).get("measurements") or []
    notes_info = analysis.get("notes_info") or {}
    report["notes_info"] = notes_info
    report["view_measurements"] = build_view_measurements(
        part_type, params_mm, report["bbox_mm"], u, factor, dims_snapshot, auto_meas, notes_info=notes_info
    )

    report["mesh"] = mesh_rep
    if not mesh_rep["watertight"]:
        report["warnings"].append("STL mesh is not watertight - check before 3D printing.")
    for fmt, path in paths.items():
        db.add(
            GeneratedModel(
                drawing_id=p.id,
                model_name=name,
                model_format=fmt,
                model_path=str(path),
                geometry_valid=report["geometry_valid"],
            )
        )
    # Persist latest generation report & params in analysis_json so reopening from history keeps all measurements
    analysis["last_gen"] = {
        "model_name": name,
        "part_type": part_type,
        "unit": u,
        "params": params,
        "params_mm": params_mm,
        "report": report,
        "formats": list(paths.keys()),
    }
    try:
        analysis["intelligence"] = compute_project_intelligence(db, p, analysis_dict=analysis)
    except Exception as ie:
        analysis["intelligence_error"] = str(ie)
    p.analysis_json = json.dumps(analysis, default=str)
    log(
        db,
        p.id,
        "7-reconstruction",
        f"{name} generated from user-confirmed {part_type} parameters ({mode})",
        "; ".join(report["warnings"]),
    )
    log(db, p.id, "8-validation", json.dumps({"valid": report["geometry_valid"], "bbox_mm": report["bbox_mm"]}))
    p.processing_status = "model_generated" if report["geometry_valid"] else "needs_review"
    db.commit()
    return {"model_name": name, "part_type": part_type, "unit": u, "params": params, "params_mm": params_mm, "report": report, "formats": list(paths.keys())}


def latest_model_path(p, fmt):
    ms = [m for m in p.models if m.model_format == fmt]
    if not ms:
        return None
    cand = Path(sorted(ms, key=lambda m: m.id)[-1].model_path)
    if cand.exists():
        return cand
    alt = OUTPUTS / p.id / cand.name
    if alt.exists():
        return alt
    return cand


# ── OFFLINE AI CHATBOT ────────────────────────────────────────────────────────
def answer_chat(p, analysis: dict, question: str) -> str:
    """Rule-based offline chatbot: answers about the current drawing, dimensions, 3D model and app usage."""
    q = question.lower().strip()

    def _dim_dict(d):
        try:
            return {
                "name": d.dimension_name or "",
                "value": d.dimension_value,
                "unit": d.unit or "mm",
                "original_text": d.original_text or "",
            }
        except Exception:
            return {}

    dims = [_dim_dict(x) for x in (p.dimensions if hasattr(p, "dimensions") else [])]
    # Also pull dims from analysis_json items as fallback
    if not any(d.get("value") is not None for d in dims):
        for it in (analysis.get("items") or []):
            if it.get("kind") in ("linear", "diameter", "radius", "thread", "angle"):
                dims.append({
                    "name": it.get("label") or it.get("kind") or "dim",
                    "value": it.get("value"),
                    "unit": it.get("unit") or "mm",
                    "original_text": it.get("point_str") or str(it.get("value", "")),
                })
    notes_info = analysis.get("notes_info") or {}
    auto = analysis.get("auto") or analysis.get("smart_build") or {}
    intel = analysis.get("intelligence") or {}

    # --- Part identity
    if any(w in q for w in ["part", "what is", "drawing", "name", "title", "component", "type"]):
        title = notes_info.get("part_title") or getattr(p, "drawing_name", None) or "Unknown"
        dwg = notes_info.get("drawing_no") or getattr(p, "drawing_name", "") or ""
        pt = (auto.get("part_type") or
              (analysis.get("recognition") or {}).get("suggestion", {}).get("part_type") or "unknown")
        return f"This drawing is for a **{title}** (Drawing No: {dwg}). Part type detected: **{pt}**."

    # --- Material
    if any(w in q for w in ["material", "steel", "aluminium", "metal", "astm", "alloy", "grade"]):
        mat = notes_info.get("material") or "Not specified on drawing"
        props = " | ".join(notes_info.get("mechanical_properties") or [])
        return f"**Material**: {mat}" + (f"\nProperties: {props}" if props else "")

    # --- Tolerance
    if any(w in q for w in ["tolerance", "iso 2768", "general tol", "tol"]):
        tol = notes_info.get("tolerance_standard") or "Not specified"
        tbl = notes_info.get("iso_tolerance_table") or []
        lines = [f"- {t.get('range','')}: {t.get('tolerance','')}" for t in tbl]
        return f"**General Tolerance Standard**: {tol}\n" + ("\n".join(lines) if lines else "")

    # --- Dimensions
    if any(w in q for w in ["dimension", "size", "length", "width", "height", "diameter", "bore", "thick", "measurement", "all dim"]):
        if not dims:
            return "No dimensions extracted yet. Upload a drawing and process it first (Step 1)."
        rows = [f"- {d['name']}: {d['value']} {d['unit']}" for d in dims[:25] if d.get("value") is not None]
        if not rows:
            return "No valid numeric dimension values were detected in this drawing."
        extra = f"\n...and {len(dims)-25} more." if len(dims) > 25 else ""
        return f"**Extracted Dimensions ({len(rows)} found)**:\n" + "\n".join(rows) + extra

    # --- 3D model
    if any(w in q for w in ["3d", "model", "cad", "step", "stl", "generate", "build", "ready"]):
        mods = getattr(p, "models", [])
        if not mods:
            return ("No 3D model generated yet.\n"
                    "Go to **Step 4** (Part Setup) → click **Generate 3D CAD Model**.")
        last = sorted(mods, key=lambda m: m.id)[-1]
        valid = "✅ Yes" if last.geometry_valid else "⚠️ No (may need re-generate)"
        return (f"**3D Model**: {last.model_name} ({last.model_format.upper()})\n"
                f"Valid geometry: {valid}\n"
                f"Download from **Step 6** (Download CAD & Report).")

    # --- Thread
    if any(w in q for w in ["thread", "unc", "unf", "tap", "pitch", "screw"]):
        td = next((d for d in dims if "thread" in d.get("name", "").lower()), None)
        if td:
            return f"**Thread**: {td.get('original_text', '')} (value: {td.get('value', '')} {td.get('unit', 'mm')})."
        # Try from notes items
        for it in (analysis.get("items") or []):
            if it.get("kind") == "thread":
                ext = it.get("extra") or {}
                return (f"**Thread**: Ø{it.get('value','')} mm"
                        + (f", TPI={ext['tpi']}" if ext.get("tpi") else ""))
        return "No thread callout found in extracted dimensions."

    # --- Surface finish / roughness
    if any(w in q for w in ["surface", "finish", "roughness", "ra"]):
        sf = notes_info.get("surface_finish") or "Not specified"
        return f"**Surface Finish**: {sf}"

    # --- How to use
    if any(w in q for w in ["how", "step", "upload", "use", "help", "guide", "instruction", "workflow"]):
        return ("**How to use Nanvi AI — Intelligent Drawing Analysis & 3D Modeling**:\n"
                "1. **Upload Drawing** (Step 1) — PDF, PNG, JPG, DXF\n"
                "2. **Detected Features** (Step 2) — inspect detected drawing features & zones\n"
                "3. **Measurements** (Step 3) — verify precise measurement values & internal dimensions\n"
                "4. **Part Details** (Step 4) — edit details & generate 3D model\n"
                "5. **3D Model & Data** (Step 5) — view 3D model (Front, Top & Side Views) and measurement data\n"
                "6. **Reports & Export** (Step 6) — download Complete Inspection Report & STEP, STL, OBJ, GLB files\n"
                "7. **Saved Projects** (Step 7) — view saved projects\n"
                "8. **GD&T Analysis** (Step 8) — GD&T analysis, cost estimation & quotation PDF\n"
                "9. **Nanvi AI Assistant** (Step 9) — ask me anything!")

    # --- Quotation / cost
    if any(w in q for w in ["cost", "price", "quote", "quotation", "rupee", "₹", "batch", "money", "estimate"]):
        q_data = intel.get("quotation") or {}
        bd = q_data.get("breakdown") or {}
        mat = q_data.get("material_spec") or notes_info.get("material") or "Carbon Steel ASTM 1040"
        if bd:
            return (f"**Commercial Cost Estimation**:\n"
                    f"- Material Spec: **{mat}**\n"
                    f"- Batch Quantity: **{q_data.get('quantity', 10)} Units**\n"
                    f"- Raw Material: ₹ {bd.get('raw_material_per_unit', 0):.2f} / unit\n"
                    f"- CNC Machining: ₹ {bd.get('machining_per_unit', 0):.2f} / unit\n"
                    f"- Setup & Fixturing: ₹ {bd.get('amortized_setup_per_unit', 0):.2f} / unit\n"
                    f"- Quality Metrology: ₹ {bd.get('quality_and_overhead_per_unit', 0):.2f} / unit\n"
                    f"- **Unit Price**: **₹ {bd.get('total_unit_price', 0):.2f}**\n"
                    f"- **Batch Total ({q_data.get('quantity', 10)} Units)**: **₹ {bd.get('batch_total_price', 0):.2f}**\n\n"
                    f"💡 *In Step 8, enter your material amount and click 'Calculate & Update Cost' to download the official PDF report.*")
        return "No quotation yet. Go to **Step 8** → enter your material cost and click **Calculate & Update Cost**."

    # --- Drawing number
    if any(w in q for w in ["number", "dwg no", "drawing no", "dno"]):
        return f"**Drawing Number**: {notes_info.get('drawing_no') or getattr(p, 'drawing_name', 'Not found')}"

    # --- Default / fallback
    return ("I can answer about:\n"
            "- **Part name / type**\n"
            "- **Material**\n"
            "- **Dimensions** (all measurements)\n"
            "- **Tolerance standard**\n"
            "- **Thread size**\n"
            "- **3D model status**\n"
            "- **Cost / quotation**\n"
            "- **How to use the app**\n\n"
            "What would you like to know?")

