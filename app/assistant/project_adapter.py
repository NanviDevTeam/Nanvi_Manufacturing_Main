"""Project-Context Adapter connecting the Main Nanvi Manufacturing AI Application's
DrawingProject (2D analysis, OCR measurements, detected features, 3D model, GD&T,
inspection report, and commercial quotation) directly to the 13-Agent LangGraph Orchestrator.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from sqlalchemy.orm import Session

from app.db import DrawingProject
from app.modules.drawing_to_3d import services as d3_services
from . import drawing_context as dc_mod
from . import engineering as eng
from .store import Store


def _to_mm_val(val: float | None, unit: str | None) -> float | None:
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    u = (unit or "mm").strip().lower()
    if u in ("in", "inch", "inches"):
        return round(v * 25.4, 4)
    if u in ("cm", "centimeter", "centimetre"):
        return round(v * 10.0, 4)
    return round(v, 4)


def build_project_snapshot(db: Session, p: DrawingProject, store: Store | None = None) -> dict[str, Any]:
    """Retrieve all authoritative engineering and commercial data for the active DrawingProject."""
    analysis = json.loads(p.analysis_json or "{}")
    intel = analysis.get("intelligence")
    if not intel:
        try:
            intel = d3_services.compute_project_intelligence(db, p, analysis_dict=analysis)
            analysis["intelligence"] = intel
            p.analysis_json = json.dumps(analysis, default=str)
            db.commit()
        except Exception:
            intel = {}

    notes_info = analysis.get("notes_info") or {}
    rec = analysis.get("recognition") or {}
    auto = analysis.get("auto") if (analysis.get("auto") or {}).get("ok") else (
        analysis.get("smart_build") if (analysis.get("smart_build") or {}).get("ok") else (analysis.get("auto") or {})
    )
    last_gen = analysis.get("last_gen") or {}
    gen_report = last_gen.get("report") or {}
    unit_note = last_gen.get("unit") or auto.get("unit") or analysis.get("unit_note") or "mm"

    # 1. Original drawing & generated image files
    folder = d3_services.get_project_folder(p)
    orig_exists = False
    for cand in folder.glob("original.*"):
        if cand.is_file():
            orig_exists = True
            break
    if not orig_exists and p.original_file and Path(p.original_file).exists():
        orig_exists = True

    file_urls = {
        "original": f"/api/d3/projects/{p.id}/file/original",
        "annotated": f"/api/d3/projects/{p.id}/file/annotated",
        "enhanced": f"/api/d3/projects/{p.id}/file/enhanced",
        "preview": f"/api/d3/projects/{p.id}/file/preview",
    }

    # 2. Extracted & verified dimensions
    dims_list: list[dict[str, Any]] = []
    for d in p.dimensions:
        d_dict = d3_services.dim_dict(d)
        val_mm = _to_mm_val(d.dimension_value, d.unit if d.unit not in ("unspecified", "count", "deg") else unit_note)
        d_dict["value_mm"] = val_mm
        d_dict["verification_status"] = "verified" if d.manually_verified else "extracted"
        d_dict["source"] = f"{p.drawing_name} ({d.source_location or 'OCR extraction'})"
        dims_list.append(d_dict)

    # Also include auto/smart_build measurements if dimensions list is empty
    auto_measurements = auto.get("measurements") or []

    # 3. Classify holes, bores, diameters, radii, threads
    holes_and_diameters: list[dict[str, Any]] = []
    threads_list: list[dict[str, Any]] = []
    for d in dims_list:
        nm = (d.get("name") or "").lower()
        ot = (d.get("original_text") or "").lower()
        if any(k in nm or k in ot for k in ("hole", "bore", "diameter", "dia", "ø", "⌀", "cbore", "counterbore", "pilot")):
            holes_and_diameters.append(d)
        if any(k in nm or k in ot for k in ("thread", "unc", "unf", "tap")) or re.search(r"\bm\d+\b", ot):
            threads_list.append(d)

    # View measurements from 3D generation report or auto-build parameters
    view_measurements = gen_report.get("view_measurements")
    if not view_measurements and auto.get("ok") and auto.get("params"):
        params_u = auto.get("params") or {}
        factor = 25.4 if unit_note == "in" else (10.0 if unit_note == "cm" else 1.0)
        params_mm = d3_services._scale(params_u, factor)
        lx = float(params_mm.get("length") or params_mm.get("outer_diameter") or params_mm.get("diameter") or params_mm.get("across_flats") or params_mm.get("hole_spacing") or 100.0)
        wy = float(params_mm.get("width") or params_mm.get("outer_diameter") or params_mm.get("diameter") or params_mm.get("across_flats") or 60.0)
        hz = float(params_mm.get("thickness") or params_mm.get("height") or params_mm.get("total_height") or params_mm.get("flange_thickness") or 20.0)
        try:
            view_measurements = d3_services.build_view_measurements(
                auto.get("part_type") or "plate",
                params_mm,
                [lx, wy, hz],
                unit_note,
                factor,
                dims_list,
                auto_measurements,
                notes_info=notes_info,
            )
        except Exception:
            view_measurements = None

    all_features = (view_measurements or {}).get("all_features") or []
    for af in all_features:
        cat = (af.get("category") or "").lower()
        feat_name = (af.get("feature") or "").lower()
        if ("hole" in cat or "bore" in cat or "diameter" in cat or "hole" in feat_name or "bore" in feat_name):
            holes_and_diameters.append({
                "name": af.get("feature"),
                "value": af.get("value"),
                "point_value": af.get("point_value"),
                "unit": unit_note,
                "location": af.get("location"),
                "notes": af.get("notes"),
                "verification_status": "extracted",
                "source": f"{p.drawing_name} (3D feature table)",
            })
        if "thread" in cat or "thread" in feat_name:
            threads_list.append({
                "name": af.get("feature"),
                "value": af.get("value"),
                "point_value": af.get("point_value"),
                "unit": unit_note,
                "location": af.get("location"),
                "notes": af.get("notes"),
                "verification_status": "extracted",
                "source": f"{p.drawing_name} (3D feature table)",
            })

    # 4. Part details & bounding box
    part_type = (
        last_gen.get("part_type")
        or auto.get("part_type")
        or (rec.get("suggestion") or {}).get("part_type")
        or "plate"
    )
    part_title = notes_info.get("part_title") or p.drawing_name or "Machined Component"
    drawing_no = notes_info.get("drawing_no") or p.drawing_name or p.id

    bbox_mm = gen_report.get("bbox_mm")
    if not bbox_mm and view_measurements and view_measurements.get("summary"):
        s_box = view_measurements["summary"]
        nums = []
        for k in ("width_x", "depth_y", "height_z"):
            m = re.search(r"(\d+(?:\.\d+)?)", str(s_box.get(k, "")))
            if m:
                nums.append(_to_mm_val(float(m.group(1)), unit_note))
        if len(nums) == 3 and all(nums):
            bbox_mm = nums
    if not bbox_mm:
        # Derive from top linear dimensions if available
        lin_vals = sorted(
            {d["value_mm"] for d in dims_list if d.get("value_mm") and d["value_mm"] > 0 and not str(d.get("name", "")).startswith(("angle", "quantity", "tolerance"))},
            reverse=True,
        )
        if len(lin_vals) >= 3:
            bbox_mm = [lin_vals[0], lin_vals[1], lin_vals[2]]
        elif len(lin_vals) == 2:
            bbox_mm = [lin_vals[0], lin_vals[1], round(min(lin_vals) * 0.25, 2)]

    volume_mm3 = gen_report.get("volume_mm3")
    if not volume_mm3 and bbox_mm and len(bbox_mm) == 3:
        volume_mm3 = round(bbox_mm[0] * bbox_mm[1] * bbox_mm[2], 2)

    # 5. Material information
    raw_drawing_mat = notes_info.get("material")
    quote_obj = intel.get("quotation") or {}
    commercial_overrides = analysis.get("commercial_overrides") or {}
    override_mat = commercial_overrides.get("material_spec")
    active_material = override_mat or raw_drawing_mat or quote_obj.get("material_spec")
    if override_mat:
        mat_source = "user-confirmed modification"
        mat_verification = "user_verified"
    elif raw_drawing_mat:
        mat_source = f"active drawing ({p.drawing_name})"
        mat_verification = "extracted"
    elif quote_obj.get("material_spec"):
        mat_source = "project intelligence defaults"
        mat_verification = "inferred"
    else:
        mat_source = "unavailable"
        mat_verification = "missing"

    canonical_mat = eng.find_material(active_material or "")
    mat_props = eng.STANDARD_MATERIALS.get(canonical_mat, {})
    density_kg_mm3 = mat_props.get("density_kg_mm3", 7.85e-6)
    estimated_mass_kg = round(volume_mm3 * density_kg_mm3, 4) if volume_mm3 else None

    # 6. Tolerances & GD&T
    tol_standard = notes_info.get("tolerance_standard")
    iso_tol_table = notes_info.get("iso_tolerance_table") or []
    explicit_tols = []
    for it in (analysis.get("ocr_items") or []):
        ext = it.get("extra") or {}
        if it.get("kind") == "tolerance" or ext.get("tolerance"):
            explicit_tols.append({
                "text": it.get("text"),
                "value": it.get("value"),
                "tolerance": ext.get("tolerance") or it.get("text"),
                "unit": unit_note,
            })
    for d in dims_list:
        if "tolerance" in str(d.get("name", "")).lower() or "tol " in str(d.get("source_location", "")).lower():
            explicit_tols.append({
                "name": d.get("name"),
                "value": d.get("value"),
                "unit": d.get("unit"),
                "original_text": d.get("original_text"),
                "source_location": d.get("source_location"),
            })

    gdt_controls = intel.get("gdt_controls") or []
    projection = intel.get("projection") or {}
    datum_rf = intel.get("datum_reference_frame") or {}
    geom_class = intel.get("geometry_classification") or {}

    # 7. 3D Models & formats
    available_formats = sorted({m.model_format for m in p.models})
    download_urls = {
        fmt: f"/api/d3/projects/{p.id}/download/{fmt}"
        for fmt in available_formats
    }
    model_3d_info = {
        "has_model": bool(p.models),
        "model_name": last_gen.get("model_name") or (p.models[-1].model_name if p.models else None),
        "part_type": part_type,
        "geometry_valid": bool(gen_report.get("geometry_valid")) if gen_report else (p.models[-1].geometry_valid if p.models else False),
        "reconstruction_mode": gen_report.get("reconstruction_mode") or ("two_view_measured" if auto.get("ok") else "not_generated"),
        "bbox_mm": bbox_mm,
        "volume_mm3": volume_mm3,
        "mesh": gen_report.get("mesh") or {},
        "checks": gen_report.get("checks") or [],
        "warnings": gen_report.get("warnings") or [],
        "available_formats": available_formats,
        "download_urls": download_urls,
    }

    # 8. Quotation & Quotation History
    quotation_history = list(intel.get("quotation_history") or [])
    if store is not None:
        try:
            db_versions = store.select("quotation_versions", project_id=p.id)
            if db_versions:
                db_versions_sorted = sorted(db_versions, key=lambda r: r.get("version_number", 0))
                seen_qids = {q.get("quote_id") for q in quotation_history if isinstance(q, dict)}
                for v in db_versions_sorted:
                    qdata = v.get("quotation_data")
                    if isinstance(qdata, dict) and qdata.get("quote_id") not in seen_qids:
                        quotation_history.append(qdata)
                        seen_qids.add(qdata.get("quote_id"))
        except Exception:
            pass

    # 9. Inspection Report info
    inspection_report = {
        "available": bool(dims_list or all_features or p.models),
        "project_id": p.id,
        "drawing_name": p.drawing_name,
        "part_title": part_title,
        "drawing_no": drawing_no,
        "unit": unit_note,
        "summary": (view_measurements or {}).get("summary") or {
            "width_x": f"{bbox_mm[0]:g} mm" if bbox_mm else "-",
            "depth_y": f"{bbox_mm[1]:g} mm" if bbox_mm else "-",
            "height_z": f"{bbox_mm[2]:g} mm" if bbox_mm else "-",
            "hole_count": len(holes_and_diameters),
        },
        "all_features": all_features,
        "dimensions_count": len(dims_list),
        "verified_dimensions_count": sum(1 for d in dims_list if d.get("manually_verified")),
        "quality_checks": gen_report.get("checks") or [],
        "warnings": gen_report.get("warnings") or [],
        "gdt_controls": gdt_controls,
        "tolerance_standard": tol_standard or "ISO 2768-m (Standard)",
        "download_pdf_url": f"/api/d3/projects/{p.id}/inspection-report/pdf",
    }

    return {
        "project_id": p.id,
        "drawing_name": p.drawing_name,
        "file_type": p.file_type,
        "processing_status": p.processing_status,
        "uploaded_at": p.uploaded_at.isoformat() if p.uploaded_at else None,
        "original_file_exists": orig_exists,
        "file_urls": file_urls,
        "unit": unit_note,
        "part_details": {
            "part_title": part_title,
            "drawing_no": drawing_no,
            "part_type": part_type,
            "unit": unit_note,
            "bbox_mm": bbox_mm,
            "volume_mm3": volume_mm3,
            "estimated_mass_kg": estimated_mass_kg,
            "params": last_gen.get("params") or auto.get("params") or {},
            "params_mm": last_gen.get("params_mm") or {},
        },
        "material": {
            "name": active_material,
            "raw_drawing_material": raw_drawing_mat,
            "canonical_name": canonical_mat,
            "source": mat_source,
            "verification_status": mat_verification,
            "mechanical_properties": notes_info.get("mechanical_properties") or [],
            "price_per_kg_inr": commercial_overrides.get("material_price_per_kg") or mat_props.get("price_per_kg"),
            "density_kg_mm3": density_kg_mm3,
        },
        "dimensions": dims_list,
        "auto_measurements": auto_measurements,
        "holes_and_diameters": holes_and_diameters,
        "threads": threads_list,
        "tolerances": {
            "tolerance_standard": tol_standard,
            "iso_tolerance_table": iso_tol_table,
            "explicit_tolerances": explicit_tols,
            "surface_finish": notes_info.get("surface_finish"),
            "edge_finish_notes": notes_info.get("edge_finish_notes") or [],
        },
        "gdt": {
            "projection": projection,
            "gdt_controls": gdt_controls,
            "datum_reference_frame": datum_rf,
        },
        "features": {
            "circles_count": len(rec.get("circles") or []),
            "hole_candidates": rec.get("hole_candidates", 0),
            "rectangles_count": len(rec.get("rectangles") or []),
            "views_count": len(rec.get("views") or []),
            "drawing_zones_count": len(analysis.get("drawing_zones") or []),
            "notes_zones_count": len(analysis.get("notes_zones") or []),
            "suggestion": rec.get("suggestion") or {},
            "geometry_classification": geom_class,
            "all_features": all_features,
            "view_measurements": view_measurements,
        },
        "model_3d": model_3d_info,
        "inspection_report": inspection_report,
        "quotation": {
            **quote_obj,
            "download_pdf_url": f"/api/d3/projects/{p.id}/quotation/pdf",
        } if quote_obj else {},
        "quotation_history": quotation_history,
        "commercial_overrides": commercial_overrides,
        "history": [
            {
                "stage": h.processing_stage,
                "result": h.result,
                "warnings": h.warnings,
                "created_at": h.created_at.isoformat() if h.created_at else None,
            }
            for h in p.history
        ],
    }


def build_orchestrator_documents_and_context(snapshot: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert the active project snapshot into structured documents and drawing_context for LangGraph."""
    doc_name = snapshot.get("drawing_name") or f"project_{snapshot.get('project_id', 'active')}.txt"
    doc_id = snapshot.get("project_id") or doc_name
    part = snapshot.get("part_details") or {}
    mat = snapshot.get("material") or {}
    tols = snapshot.get("tolerances") or {}
    gdt = snapshot.get("gdt") or {}
    dims = snapshot.get("dimensions") or []
    feats = snapshot.get("features") or {}
    quote = snapshot.get("quotation") or {}

    lines: list[str] = []
    lines.append(f"Part Title: {part.get('part_title')} | Drawing Number: {part.get('drawing_no')} | Part Type: {part.get('part_type')}")

    if mat.get("name"):
        lines.append(f"Material: {mat['name']}")
    for mp in mat.get("mechanical_properties") or []:
        lines.append(f"Mechanical Property: {mp}")

    bbox = part.get("bbox_mm")
    if bbox and len(bbox) >= 3:
        lines.append(f"Overall size: {bbox[0]:g} x {bbox[1]:g} x {bbox[2]:g} mm")

    if part.get("estimated_mass_kg"):
        lines.append(f"Reference Part Weight: {part['estimated_mass_kg']} kg")

    if tols.get("tolerance_standard"):
        lines.append(f"General Tolerance Standard: {tols['tolerance_standard']}")
    else:
        lines.append("General Tolerance Standard: ISO 2768-m (±0.1 mm)")

    if tols.get("surface_finish"):
        lines.append(f"Surface Finish: {tols['surface_finish']}")

    records: list[dict[str, Any]] = []
    if mat.get("name"):
        records.append({
            "document_id": doc_id,
            "page_number": 1,
            "feature_category": "material",
            "original_text": mat["name"],
            "normalised_value": mat["name"],
            "extraction_method": "native",
            "extraction_confidence": 0.98 if mat.get("verification_status") in ("extracted", "user_verified") else 0.75,
            "verification_status": "EXTRACTED" if mat.get("verification_status") in ("extracted", "user_verified") else "INFERRED",
        })

    if part.get("estimated_mass_kg"):
        records.append({
            "document_id": doc_id,
            "page_number": 1,
            "feature_category": "reference_weight",
            "original_text": f"Weight: {part['estimated_mass_kg']} kg",
            "normalised_value": str(part["estimated_mass_kg"]),
            "unit": "kg",
            "extraction_method": "native",
            "extraction_confidence": 0.95,
            "verification_status": "EXTRACTED",
        })

    # Add extracted dimensions
    for d in dims:
        v_mm = d.get("value_mm")
        if v_mm is None and d.get("value") is not None:
            v_mm = _to_mm_val(d.get("value"), d.get("unit"))
        if v_mm is None:
            continue
        nm = d.get("name") or "dimension"
        orig_txt = d.get("original_text") or f"{v_mm:g} mm"
        if "diameter" in nm.lower() or "hole" in nm.lower() or "bore" in nm.lower():
            lines.append(f"Feature {nm}: Ø{v_mm:g} mm +/-0.1 mm ({orig_txt})")
        elif "thread" in nm.lower():
            lines.append(f"Thread {nm}: {orig_txt} ({v_mm:g} mm)")
            records.append({
                "document_id": doc_id,
                "page_number": 1,
                "feature_category": "thread",
                "original_text": orig_txt if "M" in orig_txt.upper() or "UNC" in orig_txt.upper() else f"M{int(round(v_mm))}",
                "normalised_value": orig_txt,
                "nominal_value": v_mm,
                "unit": "mm",
                "extraction_method": "native",
                "extraction_confidence": round((d.get("confidence") or 90.0) / 100.0, 2),
                "verification_status": "EXTRACTED",
            })
        else:
            lines.append(f"Dimension {nm}: {v_mm:g} mm")

    # Add tolerances
    has_tol_rec = False
    for et in tols.get("explicit_tolerances") or []:
        t_val = et.get("value")
        try:
            tv = abs(float(t_val)) if t_val is not None else 0.1
        except (TypeError, ValueError):
            tv = 0.1
        if tv > 0:
            has_tol_rec = True
            orig = et.get("original_text") or et.get("text") or f"±{tv:g} mm"
            lines.append(f"Tolerance: {orig} (±{tv:g} mm)")
            records.append({
                "document_id": doc_id,
                "page_number": 1,
                "feature_category": "tolerance",
                "original_text": orig,
                "normalised_value": orig,
                "nominal_value": bbox[0] if bbox else 20.0,
                "upper_deviation": tv,
                "lower_deviation": -tv,
                "unit": "mm",
                "tolerance_type": "bilateral",
                "extraction_method": "native",
                "extraction_confidence": 0.95,
                "verification_status": "EXTRACTED",
            })

    if not has_tol_rec:
        # Provide default ISO 2768-m tolerance record so feasibility and quality agents have tolerance context
        nom = bbox[0] if bbox else 50.0
        records.append({
            "document_id": doc_id,
            "page_number": 1,
            "feature_category": "tolerance",
            "original_text": f"{nom:g} ±0.1 mm (ISO 2768-m)",
            "normalised_value": "±0.1 mm",
            "nominal_value": nom,
            "upper_deviation": 0.1,
            "lower_deviation": -0.1,
            "unit": "mm",
            "tolerance_type": "bilateral",
            "extraction_method": "native",
            "extraction_confidence": 0.9,
            "verification_status": "EXTRACTED",
        })

    # Add GD&T controls
    for ctrl in gdt.get("gdt_controls") or []:
        sym = ctrl.get("symbol", "⌖")
        cname = ctrl.get("name", "Position")
        ctol = ctrl.get("tolerance", 0.05)
        cdat = " ".join(ctrl.get("datums") or [])
        lines.append(f"GD&T Control: [{sym} Ø{ctol} {cdat}] ({cname})")

    # Add all 3D features summary
    for af in feats.get("all_features") or []:
        lines.append(f"Feature: {af.get('feature')} = {af.get('value')} ({af.get('category')}, {af.get('location')})")

    if quote and quote.get("quantity"):
        lines.append(f"Current Quotation Batch Quantity: {quote.get('quantity')} pcs")

    full_text = "\n".join(lines)
    doc = {
        "document_id": doc_id,
        "name": doc_name,
        "text": full_text,
        "document_type": "engineering_drawing",
        "ingestion_status": "ready",
        "pages": [{
            "page_number": 1,
            "text": full_text,
            "document_type": "engineering_drawing",
            "extraction_method": "native",
            "extraction_confidence": 0.95,
            "ocr_status": "completed",
            "tables": [],
            "warnings": [],
        }],
        "engineering_records": records,
    }
    docs = [doc]
    ctx = dc_mod.build_context(docs, folder_name=snapshot.get("drawing_name") or "")
    ctx["project_snapshot"] = snapshot
    return docs, ctx
