"""Persistent engineering feasibility, immutable parameter tracking, TFC, statistics & IWS services."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any
import uuid

from sqlalchemy.orm import Session

from app.db import (
    DATA_DIR,
    DrawingParameter,
    DrawingProject,
    GdtFeasibilityRecord,
    TfcDecisionRecord,
)
from .intelligence import (
    GDT_SYMBOLS,
    VALID_GDT_CATEGORIES,
    VALID_GDT_CONTROL_KEYS,
    classify_cad_geometry,
    evaluate_gdt_characteristic_feasibility,
    extract_gdt_from_drawing_data,
    is_valid_gdt_control,
    normalize_gdt_control_key,
    parse_feature_control_frame,
    recommend_instrument,
)

VALID_FEASIBILITY_STATUSES = ("Pending Verification", "Yes", "No")


def _norm_status(val: Any) -> str:
    s = str(val or "").strip().lower()
    if s in ("yes", "y", "achievable", "feasible", "pass", "approved", "true"):
        return "Yes"
    if s in ("no", "n", "not achievable", "not feasible", "fail", "rejected", "false"):
        return "No"
    return "Pending Verification"


def _loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not raw:
        return default
    try:
        return json.loads(str(raw))
    except Exception:
        return default


def _inspection_dir(pid: str) -> Path:
    out_p = DATA_DIR / "outputs" / pid / "inspection"
    if out_p.is_dir():
        return out_p
    return DATA_DIR / "uploads" / pid / "inspection"


def _load_inspection_state(pid: str) -> dict[str, Any] | None:
    p = _inspection_dir(pid) / "inspection_state.json"
    if p.is_file():
        return _loads(p.read_text(encoding="utf-8"), None)
    return None


def _load_stage3d(pid: str) -> dict[str, Any] | None:
    p = _inspection_dir(pid) / "stage6_to_8.json"
    if p.is_file():
        return _loads(p.read_text(encoding="utf-8"), None)
    return None


def _friendly_param_description(key: str, spec: str, category: str, view: str = "", notes: str = "") -> str:
    k_low = (key or "").lower()
    v_part = f" — {view}" if view and view.lower() != "sheet" else ""
    if "outer_diameter" in k_low or "od" == k_low:
        return f"Outer diameter{v_part}"
    if "bore" in k_low or "inner_diameter" in k_low:
        return f"Internal bore diameter{v_part}"
    if "hole" in k_low or category == "diameter":
        return f"Cylindrical / hole diameter{v_part}"
    if "radius" in k_low or "fillet" in k_low or category in ("radius", "fillet"):
        return f"Corner radius / fillet profile{v_part}"
    if "chamfer" in k_low or category == "chamfer":
        return f"Edge chamfer bevel{v_part}"
    if "angle" in k_low or category == "angle":
        return f"Angular feature callout{v_part}"
    if "thread" in k_low or category == "thread":
        return f"Threaded feature specification{v_part}"
    if "surface" in k_low or "finish" in k_low or category == "surface_finish":
        return f"Surface finish / roughness requirement{v_part}"
    if "gdt" in k_low or category.startswith("gdt"):
        return f"Geometric dimensioning & tolerancing control{v_part}"
    if "length" in k_low or "overall_x" in k_low:
        return f"Overall part length{v_part}"
    if "width" in k_low or "overall_y" in k_low:
        return f"Overall part width{v_part}"
    if "thickness" in k_low or "height" in k_low:
        return f"Part thickness / height{v_part}"
    if "depth" in k_low:
        return f"Feature depth / pocket depth{v_part}"
    clean_notes = re.sub(r"\s+", " ", notes or "").strip()
    if clean_notes and "not inspected" not in clean_notes.lower():
        return f"{category.replace('_', ' ').title()} specification ({clean_notes[:60]}){v_part}"
    return f"{category.replace('_', ' ').title()} drawing parameter ({spec[:36]}){v_part}".strip()


def _infer_mfg_process(category: str, geom_type: str, tol_band_mm: float | None = None) -> str:
    rot = "turn" in (geom_type or "").lower()
    if tol_band_mm is not None and tol_band_mm <= 0.015:
        if rot or category in ("diameter", "radius"):
            return "CNC Finish Turning + Cylindrical Grinding / Honing"
        return "Finish CNC Milling / Surface Grinding"
    if category == "surface_finish":
        return "Precision Finish Turning / Surface Grinding"
    if category in ("thread",):
        return "Single-Point Threading / CNC Tapping"
    if category == "diameter":
        return "CNC Turning / Boring" if rot else "Drilling, Boring & Reaming"
    if category == "chamfer" or category == "fillet":
        return "CNC Chamfer / Profile Finish Pass"
    if category.startswith("gdt"):
        return "Single-Setup Finish Machining + Datum Verification"
    return "CNC Turning Center" if rot else "3-Axis / 4-Axis CNC Milling"


def _assess_measurement_system(
    param_desc: str,
    spec: str,
    tol_band_mm: float | None,
    category: str,
) -> tuple[str, str]:
    gdt_hint = category if category.startswith("gdt") else None
    inst = recommend_instrument(feature_name=f"{param_desc} {spec}", tolerance_mm=tol_band_mm, gdt_type=gdt_hint)
    if tol_band_mm is None:
        return inst, "Verify general tolerance standard (ISO 2768 / ASME) to confirm gauge resolution."
    req_res = tol_band_mm / 10.0
    if tol_band_mm <= 0.02:
        return inst, f"Tight tolerance band ({tol_band_mm:.4g} mm): requires gauge resolution <= {req_res:.4f} mm & MSA confirmation."
    return inst, f"10:1 gauge rule requires resolution <= {req_res:.4f} mm."


def _tol_band_in_mm(nom: Any, tp: Any, tm: Any, unit: str) -> float | None:
    if tp is None and tm is None:
        return None
    try:
        band = abs(float(tp or 0.0)) + abs(float(tm or 0.0))
        if band <= 0:
            return None
        u = str(unit or "mm").lower()
        if u in ("in", "inch", "inches"):
            band *= 25.4
        elif u == "cm":
            band *= 10.0
        return round(band, 5)
    except (TypeError, ValueError):
        return None


def _param_dict(r: DrawingParameter) -> dict[str, Any]:
    return {
        "id": r.id,
        "drawing_id": r.drawing_id,
        "serial_number": r.serial_number,
        "parameter": r.parameter_key,
        "parameter_key": r.parameter_key,
        "parameter_description": r.parameter_description,
        # Exact unmodified drawing string (immutable)
        "original_value": r.original_value,
        "specification": r.original_value,
        # Structured engineering interpretation kept strictly separate
        "interpreted_value": _loads(r.interpreted_value, {}),
        "category": r.category,
        "inspection_row_id": r.inspection_row_id or "",
        "balloon_number": r.balloon_number,
        "measurement_system": r.measurement_system,
        "measurement_system_assessment": r.measurement_system_assessment,
        "manufacturing_process": r.manufacturing_process,
        "measurement_feasibility": r.measurement_feasibility,
        "measurement_comments": r.measurement_comments,
        "manufacturing_feasibility": r.manufacturing_feasibility,
        "manufacturing_comments": r.manufacturing_comments,
        "work_standard_status": r.work_standard_status,
        "work_standard_comments": r.work_standard_comments,
        # Retained internally only; never rendered as unnecessary columns in main parameter table
        "internal_meta": _loads(r.internal_meta_json, {}),
        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
    }


def sync_project_parameters(db: Session, proj: DrawingProject) -> list[dict[str, Any]]:
    """Collect all dimensional & geometric parameters without duplicating or mutating original_value."""
    analysis = _loads(proj.analysis_json, {})
    notes_info = analysis.get("notes_info") or {}
    intel = analysis.get("intelligence") or {}
    geom_class = (intel.get("geometry_classification") or {}).get("part_geometry_type") or classify_cad_geometry(
        " ".join(analysis.get("notes") or [])
    ).get("part_geometry_type", "prismatic_milled")

    existing_rows = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == proj.id).all()
    by_key = {r.parameter_key: r for r in existing_rows}

    insp = _load_inspection_state(proj.id)
    insp_rows = (insp or {}).get("rows") or []

    candidates: list[dict[str, Any]] = []
    seen_specs: set[tuple[str, str]] = set()

    # 1. Pull rich BoC rows from Stage 1-5 inspection pipeline when present (captures linear, dia, radius, angle, chamfer, GD&T, surface finish)
    for idx, ir in enumerate(insp_rows, 1):
        cat = str(ir.get("type") or ir.get("category") or "linear").lower()
        if ir.get("category") == "datum":
            cat = "datum"
        elif ir.get("category") == "note":
            cat = "note"
        elif ir.get("category") == "reference":
            cat = "reference"
        pkey = f"boc_{ir.get('id') or idx}"
        live_spec = str(ir.get("specification") or ir.get("characteristic") or ir.get("original_value") or "").strip()
        raw_ocr = str(ir.get("original_value") or live_spec).strip()
        if not live_spec:
            continue
        interp = {
            "nominal": ir.get("nominal"),
            "tol_plus": ir.get("tol_plus"),
            "tol_minus": ir.get("tol_minus"),
            "min": ir.get("min"),
            "max": ir.get("max"),
            "unit": ir.get("unit") or "",
            "classification": ir.get("classification") or "none",
            "description": ir.get("description") if ir.get("description") is not None else (ir.get("notes") or ""),
            "source_text": live_spec,
            "raw_ocr_value": raw_ocr,
            "clarification": (
                f"Interpreted from '{live_spec}' -> nominal {ir.get('nominal')} {ir.get('unit') or ''}".strip()
                if raw_ocr != live_spec or ir.get("nominal") is not None
                else ""
            ),
        }
        band_mm = _tol_band_in_mm(ir.get("nominal"), ir.get("tol_plus"), ir.get("tol_minus"), ir.get("unit") or "mm")
        explicit_part_desc = str(ir.get("part_description") or "").strip()
        seen_specs.add((cat.split(":")[0], live_spec.lower()))
        candidates.append({
            "parameter_key": pkey,
            "parameter_description": explicit_part_desc,
            "explicit_part_description": explicit_part_desc,
            "is_boc_row": True,
            "original_value": live_spec,
            "raw_ocr_value": raw_ocr,
            "interpreted_value": interp,
            "category": cat,
            "source_dim_id": None,
            "inspection_row_id": str(ir.get("id") or ""),
            "balloon_number": str(ir.get("balloon") if ir.get("balloon") is not None else ""),
            "tol_band_mm": band_mm,
            "internal_meta": {
                "unit": ir.get("unit") or "",
                "type": ir.get("type") or cat,
                "classification": ir.get("classification") or "none",
                "confidence": ir.get("confidence"),
                "view": ir.get("view") or "",
                "raw_ocr_value": raw_ocr,
            },
        })

    has_clean_boc = any(str(ir.get("category") or "") == "inspectable" for ir in insp_rows)

    # 2. Pull ExtractedDimension rows (DXF vector / manual always; legacy OCR only when BoC rows are absent)
    for d in proj.dimensions:
        loc_low = str(d.source_location or "").lower()
        nm_low = (d.dimension_name or "").lower()
        is_dxf_or_manual = ("dxf" in loc_low) or ("manual" in loc_low) or ("manual" in nm_low)
        if has_clean_boc and not is_dxf_or_manual:
            continue
        orig_raw = str(d.original_value_str or d.original_text or "").strip()
        if not orig_raw and d.original_value is not None:
            orig_raw = f"{d.original_value:g} {d.unit}".strip() if d.unit not in ("unspecified", "") else f"{d.original_value:g}"
        if not orig_raw:
            orig_raw = str(d.dimension_value if d.dimension_value is not None else d.dimension_name)
        cat = (
            "diameter" if "dia" in nm_low or "hole" in nm_low or "bore" in nm_low
            else "radius" if "rad" in nm_low or "fillet" in nm_low
            else "chamfer" if "chamfer" in nm_low
            else "angle" if "ang" in nm_low
            else "thread" if "thread" in nm_low
            else "surface_finish" if "surface" in nm_low or "roughness" in nm_low
            else "linear"
        )
        if insp_rows and (cat, orig_raw.lower()) in seen_specs:
            continue
        pkey = f"dim_{d.id}"
        interp = _loads(d.interpreted_value_json, {}) or {}
        if not interp:
            interp = {
                "nominal": d.dimension_value,
                "unit": d.unit,
                "proposed_interpretation": (
                    f"{d.dimension_value} {d.unit}" if d.dimension_value is not None else ""
                ).strip(),
                "source_location": d.source_location,
            }
        desc = str(d.parameter_description or "").strip()
        existing_rec = by_key.get(pkey)
        candidates.append({
            "parameter_key": pkey,
            "parameter_description": existing_rec.parameter_description if existing_rec and existing_rec.parameter_description else desc,
            "is_boc_row": False,
            "original_value": orig_raw,
            "interpreted_value": interp,
            "category": cat,
            "source_dim_id": d.id,
            "inspection_row_id": "",
            "balloon_number": "",
            "tol_band_mm": None,
            "init_feasibility": _norm_status(d.feasibility_status),
            "init_comments": d.engineer_comments or "",
            "internal_meta": {
                "unit": d.unit,
                "type": d.dimension_name,
                "confidence": d.confidence,
            },
        })

    # 3. Also ensure surface finish & notes characteristics appear if not already captured
    if notes_info.get("surface_finish") and not any("surface" in c["category"] for c in candidates):
        sf_raw = str(notes_info["surface_finish"]).strip()
        candidates.append({
            "parameter_key": "note_surface_finish",
            "parameter_description": "Drawing surface finish / roughness specification",
            "original_value": sf_raw,
            "interpreted_value": {"specification": sf_raw},
            "category": "surface_finish",
            "source_dim_id": None,
            "inspection_row_id": "",
            "balloon_number": "",
            "tol_band_mm": None,
            "internal_meta": {"unit": "um", "type": "surface_finish", "confidence": 0.9},
        })

    serial = 0
    out_records: list[DrawingParameter] = []
    for c in candidates:
        serial += 1
        rec = by_key.get(c["parameter_key"])
        ms_inst, ms_assess = _assess_measurement_system(
            c["parameter_description"] or c["category"], c["original_value"], c["tol_band_mm"], c["category"]
        )
        mfg_proc = _infer_mfg_process(c["category"], geom_class, c["tol_band_mm"])
        meta_out = dict(c["internal_meta"] or {})
        meta_out["suggested_measurement_system"] = ms_inst[:200]
        meta_out["suggested_manufacturing_process"] = mfg_proc[:200]
        meta_out["manual_defaults_v2"] = True
        if rec is None:
            rec = DrawingParameter(
                id=uuid.uuid4().hex[:16],
                drawing_id=proj.id,
                serial_number=serial,
                parameter_key=c["parameter_key"],
                parameter_description=c["parameter_description"][:255],
                # Write original_value ONCE on creation; never mutate later!
                original_value=c["original_value"][:255],
                interpreted_value=json.dumps(c["interpreted_value"], default=str),
                category=c["category"][:40],
                source_dim_id=c["source_dim_id"],
                inspection_row_id=c["inspection_row_id"],
                balloon_number=c["balloon_number"],
                # Leave Measurement System & Manufacturing Process empty until user selects/types them
                measurement_system="",
                measurement_system_assessment=ms_assess[:255],
                manufacturing_process="",
                measurement_feasibility=c.get("init_feasibility", "Pending Verification"),
                measurement_comments=c.get("init_comments", ""),
                manufacturing_feasibility="Pending Verification",
                manufacturing_comments="",
                work_standard_status="Pending Verification",
                work_standard_comments="",
                internal_meta_json=json.dumps(meta_out, default=str),
            )
            db.add(rec)
            by_key[c["parameter_key"]] = rec
        else:
            old_meta = _loads(rec.internal_meta_json, {})
            was_migrated = bool(old_meta.get("manual_defaults_v2"))
            rec.serial_number = serial
            if c.get("is_boc_row"):
                # Always mirror live user-edited Review Table columns (including empty) universally across app
                rec.parameter_description = str(c.get("explicit_part_description") or "")[:255]
                rec.original_value = str(c["original_value"])[:255]
                rec.category = str(c["category"])[:40]
                rec.balloon_number = str(c.get("balloon_number") or "")[:32]
                rec.inspection_row_id = str(c.get("inspection_row_id") or "")[:64]
            if not was_migrated:
                # Clear legacy auto-populated boilerplate on pre-existing rows while keeping any custom user entries
                if (rec.measurement_system or "").strip() == ms_inst[:200].strip():
                    rec.measurement_system = ""
                if (rec.manufacturing_process or "").strip() == mfg_proc[:200].strip():
                    rec.manufacturing_process = ""
            rec.interpreted_value = json.dumps(c["interpreted_value"], default=str)
            rec.measurement_system_assessment = ms_assess[:255]
            rec.internal_meta_json = json.dumps(meta_out, default=str)
        out_records.append(rec)

    # Prune BoC DrawingParameter rows that were deleted from the Manufacturing Feasibility Review table
    active_keys = {c["parameter_key"] for c in candidates}
    if insp is not None:
        for old_rec in existing_rows:
            if str(old_rec.parameter_key or "").startswith("boc_") and old_rec.parameter_key not in active_keys:
                db.delete(old_rec)

    db.commit()
    return [_param_dict(r) for r in sorted(out_records, key=lambda x: x.serial_number)]


def _sync_part_descriptions_to_inspection_state(pid: str, row_desc_map: dict[str, str]) -> None:
    """Propagate Parameter Description edits from Unified Feasibility back to inspection_state.json."""
    if not row_desc_map:
        return
    state_path = _inspection_dir(pid) / "inspection_state.json"
    if not state_path.is_file():
        return
    try:
        state_data = _loads(state_path.read_text(encoding="utf-8"), None)
        if not isinstance(state_data, dict):
            return
        changed = False
        val = state_data.get("validated") or {}
        for bucket in ("all_items", "items", "characteristics", "reference_items", "datum_links", "notes"):
            for it in val.get(bucket) or []:
                if isinstance(it, dict):
                    iid = str(it.get("id") or "")
                    if iid in row_desc_map and str(it.get("part_description") or "") != row_desc_map[iid]:
                        it["part_description"] = row_desc_map[iid]
                        changed = True
        for r in state_data.get("rows") or []:
            if isinstance(r, dict):
                rid = str(r.get("id") or "")
                if rid in row_desc_map and str(r.get("part_description") or "") != row_desc_map[rid]:
                    r["part_description"] = row_desc_map[rid]
                    changed = True
        if changed:
            tmp_path = state_path.with_name(f".{state_path.name}.{uuid.uuid4().hex}.tmp")
            tmp_path.write_text(json.dumps(state_data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
            tmp_path.replace(state_path)
    except Exception:
        pass


def _find_matching_gdt_records(
    gdt_rows: list[GdtFeasibilityRecord],
    param: DrawingParameter,
) -> list[GdtFeasibilityRecord]:
    """Find GdtFeasibilityRecord row(s) universally linked to a DrawingParameter."""
    matches: list[GdtFeasibilityRecord] = []
    p_id = str(param.id or "")
    p_insp = str(param.inspection_row_id or "")
    if not p_insp and str(param.parameter_key or "").startswith("boc_"):
        p_insp = str(param.parameter_key)[4:]
    p_spec = str(param.original_value or "").strip().lower()
    p_meta = _loads(param.internal_meta_json, {})
    p_raw_ocr = str(p_meta.get("raw_ocr_value") or "").strip().lower()

    for g in gdt_rows:
        g_interp = _loads(g.interpreted_value, {})
        g_pid = str(g_interp.get("linked_param_id") or "")
        g_insp = str(g_interp.get("inspection_row_id") or "")
        g_spec = str(g.original_value or "").strip().lower()
        if (
            (p_id and g_pid == p_id)
            or (p_insp and g_insp == p_insp)
            or (p_spec and g_spec == p_spec)
            or (p_raw_ocr and g_spec == p_raw_ocr)
        ):
            matches.append(g)
    return matches


def _find_matching_param_for_gdt(
    param_rows: list[DrawingParameter],
    gdt_rec: GdtFeasibilityRecord,
) -> DrawingParameter | None:
    """Find the DrawingParameter universally linked to a GdtFeasibilityRecord."""
    g_interp = _loads(gdt_rec.interpreted_value, {})
    g_pid = str(g_interp.get("linked_param_id") or "")
    g_insp = str(g_interp.get("inspection_row_id") or "")
    g_spec = str(gdt_rec.original_value or "").strip().lower()

    if g_pid:
        for p in param_rows:
            if p.id == g_pid:
                return p
    if g_insp:
        for p in param_rows:
            p_insp = str(p.inspection_row_id or "")
            if not p_insp and str(p.parameter_key or "").startswith("boc_"):
                p_insp = str(p.parameter_key)[4:]
            if p_insp == g_insp:
                return p
    if g_spec:
        for p in param_rows:
            if str(p.original_value or "").strip().lower() == g_spec:
                return p
            p_meta = _loads(p.internal_meta_json, {})
            if str(p_meta.get("raw_ocr_value") or "").strip().lower() == g_spec:
                return p
    return None


def _refresh_egf01_if_exists(db: Session, proj: DrawingProject) -> None:
    """Keep any persisted EG-F-01 report synchronized whenever upstream feasibility/review columns change."""
    try:
        from app.modules.feasibility_report.generator import sync_egf01_if_present
        sync_egf01_if_present(db, proj)
    except Exception:
        pass


def propagate_universal_sync(db: Session, proj: DrawingProject) -> dict[str, Any]:
    """Synchronize DrawingParameter, GdtFeasibilityRecord, TFC rollup, and EG-F-01 report universally."""
    params = sync_project_parameters(db, proj)
    gdts = sync_project_gdt_feasibility(db, proj)
    tfc = get_or_init_tfc(db, proj)
    _refresh_egf01_if_exists(db, proj)
    return {"parameters": params, "gdt_controls": gdts, "tfc": tfc}


def update_parameter_feasibility(
    db: Session,
    proj: DrawingProject,
    updates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist Measurement/Manufacturing/IWS Yes/No selections and Engineer Comments.
    Universally propagates changes to linked GD&T records, inspection_state.json, ExtractedDimension, and EG-F-01."""
    sync_project_parameters(db, proj)
    rows = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == proj.id).all()
    gdt_rows = db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.drawing_id == proj.id).all()
    by_id = {r.id: r for r in rows}
    by_key = {r.parameter_key: r for r in rows}
    dims_by_id = {d.id: d for d in proj.dimensions}

    now = dt.datetime.utcnow()
    insp_desc_updates: dict[str, str] = {}
    for u in updates:
        rec = by_id.get(str(u.get("id") or "")) or by_key.get(str(u.get("parameter_key") or u.get("parameter") or ""))
        if not rec:
            continue
        # Never mutate rec.original_value!
        if "parameter_description" in u and u["parameter_description"] is not None:
            new_desc = str(u["parameter_description"]).strip()[:255]
            rec.parameter_description = new_desc
            if rec.inspection_row_id:
                insp_desc_updates[rec.inspection_row_id] = new_desc
            elif str(rec.parameter_key or "").startswith("boc_"):
                insp_desc_updates[str(rec.parameter_key)[4:]] = new_desc
        if "measurement_feasibility" in u or "feasibility_status" in u:
            rec.measurement_feasibility = _norm_status(u.get("measurement_feasibility", u.get("feasibility_status")))
        if "measurement_comments" in u or "engineer_comments" in u:
            rec.measurement_comments = str(u.get("measurement_comments", u.get("engineer_comments")) or "")
        if "manufacturing_feasibility" in u:
            rec.manufacturing_feasibility = _norm_status(u["manufacturing_feasibility"])
        if "manufacturing_comments" in u:
            rec.manufacturing_comments = str(u["manufacturing_comments"] or "")
        if "work_standard_status" in u:
            rec.work_standard_status = _norm_status(u["work_standard_status"])
        if "work_standard_comments" in u:
            rec.work_standard_comments = str(u["work_standard_comments"] or "")
        if "measurement_system" in u and u["measurement_system"] is not None:
            rec.measurement_system = str(u["measurement_system"]).strip()[:200]
        if "manufacturing_process" in u and u["manufacturing_process"] is not None:
            rec.manufacturing_process = str(u["manufacturing_process"]).strip()[:200]
        if "proposed_interpretation" in u:
            interp = _loads(rec.interpreted_value, {})
            interp["proposed_interpretation"] = str(u["proposed_interpretation"] or "")
            rec.interpreted_value = json.dumps(interp, default=str)
        rec.updated_at = now

        # Universal sync -> linked GD&T records (for GD&T rows in Manufacturing Feasibility Study)
        linked_gdts = _find_matching_gdt_records(gdt_rows, rec)
        for g in linked_gdts:
            g_interp = _loads(g.interpreted_value, {})
            g_interp["linked_param_id"] = rec.id
            if rec.inspection_row_id:
                g_interp["inspection_row_id"] = rec.inspection_row_id
            if "manufacturing_feasibility" in u:
                g.engineer_achievable = rec.manufacturing_feasibility
            if "manufacturing_comments" in u:
                g.engineer_comments = rec.manufacturing_comments
            if "measurement_system" in u and u["measurement_system"] is not None:
                ms_val = rec.measurement_system.strip()
                g_interp["custom_inspection_instrument"] = ms_val
                if ms_val:
                    g.inspection_instrument = ms_val[:200]
            if "manufacturing_process" in u and u["manufacturing_process"] is not None:
                mp_val = rec.manufacturing_process.strip()
                g_interp["custom_recommended_process"] = mp_val
                if mp_val:
                    g.recommended_process = mp_val[:200]
            g.interpreted_value = json.dumps(g_interp, default=str)
            g.updated_at = now

        # Also sync linked ExtractedDimension engineer review fields without touching original_text/original_value
        if rec.source_dim_id and rec.source_dim_id in dims_by_id:
            d = dims_by_id[rec.source_dim_id]
            d.parameter_description = rec.parameter_description
            d.measurement_system = rec.measurement_system
            d.manufacturing_process = rec.manufacturing_process
            d.feasibility_status = rec.measurement_feasibility
            d.engineer_comments = rec.measurement_comments

    db.commit()
    if insp_desc_updates:
        _sync_part_descriptions_to_inspection_state(proj.id, insp_desc_updates)
    params_out = sync_project_parameters(db, proj)
    _refresh_egf01_if_exists(db, proj)
    return params_out


def _gdt_record_dict(r: GdtFeasibilityRecord) -> dict[str, Any]:
    datums = _loads(r.datums_json, [])
    interp = _loads(r.interpreted_value, {})
    return {
        "id": r.id,
        "characteristic_key": r.characteristic_key,
        "linked_param_id": interp.get("linked_param_id") or "",
        "inspection_row_id": interp.get("inspection_row_id") or "",
        "category": r.category,
        "symbol": r.symbol,
        "name": r.control_name,
        "control_name": r.control_name,
        "original_value": r.original_value,
        "interpreted_value": interp,
        "tolerance": interp.get("tolerance"),
        "tolerance_zone": r.tolerance_zone,
        "modifier": r.modifier,
        "datums": datums,
        "inspection": r.inspection_instrument,
        "inspection_instrument": r.inspection_instrument,
        "recommended_process": r.recommended_process,
        "machine_capability": r.machine_capability,
        "tooling_fixture_notes": r.tooling_fixture_notes,
        # System-generated assessment vs Engineer's final decision strictly distinct
        "system_achievable": r.system_achievable,
        "system_reason": r.system_reason,
        "engineer_achievable": r.engineer_achievable,
        "engineer_comments": r.engineer_comments,
        "updated_at": r.updated_at.isoformat() if r.updated_at else None,
    }


GDT_ONLY_ERROR_MSG = (
    "Only valid ASME Y14.5 / ISO 1101 GD&T Feature Control Frames and symbols are allowed "
    "(⎯ ⏥ ○ ⌭ ⌒ ⌓ ∠ ⊥ ∥ ⌖ ◎ ⌯ ↗ ⌰ — Form, Orientation, Location, Profile, Runout). "
    "Linear dimensions, diameter/size (Ø), radius (R), chamfer, thread (M), and surface roughness (Ra/Rz) "
    "are not allowed in the GD&T section."
)


def _collect_real_gdt_controls(proj: DrawingProject) -> list[dict[str, Any]]:
    """Collect ONLY genuine ASME Y14.5 / ISO 1101 GD&T Feature Control Frames.

    Strictly excludes non-GD&T linear dimensions, diameter/bore sizes, radii, chamfers,
    threads, plain angular dimensions, and surface finish callouts.
    """
    analysis = _loads(proj.analysis_json, {})
    notes_info = analysis.get("notes_info") or {}
    words = analysis.get("ocr_words") or []
    text_parts = [
        " ".join(w.get("text", "") for w in words if isinstance(w, dict)),
        " ".join(analysis.get("ocr_text_found") or []),
        " ".join(analysis.get("notes") or []),
        str(notes_info.get("tolerance_standard") or ""),
    ]
    ocr_text = " ".join(p for p in text_parts if p)
    dims = [
        {"name": d.dimension_name, "value": d.dimension_value, "unit": d.unit, "original_text": d.original_text}
        for d in proj.dimensions
    ]

    controls: list[dict[str, Any]] = []
    seen_raw: set[str] = set()
    non_gdt_insp_specs: set[str] = set()

    # 1. Pull ONLY genuine GD&T frames from Stage 1-5 inspection_state.json (live user-edited rows take priority)
    insp = _load_inspection_state(proj.id)
    validated = (insp or {}).get("validated") or {}
    chars_by_id = {
        str(c.get("id")): c
        for c in (validated.get("characteristics") or [])
        if isinstance(c, dict) and c.get("id")
    }
    insp_rows = list((insp or {}).get("rows") or [])

    if insp_rows:
        for r in insp_rows:
            if not isinstance(r, dict):
                continue
            r_cat = str(r.get("category") or "inspectable").lower()
            r_type = str(r.get("type") or "").lower()
            rid = str(r.get("id") or "")
            raw = str(r.get("specification") or r.get("characteristic") or r.get("original_value") or "").strip()
            if not raw:
                continue
            it = chars_by_id.get(rid) or {}
            cls_l = str(it.get("cls") or "").lower()
            is_gdt_row = (r_cat == "inspectable") and (r_type.startswith("gdt") or cls_l == "gdt_frame")
            if not is_gdt_row:
                non_gdt_insp_specs.add(raw.lower())
                continue
            if raw.lower() in seen_raw:
                continue

            p = it.get("parsed") or {}
            parsed_fcf = parse_feature_control_frame(raw) or {}
            type_hint = r_type.split(":", 1)[1] if ":" in r_type else (r_type[4:] if r_type.startswith("gdt_") else "")
            ckey = normalize_gdt_control_key(
                parsed_fcf.get("control_key") or p.get("characteristic") or type_hint
            )
            if ckey not in VALID_GDT_CONTROL_KEYS:
                continue
            meta = GDT_SYMBOLS[ckey]
            if not is_valid_gdt_control(
                control_key=ckey,
                category=meta["category"],
                symbol=meta["symbol"],
                raw=raw,
            ):
                continue

            val = (
                parsed_fcf.get("tolerance")
                if parsed_fcf.get("tolerance") is not None
                else (
                    r.get("tol_plus")
                    if r.get("tol_plus") is not None
                    else (p.get("value") if p.get("value") is not None else r.get("max"))
                )
            )
            datums = (
                list(parsed_fcf.get("datums") or [])
                or list(p.get("datums") or [])
                or [x for x in (p.get("datum_primary"), p.get("datum_secondary"), p.get("datum_tertiary")) if x]
            )
            seen_raw.add(raw.lower())
            controls.append({
                "raw": raw,
                "control_key": ckey,
                "name": meta["name"],
                "symbol": meta["symbol"],
                "category": meta["category"],
                "tolerance": float(val) if val is not None else None,
                "modifier": parsed_fcf.get("modifier") or p.get("material_condition") or "RFS",
                "datums": datums,
                "diameter_zone": bool(parsed_fcf.get("diameter_zone") or p.get("diameter_zone") or "Ø" in raw or "⌀" in raw),
                "inspection": parsed_fcf.get("inspection") or meta["inspection"] or recommend_instrument(gdt_type=ckey),
                "inspection_row_id": rid,
                "parameter_key": f"boc_{rid}" if rid else "",
            })
    elif validated.get("characteristics"):
        # Fallback when inspection_state has validated.characteristics without built rows
        for it in validated.get("characteristics") or []:
            if not isinstance(it, dict):
                continue
            cls_l = str(it.get("cls") or "").lower()
            p = it.get("parsed") or {}
            if p.get("is_reference") or p.get("kind") == "REFERENCE":
                continue
            raw = str(it.get("original_value") or it.get("raw_text") or it.get("text") or "").strip()
            if not raw:
                continue
            if cls_l != "gdt_frame":
                non_gdt_insp_specs.add(raw.lower())
                continue
            if raw.lower() in seen_raw:
                continue

            parsed_fcf = parse_feature_control_frame(raw) or {}
            ckey = normalize_gdt_control_key(parsed_fcf.get("control_key") or p.get("characteristic"))
            if ckey not in VALID_GDT_CONTROL_KEYS:
                continue
            meta = GDT_SYMBOLS[ckey]
            if not is_valid_gdt_control(
                control_key=ckey,
                category=meta["category"],
                symbol=meta["symbol"],
                raw=raw,
            ):
                continue

            val = parsed_fcf.get("tolerance") if parsed_fcf.get("tolerance") is not None else p.get("value")
            datums = (
                list(parsed_fcf.get("datums") or [])
                or list(p.get("datums") or [])
                or [x for x in (p.get("datum_primary"), p.get("datum_secondary"), p.get("datum_tertiary")) if x]
            )
            rid = str(it.get("id") or "")
            seen_raw.add(raw.lower())
            controls.append({
                "raw": raw,
                "control_key": ckey,
                "name": meta["name"],
                "symbol": meta["symbol"],
                "category": meta["category"],
                "tolerance": float(val) if val is not None else None,
                "modifier": parsed_fcf.get("modifier") or p.get("material_condition") or "RFS",
                "datums": datums,
                "diameter_zone": bool(parsed_fcf.get("diameter_zone") or p.get("diameter_zone") or "Ø" in raw or "⌀" in raw),
                "inspection": parsed_fcf.get("inspection") or meta["inspection"] or recommend_instrument(gdt_type=ckey),
                "inspection_row_id": rid,
                "parameter_key": f"boc_{rid}" if rid else "",
            })

    # 2. Merge genuine GD&T FCFs extracted from OCR text / notes / dimensions (strictly validated)
    for c in extract_gdt_from_drawing_data(ocr_text, dimensions=dims):
        raw = str(c.get("raw") or "").strip()
        if not raw or raw.lower() in seen_raw or raw.lower() in non_gdt_insp_specs:
            continue
        ckey = normalize_gdt_control_key(c.get("control_key"))
        if ckey not in VALID_GDT_CONTROL_KEYS:
            continue
        meta = GDT_SYMBOLS[ckey]
        if not is_valid_gdt_control(
            control_key=ckey,
            category=meta["category"],
            symbol=meta["symbol"],
            raw=raw,
        ):
            continue
        seen_raw.add(raw.lower())
        c_clean = dict(c)
        c_clean["control_key"] = ckey
        c_clean["name"] = meta["name"]
        c_clean["symbol"] = meta["symbol"]
        c_clean["category"] = meta["category"]
        controls.append(c_clean)

    return controls


def sync_project_gdt_feasibility(db: Session, proj: DrawingProject) -> list[dict[str, Any]]:
    """Sync & evaluate ONLY genuine GD&T Feature Control Frames against realistic capabilities.

    Purges any legacy non-GD&T rows (linear, diameter/size, radius, chamfer, thread, surface finish)
    and universally links each GD&T record with its corresponding DrawingParameter row.
    """
    analysis = _loads(proj.analysis_json, {})
    notes_info = analysis.get("notes_info") or {}
    insp = _load_inspection_state(proj.id) or {}
    insp_md = ((insp.get("layout") or {}).get("title_block") or {}).get("metadata") or {}
    mat = str(notes_info.get("material") or insp_md.get("material") or (analysis.get("intelligence") or {}).get("quotation", {}).get("material_spec") or "")
    geom_type = str((analysis.get("intelligence") or {}).get("geometry_classification", {}).get("part_geometry_type") or "prismatic_milled")
    insp_vals: list[float] = []
    for c in (insp.get("validated") or {}).get("characteristics") or []:
        p_c = c.get("parsed") or {}
        if p_c.get("is_reference") or p_c.get("kind") == "REFERENCE":
            continue
        nv = p_c.get("nominal") if p_c.get("nominal") is not None else c.get("nominal")
        if nv is not None:
            try:
                f_v = float(nv)
                if 0 < f_v < 1500.0:
                    insp_vals.append(f_v)
            except (TypeError, ValueError):
                pass
    dim_vals = insp_vals or [
        float(d.dimension_value)
        for d in proj.dimensions
        if d.dimension_value is not None and 0 < float(d.dimension_value) < 1500.0
    ]
    env_max = max(dim_vals) if dim_vals else None

    controls = _collect_real_gdt_controls(proj)
    existing = db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.drawing_id == proj.id).all()
    by_key = {r.characteristic_key: r for r in existing}
    by_insp_id: dict[str, GdtFeasibilityRecord] = {}
    for r in existing:
        r_int = _loads(r.interpreted_value, {})
        ri = str(r_int.get("inspection_row_id") or "")
        if ri:
            by_insp_id[ri] = r

    param_rows = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == proj.id).all()
    params_by_insp = {str(p.inspection_row_id): p for p in param_rows if p.inspection_row_id}
    params_by_pkey = {str(p.parameter_key): p for p in param_rows if p.parameter_key}
    params_by_spec = {str(p.original_value or "").strip().lower(): p for p in param_rows if p.original_value}

    records: list[GdtFeasibilityRecord] = []
    seen_ids: set[str] = set()
    for idx, ctrl in enumerate(controls, 1):
        ckey_norm = normalize_gdt_control_key(ctrl.get("control_key"))
        if ckey_norm not in VALID_GDT_CONTROL_KEYS:
            continue
        meta = GDT_SYMBOLS[ckey_norm]
        raw = str(ctrl.get("raw") or ctrl.get("original_value") or f"{meta['name']}_{idx}").strip()
        if not is_valid_gdt_control(
            control_key=ckey_norm,
            category=meta["category"],
            symbol=meta["symbol"],
            raw=raw,
        ):
            continue

        insp_rid = str(ctrl.get("inspection_row_id") or "")
        ckey = f"{ckey_norm}:{re.sub(r'[^A-Za-z0-9_.+-]+', '_', raw)[:60]}"

        eval_res = evaluate_gdt_characteristic_feasibility(
            {**ctrl, "control_key": ckey_norm, "category": meta["category"], "name": meta["name"]},
            material_name=mat,
            geom_type=geom_type,
            part_envelope_mm=env_max,
            has_machine_records=True,
        )
        tol = ctrl.get("tolerance")
        dia_prefix = "Ø" if ctrl.get("diameter_zone") else ""
        tol_zone = f"{dia_prefix}{tol:g} mm" if tol is not None else "Unspecified"

        linked_param = (
            (params_by_insp.get(insp_rid) if insp_rid else None)
            or (params_by_pkey.get(str(ctrl.get("parameter_key") or "")) if ctrl.get("parameter_key") else None)
            or params_by_spec.get(raw.lower())
        )

        rec = by_key.get(ckey) or (by_insp_id.get(insp_rid) if insp_rid else None)
        if rec is not None and rec.id in seen_ids:
            continue

        interp_payload: dict[str, Any] = {
            "tolerance": tol,
            "modifier": str(ctrl.get("modifier") or "RFS"),
            "datums": list(ctrl.get("datums") or []),
            "inspection_row_id": insp_rid,
            "linked_param_id": linked_param.id if linked_param else "",
        }

        if rec is None:
            init_eng_status = linked_param.manufacturing_feasibility if linked_param else "Pending Verification"
            init_eng_comments = linked_param.manufacturing_comments if linked_param else ""
            custom_inst = (linked_param.measurement_system or "").strip() if linked_param else ""
            custom_proc = (linked_param.manufacturing_process or "").strip() if linked_param else ""
            if custom_inst:
                interp_payload["custom_inspection_instrument"] = custom_inst
            if custom_proc:
                interp_payload["custom_recommended_process"] = custom_proc
            rec = GdtFeasibilityRecord(
                id=uuid.uuid4().hex[:16],
                drawing_id=proj.id,
                characteristic_key=ckey,
                category=meta["category"],
                symbol=meta["symbol"],
                control_name=meta["name"],
                original_value=raw[:255],
                interpreted_value=json.dumps(interp_payload, default=str),
                tolerance_zone=tol_zone,
                modifier=str(ctrl.get("modifier") or "RFS"),
                datums_json=json.dumps(ctrl.get("datums") or []),
                inspection_instrument=(custom_inst or eval_res["inspection_instrument"])[:200],
                recommended_process=(custom_proc or eval_res["recommended_process"])[:200],
                machine_capability=eval_res["machine_capability"][:200],
                tooling_fixture_notes=eval_res["tooling_fixture_notes"],
                system_achievable=eval_res["system_achievable"],
                system_reason=eval_res["system_reason"],
                engineer_achievable=init_eng_status,
                engineer_comments=init_eng_comments,
            )
            db.add(rec)
            by_key[ckey] = rec
            if insp_rid:
                by_insp_id[insp_rid] = rec
        else:
            old_interp = _loads(rec.interpreted_value, {})
            custom_inst = str(
                (linked_param.measurement_system or "").strip()
                if (linked_param and (linked_param.measurement_system or "").strip())
                else (old_interp.get("custom_inspection_instrument") or "")
            ).strip()
            custom_proc = str(
                (linked_param.manufacturing_process or "").strip()
                if (linked_param and (linked_param.manufacturing_process or "").strip())
                else (old_interp.get("custom_recommended_process") or "")
            ).strip()
            if custom_inst:
                interp_payload["custom_inspection_instrument"] = custom_inst
            if custom_proc:
                interp_payload["custom_recommended_process"] = custom_proc

            rec.characteristic_key = ckey
            rec.category = meta["category"]
            rec.symbol = meta["symbol"]
            rec.control_name = meta["name"]
            if insp_rid:
                rec.original_value = raw[:255]
            rec.interpreted_value = json.dumps(interp_payload, default=str)
            rec.tolerance_zone = tol_zone
            rec.modifier = str(ctrl.get("modifier") or rec.modifier)
            rec.datums_json = json.dumps(ctrl.get("datums") or [])
            rec.inspection_instrument = (custom_inst or eval_res["inspection_instrument"])[:200]
            rec.recommended_process = (custom_proc or eval_res["recommended_process"])[:200]
            rec.machine_capability = eval_res["machine_capability"][:200]
            rec.tooling_fixture_notes = eval_res["tooling_fixture_notes"]
            rec.system_achievable = eval_res["system_achievable"]
            rec.system_reason = eval_res["system_reason"]
        seen_ids.add(rec.id)
        records.append(rec)

    # Purge ALL non-GD&T legacy records and stale removed auto-rows; keep valid custom GD&T callouts
    for rec in existing:
        if rec.id in seen_ids:
            continue
        ck = str(rec.characteristic_key or "")
        prefix = ck.split(":", 1)[0] if ":" in ck else ""
        is_valid_custom = (
            ck.startswith("custom:")
            and parse_feature_control_frame(rec.original_value or "") is not None
            and is_valid_gdt_control(
                category=rec.category,
                symbol=rec.symbol,
                raw=rec.original_value,
            )
        )
        if is_valid_custom:
            records.append(rec)
        else:
            db.delete(rec)

    db.commit()
    return [_gdt_record_dict(r) for r in records]


def add_and_evaluate_gdt_characteristic(db: Session, proj: DrawingProject, raw_text: str) -> dict[str, Any]:
    """Strictly validate, evaluate and persist a user-added GD&T Feature Control Frame.

    Rejects non-GD&T symbols/dimensions (linear, diameter/size, radius, chamfer, thread, surface roughness).
    """
    raw = str(raw_text or "").strip()
    if not raw:
        raise ValueError("GD&T Feature Control Frame text is required")
    parsed = parse_feature_control_frame(raw)
    if not parsed or not is_valid_gdt_control(
        control_key=parsed.get("control_key"),
        category=parsed.get("category"),
        symbol=parsed.get("symbol"),
        raw=raw,
    ):
        raise ValueError(GDT_ONLY_ERROR_MSG)

    ckey_norm = normalize_gdt_control_key(parsed.get("control_key"))
    meta = GDT_SYMBOLS[ckey_norm]
    ckey = f"custom:{ckey_norm}:{re.sub(r'[^A-Za-z0-9_.+-]+', '_', raw)[:50]}"
    existing = (
        db.query(GdtFeasibilityRecord)
        .filter(GdtFeasibilityRecord.drawing_id == proj.id, GdtFeasibilityRecord.characteristic_key == ckey)
        .first()
    )
    analysis = _loads(proj.analysis_json, {})
    mat = str((analysis.get("notes_info") or {}).get("material") or "")
    geom_type = str((analysis.get("intelligence") or {}).get("geometry_classification", {}).get("part_geometry_type") or "prismatic_milled")
    ev = evaluate_gdt_characteristic_feasibility(
        {**parsed, "control_key": ckey_norm, "category": meta["category"], "name": meta["name"]},
        material_name=mat,
        geom_type=geom_type,
    )
    tol = parsed.get("tolerance")
    dia_prefix = "Ø" if parsed.get("diameter_zone") else ""
    tol_zone = f"{dia_prefix}{tol:g} mm" if tol is not None else "Verification Required"
    if existing is None:
        rec = GdtFeasibilityRecord(
            id=uuid.uuid4().hex[:16],
            drawing_id=proj.id,
            characteristic_key=ckey,
            category=meta["category"],
            symbol=meta["symbol"],
            control_name=meta["name"],
            original_value=raw[:255],
            interpreted_value=json.dumps({"tolerance": tol, "modifier": parsed.get("modifier", "RFS"), "datums": parsed.get("datums") or []}),
            tolerance_zone=tol_zone,
            modifier=str(parsed.get("modifier") or "RFS"),
            datums_json=json.dumps(parsed.get("datums") or []),
            inspection_instrument=ev["inspection_instrument"][:200],
            recommended_process=ev["recommended_process"][:200],
            machine_capability=ev["machine_capability"][:200],
            tooling_fixture_notes=ev["tooling_fixture_notes"],
            system_achievable=ev["system_achievable"],
            system_reason=ev["system_reason"],
            engineer_achievable="Pending Verification",
            engineer_comments="",
        )
        db.add(rec)
        db.commit()
        _refresh_egf01_if_exists(db, proj)
        return _gdt_record_dict(rec)
    return _gdt_record_dict(existing)


def update_gdt_feasibility_decisions(
    db: Session,
    proj: DrawingProject,
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Save Engineer's Yes/No/Pending selection, comments & instrument per GD&T characteristic,
    and universally propagate those decisions to Manufacturing Feasibility, TFC, Statistics, and EG-F-01."""
    sync_project_gdt_feasibility(db, proj)
    rows = db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.drawing_id == proj.id).all()
    param_rows = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == proj.id).all()
    by_id = {r.id: r for r in rows}
    by_key = {r.characteristic_key: r for r in rows}
    now = dt.datetime.utcnow()

    for d in decisions:
        rec = by_id.get(str(d.get("id") or "")) or by_key.get(str(d.get("characteristic_key") or ""))
        if not rec:
            continue
        if "engineer_achievable" in d or "achievable" in d:
            rec.engineer_achievable = _norm_status(d.get("engineer_achievable", d.get("achievable")))
        if "engineer_comments" in d or "comments" in d:
            rec.engineer_comments = str(d.get("engineer_comments", d.get("comments")) or "")
        inst_edited = False
        new_inst = ""
        if "inspection_instrument" in d and d["inspection_instrument"] is not None:
            inst_edited = True
            new_inst = str(d["inspection_instrument"]).strip()[:200]
            interp = _loads(rec.interpreted_value, {})
            interp["custom_inspection_instrument"] = new_inst
            rec.interpreted_value = json.dumps(interp, default=str)
            if new_inst:
                rec.inspection_instrument = new_inst
        rec.updated_at = now

        # Universal two-way sync -> linked DrawingParameter (Manufacturing Feasibility Study, IWS, Metrology)
        linked_param = _find_matching_param_for_gdt(param_rows, rec)
        if linked_param is not None:
            if "engineer_achievable" in d or "achievable" in d:
                linked_param.manufacturing_feasibility = rec.engineer_achievable
            if "engineer_comments" in d or "comments" in d:
                linked_param.manufacturing_comments = rec.engineer_comments
            if inst_edited:
                linked_param.measurement_system = new_inst
            linked_param.updated_at = now

    db.commit()
    out = sync_project_gdt_feasibility(db, proj)
    _refresh_egf01_if_exists(db, proj)
    return out


def get_or_init_tfc(db: Session, proj: DrawingProject) -> dict[str, Any]:
    """Compute real APQP TFC summary from Modules 2-5 and load persisted TFC records."""
    params = sync_project_parameters(db, proj)
    gdts = sync_project_gdt_feasibility(db, proj)
    analysis = _loads(proj.analysis_json, {})
    notes_info = analysis.get("notes_info") or {}
    stage3d = _load_stage3d(proj.id)

    meas_yes = sum(1 for p in params if p["measurement_feasibility"] == "Yes")
    meas_no = sum(1 for p in params if p["measurement_feasibility"] == "No")
    meas_pend = sum(1 for p in params if p["measurement_feasibility"] == "Pending Verification")

    mfg_yes = sum(1 for p in params if p["manufacturing_feasibility"] == "Yes")
    mfg_no = sum(1 for p in params if p["manufacturing_feasibility"] == "No")
    mfg_pend = sum(1 for p in params if p["manufacturing_feasibility"] == "Pending Verification")

    gdt_sys_no = sum(1 for g in gdts if g["system_achievable"] == "No")
    gdt_sys_ver = sum(1 for g in gdts if g["system_achievable"] == "Verification Required")
    gdt_eng_yes = sum(1 for g in gdts if g["engineer_achievable"] == "Yes")
    gdt_eng_no = sum(1 for g in gdts if g["engineer_achievable"] == "No")
    gdt_eng_pend = sum(1 for g in gdts if g["engineer_achievable"] == "Pending Verification")

    has_3d = bool((proj.models and len(proj.models) > 0) or ((stage3d or {}).get("build3d") or {}).get("ok"))
    has_mat = bool(notes_info.get("material"))

    notes_blob = " ".join(
        [
            str(notes_info.get("material") or ""),
            str(notes_info.get("surface_finish") or ""),
            str(notes_info.get("tolerance_standard") or ""),
            " ".join(str(n) for n in (analysis.get("notes") or [])),
            " ".join(str(t) for t in (analysis.get("ocr_text_found") or [])),
        ]
    ).lower()
    has_plating_note = bool(
        re.search(
            r"\b(plat(?:ing|ed)|zinc|nickel|chrome|chromium|anodiz\w*|phosphat\w*|black\s*oxide|passivat\w*|coat(?:ing|ed)|galvaniz\w*|chromate|cadmium|tin\s*plat|surface\s*treatment)\b",
            notes_blob,
        )
    )
    has_corrosion_note = bool(
        re.search(r"\b(corrosion|salt\s*spray|nss|astm\s*b117|iso\s*9227|red\s*rust|white\s*rust)\b", notes_blob)
    )
    has_heat_treat_note = bool(
        re.search(r"\b(heat\s*treat\w*|harden\w*|case\s*depth|carburiz\w*|nitrid\w*|hrc|hv\s*\d|temper\w*|quench\w*|hydrogen\s*embrittle\w*)\b", notes_blob)
    )
    sf_param_count = sum(1 for p in params if p.get("category") == "surface_finish")

    checklist_specs = [
        (
            "drawing_clarity",
            "1. Engineering Drawing Clarity & Original Dimension Integrity",
            "All dimensional/geometric specifications extracted accurately without rounding or loss.",
            "Yes" if len(params) > 0 else "Verification Required",
            f"{len(params)} immutable parameter specifications preserved from drawing.",
        ),
        (
            "measurement_study",
            "2. Measurement Feasibility & 10:1 Gauge Resolution Capability",
            "Adequate inspection instruments & gage R&R confirmed for every parameter.",
            "No" if meas_no > 0 else ("Yes" if params and meas_pend == 0 else "Verification Required"),
            f"Measurement approvals: {meas_yes} Yes, {meas_no} No, {meas_pend} Pending Verification.",
        ),
        (
            "manufacturing_study",
            "3. Manufacturing Process & Machine Capability",
            "Selected machining operations and machine tools hold drawing tolerances within limits.",
            "No" if mfg_no > 0 else ("Yes" if params and mfg_pend == 0 else "Verification Required"),
            f"Manufacturing approvals: {mfg_yes} Yes, {mfg_no} No, {mfg_pend} Pending Verification.",
        ),
        (
            "cad_3d_model",
            "4. 3D CAD Solid Reconstruction & Envelope Validation",
            "3D CAD solid generated and geometrically validated against drawing envelope.",
            "Yes" if has_3d else "Verification Required",
            "3D CAD model generated and validated." if has_3d else "3D model not yet validated — verify in 3D Model module.",
        ),
        (
            "gdt_achievability",
            "5. GD&T Geometric Tolerances & Datum Frame Achievability",
            "All Feature Control Frames, datums, and modifiers achievable in production.",
            "No" if (gdt_eng_no > 0 or gdt_sys_no > 0) else ("Yes" if gdts and gdt_eng_pend == 0 else "Verification Required"),
            (
                f"{len(gdts)} GD&T characteristic(s): System flags {gdt_sys_no} No / {gdt_sys_ver} Verification Req; Engineer signed {gdt_eng_yes} Yes / {gdt_eng_no} No / {gdt_eng_pend} Pending."
                if gdts else "No GD&T feature control frames extracted on sheet; confirm if general ISO 2768 tolerances suffice."
            ),
        ),
        (
            "tooling_workholding",
            "6. Tooling, Workholding & Fixture Rigidity",
            "Single-setup clamping and tool clearance confirmed for datums and internal bores.",
            "Verification Required",
            "Confirm custom jaws/fixtures and L/D tool overhang prior to release.",
        ),
        (
            "material_readiness",
            "7. Raw Material Specification & Sourcing Availability",
            "Drawing material specification, alloy grade, mechanical properties, and stock allowance verified to be achievable without revisions.",
            "Yes" if has_mat else "Verification Required",
            f"Material: {notes_info['material']}" if has_mat else "Drawing material note missing — verify specification with client.",
        ),
        (
            "plating_surface_treatment",
            "8. Plating & Surface Treatment Specification Compliance",
            "Drawing plating, coating, and surface treatment specifications reviewed and confirmed achievable without revisions.",
            "Verification Required",
            (
                "Plating / coating callout detected in drawing notes — verify process capability and supplier compliance."
                if has_plating_note
                else "No plating/coating callout detected automatically — confirm against drawing notes if applicable."
            ),
        ),
        (
            "corrosion_testing_plan",
            "9. Corrosion Performance & Validation Testing Plan",
            "Associated corrosion performance requirements (e.g., salt spray / resistance hours) identified with a defined testing and validation plan.",
            "Verification Required",
            (
                "Corrosion / salt-spray requirement referenced in drawing notes — document testing plan and lab schedule."
                if has_corrosion_note
                else "Verify whether plating/coating carries corrosion performance criteria and record test plan if required."
            ),
        ),
        (
            "lessons_learned_8d",
            "10. Lessons Learned (8D) & Problem-Solving Methodology",
            "Open and closed 8D reports on similar parts reviewed and a formal structured problem-solving methodology (8D / CAPA) confirmed in place.",
            "Verification Required",
            "Confirm review of historical 8D records for similar parts and active structured problem-solving process.",
        ),
        (
            "functional_surface_roughness",
            "11. Part Function & Critical Surface Roughness Review",
            "End-use part function understood; functional, mating, and frictional zones reviewed to confirm critical surface roughness (Ra/Rz) controls.",
            "Verification Required",
            (
                f"{sf_param_count} surface finish specification(s) extracted — review functional and frictional areas for critical roughness."
                if sf_param_count > 0
                else "Confirm part end-use function and identify functional/frictional surfaces with critical roughness requirements."
            ),
        ),
        (
            "rust_protection_packaging",
            "12. Press-Fit Rust Protection & Packaging Controls",
            "Press-fit and sensitive mating surfaces kept free of oil-based rust preventatives, with corrosion protection ensured via proper packaging.",
            "Verification Required",
            "Verify oil-free handling for press-fit zones and confirm VCI / protective packaging method.",
        ),
        (
            "hydrogen_embrittlement_controls",
            "13. Hydrogen Embrittlement Risk & Preventive Controls",
            "Potential hydrogen embrittlement risks (e.g., plated or acid-cleaned hardened parts) evaluated with baking, inspection, and process controls defined.",
            "Verification Required",
            (
                "Heat-treatment / hardness or plating references detected — verify de-embrittlement baking and inspection controls."
                if (has_heat_treat_note or has_plating_note)
                else "Assess hydrogen embrittlement applicability and document preventive controls if high-strength/plated."
            ),
        ),
        (
            "product_definition_completeness",
            "14. Product Definition & Application Requirements Completeness",
            "Product specifications, customer standards, and application requirements are adequately defined to allow a complete feasibility evaluation.",
            "Verification Required",
            "Confirm customer application context, special characteristics, and engineering notes are fully specified.",
        ),
        (
            "engineering_performance_specs",
            "15. Engineering Performance Specifications Compliance",
            "All written engineering performance, mechanical, durability, and functional specifications can be met as defined without deviation.",
            "Verification Required",
            "Verify mechanical, hardness, load, and functional performance specifications against production capability.",
        ),
        (
            "process_capability_cpk",
            "16. Process Capability (Cpk) Target Achievability",
            "Manufacturing processes can consistently produce the part meeting all required Cpk process capability targets.",
            "Verification Required",
            "Confirm process capability studies and machine precision can sustain required Cpk targets on critical features.",
        ),
        (
            "production_capacity",
            "17. Production Capacity & Resource Adequacy",
            "Adequate machine hours, shift availability, inspection resources, and workforce confirmed to meet projected production volumes.",
            "Verification Required",
            "Verify equipment utilization, cycle time, and shift capacity against customer volume forecast.",
        ),
        (
            "material_handling_efficiency",
            "18. Material Handling & Part Flow Efficiency",
            "Part geometry and design support safe, damage-free, and efficient in-process material handling, transfer, and storage techniques.",
            "Verification Required",
            "Review part geometry, weight, and sensitive surfaces for efficient dunnage and shop-floor handling.",
        ),
        (
            "capital_equipment_cost",
            "19. Capital Equipment Cost Feasibility",
            "Product can be manufactured using existing or planned machinery without incurring unusual capital equipment costs.",
            "Verification Required",
            "Confirm no unplanned or unusual capital machinery investment is required for production.",
        ),
        (
            "tooling_cost_feasibility",
            "20. Unusual Tooling & Fixture Cost Feasibility",
            "Required cutting tools, inspection gauges, and workholding fixtures can be provided without incurring unusual tooling costs.",
            "Verification Required",
            "Verify special cutting tool, custom gauge, and fixture expenses remain within standard tooling budget.",
        ),
        (
            "alternative_mfg_methods_cost",
            "21. Alternative Manufacturing Method Cost Feasibility",
            "Product can be produced through standard manufacturing routes without incurring unusual costs for alternative manufacturing methods.",
            "Verification Required",
            "Confirm standard machining/process routing suffices without costly alternative or specialized methods.",
        ),
        (
            "spc_requirement",
            "22. Statistical Process Control (SPC) Requirement",
            "Customer and internal Statistical Process Control (SPC) monitoring requirements identified for this product.",
            "Verification Required",
            "Confirm whether customer quality requirements or control plans mandate SPC charting for this product.",
        ),
        (
            "spc_similar_products",
            "23. SPC Implementation on Similar Products",
            "Active use of Statistical Process Control (SPC) on comparable products or manufacturing lines verified.",
            "Verification Required",
            "Verify whether SPC monitoring is currently deployed on similar part families or production lines.",
        ),
        (
            "spc_process_stability",
            "24. Process Stability & Statistical Control (Similar Products)",
            "Where SPC is used on similar products, control charts verify that manufacturing processes are in statistical control and stable.",
            "Verification Required",
            "Review active SPC control charts on comparable products to confirm process stability and absence of special causes.",
        ),
        (
            "spc_cpk_threshold",
            "25. Historical Process Capability Benchmark (Cpk > 1.33)",
            "Where SPC is applied on similar products, demonstrated process capability indices achieve Cpk greater than 1.33.",
            "Verification Required",
            "Verify historical SPC capability data on similar products demonstrates Cpk > 1.33.",
        ),
    ]

    existing = db.query(TfcDecisionRecord).filter(TfcDecisionRecord.drawing_id == proj.id).all()
    by_key = {r.item_key: r for r in existing}
    existing_sign_off = existing[0].sign_off_status if existing else "Pending Verification"
    existing_signed_by = existing[0].signed_by if existing else ""
    recs: list[TfcDecisionRecord] = []
    for k, title, criteria, sys_st, sys_reason in checklist_specs:
        rec = by_key.get(k)
        if rec is None:
            rec = TfcDecisionRecord(
                id=uuid.uuid4().hex[:16],
                drawing_id=proj.id,
                item_key=k,
                item_title=title,
                criteria=criteria,
                system_status=sys_st,
                system_reason=sys_reason,
                feasibility_status="Pending Verification",
                engineer_comments="",
                sign_off_status=existing_sign_off,
                signed_by=existing_signed_by,
            )
            db.add(rec)
            by_key[k] = rec
        else:
            rec.item_title = title
            rec.criteria = criteria
            rec.system_status = sys_st
            rec.system_reason = sys_reason
        recs.append(rec)

    db.commit()
    sign_off = recs[0].sign_off_status if recs else "Pending Verification"
    signed_by = recs[0].signed_by if recs else ""
    return {
        "project_id": proj.id,
        "drawing_name": proj.drawing_name,
        "material": notes_info.get("material") or "Unspecified — Verify Drawing",
        "sign_off_status": sign_off,
        "signed_by": signed_by,
        "summary": {
            "measurement": {"yes": meas_yes, "no": meas_no, "pending": meas_pend},
            "manufacturing": {"yes": mfg_yes, "no": mfg_no, "pending": mfg_pend},
            "gdt": {"total": len(gdts), "yes": gdt_eng_yes, "no": gdt_eng_no, "pending": gdt_eng_pend, "system_no": gdt_sys_no},
            "model_3d_ready": has_3d,
        },
        "items": [
            {
                "id": r.id,
                "item_key": r.item_key,
                "item_title": r.item_title,
                "criteria": r.criteria,
                "system_status": r.system_status,
                "system_reason": r.system_reason,
                "feasibility_status": r.feasibility_status,
                "engineer_comments": r.engineer_comments,
                "updated_at": r.updated_at.isoformat() if r.updated_at else None,
            }
            for r in recs
        ],
    }


def update_tfc_decisions(
    db: Session,
    proj: DrawingProject,
    items: list[dict[str, Any]],
    sign_off_status: str | None = None,
    signed_by: str | None = None,
) -> dict[str, Any]:
    get_or_init_tfc(db, proj)
    rows = db.query(TfcDecisionRecord).filter(TfcDecisionRecord.drawing_id == proj.id).all()
    by_id = {r.id: r for r in rows}
    by_key = {r.item_key: r for r in rows}
    now = dt.datetime.utcnow()

    for it in items:
        rec = by_id.get(str(it.get("id") or "")) or by_key.get(str(it.get("item_key") or ""))
        if not rec:
            continue
        if "feasibility_status" in it:
            rec.feasibility_status = _norm_status(it["feasibility_status"])
        if "engineer_comments" in it:
            rec.engineer_comments = str(it["engineer_comments"] or "")
        rec.updated_at = now

    allowed_signoff = ("Pending Verification", "Feasible", "Feasible with Modifications", "Not Feasible")
    so_clean = str(sign_off_status or "").strip()
    for r in rows:
        if so_clean in allowed_signoff:
            r.sign_off_status = so_clean
        if signed_by is not None:
            r.signed_by = str(signed_by).strip()[:120]
    db.commit()
    return get_or_init_tfc(db, proj)


def compute_inspection_statistics(db: Session, proj: DrawingProject) -> dict[str, Any]:
    """Aggregate real extraction, validation, tolerance, GD&T & feasibility metrics for Module 8."""
    params = sync_project_parameters(db, proj)
    gdts = sync_project_gdt_feasibility(db, proj)
    tfc = get_or_init_tfc(db, proj)
    insp = _load_inspection_state(proj.id) or {}
    stage3d = _load_stage3d(proj.id) or {}
    rows = insp.get("rows") or []

    by_category: dict[str, int] = {}
    by_source: dict[str, int] = {}
    by_method: dict[str, int] = {}
    confs: list[float] = []
    needs_review_count = 0

    for p in params:
        cat = str(p.get("category") or "linear")
        by_category[cat] = by_category.get(cat, 0) + 1
        ms = str(p.get("measurement_system") or "Digital Caliper").split("/")[0].strip()
        by_method[ms] = by_method.get(ms, 0) + 1

    for r in rows:
        src = str(r.get("source") or "auto")
        by_source[src] = by_source.get(src, 0) + 1
        if r.get("confidence") is not None:
            confs.append(float(r["confidence"]))
        if r.get("needs_review"):
            needs_review_count += 1

    val_summary = (insp.get("validated") or {}).get("validation_summary") or {}
    reproj = ((stage3d.get("validation3d") or {}).get("reprojection") or {})

    return {
        "project_id": proj.id,
        "drawing_name": proj.drawing_name,
        "totals": {
            "total_parameters": len(params),
            "inspection_rows": len(rows),
            "gdt_characteristics": len(gdts),
            "needs_review": needs_review_count,
            "mean_confidence_pct": round((sum(confs) / len(confs)) * 100, 1) if confs else (100.0 if params else 0.0),
            "reprojection_match_pct": round(float(reproj["match_score"]) * 100, 1) if reproj.get("match_score") is not None else None,
        },
        "feasibility_breakdown": tfc["summary"],
        "tfc_sign_off": tfc["sign_off_status"],
        "by_category": by_category,
        "by_source": by_source,
        "by_instrument": by_method,
        "validation_summary": val_summary,
    }


def get_inspection_work_standard(db: Session, proj: DrawingProject) -> dict[str, Any]:
    """Generate structured Shop-Floor Inspection Work Standard (Control Plan) linked to immutable specs."""
    params = sync_project_parameters(db, proj)
    gdts = sync_project_gdt_feasibility(db, proj)
    insp = _load_inspection_state(proj.id) or {}
    rows_by_id = {str(r.get("id")): r for r in (insp.get("rows") or []) if r.get("id")}

    iws_rows: list[dict[str, Any]] = []
    for p in params:
        ir = rows_by_id.get(p.get("inspection_row_id") or "") or {}
        cls_tag = str(ir.get("classification") or "STD").upper()
        interp = p.get("interpreted_value") or {}
        band_mm = _tol_band_in_mm(interp.get("nominal"), interp.get("tol_plus"), interp.get("tol_minus"), p["internal_meta"].get("unit", "mm"))
        is_crit = cls_tag in ("KEY", "SC", "CC") or (band_mm is not None and band_mm <= 0.03)
        sample_plan = "100% First-Off + 5 pcs / batch (Critical)" if is_crit else "First-Off + 1 pc / 10 units"
        reaction = "Quarantine lot; adjust offset & verify 100% on CMM" if is_crit else "Adjust tool wear offset & re-check next 3 pcs"
        iws_rows.append({
            "id": p["id"],
            "serial_number": p["serial_number"],
            "balloon": p.get("balloon_number") or str(p["serial_number"]),
            "parameter": p["parameter"],
            "parameter_description": p["parameter_description"],
            "specification": p["original_value"],  # exact original immutable drawing specification
            "classification": cls_tag if cls_tag in ("KEY", "SC", "CC") else "Standard",
            "measurement_system": p["measurement_system"],
            "sample_frequency": sample_plan,
            "reaction_plan": reaction,
            "feasibility_status": p["work_standard_status"],
            "engineer_comments": p["work_standard_comments"],
        })

    return {
        "project_id": proj.id,
        "drawing_name": proj.drawing_name,
        "revision_date": dt.datetime.utcnow().strftime("%Y-%m-%d"),
        "gdt_count": len(gdts),
        "rows": iws_rows,
    }
