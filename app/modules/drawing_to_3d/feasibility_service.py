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
    classify_cad_geometry,
    evaluate_gdt_characteristic_feasibility,
    extract_gdt_from_drawing_data,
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
        pkey = f"boc_{ir.get('id') or idx}"
        raw_orig = str(ir.get("original_value") or ir.get("characteristic") or "").strip()
        if not raw_orig:
            continue
        interp = {
            "nominal": ir.get("nominal"),
            "tol_plus": ir.get("tol_plus"),
            "tol_minus": ir.get("tol_minus"),
            "min": ir.get("min"),
            "max": ir.get("max"),
            "unit": ir.get("unit") or "",
            "source_text": ir.get("characteristic") or raw_orig,
            "clarification": (
                f"Interpreted from '{raw_orig}' -> nominal {ir.get('nominal')} {ir.get('unit') or ''}".strip()
                if str(ir.get("characteristic") or "").strip() != raw_orig or ir.get("nominal") is not None
                else ""
            ),
        }
        band_mm = _tol_band_in_mm(ir.get("nominal"), ir.get("tol_plus"), ir.get("tol_minus"), ir.get("unit") or "mm")
        desc = _friendly_param_description(pkey, raw_orig, cat, ir.get("view") or "", ir.get("notes") or "")
        seen_specs.add((cat.split(":")[0], raw_orig.lower()))
        candidates.append({
            "parameter_key": pkey,
            "parameter_description": desc,
            "original_value": raw_orig,
            "interpreted_value": interp,
            "category": cat,
            "source_dim_id": None,
            "inspection_row_id": str(ir.get("id") or ""),
            "balloon_number": str(ir.get("balloon") or ""),
            "tol_band_mm": band_mm,
            "internal_meta": {
                "unit": ir.get("unit") or "",
                "type": ir.get("type") or cat,
                "confidence": ir.get("confidence"),
                "view": ir.get("view") or "",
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
        desc = d.parameter_description or _friendly_param_description(d.dimension_name, orig_raw, cat, notes=d.source_location)
        existing_rec = by_key.get(pkey)
        candidates.append({
            "parameter_key": pkey,
            "parameter_description": existing_rec.parameter_description if existing_rec and existing_rec.parameter_description else desc,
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
            c["parameter_description"], c["original_value"], c["tol_band_mm"], c["category"]
        )
        mfg_proc = _infer_mfg_process(c["category"], geom_class, c["tol_band_mm"])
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
                measurement_system=ms_inst[:200],
                measurement_system_assessment=ms_assess[:255],
                manufacturing_process=mfg_proc[:200],
                measurement_feasibility=c.get("init_feasibility", "Pending Verification"),
                measurement_comments=c.get("init_comments", ""),
                manufacturing_feasibility="Pending Verification",
                manufacturing_comments="",
                work_standard_status="Pending Verification",
                work_standard_comments="",
                internal_meta_json=json.dumps(c["internal_meta"], default=str),
            )
            db.add(rec)
            by_key[c["parameter_key"]] = rec
        else:
            # Update interpretation/assessment WITHOUT ever modifying rec.original_value!
            rec.serial_number = serial
            rec.interpreted_value = json.dumps(c["interpreted_value"], default=str)
            rec.measurement_system = rec.measurement_system or ms_inst[:200]
            rec.measurement_system_assessment = ms_assess[:255]
            rec.manufacturing_process = rec.manufacturing_process or mfg_proc[:200]
            rec.internal_meta_json = json.dumps(c["internal_meta"], default=str)
        out_records.append(rec)

    db.commit()
    return [_param_dict(r) for r in sorted(out_records, key=lambda x: x.serial_number)]


def update_parameter_feasibility(
    db: Session,
    proj: DrawingProject,
    updates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Persist Measurement/Manufacturing/IWS Yes/No selections and Engineer Comments.
    Strictly preserves original_value immutably."""
    sync_project_parameters(db, proj)
    rows = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == proj.id).all()
    by_id = {r.id: r for r in rows}
    by_key = {r.parameter_key: r for r in rows}
    dims_by_id = {d.id: d for d in proj.dimensions}

    now = dt.datetime.utcnow()
    for u in updates:
        rec = by_id.get(str(u.get("id") or "")) or by_key.get(str(u.get("parameter_key") or u.get("parameter") or ""))
        if not rec:
            continue
        # Never mutate rec.original_value!
        if "parameter_description" in u and str(u["parameter_description"] or "").strip():
            rec.parameter_description = str(u["parameter_description"]).strip()[:255]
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
            rec.measurement_system = str(u["measurement_system"])[:200]
        if "manufacturing_process" in u and u["manufacturing_process"] is not None:
            rec.manufacturing_process = str(u["manufacturing_process"])[:200]
        if "proposed_interpretation" in u:
            interp = _loads(rec.interpreted_value, {})
            interp["proposed_interpretation"] = str(u["proposed_interpretation"] or "")
            rec.interpreted_value = json.dumps(interp, default=str)
        rec.updated_at = now

        # Also sync linked ExtractedDimension engineer review fields without touching original_text/original_value
        if rec.source_dim_id and rec.source_dim_id in dims_by_id:
            d = dims_by_id[rec.source_dim_id]
            d.parameter_description = rec.parameter_description
            d.measurement_system = rec.measurement_system
            d.manufacturing_process = rec.manufacturing_process
            d.feasibility_status = rec.measurement_feasibility
            d.engineer_comments = rec.measurement_comments

    db.commit()
    return sync_project_parameters(db, proj)


def _gdt_record_dict(r: GdtFeasibilityRecord) -> dict[str, Any]:
    datums = _loads(r.datums_json, [])
    interp = _loads(r.interpreted_value, {})
    return {
        "id": r.id,
        "characteristic_key": r.characteristic_key,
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


def _evaluate_non_gdt_symbol_control(
    ctrl: dict[str, Any],
    *,
    material_name: str = "",
    geom_type: str = "prismatic_milled",
) -> dict[str, Any]:
    """Build all 9 automated system columns for surface finish, size, hole, radius, chamfer & angle detections."""
    cat = str(ctrl.get("category") or "Size")
    ckey = str(ctrl.get("control_key") or "linear")
    tol_band = ctrl.get("tol_band_mm")
    raw = str(ctrl.get("raw") or "")
    insp_inst = str(ctrl.get("inspection") or recommend_instrument(feature_name=raw or ckey))
    is_rot = "turn" in (geom_type or "").lower()
    mat_low = (material_name or "").lower()
    is_tough = any(k in mat_low for k in ("stainless", "316", "304", "titanium", "inconel", "hardened", "tool steel"))

    if ckey == "surface_finish":
        ra_v = ctrl.get("ra_um")
        if ra_v is not None and ra_v <= 0.4:
            sys_st = "Verification Required"
            reason = f"Fine finish ({ra_v:g} µm) requires cylindrical/surface grinding or honing and stylus profilometer verification."
            proc = "Precision Grinding / Honing"
            mcap = "Grinding Ra 0.1–0.4 µm | Standard CNC Ra 0.8–3.2 µm"
        else:
            sys_st = "Yes"
            reason = f"Surface finish {raw} achievable on standard finish CNC pass; inspect via {insp_inst}."
            proc = "Finish CNC Turning / Milling"
            mcap = "Standard Finish CNC Pass (Ra 0.8–3.2 µm)"
        return {
            "system_achievable": sys_st,
            "system_reason": reason,
            "recommended_process": proc,
            "machine_capability": mcap,
            "tooling_fixture_notes": "Use sharp wiper/carbide finish insert, flood coolant, and vibration-damped clamping.",
            "inspection_instrument": insp_inst,
        }

    proc = "CNC Turning / Boring Center" if is_rot or ckey in ("diameter", "hole", "thread") else "3-Axis / 4-Axis CNC Machining Center"
    mcap = "Standard CNC (±0.015 mm) | Boring/Reaming (±0.008 mm)"
    if tol_band is None:
        return {
            "system_achievable": "Verification Required",
            "system_reason": f"Feature '{raw}' has no explicit ± tolerance; verify applicable general tolerance (ISO 2768) & gage resolution.",
            "recommended_process": proc,
            "machine_capability": mcap,
            "tooling_fixture_notes": "Rigid datum clamping; confirm general tolerance table from title block before production.",
            "inspection_instrument": insp_inst,
        }
    if tol_band <= 0.010:
        return {
            "system_achievable": "No" if is_tough else "Verification Required",
            "system_reason": f"Tight total tolerance band ({tol_band:g} mm) exceeds standard CNC repeatability (±0.015 mm); requires grinding/reaming & CMM/Air Gauge (10:1 GRR).",
            "recommended_process": "Precision Grinding / Jig Boring / Honing",
            "machine_capability": "Precision Grinding / Jig Boring (±0.003–0.005 mm)",
            "tooling_fixture_notes": "Zero-point rigid fixture with thermal soak and dedicated precision bore/air gauge.",
            "inspection_instrument": insp_inst,
        }
    if tol_band <= 0.030:
        return {
            "system_achievable": "Verification Required" if is_tough else "Yes",
            "system_reason": f"Total tolerance band ({tol_band:g} mm) achievable via finish boring/CNC pass under 10:1 gage verification ({insp_inst}).",
            "recommended_process": proc,
            "machine_capability": mcap,
            "tooling_fixture_notes": "Semi-finish + finish pass with calibrated tool offset verification.",
            "inspection_instrument": insp_inst,
        }
    return {
        "system_achievable": "Yes",
        "system_reason": f"Total tolerance band ({tol_band:g} mm) comfortably within standard CNC capability; inspect via {insp_inst}.",
        "recommended_process": proc,
        "machine_capability": mcap,
        "tooling_fixture_notes": "Standard CNC setup & first-off dimensional check.",
        "inspection_instrument": insp_inst,
    }


def _collect_real_gdt_controls(proj: DrawingProject) -> list[dict[str, Any]]:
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
    dims = [{"name": d.dimension_name, "value": d.dimension_value, "unit": d.unit, "original_text": d.original_text} for d in proj.dimensions]

    controls = extract_gdt_from_drawing_data(ocr_text, dimensions=dims)
    seen_raw = {str(c.get("raw") or "").strip().lower() for c in controls}

    # Merge Stage 1-5 ALL detected 2D symbols & measurements (GD&T FCFs, Surface Finishes, Holes/Spotfaces, Radii, Chamfers, Angles, Linear Tol)
    insp = _load_inspection_state(proj.id)
    validated = (insp or {}).get("validated") or {}
    insp_chars = list(validated.get("characteristics") or [])
    if not insp_chars and insp:
        # Fallback to report rows when characteristics absent
        for r in insp.get("rows") or []:
            if r.get("category") in ("datum", "note", "reference"):
                continue
            insp_chars.append({
                "cls": (
                    "gdt_frame" if str(r.get("type") or "").startswith("gdt")
                    else "surface_finish" if r.get("type") == "surface_finish"
                    else f"{r.get('type')}_dim" if r.get("type") in ("diameter", "radius", "chamfer", "angle", "linear")
                    else "linear_dim"
                ),
                "text": r.get("characteristic") or "",
                "original_value": r.get("original_value") or r.get("characteristic") or "",
                "unit": r.get("unit") or "mm",
                "parsed": {
                    "nominal": r.get("nominal"),
                    "tol_plus": r.get("tol_plus"),
                    "tol_minus": r.get("tol_minus"),
                    "min": r.get("min"),
                    "max": r.get("max"),
                    "unit": r.get("unit") or "mm",
                    "type": str(r.get("type") or "").split(":")[0],
                },
            })

    sheet_datums = sorted({
        str(dl.get("text") or dl.get("balloon") or "").strip().upper()
        for dl in (validated.get("datum_links") or [])
        if str(dl.get("text") or "").strip()
    })

    for it in insp_chars:
        cls_l = str(it.get("cls") or "").lower()
        p = it.get("parsed") or {}
        if p.get("is_reference") or p.get("kind") == "REFERENCE":
            continue
        raw = str(it.get("original_value") or it.get("raw_text") or it.get("text") or "").strip()
        if not raw or raw.lower() in seen_raw:
            continue

        if cls_l == "gdt_frame":
            seen_raw.add(raw.lower())
            parsed_fcf = parse_feature_control_frame(raw) or {}
            ckey = str(p.get("characteristic") or parsed_fcf.get("control_key") or "position").lower()
            val = p.get("value") if p.get("value") is not None else parsed_fcf.get("tolerance")
            datums = (
                list(p.get("datums") or [])
                or [x for x in (p.get("datum_primary"), p.get("datum_secondary"), p.get("datum_tertiary")) if x]
                or list(parsed_fcf.get("datums") or [])
            )
            controls.append({
                "raw": raw,
                "control_key": ckey,
                "name": parsed_fcf.get("name") or ckey.replace("_", " ").title(),
                "symbol": p.get("symbol") or parsed_fcf.get("symbol") or "⌖",
                "category": parsed_fcf.get("category") or (
                    "Form" if ckey in ("flatness", "straightness", "circularity", "cylindricity")
                    else "Orientation" if ckey in ("parallelism", "perpendicularity", "angularity")
                    else "Runout" if "runout" in ckey
                    else "Profile" if "profile" in ckey
                    else "Location"
                ),
                "tolerance": float(val) if val is not None else None,
                "modifier": p.get("material_condition") or parsed_fcf.get("modifier") or "RFS",
                "datums": datums,
                "diameter_zone": bool(p.get("diameter_zone") or "Ø" in raw or "⌀" in raw),
                "inspection": parsed_fcf.get("inspection") or recommend_instrument(gdt_type=ckey),
            })
            continue

        if cls_l == "surface_finish":
            seen_raw.add(raw.lower())
            param = str(p.get("parameter") or ("Rz" if "rz" in raw.lower() else "Ra"))
            val_sf = p.get("value") if p.get("value") is not None else p.get("roughness_ra")
            try:
                val_f = float(val_sf) if val_sf is not None else None
            except (TypeError, ValueError):
                val_f = None
            controls.append({
                "raw": raw,
                "is_non_gdt_symbol": True,
                "control_key": "surface_finish",
                "name": f"Surface Roughness ({param})",
                "symbol": "√",
                "category": "Surface Texture",
                "tolerance": val_f,
                "ra_um": val_f,
                "tolerance_zone_str": f"{param} ≤ {val_f:g} µm" if val_f is not None else raw,
                "modifier": "MAX",
                "datums": [],
                "inspection": "Surface Profilometer / Roughness Tester",
            })
            continue

        # Any other detected geometric / dimensional measurement or symbol (Ø, ⌴, ⌵, ↧, R, ∠, M-thread, ± tolerance, THICKNESS)
        has_symbol_or_tol = (
            cls_l in ("diameter_dim", "radius_dim", "chamfer_dim", "angle_dim")
            or p.get("tol_plus") is not None
            or p.get("tol_minus") is not None
            or p.get("depth") is not None
            or p.get("thru")
            or p.get("is_thickness")
            or p.get("thread_designation")
            or any(sym in raw for sym in ("Ø", "⌀", "ø", "⌴", "⌵", "↧", "↓", "°", "±", "R", "M"))
        )
        if not has_symbol_or_tol:
            continue

        seen_raw.add(raw.lower())
        unit = str(it.get("unit") or p.get("unit") or "mm")
        nom = p.get("nominal")
        tp = p.get("tol_plus")
        tm = p.get("tol_minus")
        p_note = str(p.get("note") or "").lower()
        band_mm = _tol_band_in_mm(nom, tp, tm, unit)

        if tp is not None and tm is not None:
            if abs(float(tp) - float(tm)) <= 1e-6:
                tol_z = f"±{float(tp):g} {unit}"
            else:
                tol_z = f"+{float(tp):g} / -{float(tm):g} {unit}"
        elif "MAX" in raw.upper() and nom is not None:
            tol_z = f"MAX {float(nom):g} {unit}"
        elif "MIN" in raw.upper() and nom is not None:
            tol_z = f"MIN {float(nom):g} {unit}"
        elif "general tolerance" in p_note and band_mm is not None:
            tol_z = f"±{band_mm / 2.0:g} mm (Gen Tol)"
        else:
            tol_z = "General / Unspecified"

        if p.get("thread_designation"):
            cat, sym, cname, ckey = "Thread / Size", "M", f"Thread {p['thread_designation']}", "thread"
        elif cls_l == "diameter_dim":
            if "spotface" in p_note or "SF" in raw.upper() or "⌴" in raw or "counterbore" in p_note or "CBORE" in raw.upper():
                cat, sym, cname, ckey = "Size / Hole", "⌴", "Spotface / Counterbore", "hole"
            elif "countersink" in p_note or "CSK" in raw.upper() or "⌵" in raw:
                cat, sym, cname, ckey = "Size / Hole", "⌵", "Countersink Hole", "hole"
            else:
                cat, sym, cname, ckey = "Size / Hole", "Ø", "Diameter / Bore", "diameter"
        elif cls_l == "radius_dim":
            cat, sym, cname, ckey = "Form / Edge", "R", "Corner / Fillet Radius", "radius"
        elif cls_l == "chamfer_dim":
            cat, sym, cname, ckey = "Form / Edge", "∠", "Edge Chamfer", "chamfer"
        elif cls_l == "angle_dim":
            cat, sym, cname, ckey = "Orientation / Angle", "∠", "Angular Tolerance", "angle"
        else:
            if p.get("depth") is not None or "↧" in raw or "↓" in raw or "DEEP" in raw.upper():
                cat, sym, cname, ckey = "Linear / Depth", "↧", "Feature Depth", "linear"
            elif p.get("is_thickness"):
                cat, sym, cname, ckey = "Linear Size", "↕", "Part Thickness", "linear"
            else:
                cat, sym, cname, ckey = "Linear Size", "↔", "Linear Feature Size", "linear"

        mod_str = "MAX" if "MAX" in raw.upper() else ("MIN" if "MIN" in raw.upper() else ("MMC" if "Ⓜ" in raw else "As Specified"))
        inst_str = recommend_instrument(feature_name=f"{cname} {raw}", tolerance_mm=band_mm)
        controls.append({
            "raw": raw,
            "is_non_gdt_symbol": True,
            "control_key": ckey,
            "name": cname,
            "symbol": sym,
            "category": cat,
            "tolerance": round(float(band_mm) / 2.0, 4) if band_mm is not None else None,
            "tol_band_mm": band_mm,
            "tolerance_zone_str": tol_z,
            "modifier": mod_str,
            "datums": sheet_datums if cat == "Orientation / Angle" and sheet_datums else [],
            "diameter_zone": cls_l == "diameter_dim",
            "inspection": inst_str,
        })

    # Also ensure surface finish & explicitly toleranced ExtractedDimensions appear even if Stage 1-5 state absent
    if notes_info.get("surface_finish"):
        sf_raw = str(notes_info["surface_finish"]).strip()
        if sf_raw and sf_raw.lower() not in seen_raw:
            seen_raw.add(sf_raw.lower())
            m_ra = re.search(r"(\d+(?:\.\d+)?)", sf_raw)
            val_f = float(m_ra.group(1)) if m_ra else None
            controls.append({
                "raw": sf_raw,
                "is_non_gdt_symbol": True,
                "control_key": "surface_finish",
                "name": "Surface Roughness",
                "symbol": "√",
                "category": "Surface Texture",
                "tolerance": val_f,
                "ra_um": val_f,
                "tolerance_zone_str": sf_raw,
                "modifier": "MAX",
                "datums": [],
                "inspection": "Surface Profilometer / Roughness Tester",
            })

    for d in proj.dimensions:
        orig_raw = str(d.original_value_str or d.original_text or "").strip()
        if not orig_raw or orig_raw.lower() in seen_raw:
            continue
        if not any(sym in orig_raw for sym in ("Ø", "±", "+", "R", "°", "M")):
            continue
        seen_raw.add(orig_raw.lower())
        band_mm = _tol_band_in_mm(d.dimension_value, None, None, d.unit or "mm")
        m_pm = re.search(r"±\s*(\d+(?:\.\d+)?)", orig_raw)
        m_as = re.search(r"\+\s*(\d+(?:\.\d+)?)\s*/\s*-\s*(\d+(?:\.\d+)?)", orig_raw)
        if m_pm:
            tol_v = float(m_pm.group(1))
            band_mm = tol_v * 2.0 * (25.4 if str(d.unit or "").lower() in ("in", "inch") else 1.0)
            tol_z = f"±{tol_v:g} {d.unit or 'mm'}"
        elif m_as:
            tp_v, tm_v = float(m_as.group(1)), float(m_as.group(2))
            band_mm = (tp_v + tm_v) * (25.4 if str(d.unit or "").lower() in ("in", "inch") else 1.0)
            tol_z = f"+{tp_v:g} / -{tm_v:g} {d.unit or 'mm'}"
        else:
            tol_z = "As Specified"
        controls.append({
            "raw": orig_raw,
            "is_non_gdt_symbol": True,
            "control_key": "diameter" if "Ø" in orig_raw or "dia" in (d.dimension_name or "").lower() else "linear",
            "name": d.parameter_description or (d.dimension_name or "Dimension").replace("_", " ").title(),
            "symbol": "Ø" if "Ø" in orig_raw else "↔",
            "category": "Size / Hole" if "Ø" in orig_raw else "Linear Size",
            "tolerance": round(band_mm / 2.0, 4) if band_mm is not None else None,
            "tol_band_mm": band_mm,
            "tolerance_zone_str": tol_z,
            "modifier": "As Specified",
            "datums": [],
            "inspection": recommend_instrument(feature_name=f"{d.dimension_name or ''} {orig_raw}", tolerance_mm=band_mm),
        })

    return controls


def sync_project_gdt_feasibility(db: Session, proj: DrawingProject) -> list[dict[str, Any]]:
    """Sync & evaluate GD&T and detected symbol/measurement characteristics against realistic capabilities."""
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

    records: list[GdtFeasibilityRecord] = []
    seen_keys: set[str] = set()
    for idx, ctrl in enumerate(controls, 1):
        raw = str(ctrl.get("raw") or ctrl.get("original_value") or f"{ctrl.get('name', 'gdt')}_{idx}").strip()
        ckey = f"{ctrl.get('control_key', 'gdt')}:{re.sub(r'[^A-Za-z0-9_.+-]+', '_', raw)[:60]}"
        if ckey in seen_keys:
            continue
        seen_keys.add(ckey)

        if ctrl.get("is_non_gdt_symbol"):
            eval_res = _evaluate_non_gdt_symbol_control(ctrl, material_name=mat, geom_type=geom_type)
            tol_zone = str(ctrl.get("tolerance_zone_str") or "Unspecified")
        else:
            eval_res = evaluate_gdt_characteristic_feasibility(
                ctrl,
                material_name=mat,
                geom_type=geom_type,
                part_envelope_mm=env_max,
                has_machine_records=True,
            )
            tol = ctrl.get("tolerance")
            dia_prefix = "Ø" if ctrl.get("diameter_zone") else ""
            tol_zone = f"{dia_prefix}{tol:g} mm" if tol is not None else "Unspecified"

        tol = ctrl.get("tolerance")
        rec = by_key.get(ckey)
        if rec is None:
            rec = GdtFeasibilityRecord(
                id=uuid.uuid4().hex[:16],
                drawing_id=proj.id,
                characteristic_key=ckey,
                category=str(ctrl.get("category") or "Location"),
                symbol=str(ctrl.get("symbol") or "⌖"),
                control_name=str(ctrl.get("name") or "Position"),
                original_value=raw[:255],
                interpreted_value=json.dumps({"tolerance": tol, "modifier": ctrl.get("modifier", "RFS"), "datums": ctrl.get("datums") or []}),
                tolerance_zone=tol_zone,
                modifier=str(ctrl.get("modifier") or "RFS"),
                datums_json=json.dumps(ctrl.get("datums") or []),
                inspection_instrument=eval_res["inspection_instrument"][:200],
                recommended_process=eval_res["recommended_process"][:200],
                machine_capability=eval_res["machine_capability"][:200],
                tooling_fixture_notes=eval_res["tooling_fixture_notes"],
                system_achievable=eval_res["system_achievable"],
                system_reason=eval_res["system_reason"],
                engineer_achievable="Pending Verification",
                engineer_comments="",
            )
            db.add(rec)
            by_key[ckey] = rec
        else:
            # Refresh all 9 automated system columns while NEVER overwriting original_value or engineer_achievable/comments!
            rec.category = str(ctrl.get("category") or rec.category)
            rec.symbol = str(ctrl.get("symbol") or rec.symbol)
            rec.control_name = str(ctrl.get("name") or rec.control_name)
            rec.tolerance_zone = tol_zone
            rec.modifier = str(ctrl.get("modifier") or rec.modifier)
            rec.datums_json = json.dumps(ctrl.get("datums") or [])
            rec.inspection_instrument = eval_res["inspection_instrument"][:200]
            rec.recommended_process = eval_res["recommended_process"][:200]
            rec.machine_capability = eval_res["machine_capability"][:200]
            rec.tooling_fixture_notes = eval_res["tooling_fixture_notes"]
            rec.system_achievable = eval_res["system_achievable"]
            rec.system_reason = eval_res["system_reason"]
        records.append(rec)

    # Preserve custom/engineer-reviewed rows; prune stale unreviewed auto-rows from older runs
    for k, rec in list(by_key.items()):
        if k not in seen_keys:
            if k.startswith("custom:") or rec.engineer_achievable != "Pending Verification" or bool((rec.engineer_comments or "").strip()):
                records.append(rec)
            else:
                db.delete(rec)

    db.commit()
    return [_gdt_record_dict(r) for r in records]


def add_and_evaluate_gdt_characteristic(db: Session, proj: DrawingProject, raw_text: str) -> dict[str, Any]:
    """Parse, evaluate and persist a user-added GD&T characteristic string."""
    raw = str(raw_text or "").strip()
    if not raw:
        raise ValueError("GD&T Feature Control Frame text is required")
    parsed = parse_feature_control_frame(raw) or {
        "raw": raw,
        "control_key": "custom",
        "name": raw[:40],
        "symbol": "⌖",
        "category": "Location",
        "tolerance": None,
        "modifier": "RFS",
        "datums": [],
        "diameter_zone": "Ø" in raw,
    }
    ckey = f"custom:{re.sub(r'[^A-Za-z0-9_.+-]+', '_', raw)[:60]}"
    existing = (
        db.query(GdtFeasibilityRecord)
        .filter(GdtFeasibilityRecord.drawing_id == proj.id, GdtFeasibilityRecord.characteristic_key == ckey)
        .first()
    )
    analysis = _loads(proj.analysis_json, {})
    mat = str((analysis.get("notes_info") or {}).get("material") or "")
    geom_type = str((analysis.get("intelligence") or {}).get("geometry_classification", {}).get("part_geometry_type") or "prismatic_milled")
    ev = evaluate_gdt_characteristic_feasibility(parsed, material_name=mat, geom_type=geom_type)
    tol = parsed.get("tolerance")
    dia_prefix = "Ø" if parsed.get("diameter_zone") else ""
    tol_zone = f"{dia_prefix}{tol:g} mm" if tol is not None else "Verification Required"
    if existing is None:
        rec = GdtFeasibilityRecord(
            id=uuid.uuid4().hex[:16],
            drawing_id=proj.id,
            characteristic_key=ckey,
            category=str(parsed.get("category") or "Location"),
            symbol=str(parsed.get("symbol") or "⌖"),
            control_name=str(parsed.get("name") or raw),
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
        return _gdt_record_dict(rec)
    return _gdt_record_dict(existing)


def update_gdt_feasibility_decisions(
    db: Session,
    proj: DrawingProject,
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Save Engineer's Yes/No/Pending selection and comments per GD&T characteristic."""
    sync_project_gdt_feasibility(db, proj)
    rows = db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.drawing_id == proj.id).all()
    by_id = {r.id: r for r in rows}
    by_key = {r.characteristic_key: r for r in rows}
    now = dt.datetime.utcnow()

    for d in decisions:
        rec = by_id.get(str(d.get("id") or "")) or by_key.get(str(d.get("characteristic_key") or ""))
        if not rec:
            continue
        # Only update engineer decision & comments; never overwrite original_value or system assessment!
        if "engineer_achievable" in d or "achievable" in d:
            rec.engineer_achievable = _norm_status(d.get("engineer_achievable", d.get("achievable")))
        if "engineer_comments" in d or "comments" in d:
            rec.engineer_comments = str(d.get("engineer_comments", d.get("comments")) or "")
        rec.updated_at = now

    db.commit()
    return sync_project_gdt_feasibility(db, proj)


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
            "Alloy grade, mechanical properties, and stock allowance verified.",
            "Yes" if has_mat else "Verification Required",
            f"Material: {notes_info['material']}" if has_mat else "Drawing material note missing — verify specification with client.",
        ),
    ]

    existing = db.query(TfcDecisionRecord).filter(TfcDecisionRecord.drawing_id == proj.id).all()
    by_key = {r.item_key: r for r in existing}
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
                sign_off_status="Pending Verification",
                signed_by="",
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
