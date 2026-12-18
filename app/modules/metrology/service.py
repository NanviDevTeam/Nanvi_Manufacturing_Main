"""Metrology workspace service: bridges Nanvi drawing parameters, instruments, calculations, NCR & audit trail."""
from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any
import uuid

from sqlalchemy.orm import Session

from app.db import (
    DrawingProject,
    MetrologyAuditEvent,
    MetrologyInstrument,
    MetrologyRecord,
    seed_default_metrology_instruments,
)
from app.modules.drawing_to_3d import feasibility_service
from .engine import (
    ENGINE_VERSION,
    analyze_drawing_halved_candidates,
    angle_between_vectors,
    circle_from_3_points,
    cmm_distance_2d,
    cmm_distance_3d,
    comparative_size_reading,
    conformity_decision,
    convert_unit,
    dec,
    depth_gauge_reading,
    dial_indicator_and_repeats,
    fmt_dec,
    gdt_true_position_2d,
    geometry_calculate,
    halved_center_tolerance_check,
    height_gauge_reading,
    map_instrument_to_method,
    micrometer_reading,
    normalize_unit,
    parse_cmm_csv_points,
    parse_spec_for_metrology,
    plane_flatness_signed,
    spc_statistics,
    tolerance_check,
    uncertainty_budget,
    vernier_reading,
)


def _loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not raw:
        return default
    try:
        return json.loads(str(raw))
    except Exception:
        return default


def _infer_drawing_standard_and_tol_class(analysis: dict[str, Any]) -> tuple[str, str, str]:
    """Detect standard profile (ISO_GPS / ASME_Y14_5), general tolerance class (f/m/c/v), and default unit."""
    notes_list = analysis.get("notes") or []
    notes_info = analysis.get("notes_info") or {}
    blob = " ".join([str(x) for x in notes_list] + [str(notes_info.get("general_tolerance") or ""), str(notes_info.get("standard") or "")]).lower()

    std_profile = "ASME_Y14_5" if ("asme" in blob or "y14.5" in blob or "ansi" in blob) else "ISO_GPS"

    tol_cls = "m"
    m = re.search(r"2768\s*[-–]\s*([fmcv])", blob)
    if m:
        tol_cls = m.group(1)
    elif "fine" in blob:
        tol_cls = "f"
    elif "coarse" in blob:
        tol_cls = "c"

    unit = normalize_unit(notes_info.get("unit") or analysis.get("unit") or "mm")
    return std_profile, tol_cls, unit


def instrument_to_dict(inst: MetrologyInstrument) -> dict[str, Any]:
    # Check calendar due date dynamically so overdue instruments are flagged automatically
    status = inst.calibration_status or "Calibrated"
    due = (inst.calibration_due_date or "").strip()
    is_overdue = False
    if due and re.match(r"^\d{4}-\d{2}-\d{2}$", due):
        try:
            due_d = dt.date.fromisoformat(due)
            if due_d < dt.date.today() and status.lower() == "calibrated":
                status = "Expired"
                is_overdue = True
        except ValueError:
            pass
    return {
        "id": inst.id,
        "instrument_code": inst.instrument_code,
        "instrument_type": inst.instrument_type,
        "make_model": inst.make_model,
        "serial_number": inst.serial_number,
        "resolution": inst.resolution,
        "measure_range": inst.measure_range,
        "unit": inst.unit,
        "calibration_due_date": due,
        "calibration_status": status,
        "is_overdue": is_overdue,
        "certificate_reference": inst.certificate_reference,
        "default_uncertainty": inst.default_uncertainty,
        "created_at": inst.created_at.isoformat() if inst.created_at else None,
    }


def list_instruments(db: Session) -> list[dict[str, Any]]:
    rows = db.query(MetrologyInstrument).order_by(MetrologyInstrument.instrument_code.asc()).all()
    if not rows:
        seed_default_metrology_instruments()
        rows = db.query(MetrologyInstrument).order_by(MetrologyInstrument.instrument_code.asc()).all()
    return [instrument_to_dict(r) for r in rows]


def upsert_instrument(db: Session, payload: dict[str, Any], actor: str = "system") -> dict[str, Any]:
    code = str(payload.get("instrument_code") or "").strip().upper()
    if not code:
        raise ValueError("instrument_code is required (e.g., VC-002)")
    itype = str(payload.get("instrument_type") or "vernier_caliper").strip().lower()
    existing = db.query(MetrologyInstrument).filter(MetrologyInstrument.instrument_code == code).first()
    old_snap = instrument_to_dict(existing) if existing else {}
    if existing is None:
        inst = MetrologyInstrument(
            id="inst_" + uuid.uuid4().hex[:10],
            instrument_code=code,
            instrument_type=itype,
            make_model=str(payload.get("make_model") or "").strip()[:160],
            serial_number=str(payload.get("serial_number") or "").strip()[:80],
            resolution=str(payload.get("resolution") or "0.01").strip()[:32],
            measure_range=str(payload.get("measure_range") or "").strip()[:80],
            unit=normalize_unit(payload.get("unit") or "mm"),
            calibration_due_date=str(payload.get("calibration_due_date") or "").strip()[:32],
            calibration_status=str(payload.get("calibration_status") or "Calibrated").strip()[:32],
            certificate_reference=str(payload.get("certificate_reference") or "").strip()[:120],
            default_uncertainty=str(payload.get("default_uncertainty") or "0.002").strip()[:32],
        )
        db.add(inst)
        action = "INSTRUMENT_CREATE"
    else:
        inst = existing
        inst.instrument_type = itype
        inst.make_model = str(payload.get("make_model") or inst.make_model).strip()[:160]
        inst.serial_number = str(payload.get("serial_number") or inst.serial_number).strip()[:80]
        inst.resolution = str(payload.get("resolution") or inst.resolution).strip()[:32]
        inst.measure_range = str(payload.get("measure_range") or inst.measure_range).strip()[:80]
        inst.unit = normalize_unit(payload.get("unit") or inst.unit)
        inst.calibration_due_date = str(payload.get("calibration_due_date") if payload.get("calibration_due_date") is not None else inst.calibration_due_date).strip()[:32]
        inst.calibration_status = str(payload.get("calibration_status") or inst.calibration_status).strip()[:32]
        inst.certificate_reference = str(payload.get("certificate_reference") if payload.get("certificate_reference") is not None else inst.certificate_reference).strip()[:120]
        inst.default_uncertainty = str(payload.get("default_uncertainty") or inst.default_uncertainty).strip()[:32]
        action = "INSTRUMENT_UPDATE"
    db.commit()
    new_snap = instrument_to_dict(inst)
    append_audit_event(db, drawing_id="", record_id=inst.id, actor=actor, action=action, old_value=old_snap, new_value=new_snap, reason=f"Instrument {code} saved")
    return new_snap


def append_audit_event(
    db: Session,
    *,
    drawing_id: str,
    record_id: str,
    actor: str,
    action: str,
    old_value: dict[str, Any] | None = None,
    new_value: dict[str, Any] | None = None,
    reason: str = "",
) -> dict[str, Any]:
    ev = MetrologyAuditEvent(
        id="maud_" + uuid.uuid4().hex[:12],
        drawing_id=str(drawing_id or ""),
        record_id=str(record_id or ""),
        actor=str(actor or "system")[:120],
        action=str(action or "EVENT")[:80],
        old_value_json=json.dumps(old_value or {}, default=str),
        new_value_json=json.dumps(new_value or {}, default=str),
        reason=str(reason or ""),
    )
    db.add(ev)
    db.commit()
    return audit_to_dict(ev)


def audit_to_dict(ev: MetrologyAuditEvent) -> dict[str, Any]:
    return {
        "id": ev.id,
        "drawing_id": ev.drawing_id,
        "record_id": ev.record_id,
        "actor": ev.actor,
        "action": ev.action,
        "old_value": _loads(ev.old_value_json, {}),
        "new_value": _loads(ev.new_value_json, {}),
        "reason": ev.reason,
        "created_at": ev.created_at.isoformat() if ev.created_at else None,
    }


def record_to_dict(rec: MetrologyRecord) -> dict[str, Any]:
    return {
        "id": rec.id,
        "drawing_id": rec.drawing_id,
        "characteristic_id": rec.characteristic_id,
        "balloon_number": rec.balloon_number,
        "feature_name": rec.feature_name,
        "original_spec": rec.original_spec,
        "standard_profile": rec.standard_profile,
        "method": rec.method,
        "instrument_id": rec.instrument_id,
        "instrument_code": rec.instrument_code,
        "calibration_status": rec.calibration_status,
        "operator": rec.operator,
        "lot_number": rec.lot_number,
        "temperature_c": rec.temperature_c,
        "unit": rec.unit,
        "nominal": rec.nominal,
        "upper_tol": rec.upper_tol,
        "lower_tol": rec.lower_tol,
        "lsl": rec.lsl,
        "usl": rec.usl,
        "raw_inputs": _loads(rec.raw_inputs_json, {}),
        "corrections": _loads(rec.corrections_json, {}),
        "observed_value": rec.observed_value,
        "corrected_value": rec.corrected_value,
        "deviation": rec.deviation,
        "uncertainty": _loads(rec.uncertainty_json, {}),
        "expanded_uncertainty": rec.expanded_uncertainty,
        "coverage_factor": rec.coverage_factor,
        "decision_rule": rec.decision_rule,
        "limit_check_status": rec.limit_check_status,
        "conformity_status": rec.conformity_status,
        "formula_id": rec.formula_id,
        "formula_version": rec.formula_version,
        "result_snapshot": _loads(rec.result_snapshot_json, {}),
        "ncr_required": bool(rec.ncr_required),
        "ncr_status": rec.ncr_status,
        "ncr_disposition": rec.ncr_disposition,
        "engineer_notes": rec.engineer_notes,
        "verified_by": rec.verified_by,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
        "updated_at": rec.updated_at.isoformat() if rec.updated_at else None,
    }


def get_project_metrology_workspace(db: Session, proj: DrawingProject) -> dict[str, Any]:
    """Assemble ALL applicable values from the uploaded drawing + saved metrology records + instruments."""
    analysis = _loads(proj.analysis_json, {})
    notes_info = analysis.get("notes_info") or {}
    std_profile, general_tol_cls, default_unit = _infer_drawing_standard_and_tol_class(analysis)

    params = feasibility_service.sync_project_parameters(db, proj)
    gdts = feasibility_service.sync_project_gdt_feasibility(db, proj)
    instruments = list_instruments(db)
    inst_by_type = {}
    for inst in instruments:
        inst_by_type.setdefault(inst["instrument_type"], inst)

    records = (
        db.query(MetrologyRecord)
        .filter(MetrologyRecord.drawing_id == proj.id)
        .order_by(MetrologyRecord.created_at.desc())
        .all()
    )
    record_dicts = [record_to_dict(r) for r in records]
    latest_by_char: dict[str, dict[str, Any]] = {}
    counts_by_char: dict[str, int] = {}
    for rd in record_dicts:
        cid = rd.get("characteristic_id") or ""
        if cid:
            counts_by_char[cid] = counts_by_char.get(cid, 0) + 1
            if cid not in latest_by_char:
                latest_by_char[cid] = rd

    # Build enriched applicable characteristics list
    applicable_chars: list[dict[str, Any]] = []
    for p in params:
        cat = str(p.get("category") or "linear").lower()
        if cat in ("note", "datum"):
            continue
        parsed = parse_spec_for_metrology(
            p.get("original_value") or "",
            p.get("interpreted_value") or {},
            default_unit=default_unit,
            general_tol_class=general_tol_cls,
        )
        ms_selected = (p.get("measurement_system") or "").strip()
        ms_suggested = ((p.get("internal_meta") or {}).get("suggested_measurement_system") or "").strip()
        inst_label = ms_selected or ms_suggested or "Vernier Caliper"
        method_hint = f"{inst_label} {p.get('parameter_description') or ''} {p.get('parameter_key') or ''}"
        method = map_instrument_to_method(method_hint, cat)
        matched_inst = inst_by_type.get(method) or (instruments[0] if instruments else None)

        feas_ok = str(p.get("measurement_feasibility") or "").lower() == "yes" or str(p.get("work_standard_status") or "").lower() == "yes"
        latest = latest_by_char.get(p["id"])
        raw_desc = str(p.get("parameter_description") or "").strip()
        if raw_desc:
            clean_feat = raw_desc
        elif cat.startswith("gdt:"):
            clean_feat = cat.split(":", 1)[1].replace("_", " ").title()
        elif cat.startswith("gdt_"):
            clean_feat = cat[4:].replace("_", " ").title()
        elif cat == "surface_finish":
            clean_feat = "Surface Roughness"
        elif cat == "linear":
            clean_feat = "Linear Dimension"
        elif cat in ("diameter", "radius", "angle", "chamfer", "thread", "fillet"):
            clean_feat = cat.title()
        else:
            pkey = str(p.get("parameter_key") or "").strip()
            clean_feat = f"Characteristic #{p['serial_number']}" if (not pkey or pkey.startswith(("boc_", "dim_"))) else pkey.replace("_", " ").title()
        applicable_chars.append({
            "id": p["id"],
            "serial_number": p["serial_number"],
            "balloon_number": p.get("balloon_number") or str(p["serial_number"]),
            "parameter_key": p["parameter_key"],
            "feature_name": clean_feat,
            "category": cat,
            "original_value": p.get("original_value") or "",
            "nominal": parsed["nominal"],
            "upper_deviation": parsed["upper_deviation"],
            "lower_deviation": parsed["lower_deviation"],
            "lsl": parsed["lsl"],
            "usl": parsed["usl"],
            "tolerance_width": parsed["tolerance_width"],
            "required_gauge_resolution_10to1": parsed["required_gauge_resolution_10to1"],
            "unit": parsed["unit"],
            "tolerance_source": parsed["tolerance_source"],
            "requires_engineer_confirmation": parsed["requires_engineer_confirmation"],
            "characteristic_verified": feas_ok,
            "measurement_system": inst_label,
            "recommended_method": method,
            "recommended_instrument_id": matched_inst["id"] if matched_inst else "",
            "recommended_instrument_code": matched_inst["instrument_code"] if matched_inst else "",
            "recommended_uncertainty": matched_inst["default_uncertainty"] if matched_inst else "0.002",
            "measurement_count": counts_by_char.get(p["id"], 0),
            "latest_record": latest,
        })

    # Map GD&T controls so Step 10 GD&T True Position / Runout / Flatness calculators can load them in 1 click
    applicable_gdt: list[dict[str, Any]] = []
    for g in gdts:
        tol_raw = str(g.get("tolerance_zone") or "")
        m_num = re.search(r"([0-9]+(?:\.[0-9]+)?)", tol_raw)
        tol_num = m_num.group(1) if m_num else ""
        datums = g.get("datums") or []
        applicable_gdt.append({
            "id": g["id"],
            "symbol": g.get("symbol") or "",
            "control_name": g.get("name") or g.get("control_name") or "",
            "category": g.get("category") or "",
            "original_value": g.get("original_value") or "",
            "tolerance_zone": tol_raw,
            "tolerance_numeric": tol_num,
            "modifier": g.get("modifier") or "RFS",
            "datums": datums,
            "datum_reference_frame": " | ".join(datums) if datums else "",
            "inspection_instrument": g.get("inspection_instrument") or "CMM",
            "engineer_achievable": g.get("engineer_achievable") or "Pending Verification",
        })

    # Summary KPIs
    pass_cnt = sum(1 for r in record_dicts if r["conformity_status"] == "PASS")
    review_cnt = sum(1 for r in record_dicts if r["conformity_status"] == "REVIEW_REQUIRED")
    fail_cnt = sum(1 for r in record_dicts if r["conformity_status"] == "FAIL")
    ncr_open = sum(1 for r in record_dicts if r["ncr_required"] and r["ncr_status"] not in ("Closed", "Approved"))
    evaluated_chars = len(latest_by_char)

    audits = (
        db.query(MetrologyAuditEvent)
        .filter((MetrologyAuditEvent.drawing_id == proj.id) | (MetrologyAuditEvent.drawing_id == ""))
        .order_by(MetrologyAuditEvent.created_at.desc())
        .limit(80)
        .all()
    )

    halved_analysis = analyze_drawing_halved_candidates(applicable_chars)

    return {
        "engine_version": ENGINE_VERSION,
        "project": {
            "id": proj.id,
            "drawing_name": proj.drawing_name,
            "file_type": proj.file_type,
            "material": notes_info.get("material") or "Unspecified",
            "general_tolerance": notes_info.get("general_tolerance") or f"ISO 2768-{general_tol_cls}",
            "standard_profile": std_profile,
            "default_unit": default_unit,
            "reference_temperature_c": "20.0",
        },
        "summary": {
            "applicable_characteristics": len(applicable_chars),
            "evaluated_characteristics": evaluated_chars,
            "gdt_controls": len(applicable_gdt),
            "total_records": len(record_dicts),
            "pass_count": pass_cnt,
            "review_count": review_cnt,
            "fail_count": fail_cnt,
            "ncr_open_count": ncr_open,
            "halved_pair_conflicts": halved_analysis["summary"]["pair_conflicts"],
            "halved_unilateral_risks": halved_analysis["summary"]["unilateral_shift_risks"],
        },
        "characteristics": applicable_chars,
        "gdt_controls": applicable_gdt,
        "halved_analysis": halved_analysis,
        "instruments": instruments,
        "records": record_dicts,
        "audit_events": [audit_to_dict(a) for a in audits],
    }


def evaluate_measurement_payload(db: Session, payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministic calculation orchestrator for instrument + tolerance + uncertainty + conformity decision."""
    method = str(payload.get("method") or "manual").strip().lower()
    unit = normalize_unit(payload.get("unit") or "mm")
    actual_unit = payload.get("actual_unit")
    allow_convert = bool(payload.get("allow_unit_conversion", False))

    # Resolve instrument metadata if selected
    inst_info = None
    inst_id = str(payload.get("instrument_id") or "").strip()
    if inst_id:
        inst_row = db.get(MetrologyInstrument, inst_id) or db.query(MetrologyInstrument).filter(MetrologyInstrument.instrument_code == inst_id).first()
        if inst_row:
            inst_info = instrument_to_dict(inst_row)

    cal_status = str(payload.get("calibration_status") or (inst_info["calibration_status"] if inst_info else "Calibrated"))
    inst_res = None
    observed_val = None
    corrected_val = None
    raw_inputs: dict[str, Any] = {}
    corrections: dict[str, Any] = {}
    formula_id = "CALC-TOL-001"

    # 1. Execute instrument calculation (if applicable)
    if method == "vernier_caliper":
        inst_res = vernier_reading(
            main_scale=payload.get("main_scale"),
            aligned_divisions=payload.get("aligned_divisions", 0),
            least_count=payload.get("least_count", "0.02"),
            zero_error=payload.get("zero_error", 0),
            calibration_correction=payload.get("calibration_correction", 0),
            unit=unit,
            digital_reading=payload.get("digital_reading"),
        )
        observed_val, corrected_val = inst_res["observed"], inst_res["corrected"]
        raw_inputs, corrections, formula_id = inst_res["raw_inputs"], inst_res["corrections"], inst_res["formula_id"]

    elif method == "micrometer":
        inst_res = micrometer_reading(
            sleeve=payload.get("sleeve"),
            thimble_divisions=payload.get("thimble_divisions", 0),
            least_count=payload.get("least_count", "0.01"),
            zero_error=payload.get("zero_error", 0),
            calibration_correction=payload.get("calibration_correction", 0),
            unit=unit,
            digital_reading=payload.get("digital_reading"),
        )
        observed_val, corrected_val = inst_res["observed"], inst_res["corrected"]
        raw_inputs, corrections, formula_id = inst_res["raw_inputs"], inst_res["corrections"], inst_res["formula_id"]

    elif method == "height_gauge":
        inst_res = height_gauge_reading(
            indicated_height=payload.get("indicated_height"),
            correction=payload.get("calibration_correction", payload.get("correction", 0)),
            mode=str(payload.get("height_mode") or "direct"),
            reference_height=payload.get("reference_height"),
            reference_reading=payload.get("reference_reading"),
            master_value=payload.get("master_value"),
            instrument_master_value=payload.get("instrument_master_value"),
            unit=unit,
        )
        observed_val, corrected_val = inst_res["observed"], inst_res["corrected"]
        raw_inputs, corrections, formula_id = inst_res["raw_inputs"], inst_res["corrections"], inst_res["formula_id"]

    elif method in ("bore_gauge", "comparator"):
        inst_res = comparative_size_reading(
            master_size=payload.get("master_size"),
            master_indication=payload.get("master_indication", 0),
            workpiece_indication=payload.get("workpiece_indication"),
            sign_convention=int(payload.get("sign_convention", 1)),
            calibration_correction=payload.get("calibration_correction", 0),
            instrument_type=method,
            unit=unit,
        )
        observed_val, corrected_val = inst_res["observed"], inst_res["corrected"]
        raw_inputs, corrections, formula_id = inst_res["raw_inputs"], inst_res["corrections"], inst_res["formula_id"]

    elif method == "depth_gauge":
        inst_res = depth_gauge_reading(
            indicated_depth=payload.get("indicated_depth"),
            correction=payload.get("calibration_correction", payload.get("correction", 0)),
            unit=unit,
        )
        observed_val, corrected_val = inst_res["observed"], inst_res["corrected"]
        raw_inputs, corrections, formula_id = inst_res["raw_inputs"], inst_res["corrections"], inst_res["formula_id"]

    elif method == "dial_indicator":
        raw_list = payload.get("readings")
        if isinstance(raw_list, str):
            raw_list = [x.strip() for x in re.split(r"[,;\s]+", raw_list) if x.strip()]
        inst_res = dial_indicator_and_repeats(
            readings=raw_list or [],
            reference_reading=payload.get("reference_reading"),
            calibration_correction=payload.get("calibration_correction", 0),
            unit=unit,
        )
        use_metric = str(payload.get("dial_eval_target") or "mean").lower()
        observed_val = inst_res["tir"] if (use_metric == "tir" and inst_res["tir"] is not None) else inst_res["mean_raw"]
        corrected_val = inst_res["tir"] if (use_metric == "tir" and inst_res["tir"] is not None) else inst_res["mean_corrected"]
        raw_inputs = {"readings": inst_res["raw_readings"], "reference_reading": payload.get("reference_reading"), "eval_target": use_metric}
        corrections = inst_res["corrections"]
        formula_id = inst_res["formula_id"]

    else:
        # Direct manual / CMM / repeated readings entry
        raw_list = payload.get("readings")
        if isinstance(raw_list, str) and raw_list.strip():
            raw_list = [x.strip() for x in re.split(r"[,;\s]+", raw_list) if x.strip()]
        cc = dec(payload.get("calibration_correction", 0), "calibration_correction")
        if isinstance(raw_list, list) and len(raw_list) > 0:
            inst_res = dial_indicator_and_repeats(raw_list, calibration_correction=cc, unit=unit)
            observed_val = inst_res["mean_raw"]
            corrected_val = inst_res["mean_corrected"]
            raw_inputs = {"mode": "repeated_manual", "readings": inst_res["raw_readings"]}
            corrections = {"calibration_correction": str(cc)}
            formula_id = "CALC-INS-REPEAT"
        else:
            raw_val = dec(payload.get("actual"), "actual")
            observed_val = str(raw_val)
            corrected_val = str(raw_val + cc)
            raw_inputs = {"mode": method, "raw_reading": str(raw_val)}
            corrections = {"calibration_correction": str(cc)}
            formula_id = "CALC-TOL-001"

    # 2. Uncertainty budget calculation
    unc_components = payload.get("uncertainty_components")
    k_val = payload.get("coverage_factor", 2)
    unc_result = None
    if isinstance(unc_components, list) and len(unc_components) > 0:
        unc_result = uncertainty_budget(unc_components, coverage_factor=k_val, unit=unit)
        expanded_u = unc_result["expanded_uncertainty"]
    elif payload.get("expanded_uncertainty") not in (None, ""):
        eu_d = dec(payload.get("expanded_uncertainty"), "expanded_uncertainty")
        expanded_u = str(eu_d)
        unc_result = {
            "formula_id": "CALC-UNC-DIRECT",
            "formula_version": ENGINE_VERSION,
            "unit": unit,
            "components": [{"name": "direct_expanded_U", "value": str(eu_d / dec(k_val, "coverage_factor"))}],
            "combined_standard_uncertainty": str(eu_d / dec(k_val, "coverage_factor")),
            "coverage_factor": str(dec(k_val)),
            "expanded_uncertainty": str(eu_d),
            "display_U": fmt_dec(eu_d, 4),
        }
    else:
        expanded_u = "0"

    # 3. Tolerance & deviation check (if nominal & tolerances provided)
    tol_result = None
    dec_result = None
    halved_result = None
    if payload.get("nominal") not in (None, "") and payload.get("upper_tol") not in (None, "") and payload.get("lower_tol") not in (None, ""):
        signed_mode = bool(payload.get("signed_mode", True))
        use_halved = bool(payload.get("halved_mode", False))
        eval_nom = payload.get("nominal")
        eval_ut = payload.get("upper_tol")
        eval_lt = payload.get("lower_tol")
        if use_halved:
            halved_result = halved_center_tolerance_check(
                full_nominal=payload.get("nominal"),
                full_upper_tol=payload.get("upper_tol"),
                full_lower_tol=payload.get("lower_tol"),
                signed_mode=signed_mode,
                split_factor=payload.get("split_factor", 2),
                measured_half=corrected_val,
                unit=unit,
            )
            eval_nom = halved_result["half_exact"]["nominal"]
            eval_ut = halved_result["half_exact"]["upper_dev"]
            eval_lt = halved_result["half_exact"]["lower_dev"]
            signed_mode = True
        tol_result = tolerance_check(
            nominal=eval_nom,
            upper_tol=eval_ut,
            lower_tol=eval_lt,
            actual=corrected_val,
            signed_mode=signed_mode,
            unit=unit,
            actual_unit=actual_unit,
            allow_unit_conversion=allow_convert,
        )
        # Update corrected_val to converted canonical unit if conversion happened
        if tol_result.get("unit_conversion"):
            corrected_val = tol_result["actual"]
        dec_result = conformity_decision(
            actual=corrected_val,
            lsl=tol_result["lsl"],
            usl=tol_result["usl"],
            expanded_u=expanded_u,
            rule=str(payload.get("decision_rule") or "guard_band"),
            guard_band_multiplier=payload.get("guard_band_multiplier", 1),
            calibration_status=cal_status,
            characteristic_verified=bool(payload.get("characteristic_verified", True)),
            unit=unit,
        )

    return {
        "engine_version": ENGINE_VERSION,
        "formula_id": formula_id,
        "method": method,
        "unit": unit,
        "instrument": inst_info,
        "calibration_status": cal_status,
        "raw_inputs": raw_inputs,
        "corrections": corrections,
        "observed_value": observed_val,
        "corrected_value": corrected_val,
        "display_observed": fmt_dec(observed_val, 4) if observed_val is not None else None,
        "display_corrected": fmt_dec(corrected_val, 4) if corrected_val is not None else None,
        "instrument_result": inst_res,
        "tolerance_result": tol_result,
        "halved_result": halved_result,
        "uncertainty_result": unc_result,
        "decision_result": dec_result,
    }


def save_measurement_record(
    db: Session,
    proj: DrawingProject,
    payload: dict[str, Any],
    *,
    actor: str = "engineer",
) -> dict[str, Any]:
    """Run deterministic calculation and persist a traceable MetrologyRecord + audit event."""
    calc = evaluate_measurement_payload(db, payload)
    tol = calc.get("tolerance_result") or {}
    dec_res = calc.get("decision_result") or {}
    inst = calc.get("instrument") or {}
    conf_status = dec_res.get("conformity_status") or ("NOT_EVALUATED" if not tol else "REVIEW_REQUIRED")
    ncr_needed = conf_status in ("FAIL", "REVIEW_REQUIRED")

    rec = MetrologyRecord(
        id="mrec_" + uuid.uuid4().hex[:12],
        drawing_id=proj.id,
        characteristic_id=str(payload.get("characteristic_id") or "")[:64],
        balloon_number=str(payload.get("balloon_number") or "")[:32],
        feature_name=str(payload.get("feature_name") or "Characteristic")[:200],
        original_spec=str(payload.get("original_spec") or "")[:255],
        standard_profile=str(payload.get("standard_profile") or "ISO_GPS")[:40],
        method=calc["method"][:40],
        instrument_id=str(inst.get("id") or payload.get("instrument_id") or "")[:64],
        instrument_code=str(inst.get("instrument_code") or payload.get("instrument_code") or "MANUAL")[:64],
        calibration_status=str(calc["calibration_status"])[:40],
        operator=str(payload.get("operator") or actor)[:120],
        lot_number=str(payload.get("lot_number") or "")[:80],
        temperature_c=str(payload.get("temperature_c") or "20.0")[:24],
        unit=calc["unit"][:16],
        nominal=str(tol.get("nominal") or payload.get("nominal") or "")[:48],
        upper_tol=str(tol.get("upper_tol") or payload.get("upper_tol") or "")[:48],
        lower_tol=str(tol.get("lower_tol") or payload.get("lower_tol") or "")[:48],
        lsl=str(tol.get("lsl") or "")[:48],
        usl=str(tol.get("usl") or "")[:48],
        raw_inputs_json=json.dumps(calc["raw_inputs"], default=str),
        corrections_json=json.dumps(calc["corrections"], default=str),
        observed_value=str(calc["observed_value"] or "")[:48],
        corrected_value=str(calc["corrected_value"] or "")[:48],
        deviation=str(tol.get("deviation") or "")[:48],
        uncertainty_json=json.dumps(calc.get("uncertainty_result") or {}, default=str),
        expanded_uncertainty=str((calc.get("uncertainty_result") or {}).get("expanded_uncertainty") or "0")[:48],
        coverage_factor=str((calc.get("uncertainty_result") or {}).get("coverage_factor") or payload.get("coverage_factor") or "2")[:16],
        decision_rule=str(dec_res.get("rule") or payload.get("decision_rule") or "guard_band")[:40],
        limit_check_status=str(tol.get("limit_check_status") or "NOT_EVALUATED")[:40],
        conformity_status=conf_status[:40],
        formula_id=str(calc["formula_id"])[:48],
        formula_version=ENGINE_VERSION,
        result_snapshot_json=json.dumps(calc, default=str),
        ncr_required=ncr_needed,
        ncr_status="Open" if conf_status == "FAIL" else ("Pending Review" if conf_status == "REVIEW_REQUIRED" else "None"),
        ncr_disposition="",
        engineer_notes=str(payload.get("engineer_notes") or ""),
        verified_by=actor if payload.get("characteristic_verified", True) else "",
    )
    db.add(rec)
    db.commit()
    rec_dict = record_to_dict(rec)
    append_audit_event(
        db,
        drawing_id=proj.id,
        record_id=rec.id,
        actor=actor,
        action="RECORD_CREATED",
        old_value={},
        new_value={
            "balloon": rec.balloon_number,
            "feature": rec.feature_name,
            "corrected_value": rec.corrected_value,
            "conformity_status": rec.conformity_status,
            "formula_id": rec.formula_id,
        },
        reason=f"Evaluated {rec.feature_name} ({rec.method}) -> {rec.conformity_status}",
    )
    return {"record": rec_dict, "calculation": calc}


def update_record_ncr(
    db: Session,
    proj: DrawingProject,
    record_id: str,
    *,
    ncr_status: str | None = None,
    ncr_disposition: str | None = None,
    engineer_notes: str | None = None,
    actor: str = "engineer",
) -> dict[str, Any]:
    rec = db.query(MetrologyRecord).filter(MetrologyRecord.id == record_id, MetrologyRecord.drawing_id == proj.id).first()
    if not rec:
        raise ValueError("Metrology record not found")
    old_snap = {
        "ncr_status": rec.ncr_status,
        "ncr_disposition": rec.ncr_disposition,
        "engineer_notes": rec.engineer_notes,
    }
    if ncr_status is not None:
        rec.ncr_status = str(ncr_status).strip()[:40]
    if ncr_disposition is not None:
        rec.ncr_disposition = str(ncr_disposition).strip()
    if engineer_notes is not None:
        rec.engineer_notes = str(engineer_notes).strip()
    rec.verified_by = actor
    rec.updated_at = dt.datetime.utcnow()
    db.commit()
    new_snap = {
        "ncr_status": rec.ncr_status,
        "ncr_disposition": rec.ncr_disposition,
        "engineer_notes": rec.engineer_notes,
    }
    append_audit_event(
        db,
        drawing_id=proj.id,
        record_id=rec.id,
        actor=actor,
        action="NCR_DISPOSITION_UPDATED",
        old_value=old_snap,
        new_value=new_snap,
        reason=f"NCR updated to '{rec.ncr_status}' by {actor}",
    )
    return record_to_dict(rec)


def delete_measurement_record(db: Session, proj: DrawingProject, record_id: str, *, actor: str = "engineer") -> bool:
    rec = db.query(MetrologyRecord).filter(MetrologyRecord.id == record_id, MetrologyRecord.drawing_id == proj.id).first()
    if not rec:
        return False
    snap = {"balloon": rec.balloon_number, "feature": rec.feature_name, "corrected_value": rec.corrected_value, "conformity_status": rec.conformity_status}
    db.delete(rec)
    db.commit()
    append_audit_event(
        db,
        drawing_id=proj.id,
        record_id=record_id,
        actor=actor,
        action="RECORD_DELETED",
        old_value=snap,
        new_value={},
        reason=f"Record deleted by {actor}",
    )
    return True


def run_cmm_or_geometry_calc(payload: dict[str, Any]) -> dict[str, Any]:
    """Unified stateless runner for CMM, Geometry, GD&T Position, Unit Conversion, Uncertainty, and SPC."""
    category = str(payload.get("category") or "").strip().lower()
    unit = normalize_unit(payload.get("unit") or "mm")

    if category == "unit_convert":
        return convert_unit(payload.get("value"), payload.get("from_unit", "mm"), payload.get("to_unit", "in"))
    if category == "cmm_2d":
        return cmm_distance_2d(payload.get("p1") or [], payload.get("p2") or [], unit=unit)
    if category == "cmm_3d":
        return cmm_distance_3d(payload.get("p1") or [], payload.get("p2") or [], unit=unit)
    if category == "cmm_angle":
        return angle_between_vectors(payload.get("v1") or [], payload.get("v2") or [])
    if category == "cmm_circle3":
        return circle_from_3_points(payload.get("p1") or [], payload.get("p2") or [], payload.get("p3") or [], unit=unit)
    if category == "cmm_flatness":
        dists = payload.get("signed_distances")
        if isinstance(dists, str):
            dists = [x.strip() for x in re.split(r"[,;\s]+", dists) if x.strip()]
        return plane_flatness_signed(dists or [], unit=unit)
    if category == "cmm_csv":
        return parse_cmm_csv_points(str(payload.get("csv_text") or ""), unit=unit)
    if category == "geometry":
        return geometry_calculate(str(payload.get("kind") or ""), payload.get("params") or payload, unit=unit)
    if category == "gdt_position":
        return gdt_true_position_2d(
            dx=payload.get("dx"),
            dy=payload.get("dy"),
            position_tolerance=payload.get("position_tolerance"),
            modifier=str(payload.get("modifier") or "RFS"),
            feature_type=str(payload.get("feature_type") or "hole"),
            actual_feature_size=payload.get("actual_feature_size"),
            mmc_size=payload.get("mmc_size"),
            lmc_size=payload.get("lmc_size"),
            datum_reference_frame=str(payload.get("datum_reference_frame") or ""),
            standard_profile=str(payload.get("standard_profile") or "ASME_Y14_5"),
            unit=unit,
        )
    if category == "uncertainty":
        comps = payload.get("components")
        if isinstance(comps, str):
            comps = [x.strip() for x in re.split(r"[,;\s]+", comps) if x.strip()]
        return uncertainty_budget(comps or [], coverage_factor=payload.get("coverage_factor", 2), unit=unit)
    if category == "spc":
        rds = payload.get("readings")
        if isinstance(rds, str):
            rds = [x.strip() for x in re.split(r"[,;\s]+", rds) if x.strip()]
        return spc_statistics(rds or [], usl=payload.get("usl"), lsl=payload.get("lsl"), unit=unit, bins=int(payload.get("bins") or 8))
    if category == "halved_center":
        return halved_center_tolerance_check(
            full_nominal=payload.get("full_nominal"),
            full_upper_tol=payload.get("full_upper_tol"),
            full_lower_tol=payload.get("full_lower_tol"),
            signed_mode=bool(payload.get("signed_mode", True)),
            split_factor=payload.get("split_factor", 2),
            proposed_half_nominal=payload.get("proposed_half_nominal"),
            proposed_half_upper_tol=payload.get("proposed_half_upper_tol"),
            proposed_half_lower_tol=payload.get("proposed_half_lower_tol"),
            measured_half=payload.get("measured_half"),
            measured_left=payload.get("measured_left"),
            measured_right=payload.get("measured_right"),
            unit=unit,
        )

    raise ValueError(f"Unsupported calculation category: {category!r}")
