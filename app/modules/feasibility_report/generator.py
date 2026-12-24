"""Automatic EG-F-01 Manufacturing, Measurement & Material Feasibility Report generator & store."""
from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from sqlalchemy.orm import Session

from app.db import (
    DATA_DIR,
    DrawingParameter,
    DrawingProject,
    GdtFeasibilityRecord,
    MetrologyInstrument,
    MetrologyRecord,
    TfcDecisionRecord,
    User,
)
from app.modules.drawing_to_3d.feasibility_service import (
    _load_inspection_state,
    _tol_band_in_mm,
    sync_project_gdt_feasibility,
    sync_project_parameters,
)
from app.modules.metrology.engine import map_instrument_to_method, spc_statistics
from app.modules.quotations.prefill import extract_diagram_prefill
from app.modules.quotations.routes import store as quotation_store

DB_PATH = DATA_DIR / "nanvi.db"


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS egf01_reports (
                project_id TEXT PRIMARY KEY,
                report_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        with conn:
            yield conn
    finally:
        conn.close()


def _map_mfg_feasibility(status: Any) -> str:
    s = str(status or "").strip().lower()
    if s in ("yes", "y", "achievable", "feasible", "pass", "approved"):
        return "YES"
    if s in ("no", "n", "not achievable", "not feasible", "fail", "rejected"):
        return "NO"
    return ""


def _map_meas_feasibility(status: Any) -> str:
    s = str(status or "").strip().lower()
    if s in ("yes", "y", "achievable", "feasible", "pass", "approved"):
        return "Y"
    if s in ("no", "n", "not achievable", "not feasible", "fail", "rejected"):
        return "N"
    return ""


def _infer_machine_from_process(user_proc: str) -> str:
    """Derive a clean machine name ONLY from a user-selected manufacturing process."""
    p = str(user_proc or "").strip()
    if not p or p == "-":
        return ""
    low = p.lower()
    if "laser" in low or "mark" in low or "engrave" in low:
        return "Laser"
    if "waterjet" in low:
        return "Waterjet"
    if "heat treat" in low or "harden" in low or "anneal" in low or "carburiz" in low or "nitrid" in low:
        return "Furnace"
    if "coat" in low or "plat" in low or "anodiz" in low or "zinc" in low or "paint" in low or "passivat" in low:
        return "O/S"
    if "edm" in low:
        return "Wire EDM" if "wire" in low else "Sinker EDM"
    if "hon" in low or "lapp" in low:
        return "Honing Machine"
    if "grind" in low:
        return "CNC Grinder"
    if "hob" in low or "gear" in low:
        return "Gear Hobber"
    if "broach" in low or "slot" in low:
        return "Broaching Machine"
    if "bend" in low or "stamp" in low or "press" in low:
        return "Press / Brake"
    if "cast" in low:
        return "Die / Sand Casting"
    if "forg" in low:
        return "Forging Press"
    if "deburr" in low:
        return "Manual / Bench"
    if "manual" in low or "conventional" in low:
        if "turn" in low or "lathe" in low:
            return "Conventional Lathe"
        return "Conventional Mill"
    if "5-axis" in low or "5 axis" in low:
        return "5-Axis VMC"
    if "4-axis" in low or "4 axis" in low:
        return "4-Axis VMC"
    if "turn" in low or "lathe" in low or "single-point" in low:
        return "CNC Turning"
    if "mill" in low or "vmc" in low or "drill" in low or "tap" in low or "ream" in low or "bor" in low:
        return "VMC"
    return ""


def _match_metrology_instrument(
    inst_text: str,
    instruments: list[MetrologyInstrument],
) -> MetrologyInstrument | None:
    """Match a user-entered Measurement System string to a calibrated MetrologyInstrument record."""
    txt = str(inst_text or "").strip()
    if not txt or not instruments:
        return None
    low = txt.lower()
    # 1. Direct code or make/model match
    for inst in instruments:
        code = str(inst.instrument_code or "").strip().lower()
        mm = str(inst.make_model or "").strip().lower()
        if code and (code == low or code in low):
            return inst
        if mm and (mm in low or low in mm):
            return inst
    # 2. Instrument-type keyword match (aligned with Step 10 Metrology types)
    target_type = ""
    if "cmm" in low or "coordinate measuring" in low:
        target_type = "cmm"
    elif "bore" in low and ("gauge" in low or "gage" in low or "micrometer" in low):
        target_type = "bore_gauge"
    elif "micrometer" in low:
        target_type = "micrometer"
    elif "height" in low:
        target_type = "height_gauge"
    elif "dial" in low or "dti" in low or "indicator" in low or "v-block" in low:
        target_type = "dial_indicator"
    elif "caliper" in low or "vernier" in low:
        target_type = "vernier_caliper"
    if target_type:
        for inst in instruments:
            if str(inst.instrument_type or "").strip().lower() == target_type:
                return inst
    return None


def _infer_least_count_from_instrument(
    inst_text: str,
    matched_inst: MetrologyInstrument | None = None,
) -> str:
    """Derive Least Count strictly from matched calibrated instrument or user-entered instrument name."""
    if matched_inst is not None and str(matched_inst.resolution or "").strip():
        return str(matched_inst.resolution).strip()
    txt = str(inst_text or "").strip()
    if not txt or txt == "-":
        return ""
    # Explicit resolution in user text, e.g., "Outside Micrometer (0.001 mm)"
    m_res = re.search(r"\b(0\.\d{1,4})\s*(?:mm|µm|um)?\b", txt, re.I)
    if m_res:
        return m_res.group(1)
    low = txt.lower()
    if any(k in low for k in ("pin gauge", "plug gauge", "ring gauge", "snap gauge", "thread plug", "thread ring", "radius gauge", "chamfer gauge", "go / no-go", "go/no-go", "visual", "t.c", "report")):
        return "-"
    if any(k in low for k in ("cmm", "coordinate measuring")):
        return "0.0005"
    if any(k in low for k in ("micrometer", "bore gauge", "dial", "dti", "indicator", "roughness", "profilometer", "vms", "vmm", "vision", "optical comparator", "profile projector", "contour", "air gauge", "roundness", "talyrond")):
        return "0.001"
    if any(k in low for k in ("caliper", "vernier", "height gauge", "ultrasonic")):
        return "0.01"
    if any(k in low for k in ("protractor", "angle gauge")):
        return "0.1°"
    if any(k in low for k in ("steel rule", "tape")):
        return "0.5"
    if "hardness" in low:
        return "1 HRC"
    return ""


def _compute_capability_for_records(records: list[MetrologyRecord]) -> str:
    """Compute real Cp / Cpk string from saved Step 10 MetrologyRecord readings when available."""
    if not records:
        return ""
    # Check if any saved snapshot already holds SPC capability output
    for r in records:
        try:
            snap = json.loads(r.result_snapshot_json or "{}")
            spc = snap.get("spc_result") or snap.get("spc") or {}
            if isinstance(spc, dict) and (spc.get("cp") is not None or spc.get("cpk") is not None):
                cp_s = spc.get("cp_display") or spc.get("cp")
                cpk_s = spc.get("cpk_display") or spc.get("cpk")
                if cp_s is not None and cpk_s is not None:
                    return f"Cp {cp_s} / Cpk {cpk_s}"
        except Exception:
            pass
    # Otherwise compute from >= 2 numeric readings with valid LSL/USL
    vals: list[float] = []
    lsl_val = None
    usl_val = None
    for r in records:
        try:
            cv = str(r.corrected_value or r.observed_value or "").strip()
            if cv:
                vals.append(float(cv))
            if lsl_val is None and str(r.lsl or "").strip():
                lsl_val = float(r.lsl)
            if usl_val is None and str(r.usl or "").strip():
                usl_val = float(r.usl)
        except (TypeError, ValueError):
            continue
    if len(vals) >= 2 and lsl_val is not None and usl_val is not None and usl_val > lsl_val:
        try:
            res = spc_statistics(vals, usl=usl_val, lsl=lsl_val)
            cp_s = res.get("cp_display")
            cpk_s = res.get("cpk_display")
            if cp_s is not None and cpk_s is not None:
                return f"Cp {cp_s} / Cpk {cpk_s}"
        except Exception:
            pass
    return ""


def _instrument_short_and_lc(
    instrument: str,
    category: str,
    spec: str,
    tol_band: float | None = None,
) -> tuple[str, str]:
    """Return user-provided instrument and derived least count (never fabricating an unselected instrument)."""
    user_inst = str(instrument or "").strip()
    if not user_inst:
        return "", ""
    return user_inst, _infer_least_count_from_instrument(user_inst)


def _process_and_machine(mfg_proc: str, category: str, spec: str, *, is_rotational: bool = False) -> tuple[str, str]:
    """Return user-provided process and derived machine (never fabricating an unselected process)."""
    user_proc = str(mfg_proc or "").strip()
    if not user_proc:
        return "", ""
    return user_proc, _infer_machine_from_process(user_proc)


def _characteristic_label(param: dict[str, Any], orig_val: str) -> str:
    cat = str(param.get("category") or "").lower()
    desc = str(param.get("parameter_description") or "").lower()
    ov_up = orig_val.upper()

    if cat == "surface_finish" or re.search(r"\b(RA|RZ|RP)\b", ov_up):
        if "RP" in ov_up:
            return "ROUGHNESS Rp"
        if "RZ" in ov_up:
            return "ROUGHNESS Rz"
        return "ROUGHNESS Ra"
    if cat == "angle" or "°" in orig_val or "$" in orig_val or "angle" in desc:
        return "ANGLE (º)"
    if cat in ("radius", "fillet") or re.match(r"^(?:\d+x\s*)?R\s*\d", ov_up):
        return "RADIUS"
    if cat == "diameter" or "Ø" in orig_val or "diameter" in desc:
        if "bore" in desc or "id" in desc:
            return "INNER DIAMETER"
        if "groove" in desc:
            return "GROOVE DIAMETER"
        return "OD"
    if "length" in desc:
        return "TOTAL LENGTH"
    if "thickness" in desc or "height" in desc or "width" in desc:
        return "DISTANCE"
    if cat.startswith("gdt"):
        if "position" in desc or "⌖" in orig_val:
            return "POSITION"
        if "perpendicular" in desc or "⊥" in orig_val:
            return "PERPENDICULARITY"
        if "concentric" in desc or "◎" in orig_val:
            return "CONCENTRICITY"
        if "runout" in desc or "↗" in orig_val:
            return "RUNOUT"
        return cat.replace("gdt_", "").upper()
    if cat == "thread":
        return "THREAD"
    return "DISTANCE"


def _clean_spec_and_tol(orig_val: str, interp: dict[str, Any], cat: str) -> tuple[str, str, str]:
    nom = interp.get("nominal")
    tp = interp.get("tol_plus")
    tm = interp.get("tol_minus")

    if cat == "angle":
        spec = orig_val.replace("$", "º").strip()
        if nom is not None:
            spec = f"{nom:g}º"
    elif cat == "diameter" and nom is not None:
        spec = f"Ø{nom:g}"
    elif nom is not None and not any(k in cat for k in ("note", "surface")):
        spec = f"{nom:g}"
    else:
        spec = orig_val.replace("$", "º").strip()

    low_s = "-"
    upp_s = "-"
    if tm is not None and float(tm) != 0:
        low_s = f"{abs(float(tm)):g}" + ("º" if cat == "angle" else "")
    if tp is not None and float(tp) != 0:
        upp_s = f"{abs(float(tp)):g}" + ("º" if cat == "angle" else "")
    return spec, low_s, upp_s


def _is_note_param(p: dict[str, Any]) -> bool:
    desc = str(p.get("parameter_description") or "").lower()
    ov = str(p.get("original_value") or "").upper()
    return (
        "note drawing parameter" in desc
        or ov.startswith("MATERIAL")
        or ov.startswith("SURFACE TREATMENT")
        or ov.startswith("FINISH:")
        or ov.startswith("WEIGHT")
        or ov.startswith("CALCULATED WEIGHT")
        or ov.startswith("DIMENSIONS ARE")
        or ov.startswith("UNLESS OTHERWISE")
        or ov.startswith("AT NO TIME")
        or ov.startswith("NO BURRS")
    )


def build_egf01_report(db: Session, proj: DrawingProject) -> dict[str, Any]:
    """Build EG-F-01 report automatically from live user inputs across Measurement Feasibility,
    Manufacturing Feasibility, GD&T, TFC, Quotation, Inspection Work Standard, and Metrology."""
    params = sync_project_parameters(db, proj)
    gdts = sync_project_gdt_feasibility(db, proj)
    insp = _load_inspection_state(proj.id) or {}
    rows_by_id = {str(r.get("id")): r for r in (insp.get("rows") or []) if r.get("id")}
    insp_md = ((insp.get("layout") or {}).get("title_block") or {}).get("metadata") or {}
    analysis: dict[str, Any] = {}
    try:
        analysis = json.loads(proj.analysis_json or "{}")
    except Exception:
        analysis = {}
    notes_info = analysis.get("notes_info") or {}

    prefill = extract_diagram_prefill(db, proj, quotation_store)
    ext_sum = prefill.get("extracted_summary") or {}

    # Pull linked Quotation metadata (Step 7) when available
    quote_meta: dict[str, Any] = {}
    try:
        quotes = quotation_store.list_quotations(project_id=proj.id) or []
        if quotes:
            quote_meta = quotes[0]
    except Exception:
        quote_meta = {}

    # Pull Step 6 TFC records (material, plating/surface treatment, and authorized sign-off name)
    tfc_by_key: dict[str, TfcDecisionRecord] = {}
    tfc_signed_by = ""
    try:
        tfc_rows = db.query(TfcDecisionRecord).filter(TfcDecisionRecord.drawing_id == proj.id).all()
        for tr in tfc_rows:
            tfc_by_key[str(tr.item_key or "")] = tr
            if not tfc_signed_by and str(tr.signed_by or "").strip():
                tfc_signed_by = str(tr.signed_by).strip()
    except Exception:
        pass

    # Pull Step 10 Metrology calibrated instruments & saved measurement records for this project
    instruments: list[MetrologyInstrument] = []
    inst_by_id: dict[str, MetrologyInstrument] = {}
    inst_by_code: dict[str, MetrologyInstrument] = {}
    metro_by_char: dict[str, list[MetrologyRecord]] = {}
    metro_by_bal: dict[str, list[MetrologyRecord]] = {}
    try:
        instruments = db.query(MetrologyInstrument).order_by(MetrologyInstrument.instrument_code.asc()).all()
        for mi in instruments:
            inst_by_id[str(mi.id)] = mi
            if mi.instrument_code:
                inst_by_code[str(mi.instrument_code).strip().upper()] = mi
        mrecs = (
            db.query(MetrologyRecord)
            .filter(MetrologyRecord.drawing_id == proj.id)
            .order_by(MetrologyRecord.created_at.desc())
            .all()
        )
        for mr in mrecs:
            cid = str(mr.characteristic_id or "").strip()
            if cid:
                metro_by_char.setdefault(cid, []).append(mr)
            bal_k = str(mr.balloon_number or "").strip()
            if bal_k:
                metro_by_bal.setdefault(bal_k, []).append(mr)
    except Exception:
        pass

    # Pull project owner's company name as supplier fallback
    owner_company = ""
    try:
        if proj.owner_user_id:
            owner_u = db.get(User, proj.owner_user_id)
            if owner_u and str(owner_u.company or "").strip():
                owner_company = str(owner_u.company).strip()
    except Exception:
        pass

    # Map linked GD&T records for quick lookup per DrawingParameter
    gdt_by_pid: dict[str, dict[str, Any]] = {}
    gdt_by_iid: dict[str, dict[str, Any]] = {}
    for g in gdts:
        gp = str(g.get("linked_param_id") or "").strip()
        gi = str(g.get("inspection_row_id") or "").strip()
        if gp:
            gdt_by_pid[gp] = g
        if gi:
            gdt_by_iid[gi] = g

    has_insp_rows = bool(insp.get("rows"))
    has_existing_balloons = bool((insp.get("validated") or {}).get("has_existing_balloons")) or any(
        str(r.get("source") or "").lower() == "existing" for r in (insp.get("rows") or [])
    )
    dim_rows: list[dict[str, Any]] = []
    note_rows: list[dict[str, Any]] = []
    mat_rows: list[dict[str, Any]] = []
    surf_rows: list[dict[str, Any]] = []

    seen_specs: set[str] = set()
    sl_counter = 1

    def _bal_sort_key(row_d: dict[str, Any]) -> tuple[int, int, str]:
        raw_b = str(row_d.get("sl_no") or "").strip()
        m = re.match(r"^(\d+)(?:-(\d+))?", raw_b)
        if m:
            return (0, int(m.group(1)) * 100 + int(m.group(2) or 0), raw_b)
        return (1, 999999, raw_b)

    # 1. Dimensional & GD&T characteristics from DrawingParameter (live user inputs from Steps 3, 4, 5, 9, 10)
    for p in params:
        orig_val = str(p.get("original_value") or "").strip()
        if not orig_val:
            continue
        pid = str(p.get("id") or "")
        iid = str(p.get("inspection_row_id") or "")
        ir = rows_by_id.get(iid) or {}
        bal_val = str(ir.get("balloon") or p.get("balloon_number") or "").strip()
        if has_existing_balloons and (not bal_val or bal_val.upper() == "REF") and not _is_note_param(p):
            continue
        if _is_note_param(p):
            ov_up = orig_val.upper()
            p_mfg_f = _map_mfg_feasibility(p.get("manufacturing_feasibility"))
            p_meas_f = _map_meas_feasibility(p.get("measurement_feasibility"))
            p_mfg_c = str(p.get("manufacturing_comments") or "").strip()
            p_meas_c = str(p.get("measurement_comments") or "").strip()
            p_inst = str(p.get("measurement_system") or "").strip()
            p_proc = str(p.get("manufacturing_process") or "").strip()
            if ov_up.startswith("MATERIAL"):
                mat_rows.append({
                    "param_id": pid,
                    "inspection_row_id": iid,
                    "sl_no": bal_val,
                    "characteristic": "MATERIAL",
                    "specification": orig_val,
                    "instrument": p_inst or "Material T.C",
                    "least_count": "-",
                    "mfg_process": p_proc or "-",
                    "mfg_feasible": p_mfg_f,
                    "mfg_reason": p_mfg_c,
                    "meas_feasible": p_meas_f,
                    "meas_reason": p_meas_c,
                })
            elif "SURFACE TREATMENT" in ov_up or "FINISH:" in ov_up or "COATING" in ov_up or "PLATING" in ov_up:
                surf_rows.append({
                    "param_id": pid,
                    "inspection_row_id": iid,
                    "sl_no": bal_val,
                    "characteristic": "SURFACE TREATMENT",
                    "specification": orig_val,
                    "instrument": p_inst or "Surface Treatment report",
                    "least_count": "-",
                    "mfg_process": p_proc or "-",
                    "mfg_feasible": p_mfg_f,
                    "mfg_reason": p_mfg_c,
                    "meas_feasible": p_meas_f,
                    "meas_reason": p_meas_c,
                })
            else:
                note_rows.append({
                    "param_id": pid,
                    "inspection_row_id": iid,
                    "sl_no": bal_val,
                    "characteristic": "NOTES",
                    "specification": orig_val,
                    "instrument": p_inst or ("Visual" if any(w in ov_up for w in ("BURR", "SCRATCH", "NICK", "DEFECT")) else "-"),
                    "least_count": "-",
                    "mfg_process": p_proc or "-",
                    "mfg_feasible": p_mfg_f,
                    "mfg_reason": p_mfg_c,
                    "meas_feasible": p_meas_f,
                    "meas_reason": p_meas_c,
                })
            continue

        cat = str(p.get("category") or "linear").lower()
        interp = p.get("interpreted_value") or {}
        spec, tol_low, tol_upp = _clean_spec_and_tol(orig_val, interp, cat)
        char_name = _characteristic_label(p, orig_val)
        loc = str(ir.get("view") or bal_val or "").strip()

        cls_raw = str(ir.get("classification") or "").upper()
        cls_tag = "CC" if cls_raw == "CC" else ("K" if cls_raw in ("KEY", "K", "SC") else ("M" if cls_raw in ("MAJOR", "M") else ""))

        linked_gdt = gdt_by_pid.get(pid) or (gdt_by_iid.get(iid) if iid else None)
        gdt_interp = (linked_gdt.get("interpreted_value") or {}) if linked_gdt else {}

        # Match Step 10 Metrology records for this characteristic
        char_mrecs = metro_by_char.get(pid) or (metro_by_bal.get(bal_val) if bal_val else None) or []
        latest_mrec = char_mrecs[0] if char_mrecs else None
        mrec_inst: MetrologyInstrument | None = None
        if latest_mrec is not None:
            mrec_inst = (
                inst_by_id.get(str(latest_mrec.instrument_id or ""))
                or inst_by_code.get(str(latest_mrec.instrument_code or "").strip().upper())
            )

        # User-entered Parameter Description (Step 3 / Step 4 / Review Table)
        user_desc = str(p.get("parameter_description") or "").strip()
        if user_desc:
            char_name = user_desc

        # Manufacturing Process & Machine — strictly from user input in Step 4 (or custom Step 5 GD&T)
        user_proc = (
            str(p.get("manufacturing_process") or "").strip()
            or str(gdt_interp.get("custom_recommended_process") or "").strip()
        )
        proc_name = user_proc
        mach_name = _infer_machine_from_process(user_proc) if user_proc else ""

        # Measurement System / Checking Aids, Least Count & Gauge No. — strictly from user input in Steps 3/4/5/10
        user_inst = (
            str(p.get("measurement_system") or "").strip()
            or str(gdt_interp.get("custom_inspection_instrument") or "").strip()
        )
        if not user_inst and mrec_inst is not None:
            user_inst = str(mrec_inst.make_model or mrec_inst.instrument_type or "").strip()

        matched_inst = mrec_inst if (mrec_inst is not None and not str(p.get("measurement_system") or "").strip()) else None
        if matched_inst is None and user_inst:
            matched_inst = _match_metrology_instrument(user_inst, instruments)
            if matched_inst is None and mrec_inst is not None:
                # If user picked the same instrument family as the latest metrology record, use that calibrated gauge
                if map_instrument_to_method(user_inst, cat) == str(mrec_inst.instrument_type or "").lower():
                    matched_inst = mrec_inst

        inst_name = user_inst
        least_cnt = _infer_least_count_from_instrument(inst_name, matched_inst) if inst_name else ""
        gauge_no = ""
        if latest_mrec is not None and str(latest_mrec.instrument_code or "").strip() and str(latest_mrec.instrument_code).upper() != "MANUAL":
            gauge_no = str(latest_mrec.instrument_code).strip()
        elif matched_inst is not None and str(matched_inst.instrument_code or "").strip():
            gauge_no = str(matched_inst.instrument_code).strip()

        # Manufacturing Feasibility Status & Comments — directly from Step 4 / Step 5 user decision (Pending stays blank!)
        mfg_stat = str(p.get("manufacturing_feasibility") or "")
        if mfg_stat in ("", "Pending Verification") and linked_gdt:
            mfg_stat = str(linked_gdt.get("engineer_achievable") or "")
        mfg_yes = _map_mfg_feasibility(mfg_stat)
        mfg_cmt = str(p.get("manufacturing_comments") or "").strip()
        if not mfg_cmt and linked_gdt:
            mfg_cmt = str(linked_gdt.get("engineer_comments") or "").strip()
        mfg_reason = mfg_cmt

        # Measurement Feasibility Status & Comments — directly from Step 3 / Step 4 user decision (Pending stays blank!)
        meas_stat = str(p.get("measurement_feasibility") or "")
        meas_yes = _map_meas_feasibility(meas_stat)
        meas_cmt = str(p.get("measurement_comments") or "").strip()
        if not meas_cmt and latest_mrec is not None:
            if str(latest_mrec.conformity_status or "").upper() == "FAIL":
                meas_cmt = str(latest_mrec.ncr_disposition or latest_mrec.engineer_notes or "").strip()
        meas_reason = meas_cmt

        # Remarks & Capability from Steps 4, 9, 10
        iws_cmt = str(p.get("work_standard_comments") or "").strip()
        cbf_npd = mfg_cmt or ("OK" if mfg_yes == "YES" else "")
        cbf_qual = meas_cmt or ("OK" if meas_yes == "Y" else ("Review gauge" if meas_yes == "N" else ""))
        cbf_eng = iws_cmt or ("OK" if (mfg_yes == "YES" and meas_yes == "Y") else "")
        cap_str = _compute_capability_for_records(char_mrecs)

        key_dedup = f"{pid}|{char_name}|{spec}|{loc}"
        if key_dedup in seen_specs:
            continue
        seen_specs.add(key_dedup)

        dim_rows.append({
            "param_id": pid,
            "inspection_row_id": iid,
            "sl_no": bal_val or sl_counter,
            "op_no": "",
            "characteristic": char_name,
            "specification": spec,
            "tol_lower": tol_low,
            "tol_upper": tol_upp,
            "drawing_location": loc or str(bal_val or sl_counter),
            "classification": cls_tag,
            "cbf_touch_points": "",
            "capability": cap_str,
            "mfg_process": proc_name,
            "machine_name": mach_name,
            "mfg_feasible": mfg_yes,
            "mfg_reason": mfg_reason,
            "cbf_npd_remarks": cbf_npd,
            "instrument": inst_name,
            "least_count": least_cnt,
            "gauge_photo_no": gauge_no,
            "meas_feasible": meas_yes,
            "meas_reason": meas_reason,
            "cbf_quality_remarks": cbf_qual,
            "cbf_eng_remarks": cbf_eng,
        })
        sl_counter += 1

    # 2. Include any GD&T records not already covered (e.g. custom GD&T callouts or drawings without BoC rows)
    covered_param_ids = {str(r.get("param_id") or "") for r in dim_rows if r.get("param_id")}
    covered_insp_ids = {str(r.get("inspection_row_id") or "") for r in dim_rows if r.get("inspection_row_id")}
    for g in gdts:
        g_pid = str(g.get("linked_param_id") or "")
        g_iid = str(g.get("inspection_row_id") or "")
        if (g_pid and g_pid in covered_param_ids) or (g_iid and g_iid in covered_insp_ids):
            continue
        g_spec = str(g.get("original_value") or g.get("tolerance_zone") or "").strip()
        if not g_spec:
            continue
        g_name = str(g.get("control_name") or "GD&T").upper()
        if any(g_spec.lower() in str(r.get("specification") or "").lower() for r in dim_rows):
            continue
        g_interp = g.get("interpreted_value") or {}
        g_inst = str(g_interp.get("custom_inspection_instrument") or "").strip()
        g_matched_inst = _match_metrology_instrument(g_inst, instruments) if g_inst else None
        g_lc = _infer_least_count_from_instrument(g_inst, g_matched_inst) if g_inst else ""
        g_gauge = str(g_matched_inst.instrument_code).strip() if (g_matched_inst and g_matched_inst.instrument_code) else ""
        g_proc = str(g_interp.get("custom_recommended_process") or "").strip()
        g_mach = _infer_machine_from_process(g_proc) if g_proc else ""
        mfg_yes = _map_mfg_feasibility(g.get("engineer_achievable"))
        g_cmt = str(g.get("engineer_comments") or "").strip()
        dim_rows.append({
            "gdt_id": g.get("id") or "",
            "param_id": g_pid,
            "inspection_row_id": g_iid,
            "sl_no": sl_counter,
            "op_no": "",
            "characteristic": g_name,
            "specification": g_spec,
            "tol_lower": "-",
            "tol_upper": "-",
            "drawing_location": "SECTION / VIEW",
            "classification": "",
            "cbf_touch_points": "",
            "capability": "",
            "mfg_process": g_proc,
            "machine_name": g_mach,
            "mfg_feasible": mfg_yes,
            "mfg_reason": g_cmt,
            "cbf_npd_remarks": g_cmt or ("OK" if mfg_yes == "YES" else ""),
            "instrument": g_inst,
            "least_count": g_lc,
            "gauge_photo_no": g_gauge,
            "meas_feasible": "",
            "meas_reason": "",
            "cbf_quality_remarks": "",
            "cbf_eng_remarks": "OK" if mfg_yes == "YES" else "",
        })
        sl_counter += 1

    # Ensure Material & Surface Treatment rows exist if extracted from title block / prefill
    if not mat_rows and ext_sum.get("material"):
        mat_rows.append({
            "characteristic": "MATERIAL",
            "specification": f"Raw Material: {ext_sum['material']}",
            "instrument": "Material T.C",
            "least_count": "-",
        })
    if not surf_rows and ext_sum.get("has_plating_note"):
        surf_rows.append({
            "characteristic": "SURFACE TREATMENT",
            "specification": "Surface Treatment: ZINC TRIVALENT COATING",
            "instrument": "Surface Treatment report",
            "least_count": "-",
        })

    if has_insp_rows:
        dim_rows.sort(key=_bal_sort_key)

    # Append Notes, Material, Surface Treatment rows (auto-linked with Step 6 TFC where applicable)
    tfc_mat = tfc_by_key.get("material_readiness")
    tfc_surf = tfc_by_key.get("plating_surface_treatment")
    for extra in [*note_rows, *mat_rows, *surf_rows]:
        ch = extra["characteristic"]
        mfg_f = extra.get("mfg_feasible", "")
        meas_f = extra.get("meas_feasible", "")
        mfg_r = extra.get("mfg_reason", "")
        meas_r = extra.get("meas_reason", "")
        if ch == "MATERIAL" and tfc_mat is not None:
            if not mfg_f:
                mfg_f = _map_mfg_feasibility(tfc_mat.feasibility_status)
            if not meas_f:
                meas_f = _map_meas_feasibility(tfc_mat.feasibility_status)
            if not mfg_r and str(tfc_mat.engineer_comments or "").strip():
                mfg_r = str(tfc_mat.engineer_comments).strip()
        elif ch == "SURFACE TREATMENT" and tfc_surf is not None:
            if not mfg_f:
                mfg_f = _map_mfg_feasibility(tfc_surf.feasibility_status)
            if not meas_f:
                meas_f = _map_meas_feasibility(tfc_surf.feasibility_status)
            if not mfg_r and str(tfc_surf.engineer_comments or "").strip():
                mfg_r = str(tfc_surf.engineer_comments).strip()

        ex_proc = extra.get("mfg_process") or "-"
        ex_mach = _infer_machine_from_process(ex_proc) if ex_proc not in ("", "-") else "-"
        dim_rows.append({
            "param_id": extra.get("param_id") or "",
            "inspection_row_id": extra.get("inspection_row_id") or "",
            "sl_no": extra.get("sl_no") or sl_counter,
            "op_no": "",
            "characteristic": ch,
            "specification": extra["specification"],
            "tol_lower": "-",
            "tol_upper": "-",
            "drawing_location": "",
            "classification": "",
            "cbf_touch_points": "",
            "capability": "",
            "mfg_process": ex_proc,
            "machine_name": ex_mach,
            "mfg_feasible": mfg_f,
            "mfg_reason": mfg_r,
            "cbf_npd_remarks": mfg_r or ("OK" if mfg_f == "YES" else ""),
            "instrument": extra["instrument"],
            "least_count": extra["least_count"],
            "gauge_photo_no": "",
            "meas_feasible": meas_f,
            "meas_reason": meas_r,
            "cbf_quality_remarks": meas_r or ("OK" if meas_f == "Y" else ""),
            "cbf_eng_remarks": "OK" if (mfg_f == "YES" and meas_f == "Y") else "",
        })
        sl_counter += 1

    today_str = dt.date.today().strftime("%d-%m-%Y")
    rev_str = str(
        insp_md.get("revision")
        or notes_info.get("revision")
        or ""
    ).strip()
    rev_date = str(insp_md.get("date") or notes_info.get("date") or "").strip()
    rev_combined = f"{rev_str} / {rev_date}".strip(" /") if (rev_str or rev_date) else ""

    supplier_default = (
        str(quote_meta.get("supplier_name") or "").strip()
        or owner_company
        or "NSK Automotive"
    )
    part_name_default = (
        str(quote_meta.get("part_name") or "").strip()
        or str(insp_md.get("part_name") or insp_md.get("title") or "").strip()
        or str(ext_sum.get("part_name") or "").strip()
        or proj.drawing_name
    )
    part_no_default = (
        str(quote_meta.get("part_number") or "").strip()
        or str(insp_md.get("drawing_number") or insp_md.get("part_number") or "").strip()
        or str(ext_sum.get("part_number") or "").strip()
    )

    report = {
        "document_no": "EG-F-01",
        "doc_rev_date": "01/01-12-2022",
        "project_id": proj.id,
        "drawing_name": proj.drawing_name,
        "header": {
            "supplier_name": supplier_default,
            "part_name": part_name_default,
            "part_no": part_no_default,
            "rev_no_date": rev_combined,
            "mfr_date": today_str,
        },
        "rows": dim_rows,
        "signoff": {
            "prepared_by_vendor": {"name": tfc_signed_by, "date": today_str},
            "approved_by_vendor": {"name": "", "date": today_str},
            "reviewed_cbf_npd": {"name": "", "date": ""},
            "reviewed_cbf_sqa": {"name": "", "date": ""},
            "reviewed_cbf_quality": {"name": "", "date": ""},
            "reviewed_cbf_engineering": {"name": "", "date": ""},
        },
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    return _with_summary(report)


def _with_summary(report: dict[str, Any]) -> dict[str, Any]:
    rows = report.get("rows") or []
    mfg_yes = sum(1 for r in rows if str(r.get("mfg_feasible", "")).upper() in ("YES", "Y"))
    mfg_no = sum(1 for r in rows if str(r.get("mfg_feasible", "")).upper() in ("NO", "N"))
    mfg_pending = len(rows) - mfg_yes - mfg_no
    meas_yes = sum(1 for r in rows if str(r.get("meas_feasible", "")).upper() in ("Y", "YES"))
    meas_no = sum(1 for r in rows if str(r.get("meas_feasible", "")).upper() in ("N", "NO"))
    meas_pending = len(rows) - meas_yes - meas_no
    report["summary"] = {
        "total_rows": len(rows),
        "mfg_yes": mfg_yes,
        "mfg_no": mfg_no,
        "mfg_pending": mfg_pending,
        "meas_yes": meas_yes,
        "meas_no": meas_no,
        "meas_pending": meas_pending,
    }
    return report


def _merge_egf01_with_fresh(saved: dict[str, Any], fresh: dict[str, Any]) -> dict[str, Any]:
    """Merge live upstream parameter/GD&T/TFC/Metrology user inputs into a saved EG-F-01 report
    while preserving EG-F-01-specific manual entries (header, signoff, op_no, touch points, capability, gauge_photo_no, custom rows)."""
    saved_rows = list(saved.get("rows") or [])
    by_pid: dict[str, tuple[int, dict[str, Any]]] = {}
    by_iid: dict[str, tuple[int, dict[str, Any]]] = {}
    by_gid: dict[str, tuple[int, dict[str, Any]]] = {}
    by_sl: dict[str, tuple[int, dict[str, Any]]] = {}
    matched_saved_indices: set[int] = set()

    for idx, sr in enumerate(saved_rows):
        if not isinstance(sr, dict):
            continue
        if sr.get("param_id"):
            by_pid[str(sr["param_id"])] = (idx, sr)
        if sr.get("inspection_row_id"):
            by_iid[str(sr["inspection_row_id"])] = (idx, sr)
        if sr.get("gdt_id"):
            by_gid[str(sr["gdt_id"])] = (idx, sr)
        sl_k = f"{sr.get('sl_no')}|{str(sr.get('characteristic') or '').upper()}"
        by_sl.setdefault(sl_k, (idx, sr))

    egf_only_fields = (
        "op_no",
        "cbf_touch_points",
        "capability",
        "gauge_photo_no",
    )

    merged_rows: list[dict[str, Any]] = []
    for fr in fresh.get("rows") or []:
        row_out = dict(fr)
        found = None
        if fr.get("param_id") and str(fr["param_id"]) in by_pid:
            found = by_pid[str(fr["param_id"])]
        elif fr.get("inspection_row_id") and str(fr["inspection_row_id"]) in by_iid:
            found = by_iid[str(fr["inspection_row_id"])]
        elif fr.get("gdt_id") and str(fr["gdt_id"]) in by_gid:
            found = by_gid[str(fr["gdt_id"])]
        else:
            sl_k = f"{fr.get('sl_no')}|{str(fr.get('characteristic') or '').upper()}"
            found = by_sl.get(sl_k)
        if found is not None:
            s_idx, sr = found
            matched_saved_indices.add(s_idx)
            for k in egf_only_fields:
                # Prefer live fresh auto-fill (e.g. Metrology capability/gauge_no) when saved was empty; preserve manual entry otherwise
                if sr.get(k) not in (None, "") and row_out.get(k) in (None, ""):
                    row_out[k] = sr[k]
                elif k in ("op_no", "cbf_touch_points") and sr.get(k) not in (None, ""):
                    row_out[k] = sr[k]
            # Preserve custom machine_name / least_count only if user didn't change the upstream process/instrument
            if (
                str(sr.get("mfg_process") or "").strip() == str(row_out.get("mfg_process") or "").strip()
                and str(sr.get("mfg_process") or "").strip() != ""
                and str(sr.get("machine_name") or "").strip() != ""
            ):
                row_out["machine_name"] = sr["machine_name"]
            if (
                str(sr.get("instrument") or "").strip() == str(row_out.get("instrument") or "").strip()
                and str(sr.get("instrument") or "").strip() != ""
                and str(sr.get("least_count") or "").strip() not in ("", "-")
            ):
                row_out["least_count"] = sr["least_count"]
            # Preserve custom CBF Engineering remarks if non-boilerplate
            if sr.get("cbf_eng_remarks") not in (None, "", "OK") and not row_out.get("cbf_eng_remarks"):
                row_out["cbf_eng_remarks"] = sr["cbf_eng_remarks"]
        merged_rows.append(row_out)

    # Preserve manually added EG-F-01 rows (rows without param_id/inspection_row_id/gdt_id)
    for idx, sr in enumerate(saved_rows):
        if idx in matched_saved_indices or not isinstance(sr, dict):
            continue
        if not sr.get("param_id") and not sr.get("inspection_row_id") and not sr.get("gdt_id"):
            if str(sr.get("characteristic") or "").upper() not in ("NOTES", "MATERIAL", "SURFACE TREATMENT"):
                merged_rows.append(dict(sr))

    out = dict(fresh)
    if isinstance(saved.get("header"), dict):
        merged_hdr = dict(fresh.get("header") or {})
        for k, v in saved["header"].items():
            if v not in (None, ""):
                merged_hdr[k] = v
        out["header"] = merged_hdr
    if isinstance(saved.get("signoff"), dict):
        merged_sign = dict(fresh.get("signoff") or {})
        for role_k, role_val in saved["signoff"].items():
            if isinstance(role_val, dict):
                base_role = dict(merged_sign.get(role_k) or {})
                for fk, fv in role_val.items():
                    if fv not in (None, ""):
                        base_role[fk] = fv
                merged_sign[role_k] = base_role
        out["signoff"] = merged_sign
    out["rows"] = merged_rows
    return _with_summary(out)


def sync_egf01_if_present(db: Session, proj: DrawingProject) -> dict[str, Any] | None:
    """If an EG-F-01 report already exists for this project, refresh it universally from live parameters & GD&T."""
    with _connect() as conn:
        row = conn.execute("SELECT report_json FROM egf01_reports WHERE project_id = ?", (proj.id,)).fetchone()
        if not row:
            return None
        saved = json.loads(row["report_json"])
    fresh = build_egf01_report(db, proj)
    merged = _merge_egf01_with_fresh(saved, fresh)
    return save_egf01_report(proj.id, merged)


def _egf_to_param_status(val: Any) -> str:
    s = str(val or "").strip().upper()
    if s in ("YES", "Y"):
        return "Yes"
    if s in ("NO", "N"):
        return "No"
    return "Pending Verification"


def sync_egf01_edits_to_project(db: Session, proj: DrawingProject, rows: list[dict[str, Any]]) -> None:
    """Propagate feasibility/instrument/process edits made inside EG-F-01 back to DrawingParameter & GdtFeasibilityRecord."""
    from app.modules.drawing_to_3d import feasibility_service

    param_updates: list[dict[str, Any]] = []
    gdt_updates: list[dict[str, Any]] = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        pid = str(r.get("param_id") or "").strip()
        gid = str(r.get("gdt_id") or "").strip()
        mfg_f = _egf_to_param_status(r.get("mfg_feasible"))
        meas_f = _egf_to_param_status(r.get("meas_feasible"))
        mfg_proc = str(r.get("mfg_process") or "").strip()
        inst = str(r.get("instrument") or "").strip()
        mfg_cmt = str(r.get("mfg_reason") or "").strip()
        meas_cmt = str(r.get("meas_reason") or "").strip()

        if pid:
            upd: dict[str, Any] = {
                "id": pid,
                "manufacturing_feasibility": mfg_f,
                "measurement_feasibility": meas_f,
                "manufacturing_comments": mfg_cmt,
                "measurement_comments": meas_cmt,
            }
            if mfg_proc != "-":
                upd["manufacturing_process"] = mfg_proc
            if inst != "-":
                upd["measurement_system"] = inst
            param_updates.append(upd)
        elif gid:
            g_upd: dict[str, Any] = {
                "id": gid,
                "engineer_achievable": mfg_f,
                "engineer_comments": mfg_cmt,
            }
            if inst and inst != "-":
                g_upd["inspection_instrument"] = inst
            gdt_updates.append(g_upd)

    if param_updates:
        feasibility_service.update_parameter_feasibility(db, proj, param_updates)
    if gdt_updates:
        feasibility_service.update_gdt_feasibility_decisions(db, proj, gdt_updates)


def _egf01_fingerprint(report: dict[str, Any]) -> str:
    comparable = {k: v for k, v in report.items() if k != "updated_at"}
    return json.dumps(comparable, sort_keys=True, ensure_ascii=False, default=str)


def get_or_create_egf01(db: Session, proj: DrawingProject, *, refresh: bool = False) -> dict[str, Any]:
    if not refresh:
        with _connect() as conn:
            row = conn.execute("SELECT report_json FROM egf01_reports WHERE project_id = ?", (proj.id,)).fetchone()
            if row:
                saved = json.loads(row["report_json"])
                fresh = build_egf01_report(db, proj)
                merged = _with_summary(_merge_egf01_with_fresh(saved, fresh))
                if _egf01_fingerprint(merged) == _egf01_fingerprint(saved):
                    merged["project_id"] = proj.id
                    if "updated_at" in saved:
                        merged["updated_at"] = saved["updated_at"]
                    return merged
                return save_egf01_report(proj.id, merged)
    report = build_egf01_report(db, proj)
    return save_egf01_report(proj.id, report)


def save_egf01_report(project_id: str, report: dict[str, Any]) -> dict[str, Any]:
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    report["project_id"] = project_id
    report["updated_at"] = now
    report = _with_summary(report)
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO egf01_reports (project_id, report_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET report_json = excluded.report_json, updated_at = excluded.updated_at
            """,
            (project_id, json.dumps(report), now),
        )
    return report
