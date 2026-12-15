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

from app.db import DATA_DIR, DrawingParameter, DrawingProject, GdtFeasibilityRecord
from app.modules.drawing_to_3d.feasibility_service import (
    _load_inspection_state,
    _tol_band_in_mm,
    sync_project_gdt_feasibility,
    sync_project_parameters,
)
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


def _instrument_short_and_lc(
    instrument: str,
    category: str,
    spec: str,
    tol_band: float | None = None,
) -> tuple[str, str]:
    cat_low = (category or "").lower()
    spec_low = (spec or "").lower()
    inst_low = (instrument or "").lower()

    if cat_low == "surface_finish" or re.search(r"\b(ra|rz|rp)\b", spec_low):
        if "comparator" in inst_low:
            return "Comparator", "-"
        return "Roughness Tester", "0.001"
    if cat_low.startswith("gdt") or any(k in spec_low for k in ("⌖", "⊥", "◎", "↗")):
        return "CMM", "0.001"
    if cat_low == "angle" or "º" in spec or "°" in spec:
        return "CMM/VMS/Contour", "0.001"
    if cat_low in ("radius", "fillet"):
        return ("Contour/VMS", "0.001") if tol_band is not None else ("Radius Gauge", "-")
    if cat_low == "thread":
        return "Thread Plug/Ring Gauge", "-"
    if cat_low == "diameter":
        if tol_band is not None and tol_band <= 0.1:
            return "CMM/Micrometer", "0.001"
        if tol_band is not None and tol_band <= 0.5:
            return "VMS/Profile Projector", "0.001"
        return "Vernier Caliper", "0.01"
    # Linear / distance / length
    if tol_band is not None and tol_band <= 0.6:
        return "Contour/VMS", "0.001"
    if "height" in inst_low:
        return "2D Height Gauge", "0.01"
    return "Vernier Caliper", "0.01"


def _process_and_machine(mfg_proc: str, category: str, spec: str, *, is_rotational: bool = False) -> tuple[str, str]:
    txt = f"{mfg_proc} {category} {spec}".lower()
    if "laser" in txt or "mark" in txt or "engrave" in txt:
        return "LM", "LM"
    if "coat" in txt or "plat" in txt or "zinc" in txt:
        return "-", "-"
    if "grind" in txt or "honing" in txt:
        return "Grinding", "CNC Grinder"
    if is_rotational or "turn" in txt or "boring" in txt or category == "diameter":
        return "Turning", "CNC"
    if "mill" in txt or "drill" in txt:
        return "Milling", "VMC"
    return "Turning", "CNC"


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
    """Build EG-F-01 report automatically from extracted drawing parameters, GD&T, and title block."""
    params = sync_project_parameters(db, proj)
    gdts = sync_project_gdt_feasibility(db, proj)
    insp = _load_inspection_state(proj.id) or {}
    rows_by_id = {str(r.get("id")): r for r in (insp.get("rows") or []) if r.get("id")}
    prefill = extract_diagram_prefill(db, proj, quotation_store)
    ext_sum = prefill.get("extracted_summary") or {}
    is_rotational = any(
        w in f"{proj.drawing_name} {ext_sum.get('part_name', '')}".lower()
        for w in ("pulley", "piston", "shaft", "bush", "hub", "ring", "pin", "sleeve")
    )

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

    # 1. Dimensional & GD&T characteristics from DrawingParameter
    for p in params:
        orig_val = str(p.get("original_value") or "").strip()
        if not orig_val:
            continue
        ir = rows_by_id.get(p.get("inspection_row_id") or "") or {}
        bal_val = str(ir.get("balloon") or p.get("balloon_number") or "").strip()
        if has_existing_balloons and (not bal_val or bal_val.upper() == "REF") and not _is_note_param(p):
            continue
        if _is_note_param(p):
            ov_up = orig_val.upper()
            if ov_up.startswith("MATERIAL"):
                mat_rows.append({
                    "sl_no": bal_val,
                    "characteristic": "MATERIAL",
                    "specification": orig_val,
                    "instrument": "Material T.C",
                    "least_count": "-",
                })
            elif "SURFACE TREATMENT" in ov_up or "FINISH:" in ov_up or "COATING" in ov_up or "PLATING" in ov_up:
                surf_rows.append({
                    "sl_no": bal_val,
                    "characteristic": "SURFACE TREATMENT",
                    "specification": orig_val,
                    "instrument": "Surface Treatment report",
                    "least_count": "-",
                })
            else:
                note_rows.append({
                    "sl_no": bal_val,
                    "characteristic": "NOTES",
                    "specification": orig_val,
                    "instrument": "Visual" if any(w in ov_up for w in ("BURR", "SCRATCH", "NICK", "DEFECT")) else "-",
                    "least_count": "-",
                })
            continue

        cat = str(p.get("category") or "linear").lower()
        interp = p.get("interpreted_value") or {}
        spec, tol_low, tol_upp = _clean_spec_and_tol(orig_val, interp, cat)
        char_name = _characteristic_label(p, orig_val)
        loc = str(ir.get("view") or bal_val or "").strip()

        cls_raw = str(ir.get("classification") or "").upper()
        cls_tag = "CC" if cls_raw == "CC" else ("K" if cls_raw in ("KEY", "K", "SC") else ("M" if cls_raw in ("MAJOR", "M") else ""))

        tol_band = _tol_band_in_mm(interp.get("nominal"), interp.get("tol_plus"), interp.get("tol_minus"), p["internal_meta"].get("unit", "mm"))
        proc_name, mach_name = _process_and_machine(p.get("manufacturing_process") or "", cat, orig_val, is_rotational=is_rotational)
        inst_name, least_cnt = _instrument_short_and_lc(p.get("measurement_system") or "", cat, orig_val, tol_band=tol_band)

        # Evaluate feasibility & 10:1 gauge rule
        mfg_stat = str(p.get("manufacturing_feasibility") or "")
        mfg_yes = "NO" if mfg_stat == "No" else "YES"
        mfg_reason = str(p.get("manufacturing_comments") or "") if mfg_yes == "NO" else ""

        meas_stat = str(p.get("measurement_feasibility") or "")
        meas_yes = "N" if meas_stat == "No" else "Y"
        meas_reason = str(p.get("measurement_comments") or "") if meas_yes == "N" else ""

        if meas_stat == "Pending Verification" and tol_band is not None and least_cnt != "-":
            lc_num = float(least_cnt)
            if (tol_band / 10.0) < lc_num:
                meas_yes = "N"
                meas_reason = f"10:1 gauge rule requires <= {tol_band / 10.0:.4f} mm (instrument LC={least_cnt})"

        key_dedup = f"{char_name}|{spec}|{loc}"
        if key_dedup in seen_specs:
            continue
        seen_specs.add(key_dedup)

        dim_rows.append({
            "sl_no": bal_val or sl_counter,
            "op_no": "",
            "characteristic": char_name,
            "specification": spec,
            "tol_lower": tol_low,
            "tol_upper": tol_upp,
            "drawing_location": loc or str(bal_val or sl_counter),
            "classification": cls_tag,
            "cbf_touch_points": "",
            "capability": "",
            "mfg_process": proc_name,
            "machine_name": mach_name,
            "mfg_feasible": mfg_yes,
            "mfg_reason": mfg_reason,
            "cbf_npd_remarks": "OK" if mfg_yes == "YES" else mfg_reason,
            "instrument": inst_name,
            "least_count": least_cnt,
            "gauge_photo_no": "",
            "meas_feasible": meas_yes,
            "meas_reason": meas_reason,
            "cbf_quality_remarks": "OK" if meas_yes == "Y" else (meas_reason or "Review gauge"),
            "cbf_eng_remarks": "OK",
        })
        sl_counter += 1

    # 2. Include any GD&T records not already covered (only when inspection BoC rows are absent)
    for g in ([] if has_insp_rows else gdts):
        g_spec = str(g.get("tolerance_zone") or g.get("original_value") or "").strip()
        if not g_spec:
            continue
        g_name = str(g.get("control_name") or "GD&T").upper()
        if any(r["characteristic"] == g_name and g_spec in r["specification"] for r in dim_rows):
            continue
        inst_name, least_cnt = _instrument_short_and_lc(g.get("inspection_instrument") or "CMM", "gdt", g_spec)
        mfg_yes = "NO" if g.get("engineer_achievable") == "No" else "YES"
        dim_rows.append({
            "sl_no": sl_counter,
            "op_no": "",
            "characteristic": g_name,
            "specification": f"{g_spec} MAX" if "MAX" not in g_spec.upper() else g_spec,
            "tol_lower": "-",
            "tol_upper": "-",
            "drawing_location": "SECTION / VIEW",
            "classification": "",
            "cbf_touch_points": "",
            "capability": "",
            "mfg_process": "Turning",
            "machine_name": "CNC",
            "mfg_feasible": mfg_yes,
            "mfg_reason": "",
            "cbf_npd_remarks": "OK",
            "instrument": inst_name,
            "least_count": least_cnt,
            "gauge_photo_no": "",
            "meas_feasible": "Y",
            "meas_reason": "",
            "cbf_quality_remarks": "OK",
            "cbf_eng_remarks": "OK",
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

    # Append Notes, Material, Surface Treatment rows in exact EG-F-01 order
    for extra in [*note_rows, *mat_rows, *surf_rows]:
        dim_rows.append({
            "sl_no": extra.get("sl_no") or sl_counter,
            "op_no": "",
            "characteristic": extra["characteristic"],
            "specification": extra["specification"],
            "tol_lower": "-",
            "tol_upper": "-",
            "drawing_location": "",
            "classification": "",
            "cbf_touch_points": "",
            "capability": "",
            "mfg_process": "-",
            "machine_name": "-",
            "mfg_feasible": "YES",
            "mfg_reason": "",
            "cbf_npd_remarks": "OK",
            "instrument": extra["instrument"],
            "least_count": extra["least_count"],
            "gauge_photo_no": "",
            "meas_feasible": "Y",
            "meas_reason": "",
            "cbf_quality_remarks": "OK",
            "cbf_eng_remarks": "OK",
        })
        sl_counter += 1

    today_str = dt.date.today().strftime("%d-%m-%Y")
    report = {
        "document_no": "EG-F-01",
        "doc_rev_date": "01/01-12-2022",
        "project_id": proj.id,
        "drawing_name": proj.drawing_name,
        "header": {
            "supplier_name": "NSK Automotive",
            "part_name": ext_sum.get("part_name") or proj.drawing_name,
            "part_no": ext_sum.get("part_number") or "",
            "rev_no_date": "",
            "mfr_date": today_str,
        },
        "rows": dim_rows,
        "signoff": {
            "prepared_by_vendor": {"name": "", "date": today_str},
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
    meas_yes = sum(1 for r in rows if str(r.get("meas_feasible", "")).upper() in ("Y", "YES"))
    meas_no = sum(1 for r in rows if str(r.get("meas_feasible", "")).upper() in ("N", "NO"))
    report["summary"] = {
        "total_rows": len(rows),
        "mfg_yes": mfg_yes,
        "mfg_no": mfg_no,
        "meas_yes": meas_yes,
        "meas_no": meas_no,
    }
    return report


def get_or_create_egf01(db: Session, proj: DrawingProject, *, refresh: bool = False) -> dict[str, Any]:
    if not refresh:
        with _connect() as conn:
            row = conn.execute("SELECT report_json FROM egf01_reports WHERE project_id = ?", (proj.id,)).fetchone()
            if row:
                return _with_summary(json.loads(row["report_json"]))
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
