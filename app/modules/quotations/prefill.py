"""Extract engineering & commercial prefill fields from a DrawingProject and its inspection outputs."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import re
from typing import Any

from sqlalchemy.orm import Session

from app.db import DrawingParameter, DrawingProject, ExtractedDimension
from .store import QuotationStore
from .templates.format_01 import get_blank_inputs
from .templates.registry import get_starter_inputs

OUTPUTS_DIR = Path(__file__).resolve().parents[3] / "data" / "outputs"


def _clean_filename_title(name: str) -> str:
    stem = Path(name or "").stem
    stem = re.sub(r"^\d+\.\s*", "", stem).strip()
    return stem or "Machined Component"


def _parse_weight_kg(text: str) -> float | None:
    if not text:
        return None
    # e.g. "CALCULATED WEIGHT: 390gms.", "WEIGHT: 252 gms (APPROX.)", "WEIGHT-KGS ... 1.85"
    m_gm = re.search(r"WEIGHT\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:gms?|grams?|g)\b", text, re.I)
    if m_gm:
        return round(float(m_gm.group(1)) / 1000.0, 4)
    m_kg = re.search(r"WEIGHT(?:\s*-\s*KGS?)?\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?)\s*(?:kgs?|kg)?\b", text, re.I)
    if m_kg:
        val = float(m_kg.group(1))
        if 0.005 <= val <= 500.0:
            return round(val, 4)
    return None


def _extract_pdf_blocks(pdf_path: Path) -> list[tuple[float, float, float, float, str]]:
    if not pdf_path.exists() or pdf_path.suffix.lower() != ".pdf":
        return []
    try:
        import pymupdf
        doc = pymupdf.open(str(pdf_path))
        if len(doc) == 0:
            return []
        blocks = doc[0].get_text("blocks")
        doc.close()
        return [(float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4] or "").strip()) for b in blocks if str(b[4] or "").strip()]
    except Exception:
        return []


def _nearest_block_text(
    blocks: list[tuple[float, float, float, float, str]],
    anchor_keywords: tuple[str, ...],
    exclude_keywords: tuple[str, ...] = (),
) -> str:
    """Find text in or immediately right/below a label block in a CAD title block."""
    anchors = [b for b in blocks if any(k in b[4].upper() for k in anchor_keywords)]
    if not anchors:
        return ""
    ax0, ay0, ax1, ay1, atext = anchors[0]
    # Check if value is already after ':' on the same block
    for line in atext.splitlines():
        if any(k in line.upper() for k in anchor_keywords) and ":" in line:
            after = line.split(":", 1)[1].strip()
            if after and not any(ex in after.upper() for ex in exclude_keywords):
                return after

    best_score = 1e18
    best_txt = ""
    for x0, y0, x1, y1, txt in blocks:
        if (x0, y0, txt) == (ax0, ay0, atext):
            continue
        up = txt.upper()
        if any(ex in up for ex in exclude_keywords):
            continue
        if up in {"A0", "A1", "A2", "A3", "A4", "1:1", "2:1", "3:1", "PRODUCTION", "PROTOTYPE"}:
            continue
        # Title block values sit slightly right or slightly below the label
        dx = x0 - ax0
        dy = y0 - ay0
        if -40 <= dx <= 430 and -15 <= dy <= 110:
            dist = abs(dx) * 0.6 + abs(dy) * 1.4
            if dist < best_score:
                best_score = dist
                best_txt = txt
    return best_txt


def extract_diagram_prefill(
    db: Session,
    project: DrawingProject,
    store: QuotationStore,
    format_id: str = "format_01",
) -> dict[str, Any]:
    """Build quotation inputs pre-populated from the drawing's title block, notes, and dimensions."""
    analysis: dict[str, Any] = {}
    try:
        analysis = json.loads(project.analysis_json or "{}")
    except Exception:
        analysis = {}

    notes_info = analysis.get("notes_info") or {}
    blocks = _extract_pdf_blocks(Path(project.original_file or ""))
    full_pdf_text = "\n".join(b[4] for b in blocks)

    # Also inspect DrawingParameter + ExtractedDimension + inspection_state.json
    params = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == project.id).all()
    ext_dims = db.query(ExtractedDimension).filter(ExtractedDimension.drawing_id == project.id).all()
    param_texts = "\n".join(p.original_value or "" for p in params)
    combined_text = f"{full_pdf_text}\n{param_texts}"

    insp_state_path = OUTPUTS_DIR / project.id / "inspection" / "inspection_state.json"
    insp_rows: list[dict[str, Any]] = []
    if insp_state_path.exists():
        try:
            insp_data = json.loads(insp_state_path.read_text(encoding="utf-8"))
            insp_rows = insp_data.get("rows") or []
        except Exception:
            insp_rows = []

    # 1. Part Number
    part_number = str(notes_info.get("part_number") or notes_info.get("drawing_number") or "").strip()
    if not part_number and blocks:
        cand = _nearest_block_text(
            blocks,
            ("DRAWING NUMBER", "PART NUMBER", "PART NO", "DWG NO"),
            exclude_keywords=("SHEET", "SCALE", "CAD", "REF", "DATE", "SIZE", "TITLE"),
        )
        # Filter out generic labels
        for line in cand.splitlines():
            line_s = line.strip()
            if re.search(r"[A-Z0-9]{4,}", line_s) and not re.search(r"^(A\d|SHEET|SCALE)", line_s, re.I):
                part_number = line_s
                break
    if not part_number:
        # Fallback from filename if it contains a part-code like i83806b4359-exa
        m_fn = re.search(r"\b([A-Za-z]\d{4,}[A-Za-z0-9\-]*)\b", project.drawing_name or "")
        if m_fn:
            part_number = m_fn.group(1).upper()

    # 2. Part Name
    part_name = str(notes_info.get("part_title") or "").strip()
    if not part_name and blocks:
        cand_title = _nearest_block_text(
            blocks,
            ("TITLE:",),
            exclude_keywords=(
                "DRAWING NUMBER", "YEAR:", "DATE:", "PLACE", "ANGLE", "CAD", "PHASE",
                "SCALE", "SHEET", "TOLERANCE", "PROJECTION", "PRO E", "IDEAS", "CATIA",
                "SOLIDWORKS", "AUTOCAD", "UG", "Y14.5", "PROGRAM:", "REF:", "DRAWN",
                "CHECKED", "APPROVED", "CAD FILE", "CAD SYSTEM",
            ),
        )
        lines = [ln.strip() for ln in cand_title.splitlines() if ln.strip() and not re.fullmatch(r"20\d{2}", ln.strip())]
        if lines:
            part_name = " ".join(lines)
    if not part_name:
        part_name = _clean_filename_title(project.drawing_name)

    # 3. Material Spec / Grade
    material_grade = str(notes_info.get("material") or "").strip()
    if not material_grade:
        m_mat = re.search(r"MATERIAL\s*[:\-]\s*([^\n\r]+)", combined_text, re.I)
        if m_mat:
            material_grade = m_mat.group(1).strip()
    if not material_grade:
        # Look for common steel/aluminum grades in BOM/notes
        m_grade = re.search(r"\b(EN\s*\d+[A-Z]?|SAE\s*\d+(?:/\d+)?|AISI\s*\d+|SS\s*304|SS\s*316|AL\s*6061(?:-T6)?|IS\s*2062|C45)\b", combined_text, re.I)
        if m_grade:
            material_grade = m_grade.group(1).strip()

    # 4. Finish Weight (kg)
    finish_weight_kg = _parse_weight_kg(combined_text)
    if finish_weight_kg is None:
        # Check BOM row pattern like "1\nALTERNATOR PULLEY\n1\nEN8D\n0.58"
        for b in blocks:
            if "PULLEY" in b[4].upper() and re.search(r"\b0\.\d{2,3}\b|\b[1-9]\.\d{2}\b", b[4]):
                m_w = re.search(r"\b(\d+\.\d{2,3})\b", b[4])
                if m_w and 0.02 <= float(m_w.group(1)) <= 100.0:
                    finish_weight_kg = float(m_w.group(1))
                    break

    # 5. Outer Diameter & Overall Length from inspection_rows / DrawingParameter / ExtractedDimension
    diameters: list[float] = []
    lengths: list[float] = []

    for r in insp_rows:
        nom = r.get("nominal")
        if nom is None:
            continue
        try:
            val = float(nom)
        except Exception:
            continue
        if val <= 0:
            continue
        rtype = str(r.get("type") or "").lower()
        char_txt = str(r.get("original_value") or r.get("characteristic") or "")
        if rtype == "diameter" or "Ø" in char_txt:
            diameters.append(val)
        elif rtype == "linear" and val >= 5.0:
            lengths.append(val)

    for p in params:
        ov = str(p.original_value or "")
        desc = str(p.parameter_description or "").lower()
        if "ø" in ov.lower() or "diameter" in desc:
            for m in re.findall(r"(\d+(?:\.\d+)?)", ov):
                v = float(m)
                if 3.0 <= v <= 1500.0:
                    diameters.append(v)

    # Also check overall bounding dimensions from ExtractedDimension / auto.params
    auto_params = (analysis.get("auto") or {}).get("params") or {}
    ext_length = None
    ext_width = None
    ext_thick = None
    for ed in ext_dims:
        dn = (ed.dimension_name or "").lower()
        if ed.dimension_value is None:
            continue
        if "length" in dn:
            ext_length = float(ed.dimension_value)
        elif "width" in dn:
            ext_width = float(ed.dimension_value)
        elif "thickness" in dn or "height" in dn:
            ext_thick = float(ed.dimension_value)

    max_dia = max(diameters) if diameters else None
    if max_dia is None and auto_params.get("outer_diameter"):
        max_dia = float(auto_params["outer_diameter"])
    if max_dia is None and ext_width and ext_length and max(ext_width, ext_length) > 10:
        max_dia = max(ext_width, ext_length)

    # For rotational parts (pulley/shaft/flange), axial length is usually the main section-view linear length
    max_len = max(lengths) if lengths else None
    if max_len is None:
        max_len = ext_thick or float(auto_params.get("thickness") or 0) or None

    # 6. Assemble starter inputs for any active format (format_01..format_05)
    starter = get_starter_inputs(format_id, "blank") if format_id != "format_01" else get_blank_inputs()
    starter["header"]["part_name"] = part_name
    starter["header"]["part_number"] = part_number
    starter["header"]["quotation_date"] = dt.date.today().strftime("%d.%m.%Y")
    starter["header"]["notes"] = f"Auto-populated from drawing: {project.drawing_name}"

    matched_mat = None
    if material_grade:
        master_mats = store.list_master_data("materials").get("materials", [])
        norm_g = re.sub(r"[^A-Z0-9]", "", material_grade.upper())
        for m in master_mats:
            m_norm = re.sub(r"[^A-Z0-9]", "", (m["data"].get("grade") or m["name"]).upper())
            if m_norm and (m_norm in norm_g or norm_g in m_norm):
                matched_mat = m["data"]
                break

    if format_id == "format_01":
        if material_grade:
            starter["material"]["rm_spec_grade"] = material_grade
            if matched_mat:
                starter["material"]["landed_price_per_kg"] = float(matched_mat.get("landed_price_per_kg", 70.0))
                starter["material"]["scrap_rate_per_kg"] = float(matched_mat.get("scrap_rate_per_kg", 24.0))
                starter["material"]["material_density_g_cm3"] = float(matched_mat.get("density_g_cm3", 7.85))
                starter["material"]["scrap_ratio_pct"] = float(matched_mat.get("scrap_ratio_pct", 80.0))
        if max_dia and max_dia > 0:
            starter["material"]["input_dia_mm"] = round(max_dia, 2)
            starter["packing"]["part_w_mm"] = round(max_dia, 2)
            starter["packing"]["part_h_mm"] = round(max_dia, 2)
        if max_len and max_len > 0:
            starter["material"]["input_length_mm"] = round(max_len, 2)
            starter["packing"]["part_l_mm"] = round(max_len, 2)
        if finish_weight_kg is not None and finish_weight_kg > 0:
            starter["material"]["finish_weight_kg"] = round(finish_weight_kg, 3)
        if re.search(r"ZINC\s+TRIVALENT|PLATING|COATING", combined_text, re.I):
            if not any("PLATING" in op["operation"].upper() or "COAT" in op["process_description"].upper() for op in starter["operations"]):
                starter["operations"].append({
                    "id": "op_plating_auto", "operation": "PLATING", "machine": "O/S", "mhr": None,
                    "process_description": "ZINC TRIVALENT COATING", "mode": "fixed",
                    "nett_ct_secs": None, "et_ratio_pct": None, "manual_cost_pc": 0.0,
                })
    elif format_id == "format_02":
        if material_grade:
            starter["material"]["rm_spec_grade"] = material_grade
            if matched_mat:
                starter["material"]["rm_rate_per_kg"] = float(matched_mat.get("landed_price_per_kg", 74.0))
                starter["material"]["scrap_recovery_rate_per_kg"] = float(matched_mat.get("scrap_rate_per_kg", 26.0))
        if finish_weight_kg and finish_weight_kg > 0:
            starter["material"]["net_part_weight_kg"] = round(finish_weight_kg, 3)
            starter["material"]["gross_blank_weight_kg"] = round(finish_weight_kg * 1.28, 3)
    elif format_id == "format_03":
        if material_grade:
            starter["sheet"]["material_grade"] = material_grade
            if matched_mat:
                starter["sheet"]["sheet_rate_per_kg"] = float(matched_mat.get("landed_price_per_kg", 80.0))
                starter["sheet"]["scrap_rate_per_kg"] = float(matched_mat.get("scrap_rate_per_kg", 24.0))
                starter["sheet"]["density_g_cm3"] = float(matched_mat.get("density_g_cm3", 7.85))
        if max_dia and max_dia > 0:
            starter["sheet"]["blank_len_mm"] = round(max_dia, 1)
            starter["sheet"]["blank_wid_mm"] = round(max_dia, 1)
        if max_len and 0.4 <= max_len <= 25.0:
            starter["sheet"]["thickness_mm"] = round(max_len, 2)
    elif format_id == "format_04":
        if material_grade:
            starter["alloy"]["alloy_grade"] = material_grade
            if matched_mat:
                starter["alloy"]["alloy_rate_per_kg"] = float(matched_mat.get("landed_price_per_kg", 250.0))
                starter["alloy"]["runner_recovery_per_kg"] = float(matched_mat.get("scrap_rate_per_kg", 180.0))
        if finish_weight_kg and finish_weight_kg > 0:
            starter["alloy"]["net_casting_weight_kg"] = round(finish_weight_kg, 3)
    elif format_id == "format_05":
        if material_grade:
            starter["header"]["material_spec"] = material_grade
        if matched_mat and finish_weight_kg:
            starter["baseline"]["material_cost_pc"] = round(finish_weight_kg * float(matched_mat.get("landed_price_per_kg", 80.0)) * 1.25, 2)

    return {
        "inputs": starter,
        "extracted_summary": {
            "part_name": part_name,
            "part_number": part_number,
            "material": material_grade or None,
            "max_diameter_mm": round(max_dia, 2) if max_dia else None,
            "overall_length_mm": round(max_len, 2) if max_len else None,
            "finish_weight_kg": round(finish_weight_kg, 3) if finish_weight_kg else None,
            "has_plating_note": bool(re.search(r"ZINC\s+TRIVALENT|PLATING|COATING", combined_text, re.I)),
        },
    }
