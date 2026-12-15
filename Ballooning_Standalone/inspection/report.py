"""Stage 4 Inspection Report generator: Excel (openpyxl), PDF (ReportLab), and JSON.

Produces standardized Bill of Characteristics (BoC) deliverables from Stages 1-3:
1. Excel workbook with "Inspection Report" (real formulas for Min, Max, Result;
   blue extracted inputs; yellow empty Measured column; grey REF/datum/note rows;
   low-confidence highlights; Arial font; frozen header; autofilter) and
   "Notes & Summary" (title-block metadata, drawing notes, live COUNTIF counts,
   and full assumption log), plus optional LibreOffice recalculation check.
2. Landscape PDF report containing summary metadata, drawing image with balloons
   overlaid, inspection table, notes, and assumptions.
3. Structured JSON export of all extracted/validated characteristics and metadata.
"""

from __future__ import annotations

import datetime as dt
import io
import json
import logging
import os
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from xml.sax.saxutils import escape as xml_escape

from inspection.validate import render_debug_overlay

logger = logging.getLogger(__name__)

EXCEL_COLUMNS: tuple[str, ...] = (
    "Item",
    "Balloon #",
    "View",
    "Type",
    "Characteristic",
    "Unit",
    "Nominal",
    "Tol+",
    "Tol-",
    "Min",
    "Max",
    "Suggested method",
    "Measured",
    "Result",
    "Notes",
    "Sheet",
)

EXCEL_ERROR_TOKENS: frozenset[str] = frozenset(
    {"#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!", "Err:"}
)


def suggest_inspection_method(item: dict[str, Any]) -> str:
    """Choose a general shop-floor metrology method from class, size, and tolerance."""
    cls = str(item.get("cls", "")).lower()
    p = item.get("parsed") or {}
    if p.get("is_reference") or p.get("kind") == "REFERENCE":
        return "Reference Only (Not Inspected)"
    if cls == "datum_label":
        return "Datum Reference"
    if cls == "note":
        return "Drawing Note"
    if cls == "surface_finish":
        return "Surface Profilometer (Ra/Rz)"
    if cls == "radius_dim":
        return "Radius Gauge / Optical Comparator"
    if cls == "angle_dim":
        return "Bevel Protractor / Optical Comparator"
    if cls == "chamfer_dim":
        return "Chamfer Gauge / Optical Comparator"
    if cls == "gdt_frame":
        char_name = str(p.get("characteristic", "")).lower()
        if char_name in ("circular_runout", "total_runout", "circularity"):
            return "V-Block + Dial Indicator / CMM"
        if char_name in ("flatness", "parallelism", "perpendicularity"):
            return "Surface Plate + Dial Indicator / CMM"
        return "CMM"

    # Linear / diameter / depth
    nom = p.get("nominal")
    unit = str(p.get("unit") or "mm").lower()
    scale = 25.4 if unit in ("in", "inch", "inches") else 1.0
    nom_mm = float(nom) * scale if nom is not None else 25.0
    tp = p.get("tol_plus")
    tm = p.get("tol_minus")
    band_mm = None
    if tp is not None or tm is not None:
        band_mm = (abs(float(tp or 0.0)) + abs(float(tm or 0.0))) * scale

    if cls == "diameter_dim":
        if band_mm is not None and band_mm <= 0.04:
            return "Pin Gauge / Bore Micrometer" if nom_mm <= 25.0 else "Bore Gauge / CMM"
        return "Digital Caliper / Pin Gauge" if nom_mm <= 25.0 else "Digital Caliper / Micrometer"

    if band_mm is not None and band_mm <= 0.05:
        return "Micrometer / Height Gauge"
    if nom_mm > 300.0:
        return "Calibrated Steel Rule / CMM"
    return "Digital Caliper"


def _row_type_label(item: dict[str, Any]) -> str:
    cls = str(item.get("cls", "")).lower()
    p = item.get("parsed") or {}
    if p.get("is_reference") or p.get("kind") == "REFERENCE":
        return "reference"
    mapping = {
        "linear_dim": "linear",
        "diameter_dim": "diameter",
        "radius_dim": "radius",
        "angle_dim": "angle",
        "chamfer_dim": "chamfer",
        "gdt_frame": f"gdt:{p.get('characteristic', 'frame')}" if p.get("characteristic") else "gdt",
        "datum_label": "datum",
        "surface_finish": "surface_finish",
        "note": "note",
    }
    return mapping.get(cls, cls or "other")


def _extract_numeric_bounds(item: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical numeric input fields (Unit, Nominal, Tol+, Tol-, Min, Max) for Excel."""
    cls = str(item.get("cls", "")).lower()
    p = item.get("parsed") or {}
    is_ref = bool(p.get("is_reference") or p.get("kind") == "REFERENCE")

    if cls in ("datum_label", "note"):
        return {
            "unit": "",
            "nominal": None,
            "tol_plus": None,
            "tol_minus": None,
            "min": None,
            "max": None,
            "mode": "non_numeric",
        }

    if is_ref:
        return {
            "unit": str(p.get("unit") or ("deg" if cls == "angle_dim" else "mm")),
            "nominal": p.get("nominal"),
            "tol_plus": None,
            "tol_minus": None,
            "min": None,
            "max": None,
            "mode": "reference",
        }

    if cls == "gdt_frame":
        val = p.get("value")
        return {
            "unit": str(p.get("unit") or "mm"),
            "nominal": 0.0 if val is not None else None,
            "tol_plus": float(val) if val is not None else None,
            "tol_minus": 0.0 if val is not None else None,
            "min": 0.0 if val is not None else None,
            "max": float(val) if val is not None else None,
            "mode": "standard",
        }

    if cls == "surface_finish":
        val = p.get("value")
        return {
            "unit": str(p.get("unit") or "um"),
            "nominal": 0.0 if val is not None else None,
            "tol_plus": float(val) if val is not None else None,
            "tol_minus": 0.0 if val is not None else None,
            "min": 0.0 if val is not None else None,
            "max": float(val) if val is not None else None,
            "mode": "standard",
        }

    nom = p.get("nominal")
    tp = p.get("tol_plus")
    tm = p.get("tol_minus")
    vmin = p.get("min")
    vmax = p.get("max")
    unit = str(p.get("unit") or ("deg" if cls == "angle_dim" else "mm"))
    if cls == "angle_dim":
        unit = "deg"

    mode = "standard"
    if vmin == 0.0 and tm is None and tp == 0.0 and vmax is not None:
        # MAX-only limit such as R8 MAX -> lower bound 0, upper bound = Nominal + Tol+
        mode = "max_only"
    elif vmax is None and vmin is not None and tp is None and tm == 0.0:
        # MIN-only limit such as R5.5 MIN -> lower bound = Nominal - Tol-, no upper limit
        mode = "min_only"

    return {
        "unit": unit,
        "nominal": float(nom) if nom is not None else None,
        "tol_plus": float(tp) if tp is not None else None,
        "tol_minus": float(tm) if tm is not None else None,
        "min": float(vmin) if vmin is not None else (float(nom) - float(tm or 0.0) if nom is not None else None),
        "max": float(vmax) if vmax is not None else (float(nom) + float(tp or 0.0) if nom is not None else None),
        "mode": mode,
    }


def build_report_rows(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build ordered report rows: inspectable characteristics, reference rows, datums, notes."""
    del layout  # Characteristics already carry view_id / view_label from Stages 2-3
    chars = list(validated_result.get("characteristics") or [])
    refs = list(validated_result.get("reference_items") or [])
    datums = list(validated_result.get("datum_links") or [])
    notes = list(validated_result.get("notes") or [])

    # Fallback if raw items list was passed under "items"
    if not chars and isinstance(validated_result.get("items"), list):
        for it in validated_result["items"]:
            c = it.get("cls")
            p = it.get("parsed") or {}
            if it.get("in_ignored_view") or c == "balloon":
                continue
            if c == "datum_label":
                datums.append(it)
            elif c == "note":
                notes.append(it)
            elif p.get("is_reference") or p.get("kind") == "REFERENCE":
                refs.append(it)
            else:
                chars.append(it)

    rows: list[dict[str, Any]] = []
    idx = 0

    def _make_row(it: dict[str, Any], category: str) -> dict[str, Any]:
        nonlocal idx
        idx += 1
        p = it.get("parsed") or {}
        bounds = _extract_numeric_bounds(it)

        notes_parts: list[str] = []
        if category == "reference":
            notes_parts.append("REF - Reference dimension, not inspected")
        elif category == "datum":
            lf = it.get("linked_feature") or {}
            if lf.get("feature_type") and lf.get("feature_type") != "unknown":
                notes_parts.append(f"Datum feature: {lf['feature_type']} ({lf.get('method', '')})")
            if p.get("linked_gdt_ids"):
                notes_parts.append(f"Used by GD&T: {len(p['linked_gdt_ids'])}")
        elif category == "inspectable":
            if it.get("cls") in ("gdt_frame", "surface_finish"):
                notes_parts.append("Max allowable deviation/roughness (Nominal=0)")
            if p.get("qty") and int(p["qty"]) > 1:
                notes_parts.append(f"Qty: {p['qty']}x")
            if p.get("alt_value") is not None:
                alt_u = p.get("alt_unit") or ""
                notes_parts.append(f"Dual: {float(p['alt_value']):g} {alt_u}".strip())
            if p.get("note"):
                notes_parts.append(str(p["note"]))
            if p.get("classification") in ("KEY", "SC", "CC"):
                notes_parts.append(f"Class: {p['classification']}")
            if it.get("balloon_source") == "added":
                notes_parts.append("Source: added")
            if it.get("association_method") in ("nearest", "nearest_neighbor"):
                notes_parts.append("Linked via nearest-neighbor fallback")
            seen_notes_lc = {part.strip().lower() for part in notes_parts}
            for msg in it.get("validation_messages") or []:
                ms = str(msg).strip()
                if ms and ms.lower() not in seen_notes_lc:
                    notes_parts.append(ms)
                    seen_notes_lc.add(ms.lower())

        char_text = str(it.get("text") or "").strip()
        if category == "datum" and not char_text.lower().startswith("datum"):
            d_let = str(p.get("datum") or char_text).strip(" -|[]")
            char_text = f"Datum {d_let}"
        orig_val = str(it.get("original_value") or it.get("raw_text") or char_text).strip()

        conf = float(it.get("confidence", 0.85))
        needs_rev = bool(it.get("needs_review")) or (category == "inspectable" and conf < 0.70)

        bnums_list = it.get("balloon_numbers")
        if category == "reference":
            balloon_cell: Any = "REF"
        elif category in ("inspectable", "note"):
            if isinstance(bnums_list, list) and len(bnums_list) > 1:
                balloon_cell = ", ".join(str(x) for x in bnums_list if x is not None)
            elif isinstance(bnums_list, list) and len(bnums_list) == 1:
                balloon_cell = bnums_list[0]
            elif it.get("balloon_number") is not None:
                balloon_cell = it.get("balloon_number")
            else:
                balloon_cell = "" if category == "note" else None
        else:
            balloon_cell = ""

        has_bnum = bool(
            (isinstance(bnums_list, list) and any(x is not None for x in bnums_list))
            or it.get("balloon_number") is not None
        )
        b_source = str(
            it.get("balloon_source")
            or ("existing" if (has_bnum and category in ("inspectable", "note")) else "none")
        )

        return {
            "item": idx,
            "balloon": balloon_cell,
            "balloon_numbers": list(bnums_list) if isinstance(bnums_list, list) else ([it.get("balloon_number")] if it.get("balloon_number") is not None else []),
            "source": b_source,
            "classification": p.get("classification") or "none",
            "association_method": it.get("association_method"),
            "bbox": list(it["bbox"]) if it.get("bbox") else None,
            "balloon_bbox": list(it["balloon_bbox"]) if it.get("balloon_bbox") else None,
            "page": it.get("page", 1),
            "view": str(it.get("view_label") or ("Sheet" if category in ("datum", "note") else "Unassigned")),
            "type": _row_type_label(it),
            "characteristic": char_text,
            "original_value": orig_val,
            "unit": bounds["unit"],
            "nominal": bounds["nominal"],
            "tol_plus": bounds["tol_plus"],
            "tol_minus": bounds["tol_minus"],
            "min": bounds["min"],
            "max": bounds["max"],
            "bounds_mode": bounds["mode"],
            "suggested_method": suggest_inspection_method(it),
            "measured": None,
            "result": "REF" if category == "reference" else ("-" if category in ("datum", "note") else ""),
            "notes": "; ".join(notes_parts),
            "category": category,  # inspectable | reference | datum | note
            "confidence": round(conf, 4),
            "needs_review": needs_rev,
            "validation_flags": list(it.get("validation_flags") or []),
            "alt_value": p.get("alt_value"),
            "alt_unit": p.get("alt_unit"),
            "id": it.get("id"),
        }

    for it in chars:
        rows.append(_make_row(it, "inspectable"))
    for it in refs:
        rows.append(_make_row(it, "reference"))
    for it in datums:
        rows.append(_make_row(it, "datum"))
    for it in notes:
        rows.append(_make_row(it, "note"))
    return rows


def _resolve_completeness(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    drawing_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    di = drawing_info or {}
    vr = validated_result or {}
    comp = (
        vr.get("completeness")
        or (vr.get("validation_summary") or {}).get("completeness")
        or di.get("completeness")
    )
    if isinstance(comp, dict) and "unclaimed_digit_tokens" in comp:
        return dict(comp)

    toks = di.get("tokens") or vr.get("tokens")
    if isinstance(toks, (list, tuple)):
        from inspection.detect import compute_completeness_summary

        items = [
            it for it in (vr.get("all_items") or vr.get("characteristics") or vr.get("items") or [])
            if not it.get("in_ignored_view")
        ]
        ignored = [it for it in (vr.get("all_items") or []) if it.get("in_ignored_view")]
        return compute_completeness_summary(items, toks, layout, ignored_items=ignored)

    n_chars = len(vr.get("characteristics") or vr.get("items") or [])
    return {
        "items_detected": n_chars,
        "digit_tokens_total": 0,
        "digit_tokens_claimed": 0,
        "unclaimed_digit_tokens": 0,
        "unclaimed_ratio": 0.0,
        "possibly_incomplete": False,
        "status": "ok",
        "reason": f"{n_chars} items detected (OCR token list unavailable for completeness ratio)",
    }


def collect_assumptions(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    *,
    drawing_info: dict[str, Any] | None = None,
    recalc_info: dict[str, Any] | None = None,
) -> list[str]:
    """Build a transparent, exhaustive list of every pipeline assumption."""
    layout = layout or {}
    drawing_info = drawing_info or {}
    md = (layout.get("title_block") or {}).get("metadata") or {}
    rows = list(validated_result.get("characteristics") or [])
    assumptions: list[str] = []

    emb_cov = float(drawing_info.get("embedded_image_coverage") or 0.0)
    page_kind = str(drawing_info.get("page_kind") or "").upper()
    if drawing_info.get("has_text_layer") and (page_kind == "HYBRID" or emb_cov >= 0.05):
        ocr_cnt = int(drawing_info.get("ocr_image_callout_count") or 0)
        assumptions.append(
            f"Hybrid PDF detected: vector text layer extracted via PyMuPDF and embedded raster image(s) "
            f"({emb_cov * 100.0:.0f}% of the page) processed by OCR ({ocr_cnt} callouts)."
        )
    elif drawing_info.get("has_text_layer"):
        if str(drawing_info.get("ocr_engine") or "").lower() == "ezdxf":
            assumptions.append("Geometry and text extracted directly from CAD vector entities via ezdxf (OCR bypassed for highest accuracy).")
        else:
            assumptions.append("Text extracted directly from PDF vector text layer via PyMuPDF (OCR bypassed for highest accuracy).")
    elif drawing_info.get("ocr_engine"):
        assumptions.append(f"Drawing text extracted via OCR backend: {drawing_info['ocr_engine']}.")

    yolo_status = drawing_info.get("yolo_status") or validated_result.get("yolo_status")
    if isinstance(yolo_status, dict) and yolo_status.get("message"):
        assumptions.append(f"Detection backend: {yolo_status['message']}")

    unit = md.get("units") or "mm"
    assumptions.append(f"Default linear unit assumed as '{unit}' for dimensions without an explicit unit suffix.")

    proj = md.get("projection")
    if proj:
        assumptions.append(f"Drawing projection read/inferred as '{proj}'.")
    else:
        assumptions.append("Projection standard not confirmed in title block; view assignment based on spatial regions.")

    gen_tol_assumed = [
        str(c.get("text", "")).strip()
        for c in rows
        if "general tolerance" in str((c.get("parsed") or {}).get("note") or "").lower()
    ]
    if gen_tol_assumed:
        spec = md.get("general_tolerance_text") or "title-block general tolerance"
        assumptions.append(
            f"General tolerance ({spec}) applied to {len(gen_tol_assumed)} dimension(s) missing explicit tolerances: {', '.join(gen_tol_assumed[:8])}."
        )

    if any(c.get("balloon_source") == "auto" for c in rows):
        assumptions.append(
            "No existing inspection balloons found; characteristics auto-numbered deterministically by view, top-to-bottom, left-to-right."
        )
    elif validated_result.get("has_existing_balloons"):
        assumptions.append("Existing/software-assigned balloon numbers were preserved.")
    if any(c.get("balloon_source") == "added" for c in rows):
        assumptions.append(
            "Mixed numbering applied: existing balloon numbers were preserved and unlinked inspectable characteristics were assigned sequential 'added' numbers."
        )
    seq_warns = list(validated_result.get("balloon_sequence_warnings") or [])
    if seq_warns:
        assumptions.append(f"Balloon sequence gaps flagged for review: {', '.join(str(w) for w in seq_warns)}.")

    nn_links = [
        ", ".join(str(x) for x in (c.get("balloon_numbers") or [c.get("balloon_number")]) if x is not None)
        for c in rows
        if c.get("association_method") in ("nearest", "nearest_neighbor")
    ]
    if nn_links:
        assumptions.append(
            f"Balloon(s) {', '.join(nn_links)} linked using nearest-neighbor fallback because no continuous leader line was detected."
        )

    iso_views = [v for v in (layout.get("views") or []) if v.get("ignore_for_inspection")]
    if iso_views:
        assumptions.append(
            f"Excluded {len(iso_views)} isometric view(s) from inspection characteristics."
        )

    if any(c.get("cls") in ("gdt_frame", "surface_finish") for c in rows):
        assumptions.append(
            "GD&T tolerances and Surface Finish Ra/Rz limits are modeled in Excel as Nominal=0, Tol+=allowable limit, Min=0, Max=allowable limit."
        )

    refs = validated_result.get("reference_items") or []
    if refs:
        assumptions.append(f"{len(refs)} bracketed reference dimension(s) marked REF and excluded from PASS/FAIL inspection.")

    if recalc_info:
        assumptions.append(f"Spreadsheet formula verification: {recalc_info.get('message', '')}")

    comp = _resolve_completeness(validated_result, layout, drawing_info)
    if comp.get("possibly_incomplete"):
        b_unc = comp.get("body_unclaimed", comp.get("unclaimed_digit_tokens", 0))
        b_tot = comp.get("body_digit_tokens", comp.get("digit_tokens_total", 0))
        b_rat = float(comp.get("ratio", comp.get("unclaimed_ratio", 0.0)))
        assumptions.append(
            f"Completeness alert: {comp.get('status', 'possibly incomplete')} — "
            f"{comp.get('items_detected', 0)} items detected vs "
            f"{b_unc}/{b_tot} "
            f"unclaimed body digit-bearing OCR tokens (ratio={b_rat:.2f})."
        )

    return assumptions


def _find_libreoffice() -> Optional[str]:
    found = shutil.which("soffice") or shutil.which("libreoffice")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/usr/bin/soffice",
        "/usr/bin/libreoffice",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def _atomic_replace(tmp_path: Path, target_path: Path) -> None:
    """Atomically move `tmp_path` onto `target_path`, cleaning up on failure."""
    try:
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(target_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically via a sibling temp file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(content, encoding=encoding)
        _atomic_replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _audit_formulas_syntax(xlsx_path: Path) -> dict[str, Any]:
    if not xlsx_path.is_file() or not zipfile.is_zipfile(xlsx_path):
        raise zipfile.BadZipFile(f"Invalid or corrupt xlsx file: {xlsx_path}")
    wb = load_workbook(xlsx_path, data_only=False)
    formula_count = 0
    syntax_errors: list[str] = []
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                val = cell.value
                if isinstance(val, str):
                    if val.startswith("="):
                        formula_count += 1
                        if val.count("(") != val.count(")"):
                            syntax_errors.append(f"{ws.title}!{cell.coordinate}: unbalanced parens in {val}")
                    elif any(err in val for err in EXCEL_ERROR_TOKENS):
                        syntax_errors.append(f"{ws.title}!{cell.coordinate}: literal error token {val}")
    return {
        "formula_count": formula_count,
        "syntax_errors": syntax_errors,
    }


def recalculate_and_verify_xlsx(xlsx_path: str | Path, timeout_sec: int = 45) -> dict[str, Any]:
    """Run LibreOffice headless recalculation if installed and confirm zero formula errors."""
    path = Path(xlsx_path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise zipfile.BadZipFile(f"Invalid or corrupt xlsx file: {path}")
    syntax_audit = _audit_formulas_syntax(path)
    soffice = _find_libreoffice()
    if not soffice:
        msg = (
            f"LibreOffice (soffice) not available on host; verified {syntax_audit['formula_count']} "
            "Excel formulas via Python syntax audit (0 syntax errors), live engine recalculation not run."
        )
        logger.info(msg)
        return {
            "libreoffice_available": False,
            "recalculated": False,
            "formula_count": syntax_audit["formula_count"],
            "formula_errors": syntax_audit["syntax_errors"],
            "zero_formula_errors": len(syntax_audit["syntax_errors"]) == 0,
            "message": msg,
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)
        cmd = [
            soffice,
            "--headless",
            "--norestore",
            "--convert-to",
            "xlsx",
            "--outdir",
            str(out_dir),
            str(path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
        except Exception as exc:
            msg = f"LibreOffice invocation failed ({exc}); syntax audit found {len(syntax_audit['syntax_errors'])} error(s)."
            logger.warning(msg)
            return {
                "libreoffice_available": True,
                "recalculated": False,
                "formula_count": syntax_audit["formula_count"],
                "formula_errors": syntax_audit["syntax_errors"] + [str(exc)],
                "zero_formula_errors": False,
                "message": msg,
            }

        converted = out_dir / path.name
        if proc.returncode != 0 or not converted.is_file() or not zipfile.is_zipfile(converted):
            err_txt = (proc.stderr or proc.stdout or f"exit={proc.returncode} / invalid zip").strip()
            msg = f"LibreOffice recalculation failed ({err_txt})."
            logger.warning(msg)
            return {
                "libreoffice_available": True,
                "recalculated": False,
                "formula_count": syntax_audit["formula_count"],
                "formula_errors": syntax_audit["syntax_errors"] + [err_txt],
                "zero_formula_errors": False,
                "message": msg,
            }

        # Inspect evaluated cached values produced by LibreOffice
        wb_eval = load_workbook(converted, data_only=True)
        eval_errors: list[str] = list(syntax_audit["syntax_errors"])
        for ws in wb_eval.worksheets:
            for row in ws.iter_rows():
                for cell in row:
                    val = cell.value
                    if isinstance(val, str) and any(tok in val for tok in EXCEL_ERROR_TOKENS):
                        eval_errors.append(f"{ws.title}!{cell.coordinate}: {val}")

        # Persist LibreOffice-recalculated workbook atomically (preserves formulas + cached values)
        if not eval_errors:
            tmp_lo = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp.xlsx")
            try:
                shutil.copy2(converted, tmp_lo)
                _atomic_replace(tmp_lo, path)
            except Exception:
                tmp_lo.unlink(missing_ok=True)
                raise

        msg = (
            f"LibreOffice recalculated {syntax_audit['formula_count']} formulas with 0 errors."
            if not eval_errors
            else f"LibreOffice recalculation detected {len(eval_errors)} formula error(s): {eval_errors[:5]}"
        )
        return {
            "libreoffice_available": True,
            "recalculated": True,
            "formula_count": syntax_audit["formula_count"],
            "formula_errors": eval_errors,
            "zero_formula_errors": len(eval_errors) == 0,
            "message": msg,
        }


def _normalize_rotational_profile_report(
    rotational_profile: dict[str, Any] | None,
) -> Optional[dict[str, Any]]:
    """Normalize feature_spec/validation3d rotational_profile into an honest report summary."""
    if not isinstance(rotational_profile, dict) or not rotational_profile:
        return None
    val = rotational_profile.get("validation") or {}
    stations_raw = list(rotational_profile.get("stations") or [])
    stations_sorted = sorted(
        stations_raw,
        key=lambda st: (int(st.get("sequence") or 0), str(st.get("station_id") or "")),
    )
    unit = str(rotational_profile.get("unit") or "mm")
    conflicts = list(rotational_profile.get("conflicts") or [])
    duplicates = list(rotational_profile.get("duplicates") or [])
    missing_dims = list(rotational_profile.get("missing_dimensions") or [])
    ambiguous_dims = list(rotational_profile.get("ambiguous_dimensions") or [])
    ordering_valid = bool(val.get("ordering_valid"))
    boundary_valid = bool(val.get("boundary_valid"))
    complete = bool(val.get("complete"))
    val_errors = [str(e) for e in (val.get("errors") or []) if e]
    val_warnings = [str(w) for w in (val.get("warnings") or []) if w]
    reasons: list[str] = list(
        dict.fromkeys(
            [
                *(str(r) for r in (rotational_profile.get("manual_review_reasons") or []) if r),
                *val_errors,
                *val_warnings,
            ]
        )
    )

    station_rows: list[dict[str, Any]] = []
    taper_rows: list[dict[str, Any]] = []
    excluded_ids: list[str] = []
    for st in stations_sorted:
        sid = str(st.get("station_id") or "")
        seg_type = str(st.get("segment_type") or "unknown")
        excluded = bool(st.get("excluded_from_auto_build"))
        if excluded and sid:
            excluded_ids.append(sid)
        is_taper = seg_type == "tapered"
        modeled = bool(st.get("modeled_in_cad")) if "modeled_in_cad" in st else False
        if "modeled_in_cad" not in st:
            modeled = False  # Never claim unconfirmed physical CAD modeling from metadata alone
        for rr in (st.get("review_reasons") or []):
            rtxt = f"{sid}: {rr}" if sid and not str(rr).startswith(f"{sid}:") else str(rr)
            if rtxt and rtxt not in reasons:
                reasons.append(rtxt)
        row = {
            "station_id": sid,
            "sequence": st.get("sequence"),
            "segment_type": seg_type,
            "transition_type": st.get("transition_type") or "unknown",
            "diameter": st.get("diameter"),
            "start_diameter": st.get("start_diameter"),
            "end_diameter": st.get("end_diameter"),
            "taper_angle_deg": st.get("taper_angle_deg"),
            "axial_length": st.get("axial_length"),
            "z_start": st.get("z_start"),
            "z_end": st.get("z_end"),
            "station_status": st.get("station_status") or "resolved",
            "excluded_from_auto_build": excluded,
            "modeled_in_cad": modeled,
            "source_view_id": st.get("source_view_id"),
            "source_view_type": st.get("source_view_type"),
            "source_view_label": st.get("source_view_label"),
            "source_dim_id": st.get("source_dim_id"),
            "source_text": st.get("source_text"),
            "length_source_dim_id": st.get("length_source_dim_id"),
            "length_source_text": st.get("length_source_text"),
            "confidence": st.get("confidence"),
            "confidence_level": st.get("confidence_level"),
            "needs_review": bool(st.get("needs_review")),
        }
        station_rows.append(row)
        if is_taper:
            taper_rows.append(
                {
                    "station_id": sid,
                    "sequence": st.get("sequence"),
                    "start_diameter": st.get("start_diameter"),
                    "end_diameter": st.get("end_diameter"),
                    "taper_angle_deg": st.get("taper_angle_deg"),
                    "axial_length": st.get("axial_length"),
                    "modeled_in_cad": modeled,
                    "excluded_from_auto_build": excluded,
                }
            )
            if not modeled:
                t_msg = f"{sid}: Tapered station is metadata-only (not physically modeled in CAD)."
                if t_msg not in reasons:
                    reasons.append(t_msg)

    for c in conflicts:
        c_msg = str(c.get("reason") or f"Conflict on {c.get('basis') or 'dimension'} ({c.get('values')}).")
        if c_msg not in reasons:
            reasons.append(c_msg)
    for m in missing_dims:
        m_msg = f"Missing {m.get('missing') or 'dimension'}" + (f" ({m['text']})" if m.get("text") else "")
        if m_msg not in reasons:
            reasons.append(m_msg)
    for a in ambiguous_dims:
        a_msg = str(a.get("reason") or "Ambiguous rotational dimension.")
        if a_msg not in reasons:
            reasons.append(a_msg)

    station_count = int(
        rotational_profile.get("station_count")
        if rotational_profile.get("station_count") is not None
        else len(station_rows)
    )
    resolved_count = int(
        rotational_profile.get("resolved_station_count")
        if rotational_profile.get("resolved_station_count") is not None
        else sum(1 for s in station_rows if not s["excluded_from_auto_build"])
    )
    is_valid = (
        bool(rotational_profile.get("valid"))
        if "valid" in rotational_profile
        else (ordering_valid and boundary_valid and not conflicts and not val_errors and station_count > 0 and resolved_count > 0)
    )
    manual_review = bool(
        rotational_profile.get("manual_review_required")
        or val.get("manual_review_required")
        or (not is_valid)
        or (not complete)
        or missing_dims
        or ambiguous_dims
        or excluded_ids
        or any(not t["modeled_in_cad"] for t in taper_rows)
    )
    return {
        "schema_version": rotational_profile.get("schema_version") or "1.0",
        "unit": unit,
        "profile_kind": rotational_profile.get("profile_kind") or "unknown",
        "valid": is_valid,
        "ordering_valid": ordering_valid,
        "boundary_valid": boundary_valid,
        "complete": complete,
        "manual_review_required": manual_review,
        "manual_review_reasons": reasons,
        "station_count": station_count,
        "resolved_station_count": resolved_count,
        "outer_max_diameter": rotational_profile.get("outer_max_diameter"),
        "total_axial_length": rotational_profile.get("total_axial_length"),
        "stations": station_rows,
        "taper_stations": taper_rows,
        "duplicates": duplicates,
        "conflicts": conflicts,
        "missing_dimensions": missing_dims,
        "ambiguous_dimensions": ambiguous_dims,
        "excluded_station_ids": list(dict.fromkeys([*(rotational_profile.get("excluded_station_ids") or []), *excluded_ids])),
    }


def _populate_notes_summary_sheet(
    ws: Any,
    last_report_row: int,
    layout: dict[str, Any],
    notes: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    assumptions: Sequence[str],
    drawing_name: str,
    completeness: dict[str, Any] | None = None,
    rotational_profile: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Write Sheet 'Notes & Summary' and return key formula cell references for rewriting assumptions."""
    font_title = Font(name="Arial", size=14, bold=True, color="FFFFFF")
    font_section = Font(name="Arial", size=11, bold=True, color="0F172A")
    font_label = Font(name="Arial", size=10, bold=True, color="1E293B")
    font_blue = Font(name="Arial", size=10, bold=False, color="0000CC")
    font_body = Font(name="Arial", size=10, color="111827")

    fill_banner = PatternFill("solid", fgColor="0F172A")
    fill_section = PatternFill("solid", fgColor="E2E8F0")
    fill_key = PatternFill("solid", fgColor="F8FAFC")
    fill_pass = PatternFill("solid", fgColor="DCFCE7")
    fill_fail = PatternFill("solid", fgColor="FEE2E2")
    fill_pend = PatternFill("solid", fgColor="FEF9C3")

    thin = Side(border_style="thin", color="CBD5E1")
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Banner
    ws.merge_cells("A1:D1")
    ws["A1"] = f"NANVI INSPECTION SUMMARY & NOTES{(' — ' + drawing_name) if drawing_name else ''}"
    ws["A1"].font = font_title
    ws["A1"].fill = fill_banner
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    # Section 1: Live PASS/FAIL/Pending Counts (COUNTIF)
    r = 3
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
    ws.cell(r, 1, "LIVE INSPECTION STATUS (COUNTIF FORMULAS)").font = font_section
    ws.cell(r, 1).fill = fill_section
    r += 1

    has_data = last_report_row >= 2
    rng = f"'Inspection Report'!N2:N{last_report_row}"
    f_pass = f'=COUNTIF({rng},"PASS")' if has_data else 0
    f_fail = f'=COUNTIF({rng},"FAIL")' if has_data else 0
    f_pend = f'=COUNTIF({rng},"")' if has_data else 0
    f_ref = f'=COUNTIF({rng},"REF")' if has_data else 0

    pass_row = r
    ws.cell(r, 1, "PASS Count").font = font_label
    ws.cell(r, 1).fill = fill_key
    c_pass = ws.cell(r, 2, f_pass)
    c_pass.font = Font(name="Arial", size=11, bold=True, color="166534")
    c_pass.fill = fill_pass
    ws.cell(r, 3, "Inspectable items passing tolerance").font = font_body

    fail_row = r + 1
    ws.cell(fail_row, 1, "FAIL Count").font = font_label
    ws.cell(fail_row, 1).fill = fill_key
    c_fail = ws.cell(fail_row, 2, f_fail)
    c_fail.font = Font(name="Arial", size=11, bold=True, color="991B1B")
    c_fail.fill = fill_fail
    ws.cell(fail_row, 3, "Inspectable items outside limits").font = font_body

    pend_row = r + 2
    ws.cell(pend_row, 1, "Pending Count").font = font_label
    ws.cell(pend_row, 1).fill = fill_key
    c_pend = ws.cell(pend_row, 2, f_pend)
    c_pend.font = Font(name="Arial", size=11, bold=True, color="854D0E")
    c_pend.fill = fill_pend
    ws.cell(pend_row, 3, "Awaiting measured input").font = font_body

    tot_row = r + 3
    ws.cell(tot_row, 1, "Total Inspectable").font = font_label
    ws.cell(tot_row, 1).fill = fill_key
    ws.cell(tot_row, 2, f"=SUM(B{pass_row}:B{pend_row})").font = Font(name="Arial", size=11, bold=True)
    ws.cell(tot_row, 3, "PASS + FAIL + Pending").font = font_body

    ref_row = r + 4
    ws.cell(ref_row, 1, "Reference (REF) Count").font = font_label
    ws.cell(ref_row, 1).fill = fill_key
    ws.cell(ref_row, 2, f_ref).font = font_body
    ws.cell(ref_row, 3, "Reference dimensions excluded from PASS/FAIL").font = font_body

    rev_count = sum(1 for row in rows if row.get("needs_review"))
    rev_row = r + 5
    ws.cell(rev_row, 1, "Flagged / Needs Review").font = font_label
    ws.cell(rev_row, 1).fill = fill_key
    ws.cell(rev_row, 2, rev_count).font = font_blue
    ws.cell(rev_row, 3, "Validation alerts or confidence < 0.70").font = font_body

    comp = completeness or {}
    det_row = r + 6
    ws.cell(det_row, 1, "Items Detected").font = font_label
    ws.cell(det_row, 1).fill = fill_key
    ws.cell(det_row, 2, int(comp.get("items_detected", len(rows)))).font = font_blue
    ws.cell(det_row, 3, "Active items extracted by Stage 3 detector").font = font_body

    unc_row = r + 7
    unc_cnt = int(comp.get("body_unclaimed", comp.get("unclaimed_digit_tokens", 0)))
    dig_tot = int(comp.get("body_digit_tokens", comp.get("digit_tokens_total", 0)))
    unc_rat = float(comp.get("ratio", comp.get("unclaimed_ratio", 0.0)))
    ws.cell(unc_row, 1, "Unclaimed Body Digit OCR Tokens").font = font_label
    ws.cell(unc_row, 1).fill = fill_key
    ws.cell(unc_row, 2, f"{unc_cnt} / {dig_tot} (ratio={unc_rat:.2f})").font = font_blue
    ws.cell(unc_row, 3, "Digit-bearing drawing BODY OCR tokens not claimed by any parsed item").font = font_body

    comp_row = r + 8
    comp_status = str(comp.get("status") or ("possibly incomplete" if comp.get("possibly_incomplete") else "ok"))
    ws.cell(comp_row, 1, "Completeness Status").font = font_label
    ws.cell(comp_row, 1).fill = fill_key
    c_comp = ws.cell(comp_row, 2, comp_status)
    if comp.get("possibly_incomplete"):
        c_comp.font = Font(name="Arial", size=10, bold=True, color="991B1B")
        c_comp.fill = fill_fail
    else:
        c_comp.font = Font(name="Arial", size=10, bold=True, color="166534")
        c_comp.fill = fill_pass
    ws.cell(comp_row, 3, str(comp.get("reason") or "")).font = font_body

    for rr in range(pass_row, comp_row + 1):
        for cc in range(1, 5):
            ws.cell(rr, cc).border = border_all

    # Section 2: Title-block Metadata
    r = comp_row + 2
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
    ws.cell(r, 1, "TITLE BLOCK METADATA").font = font_section
    ws.cell(r, 1).fill = fill_section
    r += 1

    md = (layout.get("title_block") or {}).get("metadata") or {}
    tb_fields = (
        ("Drawing File", drawing_name or ""),
        ("Drawing Number", md.get("drawing_number") or ""),
        ("Revision", md.get("revision") or ""),
        ("Material", md.get("material") or ""),
        ("Finish / Coating", md.get("finish") or ""),
        ("Scale", md.get("scale") or ""),
        ("Projection", md.get("projection") or ""),
        ("Units", md.get("units") or "mm"),
        ("Weight", md.get("weight") or ""),
        ("General Tolerance", md.get("general_tolerance_text") or ""),
    )
    for key, val in tb_fields:
        ws.cell(r, 1, key).font = font_label
        ws.cell(r, 1).fill = fill_key
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
        c_val = ws.cell(r, 2, str(val))
        c_val.font = font_blue
        c_val.alignment = Alignment(wrap_text=True, vertical="center")
        for cc in range(1, 5):
            ws.cell(r, cc).border = border_all
        r += 1

    # Section 3: Drawing Notes
    r += 1
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
    ws.cell(r, 1, "EXTRACTED DRAWING NOTES").font = font_section
    ws.cell(r, 1).fill = fill_section
    r += 1

    if notes:
        for idx_n, n in enumerate(notes, start=1):
            ws.cell(r, 1, f"Note {idx_n}").font = font_label
            ws.cell(r, 1).fill = fill_key
            ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
            c_nt = ws.cell(r, 2, str(n.get("text", "")))
            c_nt.font = font_blue
            c_nt.alignment = Alignment(wrap_text=True, vertical="center")
            for cc in range(1, 5):
                ws.cell(r, cc).border = border_all
            r += 1
    else:
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
        ws.cell(r, 1, "No numbered drawing notes detected.").font = font_body
        r += 1

    # Section 4: Rotational Profile Summary (metadata-only; never implies physical CAD modeling when unmodeled)
    rot_norm = _normalize_rotational_profile_report(rotational_profile)
    if rot_norm is not None:
        r += 1
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
        ws.cell(r, 1, "ROTATIONAL PROFILE SUMMARY").font = font_section
        ws.cell(r, 1).fill = fill_section
        r += 1

        rot_unit = rot_norm["unit"]
        od_str = f"Ø{float(rot_norm['outer_max_diameter']):g} {rot_unit}" if rot_norm["outer_max_diameter"] is not None else "-"
        len_str = f"{float(rot_norm['total_axial_length']):g} {rot_unit}" if rot_norm["total_axial_length"] is not None else "-"
        status_label = (
            "INVALID / CONFLICT" if not rot_norm["valid"]
            else ("REVIEW REQUIRED" if rot_norm["manual_review_required"] else "VALID")
        )
        taper_summary = (
            ", ".join(
                f"{t['station_id']}: Ø{t['start_diameter']}->Ø{t['end_diameter']} "
                f"(L={t['axial_length']}, modeled_in_cad={t['modeled_in_cad']})"
                for t in rot_norm["taper_stations"]
            )
            if rot_norm["taper_stations"]
            else "None"
        )
        rot_kv = (
            ("Profile Kind / Unit", f"{rot_norm['profile_kind']} ({rot_unit}) | OD {od_str}, Total L {len_str}"),
            ("Validation & Review Status", f"{status_label} | ordering={rot_norm['ordering_valid']} | boundary={rot_norm['boundary_valid']} | manual_review={rot_norm['manual_review_required']}"),
            ("Station Counts", f"{rot_norm['resolved_station_count']}/{rot_norm['station_count']} resolved | Excluded: {', '.join(rot_norm['excluded_station_ids']) or 'None'}"),
            ("Taper Stations", taper_summary),
            ("Duplicates / Conflicts", f"Duplicates: {len(rot_norm['duplicates'])} | Conflicts: {len(rot_norm['conflicts'])}"),
            ("Missing / Ambiguous Dims", f"Missing: {len(rot_norm['missing_dimensions'])} | Ambiguous: {len(rot_norm['ambiguous_dimensions'])}"),
            ("Manual Review Reasons", "; ".join(rot_norm["manual_review_reasons"]) or "None"),
        )
        for key, val_txt in rot_kv:
            ws.cell(r, 1, key).font = font_label
            ws.cell(r, 1).fill = fill_key
            ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
            c_rv = ws.cell(r, 2, str(val_txt))
            c_rv.font = font_blue if key != "Validation & Review Status" else Font(
                name="Arial",
                size=10,
                bold=True,
                color="991B1B" if not rot_norm["valid"] else ("854D0E" if rot_norm["manual_review_required"] else "166534"),
            )
            c_rv.alignment = Alignment(wrap_text=True, vertical="center")
            for cc in range(1, 5):
                ws.cell(r, cc).border = border_all
            r += 1

        for st in rot_norm["stations"]:
            dia_lbl = (
                f"Ø{st['start_diameter']}->Ø{st['end_diameter']}"
                + (f" ({st['taper_angle_deg']}°)" if st.get("taper_angle_deg") is not None else "")
                if st["segment_type"] == "tapered"
                else (f"Ø{st['diameter']}" if st.get("diameter") is not None else "Ø?")
            )
            len_lbl = f"L={st['axial_length']} {rot_unit}" if st.get("axial_length") is not None else "L=missing"
            z_lbl = f"Z={st['z_start']}..{st['z_end']}" if st.get("z_start") is not None and st.get("z_end") is not None else "Z=unpositioned"
            src_lbl = " | ".join(
                x for x in (
                    st.get("source_view_label") or st.get("source_view_type"),
                    f"dia:{st['source_text']}" if st.get("source_text") else None,
                    f"len:{st['length_source_text']}" if st.get("length_source_text") else None,
                ) if x
            ) or "No linked source"
            cad_lbl = "modeled_in_cad=True" if st["modeled_in_cad"] else (
                "excluded_from_auto_build" if st["excluded_from_auto_build"] else "not_physically_modeled_in_cad"
            )
            ws.cell(r, 1, f"{st['station_id']} (seq {st['sequence']})").font = font_label
            ws.cell(r, 1).fill = fill_key
            c_st1 = ws.cell(r, 2, f"{st['segment_type']} / {st['transition_type']}")
            c_st1.font = font_body
            c_st2 = ws.cell(r, 3, f"{dia_lbl}, {len_lbl}, {z_lbl}")
            c_st2.font = font_blue
            c_st3 = ws.cell(r, 4, f"{st['station_status']} | {cad_lbl} | {src_lbl}")
            c_st3.font = font_body
            for c_obj in (c_st1, c_st2, c_st3):
                c_obj.alignment = Alignment(wrap_text=True, vertical="center")
            for cc in range(1, 5):
                ws.cell(r, cc).border = border_all
            r += 1

    # Section 5: Assumptions
    r += 1
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
    ws.cell(r, 1, "PIPELINE ASSUMPTIONS & AUDIT NOTES").font = font_section
    ws.cell(r, 1).fill = fill_section
    r += 1

    assumptions_start = r
    for idx_a, a_txt in enumerate(assumptions, start=1):
        ws.cell(r, 1, idx_a).font = font_label
        ws.cell(r, 1).fill = fill_key
        ws.merge_cells(start_row=r, start_column=2, end_row=r, end_column=4)
        c_a = ws.cell(r, 2, a_txt)
        c_a.font = font_body
        c_a.alignment = Alignment(wrap_text=True, vertical="center")
        for cc in range(1, 5):
            ws.cell(r, cc).border = border_all
        r += 1

    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 42
    ws.column_dimensions["D"].width = 36
    ws.views.sheetView[0].showGridLines = True
    return {"assumptions_start": assumptions_start}


def export_excel(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    out_path: str | Path = "inspection_report.xlsx",
    *,
    drawing_name: str = "",
    drawing_info: dict[str, Any] | None = None,
    run_libreoffice: bool = True,
    rotational_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate the two-sheet openpyxl Excel Inspection Report with real formulas."""
    layout = layout or {}
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rows = build_report_rows(validated_result, layout)
    notes_list = list(validated_result.get("notes") or [])
    if not notes_list and (layout.get("notes_area") or {}).get("numbered_notes"):
        notes_list = [
            {"text": n.get("text", "")}
            for n in layout["notes_area"]["numbered_notes"]
            if n.get("text")
        ]

    wb = Workbook()
    ws = wb.active
    ws.title = "Inspection Report"

    # Styles (strictly Arial across entire workbook)
    font_hdr = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    font_black = Font(name="Arial", size=10, bold=False, color="111827")
    font_black_bold = Font(name="Arial", size=10, bold=True, color="111827")
    font_blue = Font(name="Arial", size=10, bold=False, color="0000CC")
    font_blue_bold = Font(name="Arial", size=10, bold=True, color="0000CC")
    font_grey = Font(name="Arial", size=10, bold=False, color="4B5563")
    font_grey_bold = Font(name="Arial", size=10, bold=True, color="374151")

    fill_hdr = PatternFill("solid", fgColor="1E293B")
    fill_yellow = PatternFill("solid", fgColor="FFF59D")
    fill_grey = PatternFill("solid", fgColor="E5E7EB")
    fill_low_conf = PatternFill("solid", fgColor="FEE2E2")
    fill_amber = PatternFill("solid", fgColor="FEF3C7")
    fill_zebra = PatternFill("solid", fgColor="F8FAFC")

    thin = Side(border_style="thin", color="CBD5E1")
    border_cell = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Row 1 headers
    for col_idx, col_name in enumerate(EXCEL_COLUMNS, start=1):
        cell = ws.cell(1, col_idx, col_name)
        cell.font = font_hdr
        cell.fill = fill_hdr
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border_cell
    ws.row_dimensions[1].height = 24

    extracted_input_cols = {2, 3, 4, 5, 6, 7, 8, 9}  # Balloon#, View, Type, Char, Unit, Nominal, Tol+, Tol-

    for offset, row in enumerate(rows):
        r = 2 + offset
        cat = row["category"]
        is_grey_row = cat in ("reference", "datum", "note")
        is_flagged = bool(row.get("validation_flags")) and cat == "inspectable"
        is_low_conf = (bool(row.get("needs_review")) or float(row.get("confidence", 1.0)) < 0.70) and cat == "inspectable"

        if is_grey_row:
            base_fill = fill_grey
        elif is_flagged:
            base_fill = fill_low_conf
        elif is_low_conf:
            base_fill = fill_amber
        elif offset % 2 == 1:
            base_fill = fill_zebra
        else:
            base_fill = None

        mode = row["bounds_mode"]
        if cat == "inspectable":
            if mode == "max_only":
                min_cell_val: Any = 0.0
                max_cell_val: Any = f"=G{r}+H{r}"
                res_cell_val: Any = f'=IF(M{r}="","",IF(AND(M{r}>=J{r},M{r}<=K{r}),"PASS","FAIL"))'
            elif mode == "min_only":
                min_cell_val = f"=G{r}-I{r}"
                max_cell_val = None
                res_cell_val = f'=IF(M{r}="","",IF(M{r}>=J{r},"PASS","FAIL"))'
            else:
                min_cell_val = f"=G{r}-I{r}"
                max_cell_val = f"=G{r}+H{r}"
                res_cell_val = f'=IF(M{r}="","",IF(AND(M{r}>=J{r},M{r}<=K{r}),"PASS","FAIL"))'
        else:
            min_cell_val = None
            max_cell_val = None
            res_cell_val = row["result"]

        values = (
            row["item"],
            row["balloon"],
            row["view"],
            row["type"],
            row["characteristic"],
            row["unit"],
            row["nominal"],
            row["tol_plus"],
            row["tol_minus"],
            min_cell_val,
            max_cell_val,
            row["suggested_method"],
            None,  # Measured (empty)
            res_cell_val,
            row["notes"],
            row.get("page", 1),
        )

        for col_idx, val in enumerate(values, start=1):
            c = ws.cell(r, col_idx, val)
            c.border = border_cell

            # Fonts
            if is_grey_row:
                c.font = font_grey_bold if (cat == "reference" and col_idx in (2, 14)) else font_grey
            elif col_idx in extracted_input_cols:
                c.font = font_blue_bold if col_idx == 2 else font_blue
            elif col_idx == 14:
                c.font = font_black_bold
            else:
                c.font = font_black

            # Fills (Measured col 13 is ALWAYS bright yellow on inspectable rows, grey on REF/datum/note)
            if col_idx == 13 and not is_grey_row:
                c.fill = fill_yellow
            elif base_fill is not None:
                c.fill = base_fill

            # Alignments & number formats
            if col_idx in (1, 2, 6, 14):
                c.alignment = Alignment(horizontal="center", vertical="center")
            elif col_idx in (7, 8, 9, 10, 11, 13):
                c.alignment = Alignment(horizontal="right", vertical="center")
                if isinstance(val, (int, float)) or (isinstance(val, str) and val.startswith("=") and col_idx in (10, 11)):
                    c.number_format = "0.###"
            else:
                c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=(col_idx in (5, 12, 15)))

    last_row = max(1, 1 + len(rows))
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:P{last_row}"

    col_widths = {
        1: 7,   # Item
        2: 11,  # Balloon #
        3: 16,  # View
        4: 15,  # Type
        5: 26,  # Characteristic
        6: 8,   # Unit
        7: 11,  # Nominal
        8: 10,  # Tol+
        9: 10,  # Tol-
        10: 11, # Min
        11: 11, # Max
        12: 28, # Suggested method
        13: 13, # Measured
        14: 11, # Result
        15: 42, # Notes
        16: 8,  # Sheet
    }
    for c_idx, width in col_widths.items():
        ws.column_dimensions[get_column_letter(c_idx)].width = width

    # Sheet 2: "Notes & Summary"
    ws_summary = wb.create_sheet("Notes & Summary")
    assumptions_pre = collect_assumptions(
        validated_result,
        layout,
        drawing_info=drawing_info,
        recalc_info=None,
    )
    meta_rows = _populate_notes_summary_sheet(
        ws_summary,
        last_row,
        layout,
        notes_list,
        rows,
        assumptions_pre,
        drawing_name,
        completeness=_resolve_completeness(validated_result, layout, drawing_info),
        rotational_profile=rotational_profile,
    )
    tmp_xlsx = out_file.with_name(f".{out_file.name}.{uuid.uuid4().hex}.tmp.xlsx")
    try:
        wb.save(tmp_xlsx)
        if not zipfile.is_zipfile(tmp_xlsx):
            raise zipfile.BadZipFile(f"Generated invalid xlsx archive: {tmp_xlsx}")
        _atomic_replace(tmp_xlsx, out_file)
    except Exception:
        tmp_xlsx.unlink(missing_ok=True)
        raise

    # Optional LibreOffice headless recalculation check + append honest verification note to workbook & return dict
    recalc_info: dict[str, Any]
    if run_libreoffice:
        recalc_info = recalculate_and_verify_xlsx(out_file)
    else:
        audit = _audit_formulas_syntax(out_file)
        recalc_info = {
            "libreoffice_available": False,
            "recalculated": False,
            "formula_count": audit["formula_count"],
            "formula_errors": audit["syntax_errors"],
            "zero_formula_errors": len(audit["syntax_errors"]) == 0,
            "message": f"LibreOffice recalculation skipped; Python audit verified {audit['formula_count']} formulas.",
        }

    # Append final formula-verification line to Sheet 2 assumptions if not yet added, then save (preserving LO cache if unaffected? Wait: saving via openpyxl after LO strips cached values, so ONLY update before LO or skip re-saving if LO already succeeded!)
    if not recalc_info.get("recalculated"):
        if not out_file.is_file() or not zipfile.is_zipfile(out_file):
            raise zipfile.BadZipFile(f"Invalid or corrupt xlsx file before summary update: {out_file}")
        wb2 = load_workbook(out_file)
        ws2 = wb2["Notes & Summary"]
        next_r = meta_rows["assumptions_start"] + len(assumptions_pre)
        thin2 = Side(border_style="thin", color="CBD5E1")
        b2 = Border(left=thin2, right=thin2, top=thin2, bottom=thin2)
        ws2.cell(next_r, 1, len(assumptions_pre) + 1).font = Font(name="Arial", size=10, bold=True, color="1E293B")
        ws2.cell(next_r, 1).fill = PatternFill("solid", fgColor="F8FAFC")
        ws2.merge_cells(start_row=next_r, start_column=2, end_row=next_r, end_column=4)
        ca = ws2.cell(next_r, 2, f"Spreadsheet formula verification: {recalc_info['message']}")
        ca.font = Font(name="Arial", size=10, color="111827")
        ca.alignment = Alignment(wrap_text=True, vertical="center")
        for cc in range(1, 5):
            ws2.cell(next_r, cc).border = b2
        tmp_xlsx2 = out_file.with_name(f".{out_file.name}.{uuid.uuid4().hex}.tmp.xlsx")
        try:
            wb2.save(tmp_xlsx2)
            if not zipfile.is_zipfile(tmp_xlsx2):
                raise zipfile.BadZipFile(f"Generated invalid xlsx archive: {tmp_xlsx2}")
            _atomic_replace(tmp_xlsx2, out_file)
        except Exception:
            tmp_xlsx2.unlink(missing_ok=True)
            raise

    assumptions_final = assumptions_pre + [f"Spreadsheet formula verification: {recalc_info['message']}"]
    return {
        "path": str(out_file),
        "row_count": len(rows),
        "recalculation": recalc_info,
        "assumptions": assumptions_final,
    }


def export_pdf(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    out_path: str | Path = "inspection_report.pdf",
    *,
    overlay_image: PILImage.Image | np.ndarray | str | Path | Sequence[PILImage.Image | np.ndarray | str | Path] | None = None,
    gray_image: np.ndarray | None = None,
    drawing_name: str = "",
    drawing_info: dict[str, Any] | None = None,
    assumptions: Sequence[str] | None = None,
    rotational_profile: dict[str, Any] | None = None,
) -> Path:
    """Generate a Landscape A4 PDF report with ballooned drawing image and BoC table."""
    layout = layout or {}
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rows = build_report_rows(validated_result, layout)
    md = (layout.get("title_block") or {}).get("metadata") or {}
    notes_list = list(validated_result.get("notes") or [])
    if not notes_list and (layout.get("notes_area") or {}).get("numbered_notes"):
        notes_list = [{"text": n.get("text", "")} for n in layout["notes_area"]["numbered_notes"] if n.get("text")]
    assumptions = list(assumptions) if assumptions is not None else collect_assumptions(
        validated_result, layout, drawing_info=drawing_info
    )

    # Render ballooned drawing image if caller passed gray_image instead of pre-rendered overlay
    overlay_images: list[tuple[io.BytesIO, tuple[int, int]]] = []
    if overlay_image is None and gray_image is not None:
        overlay_image = render_debug_overlay(gray_image, validated_result, layout=layout)

    if overlay_image is not None:
        image_inputs = list(overlay_image) if isinstance(overlay_image, (list, tuple)) else [overlay_image]
        for image_input in image_inputs:
            if isinstance(image_input, (str, Path)):
                pil_im = PILImage.open(image_input).convert("RGB")
            elif isinstance(image_input, np.ndarray):
                rgb = image_input[:, :, ::-1] if image_input.ndim == 3 else np.stack([image_input] * 3, axis=-1)
                pil_im = PILImage.fromarray(rgb)
            else:
                pil_im = image_input.convert("RGB")
            image_buf = io.BytesIO()
            pil_im.save(image_buf, format="PNG")
            image_buf.seek(0)
            overlay_images.append((image_buf, pil_im.size))

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Cell", parent=styles["BodyText"], fontName="Helvetica", fontSize=6.8, leading=8.2, textColor=colors.HexColor("#0F172A")))
    styles.add(ParagraphStyle("CellBold", parent=styles["Cell"], fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle("CellBlue", parent=styles["Cell"], textColor=colors.HexColor("#0000CC")))
    styles.add(ParagraphStyle("CellGrey", parent=styles["Cell"], textColor=colors.HexColor("#4B5563")))
    styles.add(ParagraphStyle("HdrCell", parent=styles["Cell"], fontName="Helvetica-Bold", textColor=colors.white))
    styles.add(ParagraphStyle("SecHdr", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, textColor=colors.HexColor("#0F172A"), spaceBefore=6, spaceAfter=4))

    def _p(val: Any, st: ParagraphStyle) -> Paragraph:
        s = "" if val is None else str(val)
        return Paragraph(xml_escape(s).replace("\n", "<br/>"), st)

    def _fmt_num(val: Any) -> str:
        if val is None or val == "":
            return ""
        if isinstance(val, float):
            return f"{val:g}"
        return str(val)

    def _on_page(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(12 * mm, 8 * mm, f"Nanvi Inspection Report (Bill of Characteristics)  |  {drawing_name or 'Drawing'}")
        canvas.drawRightString(285 * mm, 8 * mm, f"Page {doc.page}  |  Generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M UTC}")
        canvas.restoreState()

    tmp_pdf = out_file.with_name(f".{out_file.name}.{uuid.uuid4().hex}.tmp.pdf")
    doc = BaseDocTemplate(
        str(tmp_pdf),
        pagesize=landscape(A4),
        leftMargin=10 * mm,
        rightMargin=10 * mm,
        topMargin=12 * mm,
        bottomMargin=14 * mm,
        title=f"Inspection Report {drawing_name}",
    )
    doc.addPageTemplates(
        [
            PageTemplate(
                id="landscape_boc",
                frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")],
                onPage=_on_page,
            )
        ]
    )

    story: list[Any] = [
        Paragraph(
            f"<b>BILL OF CHARACTERISTICS — INSPECTION REPORT</b>{(' : ' + xml_escape(drawing_name)) if drawing_name else ''}",
            ParagraphStyle("Banner", fontName="Helvetica-Bold", fontSize=13, textColor=colors.HexColor("#0F172A"), spaceAfter=4),
        )
    ]

    # Overview metadata bar
    inspect_count = sum(1 for r in rows if r["category"] == "inspectable")
    ref_count = sum(1 for r in rows if r["category"] == "reference")
    rev_count = sum(1 for r in rows if r.get("needs_review"))
    meta_tbl = Table(
        [
            [
                _p("Material", styles["CellBold"]), _p(md.get("material") or "-", styles["CellBlue"]),
                _p("Finish", styles["CellBold"]), _p(md.get("finish") or "-", styles["CellBlue"]),
                _p("Units / Scale", styles["CellBold"]), _p(f"{md.get('units') or 'mm'} / {md.get('scale') or '-'}", styles["CellBlue"]),
                _p("Summary", styles["CellBold"]), _p(f"Inspectable: {inspect_count} | REF: {ref_count} | Review: {rev_count}", styles["CellBold"]),
            ]
        ],
        colWidths=[18 * mm, 44 * mm, 16 * mm, 42 * mm, 24 * mm, 32 * mm, 18 * mm, 79 * mm],
    )
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 5))

    # Ballooned Drawing Overlay Image
    for sheet_num, (overlay_buf, overlay_dims) in enumerate(overlay_images, start=1):
        story.append(Paragraph(f"Drawing with Balloons & Detections Overlaid — Sheet {sheet_num}", styles["SecHdr"]))
        iw, ih = overlay_dims
        max_w = doc.width
        max_h = 128 * mm
        scale = min(max_w / max(1, iw), max_h / max(1, ih))
        rl_img = RLImage(overlay_buf, width=iw * scale, height=ih * scale)
        rl_img.hAlign = "CENTER"
        story.append(rl_img)
        story.append(PageBreak())

    # Inspection Report Table (same columns as the Excel workbook)
    story.append(Paragraph("Inspection Characteristics Table", styles["SecHdr"]))
    col_widths_mm = [10, 14, 19, 17, 31, 9, 14, 11, 11, 12, 12, 33, 16, 13, 38, 7]  # sum = 277 mm (= landscape A4 inner width)
    table_data: list[list[Any]] = [[_p(c, styles["HdrCell"]) for c in EXCEL_COLUMNS]]
    style_cmds: list[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("REPEATROWS", (0, 0), (0, 0)),
    ]

    for row_idx, r in enumerate(rows, start=1):
        cat = r["category"]
        is_grey = cat in ("reference", "datum", "note")
        is_flagged = bool(r.get("validation_flags")) and cat == "inspectable"
        is_low_conf = bool(r.get("needs_review")) and cat == "inspectable"

        st_norm = styles["CellGrey"] if is_grey else styles["Cell"]
        st_in = styles["CellGrey"] if is_grey else styles["CellBlue"]

        table_data.append(
            [
                _p(r["item"], st_norm),
                _p(r["balloon"], styles["CellGrey"] if is_grey else styles["CellBold"]),
                _p(r["view"], st_in),
                _p(r["type"], st_in),
                _p(r["characteristic"], st_in),
                _p(r["unit"], st_in),
                _p(_fmt_num(r["nominal"]), st_in),
                _p(_fmt_num(r["tol_plus"]), st_in),
                _p(_fmt_num(r["tol_minus"]), st_in),
                _p(_fmt_num(r["min"]), st_norm),
                _p(_fmt_num(r["max"]), st_norm),
                _p(r["suggested_method"], st_norm),
                _p("", st_norm),
                _p(r["result"], styles["CellBold"] if r["result"] == "REF" else st_norm),
                _p(r["notes"], st_norm),
                _p(r.get("page", 1), st_norm),
            ]
        )
        if is_grey:
            style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#E5E7EB")))
        else:
            if is_flagged:
                style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#FEE2E2")))
            elif is_low_conf:
                style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#FEF3C7")))
            elif row_idx % 2 == 0:
                style_cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#F8FAFC")))
            # Yellow empty Measured cell
            style_cmds.append(("BACKGROUND", (12, row_idx), (12, row_idx), colors.HexColor("#FFF59D")))

    boc_table = Table(
        table_data,
        colWidths=[w_mm * mm for w_mm in col_widths_mm],
        repeatRows=1,
    )
    boc_table.setStyle(TableStyle(style_cmds))
    story.append(boc_table)

    # Rotational Profile Summary section (placed before Notes & Assumptions)
    rot_norm = _normalize_rotational_profile_report(rotational_profile)
    if rot_norm is not None:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Rotational Profile Summary", styles["SecHdr"]))
        rot_unit = rot_norm["unit"]
        rot_status = (
            "INVALID / CONFLICT" if not rot_norm["valid"]
            else ("REVIEW REQUIRED" if rot_norm["manual_review_required"] else "VALID")
        )
        story.append(
            Paragraph(
                f"<b>Kind:</b> {xml_escape(str(rot_norm['profile_kind']))} ({xml_escape(rot_unit)}) | "
                f"<b>Status:</b> {xml_escape(rot_status)} | "
                f"<b>Stations:</b> {rot_norm['resolved_station_count']}/{rot_norm['station_count']} resolved | "
                f"<b>Duplicates:</b> {len(rot_norm['duplicates'])} | "
                f"<b>Conflicts:</b> {len(rot_norm['conflicts'])} | "
                f"<b>Missing:</b> {len(rot_norm['missing_dimensions'])} | "
                f"<b>Ambiguous:</b> {len(rot_norm['ambiguous_dimensions'])} | "
                f"<b>Excluded:</b> {xml_escape(', '.join(rot_norm['excluded_station_ids']) or 'None')}",
                styles["Cell"],
            )
        )
        if rot_norm["stations"]:
            rot_tbl_rows: list[list[Any]] = [
                [
                    _p("Station", styles["HdrCell"]),
                    _p("Type / Transition", styles["HdrCell"]),
                    _p("Diameter / Taper", styles["HdrCell"]),
                    _p("Axial Length & Z", styles["HdrCell"]),
                    _p("Source View & Dims", styles["HdrCell"]),
                    _p("Status & CAD Modeled", styles["HdrCell"]),
                ]
            ]
            rot_styles: list[Any] = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                ("REPEATROWS", (0, 0), (0, 0)),
            ]
            for st_idx, st in enumerate(rot_norm["stations"], start=1):
                dia_txt = (
                    f"Ø{st['start_diameter']} -> Ø{st['end_diameter']}"
                    + (f" ({st['taper_angle_deg']}°)" if st.get("taper_angle_deg") is not None else "")
                    if st["segment_type"] == "tapered"
                    else (f"Ø{st['diameter']}" if st.get("diameter") is not None else "Ø?")
                )
                len_txt = (
                    f"L={st['axial_length']} {rot_unit}"
                    if st.get("axial_length") is not None
                    else "L=missing"
                )
                if st.get("z_start") is not None and st.get("z_end") is not None:
                    len_txt += f" (Z={st['z_start']}..{st['z_end']})"
                src_txt = " | ".join(
                    x for x in (
                        st.get("source_view_label") or st.get("source_view_type"),
                        f"dia:{st['source_text']}" if st.get("source_text") else None,
                        f"len:{st['length_source_text']}" if st.get("length_source_text") else None,
                    ) if x
                ) or "-"
                cad_txt = (
                    "modeled_in_cad=Yes" if st["modeled_in_cad"]
                    else ("excluded_from_auto_build" if st["excluded_from_auto_build"] else "not_physically_modeled")
                )
                status_txt = f"{st['station_status']} ({st.get('confidence_level') or 'n/a'}) | {cad_txt}"
                rot_tbl_rows.append(
                    [
                        _p(f"{st['station_id']} (#{st['sequence']})", styles["CellBold"]),
                        _p(f"{st['segment_type']} / {st['transition_type']}", styles["Cell"]),
                        _p(dia_txt, styles["CellBlue"]),
                        _p(len_txt, styles["CellBlue"]),
                        _p(src_txt, styles["Cell"]),
                        _p(status_txt, styles["Cell"]),
                    ]
                )
                if st["excluded_from_auto_build"] or st["station_status"] in ("conflict", "invalid_order"):
                    rot_styles.append(("BACKGROUND", (0, st_idx), (-1, st_idx), colors.HexColor("#FEE2E2")))
                elif st["needs_review"] or st["segment_type"] == "tapered":
                    rot_styles.append(("BACKGROUND", (0, st_idx), (-1, st_idx), colors.HexColor("#FEF3C7")))
            rot_table = Table(
                rot_tbl_rows,
                colWidths=[24 * mm, 36 * mm, 48 * mm, 44 * mm, 65 * mm, 60 * mm],
                repeatRows=1,
            )
            rot_table.setStyle(TableStyle(rot_styles))
            story.append(rot_table)
        if rot_norm["manual_review_reasons"]:
            story.append(
                Paragraph(
                    "<b>Rotational Profile Review Reasons:</b> "
                    + xml_escape("; ".join(rot_norm["manual_review_reasons"])),
                    styles["Cell"],
                )
            )

    # Notes & Assumptions section
    if notes_list or assumptions:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Notes & Assumptions", styles["SecHdr"]))
        if notes_list:
            for idx_n, n in enumerate(notes_list, start=1):
                story.append(Paragraph(f"<b>Note {idx_n}:</b> {xml_escape(str(n.get('text', '')))}", styles["Cell"]))
        for idx_a, a_txt in enumerate(assumptions, start=1):
            story.append(Paragraph(f"<b>Assumption {idx_a}:</b> {xml_escape(str(a_txt))}", styles["Cell"]))

    try:
        doc.build(story)
        _atomic_replace(tmp_pdf, out_file)
    except Exception:
        tmp_pdf.unlink(missing_ok=True)
        raise
    return out_file


def export_json(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    out_path: str | Path = "inspection_report.json",
    *,
    drawing_name: str = "",
    drawing_info: dict[str, Any] | None = None,
    assumptions: Sequence[str] | None = None,
    rotational_profile: dict[str, Any] | None = None,
) -> Path:
    """Export the structured inspection result, metadata, and assumptions as JSON."""
    layout = layout or {}
    drawing_info = drawing_info or {}
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rows = build_report_rows(validated_result, layout)
    md = (layout.get("title_block") or {}).get("metadata") or {}
    assumptions_out = list(assumptions) if assumptions is not None else collect_assumptions(
        validated_result, layout, drawing_info=drawing_info
    )

    comp = _resolve_completeness(validated_result, layout, drawing_info)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "drawing": {
            "name": drawing_name,
            "sheet_size": layout.get("sheet_size"),
            "ocr_engine": drawing_info.get("ocr_engine"),
            "has_text_layer": drawing_info.get("has_text_layer"),
            "yolo_status": drawing_info.get("yolo_status") or validated_result.get("yolo_status"),
        },
        "title_block": md,
        "views": layout.get("views") or [],
        "legend": layout.get("legend") or {},
        "revision_table": layout.get("revision_table") or {},
        "notes": (layout.get("notes_area") or {}).get("numbered_notes") or validated_result.get("notes") or [],
        "summary": {
            "total_rows": len(rows),
            "inspectable_count": sum(1 for r in rows if r["category"] == "inspectable"),
            "reference_count": sum(1 for r in rows if r["category"] == "reference"),
            "datum_count": sum(1 for r in rows if r["category"] == "datum"),
            "note_count": sum(1 for r in rows if r["category"] == "note"),
            "missing_balloons": list(validated_result.get("missing_balloons") or []),
            "balloon_sequence_warnings": list(validated_result.get("balloon_sequence_warnings") or []),
            "items_detected": comp.get("items_detected", 0),
            "body_digit_tokens": comp.get("body_digit_tokens", comp.get("digit_tokens_total", 0)),
            "body_unclaimed": comp.get("body_unclaimed", comp.get("unclaimed_digit_tokens", 0)),
            "ratio": comp.get("ratio", comp.get("unclaimed_ratio", 0.0)),
            "digit_tokens_total": comp.get("digit_tokens_total", 0),
            "unclaimed_digit_tokens": comp.get("unclaimed_digit_tokens", 0),
            "unclaimed_ratio": comp.get("unclaimed_ratio", 0.0),
            "possibly_incomplete": bool(comp.get("possibly_incomplete")),
            "completeness_status": comp.get("status", "ok"),
            "completeness": comp,
            "validation_summary": validated_result.get("validation_summary") or {},
        },
        "assumptions": assumptions_out,
        "rotational_profile": _normalize_rotational_profile_report(rotational_profile),
        "report_rows": rows,
        "characteristics": validated_result.get("characteristics") or [],
        "reference_items": validated_result.get("reference_items") or [],
        "datum_links": validated_result.get("datum_links") or [],
    }

    _atomic_write_text(out_file, json.dumps(payload, indent=2, ensure_ascii=False, default=str))
    return out_file


def generate_inspection_reports(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    *,
    output_dir: str | Path,
    stem: str = "inspection_report",
    overlay_image: PILImage.Image | np.ndarray | str | Path | Sequence[PILImage.Image | np.ndarray | str | Path] | None = None,
    gray_image: np.ndarray | None = None,
    drawing_name: str = "",
    drawing_info: dict[str, Any] | None = None,
    run_libreoffice: bool = True,
    rotational_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate Excel (.xlsx), PDF (.pdf), and JSON (.json) inspection deliverables."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_path = out_dir / f"{stem}.xlsx"
    pdf_path = out_dir / f"{stem}.pdf"
    json_path = out_dir / f"{stem}.json"

    excel_meta = export_excel(
        validated_result,
        layout,
        out_path=xlsx_path,
        drawing_name=drawing_name,
        drawing_info=drawing_info,
        run_libreoffice=run_libreoffice,
        rotational_profile=rotational_profile,
    )
    assumptions = excel_meta["assumptions"]

    export_pdf(
        validated_result,
        layout,
        out_path=pdf_path,
        overlay_image=overlay_image,
        gray_image=gray_image,
        drawing_name=drawing_name,
        drawing_info=drawing_info,
        assumptions=assumptions,
        rotational_profile=rotational_profile,
    )
    export_json(
        validated_result,
        layout,
        out_path=json_path,
        drawing_name=drawing_name,
        drawing_info=drawing_info,
        assumptions=assumptions,
        rotational_profile=rotational_profile,
    )

    return {
        "xlsx_path": str(xlsx_path),
        "pdf_path": str(pdf_path),
        "json_path": str(json_path),
        "row_count": excel_meta["row_count"],
        "recalculation": excel_meta["recalculation"],
        "assumptions": assumptions,
    }


__all__ = [
    "EXCEL_COLUMNS",
    "EXCEL_ERROR_TOKENS",
    "suggest_inspection_method",
    "build_report_rows",
    "collect_assumptions",
    "recalculate_and_verify_xlsx",
    "export_excel",
    "export_pdf",
    "export_json",
    "generate_inspection_reports",
]
