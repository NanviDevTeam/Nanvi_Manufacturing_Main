"""Unified OpenPyXL Excel & ReportLab PDF Exporter for Quotation Formats 02-05."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, Frame, Image as RLImage, PageTemplate, Paragraph, Table

from ..branding import get_branding_asset_path, get_default_branding_asset


_THIN = Side(style="thin", color="1E293B")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_FONT_TITLE = Font(name="Calibri", size=12, bold=True, color="FFFFFF")
_FONT_SEC = Font(name="Calibri", size=10, bold=True, color="0F172A")
_FONT_HDR = Font(name="Calibri", size=9.5, bold=True, color="0F172A")
_FONT_BODY = Font(name="Calibri", size=9.5, color="111827")
_FONT_BOLD = Font(name="Calibri", size=9.5, bold=True, color="0F172A")

_FILL_TITLE = PatternFill("solid", fgColor="031427")
_FILL_SEC = PatternFill("solid", fgColor="E2E8F0")
_FILL_SUB = PatternFill("solid", fgColor="F1F5F9")
_FILL_GREEN = PatternFill("solid", fgColor="86EFAC")
_FILL_SOFT = PatternFill("solid", fgColor="DCFCE7")

_ALIGN_L = Alignment(horizontal="left", vertical="center", wrap_text=True)
_ALIGN_C = Alignment(horizontal="center", vertical="center", wrap_text=True)
_ALIGN_R = Alignment(horizontal="right", vertical="center", wrap_text=True)


def _fmt(val: Any, dec: int = 2) -> str:
    if val is None or val == "-":
        return "-"
    try:
        return f"{float(val):,.{dec}f}"
    except Exception:
        return str(val)


def _resolve_brand_logo(hdr: dict[str, Any]) -> Path | None:
    logo_id = hdr.get("logo_asset_id")
    if logo_id == "none":
        return None
    p = get_branding_asset_path(logo_id) if logo_id else None
    if not p:
        d = get_default_branding_asset("logo")
        p = get_branding_asset_path(d["id"]) if d else None
    return p


def _build_document_spec(format_id: str, r: dict[str, Any]) -> dict[str, Any]:
    """Translate any of Formats 02-05 calculation results into canonical sheet sections."""
    hdr = r.get("header") or {}
    summ = r.get("summary") or {}

    if format_id == "format_02":
        mat = r.get("material") or {}
        oh = r.get("overheads") or {}
        tl = r.get("tooling") or {}
        meta_rows = [
            ["Part Name", hdr.get("part_name") or "-", "Customer", hdr.get("customer_name") or "-"],
            ["Part Number", hdr.get("part_number") or "-", "Supplier", hdr.get("supplier_name") or "-"],
            ["Annual Vol (EAU)", f"{hdr.get('volume_annum', 0):,}", "SOP / Date", f"{hdr.get('sop', '-')} / {hdr.get('quotation_date', '-')}"],
        ]
        sections = [
            {
                "title": "A. DIRECT RAW MATERIAL & SCRAP RECOVERY",
                "cols": ["RM Grade", "Gross Wt (kg)", "Net Wt (kg)", "Scrap Wt (kg)", "RM Rate/kg", "Net RM/pc (Rs)"],
                "rows": [[mat.get("rm_spec_grade"), _fmt(mat.get("gross_blank_weight_kg"), 3), _fmt(mat.get("net_part_weight_kg"), 3), _fmt(mat.get("scrap_weight_kg"), 3), _fmt(mat.get("rm_rate_per_kg")), _fmt(mat.get("net_rm_cost_pc"))]],
                "total": ("Net Raw Material Cost (A)", mat.get("net_rm_cost_pc", 0)),
            },
            {
                "title": "B. CONVERSION & PROCESSING OPERATIONS",
                "cols": ["Op No", "Description", "Machine / Tonnage", "Crew", "Cycle (s)", "Cost/pc (Rs)"],
                "rows": [[o.get("op_no"), o.get("description"), o.get("machine_tonnage"), o.get("crew_size"), _fmt(o.get("cycle_time_sec")), float(o.get("cost_pc") or 0)] for o in (r.get("operations") or [])],
                "sum_col": 5,
                "total": ("Total Conversion Cost (B)", summ.get("b_conversion_pc", 0)),
            },
            {
                "title": "C. BOUGHT-OUT HARDWARE & CHILD PARTS (BIP)",
                "cols": ["Component", "Supplier", "Usage Qty", "Unit Price (Rs)", "Line Total (Rs)", ""],
                "rows": [[b.get("item_name"), b.get("supplier"), _fmt(b.get("qty")), _fmt(b.get("unit_price")), float(b.get("total_cost") or 0), ""] for b in (r.get("bought_out") or [])] or [["No bought-out items", "-", "-", "-", 0.0, ""]],
                "sum_col": 4,
                "total": ("Total Bought-Out Cost (C)", summ.get("c_bought_out_pc", 0)),
            },
            {
                "title": f"D. TOOLING & FIXTURE CAPEX ({'Amortized' if tl.get('amortize_tooling') else 'Upfront NRE'})",
                "cols": ["Tool / Gauge", "Cavities", "Tool Life", "Owner", "CapEx (Rs)", "Amortized/pc"],
                "rows": [[t.get("tool_name"), t.get("cavities"), f"{t.get('tool_life_parts', 0):,}", t.get("owner"), float(t.get("total_cost") or 0), ""] for t in (tl.get("items") or [])],
                "sum_col": 4,
                "total": (f"Amortized Tooling / pc (Vol: {tl.get('amortization_volume', 0):,})", tl.get("amortized_tooling_pc", 0)),
            },
            {
                "title": "E. OVERHEADS, SG&A, MARGIN & COMMERCIAL SUMMARY",
                "cols": ["Cost Element", "Basis / %", "Cost/pc (Rs)", "Summary Metric", "Details", "Amount (Rs)"],
                "rows": [
                    ["Rejection Allowance", f"{_fmt(oh.get('rejection_pct'), 1)}%", _fmt(oh.get("rejection_cost_pc")), "Ex-Works Unit Price", "A + B + C + D + OH + Profit", _fmt(summ.get("ex_works_price_pc"))],
                    ["Plant Overheads", f"{_fmt(oh.get('plant_oh_pct'), 1)}%", _fmt(oh.get("plant_oh_cost_pc")), "Logistics / Freight", "Delivery to OEM Plant", _fmt(summ.get("freight_cost_pc"))],
                    ["SG&A & Packaging", f"{_fmt(oh.get('sga_pct'), 1)}%", _fmt((oh.get("sga_cost_pc") or 0) + (oh.get("packaging_cost_pc") or 0)), "Supplier Margin", f"{_fmt(oh.get('profit_pct'), 1)}% profit", _fmt(oh.get("profit_cost_pc"))],
                ],
                "total": ("TOTAL DELIVERED UNIT PRICE (Rs/pc)", summ.get("total_cost_per_piece_rs", 0)),
            },
        ]
        return {"title": "OEM TIER-1 COST BREAKDOWN SHEET (CBD)", "sheet_name": "Tier-1 OEM CBD", "meta": meta_rows, "sections": sections, "grand_label": "TOTAL DELIVERED UNIT PRICE (RS/PC)", "grand_val": summ.get("total_cost_per_piece_rs", 0)}

    if format_id == "format_03":
        sh = r.get("sheet") or {}
        ls = r.get("laser") or {}
        fab = r.get("fabrication") or {}
        com = r.get("commercial") or {}
        meta_rows = [
            ["Part Name", hdr.get("part_name") or "-", "Customer", hdr.get("customer_name") or "-"],
            ["Part Number", hdr.get("part_number") or "-", "Supplier", hdr.get("supplier_name") or "-"],
            ["Batch Qty", f"{hdr.get('batch_qty', 100):,} pcs", "Annual Vol / Date", f"{hdr.get('volume_annum', 0):,} / {hdr.get('quotation_date', '-')}"],
        ]
        sections = [
            {
                "title": "A. SHEET METAL & NESTING UTILIZATION",
                "cols": ["Grade", "Thk (mm)", "Blank (LxW mm)", "Nest Util %", "Net/Gross (kg)", "Net RM/pc (Rs)"],
                "rows": [[sh.get("material_grade"), _fmt(sh.get("thickness_mm")), f"{_fmt(sh.get('blank_len_mm'),0)} x {_fmt(sh.get('blank_wid_mm'),0)}", f"{_fmt(sh.get('nesting_utilization_pct'),1)}%", f"{_fmt(sh.get('net_blank_weight_kg'),3)} / {_fmt(sh.get('gross_sheet_weight_kg'),3)}", _fmt(sh.get("net_material_cost_pc"))]],
                "total": ("Net Nested Sheet Material (A)", sh.get("net_material_cost_pc", 0)),
            },
            {
                "title": "B. FIBER LASER PROFILING & ASSIST GAS",
                "cols": ["Laser Source", "Cut Perim (m)", "Pierces", "Cycle Time (s)", "Assist Gas", "Laser+Gas (Rs)"],
                "rows": [[ls.get("laser_power_kw"), _fmt(ls.get("cut_perimeter_m")), ls.get("pierce_count"), _fmt(ls.get("total_laser_secs")), ls.get("assist_gas_type"), _fmt(ls.get("total_laser_cost_pc"))]],
                "total": ("Total Laser Profiling & Gas (B)", ls.get("total_laser_cost_pc", 0)),
            },
            {
                "title": "C. BENDING, WELDING, HARDWARE & FINISHING",
                "cols": ["Process / Item", "Specification", "Qty", "Rate (Rs)", "Line Cost (Rs)", ""],
                "rows": [
                    ["CNC Press Brake Bending", "Sheet folds", fab.get("bend_count"), _fmt(fab.get("cost_per_bend")), float(fab.get("bending_cost_pc") or 0), ""],
                    ["Fabrication / TIG-MIG Weld", "Continuous seam", _fmt(fab.get("weld_length_cm")), _fmt(fab.get("weld_cost_per_cm")), float(fab.get("welding_cost_pc") or 0), ""],
                    ["Surface Finishing", fab.get("surface_finish_name"), "1", _fmt(fab.get("surface_finish_cost_pc")), float(fab.get("surface_finish_cost_pc") or 0), ""],
                ] + [[h.get("item_name"), "PEM Hardware", _fmt(h.get("qty")), _fmt(h.get("unit_price")), float(h.get("total_cost") or 0), ""] for h in (fab.get("hardware_items") or [])],
                "sum_col": 4,
                "total": ("Total Fabrication & Hardware (C)", fab.get("total_fabrication_cost_pc", 0)),
            },
            {
                "title": "D. SETUP AMORTIZATION, MARGIN & BATCH SUMMARY",
                "cols": ["Item", "Basis", "Cost/pc (Rs)", "Commercial Metric", "Notes", "Value (Rs)"],
                "rows": [
                    ["CAM Setup & Programming", f"Batch {hdr.get('batch_qty', 1)} pcs", _fmt(com.get("setup_amortized_pc")), "Rejection Allowance", f"{_fmt(com.get('rejection_pct'),1)}%", _fmt(com.get("rejection_cost_pc"))],
                    ["Packaging & Freight", "Protected pack", _fmt((com.get("packaging_pc") or 0) + (com.get("freight_pc") or 0)), "Batch Total Value", f"{hdr.get('batch_qty', 1)} pcs lot", _fmt(summ.get("batch_total_value"))],
                ],
                "total": ("UNIT QUOTED PRICE (Rs/pc)", summ.get("total_cost_per_piece_rs", 0)),
            },
        ]
        return {"title": "SHEET METAL LASER CUTTING & FABRICATION QUOTATION", "sheet_name": "Sheet Metal Laser", "meta": meta_rows, "sections": sections, "grand_label": "QUOTED UNIT PRICE (RS/PC)", "grand_val": summ.get("total_cost_per_piece_rs", 0)}

    if format_id == "format_04":
        al = r.get("alloy") or {}
        cs = r.get("casting") or {}
        tc = r.get("tooling_commercial") or {}
        meta_rows = [
            ["Part Name", hdr.get("part_name") or "-", "Customer", hdr.get("customer_name") or "-"],
            ["Part Number", hdr.get("part_number") or "-", "Process Route", hdr.get("process_route") or "HPDC + CNC"],
            ["Annual Vol", f"{hdr.get('volume_annum', 0):,}", "Date / Supplier", f"{hdr.get('quotation_date', '-')} / {hdr.get('supplier_name', '-')}"],
        ]
        sections = [
            {
                "title": "A. ALLOY / BILLET MELT & RUNNER YIELD",
                "cols": ["Alloy Spec", "Net Wt (kg)", "Runner %", "Shot Wt (kg)", "Alloy/kg (Rs)", "Net Alloy/pc"],
                "rows": [[al.get("alloy_grade"), _fmt(al.get("net_casting_weight_kg"), 3), f"{_fmt(al.get('runner_overflow_pct'),1)}%", _fmt(al.get("gross_shot_weight_kg"), 3), _fmt(al.get("alloy_rate_per_kg")), _fmt(al.get("net_alloy_cost_pc"))]],
                "total": ("Net Alloy / Melt Cost (A)", al.get("net_alloy_cost_pc", 0)),
            },
            {
                "title": "B. CASTING / FORGING SHOT CYCLE",
                "cols": ["Press / Machine", "Cavities", "Shot Cycle (s)", "Output (pcs/hr)", "Rejection %", "Casting/pc (Rs)"],
                "rows": [[cs.get("machine_tonnage"), cs.get("cavities"), _fmt(cs.get("shot_cycle_sec")), _fmt(cs.get("parts_per_hour")), f"{_fmt(cs.get('casting_rejection_pct'),1)}%", _fmt(cs.get("total_casting_cost_pc"))]],
                "total": ("Total Shot Conversion Cost (B)", cs.get("total_casting_cost_pc", 0)),
            },
            {
                "title": "C. TRIMMING, HEAT TREAT & FINISH CNC MACHINING",
                "cols": ["Secondary Stage", "Equipment / Cell", "Basis", "", "", "Cost/pc (Rs)"],
                "rows": [[s.get("stage_name"), s.get("machine"), "Per Piece", "", "", float(s.get("cost_pc") or 0)] for s in (r.get("secondary_ops") or [])],
                "sum_col": 5,
                "total": ("Total Secondary & Finish CNC (C)", summ.get("c_secondary_cnc_pc", 0)),
            },
            {
                "title": "D. DIE TOOLING NRE & COMMERCIAL SUMMARY",
                "cols": ["Tooling / Overhead Item", "Value (Rs)", "Notes", "Summary Item", "Details", "Price (Rs)"],
                "rows": [
                    ["H13 Die / Forging Mold + Trim", _fmt((tc.get("die_mold_cost") or 0) + (tc.get("trim_die_cost") or 0)), f"Fixture: Rs {_fmt(tc.get('cnc_fixture_cost'))}", "Piece Price (Excl. Tooling)", "Recurring unit price", _fmt(summ.get("piece_price_excl_tooling"))],
                    ["Total NRE Tooling CapEx", _fmt(tc.get("total_nre_tooling")), f"Amort Qty: {tc.get('amortization_qty', 0):,}", "Tooling Amortized / pc", "Included" if tc.get("amortize_tooling") else "Separate NRE", _fmt(tc.get("tooling_amortized_pc"))],
                    ["OH + Profit + Packing", _fmt(summ.get("e_oh_profit_pack_pc")), f"OH {_fmt(tc.get('overhead_pct'),1)}% / Prof {_fmt(tc.get('profit_pct'),1)}%", "Final Piece Price", "Total Delivered / pc", _fmt(summ.get("total_cost_per_piece_rs"))],
                ],
                "total": ("QUOTED PIECE PRICE (RS/PC)", summ.get("total_cost_per_piece_rs", 0)),
            },
        ]
        return {"title": "DIE CASTING / FORGING + FINISH CNC QUOTATION", "sheet_name": "Casting & Forging", "meta": meta_rows, "sections": sections, "grand_label": "QUOTED PIECE PRICE (RS/PC)", "grand_val": summ.get("total_cost_per_piece_rs", 0)}

    # format_05
    base = r.get("baseline") or {}
    nre = r.get("nre") or {}
    meta_rows = [
        ["Part Name", hdr.get("part_name") or "-", "Customer", hdr.get("customer_name") or "-"],
        ["Part Number", hdr.get("part_number") or "-", "Material Spec", hdr.get("material_spec") or "-"],
        ["Incoterms", hdr.get("incoterms") or "EXW", "Terms / Validity", f"{hdr.get('payment_terms', 'Net 30')} | {hdr.get('validity_days', 30)} Days"],
    ]
    sections = [
        {
            "title": "A. BASELINE RECURRING COST STRUCTURE (1-PC REFERENCE)",
            "cols": ["Material/pc", "CNC Machining", "Surface & Heat", "QA / Inspection", "Pack & Freight", "Base 1pc Price"],
            "rows": [[_fmt(base.get("material_cost_pc")), _fmt(base.get("cnc_machining_pc")), _fmt(base.get("surface_treatment_pc")), _fmt(base.get("inspection_qa_pc")), _fmt(base.get("packaging_freight_pc")), _fmt(base.get("base_1pc_price"))]],
            "total": (f"Margin Applied ({_fmt(base.get('margin_pct'),1)}%)", base.get("base_1pc_price", 0)),
        },
        {
            "title": "B. ONE-TIME NRE / SETUP & FIXTURING CHARGES",
            "cols": ["CAM Programming (Rs)", "Custom Fixturing (Rs)", "FAI / PPAP Doc (Rs)", "NRE Mode", "", "Total NRE (Rs)"],
            "rows": [[_fmt(nre.get("cam_programming_cost")), _fmt(nre.get("custom_fixture_cost")), _fmt(nre.get("fai_documentation_cost")), "Amortized in tiers" if nre.get("amortize_nre_into_tiers") else "Billed Upfront", "", _fmt(nre.get("total_nre_cost"))]],
            "total": ("Total One-Time NRE", nre.get("total_nre_cost", 0)),
        },
        {
            "title": "C. VOLUME-BREAK QUANTITY PRICING MATRIX",
            "cols": ["Tier", "MOQ Qty", "Vol Disc %", "Lead Time", "Quoted Unit (Rs)", "Lot Value (Rs)"],
            "rows": [[f"{t.get('tier_label')}{' *' if t.get('is_primary') else ''}", f"{t.get('moq_qty', 0):,}", f"{_fmt(t.get('volume_discount_pct'),1)}%", t.get("lead_time_weeks"), float(t.get("quoted_unit_price") or 0), float(t.get("lot_total_value") or 0)] for t in (r.get("tiers") or [])],
            "total": (f"Primary Reference Tier ({summ.get('reference_tier_label', '')} @ {summ.get('reference_moq_qty', 0):,} pcs)", summ.get("total_cost_per_piece_rs", 0)),
        },
    ]
    return {"title": "COMMERCIAL MULTI-TIER VOLUME-BREAK RFQ QUOTATION", "sheet_name": "Volume-Break RFQ", "meta": meta_rows, "sections": sections, "grand_label": f"PRIMARY QUOTED UNIT PRICE ({summ.get('reference_moq_qty', 1)} PCS MOQ)", "grand_val": summ.get("total_cost_per_piece_rs", 0)}


def export_multi_format_excel(format_id: str, calc_result: dict[str, Any], raw_inputs: dict[str, Any] | None = None) -> bytes:
    """Export Formats 02-05 as a formatted Excel (.xlsx) workbook with live Excel SUM formulas."""
    spec = _build_document_spec(format_id, calc_result)
    hdr = calc_result.get("header") or {}
    wb = Workbook()
    ws = wb.active
    ws.title = spec["sheet_name"][:31]
    for col_idx, width in enumerate([24, 18, 18, 15, 16, 17], start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # Title banner (Row 1)
    ws.row_dimensions[1].height = 32
    ws.merge_cells("A1:F1")
    ws["A1"] = spec["title"]
    for c in range(1, 7):
        cell = ws.cell(row=1, column=c)
        cell.font = _FONT_TITLE
        cell.fill = _FILL_TITLE
        cell.alignment = _ALIGN_C
        cell.border = _BORDER

    logo_path = _resolve_brand_logo(hdr)
    if logo_path:
        with PILImage.open(logo_path) as im:
            iw, ih = im.size
        scale = min(100.0 / max(1, iw), 28.0 / max(1, ih))
        xl_img = XLImage(str(logo_path))
        xl_img.width = max(20, int(iw * scale))
        xl_img.height = max(12, int(ih * scale))
        ws.add_image(xl_img, "A1")

    row = 2
    for m_row in spec["meta"]:
        for idx, val in enumerate(m_row):
            col = 1 if idx == 0 else 2 if idx == 1 else 4 if idx == 2 else 5
            if idx == 1:
                ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=3)
            elif idx == 3:
                ws.merge_cells(start_row=row, start_column=5, end_row=row, end_column=6)
            ws.cell(row=row, column=col, value=val)
        for c in range(1, 7):
            cell = ws.cell(row=row, column=c)
            cell.font = _FONT_BOLD if c in (1, 4) else _FONT_BODY
            cell.fill = _FILL_SUB if c in (1, 4) else PatternFill(fill_type=None)
            cell.border = _BORDER
            cell.alignment = _ALIGN_L
        row += 1

    for sec in spec["sections"]:
        row += 1
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=6)
        ws.cell(row=row, column=1, value=sec["title"])
        for c in range(1, 7):
            cell = ws.cell(row=row, column=c)
            cell.font = _FONT_SEC
            cell.fill = _FILL_SEC
            cell.border = _BORDER
            cell.alignment = _ALIGN_L
        row += 1

        for c, col_title in enumerate(sec["cols"], start=1):
            cell = ws.cell(row=row, column=c, value=col_title)
            cell.font = _FONT_HDR
            cell.fill = _FILL_SUB
            cell.border = _BORDER
            cell.alignment = _ALIGN_C
        row += 1

        start_data = row
        for drow in sec["rows"]:
            for c, val in enumerate(drow, start=1):
                cell = ws.cell(row=row, column=c, value=val)
                cell.font = _FONT_BODY
                cell.border = _BORDER
                if isinstance(val, (int, float)):
                    cell.number_format = "#,##0.00"
                    cell.alignment = _ALIGN_R
                else:
                    cell.alignment = _ALIGN_L
            row += 1
        end_data = row - 1

        tot_lbl, tot_val = sec["total"]
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
        ws.cell(row=row, column=1, value=tot_lbl)
        sum_col = sec.get("sum_col")
        if sum_col is not None and end_data >= start_data and sec["title"].startswith(("B.", "C.")):
            col_ltr = get_column_letter(sum_col + 1)
            ws.cell(row=row, column=6, value=f"=SUM({col_ltr}{start_data}:{col_ltr}{end_data})")
        else:
            ws.cell(row=row, column=6, value=float(tot_val or 0))
        for c in range(1, 7):
            cell = ws.cell(row=row, column=c)
            cell.font = _FONT_BOLD
            cell.fill = _FILL_SOFT
            cell.border = _BORDER
            cell.alignment = _ALIGN_R if c in (1, 6) else _ALIGN_L
            if c == 6:
                cell.number_format = "#,##0.00"
        row += 1

    row += 1
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
    ws.cell(row=row, column=1, value=spec["grand_label"])
    ws.cell(row=row, column=6, value=float(spec["grand_val"] or 0))
    for c in range(1, 7):
        cell = ws.cell(row=row, column=c)
        cell.font = _FONT_BOLD
        cell.fill = _FILL_GREEN
        cell.border = _BORDER
        cell.alignment = _ALIGN_C if c == 1 else _ALIGN_R
        if c == 6:
            cell.number_format = "#,##0.00"

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_multi_format_pdf(format_id: str, calc_result: dict[str, Any]) -> bytes:
    """Export Formats 02-05 as a formatted A4 ReportLab PDF sheet."""
    spec = _build_document_spec(format_id, calc_result)
    hdr = calc_result.get("header") or {}
    buf = BytesIO()
    doc = BaseDocTemplate(buf, pagesize=A4, leftMargin=10 * mm, rightMargin=10 * mm, topMargin=10 * mm, bottomMargin=10 * mm, title=spec["title"])
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="mfq", frames=[frame])])

    base = getSampleStyleSheet()
    s_l = ParagraphStyle("ML", parent=base["Normal"], fontName="Helvetica", fontSize=7.6, leading=9.5, alignment=TA_LEFT)
    s_lb = ParagraphStyle("MLB", parent=s_l, fontName="Helvetica-Bold")
    s_c = ParagraphStyle("MC", parent=s_l, fontName="Helvetica-Bold", alignment=TA_CENTER)
    s_r = ParagraphStyle("MR", parent=s_l, alignment=TA_RIGHT)
    s_rb = ParagraphStyle("MRB", parent=s_r, fontName="Helvetica-Bold")
    s_title = ParagraphStyle("MT", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11, leading=13, textColor=colors.white, alignment=TA_CENTER)

    def _p(txt: Any, st: ParagraphStyle = s_l) -> Paragraph:
        return Paragraph(escape(str(txt if txt is not None else "")), st)

    col_w = [36 * mm, 32 * mm, 32 * mm, 26 * mm, 30 * mm, 34 * mm]
    rows: list[list[Any]] = []
    cmds: list[tuple[Any, ...]] = [
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#334155")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]

    def add_row(cells: list[Any]) -> int:
        rows.append(cells)
        return len(rows) - 1

    # Banner
    logo_path = _resolve_brand_logo(hdr)
    logo_cell: Any = _p(hdr.get("supplier_name") or "NANVI", s_title)
    if logo_path:
        try:
            with PILImage.open(logo_path) as im:
                iw, ih = im.size
            scale = min(28 * mm / max(1, iw), 9 * mm / max(1, ih))
            logo_cell = RLImage(str(logo_path), width=max(10 * mm, iw * scale), height=max(5 * mm, ih * scale))
        except Exception:
            pass
    r0 = add_row([logo_cell, _p(spec["title"], s_title), "", "", "", ""])
    cmds.extend([
        ("SPAN", (1, r0), (5, r0)),
        ("BACKGROUND", (0, r0), (5, r0), colors.HexColor("#031427")),
    ])

    # Meta
    for m in spec["meta"]:
        rm = add_row([_p(m[0], s_lb), _p(m[1]), "", _p(m[2], s_lb), _p(m[3]), ""])
        cmds.extend([("SPAN", (1, rm), (2, rm)), ("SPAN", (4, rm), (5, rm)), ("BACKGROUND", (0, rm), (0, rm), colors.HexColor("#F1F5F9")), ("BACKGROUND", (3, rm), (3, rm), colors.HexColor("#F1F5F9"))])

    for sec in spec["sections"]:
        rs = add_row([_p(sec["title"], s_lb), "", "", "", "", ""])
        cmds.extend([("SPAN", (0, rs), (5, rs)), ("BACKGROUND", (0, rs), (5, rs), colors.HexColor("#E2E8F0"))])
        rh = add_row([_p(c, s_c) for c in sec["cols"]])
        cmds.append(("BACKGROUND", (0, rh), (5, rh), colors.HexColor("#F8FAFC")))
        for drow in sec["rows"]:
            formatted = []
            for v in drow:
                if isinstance(v, (int, float)):
                    formatted.append(_p(_fmt(v), s_r))
                else:
                    formatted.append(_p(v))
            add_row(formatted)
        tlbl, tval = sec["total"]
        rt = add_row([_p(tlbl, s_rb), "", "", "", "", _p(_fmt(tval), s_rb)])
        cmds.extend([("SPAN", (0, rt), (4, rt)), ("BACKGROUND", (0, rt), (5, rt), colors.HexColor("#DCFCE7"))])

    rg = add_row([_p(spec["grand_label"], s_c), "", "", "", "", _p(_fmt(spec["grand_val"]), s_rb)])
    cmds.extend([("SPAN", (0, rg), (4, rg)), ("BACKGROUND", (0, rg), (5, rg), colors.HexColor("#86EFAC"))])

    tbl = Table(rows, colWidths=col_w, repeatRows=1)
    tbl.setStyle(cmds)
    doc.build([tbl])
    return buf.getvalue()
