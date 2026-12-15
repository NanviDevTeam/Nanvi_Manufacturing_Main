"""OpenPyXL Excel Exporter for Format 01 (GUIC Cost Work Sheet)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage

from ..branding import get_branding_asset_path, get_default_branding_asset


_THIN = Side(style="thin", color="000000")
_MED = Side(style="medium", color="000000")
_BORDER_CELL = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_BORDER_OUTER_BOTTOM = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_MED)

_FONT_TITLE = Font(name="Calibri", size=12, bold=True, color="0F172A")
_FONT_BRAND = Font(name="Calibri", size=18, bold=True, color="C81E1E")
_FONT_SECTION = Font(name="Calibri", size=10, bold=True, color="0F172A")
_FONT_HDR = Font(name="Calibri", size=9.5, bold=True, color="0F172A")
_FONT_BODY = Font(name="Calibri", size=9.5, bold=False, color="111827")
_FONT_BOLD = Font(name="Calibri", size=9.5, bold=True, color="000000")
_FONT_RED = Font(name="Calibri", size=9.5, bold=False, color="B91C1C")

_FILL_SECTION = PatternFill("solid", fgColor="E2E8F0")
_FILL_SUBHDR = PatternFill("solid", fgColor="F1F5F9")
_FILL_GREEN = PatternFill("solid", fgColor="86EFAC")
_FILL_SOFT_GREEN = PatternFill("solid", fgColor="DCFCE7")

_ALIGN_L = Alignment(horizontal="left", vertical="center", wrap_text=True)
_ALIGN_C = Alignment(horizontal="center", vertical="center", wrap_text=True)
_ALIGN_R = Alignment(horizontal="right", vertical="center", wrap_text=True)


def _style_range(ws, min_col: int, min_row: int, max_col: int, max_row: int, *, font=None, fill=None, border=_BORDER_CELL, alignment=None):
    for r in range(min_row, max_row + 1):
        for c in range(min_col, max_col + 1):
            cell = ws.cell(row=r, column=c)
            if font:
                cell.font = font
            if fill:
                cell.fill = fill
            if border:
                cell.border = border
            if alignment:
                cell.alignment = alignment


def export_format_01_excel(calc_result: dict[str, Any], raw_inputs: dict[str, Any] | None = None, output_path: str | Path | None = None) -> bytes:
    """Generate a formatted Excel workbook matching the GUIC Cost Work Sheet with live Excel formulas."""
    wb = Workbook()
    ws = wb.active
    ws.title = "GUIC Cost Work Sheet"
    ws.views.sheetView[0].showGridLines = True

    # Column widths (A..J)
    col_widths = {1: 18, 2: 14, 3: 11, 4: 18, 5: 13, 6: 13, 7: 13, 8: 12, 9: 13, 10: 14}
    for idx, w in col_widths.items():
        ws.column_dimensions[get_column_letter(idx)].width = w

    hdr = calc_result.get("header") or {}
    mat = calc_result.get("material") or {}
    proc = calc_result.get("process") or {}
    tr = calc_result.get("transportation") or {}
    pk = calc_result.get("packing") or {}
    oth = calc_result.get("other") or {}
    in_mat = (raw_inputs or {}).get("material") or {}

    # ── TITLE & HEADER (Rows 1-3) ─────────────────────────────────────────────
    ws.row_dimensions[1].height = 34
    ws.merge_cells("A1:B1")
    logo_id = hdr.get("logo_asset_id")
    logo_path = get_branding_asset_path(logo_id) if logo_id else None
    if not logo_path and logo_id != "none":
        def_logo = get_default_branding_asset("logo")
        logo_path = get_branding_asset_path(def_logo["id"]) if def_logo else None
    if logo_path:
        ws["A1"] = ""
        _style_range(ws, 1, 1, 2, 1, font=_FONT_BRAND, alignment=_ALIGN_L)
        with PILImage.open(logo_path) as im:
            iw, ih = im.size
        scale = min(130.0 / max(1, iw), 38.0 / max(1, ih))
        xl_logo = XLImage(str(logo_path))
        xl_logo.width = max(24, int(iw * scale))
        xl_logo.height = max(14, int(ih * scale))
        ws.add_image(xl_logo, "A1")
    else:
        ws["A1"] = (hdr.get("supplier_name") or "NSK").split()[0][:12]
        _style_range(ws, 1, 1, 2, 1, font=_FONT_BRAND, alignment=_ALIGN_L)

    ws.merge_cells("C1:J1")
    ws["C1"] = "GUIC - MACHINING PART QUOTATION"
    _style_range(ws, 3, 1, 10, 1, font=_FONT_TITLE, alignment=_ALIGN_C)

    ws.row_dimensions[2].height = 24
    ws.merge_cells("A2:B2"); ws["A2"] = "Part name"
    ws.merge_cells("C2:D2"); ws["C2"] = hdr.get("part_name", "")
    ws["E2"] = "SOP"
    ws["F2"] = hdr.get("sop", "IMMEDIATE")
    ws.merge_cells("G2:H2"); ws["G2"] = "Supplier Name"
    ws.merge_cells("I2:J2"); ws["I2"] = hdr.get("supplier_name", "")
    _style_range(ws, 1, 2, 10, 2, font=_FONT_BODY, alignment=_ALIGN_L)
    ws["E2"].alignment = _ALIGN_C
    ws["F2"].alignment = _ALIGN_C
    ws["I2"].alignment = _ALIGN_C

    ws.row_dimensions[3].height = 22
    ws.merge_cells("A3:B3"); ws["A3"] = "Part number"
    ws.merge_cells("C3:D3"); ws["C3"] = hdr.get("part_number", "")
    ws["E3"] = "Volume/ANNUM"
    ws["F3"] = float(hdr.get("volume_annum") or 0)
    ws["F3"].number_format = "#,##0"
    ws.merge_cells("G3:H3"); ws["G3"] = "Quotation date"
    ws.merge_cells("I3:J3"); ws["I3"] = hdr.get("quotation_date", "")
    _style_range(ws, 1, 3, 10, 3, font=_FONT_BODY, alignment=_ALIGN_L)
    ws["F3"].alignment = _ALIGN_C
    ws["I3"].alignment = _ALIGN_C

    # ── SECTION A: MATERIAL COST (Rows 4-10) ──────────────────────────────────
    ws.row_dimensions[4].height = 20
    ws.merge_cells("A4:J4"); ws["A4"] = "A.MATERIAL COST"
    _style_range(ws, 1, 4, 10, 4, font=_FONT_SECTION, fill=_FILL_SECTION, alignment=_ALIGN_L)

    ws.row_dimensions[5].height = 20
    ws.merge_cells("A5:B5"); ws["A5"] = "Contents"
    ws["C5"] = "Price"
    ws.merge_cells("D5:E5"); ws["D5"] = "Contents"
    ws["F5"] = "Price"
    ws.merge_cells("G5:I5"); ws["G5"] = "Contents"
    ws["J5"] = "Price"
    _style_range(ws, 1, 5, 10, 5, font=_FONT_HDR, fill=_FILL_SUBHDR, alignment=_ALIGN_C)

    for r in range(6, 11):
        ws.row_dimensions[r].height = 19

    ws.merge_cells("A6:B6"); ws["A6"] = "RM spec / Grade"
    ws["C6"] = mat.get("rm_spec_grade", "")
    ws.merge_cells("D6:E6"); ws["D6"] = "Input weight (in kgs)"
    density = float(mat.get("material_density_g_cm3") or 7.85)
    pi_c = float(mat.get("pi_constant") or 3.14)
    if mat.get("input_weight_auto", True) and not in_mat.get("input_weight_override_kg"):
        ws["F6"] = f"={pi_c}*((C9/2)^2)*C10*{density}/1000000"
    else:
        ws["F6"] = float(mat.get("input_weight_kg_raw") or mat.get("input_weight_kg") or 0)
    ws.merge_cells("G6:I6"); ws["G6"] = "Finish Weight (in kgs)"
    ws["J6"] = float(mat.get("finish_weight_kg") or 0)

    ws.merge_cells("A7:B7"); ws["A7"] = "Landed price/kg"
    ws["C7"] = float(mat.get("landed_price_per_kg") or 0)
    ws.merge_cells("D7:E7"); ws["D7"] = "Input RM cost/pc"
    ws["F7"] = "=F6*C7"
    ws.merge_cells("G7:I7"); ws["G7"] = "Scrap weight/pc (in kgs)"
    ws["J7"] = "=MAX(0,F6-J6)"

    ws.merge_cells("A8:B8"); ws["A8"] = "Scrap rate/kg"
    ws["C8"] = float(mat.get("scrap_rate_per_kg") or 0)
    ws.merge_cells("D8:E8")
    ws.merge_cells("G8:I8"); ws["G8"] = "Scrap ratio (in %)"
    ws["J8"] = float(mat.get("scrap_ratio_pct") or 0) / 100.0

    ws.merge_cells("A9:B9"); ws["A9"] = "Input dia (in mm)"
    ws["C9"] = float(mat.get("input_dia_mm") or 0)
    ws.merge_cells("D9:E9")
    ws.merge_cells("G9:I9"); ws["G9"] = "Scrap cost/pc"
    ws["J9"] = "=J7*C8*J8"

    ws.merge_cells("A10:B10"); ws["A10"] = "Input Length (in mm)"
    ws["C10"] = float(mat.get("input_length_mm") or 0)
    ws.merge_cells("D10:E10")
    ws.merge_cells("G10:I10"); ws["G10"] = "Total Material cost/pc (A)\nIncluding Forging, S/B & P/Mcg"
    ws.row_dimensions[10].height = 28
    ws["J10"] = "=F7-J9"

    _style_range(ws, 1, 6, 10, 10, font=_FONT_BODY, alignment=_ALIGN_L)
    for cell_ref, fmt in [
        ("F6", "0.00"), ("J6", "0.00"), ("C7", "0.00"), ("F7", "0.00"), ("J7", "0.00"),
        ("C8", "0.00"), ("J8", "0%"), ("C9", "0.00"), ("J9", "0.00"), ("C10", "0.00"), ("J10", "0.00"),
    ]:
        ws[cell_ref].alignment = _ALIGN_R
        ws[cell_ref].number_format = fmt
    ws["C6"].alignment = _ALIGN_C
    ws["C7"].font = _FONT_BOLD
    ws["A8"].font = _FONT_RED; ws["C8"].font = _FONT_RED
    ws["J9"].font = _FONT_RED
    ws["G10"].font = _FONT_BOLD; ws["J10"].font = _FONT_BOLD

    # ── SECTION B: PROCESS COST ───────────────────────────────────────────────
    r = 11
    ws.row_dimensions[r].height = 20
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
    ws.cell(r, 1, "B. PROCESS COST")
    _style_range(ws, 1, r, 10, r, font=_FONT_SECTION, fill=_FILL_SECTION, alignment=_ALIGN_L)

    r += 1
    ws.row_dimensions[r].height = 26
    ws.cell(r, 1, "Operation")
    ws.cell(r, 2, "Machine")
    ws.cell(r, 3, "MHR")
    ws.merge_cells(start_row=r, start_column=4, end_row=r, end_column=6)
    ws.cell(r, 4, "Process description")
    ws.cell(r, 7, "Nett C/T\n(in secs)")
    ws.cell(r, 8, "ET ratio\n(in %)")
    ws.cell(r, 9, "Gross C/T\n(in secs)")
    ws.cell(r, 10, "Cost/pc\n(in Rs)")
    _style_range(ws, 1, r, 10, r, font=_FONT_HDR, fill=_FILL_SUBHDR, alignment=_ALIGN_C)

    ops = proc.get("operations") or []
    op_start = r + 1
    for op in ops:
        r += 1
        ws.row_dimensions[r].height = 19
        ws.cell(r, 1, op.get("operation", ""))
        ws.cell(r, 2, op.get("machine", ""))
        mhr_val = op.get("mhr")
        ws.cell(r, 3, float(mhr_val) if mhr_val is not None else "-")
        ws.merge_cells(start_row=r, start_column=4, end_row=r, end_column=6)
        ws.cell(r, 4, op.get("process_description", ""))
        if op.get("mode") == "timed":
            ws.cell(r, 7, float(op.get("nett_ct_secs") or 0))
            ws.cell(r, 8, float(op.get("et_ratio_pct") or 0) / 100.0)
            ws.cell(r, 9, f"=G{r}*(1+H{r})")
            ws.cell(r, 10, f"=I{r}/3600*C{r}")
        else:
            ws.cell(r, 7, "-")
            ws.cell(r, 8, "-")
            ws.cell(r, 9, "-")
            ws.cell(r, 10, float(op.get("cost_pc_raw") if op.get("cost_pc_raw") is not None else (op.get("cost_pc") or 0)))

        _style_range(ws, 1, r, 10, r, font=_FONT_BODY, alignment=_ALIGN_L)
        ws.cell(r, 3).alignment = _ALIGN_R if mhr_val is not None else _ALIGN_C
        if mhr_val is not None:
            ws.cell(r, 3).number_format = "0.00"
        if op.get("mode") == "timed":
            ws.cell(r, 7).alignment = _ALIGN_R; ws.cell(r, 7).number_format = "0.00"
            ws.cell(r, 8).alignment = _ALIGN_R; ws.cell(r, 8).number_format = "0%"
            ws.cell(r, 9).alignment = _ALIGN_R; ws.cell(r, 9).number_format = "0"
        else:
            for c_idx in (7, 8, 9):
                ws.cell(r, c_idx).alignment = _ALIGN_C
        ws.cell(r, 10).alignment = _ALIGN_R; ws.cell(r, 10).number_format = "0.00"

    op_end = r
    r += 1
    proc_total_row = r
    ws.row_dimensions[r].height = 20
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=6)
    ws.merge_cells(start_row=r, start_column=7, end_row=r, end_column=9)
    ws.cell(r, 7, "Total Process cost/pc")
    ws.cell(r, 10, f"=SUM(J{op_start}:J{op_end})" if op_end >= op_start else 0.0)
    _style_range(ws, 1, r, 10, r, font=_FONT_BOLD, alignment=_ALIGN_R)
    ws.cell(r, 10).number_format = "0.00"

    # ── SECTION C: TRANSPORTATION COST (INTERNAL) ─────────────────────────────
    r += 1
    ws.row_dimensions[r].height = 20
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
    ws.cell(r, 1, "C. TRANSPORTATION COST (INTERNAL)")
    _style_range(ws, 1, r, 10, r, font=_FONT_SECTION, fill=_FILL_SECTION, alignment=_ALIGN_L)

    r += 1
    ws.row_dimensions[r].height = 20
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=2); ws.cell(r, 1, "Contents")
    ws.cell(r, 3, "Price")
    ws.merge_cells(start_row=r, start_column=4, end_row=r, end_column=5); ws.cell(r, 4, "Contents")
    ws.cell(r, 6, "Price")
    ws.merge_cells(start_row=r, start_column=7, end_row=r, end_column=9); ws.cell(r, 7, "Contents")
    ws.cell(r, 10, "Price")
    _style_range(ws, 1, r, 10, r, font=_FONT_HDR, fill=_FILL_SUBHDR, alignment=_ALIGN_C)

    tr_r1 = r + 1
    tr_r2 = r + 2
    tr_r3 = r + 3
    tr_r4 = r + 4
    for rr in (tr_r1, tr_r2, tr_r3, tr_r4):
        ws.row_dimensions[rr].height = 19

    ws.merge_cells(f"A{tr_r1}:B{tr_r1}"); ws[f"A{tr_r1}"] = "No. of pcs"; ws[f"C{tr_r1}"] = float(tr.get("no_of_pcs") or 1)
    ws.merge_cells(f"D{tr_r1}:E{tr_r1}"); ws[f"D{tr_r1}"] = "Exp/trip"; ws[f"F{tr_r1}"] = float(tr.get("exp_per_trip") or 0)
    ws.merge_cells(f"G{tr_r1}:I{tr_r1}"); ws[f"G{tr_r1}"] = "Toll fee"; ws[f"J{tr_r1}"] = float(tr.get("toll_fee") or 0)

    ws.merge_cells(f"A{tr_r2}:B{tr_r2}"); ws[f"A{tr_r2}"] = "Distance"; ws[f"C{tr_r2}"] = float(tr.get("distance_km") or 0)
    ws.merge_cells(f"D{tr_r2}:E{tr_r2}"); ws[f"D{tr_r2}"] = "Driver wages"; ws[f"F{tr_r2}"] = float(tr.get("driver_wages") or 0)
    ws.merge_cells(f"G{tr_r2}:I{tr_r2}"); ws[f"G{tr_r2}"] = "Total cost / trip"
    ws[f"J{tr_r2}"] = f"=F{tr_r1}+F{tr_r2}+F{tr_r3}+F{tr_r4}+J{tr_r1}"

    ws.merge_cells(f"A{tr_r3}:B{tr_r3}"); ws[f"A{tr_r3}"] = "Milage"; ws[f"C{tr_r3}"] = float(tr.get("mileage_km_per_ltr") or 1)
    ws.merge_cells(f"D{tr_r3}:E{tr_r3}"); ws[f"D{tr_r3}"] = "Depreciation Cost"; ws[f"F{tr_r3}"] = float(tr.get("depreciation_cost") or 0)
    ws.merge_cells(f"G{tr_r3}:H{tr_r3}"); ws[f"G{tr_r3}"] = "Profit on total trip @"
    ws[f"I{tr_r3}"] = float(tr.get("profit_on_trip_pct") or 0) / 100.0
    ws[f"J{tr_r3}"] = f"=J{tr_r2}*I{tr_r3}"

    ws.merge_cells(f"A{tr_r4}:B{tr_r4}"); ws[f"A{tr_r4}"] = "Fuel cost/ltr"; ws[f"C{tr_r4}"] = float(tr.get("fuel_cost_per_ltr") or 0)
    ws.merge_cells(f"D{tr_r4}:E{tr_r4}"); ws[f"D{tr_r4}"] = "Maintanence cost"; ws[f"F{tr_r4}"] = float(tr.get("maintenance_cost") or 0)
    ws.merge_cells(f"G{tr_r4}:I{tr_r4}"); ws[f"G{tr_r4}"] = "Forwarding cost (C )"
    ws[f"J{tr_r4}"] = f"=(J{tr_r2}+J{tr_r3})/C{tr_r1}"

    _style_range(ws, 1, tr_r1, 10, tr_r4, font=_FONT_BODY, alignment=_ALIGN_L)
    for rr in (tr_r1, tr_r2, tr_r3, tr_r4):
        for col in (3, 6, 10):
            ws.cell(rr, col).alignment = _ALIGN_R
            ws.cell(rr, col).number_format = "0.00"
    ws[f"C{tr_r1}"].number_format = "0"
    ws[f"I{tr_r3}"].alignment = _ALIGN_R; ws[f"I{tr_r3}"].number_format = "0%"
    ws[f"G{tr_r4}"].font = _FONT_BOLD; ws[f"J{tr_r4}"].font = _FONT_BOLD
    trans_total_row = tr_r4

    # ── SECTION D: PACKING COST (returnable bins used) ─────────────────────────
    r = tr_r4 + 1
    ws.row_dimensions[r].height = 20
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=10)
    ws.cell(r, 1, "D. PACKING COST (returnable bins used)")
    _style_range(ws, 1, r, 10, r, font=_FONT_SECTION, fill=_FILL_SECTION, alignment=_ALIGN_L)

    r += 1
    ws.row_dimensions[r].height = 20
    for col, txt in [(1, "Contents"), (2, "L"), (3, "W"), (4, "H"), (5, "No. of pcs"), (8, "Price/pc"), (9, "Qty"), (10, "Total cost")]:
        ws.cell(r, col, txt)
    ws.merge_cells(start_row=r, start_column=6, end_row=r, end_column=7)
    ws.cell(r, 6, "Reqd packing items")
    _style_range(ws, 1, r, 10, r, font=_FONT_HDR, fill=_FILL_SUBHDR, alignment=_ALIGN_C)

    pk_items = pk.get("packing_items") or []
    pk_rows = max(4, len(pk_items) + 1)
    pk_start = r + 1
    for i in range(pk_rows):
        rr = pk_start + i
        ws.row_dimensions[rr].height = 19
        _style_range(ws, 1, rr, 10, rr, font=_FONT_BODY, alignment=_ALIGN_L)

    # Left side 4 fixed rows for bin specs
    pk_r1, pk_r2, pk_r3, pk_r4 = pk_start, pk_start + 1, pk_start + 2, pk_start + 3
    ws.cell(pk_r1, 1, "Plastic bin")
    ws.cell(pk_r1, 2, float(pk.get("bin_l_mm") or 0))
    ws.cell(pk_r1, 3, float(pk.get("bin_w_mm") or 0))
    ws.cell(pk_r1, 4, float(pk.get("bin_h_mm") or 0))
    ws.cell(pk_r1, 5, f"=J6*E{pk_r2}")

    ws.cell(pk_r2, 1, "Part size")
    ws.cell(pk_r2, 2, float(pk.get("part_l_mm") or 0))
    ws.cell(pk_r2, 3, float(pk.get("part_w_mm") or 0))
    ws.cell(pk_r2, 4, float(pk.get("part_h_mm") or 0))
    ws.cell(pk_r2, 5, f"=INT(B{pk_r1}/B{pk_r2})*INT(C{pk_r1}/C{pk_r2})*INT(D{pk_r1}/D{pk_r2})")

    for col, txt in [(1, "Price/bin"), (2, "Bins reqd"), (3, "Ass.Bin life"), (4, "Annual vol"), (5, "Bin cost/pc")]:
        ws.cell(pk_r3, col, txt).font = _FONT_HDR
        ws.cell(pk_r3, col).alignment = _ALIGN_C

    ws.cell(pk_r4, 1, float(pk.get("price_per_bin") or 0))
    ws.cell(pk_r4, 2, float(pk.get("bins_reqd") or 0))
    ws.cell(pk_r4, 3, f"{int(float(pk.get('assumed_bin_life_years') or 1))} year")
    ws.cell(pk_r4, 4, float(pk.get("annual_vol") or 1))
    life_yrs = float(pk.get("assumed_bin_life_years") or 1)
    ws.cell(pk_r4, 5, f"=(A{pk_r4}*B{pk_r4})/({life_yrs}*D{pk_r4})")

    for rr in (pk_r1, pk_r2, pk_r4):
        for col in (2, 3, 4, 5):
            ws.cell(rr, col).alignment = _ALIGN_C if rr == pk_r1 and col < 5 else _ALIGN_R
    ws.cell(pk_r1, 5).number_format = "0.00"
    ws.cell(pk_r2, 2).number_format = "0.00"; ws.cell(pk_r2, 3).number_format = "0.00"; ws.cell(pk_r2, 4).number_format = "0.00"
    ws.cell(pk_r4, 1).alignment = _ALIGN_C; ws.cell(pk_r4, 2).alignment = _ALIGN_C; ws.cell(pk_r4, 3).alignment = _ALIGN_C; ws.cell(pk_r4, 4).alignment = _ALIGN_C
    ws.cell(pk_r4, 5).alignment = _ALIGN_C; ws.cell(pk_r4, 5).number_format = "0.00"

    # Right side packing items + Total packing cost (D)
    item_end = pk_start + len(pk_items) - 1
    for i, item in enumerate(pk_items):
        rr = pk_start + i
        ws.merge_cells(start_row=rr, start_column=6, end_row=rr, end_column=7)
        ws.cell(rr, 6, item.get("item_name", ""))
        ws.cell(rr, 8, float(item.get("price_pc") or 0))
        ws.cell(rr, 8).alignment = _ALIGN_R; ws.cell(rr, 8).number_format = "0.00"
        ws.cell(rr, 9, float(item.get("qty") or 0))
        ws.cell(rr, 9).alignment = _ALIGN_R
        ws.cell(rr, 10, f"=H{rr}*I{rr}")
        ws.cell(rr, 10).alignment = _ALIGN_R; ws.cell(rr, 10).number_format = "0.00"

    pack_total_row = pk_start + pk_rows - 1
    ws.merge_cells(start_row=pack_total_row, start_column=6, end_row=pack_total_row, end_column=9)
    ws.cell(pack_total_row, 6, "Total packing cost (D)")
    ws.cell(pack_total_row, 6).font = _FONT_BOLD; ws.cell(pack_total_row, 6).alignment = _ALIGN_C
    sum_expr = f"SUM(J{pk_start}:J{item_end})" if item_end >= pk_start else "0"
    if pk.get("include_bin_amortization_in_packing"):
        sum_expr = f"{sum_expr}+E{pk_r4}"
    ws.cell(pack_total_row, 10, f"={sum_expr}")
    ws.cell(pack_total_row, 10).font = _FONT_BOLD; ws.cell(pack_total_row, 10).alignment = _ALIGN_R
    ws.cell(pack_total_row, 10).number_format = "0.00"

    # ── SECTION E: OTHER COST & TOTAL PART COST BREAK DOWN/PC ─────────────────
    r = pack_total_row + 1
    ws.row_dimensions[r].height = 20
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=5); ws.cell(r, 1, "E. OTHER COST")
    ws.merge_cells(start_row=r, start_column=6, end_row=r, end_column=10); ws.cell(r, 6, "TOTAL PART COST BREAK DOWN/PC")
    _style_range(ws, 1, r, 10, r, font=_FONT_SECTION, fill=_FILL_SECTION, alignment=_ALIGN_L)

    r += 1
    ws.row_dimensions[r].height = 20
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=3); ws.cell(r, 1, "Contents")
    ws.cell(r, 4, "Percentage"); ws.cell(r, 5, "Cost/pc")
    ws.merge_cells(start_row=r, start_column=6, end_row=r, end_column=9); ws.cell(r, 6, "DETAILS")
    ws.cell(r, 10, "COST/PC")
    _style_range(ws, 1, r, 10, r, font=_FONT_HDR, fill=_FILL_SUBHDR, alignment=_ALIGN_C)

    e1, e2, e3, e4, e5, e_tot = r + 1, r + 2, r + 3, r + 4, r + 5, r + 6
    for rr in (e1, e2, e3, e4, e5, e_tot):
        ws.row_dimensions[rr].height = 19
        _style_range(ws, 1, rr, 10, rr, font=_FONT_BODY, alignment=_ALIGN_L)
        ws.merge_cells(start_row=rr, start_column=1, end_row=rr, end_column=3)
        ws.merge_cells(start_row=rr, start_column=6, end_row=rr, end_column=9)

    ws.cell(e1, 1, "ICC on RM cost"); ws.cell(e1, 4, float(oth.get("icc_pct") or 0) / 100.0); ws.cell(e1, 5, f"=F7*D{e1}")
    ws.cell(e2, 1, "Admin cost on RM+process cost"); ws.cell(e2, 4, float(oth.get("admin_pct") or 0) / 100.0); ws.cell(e2, 5, f"=(J10+J{proc_total_row})*D{e2}")
    ws.cell(e3, 1, "OH cost on process cost"); ws.cell(e3, 4, float(oth.get("oh_pct") or 0) / 100.0); ws.cell(e3, 5, f"=J{proc_total_row}*D{e3}")
    ws.cell(e4, 1, "Rejection on RM+Process cost"); ws.cell(e4, 4, float(oth.get("rejection_pct") or 0) / 100.0); ws.cell(e4, 5, f"=(J10+J{proc_total_row})*D{e4}")
    ws.cell(e5, 1, "Profit on RM +Process cost"); ws.cell(e5, 4, float(oth.get("profit_pct") or 0) / 100.0); ws.cell(e5, 5, f"=(J10+J{proc_total_row})*D{e5}")
    ws.cell(e_tot, 1, "Total other cost (E )"); ws.cell(e_tot, 5, f"=SUM(E{e1}:E{e5})")

    ws.cell(e1, 6, "A. Total material cost/pc (in Rs)"); ws.cell(e1, 10, "=J10")
    ws.cell(e2, 6, "B. Total Process cost/pc (in Rs)"); ws.cell(e2, 10, f"=J{proc_total_row}")
    ws.cell(e3, 6, "C. Internal Transportation cost/pc (in Rs)"); ws.cell(e3, 10, f"=J{trans_total_row}")
    ws.cell(e4, 6, "D. Total packing cost/pc (in Rs)"); ws.cell(e4, 10, f"=J{pack_total_row}")
    ws.cell(e5, 6, "E. Other cost/pc (incl. profit) (in Rs)"); ws.cell(e5, 10, f"=E{e_tot}")
    ws.cell(e_tot, 6, "TOTAL PURCHASING PRICE/PC"); ws.cell(e_tot, 10, f"=SUM(J{e1}:J{e5})")

    for rr in (e1, e2, e3, e4, e5):
        ws.cell(rr, 4).alignment = _ALIGN_R; ws.cell(rr, 4).number_format = "0.0%"
        ws.cell(rr, 5).alignment = _ALIGN_R; ws.cell(rr, 5).number_format = "0.00"
        ws.cell(rr, 10).alignment = _ALIGN_R; ws.cell(rr, 10).number_format = "0.00"
    ws.cell(e5, 1).font = _FONT_BOLD; ws.cell(e5, 4).font = _FONT_BOLD; ws.cell(e5, 5).font = _FONT_BOLD
    ws.cell(e_tot, 1).font = _FONT_BOLD; ws.cell(e_tot, 5).font = _FONT_BOLD; ws.cell(e_tot, 5).alignment = _ALIGN_R; ws.cell(e_tot, 5).number_format = "0.00"
    ws.cell(e_tot, 6).font = _FONT_BOLD; ws.cell(e_tot, 10).font = _FONT_BOLD; ws.cell(e_tot, 10).alignment = _ALIGN_R; ws.cell(e_tot, 10).number_format = "0.00"

    # ── BOUGHT-OUT, CUSTOM SECTIONS & FINAL TOTAL ─────────────────────────────
    r_bush = e_tot + 1
    ws.row_dimensions[r_bush].height = 20

    ws.merge_cells(start_row=r_bush, start_column=1, end_row=r_bush, end_column=9)
    ws.cell(r_bush, 1, oth.get("taper_lock_bush_label") or "TAPER LOCK BUSH")
    ws.cell(r_bush, 10, float(oth.get("taper_lock_bush_cost") or 0))
    _style_range(ws, 1, r_bush, 10, r_bush, font=_FONT_BODY, fill=_FILL_SOFT_GREEN, alignment=_ALIGN_C)
    ws.cell(r_bush, 10).alignment = _ALIGN_R; ws.cell(r_bush, 10).number_format = "#,##0.00"

    cur_r = r_bush
    custom_total_refs: list[str] = []
    for csec in calc_result.get("custom_sections") or []:
        cur_r += 1
        ws.row_dimensions[cur_r].height = 20
        ws.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=10)
        ws.cell(cur_r, 1, f"{csec.get('code', 'F')}. {str(csec.get('title') or 'ADDITIONAL SECTION').upper()}")
        _style_range(ws, 1, cur_r, 10, cur_r, font=_FONT_SECTION, fill=_FILL_SECTION, alignment=_ALIGN_L)

        cur_r += 1
        ws.row_dimensions[cur_r].height = 20
        ws.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=5); ws.cell(cur_r, 1, "Description")
        ws.merge_cells(start_row=cur_r, start_column=6, end_row=cur_r, end_column=7); ws.cell(cur_r, 6, "Basis")
        ws.cell(cur_r, 8, "Qty / Batch")
        ws.cell(cur_r, 9, "Rate / %")
        ws.cell(cur_r, 10, "Cost/pc\n(in Rs)")
        _style_range(ws, 1, cur_r, 10, cur_r, font=_FONT_HDR, fill=_FILL_SUBHDR, alignment=_ALIGN_C)

        c_items = csec.get("items") or []
        c_start = cur_r + 1
        for it in c_items:
            cur_r += 1
            ws.row_dimensions[cur_r].height = 19
            ws.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=5)
            desc_txt = it.get("description") or ""
            if it.get("notes"):
                desc_txt = f"{desc_txt} ({it['notes']})" if desc_txt else it["notes"]
            ws.cell(cur_r, 1, desc_txt)
            ws.merge_cells(start_row=cur_r, start_column=6, end_row=cur_r, end_column=7)
            ws.cell(cur_r, 6, it.get("basis_label") or "Fixed / pc")
            ctype = it.get("calc_type") or "fixed_pc"
            qty_v = float(it.get("qty") or 0)
            rate_v = float(it.get("rate") or 0)
            _style_range(ws, 1, cur_r, 10, cur_r, font=_FONT_BODY, alignment=_ALIGN_L)
            ws.cell(cur_r, 6).alignment = _ALIGN_C
            if ctype in ("rate_qty", "lump_sum"):
                ws.cell(cur_r, 8, qty_v)
                ws.cell(cur_r, 8).alignment = _ALIGN_R
                ws.cell(cur_r, 8).number_format = "0.##"
            else:
                ws.cell(cur_r, 8, "-")
                ws.cell(cur_r, 8).alignment = _ALIGN_C

            if ctype in ("pct_rm", "pct_proc", "pct_rm_proc"):
                ws.cell(cur_r, 9, rate_v / 100.0)
                ws.cell(cur_r, 9).number_format = "0.0%"
            else:
                ws.cell(cur_r, 9, rate_v)
                ws.cell(cur_r, 9).number_format = "0.00"
            ws.cell(cur_r, 9).alignment = _ALIGN_R

            if ctype == "rate_qty":
                ws.cell(cur_r, 10, f"=I{cur_r}*H{cur_r}")
            elif ctype == "lump_sum":
                ws.cell(cur_r, 10, f"=IF(H{cur_r}>0,I{cur_r}/H{cur_r},0)")
            elif ctype == "pct_rm":
                ws.cell(cur_r, 10, f"=J10*I{cur_r}")
            elif ctype == "pct_proc":
                ws.cell(cur_r, 10, f"=J{proc_total_row}*I{cur_r}")
            elif ctype == "pct_rm_proc":
                ws.cell(cur_r, 10, f"=(J10+J{proc_total_row})*I{cur_r}")
            else:
                ws.cell(cur_r, 10, f"=I{cur_r}")
            ws.cell(cur_r, 10).alignment = _ALIGN_R
            ws.cell(cur_r, 10).number_format = "0.00"

        c_end = cur_r
        cur_r += 1
        ws.row_dimensions[cur_r].height = 20
        ws.merge_cells(start_row=cur_r, start_column=1, end_row=cur_r, end_column=9)
        ws.cell(cur_r, 1, f"Total {csec.get('title') or 'Custom'} ({csec.get('code', 'F')})")
        ws.cell(cur_r, 10, f"=SUM(J{c_start}:J{c_end})" if c_end >= c_start else 0.0)
        _style_range(ws, 1, cur_r, 10, cur_r, font=_FONT_BOLD, alignment=_ALIGN_R)
        ws.cell(cur_r, 10).number_format = "0.00"
        custom_total_refs.append(f"J{cur_r}")

    r_grand = cur_r + 1
    ws.row_dimensions[r_grand].height = 22
    ws.merge_cells(start_row=r_grand, start_column=1, end_row=r_grand, end_column=9)
    ws.cell(r_grand, 1, "TOTAL COST/PIECE RS.")
    grand_parts = [f"J{e_tot}", f"J{r_bush}"] + custom_total_refs
    ws.cell(r_grand, 10, "=" + "+".join(grand_parts))
    _style_range(ws, 1, r_grand, 10, r_grand, font=_FONT_BOLD, fill=_FILL_GREEN, border=_BORDER_OUTER_BOTTOM, alignment=_ALIGN_C)
    ws.cell(r_grand, 10).alignment = _ALIGN_R; ws.cell(r_grand, 10).number_format = "#,##0.00"

    sig_id = hdr.get("signature_asset_id")
    sig_path = get_branding_asset_path(sig_id) if sig_id else None
    if sig_path:
        r_sig = r_grand + 2
        ws.row_dimensions[r_sig].height = 42
        ws.merge_cells(start_row=r_sig, start_column=7, end_row=r_sig, end_column=8)
        ws.cell(r_sig, 7, "Authorized Signatory")
        ws.merge_cells(start_row=r_sig, start_column=9, end_row=r_sig, end_column=10)
        _style_range(ws, 7, r_sig, 10, r_sig, font=_FONT_HDR, alignment=_ALIGN_C)
        with PILImage.open(sig_path) as im:
            iw, ih = im.size
        scale = min(115.0 / max(1, iw), 46.0 / max(1, ih))
        xl_sig = XLImage(str(sig_path))
        xl_sig.width = max(24, int(iw * scale))
        xl_sig.height = max(14, int(ih * scale))
        ws.add_image(xl_sig, f"I{r_sig}")

    ws.page_setup.orientation = ws.ORIENTATION_PORTRAIT
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 1

    buf = BytesIO()
    wb.save(buf)
    raw_bytes = buf.getvalue()
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(raw_bytes)
    return raw_bytes
