"""ReportLab PDF Exporter for Format 01 (GUIC Cost Work Sheet)."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, Frame, Image as RLImage, PageTemplate, Paragraph, Spacer, Table, TableStyle

from ..branding import get_branding_asset_path, get_default_branding_asset


def _fmt(val: Any, decimals: int = 2) -> str:
    if val is None or val == "-":
        return "-"
    try:
        return f"{float(val):,.{decimals}f}"
    except Exception:
        return str(val)


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(text if text is not None else "")).replace("\n", "<br/>"), style)


def export_format_01_pdf(calc_result: dict[str, Any], output_path: str | Path | None = None) -> bytes:
    """Render Format 01 GUIC Cost Work Sheet PDF preserving original layout and terminology."""
    buf = BytesIO()
    doc = BaseDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=8 * mm,
        rightMargin=8 * mm,
        topMargin=8 * mm,
        bottomMargin=10 * mm,
        title="GUIC - Machining Part Quotation",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="guic", frames=[frame])])

    base = getSampleStyleSheet()
    s_l = ParagraphStyle("GL", parent=base["Normal"], fontName="Helvetica", fontSize=7.2, leading=9.0, alignment=TA_LEFT)
    s_lb = ParagraphStyle("GLB", parent=s_l, fontName="Helvetica-Bold")
    s_c = ParagraphStyle("GC", parent=s_l, alignment=TA_CENTER)
    s_cb = ParagraphStyle("GCB", parent=s_c, fontName="Helvetica-Bold")
    s_r = ParagraphStyle("GR", parent=s_l, alignment=TA_RIGHT)
    s_rb = ParagraphStyle("GRB", parent=s_r, fontName="Helvetica-Bold")
    s_red = ParagraphStyle("GRED", parent=s_l, textColor=colors.HexColor("#B91C1C"))
    s_red_r = ParagraphStyle("GREDR", parent=s_r, textColor=colors.HexColor("#B91C1C"))
    s_brand = ParagraphStyle("GBRAND", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=16, leading=18, textColor=colors.HexColor("#C81E1E"))
    s_title = ParagraphStyle("GTITLE", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11, leading=14, alignment=TA_CENTER)
    s_sec = ParagraphStyle("GSEC", parent=s_lb, fontSize=8, leading=10)

    # Total usable width on A4 (210 - 16 = 194 mm) split across 10 columns
    col_w = [23 * mm, 19 * mm, 15 * mm, 24 * mm, 16 * mm, 18 * mm, 20 * mm, 18 * mm, 19 * mm, 22 * mm]

    hdr = calc_result.get("header") or {}
    mat = calc_result.get("material") or {}
    proc = calc_result.get("process") or {}
    tr = calc_result.get("transportation") or {}
    pk = calc_result.get("packing") or {}
    oth = calc_result.get("other") or {}
    summ = calc_result.get("summary") or {}

    rows: list[list[Any]] = []
    cmds: list[tuple[Any, ...]] = [
        ("GRID", (0, 0), (-1, -1), 0.45, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]

    def add_row(cells: list[Any]) -> int:
        rows.append(cells)
        return len(rows) - 1

    # Row 0: Brand + Title
    logo_id = hdr.get("logo_asset_id")
    logo_path = get_branding_asset_path(logo_id) if logo_id else None
    if not logo_path and logo_id != "none":
        def_logo = get_default_branding_asset("logo")
        logo_path = get_branding_asset_path(def_logo["id"]) if def_logo else None
    if logo_path:
        brand_cell: Any = RLImage(str(logo_path), width=34 * mm, height=11 * mm, kind="proportional")
    else:
        brand_txt = (hdr.get("supplier_name") or "NSK").split()[0][:12]
        brand_cell = _p(brand_txt, s_brand)
    r0 = add_row([brand_cell, "", _p("GUIC - MACHINING PART QUOTATION", s_title), "", "", "", "", "", "", ""])
    cmds += [("SPAN", (0, r0), (1, r0)), ("SPAN", (2, r0), (9, r0))]

    # Rows 1-2: Header metadata
    r1 = add_row([
        _p("Part name", s_l), "", _p(hdr.get("part_name", ""), s_l), "",
        _p("SOP", s_l), _p(hdr.get("sop", "IMMEDIATE"), s_c),
        _p("Supplier Name", s_l), "", _p(hdr.get("supplier_name", ""), s_c), "",
    ])
    cmds += [("SPAN", (0, r1), (1, r1)), ("SPAN", (2, r1), (3, r1)), ("SPAN", (6, r1), (7, r1)), ("SPAN", (8, r1), (9, r1))]

    r2 = add_row([
        _p("Part number", s_l), "", _p(hdr.get("part_number", ""), s_l), "",
        _p("Volume/ANNUM", s_l), _p(f"{int(float(hdr.get('volume_annum') or 0)):,}", s_c),
        _p("Quotation date", s_l), "", _p(hdr.get("quotation_date", ""), s_c), "",
    ])
    cmds += [("SPAN", (0, r2), (1, r2)), ("SPAN", (2, r2), (3, r2)), ("SPAN", (6, r2), (7, r2)), ("SPAN", (8, r2), (9, r2))]

    # Section A
    ra = add_row([_p("A.MATERIAL COST", s_sec)] + [""] * 9)
    cmds += [("SPAN", (0, ra), (9, ra)), ("BACKGROUND", (0, ra), (9, ra), colors.HexColor("#E2E8F0"))]

    rah = add_row([
        _p("Contents", s_cb), "", _p("Price", s_cb),
        _p("Contents", s_cb), "", _p("Price", s_cb),
        _p("Contents", s_cb), "", "", _p("Price", s_cb),
    ])
    cmds += [("SPAN", (0, rah), (1, rah)), ("SPAN", (3, rah), (4, rah)), ("SPAN", (6, rah), (8, rah)), ("BACKGROUND", (0, rah), (9, rah), colors.HexColor("#F1F5F9"))]

    a_rows = [
        [_p("RM spec / Grade", s_l), "", _p(mat.get("rm_spec_grade", ""), s_c), _p("Input weight (in kgs)", s_l), "", _p(_fmt(mat.get("input_weight_kg")), s_r), _p("Finish Weight (in kgs)", s_l), "", "", _p(_fmt(mat.get("finish_weight_kg")), s_r)],
        [_p("Landed price/kg", s_l), "", _p(_fmt(mat.get("landed_price_per_kg")), s_rb), _p("Input RM cost/pc", s_l), "", _p(_fmt(mat.get("input_rm_cost_pc")), s_r), _p("Scrap weight/pc (in kgs)", s_l), "", "", _p(_fmt(mat.get("scrap_weight_pc_kg")), s_r)],
        [_p("Scrap rate/kg", s_red), "", _p(_fmt(mat.get("scrap_rate_per_kg")), s_red_r), "", "", "", _p("Scrap ratio (in %)", s_l), "", "", _p(f"{int(round(float(mat.get('scrap_ratio_pct') or 0)))}%", s_r)],
        [_p("Input dia (in mm)", s_l), "", _p(_fmt(mat.get("input_dia_mm")), s_r), "", "", "", _p("Scrap cost/pc", s_l), "", "", _p(_fmt(mat.get("scrap_cost_pc")), s_red_r)],
        [_p("Input Length (in mm)", s_l), "", _p(_fmt(mat.get("input_length_mm")), s_r), "", "", "", _p("Total Material cost/pc (A)\nIncluding Forging, S/B & P/Mcg", s_lb), "", "", _p(_fmt(mat.get("total_material_cost_pc")), s_rb)],
    ]
    for row_cells in a_rows:
        rr = add_row(row_cells)
        cmds += [("SPAN", (0, rr), (1, rr)), ("SPAN", (3, rr), (4, rr)), ("SPAN", (6, rr), (8, rr))]

    # Section B
    rb = add_row([_p("B. PROCESS COST", s_sec)] + [""] * 9)
    cmds += [("SPAN", (0, rb), (9, rb)), ("BACKGROUND", (0, rb), (9, rb), colors.HexColor("#E2E8F0"))]

    rbh = add_row([
        _p("Operation", s_cb), _p("Machine", s_cb), _p("MHR", s_cb),
        _p("Process description", s_cb), "", "",
        _p("Nett C/T\n(in secs)", s_cb), _p("ET ratio\n(in %)", s_cb), _p("Gross C/T\n(in secs)", s_cb), _p("Cost/pc\n(in Rs)", s_cb),
    ])
    cmds += [("SPAN", (3, rbh), (5, rbh)), ("BACKGROUND", (0, rbh), (9, rbh), colors.HexColor("#F1F5F9"))]

    for op in proc.get("operations") or []:
        is_timed = op.get("mode") == "timed"
        rr = add_row([
            _p(op.get("operation", ""), s_l),
            _p(op.get("machine", ""), s_l),
            _p(_fmt(op.get("mhr")) if op.get("mhr") is not None else "-", s_r if op.get("mhr") is not None else s_c),
            _p(op.get("process_description", ""), s_l), "", "",
            _p(_fmt(op.get("nett_ct_secs")) if is_timed else "-", s_r if is_timed else s_c),
            _p(f"{int(round(float(op.get('et_ratio_pct') or 0)))}%" if is_timed else "-", s_r if is_timed else s_c),
            _p(f"{int(round(float(op.get('gross_ct_secs') or 0)))}" if is_timed else "-", s_r if is_timed else s_c),
            _p(_fmt(op.get("cost_pc")), s_r),
        ])
        cmds.append(("SPAN", (3, rr), (5, rr)))

    rbt = add_row(["", "", "", "", "", "", _p("Total Process cost/pc", s_rb), "", "", _p(_fmt(proc.get("total_process_cost_pc")), s_rb)])
    cmds += [("SPAN", (0, rbt), (5, rbt)), ("SPAN", (6, rbt), (8, rbt))]

    # Section C
    rc = add_row([_p("C. TRANSPORTATION COST (INTERNAL)", s_sec)] + [""] * 9)
    cmds += [("SPAN", (0, rc), (9, rc)), ("BACKGROUND", (0, rc), (9, rc), colors.HexColor("#E2E8F0"))]

    rch = add_row([
        _p("Contents", s_cb), "", _p("Price", s_cb),
        _p("Contents", s_cb), "", _p("Price", s_cb),
        _p("Contents", s_cb), "", "", _p("Price", s_cb),
    ])
    cmds += [("SPAN", (0, rch), (1, rch)), ("SPAN", (3, rch), (4, rch)), ("SPAN", (6, rch), (8, rch)), ("BACKGROUND", (0, rch), (9, rch), colors.HexColor("#F1F5F9"))]

    c_rows = [
        [_p("No. of pcs", s_l), "", _p(f"{int(round(float(tr.get('no_of_pcs') or 0)))}", s_r), _p("Exp/trip", s_l), "", _p(_fmt(tr.get("exp_per_trip")), s_r), _p("Toll fee", s_l), "", "", _p(_fmt(tr.get("toll_fee")), s_r)],
        [_p("Distance", s_l), "", _p(_fmt(tr.get("distance_km")), s_r), _p("Driver wages", s_l), "", _p(_fmt(tr.get("driver_wages")), s_r), _p("Total cost / trip", s_l), "", "", _p(_fmt(tr.get("total_cost_per_trip")), s_r)],
        [_p("Milage", s_l), "", _p(_fmt(tr.get("mileage_km_per_ltr")), s_r), _p("Depreciation Cost", s_l), "", _p(_fmt(tr.get("depreciation_cost")), s_r), _p("Profit on total trip @", s_l), "", _p(f"{int(round(float(tr.get('profit_on_trip_pct') or 0)))}%", s_r), _p(_fmt(tr.get("profit_on_total_trip"), 1), s_r)],
        [_p("Fuel cost/ltr", s_l), "", _p(_fmt(tr.get("fuel_cost_per_ltr")), s_r), _p("Maintanence cost", s_l), "", _p(_fmt(tr.get("maintenance_cost")), s_r), _p("Forwarding cost (C )", s_lb), "", "", _p(_fmt(tr.get("forwarding_cost_c")), s_rb)],
    ]
    for idx_c, row_cells in enumerate(c_rows):
        rr = add_row(row_cells)
        cmds += [("SPAN", (0, rr), (1, rr)), ("SPAN", (3, rr), (4, rr))]
        if idx_c == 2:
            cmds.append(("SPAN", (6, rr), (7, rr)))
        else:
            cmds.append(("SPAN", (6, rr), (8, rr)))

    # Section D
    rd = add_row([_p("D. PACKING COST (returnable bins used)", s_sec)] + [""] * 9)
    cmds += [("SPAN", (0, rd), (9, rd)), ("BACKGROUND", (0, rd), (9, rd), colors.HexColor("#E2E8F0"))]

    rdh = add_row([
        _p("Contents", s_cb), _p("L", s_cb), _p("W", s_cb), _p("H", s_cb), _p("No. of pcs", s_cb),
        _p("Reqd packing items", s_cb), "", _p("Price/pc", s_cb), _p("Qty", s_cb), _p("Total cost", s_cb),
    ])
    cmds += [("SPAN", (5, rdh), (6, rdh)), ("BACKGROUND", (0, rdh), (9, rdh), colors.HexColor("#F1F5F9"))]

    pk_items = pk.get("packing_items") or []
    pk_total_rows = max(4, len(pk_items) + 1)
    for i in range(pk_total_rows):
        left_cells: list[Any] = ["", "", "", "", ""]
        if i == 0:
            left_cells = [_p("Plastic bin", s_l), _p(int(float(pk.get("bin_l_mm") or 0)), s_c), _p(int(float(pk.get("bin_w_mm") or 0)), s_c), _p(int(float(pk.get("bin_h_mm") or 0)), s_c), _p(_fmt(pk.get("bin_no_of_pcs")), s_c)]
        elif i == 1:
            left_cells = [_p("Part size", s_l), _p(_fmt(pk.get("part_l_mm")), s_c), _p(_fmt(pk.get("part_w_mm")), s_c), _p(_fmt(pk.get("part_h_mm")), s_c), _p(pk.get("part_no_of_pcs", 0), s_c)]
        elif i == 2:
            left_cells = [_p("Price/bin", s_cb), _p("Bins reqd", s_cb), _p("Ass.Bin life", s_cb), _p("Annual vol", s_cb), _p("Bin cost/pc", s_cb)]
        elif i == 3:
            left_cells = [
                _p(int(float(pk.get("price_per_bin") or 0)), s_c),
                _p(int(float(pk.get("bins_reqd") or 0)), s_c),
                _p(f"{int(float(pk.get('assumed_bin_life_years') or 1))} year", s_c),
                _p(int(float(pk.get("annual_vol") or 0)), s_c),
                _p(_fmt(pk.get("bin_cost_pc")), s_c),
            ]

        if i < len(pk_items):
            it = pk_items[i]
            right_cells = [_p(it.get("item_name", ""), s_l), "", _p(_fmt(it.get("price_pc")), s_r), _p(it.get("qty", 1), s_r), _p(_fmt(it.get("total_cost")), s_r)]
            rr = add_row(left_cells + right_cells)
            cmds.append(("SPAN", (5, rr), (6, rr)))
        elif i == pk_total_rows - 1:
            right_cells = [_p("Total packing cost (D)", s_cb), "", "", "", _p(_fmt(pk.get("total_packing_cost_d")), s_rb)]
            rr = add_row(left_cells + right_cells)
            cmds.append(("SPAN", (5, rr), (8, rr)))
        else:
            rr = add_row(left_cells + ["", "", "", "", ""])
            cmds.append(("SPAN", (5, rr), (6, rr)))

    # Section E & Summary side-by-side
    re = add_row([_p("E. OTHER COST", s_sec), "", "", "", "", _p("TOTAL PART COST BREAK DOWN/PC", s_sec), "", "", "", ""])
    cmds += [("SPAN", (0, re), (4, re)), ("SPAN", (5, re), (9, re)), ("BACKGROUND", (0, re), (9, re), colors.HexColor("#E2E8F0"))]

    reh = add_row([
        _p("Contents", s_cb), "", "", _p("Percentage", s_cb), _p("Cost/pc", s_cb),
        _p("DETAILS", s_cb), "", "", "", _p("COST/PC", s_cb),
    ])
    cmds += [("SPAN", (0, reh), (2, reh)), ("SPAN", (5, reh), (8, reh)), ("BACKGROUND", (0, reh), (9, reh), colors.HexColor("#F1F5F9"))]

    e_pairs = [
        ("ICC on RM cost", f"{oth.get('icc_pct', 2.5):.1f}%", _fmt(oth.get("icc_cost_pc")), "A. Total material cost/pc (in Rs)", _fmt(summ.get("a_material_cost_pc")), False),
        ("Admin cost on RM+process cost", f"{oth.get('admin_pct', 2.5):.1f}%", _fmt(oth.get("admin_cost_pc")), "B. Total Process cost/pc (in Rs)", _fmt(summ.get("b_process_cost_pc")), False),
        ("OH cost on process cost", f"{oth.get('oh_pct', 5.0):.1f}%", _fmt(oth.get("oh_cost_pc")), "C. Internal Transportation cost/pc (in Rs)", _fmt(summ.get("c_transport_cost_pc")), False),
        ("Rejection on RM+Process cost", f"{oth.get('rejection_pct', 2.0):.1f}%", _fmt(oth.get("rejection_cost_pc")), "D. Total packing cost/pc (in Rs)", _fmt(summ.get("d_packing_cost_pc")), False),
        ("Profit on RM +Process cost", f"{oth.get('profit_pct', 10.0):.1f}%", _fmt(oth.get("profit_cost_pc")), "E. Other cost/pc (incl. profit) (in Rs)", _fmt(summ.get("e_other_cost_pc")), True),
        ("Total other cost (E )", "", _fmt(oth.get("total_other_cost_e")), "TOTAL PURCHASING PRICE/PC", _fmt(summ.get("total_purchasing_price_pc")), True),
    ]
    for idx_e, (elabel, epct, eval_s, slabel, sval_s, is_bold) in enumerate(e_pairs):
        st_l = s_lb if is_bold else s_l
        st_r = s_rb if is_bold else s_r
        rr = add_row([
            _p(elabel, st_l), "", "", _p(epct, st_r), _p(eval_s, st_r),
            _p(slabel, s_lb if idx_e == 5 else s_l), "", "", "", _p(sval_s, s_rb if idx_e == 5 else s_r),
        ])
        cmds += [("SPAN", (0, rr), (2, rr)), ("SPAN", (5, rr), (8, rr))]

    # Bought-out, Custom Sections & Total Cost/Piece
    r_bush = add_row([_p(summ.get("taper_lock_bush_label") or "TAPER LOCK BUSH", s_c), "", "", "", "", "", "", "", "", _p(_fmt(summ.get("taper_lock_bush_cost")), s_r)])
    cmds += [("SPAN", (0, r_bush), (8, r_bush)), ("BACKGROUND", (0, r_bush), (9, r_bush), colors.HexColor("#DCFCE7"))]

    for csec in calc_result.get("custom_sections") or []:
        rcs = add_row([_p(f"{csec.get('code', 'F')}. {str(csec.get('title') or 'ADDITIONAL SECTION').upper()}", s_sec)] + [""] * 9)
        cmds += [("SPAN", (0, rcs), (9, rcs)), ("BACKGROUND", (0, rcs), (9, rcs), colors.HexColor("#E2E8F0"))]

        rcsh = add_row([
            _p("Description", s_cb), "", "", "", "",
            _p("Basis", s_cb), "", _p("Qty / Batch", s_cb), _p("Rate / %", s_cb), _p("Cost/pc\n(in Rs)", s_cb),
        ])
        cmds += [("SPAN", (0, rcsh), (4, rcsh)), ("SPAN", (5, rcsh), (6, rcsh)), ("BACKGROUND", (0, rcsh), (9, rcsh), colors.HexColor("#F1F5F9"))]

        for it in csec.get("items") or []:
            ctype = it.get("calc_type") or "fixed_pc"
            desc_txt = it.get("description") or ""
            if it.get("notes"):
                desc_txt = f"{desc_txt} ({it['notes']})" if desc_txt else it["notes"]
            qty_txt = _fmt(it.get("qty")) if ctype in ("rate_qty", "lump_sum") else "-"
            rate_txt = f"{float(it.get('rate') or 0):.1f}%" if ctype in ("pct_rm", "pct_proc", "pct_rm_proc") else _fmt(it.get("rate"))
            rr = add_row([
                _p(desc_txt, s_l), "", "", "", "",
                _p(it.get("basis_label") or "Fixed / pc", s_c), "",
                _p(qty_txt, s_r if ctype in ("rate_qty", "lump_sum") else s_c),
                _p(rate_txt, s_r),
                _p(_fmt(it.get("cost_pc")), s_r),
            ])
            cmds += [("SPAN", (0, rr), (4, rr)), ("SPAN", (5, rr), (6, rr))]

        rcst = add_row([
            _p(f"Total {csec.get('title') or 'Custom'} ({csec.get('code', 'F')})", s_rb),
            "", "", "", "", "", "", "", "", _p(_fmt(csec.get("total_cost_pc")), s_rb),
        ])
        cmds += [("SPAN", (0, rcst), (8, rcst))]

    r_tot = add_row([_p("TOTAL COST/PIECE RS.", s_cb), "", "", "", "", "", "", "", "", _p(_fmt(summ.get("total_cost_per_piece_rs")), s_rb)])
    cmds += [("SPAN", (0, r_tot), (8, r_tot)), ("BACKGROUND", (0, r_tot), (9, r_tot), colors.HexColor("#86EFAC"))]

    tbl = Table(rows, colWidths=col_w, repeatRows=0)
    tbl.setStyle(TableStyle(cmds))
    story: list[Any] = [tbl]
    sig_id = hdr.get("signature_asset_id")
    sig_path = get_branding_asset_path(sig_id) if sig_id else None
    if sig_path:
        sig_tbl = Table(
            [[_p("Authorized Signatory", s_lb), RLImage(str(sig_path), width=32 * mm, height=12 * mm, kind="proportional")]],
            colWidths=[38 * mm, 40 * mm],
        )
        sig_tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.45, colors.black), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        story.extend([Spacer(1, 6), sig_tbl])
    doc.build(story)

    pdf_bytes = buf.getvalue()
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(pdf_bytes)
    return pdf_bytes
