"""Excel (OpenPyXL) & PDF (ReportLab) Exporters for EG-F-01 Feasibility Report."""
from __future__ import annotations

from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image as PILImage

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import BaseDocTemplate, Frame, Image as RLImage, PageTemplate, Paragraph, Spacer, Table, TableStyle

from app.modules.quotations.branding import get_branding_asset_path, get_default_branding_asset


_THIN = Side(style="thin", color="000000")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_ALIGN_C = Alignment(horizontal="center", vertical="center", wrap_text=True)
_ALIGN_L = Alignment(horizontal="left", vertical="center", wrap_text=True)

_FILL_TITLE = PatternFill("solid", fgColor="DBEAFE")
_FILL_GRP = PatternFill("solid", fgColor="E2E8F0")
_FILL_SUB = PatternFill("solid", fgColor="F1F5F9")
_FILL_OK = PatternFill("solid", fgColor="DCFCE7")
_FILL_BAD = PatternFill("solid", fgColor="FEE2E2")
_FILL_PEND = PatternFill("solid", fgColor="FEF3C7")


def _xl_image_fit(img_path, max_w: float, max_h: float) -> XLImage:
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    scale = min(max_w / max(1, iw), max_h / max(1, ih))
    xl_img = XLImage(str(img_path))
    xl_img.width = max(20, int(iw * scale))
    xl_img.height = max(12, int(ih * scale))
    return xl_img


def _resolve_logo(hdr: dict[str, Any]):
    lid = hdr.get("logo_asset_id")
    if lid == "none":
        return None
    p = get_branding_asset_path(lid) if lid else None
    if not p:
        d = get_default_branding_asset("logo")
        p = get_branding_asset_path(d["id"]) if d else None
    return p


def _style_box(ws, c1: int, r1: int, c2: int, r2: int, *, font=None, fill=None, align=_ALIGN_C):
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            cell = ws.cell(r, c)
            cell.border = _BORDER
            if font:
                cell.font = font
            if fill:
                cell.fill = fill
            if align:
                cell.alignment = align


def export_egf01_excel(report: dict[str, Any]) -> bytes:
    """Export EG-F-01 Manufacturing, Measurement & Material Feasibility Report as .xlsx."""
    wb = Workbook()
    ws = wb.active
    ws.title = "EG-F-01 Feasibility"
    ws.views.sheetView[0].showGridLines = True

    widths = {
        1: 11, 2: 11, 3: 18, 4: 18, 5: 10, 6: 10, 7: 15, 8: 12, 9: 12, 10: 15,
        11: 15, 12: 12, 13: 11, 14: 18, 15: 16, 16: 22, 17: 10, 18: 14, 19: 10, 20: 18, 21: 14, 22: 14,
    }
    for col, w in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = w

    hdr = report.get("header") or {}
    f_title = Font(name="Calibri", size=14, bold=True, color="0F172A")
    f_hdr = Font(name="Calibri", size=9, bold=True, color="0F172A")
    f_body = Font(name="Calibri", size=9, color="111827")
    f_bold = Font(name="Calibri", size=9, bold=True, color="111827")

    # Row 1: Title + Document No + Optional Logo
    ws.row_dimensions[1].height = 36
    logo_path = _resolve_logo(hdr)
    if logo_path:
        ws.merge_cells("A1:B1")
        ws.merge_cells("C1:T1")
        ws["C1"] = "Manufacturing ,Measurement & Material Feasibility Report"
        _style_box(ws, 1, 1, 2, 1, font=f_title, fill=_FILL_TITLE, align=_ALIGN_C)
        _style_box(ws, 3, 1, 20, 1, font=f_title, fill=_FILL_TITLE, align=_ALIGN_C)
        ws.add_image(_xl_image_fit(logo_path, 125.0, 40.0), "A1")
    else:
        ws.merge_cells("A1:T1")
        ws["A1"] = "Manufacturing ,Measurement & Material Feasibility Report"
        _style_box(ws, 1, 1, 20, 1, font=f_title, fill=_FILL_TITLE, align=_ALIGN_C)
    ws.merge_cells("U1:V1")
    ws["U1"] = f"Document No:{report.get('document_no', 'EG-F-01')}\nRev.No/Date: {report.get('doc_rev_date', '01/01-12-2022')}"
    _style_box(ws, 21, 1, 22, 1, font=f_hdr, fill=_FILL_TITLE, align=_ALIGN_L)

    # Row 2: Metadata bar
    ws.row_dimensions[2].height = 22
    ws.merge_cells("A2:B2"); ws["A2"] = "Supplier Name"
    ws.merge_cells("C2:E2"); ws["C2"] = f":{hdr.get('supplier_name', '')}"
    ws.merge_cells("F2:G2"); ws["F2"] = "Part Name"
    ws.merge_cells("H2:J2"); ws["H2"] = f":{hdr.get('part_name', '')}"
    ws.merge_cells("K2:L2"); ws["K2"] = "Part No"
    ws.merge_cells("M2:O2"); ws["M2"] = f":{hdr.get('part_no', '')}"
    ws.merge_cells("P2:Q2"); ws["P2"] = "Rev. No/Rev. Date"
    ws.merge_cells("R2:S2"); ws["R2"] = f":{hdr.get('rev_no_date', '')}"
    ws["T2"] = "MFR Date"
    ws.merge_cells("U2:V2"); ws["U2"] = f":{hdr.get('mfr_date', '')}"
    _style_box(ws, 1, 2, 22, 2, font=f_bold, fill=_FILL_SUB, align=_ALIGN_L)

    # Rows 3-5: Grouped Table Headers
    ws.row_dimensions[3].height = 22
    ws.row_dimensions[4].height = 34
    ws.row_dimensions[5].height = 18

    ws.merge_cells("A3:A5"); ws["A3"] = "Operation no."
    ws.merge_cells("B3:B5"); ws["B3"] = "Sl no./ Balloon Number"
    ws.merge_cells("C3:J3"); ws["C3"] = "Dimension"
    ws.merge_cells("K3:O3"); ws["K3"] = "Manufacturing"
    ws.merge_cells("P3:U3"); ws["P3"] = "Measurement"
    ws.merge_cells("V3:V5"); ws["V3"] = "CBF Engineering Remarks"

    for ref, txt in [
        ("C4:C5", "Characteristic"),
        ("D4:D5", "Specification (MM)"),
        ("E4:F4", "Tolerance (Tolerance mandatory. In case not available on print refer inspection standards)"),
        ("G4:G5", "Drawing Location/ Balloon No"),
        ("H4:H5", "Classification of Characteristics (K/ M/ CC) Key, Major, Critical"),
        ("I4:I5", "Customer / CBF touch points (Yes / No)"),
        ("J4:J5", "Capability of existing process in case of KMCC's (Pp,Ppk,Cp and Cpk)"),
        ("K4:K5", "Manufacturing Process Name"),
        ("L4:L5", "Machine Name"),
        ("M4:M5", "Feasible to achieve (Y / N)"),
        ("N4:N5", "Reason in case not feasible"),
        ("O4:O5", "CBF NPD Remarks (Only for not feasible Points)"),
        ("P4:P5", "Checking Aids Gauge / Instrument used"),
        ("Q4:Q5", "Least Count"),
        ("R4:R5", "Photo of gauge / instrument or Gauge/Instrument No."),
        ("S4:S5", "Feasible to measure (Y / N)"),
        ("T4:T5", "Reason in case not measurable"),
        ("U4:U5", "CBF Quality Remarks"),
    ]:
        if ":" in ref:
            ws.merge_cells(ref)
        ws[ref.split(":")[0]] = txt

    ws["E5"] = "Lower (-)"
    ws["F5"] = "Upper(+)"
    _style_box(ws, 1, 3, 22, 3, font=f_hdr, fill=_FILL_GRP, align=_ALIGN_C)
    _style_box(ws, 1, 4, 22, 5, font=f_hdr, fill=_FILL_SUB, align=_ALIGN_C)

    # Data rows
    rows = report.get("rows") or []
    r_idx = 6
    for row in rows:
        ws.row_dimensions[r_idx].height = 20
        vals = [
            row.get("op_no", ""),
            row.get("sl_no", ""),
            row.get("characteristic", ""),
            row.get("specification", ""),
            row.get("tol_lower", "-"),
            row.get("tol_upper", "-"),
            row.get("drawing_location", ""),
            row.get("classification", ""),
            row.get("cbf_touch_points", ""),
            row.get("capability", ""),
            row.get("mfg_process", ""),
            row.get("machine_name", ""),
            row.get("mfg_feasible") or "-",
            row.get("mfg_reason", ""),
            row.get("cbf_npd_remarks", ""),
            row.get("instrument", ""),
            row.get("least_count") or "-",
            row.get("gauge_photo_no", ""),
            row.get("meas_feasible") or "-",
            row.get("meas_reason", ""),
            row.get("cbf_quality_remarks", ""),
            row.get("cbf_eng_remarks", ""),
        ]
        for c_idx, v in enumerate(vals, start=1):
            cell = ws.cell(r_idx, c_idx, v)
            cell.font = f_body
            cell.border = _BORDER
            cell.alignment = _ALIGN_L if c_idx in (3, 4, 14, 15, 16, 20) else _ALIGN_C
        # Highlight Y/N/Pending feasibility cells
        mfg_v = str(row.get("mfg_feasible", "")).strip().upper()
        meas_v = str(row.get("meas_feasible", "")).strip().upper()
        ws.cell(r_idx, 13).fill = _FILL_OK if mfg_v in ("YES", "Y") else (_FILL_BAD if mfg_v in ("NO", "N") else _FILL_PEND)
        ws.cell(r_idx, 19).fill = _FILL_OK if meas_v in ("Y", "YES") else (_FILL_BAD if meas_v in ("N", "NO") else _FILL_PEND)
        r_idx += 1

    # Sign-off Footer
    r_idx += 1
    sign = report.get("signoff") or {}
    roles = [
        ("Prepared by vendor", sign.get("prepared_by_vendor") or {}, 1, 4),
        ("Approved by vendor", sign.get("approved_by_vendor") or {}, 5, 8),
        ("Reviewed by CBF NPD Engineer", sign.get("reviewed_cbf_npd") or {}, 9, 11),
        ("Reviewed by CBF SQA Engineer", sign.get("reviewed_cbf_sqa") or {}, 12, 15),
        ("Reviewed by CBF Quality", sign.get("reviewed_cbf_quality") or {}, 16, 18),
        ("Reviewed by CBF Engineering", sign.get("reviewed_cbf_engineering") or {}, 19, 22),
    ]
    ws.row_dimensions[r_idx].height = 20
    ws.row_dimensions[r_idx + 1].height = 18
    ws.row_dimensions[r_idx + 2].height = 36
    ws.row_dimensions[r_idx + 3].height = 18

    for title, info, c1, c2 in roles:
        ws.merge_cells(start_row=r_idx, start_column=c1, end_row=r_idx, end_column=c2)
        ws.cell(r_idx, c1, title)
        ws.merge_cells(start_row=r_idx + 1, start_column=c1, end_row=r_idx + 1, end_column=c2)
        ws.cell(r_idx + 1, c1, f"Name: {info.get('name', '')}")
        ws.merge_cells(start_row=r_idx + 2, start_column=c1, end_row=r_idx + 2, end_column=c2)
        sig_path = get_branding_asset_path(info.get("signature_id"))
        ws.cell(r_idx + 2, c1, "Signature:" if not sig_path else "")
        ws.merge_cells(start_row=r_idx + 3, start_column=c1, end_row=r_idx + 3, end_column=c2)
        ws.cell(r_idx + 3, c1, f"Reviewed Date: {info.get('date', '')}")
        _style_box(ws, c1, r_idx, c2, r_idx, font=f_hdr, fill=_FILL_GRP, align=_ALIGN_C)
        _style_box(ws, c1, r_idx + 1, c2, r_idx + 3, font=f_body, align=_ALIGN_L)
        if sig_path:
            anchor = f"{get_column_letter(c1)}{r_idx + 2}"
            ws.add_image(_xl_image_fit(sig_path, 110.0, 38.0), anchor)

    ws.freeze_panes = "E6"
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_A3
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _p(txt: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape(str(txt if txt is not None else "")).replace("\n", "<br/>"), style)


def export_egf01_pdf(report: dict[str, Any]) -> bytes:
    """Export EG-F-01 Feasibility Report as landscape A3 PDF."""
    buf = BytesIO()
    doc = BaseDocTemplate(
        buf,
        pagesize=landscape(A3),
        leftMargin=6 * mm,
        rightMargin=6 * mm,
        topMargin=6 * mm,
        bottomMargin=8 * mm,
        title="EG-F-01 Feasibility Report",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")
    doc.addPageTemplates([PageTemplate(id="egf01", frames=[frame])])

    base = getSampleStyleSheet()
    s_c = ParagraphStyle("EC", parent=base["Normal"], fontName="Helvetica", fontSize=6.2, leading=7.5, alignment=TA_CENTER)
    s_l = ParagraphStyle("EL", parent=s_c, alignment=TA_LEFT)
    s_hb = ParagraphStyle("EHB", parent=s_c, fontName="Helvetica-Bold", fontSize=6.3)
    s_title = ParagraphStyle("ET", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=11.5, leading=13, alignment=TA_CENTER)

    # Total width on A3 landscape = 420 - 12 = 408 mm across 22 columns
    col_w = [
        11*mm, 11*mm, 21*mm, 29*mm, 11*mm, 11*mm, 18*mm, 13*mm, 12*mm, 16*mm,
        18*mm, 15*mm, 12*mm, 20*mm, 17*mm, 26*mm, 11*mm, 15*mm, 11*mm, 22*mm, 16*mm, 17*mm,
    ]
    # Scale proportionally to exact frame width (408 mm)
    scale = (408.0 * mm) / sum(col_w)
    col_w = [w * scale for w in col_w]

    hdr = report.get("header") or {}
    rows_data: list[list[Any]] = []
    cmds: list[tuple[Any, ...]] = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]

    # Row 0: Title (+ optional Logo)
    logo_path = _resolve_logo(hdr)
    if logo_path:
        r0 = [RLImage(str(logo_path), width=20 * mm, height=9 * mm, kind="proportional"), "", _p("Manufacturing ,Measurement & Material Feasibility Report", s_title)] + [""] * 17 + [
            _p(f"Document No:{report.get('document_no', 'EG-F-01')}\nRev.No/Date: {report.get('doc_rev_date', '01/01-12-2022')}", s_hb), ""
        ]
        rows_data.append(r0)
        cmds += [
            ("SPAN", (0, 0), (1, 0)), ("SPAN", (2, 0), (19, 0)), ("SPAN", (20, 0), (21, 0)),
            ("BACKGROUND", (0, 0), (21, 0), colors.HexColor("#DBEAFE")),
        ]
    else:
        r0 = [_p("Manufacturing ,Measurement & Material Feasibility Report", s_title)] + [""] * 19 + [
            _p(f"Document No:{report.get('document_no', 'EG-F-01')}\nRev.No/Date: {report.get('doc_rev_date', '01/01-12-2022')}", s_hb), ""
        ]
        rows_data.append(r0)
        cmds += [
            ("SPAN", (0, 0), (19, 0)), ("SPAN", (20, 0), (21, 0)),
            ("BACKGROUND", (0, 0), (21, 0), colors.HexColor("#DBEAFE")),
        ]

    # Row 1: Meta
    r1 = [
        _p("Supplier", s_hb), "", _p(f":{hdr.get('supplier_name', '')}", s_l), "", "",
        _p("Part Name", s_hb), "", _p(f":{hdr.get('part_name', '')}", s_l), "", "",
        _p("Part No", s_hb), "", _p(f":{hdr.get('part_no', '')}", s_l), "", "",
        _p("Rev.No/Date", s_hb), "", _p(f":{hdr.get('rev_no_date', '')}", s_l), "",
        _p("MFR Date", s_hb), _p(f":{hdr.get('mfr_date', '')}", s_l), "",
    ]
    rows_data.append(r1)
    cmds += [
        ("SPAN", (0, 1), (1, 1)), ("SPAN", (2, 1), (4, 1)),
        ("SPAN", (5, 1), (6, 1)), ("SPAN", (7, 1), (9, 1)),
        ("SPAN", (10, 1), (11, 1)), ("SPAN", (12, 1), (14, 1)),
        ("SPAN", (15, 1), (16, 1)), ("SPAN", (17, 1), (18, 1)),
        ("SPAN", (20, 1), (21, 1)),
        ("BACKGROUND", (0, 1), (21, 1), colors.HexColor("#F1F5F9")),
    ]

    # Rows 2-4: Table headers
    rows_data.append([
        _p("Op no.", s_hb), _p("Sl / Bal", s_hb),
        _p("Dimension", s_hb), "", "", "", "", "", "", "",
        _p("Manufacturing", s_hb), "", "", "", "",
        _p("Measurement", s_hb), "", "", "", "", "",
        _p("CBF Eng Remarks", s_hb),
    ])
    rows_data.append([
        "", "", _p("Characteristic", s_hb), _p("Specification (MM)", s_hb),
        _p("Tolerance", s_hb), "", _p("Location / Bal", s_hb), _p("Class (K/M/CC)", s_hb),
        _p("Touch Pt", s_hb), _p("Cp/Cpk", s_hb),
        _p("Process", s_hb), _p("Machine", s_hb), _p("Feas (Y/N)", s_hb), _p("Reason", s_hb), _p("CBF NPD", s_hb),
        _p("Instrument", s_hb), _p("LC", s_hb), _p("Gauge No.", s_hb), _p("Meas (Y/N)", s_hb), _p("Reason", s_hb), _p("CBF Qual", s_hb), "",
    ])
    rows_data.append([
        "", "", "", "", _p("Lower (-)", s_hb), _p("Upper (+)", s_hb),
        "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "",
    ])
    cmds += [
        ("SPAN", (0, 2), (0, 4)), ("SPAN", (1, 2), (1, 4)), ("SPAN", (21, 2), (21, 4)),
        ("SPAN", (2, 2), (9, 2)), ("SPAN", (10, 2), (14, 2)), ("SPAN", (15, 2), (20, 2)),
        ("SPAN", (4, 3), (5, 3)),
        *[("SPAN", (c, 3), (c, 4)) for c in (2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)],
        ("BACKGROUND", (0, 2), (21, 2), colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (0, 3), (21, 4), colors.HexColor("#F1F5F9")),
    ]

    for row in report.get("rows") or []:
        r_idx = len(rows_data)
        rows_data.append([
            _p(row.get("op_no", ""), s_c),
            _p(row.get("sl_no", ""), s_c),
            _p(row.get("characteristic", ""), s_l),
            _p(row.get("specification", ""), s_l),
            _p(row.get("tol_lower", "-"), s_c),
            _p(row.get("tol_upper", "-"), s_c),
            _p(row.get("drawing_location", ""), s_c),
            _p(row.get("classification", ""), s_c),
            _p(row.get("cbf_touch_points", ""), s_c),
            _p(row.get("capability", ""), s_c),
            _p(row.get("mfg_process", ""), s_c),
            _p(row.get("machine_name", ""), s_c),
            _p(row.get("mfg_feasible") or "-", s_c),
            _p(row.get("mfg_reason", ""), s_l),
            _p(row.get("cbf_npd_remarks", ""), s_c),
            _p(row.get("instrument", ""), s_l),
            _p(row.get("least_count") or "-", s_c),
            _p(row.get("gauge_photo_no", ""), s_c),
            _p(row.get("meas_feasible") or "-", s_c),
            _p(row.get("meas_reason", ""), s_l),
            _p(row.get("cbf_quality_remarks", ""), s_c),
            _p(row.get("cbf_eng_remarks", ""), s_c),
        ])
        mfg_v = str(row.get("mfg_feasible", "")).strip().upper()
        meas_v = str(row.get("meas_feasible", "")).strip().upper()
        mfg_bg = "#DCFCE7" if mfg_v in ("YES", "Y") else ("#FEE2E2" if mfg_v in ("NO", "N") else "#FEF3C7")
        meas_bg = "#DCFCE7" if meas_v in ("Y", "YES") else ("#FEE2E2" if meas_v in ("N", "NO") else "#FEF3C7")
        cmds.append(("BACKGROUND", (12, r_idx), (12, r_idx), colors.HexColor(mfg_bg)))
        cmds.append(("BACKGROUND", (18, r_idx), (18, r_idx), colors.HexColor(meas_bg)))

    main_tbl = Table(rows_data, colWidths=col_w, repeatRows=5)
    main_tbl.setStyle(TableStyle(cmds))

    # Sign-off Footer Table
    sign = report.get("signoff") or {}
    s_roles = [
        ("Prepared by vendor", sign.get("prepared_by_vendor") or {}),
        ("Approved by vendor", sign.get("approved_by_vendor") or {}),
        ("Reviewed by CBF NPD Engineer", sign.get("reviewed_cbf_npd") or {}),
        ("Reviewed by CBF SQA Engineer", sign.get("reviewed_cbf_sqa") or {}),
        ("Reviewed by CBF Quality", sign.get("reviewed_cbf_quality") or {}),
        ("Reviewed by CBF Engineering", sign.get("reviewed_cbf_engineering") or {}),
    ]
    def _sig_cell(info: dict[str, Any]):
        sp = get_branding_asset_path(info.get("signature_id"))
        if sp:
            return RLImage(str(sp), width=32 * mm, height=11 * mm, kind="proportional")
        return _p("Signature:", s_l)

    sign_rows = [
        [_p(t, s_hb) for t, _ in s_roles],
        [_p(f"Name: {i.get('name', '')}", s_l) for _, i in s_roles],
        [_sig_cell(i) for _, i in s_roles],
        [_p(f"Reviewed Date: {i.get('date', '')}", s_l) for _, i in s_roles],
    ]
    sign_tbl = Table(sign_rows, colWidths=[68 * mm] * 6)
    sign_tbl.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, colors.black),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))

    doc.build([main_tbl, Spacer(1, 6), sign_tbl])
    return buf.getvalue()
