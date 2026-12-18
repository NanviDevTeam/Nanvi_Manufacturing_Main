"""Export traceable Metrology Measurement Calculation Reports to Excel (.xlsx), PDF (.pdf) & CSV (.csv)."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def export_metrology_csv(workspace: dict[str, Any]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Record ID", "Balloon #", "Feature", "Original Drawing Spec", "Standard Profile",
        "Method", "Instrument", "Calibration Status", "Unit", "Nominal", "LSL", "USL",
        "Raw Inputs", "Corrections", "Observed", "Corrected", "Deviation",
        "Expanded U", "Coverage k", "Decision Rule", "Limit Check", "Conformity Status",
        "NCR Status", "NCR Disposition", "Formula ID", "Formula Version",
        "Operator", "Lot #", "Temp (°C)", "Timestamp (UTC)",
    ])
    for r in workspace.get("records") or []:
        writer.writerow([
            r.get("id", ""),
            r.get("balloon_number", ""),
            r.get("feature_name", ""),
            r.get("original_spec", ""),
            r.get("standard_profile", ""),
            r.get("method", ""),
            r.get("instrument_code", ""),
            r.get("calibration_status", ""),
            r.get("unit", ""),
            r.get("nominal", ""),
            r.get("lsl", ""),
            r.get("usl", ""),
            json.dumps(r.get("raw_inputs") or {}),
            json.dumps(r.get("corrections") or {}),
            r.get("observed_value", ""),
            r.get("corrected_value", ""),
            r.get("deviation", ""),
            r.get("expanded_uncertainty", ""),
            r.get("coverage_factor", ""),
            r.get("decision_rule", ""),
            r.get("limit_check_status", ""),
            r.get("conformity_status", ""),
            r.get("ncr_status", ""),
            r.get("ncr_disposition", ""),
            r.get("formula_id", ""),
            r.get("formula_version", ""),
            r.get("operator", ""),
            r.get("lot_number", ""),
            r.get("temperature_c", ""),
            r.get("created_at", ""),
        ])
    return buf.getvalue().encode("utf-8-sig")


def export_metrology_excel(workspace: dict[str, Any]) -> bytes:
    wb = Workbook()
    proj = workspace.get("project") or {}
    summary = workspace.get("summary") or {}
    records = workspace.get("records") or []
    chars = workspace.get("characteristics") or []
    audits = workspace.get("audit_events") or []

    navy = PatternFill("solid", fgColor="0B3B49")
    teal = PatternFill("solid", fgColor="0E697E")
    soft = PatternFill("solid", fgColor="EBF5F8")
    ok_fill = PatternFill("solid", fgColor="DCFCE7")
    warn_fill = PatternFill("solid", fgColor="FEF9C3")
    fail_fill = PatternFill("solid", fgColor="FEE2E2")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    bold_font = Font(name="Calibri", size=10, bold=True)
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Sheet 1: Measurement Calculation Report
    ws = wb.active
    ws.title = "Measurement Calculations"
    ws.merge_cells("A1:R1")
    ws["A1"] = f"NANVI MANUFACTURING AI — METROLOGY MEASUREMENT CALCULATION REPORT | {proj.get('drawing_name', '')}"
    ws["A1"].font = title_font
    ws["A1"].fill = navy
    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 28

    meta_pairs = [
        ("Project ID", proj.get("id", ""), "Standard Profile", proj.get("standard_profile", "ISO_GPS"), "Engine Version", workspace.get("engine_version", "1.0.0")),
        ("Material", proj.get("material", "Unspecified"), "General Tolerance", proj.get("general_tolerance", "ISO 2768-m"), "Generated (UTC)", dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")),
        ("Evaluated / Total", f"{summary.get('evaluated_characteristics', 0)} / {summary.get('applicable_characteristics', 0)}", "PASS / REVIEW / FAIL", f"{summary.get('pass_count', 0)} / {summary.get('review_count', 0)} / {summary.get('fail_count', 0)}", "Open NCRs", summary.get("ncr_open_count", 0)),
    ]
    for r_idx, row_vals in enumerate(meta_pairs, start=2):
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=val)
            cell.border = border
            if c_idx in (1, 3, 5):
                cell.font = bold_font
                cell.fill = soft

    headers = [
        "Balloon #", "Feature", "Original Drawing Spec", "Method", "Instrument (Cal Status)",
        "Unit", "Nominal", "LSL", "USL", "Raw Reading / Inputs", "Corrections",
        "Corrected Value", "Deviation", "Expanded U (k)", "Decision Rule",
        "Limit Check", "Conformity Status", "NCR / Formula / Operator",
    ]
    hdr_row = 6
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=hdr_row, column=c_idx, value=h)
        cell.font = hdr_font
        cell.fill = teal
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border
    ws.row_dimensions[hdr_row].height = 24

    for idx, r in enumerate(records, start=hdr_row + 1):
        conf = r.get("conformity_status", "")
        row_vals = [
            r.get("balloon_number", ""),
            r.get("feature_name", ""),
            r.get("original_spec", ""),
            r.get("method", ""),
            f"{r.get('instrument_code', '')} ({r.get('calibration_status', '')})",
            r.get("unit", ""),
            r.get("nominal", ""),
            r.get("lsl", ""),
            r.get("usl", ""),
            json.dumps(r.get("raw_inputs") or {}),
            json.dumps(r.get("corrections") or {}),
            r.get("corrected_value", ""),
            r.get("deviation", ""),
            f"±{r.get('expanded_uncertainty', '0')} (k={r.get('coverage_factor', '2')})",
            r.get("decision_rule", ""),
            r.get("limit_check_status", ""),
            conf,
            f"NCR:{r.get('ncr_status', 'None')} | {r.get('formula_id', '')} v{r.get('formula_version', '1.0.0')} | {r.get('operator', '')}",
        ]
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws.cell(row=idx, column=c_idx, value=val)
            cell.border = border
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if c_idx == 17:
                cell.font = bold_font
                if conf == "PASS":
                    cell.fill = ok_fill
                elif conf == "FAIL":
                    cell.fill = fail_fill
                else:
                    cell.fill = warn_fill

    widths = [10, 22, 22, 16, 22, 7, 11, 11, 11, 26, 22, 14, 12, 16, 14, 15, 16, 28]
    for ci, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(ci)].width = w
    ws.freeze_panes = "A7"

    # Sheet 2: Drawing Characteristics Register
    ws2 = wb.create_sheet("Drawing Characteristics")
    c_hdrs = [
        "Balloon #", "Feature", "Category", "Original Spec (Immutable)", "Nominal",
        "Upper Dev", "Lower Dev", "LSL", "USL", "Tol Width", "10:1 Req. Res.",
        "Unit", "Tolerance Source", "Recommended Instrument", "Measurements Logged",
    ]
    for ci, h in enumerate(c_hdrs, start=1):
        c = ws2.cell(row=1, column=ci, value=h)
        c.font = hdr_font
        c.fill = teal
        c.border = border
    for ri, ch in enumerate(chars, start=2):
        vals = [
            ch.get("balloon_number", ""), ch.get("feature_name", ""), ch.get("category", ""),
            ch.get("original_value", ""), ch.get("nominal", ""), ch.get("upper_deviation", ""),
            ch.get("lower_deviation", ""), ch.get("lsl", ""), ch.get("usl", ""),
            ch.get("tolerance_width", ""), ch.get("required_gauge_resolution_10to1", ""),
            ch.get("unit", ""), ch.get("tolerance_source", ""), ch.get("measurement_system", ""),
            ch.get("measurement_count", 0),
        ]
        for ci, v in enumerate(vals, start=1):
            cell = ws2.cell(row=ri, column=ci, value=v)
            cell.border = border
    for ci in range(1, len(c_hdrs) + 1):
        ws2.column_dimensions[get_column_letter(ci)].width = 18

    # Sheet 3: Audit Trail
    ws3 = wb.create_sheet("Audit Trail")
    a_hdrs = ["Event ID", "Timestamp (UTC)", "Actor", "Action", "Record ID", "Reason"]
    for ci, h in enumerate(a_hdrs, start=1):
        c = ws3.cell(row=1, column=ci, value=h)
        c.font = hdr_font
        c.fill = navy
        c.border = border
    for ri, ev in enumerate(audits, start=2):
        vals = [ev.get("id", ""), ev.get("created_at", ""), ev.get("actor", ""), ev.get("action", ""), ev.get("record_id", ""), ev.get("reason", "")]
        for ci, v in enumerate(vals, start=1):
            cell = ws3.cell(row=ri, column=ci, value=v)
            cell.border = border
    for ci, w in enumerate([18, 24, 18, 24, 18, 48], start=1):
        ws3.column_dimensions[get_column_letter(ci)].width = w

    # Sheet 4: Auto-Detected Halved / Center-Distance Tolerance Audit
    halved_findings = (workspace.get("halved_analysis") or {}).get("findings") or []
    ws4 = wb.create_sheet("Halved & Center Audit")
    h_hdrs = [
        "Detection Type", "Full Balloon", "Full Feature", "Full Drawing Spec", "Full Limits",
        "Paired Half Spec (if any)", "Naive N/2", "Exact Half Centered",
        "Safe Shop-Floor Half Target", "Safe Doubled Range", "Engineering Assessment",
    ]
    for ci, h in enumerate(h_hdrs, start=1):
        c = ws4.cell(row=1, column=ci, value=h)
        c.font = hdr_font
        c.fill = teal
        c.border = border
    for ri, f in enumerate(halved_findings, start=2):
        vals = [
            f.get("detection_label", ""),
            f.get("full_balloon", ""),
            f.get("full_feature", ""),
            f.get("full_original_spec", ""),
            f.get("full_limits", ""),
            f"{f.get('paired_half_balloon') and 'B' + str(f.get('paired_half_balloon')) + ': ' or ''}{f.get('paired_half_spec') or '—'}",
            f.get("naive_half_nominal", ""),
            f.get("exact_half_centered", ""),
            f.get("safe_shop_target", ""),
            f.get("safe_doubled_range", ""),
            f.get("violation_summary", ""),
        ]
        for ci, v in enumerate(vals, start=1):
            cell = ws4.cell(row=ri, column=ci, value=v)
            cell.border = border
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            if ci == 1:
                cell.font = bold_font
                if f.get("severity") == "bad":
                    cell.fill = fail_fill
                elif f.get("severity") == "warn":
                    cell.fill = warn_fill
                elif f.get("severity") == "ok":
                    cell.fill = ok_fill
    for ci, w in enumerate([24, 12, 22, 20, 18, 22, 12, 20, 22, 20, 48], start=1):
        ws4.column_dimensions[get_column_letter(ci)].width = w

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def export_metrology_pdf(workspace: dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=12 * mm,
        rightMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("NanviTitle", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#0B3B49"), spaceAfter=4)
    sub_style = ParagraphStyle("NanviSub", parent=styles["Normal"], fontSize=8.5, textColor=colors.HexColor("#475569"), spaceAfter=8)
    cell_style = ParagraphStyle("NanviCell", parent=styles["Normal"], fontSize=7.2, leading=9.2)
    hdr_style = ParagraphStyle("NanviHdr", parent=styles["Normal"], fontSize=7.5, leading=9.5, textColor=colors.white, fontName="Helvetica-Bold")

    proj = workspace.get("project") or {}
    summary = workspace.get("summary") or {}
    records = workspace.get("records") or []

    story: list[Any] = [
        Paragraph(f"NANVI MANUFACTURING AI — MEASUREMENT CALCULATION & CONFORMITY REPORT", title_style),
        Paragraph(
            f"<b>Drawing:</b> {proj.get('drawing_name', 'N/A')} &nbsp;|&nbsp; "
            f"<b>Standard:</b> {proj.get('standard_profile', 'ISO_GPS')} &nbsp;|&nbsp; "
            f"<b>Material:</b> {proj.get('material', 'Unspecified')} &nbsp;|&nbsp; "
            f"<b>Ref Temp:</b> {proj.get('reference_temperature_c', '20.0')} °C &nbsp;|&nbsp; "
            f"<b>Engine:</b> v{workspace.get('engine_version', '1.0.0')} &nbsp;|&nbsp; "
            f"<b>Generated:</b> {dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
            sub_style,
        ),
    ]

    kpi_table = Table(
        [[
            f"Characteristics: {summary.get('evaluated_characteristics', 0)}/{summary.get('applicable_characteristics', 0)}",
            f"Records: {summary.get('total_records', 0)}",
            f"PASS: {summary.get('pass_count', 0)}",
            f"REVIEW: {summary.get('review_count', 0)}",
            f"FAIL: {summary.get('fail_count', 0)}",
            f"Open NCRs: {summary.get('ncr_open_count', 0)}",
        ]],
        colWidths=[46 * mm, 36 * mm, 36 * mm, 42 * mm, 36 * mm, 42 * mm],
    )
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 5 * mm))

    headers = [
        Paragraph(h, hdr_style)
        for h in [
            "B#", "Feature / Original Spec", "Method & Instrument", "Limits (LSL / USL)",
            "Corrected & Dev", "Uncertainty (U, k)", "Rule & Limit Check", "Conformity", "Traceability & NCR",
        ]
    ]
    rows: list[list[Any]] = [headers]
    for r in records:
        rows.append([
            Paragraph(str(r.get("balloon_number") or "-"), cell_style),
            Paragraph(f"<b>{r.get('feature_name', '')}</b><br/>{r.get('original_spec', '')}", cell_style),
            Paragraph(f"{r.get('method', '')}<br/>{r.get('instrument_code', '')} ({r.get('calibration_status', '')})", cell_style),
            Paragraph(f"Nom: {r.get('nominal', '-')} {r.get('unit', '')}<br/>{r.get('lsl', '-')} .. {r.get('usl', '-')}", cell_style),
            Paragraph(f"<b>{r.get('corrected_value', '-')}</b> {r.get('unit', '')}<br/>Dev: {r.get('deviation', '-')}", cell_style),
            Paragraph(f"±{r.get('expanded_uncertainty', '0')}<br/>k={r.get('coverage_factor', '2')}", cell_style),
            Paragraph(f"{r.get('decision_rule', '')}<br/>{r.get('limit_check_status', '')}", cell_style),
            Paragraph(f"<b>{r.get('conformity_status', '')}</b>", cell_style),
            Paragraph(f"{r.get('formula_id', '')} v{r.get('formula_version', '')}<br/>Op: {r.get('operator', '')} | NCR: {r.get('ncr_status', 'None')}", cell_style),
        ])

    if len(rows) == 1:
        rows.append([Paragraph("No measurement calculation records saved yet for this drawing.", cell_style)] + [""] * 8)

    col_w = [12 * mm, 44 * mm, 34 * mm, 32 * mm, 28 * mm, 22 * mm, 30 * mm, 24 * mm, 46 * mm]
    tbl = Table(rows, colWidths=col_w, repeatRows=1)
    tstyle = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3B49")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    for ri, r in enumerate(records, start=1):
        st = r.get("conformity_status", "")
        bg = colors.HexColor("#DCFCE7") if st == "PASS" else (colors.HexColor("#FEE2E2") if st == "FAIL" else colors.HexColor("#FEF9C3"))
        tstyle.append(("BACKGROUND", (7, ri), (7, ri), bg))
    tbl.setStyle(TableStyle(tstyle))
    story.append(tbl)
    story.append(Spacer(1, 5 * mm))
    story.append(
        Paragraph(
            "<i>Governance Note: Raw readings, calibration corrections, derived results, uncertainty budgets, and conformity decision rules are retained separately per ISO 10012 / ISO 14253-1 / JCGM 100 (GUM) guidelines.</i>",
            sub_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
