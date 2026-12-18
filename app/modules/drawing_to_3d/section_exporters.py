"""Dedicated per-tab and per-sub-tab Excel (.xlsx) & PDF (.pdf) exporters across all workspace modules."""
from __future__ import annotations

import datetime as dt
from io import BytesIO
import json
from typing import Any
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from app.db import DrawingProject, MetrologyInstrument, MetrologyRecord
from app.modules.drawing_to_3d import feasibility_service
from app.modules.metrology import service as metrology_service


_THIN = Side(style="thin", color="CBD5E1")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_ALIGN_L = Alignment(horizontal="left", vertical="center", wrap_text=True)
_ALIGN_C = Alignment(horizontal="center", vertical="center", wrap_text=True)

_FILL_BRAND = PatternFill("solid", fgColor="0C6980")
_FILL_SUB = PatternFill("solid", fgColor="E2E8F0")
_FILL_HDR = PatternFill("solid", fgColor="F1F5F9")
_FILL_ZEBRA = PatternFill("solid", fgColor="F8FAFC")
_FILL_OK = PatternFill("solid", fgColor="DCFCE7")
_FILL_BAD = PatternFill("solid", fgColor="FEE2E2")
_FILL_WARN = PatternFill("solid", fgColor="FEF3C7")


def _status_fill_hex(val: Any) -> str | None:
    s = str(val or "").strip().upper()
    if s in ("YES", "Y", "PASS", "FEASIBLE", "WITHIN_LIMITS", "CALIBRATED", "SAFE", "OK", "ACHIEVABLE"):
        return "DCFCE7"
    if s in ("NO", "N", "FAIL", "NOT FEASIBLE", "OUT_OF_LIMITS", "UNSAFE", "EXPIRED", "OPEN"):
        return "FEE2E2"
    if s in ("PENDING VERIFICATION", "VERIFICATION REQUIRED", "PENDING", "REVIEW_REQUIRED", "WARNING", "FEASIBLE WITH MODIFICATIONS"):
        return "FEF3C7"
    return None


def _xl_fill(hex_code: str) -> PatternFill:
    if hex_code == "DCFCE7":
        return _FILL_OK
    if hex_code == "FEE2E2":
        return _FILL_BAD
    return _FILL_WARN


def render_report_xlsx(spec: dict[str, Any]) -> bytes:
    """Render a structured multi-section report spec into a formatted Excel (.xlsx) workbook."""
    wb = Workbook()
    ws = wb.active
    ws.title = str(spec.get("sheet_name") or "Report")[:31]
    ws.views.sheetView[0].showGridLines = True

    title = str(spec.get("title") or "Nanvi Manufacturing AI Report")
    subtitle = str(spec.get("subtitle") or "")
    meta: list[tuple[str, str]] = list(spec.get("meta") or [])
    tables: list[dict[str, Any]] = list(spec.get("tables") or [])

    max_cols = max([len(t.get("headers") or []) for t in tables] + [4])
    max_cols = max(4, min(max_cols, 16))

    f_title = Font(name="Calibri", size=14, bold=True, color="FFFFFF")
    f_sub = Font(name="Calibri", size=9.5, italic=True, color="E2E8F0")
    f_sec = Font(name="Calibri", size=11, bold=True, color="0F172A")
    f_hdr = Font(name="Calibri", size=9.5, bold=True, color="0F172A")
    f_body = Font(name="Calibri", size=9.5, color="111827")
    f_meta_k = Font(name="Calibri", size=9.5, bold=True, color="334155")

    row_i = 1
    # Title banner
    ws.merge_cells(start_row=row_i, start_column=1, end_row=row_i, end_column=max_cols)
    ws.cell(row_i, 1, title)
    ws.row_dimensions[row_i].height = 28
    for c in range(1, max_cols + 1):
        cell = ws.cell(row_i, c)
        cell.fill = _FILL_BRAND
        cell.font = f_title
        cell.alignment = _ALIGN_L
    row_i += 1

    if subtitle:
        ws.merge_cells(start_row=row_i, start_column=1, end_row=row_i, end_column=max_cols)
        ws.cell(row_i, 1, subtitle)
        ws.row_dimensions[row_i].height = 18
        for c in range(1, max_cols + 1):
            cell = ws.cell(row_i, c)
            cell.fill = _FILL_BRAND
            cell.font = f_sub
            cell.alignment = _ALIGN_L
        row_i += 1

    # Metadata pairs (2 pairs per row)
    if meta:
        row_i += 1
        for i in range(0, len(meta), 2):
            pair_a = meta[i]
            pair_b = meta[i + 1] if i + 1 < len(meta) else None
            ws.row_dimensions[row_i].height = 20
            ws.cell(row_i, 1, f"{pair_a[0]}:").font = f_meta_k
            ws.cell(row_i, 1).fill = _FILL_HDR
            ws.cell(row_i, 1).alignment = _ALIGN_L
            ws.cell(row_i, 1).border = _BORDER
            mid = max(2, max_cols // 2)
            if mid > 2:
                ws.merge_cells(start_row=row_i, start_column=2, end_row=row_i, end_column=mid)
            ws.cell(row_i, 2, str(pair_a[1] if pair_a[1] is not None else "-"))
            for c in range(2, mid + 1):
                ws.cell(row_i, c).font = f_body
                ws.cell(row_i, c).border = _BORDER
                ws.cell(row_i, c).alignment = _ALIGN_L

            if pair_b:
                k_col = mid + 1
                v_col = mid + 2
                ws.cell(row_i, k_col, f"{pair_b[0]}:").font = f_meta_k
                ws.cell(row_i, k_col).fill = _FILL_HDR
                ws.cell(row_i, k_col).alignment = _ALIGN_L
                ws.cell(row_i, k_col).border = _BORDER
                if max_cols > v_col:
                    ws.merge_cells(start_row=row_i, start_column=v_col, end_row=row_i, end_column=max_cols)
                if v_col <= max_cols:
                    ws.cell(row_i, v_col, str(pair_b[1] if pair_b[1] is not None else "-"))
                for c in range(v_col, max_cols + 1):
                    ws.cell(row_i, c).font = f_body
                    ws.cell(row_i, c).border = _BORDER
                    ws.cell(row_i, c).alignment = _ALIGN_L
            row_i += 1

    col_widths: dict[int, float] = {c: 14.0 for c in range(1, max_cols + 1)}

    for tbl in tables:
        row_i += 1
        sec_title = str(tbl.get("title") or "").strip()
        headers = [str(h) for h in (tbl.get("headers") or [])]
        rows = list(tbl.get("rows") or [])
        ncols = max(1, len(headers))

        if sec_title:
            ws.merge_cells(start_row=row_i, start_column=1, end_row=row_i, end_column=max(ncols, max_cols))
            ws.cell(row_i, 1, sec_title)
            ws.row_dimensions[row_i].height = 22
            for c in range(1, max(ncols, max_cols) + 1):
                cell = ws.cell(row_i, c)
                cell.fill = _FILL_SUB
                cell.font = f_sec
                cell.alignment = _ALIGN_L
                cell.border = _BORDER
            row_i += 1

        if headers:
            ws.row_dimensions[row_i].height = 24
            for c_idx, h in enumerate(headers, start=1):
                cell = ws.cell(row_i, c_idx, h)
                cell.font = f_hdr
                cell.fill = _FILL_HDR
                cell.alignment = _ALIGN_C
                cell.border = _BORDER
                col_widths[c_idx] = max(col_widths.get(c_idx, 12.0), min(42.0, len(h) + 5.0))
            row_i += 1

        if not rows:
            ws.merge_cells(start_row=row_i, start_column=1, end_row=row_i, end_column=max(ncols, 2))
            c0 = ws.cell(row_i, 1, "No records recorded.")
            c0.font = Font(name="Calibri", size=9.5, italic=True, color="64748B")
            c0.alignment = _ALIGN_L
            row_i += 1
            continue

        for r_idx, r in enumerate(rows):
            ws.row_dimensions[row_i].height = 20
            for c_idx in range(1, ncols + 1):
                val = r[c_idx - 1] if c_idx - 1 < len(r) else ""
                s_val = "" if val is None else str(val)
                cell = ws.cell(row_i, c_idx, s_val)
                cell.font = f_body
                cell.border = _BORDER
                cell.alignment = _ALIGN_L if len(s_val) > 14 or c_idx > 1 else _ALIGN_C
                st_hex = _status_fill_hex(s_val)
                if st_hex:
                    cell.fill = _xl_fill(st_hex)
                    cell.font = Font(name="Calibri", size=9.5, bold=True, color="0F172A")
                    cell.alignment = _ALIGN_C
                elif r_idx % 2 == 1:
                    cell.fill = _FILL_ZEBRA
                col_widths[c_idx] = max(col_widths.get(c_idx, 12.0), min(44.0, len(s_val.splitlines()[0] if s_val else "") + 4.0))
            row_i += 1

    for c_idx, w in col_widths.items():
        ws.column_dimensions[get_column_letter(c_idx)].width = max(11.0, min(44.0, w))

    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def render_report_pdf(spec: dict[str, Any]) -> bytes:
    """Render a structured multi-section report spec into a clean landscape A4 PDF."""
    buf = BytesIO()
    doc = BaseDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=10 * mm,
        rightMargin=10 * mm,
        topMargin=10 * mm,
        bottomMargin=12 * mm,
        title=str(spec.get("title") or "Nanvi Manufacturing AI Report"),
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main")

    def _on_page(canvas, _doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(10 * mm, 6 * mm, f"Nanvi Manufacturing AI — {spec.get('title', 'Report')}")
        canvas.drawRightString(landscape(A4)[0] - 10 * mm, 6 * mm, f"Page {_doc.page}")
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id="report", frames=[frame], onPage=_on_page)])

    base = getSampleStyleSheet()
    s_title = ParagraphStyle("RT", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=colors.white)
    s_sub = ParagraphStyle("RS", parent=base["Normal"], fontName="Helvetica", fontSize=8.5, leading=11, textColor=colors.HexColor("#E2E8F0"))
    s_sec = ParagraphStyle("RSec", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=colors.HexColor("#0F172A"))
    s_hdr = ParagraphStyle("RH", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.5, leading=9.5, alignment=TA_CENTER, textColor=colors.HexColor("#0F172A"))
    s_cell = ParagraphStyle("RC", parent=base["Normal"], fontName="Helvetica", fontSize=7.3, leading=9.2, alignment=TA_LEFT, textColor=colors.HexColor("#111827"))
    s_cell_c = ParagraphStyle("RCC", parent=s_cell, alignment=TA_CENTER)
    s_meta = ParagraphStyle("RM", parent=base["Normal"], fontName="Helvetica", fontSize=8, leading=10, textColor=colors.HexColor("#1E293B"))

    def _p(txt: Any, st: ParagraphStyle) -> Paragraph:
        return Paragraph(escape(str("" if txt is None else txt)).replace("\n", "<br/>"), st)

    usable_w = doc.width
    story: list[Any] = []

    # Header banner
    banner_rows = [[_p(spec.get("title") or "Report", s_title)]]
    if spec.get("subtitle"):
        banner_rows.append([_p(spec["subtitle"], s_sub)])
    banner_tbl = Table(banner_rows, colWidths=[usable_w])
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0C6980")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 7),
    ]))
    story.append(banner_tbl)
    story.append(Spacer(1, 6))

    # Meta table
    meta: list[tuple[str, str]] = list(spec.get("meta") or [])
    if meta:
        m_rows: list[list[Any]] = []
        for i in range(0, len(meta), 2):
            a = meta[i]
            b = meta[i + 1] if i + 1 < len(meta) else ("", "")
            m_rows.append([
                _p(f"<b>{escape(str(a[0]))}:</b> {escape(str(a[1] if a[1] is not None else '-'))}", s_meta),
                _p(f"<b>{escape(str(b[0]))}:</b> {escape(str(b[1] if b[1] is not None else '-'))}" if b[0] else "", s_meta),
            ])
        mt = Table(m_rows, colWidths=[usable_w * 0.5, usable_w * 0.5])
        mt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(mt)
        story.append(Spacer(1, 8))

    for tbl in spec.get("tables") or []:
        sec_title = str(tbl.get("title") or "").strip()
        headers = [str(h) for h in (tbl.get("headers") or [])]
        rows = list(tbl.get("rows") or [])
        if sec_title:
            story.append(_p(sec_title, s_sec))
            story.append(Spacer(1, 3))
        if not headers:
            continue
        ncols = len(headers)
        # Estimate proportional column weights from header + sample text lengths
        weights = [max(6.0, min(32.0, float(len(h)))) for h in headers]
        for r in rows[:40]:
            for idx in range(min(ncols, len(r))):
                s_len = float(len(str(r[idx] or "")))
                weights[idx] = max(weights[idx], min(36.0, s_len * 0.85))
        tot_w = sum(weights) or 1.0
        col_widths = [(w / tot_w) * usable_w for w in weights]

        t_data: list[list[Any]] = [[_p(h, s_hdr) for h in headers]]
        cmds: list[tuple[Any, ...]] = [
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]

        if not rows:
            t_data.append([_p("No records recorded.", s_cell)] + [""] * (ncols - 1))
            if ncols > 1:
                cmds.append(("SPAN", (0, 1), (ncols - 1, 1)))
        else:
            for r_i, r in enumerate(rows, start=1):
                row_cells: list[Any] = []
                if r_i % 2 == 0:
                    cmds.append(("BACKGROUND", (0, r_i), (-1, r_i), colors.HexColor("#F8FAFC")))
                for c_i in range(ncols):
                    v = r[c_i] if c_i < len(r) else ""
                    st_hex = _status_fill_hex(v)
                    if st_hex:
                        cmds.append(("BACKGROUND", (c_i, r_i), (c_i, r_i), colors.HexColor(f"#{st_hex}")))
                        row_cells.append(_p(v, s_cell_c))
                    else:
                        row_cells.append(_p(v, s_cell_c if c_i == 0 and len(str(v or "")) <= 8 else s_cell))
                t_data.append(row_cells)

        rt = Table(t_data, colWidths=col_widths, repeatRows=1)
        rt.setStyle(TableStyle(cmds))
        story.append(rt)
        story.append(Spacer(1, 10))

    doc.build(story)
    return buf.getvalue()


def _loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not raw:
        return default
    try:
        return json.loads(str(raw))
    except Exception:
        return default


def build_section_report_spec(
    db: Session,
    proj: DrawingProject | None,
    section: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a clean structured report spec for any workspace tab or sub-tab."""
    sec = str(section or "").strip().lower()
    today_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    drawing_name = proj.drawing_name if proj else "Standalone Session"
    analysis = _loads(proj.analysis_json, {}) if proj else {}
    notes_info = analysis.get("notes_info") or {}
    material = notes_info.get("material") or "Unspecified"

    # If client explicitly sends structured tables (for interactive calculators like CMM/SPC/Instrument preview), use them!
    if payload and isinstance(payload.get("tables"), list) and payload["tables"]:
        meta_in = payload.get("meta") or []
        meta_pairs = [(str(k), str(v)) for k, v in meta_in] if isinstance(meta_in, list) else [(str(k), str(v)) for k, v in meta_in.items()]
        base_meta = [("Drawing / Project", drawing_name), ("Generated", today_str)]
        seen_k = {k for k, _ in base_meta}
        for k, v in meta_pairs:
            if k not in seen_k:
                base_meta.append((k, v))
        return {
            "filename_stem": str(payload.get("filename_stem") or sec),
            "sheet_name": str(payload.get("sheet_name") or sec[:28]),
            "title": str(payload.get("title") or f"{sec.replace('_', ' ').title()} Report"),
            "subtitle": str(payload.get("subtitle") or f"Project: {drawing_name}"),
            "meta": base_meta,
            "tables": payload["tables"],
        }

    if proj is None:
        raise ValueError("Drawing project is required for this section export.")

    if sec == "model_3d":
        params = feasibility_service.sync_project_parameters(db, proj)
        stage3d = feasibility_service._load_stage3d(proj.id) or {}
        b3 = stage3d.get("build3d") or {}
        val3 = (stage3d.get("validation3d") or {}).get("reprojection") or {}
        feats = b3.get("features") or []
        feat_rows = [
            [
                idx,
                f.get("kind") or f.get("type") or "",
                f.get("summary") or f.get("label") or "",
                f.get("diameter") or f.get("radius") or f.get("depth") or f.get("length") or "-",
                f.get("source") or "Drawing",
            ]
            for idx, f in enumerate(feats, 1)
        ]
        param_rows = [
            [
                p.get("balloon_number") or p.get("serial_number"),
                p.get("parameter_description") or p.get("category") or "",
                p.get("category") or "",
                p.get("original_value") or "",
                (p.get("interpreted_value") or {}).get("nominal", "-"),
                (p.get("interpreted_value") or {}).get("unit", "mm"),
            ]
            for p in params
        ]
        return {
            "filename_stem": f"3D_Model_{proj.drawing_name}",
            "sheet_name": "3D Model Report",
            "title": "3D CAD Model & Geometric Reconstruction Report",
            "subtitle": f"Reconstructed solid parameters and validation summary for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Material", material),
                ("Part Class", b3.get("part_class") or "Detected"),
                ("Reprojection Match", f"{round(float(val3['match_score']) * 100, 1)}%" if val3.get("match_score") is not None else "N/A"),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "3D Reconstructed Features",
                    "headers": ["#", "Feature Type", "Summary", "Key Value (mm)", "Source"],
                    "rows": feat_rows,
                },
                {
                    "title": "Drawing Model Parameters",
                    "headers": ["Balloon", "Description", "Category", "Original Spec", "Nominal", "Unit"],
                    "rows": param_rows,
                },
            ],
        }

    if sec == "ballooning":
        insp = feasibility_service._load_inspection_state(proj.id) or {}
        rows = insp.get("rows") or []
        table_rows = [
            [
                r.get("balloon") or idx,
                r.get("part_description") or r.get("description") or "-",
                r.get("type") or r.get("category") or "",
                r.get("specification") or r.get("original_value") or "",
                r.get("nominal") if r.get("nominal") is not None else "-",
                r.get("tol_plus") if r.get("tol_plus") is not None else "-",
                r.get("tol_minus") if r.get("tol_minus") is not None else "-",
                r.get("view") or "-",
                "Needs Review" if r.get("needs_review") else "Verified",
            ]
            for idx, r in enumerate(rows, 1)
        ]
        return {
            "filename_stem": f"Drawing_Ballooning_{proj.drawing_name}",
            "sheet_name": "Drawing Ballooning",
            "title": "Drawing Ballooning & Extracted Geometry Report",
            "subtitle": f"Interactive balloon overlay callouts and tolerances for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Material", material),
                ("Total Balloons", str(len(rows))),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "Ballooned Characteristics",
                    "headers": ["Balloon", "Part Description", "Type", "Specification", "Nominal", "Tol+", "Tol-", "View", "Review Status"],
                    "rows": table_rows,
                }
            ],
        }

    if sec == "characteristics":
        insp = feasibility_service._load_inspection_state(proj.id) or {}
        rows = insp.get("rows") or []
        table_rows = [
            [
                r.get("balloon") or idx,
                r.get("part_description") or "",
                r.get("category") or r.get("type") or "",
                r.get("specification") or r.get("original_value") or "",
                r.get("description") or "",
                r.get("classification") or "-",
                r.get("unit") or "mm",
                r.get("nominal") if r.get("nominal") is not None else "-",
                r.get("tol_plus") if r.get("tol_plus") is not None else "-",
                r.get("tol_minus") if r.get("tol_minus") is not None else "-",
                r.get("min") if r.get("min") is not None else "-",
                r.get("max") if r.get("max") is not None else "-",
            ]
            for idx, r in enumerate(rows, 1)
        ]
        return {
            "filename_stem": f"Characteristics_3D_Values_{proj.drawing_name}",
            "sheet_name": "Characteristics & 3D",
            "title": "Editable Characteristics & 3D Build Values Report",
            "subtitle": f"Bill of Characteristics and 3D build limits for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Material", material),
                ("Characteristics", str(len(rows))),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "Characteristics & 3D Build Values",
                    "headers": ["Balloon #", "Part Description", "Category", "Specification", "Notes", "Key Class", "Unit", "Nominal", "Tol+", "Tol-", "Min", "Max"],
                    "rows": table_rows,
                }
            ],
        }

    if sec == "feasibility_study":
        params = feasibility_service.sync_project_parameters(db, proj)
        rows = [
            [
                p.get("balloon_number") or p.get("serial_number"),
                p.get("parameter_description") or "",
                p.get("original_value") or "",
                p.get("measurement_system") or "",
                p.get("measurement_feasibility") or "Pending Verification",
                p.get("measurement_comments") or "",
                p.get("manufacturing_process") or "",
                p.get("manufacturing_feasibility") or "Pending Verification",
                p.get("manufacturing_comments") or "",
            ]
            for p in params
        ]
        m_y = sum(1 for p in params if p.get("measurement_feasibility") == "Yes")
        mf_y = sum(1 for p in params if p.get("manufacturing_feasibility") == "Yes")
        return {
            "filename_stem": f"Feasibility_Study_{proj.drawing_name}",
            "sheet_name": "Feasibility Study",
            "title": "Unified Measurement & Manufacturing Feasibility Study",
            "subtitle": f"Parameter-by-parameter gauge, process, and engineering feasibility decisions for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Material", material),
                ("Measurement Approved", f"{m_y} / {len(params)}"),
                ("Manufacturing Approved", f"{mf_y} / {len(params)}"),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "Measurement & Manufacturing Feasibility Matrix",
                    "headers": ["Sl / Bal", "Parameter Description", "Specification", "Measurement System", "Meas. Feasible", "Meas. Comments", "Manufacturing Process", "Mfg. Feasible", "Mfg. Comments"],
                    "rows": rows,
                }
            ],
        }

    if sec == "gdt":
        gdts = feasibility_service.sync_project_gdt_feasibility(db, proj)
        rows = [
            [
                g.get("category") or "",
                g.get("symbol") or "",
                g.get("control_name") or g.get("name") or "",
                g.get("original_value") or "",
                g.get("tolerance_zone") or "",
                g.get("modifier") or "RFS",
                " | ".join(g.get("datums") or []) or "None",
                g.get("inspection_instrument") or "",
                g.get("recommended_process") or "",
                g.get("system_achievable") or "",
                g.get("engineer_achievable") or "Pending Verification",
                g.get("engineer_comments") or "",
            ]
            for g in gdts
        ]
        return {
            "filename_stem": f"GDT_Feasibility_{proj.drawing_name}",
            "sheet_name": "GD&T Feasibility",
            "title": "GD&T Geometric Tolerancing & Datum Frame Feasibility Report",
            "subtitle": f"ASME Y14.5 / ISO 1101 Feature Control Frames for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Material", material),
                ("GD&T Controls", str(len(gdts))),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "GD&T Feature Control Frames",
                    "headers": ["Category", "Sym", "Control", "Original Callout", "Tol Zone", "Mod", "Datums", "Instrument", "Process", "System", "Engineer", "Comments"],
                    "rows": rows,
                }
            ],
        }

    if sec == "tfc":
        tfc = feasibility_service.get_or_init_tfc(db, proj)
        items = tfc.get("items") or []
        rows = [
            [
                it.get("item_title") or "",
                it.get("criteria") or "",
                it.get("system_status") or "",
                it.get("system_reason") or "",
                it.get("feasibility_status") or "Pending Verification",
                it.get("engineer_comments") or "",
            ]
            for it in items
        ]
        return {
            "filename_stem": f"TFC_Checklist_{proj.drawing_name}",
            "sheet_name": "TFC Commitment",
            "title": "Technical Feasibility Commitment (TFC) Checklist Report",
            "subtitle": f"Cross-functional APQP feasibility gates & engineering sign-off for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Material", tfc.get("material") or material),
                ("Sign-Off Classification", tfc.get("sign_off_status") or "Pending Verification"),
                ("Authorized Engineer", tfc.get("signed_by") or "Pending"),
                ("Total Gates", str(len(items))),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "Technical Feasibility Commitment Gates",
                    "headers": ["Feasibility Gate", "Verification Criteria", "System Status", "System Rollup & Evidence", "Engineer Decision", "Engineer Comments"],
                    "rows": rows,
                }
            ],
        }

    if sec == "inspection_stats":
        st = feasibility_service.compute_inspection_statistics(db, proj)
        tot = st.get("totals") or {}
        fb = st.get("feasibility_breakdown") or {}
        kpi_rows = [
            ["Total Parameters", tot.get("total_parameters", 0)],
            ["BoC Inspection Rows", tot.get("inspection_rows", 0)],
            ["GD&T Characteristics", tot.get("gdt_characteristics", 0)],
            ["Needs Review", tot.get("needs_review", 0)],
            ["Mean OCR Confidence", f"{tot.get('mean_confidence_pct', 0)}%"],
            ["3D Re-projection Match", f"{tot['reprojection_match_pct']}%" if tot.get("reprojection_match_pct") is not None else "-"],
            ["TFC Sign-Off Status", st.get("tfc_sign_off") or "Pending Verification"],
        ]
        feas_rows = [
            ["Measurement Feasibility", (fb.get("measurement") or {}).get("yes", 0), (fb.get("measurement") or {}).get("no", 0), (fb.get("measurement") or {}).get("pending", 0)],
            ["Manufacturing Feasibility", (fb.get("manufacturing") or {}).get("yes", 0), (fb.get("manufacturing") or {}).get("no", 0), (fb.get("manufacturing") or {}).get("pending", 0)],
            ["GD&T Characteristics", (fb.get("gdt") or {}).get("yes", 0), (fb.get("gdt") or {}).get("no", 0), (fb.get("gdt") or {}).get("pending", 0)],
        ]
        return {
            "filename_stem": f"Inspection_Statistics_{proj.drawing_name}",
            "sheet_name": "Inspection Stats",
            "title": "Inspection Statistics & Quality Analytics Report",
            "subtitle": f"Statistical quality rollup for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Material", material),
                ("TFC Sign-Off", st.get("tfc_sign_off") or "Pending Verification"),
                ("Generated", today_str),
            ],
            "tables": [
                {"title": "Summary KPIs", "headers": ["Metric", "Value"], "rows": kpi_rows},
                {"title": "Feasibility Verification Breakdown", "headers": ["Study Domain", "Yes", "No", "Pending Verification"], "rows": feas_rows},
            ],
        }

    if sec == "metrology_halved":
        ws = metrology_service.get_project_metrology_workspace(db, proj)
        ha = ws.get("halved_analysis") or {}
        findings = ha.get("findings") or []
        rows = [
            [
                f"B{f.get('full_balloon')}",
                f.get("full_feature") or "",
                f.get("full_original_spec") or "",
                f"{f.get('full_lsl')} .. {f.get('full_usl')} {f.get('unit', 'mm')}",
                f"{f.get('exact_half_lsl')} .. {f.get('exact_half_usl')}",
                f"{f.get('recommended_safe_target')} ± {f.get('recommended_safe_tol')}",
                f.get("severity") or "",
                f.get("summary") or "",
            ]
            for f in findings
        ]
        return {
            "filename_stem": f"Halved_Center_Tolerance_{proj.drawing_name}",
            "sheet_name": "Halved Tolerance",
            "title": "Halved / Center Tolerance Verification Report",
            "subtitle": f"Split & doubled tolerance limit audit for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Total Findings", str(len(findings))),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "Drawing-Wide Halved / Asymmetric Tolerance Audit",
                    "headers": ["Balloon", "Feature", "Full Spec", "Full Limits", "Exact Half Limits", "Safe Shop-Floor Target", "Status", "Notes"],
                    "rows": rows,
                }
            ],
        }

    if sec == "metrology_log":
        ws = metrology_service.get_project_metrology_workspace(db, proj)
        recs = ws.get("records") or []
        insts = ws.get("instruments") or []
        rec_rows = [
            [
                f"B{r.get('balloon_number')}",
                r.get("feature_name") or "",
                r.get("original_spec") or "",
                r.get("instrument_code") or "",
                f"{r.get('corrected_value')} {r.get('unit', 'mm')}",
                f"{r.get('lsl')} .. {r.get('usl')}",
                r.get("deviation") or "",
                f"±{r.get('expanded_uncertainty')}",
                r.get("conformity_status") or "",
                r.get("ncr_status") or "None",
                r.get("engineer_notes") or "",
            ]
            for r in recs
        ]
        inst_rows = [
            [
                i.get("instrument_code") or "",
                i.get("instrument_type") or "",
                i.get("make_model") or "",
                f"{i.get('resolution')} {i.get('unit', 'mm')}",
                i.get("measure_range") or "",
                i.get("calibration_status") or "",
                i.get("calibration_due_date") or "",
            ]
            for i in insts
        ]
        return {
            "filename_stem": f"Metrology_Log_Instruments_{proj.drawing_name}",
            "sheet_name": "Log & Instruments",
            "title": "Measurement Log & Calibrated Instruments Registry",
            "subtitle": f"Auditable measurement records and instruments for {proj.drawing_name}",
            "meta": [
                ("Drawing", proj.drawing_name),
                ("Saved Records", str(len(recs))),
                ("Registered Instruments", str(len(insts))),
                ("Generated", today_str),
            ],
            "tables": [
                {
                    "title": "Saved Measurement Records",
                    "headers": ["Balloon", "Feature", "Spec", "Gauge", "Corrected Value", "LSL .. USL", "Dev", "U(k=2)", "Conformity", "NCR", "Notes"],
                    "rows": rec_rows,
                },
                {
                    "title": "Calibrated Instrument Registry",
                    "headers": ["Code", "Type", "Make / Model", "Resolution", "Range", "Status", "Cal Due"],
                    "rows": inst_rows,
                },
            ],
        }

    raise ValueError(f"Unsupported export section: {section}")
