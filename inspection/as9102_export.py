"""Zero-cost AS9102-aligned 4-sheet Excel export & vector-overlay ballooned PDF writer.

Uses only permissively licensed packages already installed:
- ``openpyxl`` (MIT) for 4-sheet Excel workbook with dynamic formulas
- ``reportlab`` (BSD) + ``pypdf`` (BSD) for crisp vector balloon overlays & DRAFT watermarks
Zero cloud APIs, zero AGPL dependencies.
"""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path
from typing import Any, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.pdfgen import canvas as rl_canvas

from inspection.report import suggest_inspection_method
from inspection.sheet_zones import count_unresolved_critical_flags

AS9102_COLUMNS: tuple[str, ...] = (
    "Balloon #",
    "Sheet",
    "Zone",
    "Designator",
    "Characteristic Type",
    "Qty",
    "Raw Callout",
    "Nominal",
    "Tol+",
    "Tol-",
    "Unit",
    "Lower Limit",
    "Upper Limit",
    "GD&T Symbol",
    "Zone Shape",
    "Modifiers",
    "Datums",
    "Tol Source",
    "Related Notes",
    "Suggested Method",
    "Measured",
    "Result",
    "Status / Review Flags",
    "Reviewer Notes",
)


def _tol_source_label(item: dict[str, Any]) -> str:
    p = item.get("parsed") or {}
    if p.get("is_reference") or p.get("kind") == "REFERENCE":
        return "reference"
    if item.get("cls") == "gdt_frame":
        return "gdt_explicit"
    if item.get("cls") == "surface_finish":
        return "surface_finish"
    src = str(p.get("tolerance_source") or "").strip().lower()
    if src:
        return src
    note = str(p.get("note") or "").lower()
    if "general tolerance" in note:
        return "general_tol_table"
    if "limit form" in note:
        return "limit_form"
    if "basic" in note:
        return "basic_box"
    if p.get("tol_plus") is not None or p.get("tol_minus") is not None:
        return "explicit"
    return "missing"


def _char_designator(item: dict[str, Any]) -> str:
    p = item.get("parsed") or {}
    for v in (item.get("classification"), p.get("classification")):
        s = str(v or "").strip().upper()
        if s and s not in ("NONE", "NORMAL", "STANDARD"):
            return s
    return ""


def _fmt_gdt_fields(item: dict[str, Any]) -> tuple[str, str, str, str]:
    if str(item.get("cls") or "").lower() != "gdt_frame":
        return ("", "", "", "")
    p = item.get("parsed") or {}
    sym = str(p.get("symbol") or p.get("characteristic") or "")
    zshape = "Ø" if p.get("diameter_zone") else ""
    mods = ", ".join(str(m) for m in (p.get("modifiers") or []))
    dats = " | ".join(str(d) for d in (p.get("datums") or []))
    return (sym, zshape, mods, dats)


def _related_notes_text(item: dict[str, Any]) -> str:
    rn = item.get("related_notes") or []
    if isinstance(rn, list) and rn:
        return "; ".join(str(x) for x in rn)
    if isinstance(rn, str) and rn.strip():
        return rn.strip()
    return str(item.get("d23_note") or "")


def export_as9102_excel(
    validated_result: dict[str, Any],
    layout: dict[str, Any] | None = None,
    *,
    out_path: str | Path,
    drawing_name: str = "",
    settings: dict[str, Any] | None = None,
    audit_events: Sequence[dict[str, Any]] | None = None,
    sheet_count: int = 1,
) -> dict[str, Any]:
    """Generate a 4-sheet AS9102 Rev C Form 3-aligned Excel workbook with live formulas."""
    layout = layout or {}
    settings = settings or {}
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    gate = count_unresolved_critical_flags(validated_result)
    tb_meta = (layout.get("title_block") or {}).get("metadata") or {}

    wb = Workbook()
    f_hdr = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    f_title = Font(name="Arial", size=14, bold=True, color="0F172A")
    f_lbl = Font(name="Arial", size=10, bold=True, color="334155")
    f_val = Font(name="Arial", size=10, color="0F172A")
    f_blue = Font(name="Arial", size=10, color="0000CC")
    f_bold = Font(name="Arial", size=10, bold=True, color="0F172A")
    fill_hdr = PatternFill("solid", fgColor="005062")
    fill_sub = PatternFill("solid", fgColor="EFF4FF")
    fill_ok = PatternFill("solid", fgColor="DCFCE7")
    fill_warn = PatternFill("solid", fgColor="FEF3C7")
    fill_bad = PatternFill("solid", fgColor="FEE2E2")
    fill_grey = PatternFill("solid", fgColor="E5E7EB")
    fill_meas = PatternFill("solid", fgColor="FFF59D")
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    # Sheet 1: Summary & Sign-Off
    ws_sum = wb.active
    ws_sum.title = "Summary & Sign-Off"
    ws_sum["A1"] = "AS9102-Aligned Inspection Summary & Approval Gate"
    ws_sum["A1"].font = f_title
    status_cell = ws_sum["D1"]
    status_cell.value = "RELEASED" if gate["can_release"] else f"DRAFT — {gate['unresolved_count']} UNREVIEWED"
    status_cell.font = Font(name="Arial", size=11, bold=True, color="166534" if gate["can_release"] else "991B1B")
    status_cell.fill = fill_ok if gate["can_release"] else fill_bad
    status_cell.alignment = Alignment(horizontal="center", vertical="center")

    meta_pairs = [
        ("Drawing File", drawing_name),
        ("Drawing Number", tb_meta.get("drawing_number") or "UNVERIFIED"),
        ("Revision", tb_meta.get("revision") or "UNVERIFIED"),
        ("Material", tb_meta.get("material") or ""),
        ("Finish / Coating", tb_meta.get("finish") or ""),
        ("Primary Units", tb_meta.get("units") or "UNVERIFIED"),
        ("General Tolerance", tb_meta.get("general_tolerance_text") or ""),
        ("Weight", tb_meta.get("weight") or ""),
        ("Projection", tb_meta.get("projection") or ""),
        ("Total Sheets", sheet_count),
        ("Balloon Mode", settings.get("balloon_mode") or "preserve_existing"),
        ("Generated (UTC)", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M")),
    ]
    for idx, (k, v) in enumerate(meta_pairs, start=3):
        ck = ws_sum.cell(idx, 1, k)
        cv = ws_sum.cell(idx, 2, v)
        ck.font, ck.fill, ck.border = f_lbl, fill_sub, border
        cv.font, cv.border = f_val, border

    # Sheet 2: Inspection Characteristics
    ws_ch = wb.create_sheet("Inspection Characteristics")
    for ci, cname in enumerate(AS9102_COLUMNS, start=1):
        c = ws_ch.cell(1, ci, cname)
        c.font, c.fill, c.border = f_hdr, fill_hdr, border
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws_ch.row_dimensions[1].height = 28

    all_rows_src: list[tuple[str, dict[str, Any]]] = []
    for it in (validated_result.get("characteristics") or []):
        if not it.get("in_ignored_view"):
            all_rows_src.append(("inspectable", it))
    for it in (validated_result.get("reference_items") or []):
        if not it.get("in_ignored_view"):
            all_rows_src.append(("reference", it))
    for it in (validated_result.get("datum_links") or []):
        if not it.get("in_ignored_view"):
            all_rows_src.append(("datum", it))
    for it in (validated_result.get("notes") or []):
        if not it.get("in_ignored_view"):
            all_rows_src.append(("note", it))

    for off, (cat, it) in enumerate(all_rows_src):
        r = 2 + off
        p = it.get("parsed") or {}
        cls = str(it.get("cls") or "")
        bnums = it.get("balloon_numbers")
        b_lbl = ",".join(str(x) for x in bnums) if (isinstance(bnums, list) and bnums) else ("" if it.get("balloon_number") is None else str(it.get("balloon_number")))
        if cat == "reference" and not b_lbl:
            b_lbl = "REF"
        sheet_lbl = f"{int(it.get('sheet') or it.get('page') or 1)} of {sheet_count}"
        zone_lbl = str(it.get("zone") or "")
        desig = _char_designator(it)
        char_type = str(p.get("sub_type") or p.get("type") or cls.replace("_dim", "") or cat)
        qty = int(p.get("qty") or 1)
        raw_txt = str(it.get("original_value") or it.get("raw_text") or it.get("text") or "")

        if cls == "gdt_frame":
            nom: Any = 0.0
            tol_p: Any = float(p["value"]) if p.get("value") is not None else None
            tol_m: Any = 0.0
            unit_lbl = str(p.get("unit") or "mm")
            lo_f: Any = 0.0
            hi_f: Any = f"=H{r}+I{r}" if tol_p is not None else None
        elif cls == "surface_finish":
            nom = 0.0
            tol_p = float(p["value"]) if p.get("value") is not None else None
            tol_m = 0.0
            unit_lbl = str(p.get("unit") or "um")
            lo_f = 0.0
            hi_f = f"=H{r}+I{r}" if tol_p is not None else None
        elif cat == "inspectable":
            nom = float(p["nominal"]) if p.get("nominal") is not None else None
            tol_p = float(p["tol_plus"]) if p.get("tol_plus") is not None else None
            tol_m = abs(float(p["tol_minus"])) if p.get("tol_minus") is not None else None
            unit_lbl = str(p.get("unit") or tb_meta.get("units") or "")
            lo_f = f"=H{r}-J{r}" if (nom is not None and tol_m is not None) else None
            hi_f = f"=H{r}+I{r}" if (nom is not None and tol_p is not None) else None
        else:
            nom = tol_p = tol_m = lo_f = hi_f = None
            unit_lbl = ""

        g_sym, g_zshape, g_mods, g_dats = _fmt_gdt_fields(it)
        tol_src = _tol_source_label(it)
        rel_notes = _related_notes_text(it)
        method = suggest_inspection_method(it)
        res_f: Any = (
            f'=IF(U{r}="","",IF(AND(U{r}>=L{r},U{r}<=M{r}),"PASS","FAIL"))'
            if (cat == "inspectable" and lo_f is not None and hi_f is not None)
            else ("REF" if cat == "reference" else "")
        )
        flags = list(it.get("validation_flags") or [])
        status_txt = str(it.get("review_status") or ("REVIEW: " + ", ".join(flags) if flags else ("REVIEW" if it.get("needs_review") else "OK")))
        rev_notes = "; ".join(str(m) for m in (it.get("validation_messages") or []))

        vals = (
            b_lbl, sheet_lbl, zone_lbl, desig, char_type, qty, raw_txt,
            nom, tol_p, tol_m, unit_lbl, lo_f, hi_f,
            g_sym, g_zshape, g_mods, g_dats, tol_src, rel_notes,
            method, None, res_f, status_txt, rev_notes,
        )
        is_grey = cat in ("reference", "datum", "note")
        row_fill = fill_grey if is_grey else (fill_bad if flags else (fill_warn if it.get("needs_review") else None))
        for ci, v in enumerate(vals, start=1):
            cell = ws_ch.cell(r, ci, v)
            cell.border = border
            cell.font = f_blue if (not is_grey and ci in (1, 8, 9, 10, 11)) else (f_bold if ci in (1, 22) else f_val)
            if ci == 21 and not is_grey:
                cell.fill = fill_meas
            elif row_fill is not None:
                cell.fill = row_fill
            cell.alignment = Alignment(vertical="center", wrap_text=(ci in (7, 19, 23, 24)))

    last_r = max(2, 1 + len(all_rows_src))
    ws_ch.freeze_panes = "D2"
    ws_ch.auto_filter.ref = f"A1:{get_column_letter(len(AS9102_COLUMNS))}{last_r}"
    for ci, cname in enumerate(AS9102_COLUMNS, start=1):
        ws_ch.column_dimensions[get_column_letter(ci)].width = max(11, min(36, len(cname) + 6))

    # Populate Summary KPIs referencing Sheet 2
    kpi_rows = [
        ("Total Characteristics", f"=COUNTA('Inspection Characteristics'!A2:A{last_r})"),
        ("Flagged / Needs Review", f'=COUNTIF(\'Inspection Characteristics\'!W2:W{last_r},"REVIEW*")'),
        ("PASS", f'=COUNTIF(\'Inspection Characteristics\'!V2:V{last_r},"PASS")'),
        ("FAIL", f'=COUNTIF(\'Inspection Characteristics\'!V2:V{last_r},"FAIL")'),
        ("Pending Measurement", f'=COUNTBLANK(\'Inspection Characteristics\'!U2:U{last_r})'),
        ("Handwritten Redlines Detected", len(validated_result.get("handwritten_redlines") or [])),
        ("Missing Sequence Balloons", ", ".join(str(x) for x in (validated_result.get("missing_balloons") or [])) or "None"),
        ("Missing Tail Balloons", ", ".join(str(x) for x in (validated_result.get("missing_tail_balloons") or [])) or "None"),
    ]
    for idx, (k, v) in enumerate(kpi_rows, start=17):
        ck = ws_sum.cell(idx, 1, k)
        cv = ws_sum.cell(idx, 2, v)
        ck.font, ck.fill, ck.border = f_lbl, fill_sub, border
        cv.font, cv.border = f_bold, border

    ws_sum.cell(27, 1, "Inspector Signature:").font = f_lbl
    ws_sum.cell(27, 2, "").border = border
    ws_sum.cell(28, 1, "QA Approval Signature:").font = f_lbl
    ws_sum.cell(28, 2, "").border = border
    ws_sum.column_dimensions["A"].width = 30
    ws_sum.column_dimensions["B"].width = 34
    ws_sum.column_dimensions["D"].width = 28

    # Sheet 3: Notes & Redlines
    ws_n = wb.create_sheet("Notes & Redlines")
    for ci, h in enumerate(("Kind", "Ref / #", "Zone", "Text / Finding"), start=1):
        c = ws_n.cell(1, ci, h)
        c.font, c.fill, c.border = f_hdr, fill_hdr, border
    nr = 2
    for idx_n, nt in enumerate(validated_result.get("notes") or [], start=1):
        ws_n.cell(nr, 1, "Note").border = border
        ws_n.cell(nr, 2, str(nt.get("balloon_number") or idx_n)).border = border
        ws_n.cell(nr, 3, str(nt.get("zone") or "")).border = border
        ws_n.cell(nr, 4, str(nt.get("text") or "")).border = border
        nr += 1
    for rl in (validated_result.get("handwritten_redlines") or []):
        for ci, v in enumerate(("HANDWRITTEN REDLINE", rl.get("kind", ""), "", rl.get("message", "")), start=1):
            c = ws_n.cell(nr, ci, v)
            c.fill, c.border = fill_bad, border
            c.font = f_bold if ci == 1 else f_val
        nr += 1
    ws_n.column_dimensions["A"].width = 22
    ws_n.column_dimensions["B"].width = 12
    ws_n.column_dimensions["C"].width = 10
    ws_n.column_dimensions["D"].width = 90

    # Sheet 4: Audit Trail
    ws_a = wb.create_sheet("Audit Trail")
    for ci, h in enumerate(("Item ID", "Balloon #", "Channel A", "Channel B", "Consensus", "Source", "Confidence"), start=1):
        c = ws_a.cell(1, ci, h)
        c.font, c.fill, c.border = f_hdr, fill_hdr, border
    ar = 2
    for _, it in all_rows_src:
        ch_b = it.get("channel_b_reading") or {}
        vals_a = (
            it.get("id", ""),
            str(it.get("balloon_number") or ""),
            str(it.get("channel_a_text") or it.get("original_value") or it.get("text") or ""),
            str(ch_b.get("text") or it.get("d23_reading") or ""),
            str(it.get("ocr_consensus") or ""),
            str(it.get("balloon_source") or ""),
            float(it.get("confidence", 0.0) or 0.0),
        )
        for ci, v in enumerate(vals_a, start=1):
            c = ws_a.cell(ar, ci, v)
            c.border = border
            c.font = f_val
        ar += 1
    for ev in (audit_events or []):
        ws_a.cell(ar, 1, str(ev.get("item_id") or "")).border = border
        ws_a.cell(ar, 2, str(ev.get("balloon") or "")).border = border
        ws_a.cell(ar, 3, str(ev.get("old_value") or "")).border = border
        ws_a.cell(ar, 4, str(ev.get("new_value") or "")).border = border
        ws_a.cell(ar, 5, str(ev.get("action") or "")).border = border
        ws_a.cell(ar, 6, str(ev.get("user") or "")).border = border
        ws_a.cell(ar, 7, str(ev.get("timestamp") or "")).border = border
        ar += 1
    for ci in range(1, 8):
        ws_a.column_dimensions[get_column_letter(ci)].width = 22

    wb.save(out_file)
    return {"path": str(out_file), "export_gate": gate, "row_count": len(all_rows_src)}


def export_vector_ballooned_pdf(
    source_path: str | Path,
    validated_result: dict[str, Any],
    *,
    image_size: tuple[int, int],
    out_path: str | Path,
    mode: str = "draft",
) -> Path:
    """Stamp crisp vector balloons / status halos & DRAFT watermark onto the original PDF (BSD pypdf + reportlab).

    For raster image sources, wraps the PNG/JPG sheet into a PDF page with vector annotations on top.
    """
    src = Path(source_path)
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    gate = count_unresolved_critical_flags(validated_result)
    img_w, img_h = max(1, int(image_size[0])), max(1, int(image_size[1]))

    def _draw_overlay_page(pw: float, ph: float, page_idx: int) -> bytes:
        buf = io.BytesIO()
        c = rl_canvas.Canvas(buf, pagesize=(pw, ph))
        sx, sy = pw / float(img_w), ph / float(img_h)

        # Diagonal DRAFT watermark whenever unresolved blockers exist and mode != 'clean'
        if mode != "clean" and not gate["can_release"]:
            c.saveState()
            c.translate(pw * 0.5, ph * 0.5)
            c.rotate(30)
            c.setFillColor(colors.Color(0.85, 0.1, 0.1, alpha=0.14))
            c.setFont("Helvetica-Bold", max(28, min(72, pw * 0.055)))
            c.drawCentredString(0, 0, f"DRAFT - {gate['unresolved_count']} UNREVIEWED")
            c.restoreState()

        # Stamp vector highlight boxes & status rings on page 1 (or matching page_index)
        for it in (validated_result.get("characteristics") or []):
            if it.get("in_ignored_view"):
                continue
            it_pg = int(it.get("page") or it.get("sheet") or 1)
            if it_pg != page_idx:
                continue
            bb = it.get("bbox")
            if not isinstance(bb, (list, tuple)) or len(bb) < 4:
                continue
            x0 = float(bb[0]) * sx
            y_top = ph - float(bb[1]) * sy
            bw_pt = float(bb[2]) * sx
            bh_pt = float(bb[3]) * sy
            y0 = y_top - bh_pt
            flagged = bool(it.get("needs_review") or it.get("validation_flags"))
            stroke = colors.Color(0.86, 0.15, 0.15, alpha=0.9) if (flagged and mode != "clean") else colors.Color(0.09, 0.64, 0.29, alpha=0.75)
            c.setStrokeColor(stroke)
            c.setLineWidth(1.4 if flagged else 0.9)
            c.rect(x0 - 2, y0 - 2, bw_pt + 4, bh_pt + 4, stroke=1, fill=0)

            bb_pill = it.get("balloon_bbox")
            if isinstance(bb_pill, (list, tuple)) and len(bb_pill) >= 4:
                px = float(bb_pill[0]) * sx
                py_t = ph - float(bb_pill[1]) * sy
                pw_p = float(bb_pill[2]) * sx
                ph_p = float(bb_pill[3]) * sy
                c.setLineWidth(1.6 if flagged else 1.0)
                c.roundRect(px - 2, py_t - ph_p - 2, pw_p + 4, ph_p + 4, radius=max(2, ph_p * 0.45), stroke=1, fill=0)

        c.save()
        return buf.getvalue()

    if src.suffix.lower() == ".pdf" and src.is_file():
        reader = PdfReader(str(src))
        writer = PdfWriter()
        for idx, pg in enumerate(reader.pages, start=1):
            mb = pg.mediabox
            pw, ph = float(mb.width), float(mb.height)
            ov_bytes = _draw_overlay_page(pw, ph, idx)
            ov_reader = PdfReader(io.BytesIO(ov_bytes))
            writer.add_page(pg)
            writer.pages[-1].merge_page(ov_reader.pages[0])
        with out_file.open("wb") as fh:
            writer.write(fh)
        return out_file

    # Raster image fallback -> embed image losslessly inside a vector PDF sheet
    pw, ph = float(img_w) * 0.24, float(img_h) * 0.24
    base_buf = io.BytesIO()
    bc = rl_canvas.Canvas(base_buf, pagesize=(pw, ph))
    bc.drawImage(str(src), 0, 0, width=pw, height=ph)
    bc.save()
    base_reader = PdfReader(io.BytesIO(base_buf.getvalue()))
    writer = PdfWriter()
    writer.add_page(base_reader.pages[0])
    ov_reader = PdfReader(io.BytesIO(_draw_overlay_page(pw, ph, 1)))
    writer.pages[-1].merge_page(ov_reader.pages[0])
    with out_file.open("wb") as fh:
        writer.write(fh)
    return out_file
