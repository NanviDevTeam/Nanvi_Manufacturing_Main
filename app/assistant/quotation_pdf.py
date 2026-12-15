"""Professional quotation PDF generation from existing agent outputs."""
from __future__ import annotations

import datetime as dt
import uuid
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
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

from . import config


def _text(value) -> str:
    return escape(str(value if value is not None else ""))


def _paragraph(value, style):
    return Paragraph(_text(value).replace("\n", "<br/>"), style)


def generate_quotation_pdf(
    drawing_context: dict,
    agent_results: dict,
    *,
    folder_name: str = "",
    customer_name: str = "",
    customer_email: str = "",
    quantity: int | None = None,
    drawing_reference: str = "",
    include_report: bool = False,
    report_answer: str = "",
) -> dict:
    quote_id = f"Q-{dt.datetime.now(dt.timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"
    output_dir = config.QUOTATION_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{quote_id}.pdf"
    quote_result = (agent_results.get("quote") or {}).get("output", {})
    cost = (agent_results.get("cost") or {}).get("output", {})
    missing = list(quote_result.get("missing_information") or cost.get("missing") or [])
    if quantity is not None and "production quantity" in missing:
        missing.remove("production quantity")
    effective_quantity = quantity
    if effective_quantity is None and "production quantity" not in missing:
        effective_quantity = cost.get("quantity")
    if effective_quantity is None and "production quantity" not in missing:
        missing.insert(0, "production quantity")
    status = (
        "Preliminary Quotation"
        if missing or quote_result.get("approval_status") != "approved"
        else "Final Quotation"
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=10.5, textColor=colors.HexColor("#04233A")))
    styles.add(ParagraphStyle("SmallBold", parent=styles["Small"], fontName="Helvetica-Bold"))
    styles.add(ParagraphStyle("TableHeader", parent=styles["Small"], fontName="Helvetica-Bold", textColor=colors.white))
    styles.add(ParagraphStyle("Right", parent=styles["BodyText"], alignment=TA_RIGHT))
    styles.add(ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        fontSize=11.5,
        textColor=colors.HexColor("#0877A5"),
        spaceBefore=10,
        spaceAfter=4,
    ))

    def header_footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D9E4EC"))
        canvas.line(18 * mm, 15 * mm, 192 * mm, 15 * mm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#5B6B80"))
        canvas.drawString(18 * mm, 10 * mm, "Nanvi Engineering Intelligence")
        canvas.drawRightString(192 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document = BaseDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title=f"{status} {quote_id}",
    )
    document.addPageTemplates([PageTemplate(id="quotation", frames=[Frame(
        document.leftMargin,
        document.bottomMargin,
        document.width,
        document.height,
        id="body",
    )], onPage=header_footer)])
    story = [
        Paragraph("NANVI", styles["Title"]),
        Paragraph(
            "Manufacturing Report and Quotation" if include_report else "Engineering Quotation",
            styles["Heading2"],
        ),
        Spacer(1, 4),
    ]
    if include_report:
        story.append(Paragraph("Manufacturing report", styles["Section"]))
        story.append(_paragraph(
            report_answer or "",
            styles["Small"],
        ))
        story.append(Paragraph("Agent result status", styles["Section"]))
        story.append(_table([
            ["Agent", "Status", "Human review"],
            *[
                [
                    agent_id,
                    result.get("status", ""),
                    "Required" if result.get("requires_human_review") else "",
                ]
                for agent_id, result in agent_results.items()
                if agent_id != "copilot"
            ],
        ], styles, widths=[55 * mm, 65 * mm, 54 * mm], has_header=True))
        story.append(Paragraph("Quotation section", styles["Section"]))
    metadata = [
        ["Quotation number", quote_id, "Issue date", dt.date.today().isoformat()],
        ["Status", status, "Validity", quote_result.get("validity", "")],
        ["Customer", customer_name or "", "Drawing reference", drawing_reference or _drawing_ref(drawing_context)],
    ]
    if customer_email:
        metadata.append(["Customer email", customer_email, "", ""])
    story.append(_kv_table(metadata, styles, widths=[32 * mm, 55 * mm, 32 * mm, 55 * mm], label_cols=(0, 2)))
    story.append(Paragraph("Engineering specification", styles["Section"]))
    story.append(_engineering_table(drawing_context, styles))
    story.append(Paragraph("Manufacturing and costing", styles["Section"]))
    story.append(_cost_table(cost, effective_quantity, missing, styles))
    review_items = list(dict.fromkeys(missing))
    for conflict in drawing_context.get("conflicts", []):
        if conflict.get("issue"):
            review_items.append(conflict["issue"])
    if review_items:
        story.append(Paragraph("Missing inputs and review items", styles["Section"]))
        story.append(Paragraph("<br/>".join(f"• {_text(item)}" for item in dict.fromkeys(review_items)), styles["Small"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("Approval", styles["Section"]))
    story.append(_kv_table([
        ["Prepared by", "Nanvi Engineering Intelligence"],
        ["Engineering approval", "Pending authorized approval"],
        ["Commercial approval", "Pending authorized approval"],
        ["Signature / date", "________________________________________"],
    ], styles, widths=[45 * mm, 129 * mm], label_cols=(0,)))
    document.build(story)
    return {
        "quotation_id": quote_id,
        "path": str(path),
        "status": status,
        "missing_information": list(dict.fromkeys(missing)),
        "download_url": f"/api/quotations/{quote_id}.pdf",
    }


def _drawing_ref(context):
    documents = context.get("documents") or []
    return ", ".join(document.get("name", "") for document in documents) or ""


def _engineering_table(context, styles):
    rows = [["Field", "Drawing value", "Source"]]
    overall = context.get("overall_dimensions") or []
    overall_text = " × ".join(f"{item['value_mm']} mm" for item in overall) if overall else ""
    overall_pages = sorted({str(item.get("page_number")) for item in overall if item.get("page_number")})
    rows.append([
        "Overall dimensions",
        overall_text,
        f"Page {', '.join(overall_pages)}" if overall_pages else "",
    ])
    for field, key in (
        ("Material", "material"),
        ("Tolerances", "tolerances"),
        ("Threads", "threads"),
        ("Standards", "standards"),
        ("Reference weight", "reference_weight"),
        ("Mechanical properties", "mechanical_properties"),
    ):
        values = context.get(key) or []
        if values:
            values_text = "; ".join(
                item.get("original_text") or item.get("value") or str(item)
                for item in values[:12]
            )
            pages = sorted({str(item.get("page_number")) for item in values if item.get("page_number")})
            rows.append([field, values_text, f"Page {', '.join(pages)}" if pages else ""])
        else:
            rows.append([field, "", ""])
    return _table(rows, styles, widths=[38 * mm, 98 * mm, 38 * mm], has_header=True)


def _cost_table(cost, quantity, missing, styles):
    rows = [["Cost item", "Value", "Verification"]]
    if quantity is not None:
        rows.append(["Quantity", str(quantity), "User provided"])
    for key, label in (
        ("material_cost", "Material"),
        ("setup_cost", "Setup"),
        ("machining_cost", "Machining"),
        ("finishing_cost", "Finishing"),
        ("overhead", "Overhead"),
        ("total_estimated_cost", "Total"),
        ("per_part", "Unit price"),
    ):
        if key in cost:
            rows.append([label, f"{cost.get('currency', '')} {cost[key]}".strip(), "Calculated from records"])
        else:
            rows.append([label, "", ""])
    if missing:
        rows.append(["Pending inputs", "; ".join(missing), "Required before calculation"])
    return _table(rows, styles, widths=[42 * mm, 82 * mm, 50 * mm], has_header=True)


def _table(rows, styles, widths, has_header=True):
    wrapped = []
    for r_idx, row in enumerate(rows):
        cell_style = styles["TableHeader"] if (has_header and r_idx == 0) else styles["Small"]
        wrapped.append([_paragraph(cell, cell_style) for cell in row])
    table = Table(wrapped, colWidths=widths, repeatRows=1 if has_header else 0)
    cmds = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9E4EC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if has_header:
        cmds.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#04233A")))
        cmds.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FBFD")]))
    table.setStyle(TableStyle(cmds))
    return table


def _kv_table(rows, styles, widths, label_cols=(0,)):
    wrapped = []
    for row in rows:
        wrapped.append([
            _paragraph(cell, styles["SmallBold"] if idx in label_cols else styles["Small"])
            for idx, cell in enumerate(row)
        ])
    table = Table(wrapped, colWidths=widths)
    cmds = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D9E4EC")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for col in label_cols:
        cmds.append(("BACKGROUND", (col, 0), (col, -1), colors.HexColor("#F1F6FA")))
    table.setStyle(TableStyle(cmds))
    return table
