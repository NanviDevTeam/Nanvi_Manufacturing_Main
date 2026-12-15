"""Automated Manufacturing Quotation and Metrology Report Generator.
Produces structured cost breakdowns and generates professional PDF quotations.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path
import sys
from typing import Any
import uuid

# Attempt to include site-packages from nanvi_llm_orct if reportlab is not yet in sys.path
try:
    import reportlab
except ImportError:
    candidate = Path(__file__).resolve().parents[5] / "nanvi_llm_orct" / "nanvi_llm_orct" / "backend" / "venv" / "Lib" / "site-packages"
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.append(str(candidate))


def generate_manufacturing_quote(
    context: dict[str, Any],
    agent_results: dict[str, Any] | None = None,
    customer_name: str = "Engineering Client",
    quantity: int = 10,
    part_name: str = "Machined Component",
) -> dict[str, Any]:
    """Calculate commercial quotation for CNC machining & quality inspection."""
    res = agent_results or {}
    cost_data = res.get("cost", {})
    mat_data = res.get("material", {})
    proc_data = res.get("process", {})
    extract_data = res.get("extract", {})

    quote_id = f"NV-Q-{dt.datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"

    unit_raw_mat = float(cost_data.get("raw_material_cost") or cost_data.get("raw_material_per_unit") or 120.0)
    unit_machining = float(cost_data.get("machining_cost") or cost_data.get("machining_per_unit") or 350.0)
    setup_cost_total = float(cost_data.get("setup_cost") or 800.0)
    overhead = float(cost_data.get("overhead_cost") or cost_data.get("quality_and_overhead_per_unit") or 70.0)

    # Unit cost amortizing setup across batch quantity
    effective_unit_setup = round(setup_cost_total / max(1, quantity), 2)
    unit_price = round(unit_raw_mat + unit_machining + effective_unit_setup + overhead, 2)
    batch_total = round(unit_price * quantity, 2)

    return {
        "quote_id": quote_id,
        "date": dt.datetime.now().strftime("%Y-%m-%d"),
        "valid_until": (dt.datetime.now() + dt.timedelta(days=30)).strftime("%Y-%m-%d"),
        "customer_name": customer_name,
        "part_name": part_name,
        "quantity": quantity,
        "currency": "INR",
        "breakdown": {
            "raw_material_per_unit": unit_raw_mat,
            "machining_per_unit": unit_machining,
            "amortized_setup_per_unit": effective_unit_setup,
            "quality_and_overhead_per_unit": overhead,
            "total_unit_price": unit_price,
            "batch_total_price": batch_total,
        },
        "material_spec": mat_data.get("material_name", "Mild Steel"),
        "operations": proc_data.get("operations", []),
        "projection": extract_data.get("projection", {}).get("name", "1st Angle (ISO)"),
    }


def export_quotation_pdf(quote_data: dict[str, Any], output_path: str | Path) -> Path:
    """Generate a high-quality PDF quotation report using PyMuPDF (or ReportLab fallback)."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)  # A4 standard

        # 1. Header Banner
        page.draw_rect(pymupdf.Rect(0, 0, 595, 75), color=None, fill=(0.10, 0.22, 0.38))
        page.insert_text((35, 42), "NANVI MANUFACTURING AI", fontsize=18, color=(1, 1, 1))
        page.insert_text((35, 62), "Commercial Quotation & Cost Breakdown Report", fontsize=10.5, color=(0.82, 0.88, 0.95))

        # 2. Metadata Box
        qid = quote_data.get("quote_id", "NV-QUOTE")
        qdate = quote_data.get("date", dt.datetime.now().strftime("%Y-%m-%d"))
        pname = str(quote_data.get("part_name", "Machined Part"))[:45]
        mat = str(quote_data.get("material_spec", "Carbon Steel"))[:45]
        qty = int(quote_data.get("quantity", 10))
        cust = str(quote_data.get("customer_name", "Valued Client"))[:35]

        page.draw_rect(pymupdf.Rect(35, 90, 560, 175), color=(0.80, 0.85, 0.92), fill=(0.96, 0.97, 0.99))
        page.insert_text((50, 110), f"Quote ID: {qid}", fontsize=9.5, color=(0.15, 0.20, 0.25))
        page.insert_text((330, 110), f"Date: {qdate}", fontsize=9.5, color=(0.15, 0.20, 0.25))
        page.insert_text((50, 130), f"Customer: {cust}", fontsize=9.5, color=(0.15, 0.20, 0.25))
        page.insert_text((330, 130), f"Batch Quantity: {qty} Units", fontsize=9.5, color=(0.15, 0.20, 0.25))
        page.insert_text((50, 150), f"Part Name: {pname}", fontsize=9.5, color=(0.15, 0.20, 0.25))
        page.insert_text((330, 150), f"Material: {mat}", fontsize=9.5, color=(0.15, 0.20, 0.25))

        # 3. Cost Breakdown Table
        y = 195
        page.insert_text((35, y), "Cost Breakdown & Pricing Structure", fontsize=12, color=(0.12, 0.24, 0.42))
        y += 10
        page.draw_rect(pymupdf.Rect(35, y, 560, y + 24), color=None, fill=(0.16, 0.41, 0.68))
        page.insert_text((45, y + 16), "Cost Element", fontsize=9.5, color=(1, 1, 1))
        page.insert_text((320, y + 16), "Unit Price (INR)", fontsize=9.5, color=(1, 1, 1))
        page.insert_text((440, y + 16), f"Batch Total ({qty}x Units)", fontsize=9.5, color=(1, 1, 1))

        bd = quote_data.get("breakdown") or {}
        raw_u = float(bd.get("raw_material_per_unit", 120.0))
        mach_u = float(bd.get("machining_per_unit", 350.0))
        setup_u = float(bd.get("amortized_setup_per_unit", 80.0))
        over_u = float(bd.get("quality_and_overhead_per_unit", 70.0))
        tot_u = float(bd.get("total_unit_price", raw_u + mach_u + setup_u + over_u))
        tot_b = float(bd.get("batch_total_price", tot_u * qty))

        rows = [
            ("Raw Stock Material Cost", f"{raw_u:,.2f}", f"{raw_u * qty:,.2f}"),
            ("CNC Machining & Tooling", f"{mach_u:,.2f}", f"{mach_u * qty:,.2f}"),
            ("Amortized Setup & Fixturing", f"{setup_u:,.2f}", f"{setup_u * qty:,.2f}"),
            ("Quality Inspection (CMM & Metrology)", f"{over_u:,.2f}", f"{over_u * qty:,.2f}"),
            ("Total Commercial Price", f"{tot_u:,.2f}", f"{tot_b:,.2f}"),
        ]
        y += 24
        for i, (item, u_cost, b_cost) in enumerate(rows):
            is_last = (i == len(rows) - 1)
            bg = (0.92, 0.95, 0.98) if is_last else ((0.98, 0.98, 0.99) if i % 2 == 1 else (1, 1, 1))
            page.draw_rect(pymupdf.Rect(35, y, 560, y + 23), color=(0.85, 0.88, 0.92), fill=bg)
            page.insert_text((45, y + 15), item, fontsize=9.5, color=(0.08, 0.22, 0.45) if is_last else (0.2, 0.2, 0.2))
            page.insert_text((320, y + 15), f"Rs. {u_cost}", fontsize=9.5, color=(0.08, 0.22, 0.45) if is_last else (0.2, 0.2, 0.2))
            page.insert_text((440, y + 15), f"Rs. {b_cost}", fontsize=9.5, color=(0.08, 0.22, 0.45) if is_last else (0.2, 0.2, 0.2))
            y += 23

        # 4. Manufacturing Process Operations Table
        ops = quote_data.get("operations") or []
        if ops:
            y += 25
            page.insert_text((35, y), "Planned Manufacturing Operations Routing", fontsize=12, color=(0.12, 0.24, 0.42))
            y += 10
            page.draw_rect(pymupdf.Rect(35, y, 560, y + 22), color=None, fill=(0.30, 0.35, 0.42))
            page.insert_text((45, y + 15), "Op #", fontsize=9, color=(1, 1, 1))
            page.insert_text((95, y + 15), "Operation Description", fontsize=9, color=(1, 1, 1))
            page.insert_text((350, y + 15), "Machine Tool", fontsize=9, color=(1, 1, 1))
            page.insert_text((490, y + 15), "Cycle Time", fontsize=9, color=(1, 1, 1))
            y += 22

            for i, op in enumerate(ops):
                bg = (0.98, 0.98, 0.99) if i % 2 == 1 else (1, 1, 1)
                page.draw_rect(pymupdf.Rect(35, y, 560, y + 20), color=(0.88, 0.90, 0.93), fill=bg)
                page.insert_text((45, y + 14), str(op.get("op_num", i + 1)), fontsize=8.5, color=(0.2, 0.2, 0.2))
                page.insert_text((95, y + 14), str(op.get("name", ""))[:45], fontsize=8.5, color=(0.2, 0.2, 0.2))
                page.insert_text((350, y + 14), str(op.get("machine", ""))[:25], fontsize=8.5, color=(0.2, 0.2, 0.2))
                page.insert_text((490, y + 14), f"{op.get('time_min', 0)} min", fontsize=8.5, color=(0.2, 0.2, 0.2))
                y += 20

        # 5. Footer Notes
        y += 25
        page.draw_rect(pymupdf.Rect(35, y, 560, y + 55), color=(0.88, 0.90, 0.93), fill=(0.98, 0.98, 0.99))
        page.insert_text((45, y + 18), "Commercial Terms & Manufacturing Notes:", fontsize=9, color=(0.2, 0.2, 0.2))
        page.insert_text((45, y + 33), "1. Price includes raw material, CNC programming, tooling, and 100% CMM dimensional inspection.", fontsize=8, color=(0.4, 0.4, 0.4))
        page.insert_text((45, y + 46), f"2. Quotation is valid for 30 calendar days from issue date ({qdate}). Standard ISO 2768 tolerances apply.", fontsize=8, color=(0.4, 0.4, 0.4))

        doc.save(str(out_file))
        doc.close()
        return out_file

    except Exception:
        # Fallback to HTML if PDF engine is unavailable
        html_file = out_file.with_suffix(".html")
        html_file.write_text(f"""<!DOCTYPE html>
<html>
<head><title>Quotation {quote_data.get('quote_id')}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; padding: 30px; }}
h1 {{ color: #1a365d; }}
table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
th, td {{ border: 1px solid #cbd5e0; padding: 8px 12px; text-align: left; }}
th {{ background: #2b6cb0; color: white; }}
.total {{ background: #edf2f7; font-weight: bold; }}
</style>
</head>
<body>
<h1>Nanvi Engineering Intelligence Quotation</h1>
<p><strong>Quote ID:</strong> {quote_data.get('quote_id')} | <strong>Customer:</strong> {quote_data.get('customer_name')}</p>
<p><strong>Part:</strong> {quote_data.get('part_name')} | <strong>Batch:</strong> {quote_data.get('quantity')} units</p>
<p><strong>Material:</strong> {quote_data.get('material_spec')}</p>
<h3>Pricing Summary</h3>
<table>
<tr><th>Item</th><th>Unit Price</th><th>Batch Total</th></tr>
<tr><td>Raw Material</td><td>Rs. {quote_data.get('breakdown', {}).get('raw_material_per_unit', 0):,.2f}</td><td>Rs. {quote_data.get('breakdown', {}).get('raw_material_per_unit', 0) * quote_data.get('quantity', 1):,.2f}</td></tr>
<tr><td>Machining</td><td>Rs. {quote_data.get('breakdown', {}).get('machining_per_unit', 0):,.2f}</td><td>Rs. {quote_data.get('breakdown', {}).get('machining_per_unit', 0) * quote_data.get('quantity', 1):,.2f}</td></tr>
<tr class="total"><td>Total Commercial Price</td><td>Rs. {quote_data.get('breakdown', {}).get('total_unit_price', 0):,.2f}</td><td>Rs. {quote_data.get('breakdown', {}).get('batch_total_price', 0):,.2f}</td></tr>
</table>
</body></html>""", encoding="utf-8")
        return html_file
