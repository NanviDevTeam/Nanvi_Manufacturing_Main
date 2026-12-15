"""Unified 5-Format Quotation Template Registry."""
from __future__ import annotations

from typing import Any

from .format_01 import (
    calculate_format_01,
    get_blank_inputs as f1_blank,
    get_reference_sample_inputs as f1_sample,
)
from .formats_02_to_05 import (
    calculate_format_02,
    calculate_format_03,
    calculate_format_04,
    calculate_format_05,
    get_format_02_blank,
    get_format_02_sample,
    get_format_03_blank,
    get_format_03_sample,
    get_format_04_blank,
    get_format_04_sample,
    get_format_05_blank,
    get_format_05_sample,
)

FORMAT_REGISTRY: list[dict[str, Any]] = [
    {
        "format_id": "format_01",
        "code": "Format 01",
        "name": "GUIC Cost Work Sheet – Machining Part Quotation",
        "short_name": "GUIC Machining Part",
        "status": "active",
        "description": (
            "Full 5-section machining quotation (Material Cost, Process Cost, Internal Transportation, "
            "Returnable Bin Packing, Other Overheads & Profit + Bought-Out Assembly) verified against "
            "NSK Automotive Ø83.3 Alternator Pulley-Assembly."
        ),
        "sections": [
            "A. Material Cost (Bar/Forging Weight & Scrap Recovery)",
            "B. Process Cost (Timed CNC/VMC MHR + Outsourced Ops)",
            "C. Transportation Cost (Internal Trip & Forwarding)",
            "D. Packing Cost (Returnable Bins & Packing Items)",
            "E. Other Cost (ICC, Admin, OH, Rejection, Profit & Assembly)",
        ],
        "supports_excel": True,
        "supports_pdf": True,
    },
    {
        "format_id": "format_02",
        "code": "Format 02",
        "name": "OEM Tier-1 Cost Breakdown Sheet (CBD)",
        "short_name": "Tier-1 OEM CBD",
        "status": "active",
        "description": (
            "Automotive Tier-1 open-book Cost Breakdown (CBD) template for stamped, welded, and machined "
            "assemblies covering gross/net blank yield, press crew conversion, bought-out hardware, "
            "die tooling amortization, SG&A, Ex-Works, and delivered price."
        ),
        "sections": [
            "A. Direct Raw Material (Gross Slug vs. Net Weight & Scrap Credit)",
            "B. Press / Welding Conversion Cost (Machine Tonnage + Crew MHR)",
            "C. Bought-Out Hardware & Sub-Components (BIP)",
            "D. Tooling CapEx & Piece-Price Amortization",
            "E. Rejection, Plant OH, SG&A, Margin & Delivered Freight",
        ],
        "supports_excel": True,
        "supports_pdf": True,
    },
    {
        "format_id": "format_03",
        "code": "Format 03",
        "name": "Sheet Metal Laser Cutting, Bending & Fabrication",
        "short_name": "Laser & Sheet Fab",
        "status": "active",
        "description": (
            "Fabrication & sheet metal job-shop quotation sheet modeling sheet thickness, nesting "
            "utilization %, laser cut perimeter & pierce time, assist gas (N2/O2), CNC press-brake bends, "
            "PEM hardware, powder coating, and batch setup amortization."
        ),
        "sections": [
            "A. Sheet Metal Gauge & Nesting Utilization Yield",
            "B. Fiber Laser Profiling & Assist Gas Consumption",
            "C. CNC Bending, Welding, Hardware & Surface Coating",
            "D. Batch Setup Amortization, Rejection, Margin & Packaging",
        ],
        "supports_excel": True,
        "supports_pdf": True,
    },
    {
        "format_id": "format_04",
        "code": "Format 04",
        "name": "Die Casting (HPDC) / Forging + Finish CNC",
        "short_name": "Casting & Forging",
        "status": "active",
        "description": (
            "Foundry casting & closed-die forging quotation template tracking net casting weight, "
            "runner/overflow/flash yield, multi-cavity shot cycle rate, T6 heat treatment, finish CNC "
            "machining, leak testing, and H13 die mold amortization."
        ),
        "sections": [
            "A. Alloy / Billet Melt, Runner Yield & Melting Loss",
            "B. HPDC / Forging Press Shot Cycle & Furnace Holding",
            "C. Trimming, Shot Blast, Heat Treat & Finish CNC Ops",
            "D. Die Mold NRE Tooling Amortization & Commercial Summary",
        ],
        "supports_excel": True,
        "supports_pdf": True,
    },
    {
        "format_id": "format_05",
        "code": "Format 05",
        "name": "Commercial Multi-Tier Volume-Break RFQ (MOQ Matrix)",
        "short_name": "Volume-Break RFQ",
        "status": "active",
        "description": (
            "Customer-facing commercial RFQ quote matrix across 5 production quantity tiers "
            "(Prototype, Pilot, Production, Blanket, High-Volume OEM) with Incoterms, lead times, "
            "one-time NRE setup amortization, and batch-efficiency discounts."
        ),
        "sections": [
            "Commercial Header (Incoterms, Lead Time, Payment & Validity)",
            "A. Baseline 1-pc Recurring Cost (Material, CNC, Surface, QA)",
            "B. One-Time NRE Charges (CAM, Custom Fixture, FAI/PPAP)",
            "C. Multi-Tier Quantity Break Matrix & Lot Totals",
        ],
        "supports_excel": True,
        "supports_pdf": True,
    },
]

_FORMAT_HANDLERS = {
    "format_01": (calculate_format_01, f1_blank, f1_sample),
    "format_02": (calculate_format_02, get_format_02_blank, get_format_02_sample),
    "format_03": (calculate_format_03, get_format_03_blank, get_format_03_sample),
    "format_04": (calculate_format_04, get_format_04_blank, get_format_04_sample),
    "format_05": (calculate_format_05, get_format_05_blank, get_format_05_sample),
}


def list_formats() -> list[dict[str, Any]]:
    return FORMAT_REGISTRY


def get_format_meta(format_id: str) -> dict[str, Any] | None:
    for item in FORMAT_REGISTRY:
        if item["format_id"] == format_id:
            return item
    return None


def get_starter_inputs(format_id: str, preset: str = "blank") -> dict[str, Any]:
    handler = _FORMAT_HANDLERS.get(format_id)
    if not handler:
        raise ValueError(f"Unknown quotation format '{format_id}'.")
    _, blank_fn, sample_fn = handler
    return sample_fn() if preset == "sample" else blank_fn()


def calculate_for_format(format_id: str, inputs: dict[str, Any]) -> dict[str, Any]:
    handler = _FORMAT_HANDLERS.get(format_id)
    if not handler:
        raise ValueError(f"Unknown quotation format '{format_id}'.")
    calc_fn, _, _ = handler
    return calc_fn(inputs)
