"""Multi-Agent Engineering Intelligence Engine for 2D Technical Drawings.
Implements the 8 specialized agents:
- Extract Agent: Dimension and annotation parsing
- Features Agent: Geometric feature decomposition
- Feasibility Agent: DFM & Machining envelope check
- Material Agent: Alloy, density, and machinability lookup
- Process Agent: Step-by-step manufacturing routing
- Quality Agent: Metrology & inspection planning (CMM, gauges, indicators)
- Cost Agent: Cycle time and quotation costing
- Risk Agent: Tolerance stack-up and quality risk flags
Plus Copilot Agent for synthesized engineering insights.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any

from .cad_knowledge import (
    ISO_FIT_GUIDE,
    METRIC_COARSE_PITCH,
    classify_cad_geometry,
    explain_iso_fit,
    iso_2768_tolerance,
    recommend_instrument,
)
from .gdt import (
    analyze_datum_dofs,
    calculate_bonus_tolerance,
    extract_gdt_from_drawing_data,
)
from .projection import detect_projection_angle

# Standard materials catalog
STANDARD_MATERIALS: dict[str, dict[str, Any]] = {
    "mild steel": {"density_kg_mm3": 7.85e-6, "price_per_kg": 65.0, "category": "ferrous", "machinability": "High (70%)"},
    "carbon steel": {"density_kg_mm3": 7.85e-6, "price_per_kg": 72.0, "category": "ferrous", "machinability": "Medium (60%)"},
    "aluminium 6061": {"density_kg_mm3": 2.70e-6, "price_per_kg": 320.0, "category": "non-ferrous", "machinability": "Excellent (95%)"},
    "stainless steel 304": {"density_kg_mm3": 8.00e-6, "price_per_kg": 212.0, "category": "stainless", "machinability": "Fair (45%)"},
    "stainless steel 316": {"density_kg_mm3": 8.00e-6, "price_per_kg": 465.0, "category": "stainless", "machinability": "Difficult (38%)"},
    "brass": {"density_kg_mm3": 8.50e-6, "price_per_kg": 450.0, "category": "non-ferrous", "machinability": "Excellent (100%)"},
}

MATERIAL_ALIASES: dict[str, str] = {
    "mild steel": "mild steel",
    "is 2062": "mild steel",
    "is2062": "mild steel",
    "carbon steel": "carbon steel",
    "astm 1040": "carbon steel",
    "1040": "carbon steel",
    "en8": "carbon steel",
    "en 8": "carbon steel",
    "c45": "carbon steel",
    "aluminium": "aluminium 6061",
    "aluminum": "aluminium 6061",
    "6061": "aluminium 6061",
    "7075": "aluminium 6061",
    "al6061": "aluminium 6061",
    "ss 304": "stainless steel 304",
    "ss304": "stainless steel 304",
    "304": "stainless steel 304",
    "ss 316": "stainless steel 316",
    "ss316": "stainless steel 316",
    "316": "stainless steel 316",
    "stainless": "stainless steel 304",
    "brass": "brass",
}


def find_material(text: str) -> str:
    low = (text or "").lower()
    for alias, standard_name in MATERIAL_ALIASES.items():
        if re.search(r"\b" + re.escape(alias) + r"\b", low):
            return standard_name
    return "mild steel"  # default standard engineering steel


# 1. EXTRACT AGENT
def run_extract_agent(context: dict[str, Any]) -> dict[str, Any]:
    text = context.get("text", "")
    dims = context.get("dimensions", [])
    view_boxes = context.get("view_boxes", [])

    # Projection angle detection (1st Angle ISO vs 3rd Angle ANSI)
    projection_info = detect_projection_angle(text=text, view_boxes=view_boxes)

    # GD&T extraction
    gdt_callouts = extract_gdt_from_drawing_data(text, dimensions=dims)

    # ISO Fits & features extraction
    numeric_dims = [float(d["value"]) for d in dims if d.get("value") is not None and float(d["value"]) > 0]
    stock_l = max(numeric_dims) if numeric_dims else 100.0
    stock_w = sorted(numeric_dims)[-2] if len(numeric_dims) >= 2 else (stock_l * 0.6)
    stock_h = sorted(numeric_dims)[0] if len(numeric_dims) >= 3 else 20.0

    return {
        "status": "success",
        "projection": projection_info,
        "gdt_callouts": gdt_callouts,
        "estimated_envelope": {"length": round(stock_l, 2), "width": round(stock_w, 2), "height": round(stock_h, 2)},
        "dimension_count": len(dims),
        "raw_text_length": len(text),
    }


# 2. FEATURES AGENT
def run_features_agent(context: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    text = context.get("text", "")
    dims = context.get("dimensions", [])
    geom_class = classify_cad_geometry(text)

    features = []
    has_bore = False
    has_threads = False

    for d in dims:
        name = str(d.get("name", "")).lower()
        val = float(d.get("value", 0))
        if "bore" in name or "hole" in name or "dia" in name:
            has_bore = True
            features.append({"type": "cylindrical_bore", "dimension_mm": val, "name": d.get("name")})
        elif "slot" in name:
            features.append({"type": "milled_slot", "dimension_mm": val, "name": d.get("name")})
        elif "chamfer" in name:
            features.append({"type": "chamfer", "dimension_mm": val, "name": d.get("name")})

    if not features and dims:
        features.append({"type": "base_envelope", "dimension_mm": dims[0].get("value", 50)})

    return {
        "status": "success",
        "geometry_classification": geom_class,
        "features_detected": features,
        "has_bore": has_bore,
        "feature_count": len(features),
    }


# 3. FEASIBILITY AGENT
def run_feasibility_agent(context: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    extract = prior.get("extract", {})
    features_out = prior.get("features", {})
    envelope = extract.get("estimated_envelope", {"length": 100, "width": 60, "height": 20})
    geom_type = features_out.get("geometry_classification", {}).get("part_geometry_type", "prismatic_milled")

    checks = []
    # Machine envelope check
    max_dim = max(envelope["length"], envelope["width"], envelope["height"])
    if max_dim <= 400.0:
        checks.append({"item": "Machine Envelope", "status": "PASS", "details": f"Part max dimension {max_dim}mm fits standard CNC machine beds (<=500mm)."})
    else:
        checks.append({"item": "Machine Envelope", "status": "WARN", "details": f"Part max dimension {max_dim}mm requires large-bed CNC machine."})

    # Clamping & setup feasibility
    if geom_type == "rotational_turned":
        checks.append({"item": "Clamping Setup", "status": "PASS", "details": "Rotational geometry suitable for 3-jaw chuck lathe clamping."})
    elif geom_type == "hybrid_mill_turn":
        checks.append({"item": "Clamping Setup", "status": "PASS", "details": "Mill-Turn live tooling or 2-operation fixture required."})
    else:
        checks.append({"item": "Clamping Setup", "status": "PASS", "details": "Prismatic block suitable for standard CNC vise/fixture."})

    return {
        "status": "success",
        "is_feasible": True,
        "recommended_machine": "CNC Lathe / Turning Center" if geom_type == "rotational_turned" else "3-Axis / 4-Axis CNC Milling Center",
        "checks": checks,
    }


# 4. MATERIAL AGENT
def run_material_agent(context: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    text = context.get("text", "")
    mat_name = find_material(text)
    mat_info = STANDARD_MATERIALS.get(mat_name, STANDARD_MATERIALS["mild steel"])
    extract = prior.get("extract", {})
    env = extract.get("estimated_envelope", {"length": 100, "width": 60, "height": 20})

    # Calculate raw stock volume and mass
    volume_mm3 = env["length"] * env["width"] * env["height"]
    mass_kg = round(volume_mm3 * mat_info["density_kg_mm3"], 3)
    raw_material_cost = round(mass_kg * mat_info["price_per_kg"], 2)

    return {
        "status": "success",
        "material_name": mat_name.title(),
        "density_kg_mm3": mat_info["density_kg_mm3"],
        "price_per_kg_inr": mat_info["price_per_kg"],
        "machinability": mat_info["machinability"],
        "calculated_stock_mass_kg": mass_kg,
        "raw_material_cost_inr": raw_material_cost,
    }


# 5. PROCESS AGENT
def run_process_agent(context: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    features_out = prior.get("features", {})
    geom_type = features_out.get("geometry_classification", {}).get("part_geometry_type", "prismatic_milled")

    ops = []
    op_num = 10
    ops.append({"op_num": op_num, "name": "Raw Material Sawing / Stock Prep", "machine": "Bandsaw", "time_min": 10})
    op_num += 10

    if geom_type == "rotational_turned":
        ops.append({"op_num": op_num, "name": "Facing & Center Drilling", "machine": "CNC Turning Center", "time_min": 8})
        op_num += 10
        ops.append({"op_num": op_num, "name": "Rough & Finish Turning OD", "machine": "CNC Turning Center", "time_min": 15})
        op_num += 10
        if features_out.get("has_bore"):
            ops.append({"op_num": op_num, "name": "Drilling & Precision Boring ID", "machine": "CNC Turning Center", "time_min": 18})
            op_num += 10
    elif geom_type == "hybrid_mill_turn":
        ops.append({"op_num": op_num, "name": "CNC Turning OD & Facing", "machine": "CNC Mill-Turn", "time_min": 15})
        op_num += 10
        ops.append({"op_num": op_num, "name": "Live-Tool Milling Flats/Slots", "machine": "CNC Mill-Turn", "time_min": 12})
        op_num += 10
    else:  # prismatic
        ops.append({"op_num": op_num, "name": "Face Milling Top & Datum Surfaces", "machine": "3-Axis CNC Mill", "time_min": 12})
        op_num += 10
        ops.append({"op_num": op_num, "name": "Profile / Pocket Milling", "machine": "3-Axis CNC Mill", "time_min": 20})
        op_num += 10
        if features_out.get("has_bore"):
            ops.append({"op_num": op_num, "name": "Drilling & Reaming Holes", "machine": "3-Axis CNC Mill", "time_min": 15})
            op_num += 10

    ops.append({"op_num": op_num, "name": "Deburring & Chamfer Inspection", "machine": "Deburring Station", "time_min": 8})
    op_num += 10
    ops.append({"op_num": op_num, "name": "Final Metrology & Cleaning", "machine": "QA / Inspection Bench", "time_min": 10})

    total_time = sum(o["time_min"] for o in ops)
    return {
        "status": "success",
        "operations": ops,
        "total_cycle_time_minutes": total_time,
        "setup_count": 2,
    }


# 6. QUALITY AGENT
def run_quality_agent(context: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    extract = prior.get("extract", {})
    gdt_callouts = extract.get("gdt_callouts", [])
    dims = context.get("dimensions", [])

    metrology_plan = []
    for d in dims:
        val = float(d.get("value", 0))
        instrument = recommend_instrument(feature_name=d.get("name", ""), tolerance_mm=0.05)
        metrology_plan.append({
            "feature": d.get("name", "Dimension"),
            "nominal_mm": val,
            "recommended_instrument": instrument,
        })

    # GD&T datum analysis
    datums = ["A", "B", "C"]
    datum_analysis = analyze_datum_dofs(datums)

    return {
        "status": "success",
        "metrology_items": metrology_plan[:8],
        "gdt_inspection_count": len(gdt_callouts),
        "datum_reference_frame": datum_analysis,
    }


# 7. COST AGENT
def run_cost_agent(context: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    mat_out = prior.get("material", {})
    proc_out = prior.get("process", {})

    raw_mat_cost = mat_out.get("raw_material_cost_inr", 150.0)
    cycle_time_min = proc_out.get("total_cycle_time_minutes", 60)
    machine_rate_per_hr = 1200.0  # INR / hr
    machining_cost = round((cycle_time_min / 60.0) * machine_rate_per_hr, 2)
    setup_cost = 800.0  # 2 setups @ 400 INR
    overhead = round((raw_mat_cost + machining_cost) * 0.15, 2)
    unit_cost = round(raw_mat_cost + machining_cost + setup_cost + overhead, 2)

    return {
        "status": "success",
        "currency": "INR",
        "raw_material_cost": raw_mat_cost,
        "machining_cost": machining_cost,
        "setup_cost": setup_cost,
        "overhead_cost": overhead,
        "total_estimated_unit_cost": unit_cost,
        "batch_breakdown": {
            "batch_1_unit": unit_cost,
            "batch_10_units": round(unit_cost * 0.85, 2),
            "batch_50_units": round(unit_cost * 0.70, 2),
            "batch_100_units": round(unit_cost * 0.60, 2),
        },
    }


# 8. RISK AGENT
def run_risk_agent(context: dict[str, Any], prior: dict[str, Any]) -> dict[str, Any]:
    extract = prior.get("extract", {})
    gdt_callouts = extract.get("gdt_callouts", [])
    risks = []

    if len(gdt_callouts) > 0:
        risks.append({
            "category": "GD&T Tolerance Stack-Up",
            "severity": "Medium",
            "mitigation": "Verify datum A|B|C fixture seating on CMM before finish boring.",
        })

    risks.append({
        "category": "Tool Wear on Tight Tolerances",
        "severity": "Low",
        "mitigation": "Use coated carbide inserts and 100% Go/No-Go plug gauge check on bores.",
    })

    return {
        "status": "success",
        "risk_count": len(risks),
        "risks": risks,
    }


# COPILOT AGENT
def run_copilot_agent(context: dict[str, Any], prior: dict[str, Any]) -> str:
    proj = prior.get("extract", {}).get("projection", {})
    mat = prior.get("material", {}).get("material_name", "Mild Steel")
    proc = prior.get("process", {})
    cost = prior.get("cost", {})
    gdt = prior.get("extract", {}).get("gdt_callouts", [])

    return (
        f"**Engineering Review Synthesis:**\n"
        f"- **Projection Standard:** {proj.get('name', '1st Angle')} ({proj.get('standard', 'ISO Standard')}) — {proj.get('symbol_description', '')}\n"
        f"- **Material & Stock:** {mat}, estimated raw stock mass {prior.get('material', {}).get('calculated_stock_mass_kg', 0.5)} kg\n"
        f"- **Process Operations:** {len(proc.get('operations', []))} operations, estimated cycle time {proc.get('total_cycle_time_minutes', 0)} mins\n"
        f"- **GD&T Controls:** {len(gdt)} feature control frames detected\n"
        f"- **Cost Estimate:** ₹{cost.get('total_estimated_unit_cost', 0):,.2f} INR per unit (batch discounts available)"
    )
