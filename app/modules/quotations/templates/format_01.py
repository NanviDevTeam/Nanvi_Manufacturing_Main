"""Format 01 Calculation Engine: GUIC Cost Work Sheet - Machining Part Quotation.

Verified against the reference worksheet:
NSK Automotive - Ø83.3 ALTERNATOR PULLEY-ASSEMBLY (I83806B4359-EXA, 06.04.2026).
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any

from ..schemas import GuicQuotationInput


def _r2(val: float) -> float:
    return round(float(val) + 1e-12, 2) if val >= 0 else round(float(val) - 1e-12, 2)


def get_reference_sample_inputs() -> dict[str, Any]:
    """Return exact inputs from the NSK Ø83.3 Alternator Pulley-Assembly reference sheet."""
    return {
        "header": {
            "part_name": "Ø83.3 ALTERNATOR PULLEY-ASSEMBLY",
            "part_number": "I83806B4359-EXA",
            "sop": "IMMEDIATE",
            "volume_annum": 600,
            "supplier_name": "NSK AUTOMOTIVE",
            "customer_name": "NSK AUTOMOTIVE",
            "quotation_date": "06.04.2026",
            "notes": "",
        },
        "material": {
            "rm_spec_grade": "EN8D",
            "landed_price_per_kg": 70.00,
            "scrap_rate_per_kg": 24.00,
            "input_dia_mm": 110.00,
            "input_length_mm": 35.00,
            "material_density_g_cm3": 7.85,
            "pi_constant": 3.14,
            "input_weight_override_kg": None,
            "finish_weight_kg": 1.85,
            "scrap_ratio_pct": 80.0,
        },
        "operations": [
            {"id": "op1", "operation": "CNC #05", "machine": "BAND SAW", "mhr": 180.00, "process_description": "CUTTING", "mode": "timed", "nett_ct_secs": 750.00, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op2", "operation": "CNC #06", "machine": "CNC LATHE", "mhr": 180.00, "process_description": "CNC TURNING FACE 1 PRE M/C", "mode": "timed", "nett_ct_secs": 300.00, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op3", "operation": "CNC #07", "machine": "CNC LATHE", "mhr": 180.00, "process_description": "CNC TURNING FACE 2 PRE M/C", "mode": "timed", "nett_ct_secs": 300.00, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op4", "operation": "CNC #10", "machine": "CNC LATHE", "mhr": 180.00, "process_description": "CNC TURNING FACE 1", "mode": "timed", "nett_ct_secs": 600.00, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op5", "operation": "CNC #20", "machine": "CNC LATHE", "mhr": 180.00, "process_description": "CNC TURNING FACE 2", "mode": "timed", "nett_ct_secs": 600.00, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op6", "operation": "CNC #30", "machine": "CNC LATHE", "mhr": 180.00, "process_description": "OD GROOVE PROFILE", "mode": "timed", "nett_ct_secs": 1500.00, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op7", "operation": "VMC #40", "machine": "VMC", "mhr": 350.00, "process_description": '3/8"x 5/8 SCREW AND THREAD FORMING', "mode": "fixed", "nett_ct_secs": None, "et_ratio_pct": None, "manual_cost_pc": 50.00},
            {"id": "op8", "operation": "CNC #50", "machine": "CNC LATHE", "mhr": 180.00, "process_description": "ID TAPER BORING", "mode": "timed", "nett_ct_secs": 600.00, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op9", "operation": "CNC #60", "machine": "outsource", "mhr": None, "process_description": "BALANCING", "mode": "fixed", "nett_ct_secs": None, "et_ratio_pct": None, "manual_cost_pc": 500.00},
            {"id": "op10", "operation": "PLATING", "machine": "O/S", "mhr": None, "process_description": "ZINC TV COATING", "mode": "fixed", "nett_ct_secs": None, "et_ratio_pct": None, "manual_cost_pc": 92.50},
        ],
        "transportation": {
            "no_of_pcs": 50,
            "distance_km": 150.00,
            "mileage_km_per_ltr": 4.00,
            "fuel_cost_per_ltr": 95.00,
            "exp_per_trip": 3000.00,
            "driver_wages": 800.00,
            "depreciation_cost": 240.00,
            "maintenance_cost": 404.00,
            "toll_fee": 300.00,
            "profit_on_trip_pct": 10.0,
        },
        "packing": {
            "bin_l_mm": 360,
            "bin_w_mm": 260,
            "bin_h_mm": 175,
            "part_l_mm": 28.00,
            "part_w_mm": 155.00,
            "part_h_mm": 155.00,
            "part_no_of_pcs_override": None,
            "bin_capacity_pcs_or_wt_override": None,
            "price_per_bin": 400,
            "bins_reqd": 100,
            "assumed_bin_life_years": 1,
            "annual_vol": 30000,
            "include_bin_amortization_in_packing": False,
            "packing_items": [
                {"id": "pk1", "item_name": "Plastic Bin& PACKING MATERIAL", "price_pc": 30.00, "qty": 1},
                {"id": "pk2", "item_name": "RP OIL", "price_pc": 0.0, "qty": 1},
                {"id": "pk3", "item_name": "Identification tag", "price_pc": 2.00, "qty": 1},
            ],
        },
        "other": {
            "icc_pct": 2.5,
            "admin_pct": 2.5,
            "oh_pct": 5.0,
            "rejection_pct": 2.0,
            "profit_pct": 10.0,
            "taper_lock_bush_label": "TAPER LOCK BUSH",
            "taper_lock_bush_cost": 1141.51,
        },
    }


def get_blank_inputs() -> dict[str, Any]:
    """Return clean starter inputs for a new Format 01 quotation."""
    return {
        "header": {
            "part_name": "",
            "part_number": "",
            "sop": "IMMEDIATE",
            "volume_annum": 600,
            "supplier_name": "NSK AUTOMOTIVE",
            "customer_name": "",
            "quotation_date": dt.date.today().strftime("%d.%m.%Y"),
            "notes": "",
        },
        "material": {
            "rm_spec_grade": "EN8D",
            "landed_price_per_kg": 70.0,
            "scrap_rate_per_kg": 24.0,
            "input_dia_mm": 100.0,
            "input_length_mm": 35.0,
            "material_density_g_cm3": 7.85,
            "pi_constant": 3.14,
            "input_weight_override_kg": None,
            "finish_weight_kg": 1.5,
            "scrap_ratio_pct": 80.0,
        },
        "operations": [
            {"id": "op1", "operation": "CNC #05", "machine": "BAND SAW", "mhr": 180.0, "process_description": "CUTTING", "mode": "timed", "nett_ct_secs": 300.0, "et_ratio_pct": 50.0, "manual_cost_pc": None},
            {"id": "op2", "operation": "CNC #10", "machine": "CNC LATHE", "mhr": 180.0, "process_description": "CNC TURNING FACE 1", "mode": "timed", "nett_ct_secs": 450.0, "et_ratio_pct": 50.0, "manual_cost_pc": None},
        ],
        "transportation": {
            "no_of_pcs": 50,
            "distance_km": 150.0,
            "mileage_km_per_ltr": 4.0,
            "fuel_cost_per_ltr": 95.0,
            "exp_per_trip": 3000.0,
            "driver_wages": 800.0,
            "depreciation_cost": 240.0,
            "maintenance_cost": 404.0,
            "toll_fee": 300.0,
            "profit_on_trip_pct": 10.0,
        },
        "packing": {
            "bin_l_mm": 360,
            "bin_w_mm": 260,
            "bin_h_mm": 175,
            "part_l_mm": 35.0,
            "part_w_mm": 100.0,
            "part_h_mm": 100.0,
            "part_no_of_pcs_override": None,
            "bin_capacity_pcs_or_wt_override": None,
            "price_per_bin": 400.0,
            "bins_reqd": 100.0,
            "assumed_bin_life_years": 1.0,
            "annual_vol": 30000.0,
            "include_bin_amortization_in_packing": False,
            "packing_items": [
                {"id": "pk1", "item_name": "Plastic Bin& PACKING MATERIAL", "price_pc": 30.0, "qty": 1},
                {"id": "pk2", "item_name": "RP OIL", "price_pc": 0.0, "qty": 1},
                {"id": "pk3", "item_name": "Identification tag", "price_pc": 2.0, "qty": 1},
            ],
        },
        "other": {
            "icc_pct": 2.5,
            "admin_pct": 2.5,
            "oh_pct": 5.0,
            "rejection_pct": 2.0,
            "profit_pct": 10.0,
            "taper_lock_bush_label": "TAPER LOCK BUSH",
            "taper_lock_bush_cost": 0.0,
        },
    }


_CUSTOM_BASIS_LABELS = {
    "fixed_pc": "Fixed / pc",
    "rate_qty": "Rate x Qty",
    "lump_sum": "Lump Sum / Qty",
    "pct_rm": "% of Material (A)",
    "pct_proc": "% of Process (B)",
    "pct_rm_proc": "% of RM + Process",
}


def _next_section_code(index: int) -> str:
    """Return F, G, ..., Z, F1, ... for custom section index."""
    code_ord = ord("F") + index
    return chr(code_ord) if code_ord <= ord("Z") else f"S{index + 1}"


def calculate_format_01(raw_inputs: dict[str, Any]) -> dict[str, Any]:
    """Execute Format 01 (GUIC Cost Work Sheet) calculations with full Excel precision."""
    model = GuicQuotationInput.model_validate(raw_inputs or {})
    hdr = model.header
    mat = model.material
    tr = model.transportation
    pk = model.packing
    oth = model.other

    # ── A. MATERIAL COST ──────────────────────────────────────────────────────
    if mat.input_weight_override_kg is not None and mat.input_weight_override_kg > 0:
        input_weight_raw = float(mat.input_weight_override_kg)
        input_weight_auto = False
    else:
        # GUIC Excel uses 3.14 * (D/2)^2 * L * density / 1,000,000
        radius_mm = mat.input_dia_mm / 2.0
        input_weight_raw = (
            mat.pi_constant * (radius_mm ** 2) * mat.input_length_mm * mat.material_density_g_cm3
        ) / 1_000_000.0
        input_weight_auto = True

    input_rm_cost_raw = input_weight_raw * mat.landed_price_per_kg
    scrap_weight_raw = max(0.0, input_weight_raw - mat.finish_weight_kg)
    scrap_cost_raw = scrap_weight_raw * mat.scrap_rate_per_kg * (mat.scrap_ratio_pct / 100.0)
    total_material_a_raw = input_rm_cost_raw - scrap_cost_raw

    # ── B. PROCESS COST ───────────────────────────────────────────────────────
    ops_out: list[dict[str, Any]] = []
    total_process_b_raw = 0.0
    for idx, op in enumerate(model.operations):
        if op.mode == "timed":
            nett_ct = float(op.nett_ct_secs or 0.0)
            et_pct = float(op.et_ratio_pct or 0.0)
            mhr_val = float(op.mhr or 0.0)
            gross_ct = nett_ct * (1.0 + et_pct / 100.0)
            cost_pc_raw = (gross_ct / 3600.0) * mhr_val
        else:
            nett_ct = None
            et_pct = None
            gross_ct = None
            cost_pc_raw = float(op.manual_cost_pc or 0.0)

        total_process_b_raw += cost_pc_raw
        ops_out.append({
            "id": op.id or f"op_{idx + 1}",
            "operation": op.operation,
            "machine": op.machine,
            "mhr": _r2(op.mhr) if op.mhr is not None else None,
            "process_description": op.process_description,
            "mode": op.mode,
            "nett_ct_secs": _r2(nett_ct) if nett_ct is not None else None,
            "et_ratio_pct": round(et_pct, 2) if et_pct is not None else None,
            "gross_ct_secs": round(gross_ct, 2) if gross_ct is not None else None,
            "cost_pc_raw": cost_pc_raw,
            "cost_pc": _r2(cost_pc_raw),
        })

    # ── C. TRANSPORTATION COST (INTERNAL) ─────────────────────────────────────
    fuel_suggested_trip = (tr.distance_km / tr.mileage_km_per_ltr) * tr.fuel_cost_per_ltr if tr.mileage_km_per_ltr > 0 else 0.0
    total_cost_trip_raw = (
        tr.exp_per_trip + tr.driver_wages + tr.depreciation_cost + tr.maintenance_cost + tr.toll_fee
    )
    profit_trip_raw = total_cost_trip_raw * (tr.profit_on_trip_pct / 100.0)
    forwarding_c_raw = (total_cost_trip_raw + profit_trip_raw) / tr.no_of_pcs

    # ── D. PACKING COST (returnable bins used) ────────────────────────────────
    if pk.part_no_of_pcs_override is not None and pk.part_no_of_pcs_override > 0:
        part_pcs_in_bin = float(pk.part_no_of_pcs_override)
    else:
        nx = math.floor(pk.bin_l_mm / pk.part_l_mm) if pk.part_l_mm > 0 else 0
        ny = math.floor(pk.bin_w_mm / pk.part_w_mm) if pk.part_w_mm > 0 else 0
        nz = math.floor(pk.bin_h_mm / pk.part_h_mm) if pk.part_h_mm > 0 else 0
        part_pcs_in_bin = float(max(0, nx * ny * nz))

    if pk.bin_capacity_pcs_or_wt_override is not None and pk.bin_capacity_pcs_or_wt_override > 0:
        bin_load_wt = float(pk.bin_capacity_pcs_or_wt_override)
    else:
        bin_load_wt = part_pcs_in_bin * mat.finish_weight_kg

    bin_cost_pc_raw = (pk.price_per_bin * pk.bins_reqd) / (pk.assumed_bin_life_years * pk.annual_vol)

    packing_items_out: list[dict[str, Any]] = []
    packing_items_sum_raw = 0.0
    for idx, item in enumerate(pk.packing_items):
        line_total_raw = item.price_pc * item.qty
        packing_items_sum_raw += line_total_raw
        packing_items_out.append({
            "id": item.id or f"pk_{idx + 1}",
            "item_name": item.item_name,
            "price_pc": _r2(item.price_pc),
            "qty": item.qty,
            "total_cost": _r2(line_total_raw),
            "total_cost_raw": line_total_raw,
        })

    total_packing_d_raw = packing_items_sum_raw + (bin_cost_pc_raw if pk.include_bin_amortization_in_packing else 0.0)

    # ── E. OTHER COST ─────────────────────────────────────────────────────────
    rm_plus_process_raw = total_material_a_raw + total_process_b_raw
    icc_raw = input_rm_cost_raw * (oth.icc_pct / 100.0)
    admin_raw = rm_plus_process_raw * (oth.admin_pct / 100.0)
    oh_raw = total_process_b_raw * (oth.oh_pct / 100.0)
    rejection_raw = rm_plus_process_raw * (oth.rejection_pct / 100.0)
    profit_raw = rm_plus_process_raw * (oth.profit_pct / 100.0)
    total_other_e_raw = icc_raw + admin_raw + oh_raw + rejection_raw + profit_raw

    # ── CUSTOM / USER-DEFINED SECTIONS (F, G, H...) ──────────────────────────
    custom_sections_out: list[dict[str, Any]] = []
    total_custom_sections_raw = 0.0
    for s_idx, sec in enumerate(model.custom_sections):
        sec_code = (sec.code or "").strip().upper() or _next_section_code(s_idx)
        sec_items_out: list[dict[str, Any]] = []
        sec_total_raw = 0.0
        for i_idx, it in enumerate(sec.items):
            rate = float(it.rate or 0.0)
            qty = float(it.qty or 0.0)
            ctype = it.calc_type or "fixed_pc"
            if ctype == "rate_qty":
                cost_pc_raw = rate * qty
            elif ctype == "lump_sum":
                cost_pc_raw = (rate / qty) if qty > 0 else 0.0
            elif ctype == "pct_rm":
                cost_pc_raw = total_material_a_raw * (rate / 100.0)
            elif ctype == "pct_proc":
                cost_pc_raw = total_process_b_raw * (rate / 100.0)
            elif ctype == "pct_rm_proc":
                cost_pc_raw = rm_plus_process_raw * (rate / 100.0)
            else:
                cost_pc_raw = rate
            sec_total_raw += cost_pc_raw
            sec_items_out.append({
                "id": it.id or f"cs_{s_idx + 1}_{i_idx + 1}",
                "description": it.description,
                "calc_type": ctype,
                "basis_label": _CUSTOM_BASIS_LABELS.get(ctype, "Fixed / pc"),
                "rate": _r2(rate),
                "qty": round(qty, 2),
                "notes": it.notes,
                "cost_pc_raw": cost_pc_raw,
                "cost_pc": _r2(cost_pc_raw),
            })
        total_custom_sections_raw += sec_total_raw
        custom_sections_out.append({
            "id": sec.id or f"csec_{s_idx + 1}",
            "code": sec_code,
            "title": (sec.title or f"Section {sec_code}").strip(),
            "items": sec_items_out,
            "total_cost_pc": _r2(sec_total_raw),
            "total_cost_pc_raw": sec_total_raw,
        })

    # ── TOTAL PART COST BREAK DOWN/PC ─────────────────────────────────────────
    total_purchasing_raw = (
        total_material_a_raw
        + total_process_b_raw
        + forwarding_c_raw
        + total_packing_d_raw
        + total_other_e_raw
    )
    total_cost_piece_raw = total_purchasing_raw + oth.taper_lock_bush_cost + total_custom_sections_raw

    return {
        "format_id": "format_01",
        "format_name": "GUIC Cost Work Sheet – Machining Part Quotation",
        "currency": "INR",
        "header": {
            "part_name": hdr.part_name,
            "part_number": hdr.part_number,
            "sop": hdr.sop,
            "volume_annum": hdr.volume_annum,
            "supplier_name": hdr.supplier_name,
            "customer_name": hdr.customer_name or hdr.supplier_name,
            "quotation_date": hdr.quotation_date or dt.date.today().strftime("%d.%m.%Y"),
            "notes": hdr.notes,
            "logo_asset_id": hdr.logo_asset_id,
            "signature_asset_id": hdr.signature_asset_id,
        },
        "material": {
            "rm_spec_grade": mat.rm_spec_grade,
            "landed_price_per_kg": _r2(mat.landed_price_per_kg),
            "scrap_rate_per_kg": _r2(mat.scrap_rate_per_kg),
            "input_dia_mm": _r2(mat.input_dia_mm),
            "input_length_mm": _r2(mat.input_length_mm),
            "material_density_g_cm3": mat.material_density_g_cm3,
            "pi_constant": mat.pi_constant,
            "input_weight_auto": input_weight_auto,
            "input_weight_kg": _r2(input_weight_raw),
            "input_weight_kg_raw": input_weight_raw,
            "input_rm_cost_pc": _r2(input_rm_cost_raw),
            "input_rm_cost_pc_raw": input_rm_cost_raw,
            "finish_weight_kg": _r2(mat.finish_weight_kg),
            "scrap_weight_pc_kg": _r2(scrap_weight_raw),
            "scrap_ratio_pct": round(mat.scrap_ratio_pct, 2),
            "scrap_cost_pc": _r2(scrap_cost_raw),
            "total_material_cost_pc": _r2(total_material_a_raw),
            "total_material_cost_pc_raw": total_material_a_raw,
        },
        "process": {
            "operations": ops_out,
            "total_process_cost_pc": _r2(total_process_b_raw),
            "total_process_cost_pc_raw": total_process_b_raw,
        },
        "transportation": {
            "no_of_pcs": tr.no_of_pcs,
            "distance_km": _r2(tr.distance_km),
            "mileage_km_per_ltr": _r2(tr.mileage_km_per_ltr),
            "fuel_cost_per_ltr": _r2(tr.fuel_cost_per_ltr),
            "fuel_suggested_trip": _r2(fuel_suggested_trip),
            "exp_per_trip": _r2(tr.exp_per_trip),
            "driver_wages": _r2(tr.driver_wages),
            "depreciation_cost": _r2(tr.depreciation_cost),
            "maintenance_cost": _r2(tr.maintenance_cost),
            "toll_fee": _r2(tr.toll_fee),
            "total_cost_per_trip": _r2(total_cost_trip_raw),
            "profit_on_trip_pct": round(tr.profit_on_trip_pct, 2),
            "profit_on_total_trip": _r2(profit_trip_raw),
            "forwarding_cost_c": _r2(forwarding_c_raw),
            "forwarding_cost_c_raw": forwarding_c_raw,
        },
        "packing": {
            "bin_l_mm": pk.bin_l_mm,
            "bin_w_mm": pk.bin_w_mm,
            "bin_h_mm": pk.bin_h_mm,
            "bin_no_of_pcs": _r2(bin_load_wt),
            "part_l_mm": _r2(pk.part_l_mm),
            "part_w_mm": _r2(pk.part_w_mm),
            "part_h_mm": _r2(pk.part_h_mm),
            "part_no_of_pcs": int(part_pcs_in_bin) if part_pcs_in_bin.is_integer() else _r2(part_pcs_in_bin),
            "price_per_bin": pk.price_per_bin,
            "bins_reqd": pk.bins_reqd,
            "assumed_bin_life_years": pk.assumed_bin_life_years,
            "annual_vol": pk.annual_vol,
            "bin_cost_pc": _r2(bin_cost_pc_raw),
            "include_bin_amortization_in_packing": pk.include_bin_amortization_in_packing,
            "packing_items": packing_items_out,
            "total_packing_cost_d": _r2(total_packing_d_raw),
            "total_packing_cost_d_raw": total_packing_d_raw,
        },
        "other": {
            "icc_pct": round(oth.icc_pct, 2),
            "icc_cost_pc": _r2(icc_raw),
            "admin_pct": round(oth.admin_pct, 2),
            "admin_cost_pc": _r2(admin_raw),
            "oh_pct": round(oth.oh_pct, 2),
            "oh_cost_pc": _r2(oh_raw),
            "rejection_pct": round(oth.rejection_pct, 2),
            "rejection_cost_pc": _r2(rejection_raw),
            "profit_pct": round(oth.profit_pct, 2),
            "profit_cost_pc": _r2(profit_raw),
            "total_other_cost_e": _r2(total_other_e_raw),
            "total_other_cost_e_raw": total_other_e_raw,
            "taper_lock_bush_label": oth.taper_lock_bush_label or "TAPER LOCK BUSH",
            "taper_lock_bush_cost": _r2(oth.taper_lock_bush_cost),
        },
        "custom_sections": custom_sections_out,
        "summary": {
            "a_material_cost_pc": _r2(total_material_a_raw),
            "b_process_cost_pc": _r2(total_process_b_raw),
            "c_transport_cost_pc": _r2(forwarding_c_raw),
            "d_packing_cost_pc": _r2(total_packing_d_raw),
            "e_other_cost_pc": _r2(total_other_e_raw),
            "custom_sections_cost_pc": _r2(total_custom_sections_raw),
            "total_purchasing_price_pc": _r2(total_purchasing_raw),
            "taper_lock_bush_label": oth.taper_lock_bush_label or "TAPER LOCK BUSH",
            "taper_lock_bush_cost": _r2(oth.taper_lock_bush_cost),
            "total_cost_per_piece_rs": _r2(total_cost_piece_raw),
            "annual_turnover_rs": _r2(total_cost_piece_raw * hdr.volume_annum),
        },
    }
