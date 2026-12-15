"""Calculation engines, blank starters, and industry sample presets for Quotation Formats 02-05.

Implements four distinct manufacturing quotation architectures alongside Format 01 (GUIC):
- format_02: OEM Tier-1 Cost Breakdown Sheet (CBD) - Auto / Stamping & Machining
- format_03: Sheet Metal Laser Cutting, Bending & Fabrication Quotation
- format_04: High-Pressure Die Casting (HPDC) / Forging + Finish CNC Quotation
- format_05: Commercial Multi-Tier Volume-Break RFQ Quotation (MOQ Pricing Matrix)
"""
from __future__ import annotations

import datetime as dt
from typing import Any


def _r2(val: float) -> float:
    v = float(val or 0.0)
    return round(v + 1e-12, 2) if v >= 0 else round(v - 1e-12, 2)


def _r3(val: float) -> float:
    v = float(val or 0.0)
    return round(v + 1e-12, 3) if v >= 0 else round(v - 1e-12, 3)


def _f(d: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = d.get(key)
    if val is None or val == "":
        return float(default)
    return max(0.0, float(val))


def _s(d: dict[str, Any], key: str, default: str = "") -> str:
    val = d.get(key)
    return str(val if val is not None else default).strip()


def _today_str() -> str:
    return dt.date.today().strftime("%d.%m.%Y")


def _normalize_header(raw_hdr: dict[str, Any], default_supplier: str = "NANVI PRECISION MFG") -> dict[str, Any]:
    return {
        "part_name": _s(raw_hdr, "part_name"),
        "part_number": _s(raw_hdr, "part_number"),
        "customer_name": _s(raw_hdr, "customer_name"),
        "supplier_name": _s(raw_hdr, "supplier_name", default_supplier) or default_supplier,
        "sop": _s(raw_hdr, "sop", "IMMEDIATE") or "IMMEDIATE",
        "volume_annum": int(round(_f(raw_hdr, "volume_annum", 12000))),
        "quotation_date": _s(raw_hdr, "quotation_date", _today_str()) or _today_str(),
        "notes": _s(raw_hdr, "notes"),
        "logo_asset_id": _s(raw_hdr, "logo_asset_id"),
        "signature_asset_id": _s(raw_hdr, "signature_asset_id"),
    }


# =============================================================================
# FORMAT 02: OEM TIER-1 COST BREAKDOWN SHEET (CBD)
# =============================================================================
def get_format_02_sample() -> dict[str, Any]:
    return {
        "header": {
            "part_name": "LOWER CONTROL ARM MOUNTING BRACKET",
            "part_number": "LCAB-4420-T1",
            "customer_name": "TATA / MARUTI TIER-1 OEM",
            "supplier_name": "NANVI AUTO COMPONENTS",
            "sop": "Q3 2026",
            "volume_annum": 60000,
            "quotation_date": _today_str(),
            "notes": "Open-book Tier-1 CBD submission (Ex-Works & Delivered DDP)",
        },
        "material": {
            "rm_spec_grade": "CR4 / SPCC (IS 513 D)",
            "gross_blank_weight_kg": 1.42,
            "net_part_weight_kg": 0.98,
            "rm_rate_per_kg": 74.0,
            "scrap_recovery_rate_per_kg": 26.0,
            "scrap_realization_pct": 95.0,
        },
        "operations": [
            {"id": "cbd1", "op_no": "OP10", "description": "Blanking & Piercing", "machine_tonnage": "250T Mechanical Press", "crew_size": 1, "cycle_time_sec": 12.0, "mhr": 650.0, "operator_rate_hr": 140.0},
            {"id": "cbd2", "op_no": "OP20", "description": "Forming & Restrike", "machine_tonnage": "200T Hydraulic Press", "crew_size": 1, "cycle_time_sec": 18.0, "mhr": 580.0, "operator_rate_hr": 140.0},
            {"id": "cbd3", "op_no": "OP30", "description": "CO2 MIG Welding + Projection Nut", "machine_tonnage": "Robotic MIG Cell", "crew_size": 1, "cycle_time_sec": 38.0, "mhr": 720.0, "operator_rate_hr": 160.0},
            {"id": "cbd4", "op_no": "OP40", "description": "CED Black Electrophoretic Coating", "machine_tonnage": "Auto CED Dip Line", "crew_size": 0, "cycle_time_sec": 0.0, "mhr": 0.0, "operator_rate_hr": 0.0, "fixed_cost_pc": 14.5},
        ],
        "bought_out": [
            {"id": "bip1", "item_name": "M10x1.5 Weld Nut (Cl.10)", "supplier": "Sundram Fasteners", "qty": 2, "unit_price": 4.25},
            {"id": "bip2", "item_name": "Bonded Rubber Silent Bush", "supplier": "Tier-2 Elastomers", "qty": 1, "unit_price": 24.0},
        ],
        "tooling": [
            {"id": "tl1", "tool_name": "Progressive Blank/Pierce Die", "cavities": "1-Out", "tool_life_parts": 300000, "owner": "OEM Customer", "total_cost": 420000.0},
            {"id": "tl2", "tool_name": "Forming & Restrike Die Set", "cavities": "1-Out", "tool_life_parts": 300000, "owner": "OEM Customer", "total_cost": 310000.0},
            {"id": "tl3", "tool_name": "Welding Fixture & Checking Gauge", "cavities": "1-Stn", "tool_life_parts": 150000, "owner": "OEM Customer", "total_cost": 145000.0},
        ],
        "overheads": {
            "amortize_tooling": True,
            "amortization_volume": 180000,
            "rejection_pct": 1.5,
            "plant_oh_pct": 10.0,
            "sga_pct": 5.0,
            "profit_pct": 8.0,
            "packaging_cost_pc": 6.50,
            "freight_cost_pc": 8.20,
        },
    }


def get_format_02_blank() -> dict[str, Any]:
    s = get_format_02_sample()
    s["header"].update({"part_name": "", "part_number": "", "customer_name": "", "notes": "", "volume_annum": 12000})
    s["operations"] = [
        {"id": "cbd1", "op_no": "OP10", "description": "Primary Press / Machining Op", "machine_tonnage": "200T Press / CNC", "crew_size": 1, "cycle_time_sec": 20.0, "mhr": 500.0, "operator_rate_hr": 140.0},
    ]
    s["bought_out"] = []
    s["tooling"] = [
        {"id": "tl1", "tool_name": "Die / Fixture / Gauge Set", "cavities": "1-Out", "tool_life_parts": 150000, "owner": "OEM Customer", "total_cost": 150000.0},
    ]
    s["overheads"]["amortization_volume"] = 36000
    return s


def calculate_format_02(inputs: dict[str, Any]) -> dict[str, Any]:
    hdr = _normalize_header(inputs.get("header") or {}, "NANVI AUTO COMPONENTS")
    mat_in = inputs.get("material") or {}
    ops_in = inputs.get("operations") or []
    bip_in = inputs.get("bought_out") or []
    tl_in = inputs.get("tooling") or []
    oh_in = inputs.get("overheads") or {}

    gross_wt = _f(mat_in, "gross_blank_weight_kg", 1.0)
    net_wt = min(gross_wt, _f(mat_in, "net_part_weight_kg", 0.75))
    scrap_wt = max(0.0, gross_wt - net_wt)
    rm_rate = _f(mat_in, "rm_rate_per_kg", 70.0)
    scrap_rate = _f(mat_in, "scrap_recovery_rate_per_kg", 24.0)
    scrap_real_pct = min(100.0, _f(mat_in, "scrap_realization_pct", 95.0))
    gross_rm_cost = gross_wt * rm_rate
    scrap_credit = scrap_wt * scrap_rate * (scrap_real_pct / 100.0)
    net_rm_cost = max(0.0, gross_rm_cost - scrap_credit)

    ops_out: list[dict[str, Any]] = []
    proc_total = 0.0
    for idx, row in enumerate(ops_in, start=1):
        fixed_pc = row.get("fixed_cost_pc")
        ct = _f(row, "cycle_time_sec", 0.0)
        mhr = _f(row, "mhr", 0.0)
        crew = _f(row, "crew_size", 0.0)
        op_hr = _f(row, "operator_rate_hr", 0.0)
        if fixed_pc is not None and float(fixed_pc or 0) > 0 and ct == 0:
            mac_pc = 0.0
            lab_pc = 0.0
            cost_pc = float(fixed_pc)
        else:
            mac_pc = (mhr / 3600.0) * ct
            lab_pc = (crew * op_hr / 3600.0) * ct
            cost_pc = mac_pc + lab_pc + float(fixed_pc or 0.0)
        proc_total += cost_pc
        ops_out.append({
            "id": _s(row, "id", f"cbd{idx}"),
            "op_no": _s(row, "op_no", f"OP{idx*10}"),
            "description": _s(row, "description", "Operation"),
            "machine_tonnage": _s(row, "machine_tonnage", "-"),
            "crew_size": int(round(crew)),
            "cycle_time_sec": _r2(ct),
            "mhr": _r2(mhr),
            "operator_rate_hr": _r2(op_hr),
            "machine_cost_pc": _r2(mac_pc),
            "labor_cost_pc": _r2(lab_pc),
            "cost_pc": _r2(cost_pc),
        })

    bip_out: list[dict[str, Any]] = []
    bip_total = 0.0
    for idx, row in enumerate(bip_in, start=1):
        qty = _f(row, "qty", 1.0)
        up = _f(row, "unit_price", 0.0)
        tot = qty * up
        bip_total += tot
        bip_out.append({
            "id": _s(row, "id", f"bip{idx}"),
            "item_name": _s(row, "item_name", f"BIP #{idx}"),
            "supplier": _s(row, "supplier", "-"),
            "qty": _r2(qty),
            "unit_price": _r2(up),
            "total_cost": _r2(tot),
        })

    tl_out: list[dict[str, Any]] = []
    tl_capex_total = 0.0
    for idx, row in enumerate(tl_in, start=1):
        c = _f(row, "total_cost", 0.0)
        tl_capex_total += c
        tl_out.append({
            "id": _s(row, "id", f"tl{idx}"),
            "tool_name": _s(row, "tool_name", f"Tool #{idx}"),
            "cavities": _s(row, "cavities", "1-Out"),
            "tool_life_parts": int(round(_f(row, "tool_life_parts", 100000))),
            "owner": _s(row, "owner", "OEM Customer"),
            "total_cost": _r2(c),
        })

    amortize_tl = bool(oh_in.get("amortize_tooling", True))
    amort_vol = max(1.0, _f(oh_in, "amortization_volume", max(1, hdr["volume_annum"] * 3)))
    tooling_pc = (tl_capex_total / amort_vol) if amortize_tl else 0.0

    direct_base = net_rm_cost + proc_total + bip_total
    rej_pct = _f(oh_in, "rejection_pct", 1.5)
    oh_pct = _f(oh_in, "plant_oh_pct", 10.0)
    sga_pct = _f(oh_in, "sga_pct", 5.0)
    prof_pct = _f(oh_in, "profit_pct", 8.0)
    pack_pc = _f(oh_in, "packaging_cost_pc", 0.0)
    freight_pc = _f(oh_in, "freight_cost_pc", 0.0)

    rej_cost = direct_base * (rej_pct / 100.0)
    plant_oh = proc_total * (oh_pct / 100.0)
    sga_cost = direct_base * (sga_pct / 100.0)
    cost_before_profit = direct_base + rej_cost + plant_oh + sga_cost + pack_pc + tooling_pc
    profit_cost = (direct_base + plant_oh + sga_cost) * (prof_pct / 100.0)
    ex_works = cost_before_profit + profit_cost
    delivered = ex_works + freight_pc

    return {
        "format_id": "format_02",
        "header": hdr,
        "material": {
            "rm_spec_grade": _s(mat_in, "rm_spec_grade", "CR4 / SPCC"),
            "gross_blank_weight_kg": _r3(gross_wt),
            "net_part_weight_kg": _r3(net_wt),
            "scrap_weight_kg": _r3(scrap_wt),
            "rm_rate_per_kg": _r2(rm_rate),
            "scrap_recovery_rate_per_kg": _r2(scrap_rate),
            "scrap_realization_pct": _r2(scrap_real_pct),
            "gross_rm_cost_pc": _r2(gross_rm_cost),
            "scrap_credit_pc": _r2(scrap_credit),
            "net_rm_cost_pc": _r2(net_rm_cost),
        },
        "operations": ops_out,
        "bought_out": bip_out,
        "tooling": {
            "items": tl_out,
            "total_tooling_capex": _r2(tl_capex_total),
            "amortize_tooling": amortize_tl,
            "amortization_volume": int(round(amort_vol)),
            "amortized_tooling_pc": _r2(tooling_pc),
        },
        "overheads": {
            "rejection_pct": _r2(rej_pct),
            "rejection_cost_pc": _r2(rej_cost),
            "plant_oh_pct": _r2(oh_pct),
            "plant_oh_cost_pc": _r2(plant_oh),
            "sga_pct": _r2(sga_pct),
            "sga_cost_pc": _r2(sga_cost),
            "profit_pct": _r2(prof_pct),
            "profit_cost_pc": _r2(profit_cost),
            "packaging_cost_pc": _r2(pack_pc),
            "freight_cost_pc": _r2(freight_pc),
        },
        "summary": {
            "a_net_material_pc": _r2(net_rm_cost),
            "b_conversion_pc": _r2(proc_total),
            "c_bought_out_pc": _r2(bip_total),
            "d_tooling_amort_pc": _r2(tooling_pc),
            "e_overheads_profit_pc": _r2(rej_cost + plant_oh + sga_cost + profit_cost + pack_pc),
            "ex_works_price_pc": _r2(ex_works),
            "freight_cost_pc": _r2(freight_pc),
            "total_cost_per_piece_rs": _r2(delivered),
            "breakdown_bars": [
                {"label": "A. Net Raw Material", "cost_pc": _r2(net_rm_cost), "color": "#0c6980"},
                {"label": "B. Conversion Ops", "cost_pc": _r2(proc_total), "color": "#0284c7"},
                {"label": "C. Bought-Out (BIP)", "cost_pc": _r2(bip_total), "color": "#16a34a"},
                {"label": "D. Tooling Amort.", "cost_pc": _r2(tooling_pc), "color": "#8b5cf6"},
                {"label": "E. OH, SG&A & Margin", "cost_pc": _r2(rej_cost + plant_oh + sga_cost + profit_cost + pack_pc + freight_pc), "color": "#f59e0b"},
            ],
        },
    }


# =============================================================================
# FORMAT 03: SHEET METAL LASER CUTTING, BENDING & FABRICATION QUOTATION
# =============================================================================
def get_format_03_sample() -> dict[str, Any]:
    return {
        "header": {
            "part_name": "IP65 CONTROL ENCLOSURE MOUNTING CHASSIS",
            "part_number": "ENC-SS304-3MM",
            "customer_name": "SIEMENS AUTOMATION PARTNER",
            "supplier_name": "NANVI LASER & FAB WORKS",
            "sop": "2 WEEKS",
            "volume_annum": 4800,
            "batch_qty": 200,
            "quotation_date": _today_str(),
            "notes": "3.0mm SS 304 Brushed Finish, 6kW N2 Fiber Laser + CNC Press Brake",
        },
        "sheet": {
            "material_grade": "SS 304 (2B / Brushed)",
            "thickness_mm": 3.0,
            "density_g_cm3": 7.93,
            "blank_len_mm": 420.0,
            "blank_wid_mm": 310.0,
            "nesting_utilization_pct": 82.0,
            "sheet_rate_per_kg": 225.0,
            "scrap_rate_per_kg": 95.0,
        },
        "laser": {
            "laser_power_kw": "6kW Fiber",
            "cut_perimeter_m": 2.45,
            "cut_speed_m_per_min": 4.8,
            "pierce_count": 18,
            "pierce_sec_each": 0.65,
            "laser_mhr": 1850.0,
            "assist_gas_type": "Nitrogen (N2 High-Pressure)",
            "gas_cost_per_hr": 420.0,
        },
        "fabrication": {
            "bend_count": 6,
            "cost_per_bend": 9.5,
            "weld_length_cm": 18.0,
            "weld_cost_per_cm": 3.5,
            "surface_finish_name": "Powder Coating (RAL 7035 Textured)",
            "surface_finish_cost_pc": 68.0,
            "hardware_items": [
                {"id": "hw1", "item_name": "PEM M6 Clinch Stud (SS)", "qty": 4, "unit_price": 6.5},
                {"id": "hw2", "item_name": "M5 Cage Nut Assembly", "qty": 4, "unit_price": 4.0},
            ],
        },
        "commercial": {
            "setup_programming_cost": 2400.0,
            "packaging_pc": 14.0,
            "freight_pc": 11.0,
            "rejection_pct": 1.5,
            "profit_pct": 14.0,
        },
    }


def get_format_03_blank() -> dict[str, Any]:
    s = get_format_03_sample()
    s["header"].update({"part_name": "", "part_number": "", "customer_name": "", "notes": "", "batch_qty": 100, "volume_annum": 1200})
    s["fabrication"]["hardware_items"] = []
    return s


def calculate_format_03(inputs: dict[str, Any]) -> dict[str, Any]:
    hdr = _normalize_header(inputs.get("header") or {}, "NANVI LASER & FAB WORKS")
    raw_hdr = inputs.get("header") or {}
    batch_qty = max(1, int(round(_f(raw_hdr, "batch_qty", 100))))
    hdr["batch_qty"] = batch_qty

    sh = inputs.get("sheet") or {}
    ls = inputs.get("laser") or {}
    fab = inputs.get("fabrication") or {}
    com = inputs.get("commercial") or {}

    thk = _f(sh, "thickness_mm", 2.0)
    dens = _f(sh, "density_g_cm3", 7.85)
    bl = _f(sh, "blank_len_mm", 200.0)
    bw = _f(sh, "blank_wid_mm", 150.0)
    util = max(20.0, min(100.0, _f(sh, "nesting_utilization_pct", 80.0)))
    rate_kg = _f(sh, "sheet_rate_per_kg", 80.0)
    scrap_kg_rate = _f(sh, "scrap_rate_per_kg", 24.0)

    # Volume in cm3 = (L * W * T) / 1000
    net_wt = (bl * bw * thk * dens) / 1_000_000.0
    gross_wt = net_wt / (util / 100.0)
    scrap_wt = max(0.0, gross_wt - net_wt)
    gross_rm = gross_wt * rate_kg
    scrap_cred = scrap_wt * scrap_kg_rate
    net_rm = max(0.0, gross_rm - scrap_cred)

    cut_perim = _f(ls, "cut_perimeter_m", 1.0)
    cut_speed = max(0.2, _f(ls, "cut_speed_m_per_min", 4.0))
    pierces = _f(ls, "pierce_count", 4.0)
    pierce_sec = _f(ls, "pierce_sec_each", 0.5)
    laser_mhr = _f(ls, "laser_mhr", 1600.0)
    gas_hr = _f(ls, "gas_cost_per_hr", 250.0)

    cut_secs = (cut_perim / cut_speed) * 60.0
    total_laser_secs = cut_secs + (pierces * pierce_sec)
    laser_mac_pc = (laser_mhr / 3600.0) * total_laser_secs
    gas_pc = (gas_hr / 3600.0) * total_laser_secs
    laser_total_pc = laser_mac_pc + gas_pc

    bends = _f(fab, "bend_count", 0.0)
    bend_rate = _f(fab, "cost_per_bend", 0.0)
    bend_cost = bends * bend_rate
    weld_len = _f(fab, "weld_length_cm", 0.0)
    weld_rate = _f(fab, "weld_cost_per_cm", 0.0)
    weld_cost = weld_len * weld_rate
    finish_cost = _f(fab, "surface_finish_cost_pc", 0.0)

    hw_out: list[dict[str, Any]] = []
    hw_total = 0.0
    for idx, row in enumerate(fab.get("hardware_items") or [], start=1):
        q = _f(row, "qty", 1.0)
        up = _f(row, "unit_price", 0.0)
        t = q * up
        hw_total += t
        hw_out.append({"id": _s(row, "id", f"hw{idx}"), "item_name": _s(row, "item_name", f"Hardware #{idx}"), "qty": _r2(q), "unit_price": _r2(up), "total_cost": _r2(t)})

    fab_total = bend_cost + weld_cost + finish_cost + hw_total

    setup_total = _f(com, "setup_programming_cost", 1500.0)
    setup_pc = setup_total / batch_qty
    pack_pc = _f(com, "packaging_pc", 0.0)
    freight_pc = _f(com, "freight_pc", 0.0)
    rej_pct = _f(com, "rejection_pct", 1.5)
    prof_pct = _f(com, "profit_pct", 12.0)

    mfg_sub = net_rm + laser_total_pc + fab_total + setup_pc
    rej_cost = mfg_sub * (rej_pct / 100.0)
    profit_cost = (mfg_sub + rej_cost) * (prof_pct / 100.0)
    unit_total = mfg_sub + rej_cost + profit_cost + pack_pc + freight_pc

    return {
        "format_id": "format_03",
        "header": hdr,
        "sheet": {
            "material_grade": _s(sh, "material_grade", "MS IS 2062"),
            "thickness_mm": _r2(thk),
            "density_g_cm3": _r2(dens),
            "blank_len_mm": _r2(bl),
            "blank_wid_mm": _r2(bw),
            "nesting_utilization_pct": _r2(util),
            "sheet_rate_per_kg": _r2(rate_kg),
            "scrap_rate_per_kg": _r2(scrap_kg_rate),
            "net_blank_weight_kg": _r3(net_wt),
            "gross_sheet_weight_kg": _r3(gross_wt),
            "scrap_weight_kg": _r3(scrap_wt),
            "gross_rm_cost_pc": _r2(gross_rm),
            "scrap_credit_pc": _r2(scrap_cred),
            "net_material_cost_pc": _r2(net_rm),
        },
        "laser": {
            "laser_power_kw": _s(ls, "laser_power_kw", "6kW Fiber"),
            "cut_perimeter_m": _r2(cut_perim),
            "cut_speed_m_per_min": _r2(cut_speed),
            "pierce_count": int(round(pierces)),
            "pierce_sec_each": _r2(pierce_sec),
            "laser_mhr": _r2(laser_mhr),
            "assist_gas_type": _s(ls, "assist_gas_type", "Nitrogen N2"),
            "gas_cost_per_hr": _r2(gas_hr),
            "total_laser_secs": _r2(total_laser_secs),
            "laser_machine_cost_pc": _r2(laser_mac_pc),
            "assist_gas_cost_pc": _r2(gas_pc),
            "total_laser_cost_pc": _r2(laser_total_pc),
        },
        "fabrication": {
            "bend_count": int(round(bends)),
            "cost_per_bend": _r2(bend_rate),
            "bending_cost_pc": _r2(bend_cost),
            "weld_length_cm": _r2(weld_len),
            "weld_cost_per_cm": _r2(weld_rate),
            "welding_cost_pc": _r2(weld_cost),
            "surface_finish_name": _s(fab, "surface_finish_name", "Powder Coating"),
            "surface_finish_cost_pc": _r2(finish_cost),
            "hardware_items": hw_out,
            "hardware_cost_pc": _r2(hw_total),
            "total_fabrication_cost_pc": _r2(fab_total),
        },
        "commercial": {
            "setup_programming_cost": _r2(setup_total),
            "setup_amortized_pc": _r2(setup_pc),
            "packaging_pc": _r2(pack_pc),
            "freight_pc": _r2(freight_pc),
            "rejection_pct": _r2(rej_pct),
            "rejection_cost_pc": _r2(rej_cost),
            "profit_pct": _r2(prof_pct),
            "profit_cost_pc": _r2(profit_cost),
        },
        "summary": {
            "a_sheet_material_pc": _r2(net_rm),
            "b_laser_gas_pc": _r2(laser_total_pc),
            "c_bending_fab_finish_pc": _r2(fab_total),
            "d_setup_pack_margin_pc": _r2(setup_pc + rej_cost + profit_cost + pack_pc + freight_pc),
            "batch_total_value": _r2(unit_total * batch_qty),
            "total_cost_per_piece_rs": _r2(unit_total),
            "breakdown_bars": [
                {"label": "A. Nested Sheet & RM", "cost_pc": _r2(net_rm), "color": "#0c6980"},
                {"label": "B. Laser & Assist Gas", "cost_pc": _r2(laser_total_pc), "color": "#0284c7"},
                {"label": "C. Bend, Hardware & Coat", "cost_pc": _r2(fab_total), "color": "#14b8a6"},
                {"label": "D. Setup, Pack & Margin", "cost_pc": _r2(setup_pc + rej_cost + profit_cost + pack_pc + freight_pc), "color": "#f59e0b"},
            ],
        },
    }


# =============================================================================
# FORMAT 04: DIE CASTING (HPDC) / FORGING + FINISH CNC QUOTATION
# =============================================================================
def get_format_04_sample() -> dict[str, Any]:
    return {
        "header": {
            "part_name": "EV TRACTION INVERTER HOUSING COVER",
            "part_number": "EV-HPDC-ADC12-09",
            "process_route": "HPDC Aluminum + CNC",
            "customer_name": "ELECTRA POWERTRAIN OEM",
            "supplier_name": "NANVI FOUNDRY & CNC",
            "sop": "Q4 2026",
            "volume_annum": 36000,
            "quotation_date": _today_str(),
            "notes": "400T 2-Cavity Cold-Chamber HPDC, T6 Stress Relief + VMC Sealing Face",
        },
        "alloy": {
            "alloy_grade": "Aluminum ADC12 (JIS H5302)",
            "net_casting_weight_kg": 1.15,
            "runner_overflow_pct": 28.0,
            "melt_loss_pct": 4.0,
            "alloy_rate_per_kg": 265.0,
            "runner_recovery_per_kg": 190.0,
        },
        "casting": {
            "machine_tonnage": "400T Cold-Chamber HPDC",
            "cavities": 2,
            "shot_cycle_sec": 42.0,
            "machine_mhr": 1450.0,
            "furnace_holding_cost_pc": 12.0,
            "casting_rejection_pct": 3.0,
        },
        "secondary_ops": [
            {"id": "sec1", "stage_name": "Hyd. Trim Die De-gating", "machine": "30T Trim Press", "cost_pc": 8.5},
            {"id": "sec2", "stage_name": "Shot Blasting (SS Cut Wire)", "machine": "Tumblast", "cost_pc": 9.0},
            {"id": "sec3", "stage_name": "T6 Stress Relief & Aging", "machine": "Batch Furnace", "cost_pc": 18.0},
            {"id": "sec4", "stage_name": "VMC Flange Face & 10x M6 Tap", "machine": "VMC 4-Axis", "cost_pc": 64.0},
            {"id": "sec5", "stage_name": "Air Decay Leak Test (100%)", "machine": "Ateq Leak Rig", "cost_pc": 11.5},
        ],
        "tooling_commercial": {
            "die_mold_cost": 1450000.0,
            "trim_die_cost": 185000.0,
            "cnc_fixture_cost": 110000.0,
            "amortization_qty": 100000,
            "amortize_tooling": True,
            "overhead_pct": 8.0,
            "profit_pct": 10.0,
            "packing_freight_pc": 16.0,
        },
    }


def get_format_04_blank() -> dict[str, Any]:
    s = get_format_04_sample()
    s["header"].update({"part_name": "", "part_number": "", "customer_name": "", "notes": "", "volume_annum": 12000})
    s["secondary_ops"] = [
        {"id": "sec1", "stage_name": "Trimming / Fettling & Blast", "machine": "Trim Press", "cost_pc": 12.0},
        {"id": "sec2", "stage_name": "Finish CNC Machining", "machine": "VMC / CNC", "cost_pc": 45.0},
    ]
    return s


def calculate_format_04(inputs: dict[str, Any]) -> dict[str, Any]:
    raw_hdr = inputs.get("header") or {}
    hdr = _normalize_header(raw_hdr, "NANVI FOUNDRY & CNC")
    hdr["process_route"] = _s(raw_hdr, "process_route", "HPDC Aluminum + CNC")

    al = inputs.get("alloy") or {}
    cs = inputs.get("casting") or {}
    sec_in = inputs.get("secondary_ops") or []
    tc = inputs.get("tooling_commercial") or {}

    net_wt = _f(al, "net_casting_weight_kg", 1.0)
    run_pct = _f(al, "runner_overflow_pct", 25.0)
    melt_pct = _f(al, "melt_loss_pct", 4.0)
    rate_kg = _f(al, "alloy_rate_per_kg", 250.0)
    rec_kg = _f(al, "runner_recovery_per_kg", 180.0)

    runner_wt = net_wt * (run_pct / 100.0)
    gross_wt = net_wt + runner_wt
    melt_loss_wt = gross_wt * (melt_pct / 100.0)
    gross_cost = (gross_wt + melt_loss_wt) * rate_kg
    runner_credit = runner_wt * rec_kg
    net_alloy_pc = max(0.0, gross_cost - runner_credit)

    cav = max(1, int(round(_f(cs, "cavities", 1))))
    shot_sec = max(1.0, _f(cs, "shot_cycle_sec", 40.0))
    mhr = _f(cs, "machine_mhr", 1200.0)
    furnace_pc = _f(cs, "furnace_holding_cost_pc", 10.0)
    rej_pct = _f(cs, "casting_rejection_pct", 3.0)

    shots_hr = 3600.0 / shot_sec
    parts_hr = shots_hr * cav
    shot_conv_pc = mhr / max(1.0, parts_hr)
    cast_sub = shot_conv_pc + furnace_pc
    cast_rej_pc = (net_alloy_pc + cast_sub) * (rej_pct / 100.0)
    cast_total_pc = cast_sub + cast_rej_pc

    sec_out: list[dict[str, Any]] = []
    sec_total_pc = 0.0
    for idx, row in enumerate(sec_in, start=1):
        c = _f(row, "cost_pc", 0.0)
        sec_total_pc += c
        sec_out.append({
            "id": _s(row, "id", f"sec{idx}"),
            "stage_name": _s(row, "stage_name", f"Stage #{idx}"),
            "machine": _s(row, "machine", "-"),
            "cost_pc": _r2(c),
        })

    die_cost = _f(tc, "die_mold_cost", 0.0)
    trim_cost = _f(tc, "trim_die_cost", 0.0)
    fix_cost = _f(tc, "cnc_fixture_cost", 0.0)
    total_nre = die_cost + trim_cost + fix_cost
    amort_qty = max(1.0, _f(tc, "amortization_qty", 50000.0))
    amort_on = bool(tc.get("amortize_tooling", True))
    tool_amort_pc = (total_nre / amort_qty) if amort_on else 0.0

    mfg_base = net_alloy_pc + cast_total_pc + sec_total_pc
    oh_pct = _f(tc, "overhead_pct", 8.0)
    prof_pct = _f(tc, "profit_pct", 10.0)
    pack_freight = _f(tc, "packing_freight_pc", 0.0)

    oh_cost = mfg_base * (oh_pct / 100.0)
    prof_cost = (mfg_base + oh_cost) * (prof_pct / 100.0)
    piece_excl = mfg_base + oh_cost + prof_cost + pack_freight
    total_incl = piece_excl + tool_amort_pc

    return {
        "format_id": "format_04",
        "header": hdr,
        "alloy": {
            "alloy_grade": _s(al, "alloy_grade", "ADC12 Aluminum"),
            "net_casting_weight_kg": _r3(net_wt),
            "runner_overflow_pct": _r2(run_pct),
            "runner_weight_kg": _r3(runner_wt),
            "gross_shot_weight_kg": _r3(gross_wt),
            "melt_loss_pct": _r2(melt_pct),
            "alloy_rate_per_kg": _r2(rate_kg),
            "runner_recovery_per_kg": _r2(rec_kg),
            "gross_alloy_cost_pc": _r2(gross_cost),
            "runner_credit_pc": _r2(runner_credit),
            "net_alloy_cost_pc": _r2(net_alloy_pc),
        },
        "casting": {
            "machine_tonnage": _s(cs, "machine_tonnage", "400T HPDC"),
            "cavities": cav,
            "shot_cycle_sec": _r2(shot_sec),
            "parts_per_hour": _r2(parts_hr),
            "machine_mhr": _r2(mhr),
            "shot_conversion_pc": _r2(shot_conv_pc),
            "furnace_holding_cost_pc": _r2(furnace_pc),
            "casting_rejection_pct": _r2(rej_pct),
            "casting_rejection_pc": _r2(cast_rej_pc),
            "total_casting_cost_pc": _r2(cast_total_pc),
        },
        "secondary_ops": sec_out,
        "tooling_commercial": {
            "die_mold_cost": _r2(die_cost),
            "trim_die_cost": _r2(trim_cost),
            "cnc_fixture_cost": _r2(fix_cost),
            "total_nre_tooling": _r2(total_nre),
            "amortization_qty": int(round(amort_qty)),
            "amortize_tooling": amort_on,
            "tooling_amortized_pc": _r2(tool_amort_pc),
            "overhead_pct": _r2(oh_pct),
            "overhead_cost_pc": _r2(oh_cost),
            "profit_pct": _r2(prof_pct),
            "profit_cost_pc": _r2(prof_cost),
            "packing_freight_pc": _r2(pack_freight),
        },
        "summary": {
            "a_net_alloy_pc": _r2(net_alloy_pc),
            "b_casting_cycle_pc": _r2(cast_total_pc),
            "c_secondary_cnc_pc": _r2(sec_total_pc),
            "d_tooling_amort_pc": _r2(tool_amort_pc),
            "e_oh_profit_pack_pc": _r2(oh_cost + prof_cost + pack_freight),
            "piece_price_excl_tooling": _r2(piece_excl),
            "total_cost_per_piece_rs": _r2(total_incl),
            "breakdown_bars": [
                {"label": "A. Net Alloy / Melt", "cost_pc": _r2(net_alloy_pc), "color": "#0c6980"},
                {"label": "B. Casting Shot Cycle", "cost_pc": _r2(cast_total_pc), "color": "#0284c7"},
                {"label": "C. Trim, Heat & CNC", "cost_pc": _r2(sec_total_pc), "color": "#14b8a6"},
                {"label": "D. Die Amortization", "cost_pc": _r2(tool_amort_pc), "color": "#8b5cf6"},
                {"label": "E. OH, Margin & Pack", "cost_pc": _r2(oh_cost + prof_cost + pack_freight), "color": "#f59e0b"},
            ],
        },
    }


# =============================================================================
# FORMAT 05: COMMERCIAL MULTI-TIER VOLUME-BREAK RFQ QUOTATION (MOQ MATRIX)
# =============================================================================
def get_format_05_sample() -> dict[str, Any]:
    return {
        "header": {
            "part_name": "PRECISION TURNED & MILLED SPACER ASSEMBLY",
            "part_number": "SPCR-SS316-RFQ5",
            "material_spec": "SS 316L Bar Stock (Dia 50 x 38 mm)",
            "customer_name": "GLOBAL HYDRAULICS GMBH",
            "supplier_name": "NANVI EXPORT CNC",
            "incoterms": "DDP Customer Dock",
            "lead_time_weeks": "3-4 Weeks ARO",
            "payment_terms": "Net 30 Days",
            "validity_days": 30,
            "quotation_date": _today_str(),
            "notes": "Commercial multi-quantity RFQ with NRE setup amortization & volume discounts",
        },
        "baseline": {
            "material_cost_pc": 145.0,
            "cnc_machining_pc": 210.0,
            "surface_treatment_pc": 28.0,
            "inspection_qa_pc": 16.0,
            "packaging_freight_pc": 21.0,
            "margin_pct": 18.0,
        },
        "nre": {
            "cam_programming_cost": 4500.0,
            "custom_fixture_cost": 8500.0,
            "fai_documentation_cost": 3000.0,
            "amortize_nre_into_tiers": True,
        },
        "tiers": [
            {"id": "t1", "tier_label": "Prototype Lot", "moq_qty": 10, "volume_discount_pct": 0.0, "batch_efficiency_pct": 0.0, "lead_time_weeks": "1-2 Weeks", "is_primary": False},
            {"id": "t2", "tier_label": "Pilot Validation", "moq_qty": 50, "volume_discount_pct": 4.0, "batch_efficiency_pct": 5.0, "lead_time_weeks": "2-3 Weeks", "is_primary": False},
            {"id": "t3", "tier_label": "Production Batch", "moq_qty": 250, "volume_discount_pct": 8.0, "batch_efficiency_pct": 10.0, "lead_time_weeks": "3-4 Weeks", "is_primary": True},
            {"id": "t4", "tier_label": "Annual Blanket", "moq_qty": 1000, "volume_discount_pct": 12.0, "batch_efficiency_pct": 15.0, "lead_time_weeks": "4 Weeks", "is_primary": False},
            {"id": "t5", "tier_label": "High Volume OEM", "moq_qty": 5000, "volume_discount_pct": 16.0, "batch_efficiency_pct": 20.0, "lead_time_weeks": "Scheduled", "is_primary": False},
        ],
    }


def get_format_05_blank() -> dict[str, Any]:
    s = get_format_05_sample()
    s["header"].update({"part_name": "", "part_number": "", "customer_name": "", "notes": ""})
    return s


def calculate_format_05(inputs: dict[str, Any]) -> dict[str, Any]:
    raw_hdr = inputs.get("header") or {}
    hdr = _normalize_header(raw_hdr, "NANVI EXPORT CNC")
    hdr.update({
        "material_spec": _s(raw_hdr, "material_spec", "EN8D / Al 6061"),
        "incoterms": _s(raw_hdr, "incoterms", "EXW Works"),
        "lead_time_weeks": _s(raw_hdr, "lead_time_weeks", "3-4 Weeks"),
        "payment_terms": _s(raw_hdr, "payment_terms", "Net 30 Days"),
        "validity_days": int(round(_f(raw_hdr, "validity_days", 30))),
    })

    base = inputs.get("baseline") or {}
    nre_in = inputs.get("nre") or {}
    tiers_in = inputs.get("tiers") or []

    mat_pc = _f(base, "material_cost_pc", 100.0)
    cnc_pc = _f(base, "cnc_machining_pc", 150.0)
    surf_pc = _f(base, "surface_treatment_pc", 20.0)
    qa_pc = _f(base, "inspection_qa_pc", 10.0)
    pack_pc = _f(base, "packaging_freight_pc", 15.0)
    margin_pct = _f(base, "margin_pct", 15.0)

    cam_cost = _f(nre_in, "cam_programming_cost", 0.0)
    fix_cost = _f(nre_in, "custom_fixture_cost", 0.0)
    fai_cost = _f(nre_in, "fai_documentation_cost", 0.0)
    total_nre = cam_cost + fix_cost + fai_cost
    amort_nre = bool(nre_in.get("amortize_nre_into_tiers", True))

    base_direct = mat_pc + cnc_pc + surf_pc + qa_pc + pack_pc
    base_margin = base_direct * (margin_pct / 100.0)
    base_unit = base_direct + base_margin

    tiers_out: list[dict[str, Any]] = []
    primary_row: dict[str, Any] | None = None
    for idx, t in enumerate(tiers_in, start=1):
        qty = max(1, int(round(_f(t, "moq_qty", 100))))
        disc = min(60.0, _f(t, "volume_discount_pct", 0.0))
        eff = min(60.0, _f(t, "batch_efficiency_pct", 0.0))
        # Batch efficiency trims machining/QA cycle rate; volume discount trims total price
        adj_cnc = cnc_pc * (1.0 - eff / 100.0)
        adj_qa = qa_pc * (1.0 - eff / 200.0)
        rec_cost = (mat_pc + adj_cnc + surf_pc + adj_qa + pack_pc) * (1.0 + margin_pct / 100.0)
        rec_after_disc = rec_cost * (1.0 - disc / 100.0)
        nre_pc = (total_nre / qty) if amort_nre else 0.0
        quoted = rec_after_disc + nre_pc
        lot_tot = quoted * qty
        row_obj = {
            "id": _s(t, "id", f"t{idx}"),
            "tier_label": _s(t, "tier_label", f"Tier {idx}"),
            "moq_qty": qty,
            "volume_discount_pct": _r2(disc),
            "batch_efficiency_pct": _r2(eff),
            "lead_time_weeks": _s(t, "lead_time_weeks", hdr["lead_time_weeks"]),
            "is_primary": bool(t.get("is_primary", idx == 3)),
            "recurring_unit_price": _r2(rec_after_disc),
            "setup_amortized_pc": _r2(nre_pc),
            "quoted_unit_price": _r2(quoted),
            "lot_total_value": _r2(lot_tot),
        }
        tiers_out.append(row_obj)
        if row_obj["is_primary"]:
            primary_row = row_obj

    if not primary_row:
        primary_row = tiers_out[min(2, len(tiers_out) - 1)] if tiers_out else {
            "tier_label": "Standard Unit",
            "moq_qty": 1,
            "recurring_unit_price": _r2(base_unit),
            "setup_amortized_pc": _r2(total_nre),
            "quoted_unit_price": _r2(base_unit),
            "lot_total_value": _r2(base_unit),
        }

    ref_qty = max(1, int(primary_row["moq_qty"]))
    ref_nre_pc = float(primary_row["setup_amortized_pc"])
    ref_total = float(primary_row["quoted_unit_price"])

    return {
        "format_id": "format_05",
        "header": hdr,
        "baseline": {
            "material_cost_pc": _r2(mat_pc),
            "cnc_machining_pc": _r2(cnc_pc),
            "surface_treatment_pc": _r2(surf_pc),
            "inspection_qa_pc": _r2(qa_pc),
            "packaging_freight_pc": _r2(pack_pc),
            "margin_pct": _r2(margin_pct),
            "base_margin_pc": _r2(base_margin),
            "base_1pc_price": _r2(base_unit),
        },
        "nre": {
            "cam_programming_cost": _r2(cam_cost),
            "custom_fixture_cost": _r2(fix_cost),
            "fai_documentation_cost": _r2(fai_cost),
            "total_nre_cost": _r2(total_nre),
            "amortize_nre_into_tiers": amort_nre,
        },
        "tiers": tiers_out,
        "summary": {
            "reference_tier_label": primary_row["tier_label"],
            "reference_moq_qty": ref_qty,
            "reference_lot_total": _r2(primary_row["lot_total_value"]),
            "total_nre_cost": _r2(total_nre),
            "total_cost_per_piece_rs": _r2(ref_total),
            "breakdown_bars": [
                {"label": "Material Baseline", "cost_pc": _r2(mat_pc), "color": "#0c6980"},
                {"label": "CNC & Finishing", "cost_pc": _r2(cnc_pc + surf_pc), "color": "#0284c7"},
                {"label": "QA & Packaging", "cost_pc": _r2(qa_pc + pack_pc), "color": "#14b8a6"},
                {"label": "NRE / Setup Amort.", "cost_pc": _r2(ref_nre_pc), "color": "#8b5cf6"},
                {"label": "Margin Baseline", "cost_pc": _r2(base_margin), "color": "#f59e0b"},
            ],
        },
    }
