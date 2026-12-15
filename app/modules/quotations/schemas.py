"""Pydantic schemas for Multi-Format Manufacturing Quotation Automation."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ProcessOperationRow(BaseModel):
    """Single manufacturing operation row in Format 01 Section B."""
    id: str = ""
    operation: str = "CNC #10"
    machine: str = "CNC LATHE"
    mhr: float | None = Field(default=180.0, ge=0)
    process_description: str = ""
    mode: Literal["timed", "fixed"] = "timed"
    nett_ct_secs: float | None = Field(default=0.0, ge=0)
    et_ratio_pct: float | None = Field(default=50.0, ge=0)
    manual_cost_pc: float | None = Field(default=0.0, ge=0)


class PackingItemRow(BaseModel):
    """Single packing material item row in Format 01 Section D."""
    id: str = ""
    item_name: str = ""
    price_pc: float = Field(default=0.0, ge=0)
    qty: float = Field(default=1.0, ge=0)


class GuicHeaderInfo(BaseModel):
    part_name: str = ""
    part_number: str = ""
    sop: str = "IMMEDIATE"
    volume_annum: float = Field(default=600.0, ge=0)
    supplier_name: str = "NSK AUTOMOTIVE"
    customer_name: str = ""
    quotation_date: str = ""
    notes: str = ""
    logo_asset_id: str = ""
    signature_asset_id: str = ""


class GuicMaterialCostInput(BaseModel):
    rm_spec_grade: str = "EN8D"
    landed_price_per_kg: float = Field(default=70.0, ge=0)
    scrap_rate_per_kg: float = Field(default=24.0, ge=0)
    input_dia_mm: float = Field(default=110.0, ge=0)
    input_length_mm: float = Field(default=35.0, ge=0)
    material_density_g_cm3: float = Field(default=7.85, gt=0)
    pi_constant: float = Field(default=3.14, gt=0)
    input_weight_override_kg: float | None = Field(default=None, ge=0)
    finish_weight_kg: float = Field(default=1.85, ge=0)
    scrap_ratio_pct: float = Field(default=80.0, ge=0, le=100)


class GuicTransportCostInput(BaseModel):
    no_of_pcs: float = Field(default=50.0, gt=0)
    distance_km: float = Field(default=150.0, ge=0)
    mileage_km_per_ltr: float = Field(default=4.0, gt=0)
    fuel_cost_per_ltr: float = Field(default=95.0, ge=0)
    exp_per_trip: float = Field(default=3000.0, ge=0)
    driver_wages: float = Field(default=800.0, ge=0)
    depreciation_cost: float = Field(default=240.0, ge=0)
    maintenance_cost: float = Field(default=404.0, ge=0)
    toll_fee: float = Field(default=300.0, ge=0)
    profit_on_trip_pct: float = Field(default=10.0, ge=0)


class GuicPackingCostInput(BaseModel):
    bin_l_mm: float = Field(default=360.0, gt=0)
    bin_w_mm: float = Field(default=260.0, gt=0)
    bin_h_mm: float = Field(default=175.0, gt=0)
    part_l_mm: float = Field(default=28.0, gt=0)
    part_w_mm: float = Field(default=155.0, gt=0)
    part_h_mm: float = Field(default=155.0, gt=0)
    part_no_of_pcs_override: float | None = Field(default=None, ge=0)
    bin_capacity_pcs_or_wt_override: float | None = Field(default=None, ge=0)
    price_per_bin: float = Field(default=400.0, ge=0)
    bins_reqd: float = Field(default=100.0, ge=0)
    assumed_bin_life_years: float = Field(default=1.0, gt=0)
    annual_vol: float = Field(default=30000.0, gt=0)
    include_bin_amortization_in_packing: bool = False
    packing_items: list[PackingItemRow] = Field(default_factory=list)


class GuicOtherCostInput(BaseModel):
    icc_pct: float = Field(default=2.5, ge=0)
    admin_pct: float = Field(default=2.5, ge=0)
    oh_pct: float = Field(default=5.0, ge=0)
    rejection_pct: float = Field(default=2.0, ge=0)
    profit_pct: float = Field(default=10.0, ge=0)
    taper_lock_bush_label: str = "TAPER LOCK BUSH"
    taper_lock_bush_cost: float = Field(default=0.0, ge=0)


class CustomSectionItemRow(BaseModel):
    """Single cost/rate item row inside a user-defined custom quotation section."""
    id: str = ""
    description: str = ""
    calc_type: Literal["fixed_pc", "rate_qty", "lump_sum", "pct_rm", "pct_proc", "pct_rm_proc"] = "fixed_pc"
    rate: float = Field(default=0.0, ge=0)
    qty: float = Field(default=1.0, ge=0)
    notes: str = ""


class CustomSectionInput(BaseModel):
    """User-defined extensible cost section (e.g. F. Tooling, G. Surface Treatment)."""
    id: str = ""
    title: str = "Additional Cost Section"
    code: str = ""
    items: list[CustomSectionItemRow] = Field(default_factory=list)


class GuicQuotationInput(BaseModel):
    header: GuicHeaderInfo = Field(default_factory=GuicHeaderInfo)
    material: GuicMaterialCostInput = Field(default_factory=GuicMaterialCostInput)
    operations: list[ProcessOperationRow] = Field(default_factory=list)
    transportation: GuicTransportCostInput = Field(default_factory=GuicTransportCostInput)
    packing: GuicPackingCostInput = Field(default_factory=GuicPackingCostInput)
    other: GuicOtherCostInput = Field(default_factory=GuicOtherCostInput)
    custom_sections: list[CustomSectionInput] = Field(default_factory=list)


class CalculateRequest(BaseModel):
    format_id: str = "format_01"
    inputs: dict[str, Any] = Field(default_factory=dict)


class SaveQuotationRequest(BaseModel):
    format_id: str = "format_01"
    status: Literal["draft", "final"] = "draft"
    project_id: str | None = None
    title: str = ""
    change_summary: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)


class UpdateQuotationRequest(BaseModel):
    status: Literal["draft", "final"] | None = None
    title: str | None = None
    change_summary: str = "Updated quotation inputs"
    inputs: dict[str, Any] | None = None


class MasterDataItemBody(BaseModel):
    id: str | None = None
    name: str
    data: dict[str, Any] = Field(default_factory=dict)
