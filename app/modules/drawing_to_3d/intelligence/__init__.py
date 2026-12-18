"""Nanvi Engineering Drawing Intelligence & Multi-Agent Orchestration Module.
Combines:
1. GD&T (Geometric Dimensioning & Tolerancing) Form, Orientation, Location, Profile, Runout
2. Material Condition Modifiers (MMC, LMC, RFS) & Bonus Tolerances
3. Datum Reference Frames & 6 Degrees of Freedom (DOF) Constraint Solvers
4. Angle Projection (1st Angle ISO vs 3rd Angle ANSI) View Mapping
5. Multi-Agent Orchestration (Extract, Features, Feasibility, Material, Process, Quality, Cost, Risk, Copilot)
6. Automated Quotation & Manufacturing Reports
"""
from .gdt import (
    GDT_CATEGORIES,
    GDT_SYMBOLS,
    VALID_GDT_CATEGORIES,
    VALID_GDT_CONTROL_KEYS,
    GDT_ALLOWED_SYMBOLS,
    NON_GDT_REJECT_SYMBOLS,
    MATERIAL_CONDITIONS,
    DATUM_DOF_MAP,
    normalize_gdt_control_key,
    is_valid_gdt_control,
    parse_feature_control_frame,
    calculate_bonus_tolerance,
    analyze_datum_dofs,
    extract_gdt_from_drawing_data,
    evaluate_gdt_characteristic_feasibility,
)
from .projection import (
    PROJECTION_TYPES,
    detect_projection_angle,
    get_projection_view_mapping,
)
from .cad_knowledge import (
    ISO_FIT_GUIDE,
    ISO_2768_LINEAR,
    METRIC_COARSE_PITCH,
    explain_iso_fit,
    iso_2768_tolerance,
    recommend_instrument,
    classify_cad_geometry,
    extract_cad_annotations,
)
from .orchestrator import run_drawing_intelligence_graph
from .quotation import generate_manufacturing_quote, export_quotation_pdf

__all__ = [
    "GDT_CATEGORIES",
    "GDT_SYMBOLS",
    "VALID_GDT_CATEGORIES",
    "VALID_GDT_CONTROL_KEYS",
    "GDT_ALLOWED_SYMBOLS",
    "NON_GDT_REJECT_SYMBOLS",
    "MATERIAL_CONDITIONS",
    "DATUM_DOF_MAP",
    "normalize_gdt_control_key",
    "is_valid_gdt_control",
    "parse_feature_control_frame",
    "calculate_bonus_tolerance",
    "analyze_datum_dofs",
    "extract_gdt_from_drawing_data",
    "evaluate_gdt_characteristic_feasibility",
    "PROJECTION_TYPES",
    "detect_projection_angle",
    "get_projection_view_mapping",
    "ISO_FIT_GUIDE",
    "ISO_2768_LINEAR",
    "METRIC_COARSE_PITCH",
    "explain_iso_fit",
    "iso_2768_tolerance",
    "recommend_instrument",
    "classify_cad_geometry",
    "extract_cad_annotations",
    "run_drawing_intelligence_graph",
    "generate_manufacturing_quote",
    "export_quotation_pdf",
]
