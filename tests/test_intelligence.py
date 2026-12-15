"""Unit tests for Engineering Intelligence, GD&T, Projections, 6-DOF, and Multi-Agent Quotations."""
import pytest
from pathlib import Path
import sys

# Ensure nanvi_drawing_to_3d is on path
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from app.modules.drawing_to_3d.intelligence import (
    GDT_CATEGORIES,
    GDT_SYMBOLS,
    MATERIAL_CONDITIONS,
    DATUM_DOF_MAP,
    parse_feature_control_frame,
    calculate_bonus_tolerance,
    analyze_datum_dofs,
    extract_gdt_from_drawing_data,
    PROJECTION_TYPES,
    detect_projection_angle,
    get_projection_view_mapping,
    explain_iso_fit,
    iso_2768_tolerance,
    recommend_instrument,
    classify_cad_geometry,
    run_drawing_intelligence_graph,
    generate_manufacturing_quote,
    export_quotation_pdf,
)


def test_gdt_categories():
    assert len(GDT_CATEGORIES) == 5
    assert set(GDT_CATEGORIES.keys()) == {"Form", "Orientation", "Location", "Profile", "Runout"}
    assert GDT_CATEGORIES["Form"]["requires_datum"] is False
    assert GDT_CATEGORIES["Orientation"]["requires_datum"] is True
    assert GDT_CATEGORIES["Location"]["requires_datum"] is True
    assert GDT_CATEGORIES["Runout"]["requires_datum"] is True


def test_parse_feature_control_frame():
    # Test True Position with MMC and Datums A, B, C
    fcf = parse_feature_control_frame("[⌖|Ø0.3Ⓜ|A|B|C]")
    assert fcf is not None
    assert fcf["control_key"] == "position"
    assert fcf["symbol"] == "⌖"
    assert fcf["category"] == "Location"
    assert fcf["tolerance"] == 0.3
    assert fcf["modifier"] == "MMC"
    assert fcf["datums"] == ["A", "B", "C"]

    # Test Perpendicularity
    fcf2 = parse_feature_control_frame("⟂ 0.02 A")
    assert fcf2 is not None
    assert fcf2["control_key"] == "perpendicularity"
    assert fcf2["category"] == "Orientation"
    assert fcf2["tolerance"] == 0.02
    assert fcf2["datums"] == ["A"]

    # Test Flatness (no datum)
    fcf3 = parse_feature_control_frame("FLATNESS 0.03")
    assert fcf3 is not None
    assert fcf3["control_key"] == "flatness"
    assert fcf3["category"] == "Form"
    assert fcf3["tolerance"] == 0.03


def test_bonus_tolerance_hole_mmc():
    # Test exact case from Image 4: Ø20 ± 0.2 hole, position tol Ø0.3 at MMC, actual hole 20.1 mm
    res = calculate_bonus_tolerance(
        feature_type="hole",
        nominal_size=20.0,
        tol_plus=0.2,
        tol_minus=0.2,
        base_gdt_tolerance=0.3,
        modifier="MMC",
        actual_produced_size=20.1,
    )
    assert res["mmc_size"] == 19.8
    assert res["lmc_size"] == 20.2
    assert res["bonus_tolerance"] == 0.3
    assert res["total_allowable_tolerance"] == 0.6
    assert res["in_size_tolerance"] is True


def test_bonus_tolerance_shaft_mmc():
    # External shaft Ø20 ± 0.2, position tol Ø0.3 at MMC, actual shaft 20.0 mm
    res = calculate_bonus_tolerance(
        feature_type="shaft",
        nominal_size=20.0,
        tol_plus=0.2,
        tol_minus=0.2,
        base_gdt_tolerance=0.3,
        modifier="MMC",
        actual_produced_size=20.0,
    )
    assert res["mmc_size"] == 20.2
    assert res["lmc_size"] == 19.8
    assert res["bonus_tolerance"] == 0.2
    assert res["total_allowable_tolerance"] == 0.5
    assert res["in_size_tolerance"] is True


def test_bonus_tolerance_rfs():
    # RFS modifier gives zero bonus tolerance
    res = calculate_bonus_tolerance(
        feature_type="hole",
        nominal_size=20.0,
        tol_plus=0.2,
        tol_minus=0.2,
        base_gdt_tolerance=0.3,
        modifier="RFS",
        actual_produced_size=20.1,
    )
    assert res["bonus_tolerance"] == 0.0
    assert res["total_allowable_tolerance"] == 0.3


def test_datum_dofs():
    # Primary A, Secondary B, Tertiary C
    analysis = analyze_datum_dofs(["A", "B", "C"])
    assert analysis["constrained_count"] == 6
    assert analysis["free_count"] == 0
    assert analysis["is_fully_constrained"] is True
    assert set(analysis["constrained_axes"]) == {"Tx", "Ty", "Tz", "Rx", "Ry", "Rz"}


def test_projection_angle_detection_and_rejection():
    # 1st Angle ISO
    p1 = detect_projection_angle("Drawing per ISO 128 1st angle projection standard")
    assert p1["projection_type"] == "first_angle"
    assert "ISO" in p1["standard"]
    assert p1["view_rules"]["top_view"] == "Below Front View"

    # 3rd Angle ANSI
    p3 = detect_projection_angle("ASME Y14.3 THIRD ANGLE PROJECTION")
    assert p3["projection_type"] == "third_angle"
    assert "ANSI" in p3["standard"] or "ASME" in p3["standard"]
    assert p3["view_rules"]["top_view"] == "Above Front View"

    # 2nd & 4th Angle Rejection verification
    assert PROJECTION_TYPES["second_angle"]["status"] == "REJECTED"
    assert PROJECTION_TYPES["fourth_angle"]["status"] == "REJECTED"
    assert "overlap" in PROJECTION_TYPES["second_angle"]["rejection_reason"].lower()


def test_cad_knowledge_fits_and_instruments():
    fit_h7 = explain_iso_fit("H7")
    assert fit_h7 is not None
    assert "locating hole" in fit_h7["meaning"].lower()

    tol = iso_2768_tolerance(25.0, "m")
    assert tol == 0.2

    inst = recommend_instrument(feature_name="Thread M12x1.75")
    assert "Thread Go/No-Go" in inst

    inst_gdt = recommend_instrument(gdt_type="position")
    assert "CMM" in inst_gdt


def test_multi_agent_orchestration():
    context = {
        "text": "Part drawing 1st angle ISO standard. Material Mild Steel IS 2062. [⌖|Ø0.3Ⓜ|A|B|C] Ra 1.6",
        "dimensions": [
            {"name": "length", "value": 120.0, "unit": "mm"},
            {"name": "width", "value": 80.0, "unit": "mm"},
            {"name": "bore_diameter", "value": 20.0, "unit": "mm"},
        ],
    }
    result = run_drawing_intelligence_graph(context)
    assert result["ok"] is True
    assert "extract" in result["agents"]
    assert "features" in result["agents"]
    assert "feasible" in result["agents"]
    assert "material" in result["agents"]
    assert "process" in result["agents"]
    assert "quality" in result["agents"]
    assert "cost" in result["agents"]
    assert "risk" in result["agents"]
    assert "copilot" in result["agents"]
    assert len(result["routing"]) >= 3
    assert result["cost"]["total_estimated_unit_cost"] > 0


def test_quotation_and_pdf_export(tmp_path):
    quote = generate_manufacturing_quote({}, quantity=15, part_name="Test Flange Pin")
    assert quote["quantity"] == 15
    assert quote["breakdown"]["total_unit_price"] > 0
    assert quote["breakdown"]["batch_total_price"] == round(quote["breakdown"]["total_unit_price"] * 15, 2)

    pdf_file = tmp_path / "quote_test.pdf"
    out = export_quotation_pdf(quote, pdf_file)
    assert out.exists()
    assert out.stat().st_size > 0
