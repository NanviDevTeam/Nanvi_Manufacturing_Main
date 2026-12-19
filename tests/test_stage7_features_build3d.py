"""Pytest suite for Stage 7: features.py and build3d.py (TURNED revolve & PRISMATIC extrude -> STEP + STL)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from inspection.associate import associate_characteristics
from inspection.build3d import build_solid_from_features, load_cadquery
from inspection.detect import detect_items
from inspection.features import extract_features
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.model_patterns import PATTERNS, build_pattern_workplane, detect_pattern_key, resolve_model_pattern
from inspection.parser import parse_dimension
from inspection.validate import validate_items
from inspection.validate3d import validate_3d_model
from inspection.views import analyze_views


def test_turned_spacer_features_revolve_exact_nominal_step_stl(tmp_path: Path) -> None:
    """Turned part with 2x counterbores, through bore, 2x 45-deg chamfers builds via half-profile revolve."""
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED", "confidence": 0.94, "needs_review": False},
        "views": [
            {
                "id": 1,
                "label": "Front View",
                "type": "front",
                "ignore_for_inspection": False,
                "dims_in_view": [
                    {"id": "d_od", "cls": "diameter_dim", "text": "Ø24 ±0.2", "parsed": parse_dimension("Ø24 ±0.2")},
                    {"id": "d_len", "cls": "linear_dim", "text": "46.9 ±0.2", "parsed": parse_dimension("46.9 ±0.2")},
                    {"id": "d_ch", "cls": "chamfer_dim", "text": "2x 45° / 0.5", "parsed": parse_dimension("2x 45° / 0.5")},
                    # Reference dimension must NEVER be used as CAD geometry
                    {"id": "d_ref", "cls": "linear_dim", "text": "(99.9)", "parsed": parse_dimension("(99.9)")},
                ],
            },
            {
                "id": 2,
                "label": "Section A-A",
                "type": "section",
                "ignore_for_inspection": False,
                "dims_in_view": [
                    {"id": "d_thru", "cls": "diameter_dim", "text": "Ø10.3 +0.2/0", "parsed": parse_dimension("Ø10.3 +0.2/0")},
                    {"id": "d_cb_dia", "cls": "diameter_dim", "text": "2x Ø17.5 ±0.2", "parsed": parse_dimension("2x Ø17.5 ±0.2")},
                    {"id": "d_cb_dep", "cls": "linear_dim", "text": "2x 3 ±0.1", "parsed": parse_dimension("2x 3 ±0.1")},
                ],
            },
        ],
    }

    feat_spec = extract_features(views_res)
    assert feat_spec["part_class"] == "TURNED"
    assert feat_spec["unit"] == "mm"
    by_type = {f["type"]: f for f in feat_spec["features"]}

    # Verify nominals used (NOT tolerance limits!) + 2x quantity + section provenance
    assert by_type["outer_cylinder"]["diameter"] == pytest.approx(24.0)
    assert by_type["outer_cylinder"]["length"] == pytest.approx(46.9)
    assert by_type["through_hole"]["diameter"] == pytest.approx(10.3)
    assert by_type["through_hole"]["source_view_type"] == "section"
    assert by_type["counterbore"]["diameter"] == pytest.approx(17.5)
    assert by_type["counterbore"]["depth"] == pytest.approx(3.0)
    assert by_type["counterbore"]["qty"] == 2
    assert by_type["counterbore"]["at"] == "both_ends"
    assert by_type["chamfer"]["size"] == pytest.approx(0.5)
    assert by_type["chamfer"]["angle"] == pytest.approx(45.0)
    assert by_type["chamfer"]["qty"] == 2

    build_res = build_solid_from_features(feat_spec, out_dir=tmp_path, stem="spacer_turned")
    assert build_res["ok"] is True
    assert build_res["backend"] == "cadquery"
    step_p = Path(build_res["step_path"])
    stl_p = Path(build_res["stl_path"])
    assert step_p.is_file() and step_p.stat().st_size > 1000
    assert stl_p.is_file() and stl_p.stat().st_size > 1000

    # Bounding box check (24 x 24 x 46.9 mm)
    bb = build_res["bounding_box_mm"]
    assert bb["xlen"] == pytest.approx(24.0, abs=0.05)
    assert bb["ylen"] == pytest.approx(24.0, abs=0.05)
    assert bb["zlen"] == pytest.approx(46.9, abs=0.05)

    # Analytical volume verification: outer - thru bore - 2 counterbores - small chamfers
    v_outer = math.pi * (12.0 ** 2) * 46.9
    v_thru = math.pi * (5.15 ** 2) * (46.9 - 6.0)
    v_cb = 2.0 * math.pi * (8.75 ** 2) * 3.0
    expected_approx = v_outer - v_thru - v_cb
    assert abs(build_res["volume_mm3"] - expected_approx) / expected_approx < 0.015


def test_explicit_dimensions_in_ignored_isometric_view_are_preserved() -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED"},
        "views": [
            {
                "id": 1,
                "label": "Isometric View",
                "type": "isometric",
                "ignore_for_inspection": True,
                "dims_in_view": [
                    {"id": "d_od", "cls": "diameter_dim", "text": "Ø70 ±0.25", "parsed": parse_dimension("Ø70 ±0.25")},
                ],
            },
            {
                "id": 2,
                "label": "Section A-A",
                "type": "section",
                "ignore_for_inspection": False,
                "dims_in_view": [
                    {"id": "d_length", "cls": "linear_dim", "text": "25", "parsed": parse_dimension("25")},
                ],
            },
        ],
    }

    spec = extract_features(views_res)
    outer = next(feature for feature in spec["features"] if feature["type"] == "outer_cylinder")

    assert outer["diameter"] == pytest.approx(70.0)
    assert outer["length"] == pytest.approx(25.0)
    assert outer["source_view_type"] == "isometric"


def test_unballooned_pdf_diameter_callout_is_recovered_for_model_features() -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED"},
        "drawing_tokens": [{"text": "@70�0.25", "bbox": [100, 100, 80, 20]}],
        "views": [
            {
                "id": 1,
                "label": "Isometric View",
                "type": "isometric",
                "ignore_for_inspection": True,
                "dims_in_view": [
                    {"id": "d_bore", "cls": "diameter_dim", "text": "Ø54.96", "parsed": parse_dimension("Ø54.96"), "bbox": [400, 200, 80, 20], "view_label": "SECTION A-A"},
                ],
            },
            {
                "id": 2,
                "label": "Detail C",
                "type": "detail",
                "ignore_for_inspection": False,
                "dims_in_view": [
                    {"id": "d_length", "cls": "linear_dim", "text": "26", "parsed": parse_dimension("26")},
                ],
            },
        ],
    }

    spec = extract_features(views_res)
    by_type = {feature["type"]: feature for feature in spec["features"]}

    assert by_type["outer_cylinder"]["diameter"] == pytest.approx(70.0)
    assert by_type["outer_cylinder"]["length"] == pytest.approx(26.0)
    assert by_type["through_hole"]["diameter"] == pytest.approx(54.96)
    assert any("unballooned diameter callout" in warning for warning in spec["build_warnings"])


def test_prismatic_inch_block_cuts_slots_fillets_chamfers_and_warnings(tmp_path: Path) -> None:
    """Prismatic inch-unit build consistently scales to mm, cuts holes/slots, applies chamfers last, and logs unclear items."""
    feature_spec = {
        "part_class": "PRISMATIC",
        "unit": "in",
        "features": [
            {"type": "base_block", "length": 4.0, "width": 2.0, "thickness": 1.0},
            {"type": "hole", "diameter": 0.5, "position": [0.75, 1.0], "through": True},
            {"type": "hole", "diameter": 0.5, "position": [3.25, 1.0], "through": False, "depth": 0.5},
            {"type": "slot", "length": 1.0, "width": 0.3, "angle": 0.0, "position": [2.0, 1.0], "through": True},
            {"type": "hole", "diameter": 0.25, "position": None, "through": True},  # unclear position -> must warn, never invent!
            {"type": "chamfer", "size": 0.06, "angle": 45, "qty": 4},
        ],
    }

    res = build_solid_from_features(feature_spec, out_dir=tmp_path, stem="block_in")
    assert res["ok"] is True
    assert res["unit_source"] == "in"
    assert res["inch_to_mm_factor"] == pytest.approx(25.4)
    assert any("missing XY position" in w for w in res["build_warnings"])

    bb = res["bounding_box_mm"]
    assert bb["xlen"] == pytest.approx(4.0 * 25.4, abs=0.1)
    assert bb["ylen"] == pytest.approx(2.0 * 25.4, abs=0.1)
    assert bb["zlen"] == pytest.approx(1.0 * 25.4, abs=0.1)
    assert Path(res["step_path"]).is_file()
    assert Path(res["stl_path"]).is_file()


def test_missing_envelope_dimensions_never_invented_silently(tmp_path: Path) -> None:
    bad_turned = build_solid_from_features(
        {"part_class": "TURNED", "unit": "mm", "features": [{"type": "outer_cylinder", "diameter": 24.0, "length": None}]},
        out_dir=tmp_path,
    )
    assert bad_turned["ok"] is False
    assert any("length" in w.lower() for w in bad_turned["build_warnings"])

    bad_prism = build_solid_from_features(
        {"part_class": "PRISMATIC", "unit": "mm", "features": [{"type": "base_block", "length": 100.0, "width": 50.0, "thickness": None}]},
        out_dir=tmp_path,
    )
    assert bad_prism["ok"] is False
    assert any("thickness" in w.lower() for w in bad_prism["build_warnings"])


@pytest.mark.parametrize("part_class", ["PRISMATIC", "TURNED"])
def test_unscaled_dimensionless_drawing_does_not_invent_model_dimensions(tmp_path: Path, part_class: str) -> None:
    """Uncalibrated pixels cannot establish physical dimensions for a trustworthy CAD solid."""
    spec = extract_features({
        "unit": "mm",
        "part_classification": {"part_class": part_class},
        "views": [{
            "id": 1,
            "label": "Front View",
            "type": "front",
            "bbox": [20, 20, 500, 300],
            "_geom": {"geometry_bbox_px": [60, 70, 400, 180]},
        }],
    })

    result = build_solid_from_features(spec, out_dir=tmp_path / part_class.lower(), stem="provisional")

    assert result["ok"] is False
    assert result["build_warnings"]
    assert any("calibrated" in warning.lower() or "missing" in warning.lower() for warning in result["build_warnings"])
    if part_class == "TURNED":
        envelope = next(feature for feature in spec["features"] if feature["type"] == "outer_cylinder")
        assert envelope["diameter"] is None
        assert envelope["length"] is None
    else:
        envelope = next(feature for feature in spec["features"] if feature["type"] == "base_block")
        assert envelope["length"] is None
        assert envelope["width"] is None
        assert envelope["thickness"] is None


def test_geometry_ignores_dimensions_flagged_as_ocr_outliers() -> None:
    """A part number misread as a dimension must not become the CAD envelope."""
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED", "confidence": 0.98, "evidence": ["SPACER"]},
        "views": [{"id": 1, "label": "Front", "type": "front", "dims_in_view": []}],
    }
    characteristics = [
        {
            "id": "bad_ocr", "view_id": 1, "cls": "diameter_dim", "characteristic": "0591+.0000",
            "parsed": {"nominal": 15011.4, "unit": "mm"},
            "validation_flags": ["out_of_size_range", "invalid_limits"],
        },
        {
            "id": "valid_length", "view_id": 1, "cls": "linear_dim", "characteristic": "40",
            "parsed": {"nominal": 40, "unit": "mm"},
        },
        {
            "id": "valid_diameter", "view_id": 1, "cls": "diameter_dim", "characteristic": "Ø20",
            "parsed": {"nominal": 20, "unit": "mm", "type": "diameter"},
        },
    ]

    spec = extract_features(views_res, characteristics)
    outer = next(f for f in spec["features"] if f["type"] == "outer_cylinder")
    assert outer["diameter"] == pytest.approx(20)
    assert outer["length"] == pytest.approx(40)
    assert any("out_of_size_range" in warning for warning in spec["build_warnings"])


def test_geometry_uses_nominal_when_ocr_tolerance_limits_are_invalid() -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED", "confidence": 0.98, "evidence": ["PULLEY"]},
        "views": [{"id": 1, "label": "Section A-A", "type": "section", "dims_in_view": []}],
    }
    characteristics = [
        {
            "id": "outer_diameter",
            "view_id": 1,
            "cls": "diameter_dim",
            "text": "@72.40",
            "parsed": {"nominal": 72.4, "min": 74.4, "max": 70.4, "type": "diameter", "unit": "mm"},
            "validation_flags": ["invalid_limits"],
        },
        {
            "id": "overall_length",
            "view_id": 1,
            "cls": "linear_dim",
            "text": "35±0.1",
            "parsed": {"nominal": 35, "min": 34.9, "max": 35.1, "unit": "mm"},
        },
    ]

    spec = extract_features(views_res, characteristics, value_mode="max")
    outer = next(feature for feature in spec["features"] if feature["type"] == "outer_cylinder")

    assert outer["diameter"] == pytest.approx(72.4)
    assert outer["length"] == pytest.approx(35.1)
    assert any("nominal value from OCR dimension" in warning for warning in spec["build_warnings"])


def test_pattern_matcher_requires_a_unique_pattern_and_uses_catalog_bindings() -> None:
    for drawing_text, expected_key in [
        ("S101D simple pulley ring", "simple_pulley_ring"),
        ("I83513A4031 idler pulley", "smooth_idler_pulley"),
        ("I8389A2063 sleeve", "i8389a2063_sleeve"),
        ("M&M S101 gasoline grooved idler pulley", "poly_v_pulley_4pk"),
        ("18327A5111 hollow idler pulley", "hollow_idler_pulley_groove"),
        ("I8327A5111A hollow idler pulley", "hollow_idler_pulley_groove"),
        ("TATA 6PK multi-rib pulley", "poly_v_pulley_4pk"),
        ("183256A4215 pulley hub hex", "pulley_hub_hex"),
        ("T43228 eccentric sleeve", "eccentric_sleeve"),
        ("18394A6029 stepped sleeve", "stepped_sleeve"),
        ("T39406 stepped shaft", "stepped_shaft"),
    ]:
        assert detect_pattern_key(drawing_text) == expected_key
    assert detect_pattern_key("generic pulley drawing") is None
    assert detect_pattern_key("", drawing_name="T43228A2J2150-A_ECR50281.pdf") == "eccentric_sleeve"

    features = [
        {"type": "outer_cylinder", "diameter": 74.0, "length": 19.0},
        {"type": "through_hole", "diameter": 39.96},
        {"type": "groove_pattern", "count": 4, "pitch": 3.56, "angle": 40.0, "depth": 2.492, "depth_estimated": True},
    ]

    pattern, warnings = resolve_model_pattern("4PK multi-rib pulley", features, "mm")

    assert pattern is not None
    params = pattern["parameters"]
    assert params["flange_od"] == pytest.approx(74.0)
    assert params["peak_od"] == pytest.approx(72.4)
    assert params["bore_id"] == pytest.approx(39.96)
    assert params["total_width"] == pytest.approx(19.0)
    assert params["num_grooves"] == pytest.approx(4.0)
    assert params["groove_pitch"] == pytest.approx(3.56)
    assert pattern["parameter_sources"]["flange_od"] == "drawing feature outer_cylinder.diameter"
    assert any("template values" in warning for warning in warnings)
    assert any("estimated groove depth" in warning for warning in warnings)


def test_extractor_matches_registered_pattern_from_drawing_filename() -> None:
    spec = extract_features(
        {
            "unit": "mm",
            "drawing_text": "",
            "part_classification": {"part_class": "TURNED"},
            "views": [],
        },
        drawing_name="T43228A2J2150-A_ECR50281.pdf",
    )

    assert spec["model_pattern"]["key"] == "eccentric_sleeve"
    assert any("template values" in warning for warning in spec["build_warnings"])


def test_low_confidence_estimates_do_not_replace_registered_pattern_parameters() -> None:
    pattern, warnings = resolve_model_pattern(
        "",
        [{
            "type": "outer_cylinder",
            "diameter": 35.2,
            "length": 26.3,
            "estimated": True,
            "confidence": 0.38,
        }],
        "mm",
        drawing_name="T43228A2J2150-A_ECR50281.pdf",
    )

    assert pattern is not None
    assert pattern["parameters"]["flange_od"] == pytest.approx(PATTERNS["eccentric_sleeve"]["params"]["flange_od"])
    assert pattern["parameters"]["total_length"] == pytest.approx(PATTERNS["eccentric_sleeve"]["params"]["total_length"])
    assert pattern["parameter_sources"]["flange_od"] == "registered pattern template"
    assert any("template values" in warning for warning in warnings)


def test_pattern_resolution_converts_source_units_to_mm() -> None:
    pattern, _ = resolve_model_pattern(
        "simple pulley ring",
        [
            {"type": "outer_cylinder", "diameter": 2.0, "length": 1.0},
            {"type": "through_hole", "diameter": 0.5},
        ],
        "in",
    )

    assert pattern is not None
    assert pattern["parameters"]["outer_diameter"] == pytest.approx(50.8)
    assert pattern["parameters"]["bore_diameter"] == pytest.approx(12.7)
    assert pattern["parameters"]["width"] == pytest.approx(25.4)


def test_pattern_bindings_can_select_dimension_values_declared_in_catalog() -> None:
    pattern, warnings = resolve_model_pattern(
        "I8389A2063 sleeve",
        [
            {"type": "outer_cylinder", "diameter": 30.101, "length": 37.15, "estimated": True},
            {"type": "through_hole", "diameter": 18.8},
            {"type": "step", "diameter": 20.0, "length": 26.3},
        ],
        "mm",
        dimensions=[
            {"id": "length", "nominal": 37.15, "cls": "linear_dim", "view_type": "front", "text": "37.15"},
            {"id": "od", "nominal": 26.0 / 25.4, "source_unit": "in", "cls": "linear_dim", "view_type": "front", "text": "1.0236"},
            {"id": "shaft_od", "nominal": 20.0, "cls": "diameter_dim", "view_type": "front", "text": "Ø20"},
            {"id": "shaft_length", "nominal": 26.3, "cls": "linear_dim", "view_type": "front", "text": "26.3"},
            {"id": "bore", "nominal": 11.0, "cls": "linear_dim", "view_type": "section", "text": "11"},
            {"id": "chamfer", "nominal": 0.5, "cls": "linear_dim", "text": "0.5"},
        ],
    )

    assert pattern is not None
    assert pattern["parameters"]["flange_od"] == pytest.approx(26.0)
    assert pattern["parameters"]["bore_id"] == pytest.approx(11.0)
    assert pattern["parameter_sources"]["flange_od"] == "drawing dimension 1.0236"
    assert pattern["parameter_dimensions"]["bore_id"]["id"] == "bore"
    assert pattern["parameter_dimensions"]["shaft_od"]["id"] == "shaft_od"
    assert warnings == []


def test_view_scale_outliers_use_consistent_same_ratio_views() -> None:
    from inspection.views import _calibrate_pixels_to_units

    pixel_scales = [15.8, 12.3, 25.0, 66.1, 120.7]
    views = [
        {
            "id": index,
            "type": "front",
            "scale": {
                "calibrated": True,
                "px_per_unit": scale,
                "ratio": 2.0,
                "unit": "mm",
            },
            "bbox": [0, 0, index * 10, 10],
            "dims_in_view": [],
            "_geom": {"geometry_bbox_px": [0, 0, 10, 10]},
        }
        for index, scale in enumerate(pixel_scales, start=1)
    ]

    _calibrate_pixels_to_units(views, "mm", {"ratio": 2.0})

    assert [view["scale"]["px_per_unit"] for view in views] == pytest.approx([25.0] * 5)
    assert views[0]["scale"]["calibration_method"] == "cross_view_scale_consistency"
    assert views[2]["scale"].get("calibration_method") != "cross_view_scale_consistency"


def test_pulley_bore_is_not_mistaken_for_groove_peak_diameter() -> None:
    pattern, warnings = resolve_model_pattern(
        "4PK multi-rib pulley",
        [
            {"type": "outer_cylinder", "diameter": 72.4, "length": 35.0},
            {"type": "through_hole", "diameter": 33.0},
        ],
        "mm",
    )

    assert pattern is not None
    assert pattern["parameters"]["bore_id"] == pytest.approx(33.0)
    assert pattern["parameters"]["peak_od"] == pytest.approx(70.8)
    assert pattern["parameter_sources"]["peak_od"] == "template offset applied to live flange_od"
    assert any("derived from template geometry" in warning for warning in warnings)


def test_stepped_shaft_binds_only_semantic_step_features() -> None:
    no_steps, no_step_warnings = resolve_model_pattern(
        "T39406 stepped shaft",
        [
            {"type": "outer_cylinder", "diameter": 28.5, "length": 46.3},
            {"type": "through_hole", "diameter": 11.0},
        ],
        "mm",
    )
    with_steps, _ = resolve_model_pattern(
        "T39406 stepped shaft",
        [
            {"type": "outer_cylinder", "diameter": 28.5, "length": 46.3},
            {"type": "through_hole", "diameter": 11.0},
            {"type": "step", "diameter": 16.0, "length": 12.0, "unit": "mm"},
            {"type": "step", "diameter": 11.0, "length": 16.0, "unit": "mm"},
        ],
        "mm",
    )

    assert no_steps is not None and with_steps is not None
    assert no_steps["parameters"]["d_mid"] == pytest.approx(PATTERNS["stepped_shaft"]["params"]["d_mid"])
    assert no_steps["parameters"]["d_shaft"] == pytest.approx(PATTERNS["stepped_shaft"]["params"]["d_shaft"])
    assert any("d_mid" in warning and "d_shaft" in warning for warning in no_step_warnings)
    assert with_steps["parameters"]["d_mid"] == pytest.approx(16.0)
    assert with_steps["parameters"]["d_shaft"] == pytest.approx(11.0)

    one_step, one_step_warnings = resolve_model_pattern(
        "T39406 stepped shaft",
        [
            {"type": "outer_cylinder", "diameter": 37.508, "length": 51.8},
            {"type": "step", "diameter": 29.0, "length": 0.5, "unit": "mm"},
        ],
        "mm",
    )
    assert one_step is not None
    assert one_step["parameters"]["d_mid"] == pytest.approx(29.0)
    assert one_step["parameters"]["d_shaft"] == pytest.approx(PATTERNS["stepped_shaft"]["params"]["d_shaft"])
    assert any("already bound" in warning for warning in one_step_warnings)
    assert build_pattern_workplane(load_cadquery(), one_step).val().isValid()


def test_extracted_features_attach_matched_pattern_with_review_warning() -> None:
    spec = extract_features({
        "unit": "mm",
        "part_classification": {"part_class": "TURNED"},
        "drawing_text": "4PK MULTI-RIB PULLEY",
        "views": [],
    })

    assert spec["model_pattern"]["key"] == "poly_v_pulley_4pk"
    assert any("template values" in warning for warning in spec["build_warnings"])


def test_all_registered_pattern_templates_build_valid_solids() -> None:
    cq = load_cadquery()

    for key, pattern in PATTERNS.items():
        workplane = build_pattern_workplane(cq, {"key": key, "parameters": pattern["params"]})
        shape = workplane.val()
        assert shape.isValid(), key
        assert shape.Volume() > 1.0, key


def test_pulley_pattern_axial_axis_is_aligned_to_global_z() -> None:
    cq = load_cadquery()
    pattern = PATTERNS["poly_v_pulley_4pk"]
    shape = build_pattern_workplane(cq, {"key": "poly_v_pulley_4pk", "parameters": pattern["params"]}).val()
    bounds = shape.BoundingBox()

    assert bounds.xlen == pytest.approx(pattern["params"]["flange_od"])
    assert bounds.ylen == pytest.approx(pattern["params"]["flange_od"])
    assert bounds.zlen == pytest.approx(pattern["params"]["total_width"])


def test_failed_registered_pattern_does_not_substitute_generic_geometry() -> None:
    result = build_solid_from_features({
        "part_class": "TURNED",
        "unit": "mm",
        "features": [{"type": "outer_cylinder", "diameter": 20.0, "length": 10.0}],
        "model_pattern": {"key": "missing_pattern", "parameters": {}},
    })

    assert result["ok"] is False
    assert any("refusing to substitute different geometry" in warning for warning in result["build_warnings"])


def test_hollow_turned_spacer_uses_paired_end_profile_radii() -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {
            "part_class": "TURNED", "confidence": 0.98,
            "evidence": ["Printed drawing title identifies turned component ('SPACER')."],
        },
        "views": [{"id": 2, "label": "Front", "type": "front", "dims_in_view": []}],
    }
    characteristics = [
        {"id": "inner_r", "view_id": 2, "cls": "radius_dim", "characteristic": "R88.2", "parsed": {"nominal": 88.2}},
        {"id": "outer_r", "view_id": 2, "cls": "radius_dim", "characteristic": "R91.8", "parsed": {"nominal": 91.8}},
        {"id": "length", "view_id": 2, "cls": "linear_dim", "characteristic": "40", "parsed": {"nominal": 40}},
    ]

    spec = extract_features(views_res, characteristics)
    by_type = {f["type"]: f for f in spec["features"]}
    assert by_type["outer_cylinder"]["diameter"] == pytest.approx(183.6)
    assert by_type["outer_cylinder"]["length"] == pytest.approx(40)
    assert by_type["through_hole"]["diameter"] == pytest.approx(176.4)


def test_pulley_groove_callout_builds_visible_v_grooves(tmp_path: Path) -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED", "confidence": 0.98, "evidence": ["PULLEY"]},
        "drawing_text": "GROOVED PULLEY OVER 2.5 GAGE BALL BORE ID FREE OF PAINT",
        "drawing_tokens": [
            {"text": "GAGE", "bbox": [1161, 1031, 76, 35]},
            {"text": "BALL", "bbox": [1256, 1031, 75, 35]},
            {"text": "2.5", "bbox": [1290, 995, 57, 35]},
            {"text": "74.0", "bbox": [1202, 1080, 77, 35]},
            {"text": "40", "bbox": [783, 1305, 37, 35]},
            {"text": "23", "bbox": [821, 1252, 38, 35]},
        ],
        "views": [
            {"id": 2, "label": "Section A-A", "type": "section", "bbox": [964, 291, 1590, 1356], "dims_in_view": []},
            {"id": 3, "label": "Top View", "type": "top", "bbox": [236, 572, 790, 605], "dims_in_view": []},
            {"id": 4, "label": "Detail A", "type": "detail", "bbox": [54, 1223, 1353, 812], "dims_in_view": []},
        ],
    }
    characteristics = [
        {"id": "outer_guess", "view_id": 3, "cls": "linear_dim", "text": "72.4", "bbox": [703, 712, 162, 35], "parsed": {"nominal": 72.4}},
        {"id": "bore", "view_id": 2, "cls": "diameter_dim", "text": "Ø39.96", "bbox": [2188, 617, 191, 53], "parsed": {"nominal": 39.96, "type": "diameter"}},
        {"id": "gage_ball", "view_id": 2, "cls": "diameter_dim", "text": "Ø2.5", "bbox": [1290, 995, 57, 35], "parsed": {"nominal": 2.5, "type": "diameter"}},
        {"id": "gage_measure", "view_id": 2, "cls": "diameter_dim", "text": "Ø74.0", "bbox": [1202, 1080, 77, 35], "parsed": {"nominal": 74.0, "type": "diameter"}},
        {"id": "shoulder", "view_id": 2, "cls": "linear_dim", "text": "2X58.40", "bbox": [1165, 1153, 135, 35], "parsed": {"nominal": 58.4, "qty": 2}},
        {"id": "groove_pitch", "view_id": 2, "cls": "linear_dim", "text": "5X3.56 ±0.05", "parsed": {"nominal": 3.56, "qty": 5}},
        {"id": "part_width", "view_id": 2, "cls": "linear_dim", "text": "25.5", "bbox": [1967, 1505, 153, 71], "parsed": {"nominal": 25.5}},
        {"id": "flank_angle", "view_id": 4, "cls": "angle_dim", "text": "23° ±1°", "bbox": [821, 1252, 64, 88], "balloon_number": 23, "parsed": {"nominal": 23, "type": "angle"}},
    ]

    spec = extract_features(views_res, characteristics)
    by_type = {f["type"]: f for f in spec["features"]}
    assert by_type["outer_cylinder"]["diameter"] == pytest.approx(72.4)
    assert by_type["outer_cylinder"]["length"] == pytest.approx(25.5)
    assert by_type["through_hole"]["diameter"] == pytest.approx(39.96)
    assert "through_hole" in by_type and by_type["through_hole"]["diameter"] != pytest.approx(2.5)
    groove = by_type["groove_pattern"]
    assert groove["count"] == 6
    assert groove["pitch"] == pytest.approx(3.56)
    assert groove["angle"] == pytest.approx(40)
    assert groove["depth_estimated"] is True

    built = build_solid_from_features(spec, out_dir=tmp_path, stem="grooved_pulley")
    assert built["ok"] is True
    assert built["solid_valid"] is True
    assert any(f["type"] == "groove_pattern" for f in built["features_applied"])
    assert any("depth" in warning.lower() and "estimated" in warning.lower() for warning in built["build_warnings"])


def test_pulley_recovers_missed_end_view_od_and_section_length(tmp_path: Path, monkeypatch) -> None:
    from inspection import ingest

    monkeypatch.setattr(
        ingest,
        "_run_rapidocr",
        lambda crop, page: [{
            "text": "72.40",
            "bbox": [145, 130, 70, 24],
            "confidence": 0.99,
        }],
    )
    views_res = {
        "unit": "mm",
        "drawing_text": "GROOVED IDLER PULLEY",
        "part_classification": {
            "part_class": "TURNED",
            "confidence": 0.98,
            "evidence": ["PULLEY"],
        },
        "drawing_tokens": [
            {"text": "35±0.1", "bbox": [810, 290, 80, 25]},
            {"text": "40°", "bbox": [190, 520, 45, 25]},
            {"text": "23", "bbox": [120, 515, 24, 24]},
        ],
        "views": [
            {"id": 1, "label": "Top View", "type": "top", "bbox": [100, 100, 300, 300]},
            {"id": 2, "label": "Section A-A", "type": "section", "bbox": [500, 100, 300, 500]},
            {"id": 3, "label": "Detail A", "type": "detail", "bbox": [100, 500, 300, 200]},
        ],
    }
    characteristics = [
        {
            "id": "inner_diameter",
            "view_id": 2,
            "cls": "diameter_dim",
            "text": "Ø33",
            "parsed": {"nominal": 33, "type": "diameter"},
        },
        {
            "id": "groove_pitch",
            "view_id": 2,
            "cls": "linear_dim",
            "text": "3X3.56±0.05",
            "parsed": {"nominal": 3.56, "qty": 3},
        },
        {
            "id": "groove_angle",
            "view_id": 3,
            "cls": "angle_dim",
            "text": "40°±1°",
            "bbox": [180, 515, 70, 32],
            "parsed": {"nominal": 40, "type": "angle"},
        },
        {
            "id": "angle_balloon",
            "view_id": 3,
            "cls": "linear_dim",
            "text": "23",
            "bbox": [120, 515, 24, 24],
            "parsed": {"nominal": 23, "type": "linear"},
        },
    ]

    spec = extract_features(
        views_res,
        characteristics,
        gray=np.full((800, 800), 255, dtype=np.uint8),
    )
    by_type = {feature["type"]: feature for feature in spec["features"]}
    assert by_type["outer_cylinder"]["diameter"] == pytest.approx(72.4)
    assert by_type["outer_cylinder"]["length"] == pytest.approx(35)
    assert by_type["outer_cylinder"]["estimated"] is True
    assert by_type["groove_pattern"]["count"] == 4
    assert by_type["groove_pattern"]["angle"] == pytest.approx(40)

    built = build_solid_from_features(spec, out_dir=tmp_path, stem="recovered_pulley")
    assert built["ok"] is True and built["solid_valid"] is True
    assert built["bounding_box_mm"]["xlen"] == pytest.approx(72.4)
    assert built["bounding_box_mm"]["zlen"] == pytest.approx(35)
    assert any(feature["type"] == "groove_pattern" for feature in built["features_applied"])
    assert not any("outside the turned-part axial envelope" in warning for warning in built["build_warnings"])


def test_turned_step_quantity_two_applies_steps_at_both_ends(tmp_path: Path) -> None:
    built = build_solid_from_features(
        {
            "part_class": "TURNED",
            "unit": "mm",
            "features": [
                {"type": "outer_cylinder", "diameter": 30, "length": 20},
                {"type": "step", "diameter": 20, "length": 5, "qty": 2},
            ],
        },
        out_dir=tmp_path,
        stem="double_end_step",
    )
    assert built["ok"] is True
    assert built["solid_valid"] is True
    assert built["bounding_box_mm"]["zlen"] == pytest.approx(20)
    assert built["volume_mm3"] == pytest.approx(math.pi * (100 * 10 + 225 * 10), rel=1e-5)


def test_turned_center_step_recesses_only_the_middle_section(tmp_path: Path) -> None:
    built = build_solid_from_features(
        {
            "part_class": "TURNED",
            "unit": "mm",
            "features": [
                {"type": "outer_cylinder", "diameter": 30, "length": 20},
                {"type": "step", "diameter": 20, "length": 10, "at": "center"},
            ],
        },
        out_dir=tmp_path,
        stem="center_step",
    )
    expected_volume = math.pi * (225 * 20 - (225 - 100) * 10)
    assert built["ok"] is True
    assert built["solid_valid"] is True
    assert built["bounding_box_mm"]["zlen"] == pytest.approx(20)
    assert built["volume_mm3"] == pytest.approx(expected_volume, rel=1e-5)


def test_end_to_end_stage1_to_7_on_spacer_sample(tmp_path: Path) -> None:
    """Full Stages 1->7 end-to-end on real turned spacer sample `samples/pdf1.png` (OUTSIDE TUBE Ø95/Ø85/64mm)."""
    sample_path = Path(__file__).resolve().parent.parent / "samples" / "pdf1.png"
    if not sample_path.exists():
        pytest.skip("Missing samples/pdf1.png")

    pages = ingest_drawing(sample_path, max_pages=1)
    pg = pages[0]
    layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
    det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
    assoc = associate_characteristics(pg.gray_image, det["items"], layout)
    val = validate_items(assoc, layout)
    views_res = analyze_views(val, layout=layout, gray=pg.gray_image, tokens=pg.tokens, out_path=tmp_path / "views.json")
    feats = extract_features(views_res, val["characteristics"], layout=layout, gray=pg.gray_image)
    assert feats["part_class"] == "TURNED"

    # Build STEP + STL if outer length & OD were both extracted from OCR cleanly
    res = build_solid_from_features(feats, out_dir=tmp_path, stem="outside_tube")
    assert "build_warnings" in res
    if res["ok"]:
        assert Path(res["step_path"]).is_file()
        assert Path(res["stl_path"]).is_file()


def test_turned_spacer_revolve_chamfer_bbox_sae1018_weight_stl_glb(tmp_path: Path) -> None:
    """Regression test for build3d solid-stack fix: synthetic turned spacer (24x24x46.9, ~128g SAE 1018 steel, STL/GLB)."""
    from inspection.validate3d import check_material_weight, export_glb_from_stl

    feat_spec = {
        "part_class": "TURNED",
        "unit": "mm",
        "features": [
            {"type": "outer_cylinder", "diameter": 24.0, "length": 46.9},
            {"type": "through_hole", "diameter": 10.3},
            {"type": "counterbore", "diameter": 17.5, "depth": 3.0, "qty": 2, "at": "both_ends"},
            {"type": "chamfer", "size": 0.5, "angle": 45.0, "qty": 2, "at": "both_ends"},
        ],
    }

    build_res = build_solid_from_features(feat_spec, out_dir=tmp_path, stem="spacer_reg")
    assert build_res["ok"] is True
    assert build_res["build_warnings"] == []

    bb = build_res["bounding_box_mm"]
    assert bb["xlen"] == pytest.approx(24.0, abs=0.05)
    assert bb["ylen"] == pytest.approx(24.0, abs=0.05)
    assert bb["zlen"] == pytest.approx(46.9, abs=0.05)

    step_p = Path(build_res["step_path"])
    stl_p = Path(build_res["stl_path"])
    assert step_p.is_file() and step_p.stat().st_size > 1000
    assert stl_p.is_file() and stl_p.stat().st_size > 1000

    glb_p = export_glb_from_stl(stl_p, tmp_path / "spacer_reg.glb")
    assert glb_p is not None and glb_p.is_file() and glb_p.stat().st_size > 500

    wt = check_material_weight(
        build_res,
        material_override="SAE 1018 STEEL",
        drawing_weight_override="128 g approx",
    )
    assert wt["passed"] is True
    assert wt["density_g_cm3"] == pytest.approx(7.85)
    assert wt["calculated_weight_g"] == pytest.approx(128.3, abs=1.0)


def test_geometry_ignores_administrative_table_values_and_date_like_text() -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED", "confidence": 0.9},
        "views": [{"id": 1, "label": "Section A-A", "type": "section", "dims_in_view": []}],
    }
    characteristics = [
        {
            "id": "od", "view_id": 1, "cls": "diameter_dim", "text": "Ø20",
            "bbox": [200, 200, 45, 20], "parsed": {"nominal": 20, "type": "diameter"},
        },
        {
            "id": "length", "view_id": 1, "cls": "linear_dim", "text": "40",
            "bbox": [300, 240, 30, 20], "parsed": {"nominal": 40},
        },
        {
            "id": "revision_value", "cls": "diameter_dim", "text": "Ø16.2 +0.2",
            "bbox": [820, 720, 90, 20], "parsed": {"nominal": 16.2, "type": "diameter"},
        },
        {
            "id": "revision_date", "view_id": 1, "cls": "diameter_dim", "text": "Ø20,02,28",
            "bbox": [400, 280, 90, 20], "parsed": {"nominal": 20.02, "type": "diameter"},
        },
        {
            "id": "revision_month", "view_id": 1, "cls": "diameter_dim", "text": "2019.07",
            "bbox": [500, 300, 90, 20], "parsed": {"nominal": 2019.07, "type": "diameter"},
        },
    ]
    layout = {
        "sheet_size": [1000, 800],
        "revision_table": {"bbox": [800, 700, 180, 80]},
    }

    spec = extract_features(views_res, characteristics, layout=layout)
    outer = next(feature for feature in spec["features"] if feature["type"] == "outer_cylinder")
    assert outer["diameter"] == pytest.approx(20)
    assert outer["length"] == pytest.approx(40)


def test_turned_sleeve_estimates_missing_od_from_calibrated_end_view() -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED", "confidence": 0.9},
        "views": [
            {"id": 1, "label": "Section A-A", "type": "section", "dims_in_view": []},
            {
                "id": 2, "label": "Front View", "type": "front", "dims_in_view": [],
                "scale": {"calibrated": True},
                "geometry_signals": {"has_outer_circle": True, "concentric_groups": 1},
                "real_bbox_units": {"part_width": 20.0, "part_height": 19.5, "unit": "mm"},
            },
        ],
    }
    characteristics = [
        {
            "id": "bore", "view_id": 1, "cls": "diameter_dim", "text": "Ø8.1",
            "parsed": {"nominal": 8.1, "type": "diameter"},
        },
        {
            "id": "length", "view_id": 1, "cls": "linear_dim", "text": "40",
            "parsed": {"nominal": 40},
        },
    ]

    spec = extract_features(views_res, characteristics)
    by_type = {feature["type"]: feature for feature in spec["features"]}
    assert by_type["outer_cylinder"]["diameter"] == pytest.approx(20)
    assert by_type["outer_cylinder"]["length"] == pytest.approx(40)
    assert by_type["outer_cylinder"]["estimated"] is True
    assert by_type["through_hole"]["diameter"] == pytest.approx(8.1)
    assert any("calibrated circular view" in warning for warning in spec["build_warnings"])


@pytest.mark.parametrize(
    ("filename", "max_span"),
    [
        ("9. 4PK PULLEY(1).pdf", 100.0),
        ("10. TATA 6PK PULLEY(1).pdf", 100.0),
        ("14. DT PULLEY(1).pdf", 250.0),
        ("21.I8315_TATA_SLEEVE TSC NPD(1).pdf", 100.0),
        ("20.I8389_MM_sleeve(1).pdf", 100.0),
        ("2.S101G(1).pdf", 100.0),
        ("24. i83513a4031_a_ IDLER pulley 3276(1).pdf", 200.0),
        ("3. i83620b2063_exa_sleeve(1).pdf", 150.0),
        ("7. i83620b2018_exa_adj_retainer(1).pdf", 150.0),
        ("27. i83453a1031_a_pulley  E474(1).pdf", 100.0),
        ("17. LK90 PULLEY(1).pdf", 150.0),
        ("T39406A1W1820-B_ECR51169_ONGOING_20250828(1).pdf", 100.0),
    ],
)
def test_dataset_drawings_export_models_without_title_block_scale_values(
    tmp_path: Path, filename: str, max_span: float
) -> None:
    """Keep title/revision text out of the model envelope on the problematic local examples."""
    drawing_path = Path(__file__).resolve().parent.parent / "New folder" / "data" / filename
    if not drawing_path.exists():
        pytest.skip(f"Missing dataset drawing: {drawing_path}")

    page = ingest_drawing(drawing_path, max_pages=1)[0]
    is_retainer = filename.startswith("7. i83620b2018_exa_adj_retainer")
    embedded_images = page.embedded_images if is_retainer else None
    layout = analyze_layout(
        page.gray_image,
        page.tokens,
        page.callouts,
        embedded_images=embedded_images,
    )
    detected = detect_items(
        page.gray_image,
        page.tokens,
        page.callouts,
        layout,
        embedded_images=embedded_images,
    )
    associated = associate_characteristics(
        page.gray_image,
        detected["items"],
        layout,
        completeness=detected.get("completeness") if is_retainer else None,
    )
    validated = validate_items(
        associated,
        layout,
        completeness=detected.get("completeness") if is_retainer else None,
        tokens=page.tokens if is_retainer else None,
    )
    if filename == "21.I8315_TATA_SLEEVE TSC NPD(1).pdf":
        bore = next(
            item for item in validated["characteristics"]
            if (item.get("parsed") or {}).get("nominal") == pytest.approx(11.0)
        )
        assert bore["balloon_number"] == 3
    if filename.startswith("10. TATA 6PK PULLEY"):
        outer_diameter = next(
            item for item in validated["characteristics"]
            if (item.get("parsed") or {}).get("nominal") == pytest.approx(72.4)
        )
        assert outer_diameter["balloon_number"] == 1
    views_res = analyze_views(validated, layout=layout, gray=page.gray_image, tokens=page.tokens)
    spec = extract_features(
        views_res,
        validated["characteristics"],
        layout=layout,
        gray=page.gray_image,
    )

    if is_retainer:
        assert len(validated["characteristics"]) >= 20
        assert len(validated["balloons"]) >= 25
        assert spec["part_class"] == "PRISMATIC"
        assert all("2019.07" not in repr(feature) for feature in spec["features"])
        built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
        assert built["ok"] is True
        assert built["solid_valid"] is True
        assert max(built["bounding_box_mm"].values()) < max_span
        assert Path(built["step_path"]).is_file()
        assert Path(built["stl_path"]).is_file()
        return
    if filename.startswith("27. i83453a1031_a_pulley"):
        outer = next(feature for feature in spec["features"] if feature["type"] == "outer_cylinder")
        bore = next(
            feature for feature in spec["features"]
            if feature["type"] == "through_hole" and feature["diameter"] == pytest.approx(46.96)
        )
        cbore = next(
            feature for feature in spec["features"]
            if feature["type"] == "counterbore" and feature["diameter"] == pytest.approx(57.0)
        )
        assert outer["diameter"] == pytest.approx(65.0)
        assert outer.get("estimated") is not True
        assert bore["diameter"] == pytest.approx(46.96)
        assert cbore["at"] == "both_ends"
        assert cbore["depth"] == pytest.approx(5.5)
        assert cbore["depth_association_estimated"] is True
        built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
        assert built["ok"] is True
        assert built["solid_valid"] is True
        assert built["bounding_box_mm"]["xlen"] == pytest.approx(65.0)
        assert built["bounding_box_mm"]["ylen"] == pytest.approx(65.0)
        assert built["bounding_box_mm"]["zlen"] == pytest.approx(26.0)
        # Drawing Note 20 calculated steel weight = 253 g -> ~32.2 cm³ (7.85 g/cm³)
        assert built["volume_mm3"] / 1000.0 == pytest.approx(32.23, abs=0.5)
        return

    if filename.startswith("20.I8389_MM_sleeve"):
        by_type = {feature["type"]: feature for feature in spec["features"]}
        assert spec["model_pattern"]["key"] == "i8389a2063_sleeve"
        assert all(
            not source.startswith("registered pattern template")
            for source in spec["model_pattern"]["parameter_sources"].values()
        )
        assert layout["title_block"]["metadata"]["weight"] == "82 gr"
        assert by_type["outer_cylinder"]["diameter"] == pytest.approx(26.0)
        assert by_type["through_hole"]["diameter"] == pytest.approx(11.0)
        shaft = next(feature for feature in spec["features"] if feature["type"] == "step")
        assert shaft["diameter"] == pytest.approx(20.0)
        assert shaft["length"] == pytest.approx(26.3)
        built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
        assert built["ok"] is True and built["solid_valid"] is True
        assert built["bounding_box_mm"]["xlen"] == pytest.approx(26.0)
        assert built["bounding_box_mm"]["zlen"] == pytest.approx(37.15)
        assert built["volume_mm3"] / 1000.0 == pytest.approx(10.456, abs=0.1)
        return

    if filename.startswith("2.S101G"):
        assert spec["model_pattern"]["key"] == "poly_v_pulley_4pk"
        params = spec["model_pattern"]["parameters"]
        assert params["flange_od"] == pytest.approx(67.0)
        assert params["hub_od"] == pytest.approx(44.0)
        assert params["rim_id"] == pytest.approx(60.99)
        assert params["web_thickness"] == pytest.approx(7.0)
        assert params["num_grooves"] == pytest.approx(5.0)
        built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
        assert built["ok"] is True and built["solid_valid"] is True
        assert built["bounding_box_mm"]["xlen"] == pytest.approx(67.0)
        assert built["bounding_box_mm"]["zlen"] == pytest.approx(24.44)
        assert built["volume_mm3"] / 1000.0 == pytest.approx(24.08, abs=0.2)
        return

    if filename.startswith("24. i83513a4031"):
        assert spec["model_pattern"]["key"] == "smooth_idler_pulley"
        params = spec["model_pattern"]["parameters"]
        assert params["flange_od"] == pytest.approx(131.0)
        assert params["bore_id"] == pytest.approx(54.96)
        assert params["total_width"] == pytest.approx(29.0)
        assert params["web_thickness"] == pytest.approx(5.0)
        built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
        assert built["ok"] is True and built["solid_valid"] is True
        assert built["bounding_box_mm"]["xlen"] == pytest.approx(131.0)
        assert built["bounding_box_mm"]["zlen"] == pytest.approx(29.0)
        assert built["volume_mm3"] / 1000.0 == pytest.approx(101.74, abs=0.5)
        return

    if filename.startswith("17. LK90 PULLEY"):
        source_balloons = {
            int(balloon["balloon_number"])
            for balloon in validated["balloons"]
            if str(balloon.get("balloon_number", "")).isdigit()
        }
        linked_balloons = {
            int(number)
            for item in (
                validated["characteristics"]
                + validated["notes"]
                + validated["datum_links"]
            )
            for number in (item.get("balloon_numbers") or [item.get("balloon_number")])
            if str(number).isdigit()
        }
        assert source_balloons == set(range(1, 31))
        assert source_balloons.issubset(linked_balloons)

        by_number = {
            int(item["balloon_number"]): item
            for item in validated["characteristics"]
            if item.get("balloon_number") is not None
        }
        assert "80.0" in by_number[11]["text"]
        assert by_number[12]["cls"] == "gdt_frame"
        assert "54.96" in by_number[13]["text"]
        note_14 = next(note for note in validated["notes"] if note.get("balloon_number") == 14)
        assert note_14["text"] == 'COATING,OIL NOT ALLOWED ON DATUM SURFACE "C"'

        by_type = {feature["type"]: feature for feature in spec["features"]}
        outer = by_type["outer_cylinder"]
        assert outer["diameter"] == pytest.approx(80.0)
        assert outer["length"] == pytest.approx(31.56)
        assert outer["diameter_inferred"] is True
        assert by_type["through_hole"]["diameter"] == pytest.approx(54.96)
        groove = by_type["groove_pattern"]
        assert groove["count"] == 7
        assert groove["pitch"] == pytest.approx(3.56)
        assert groove["angle"] == pytest.approx(40.0)
        assert groove["angle_inferred"] is True
        assert groove["depth_estimated"] is True

        built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
        assert built["ok"] is True and built["solid_valid"] is True
        assert built["bounding_box_mm"]["xlen"] == pytest.approx(80.0)
        assert built["bounding_box_mm"]["ylen"] == pytest.approx(80.0)
        assert built["bounding_box_mm"]["zlen"] == pytest.approx(31.56)
        assert any(feature["type"] == "groove_pattern" for feature in built["features_applied"])
        assert any("estimated" in warning.lower() and "depth" in warning.lower() for warning in built["build_warnings"])
        return

    if filename.startswith("9. 4PK PULLEY"):
        outer = next(feature for feature in spec["features"] if feature["type"] == "outer_cylinder")
        groove = next(feature for feature in spec["features"] if feature["type"] == "groove_pattern")
        assert outer["diameter"] == pytest.approx(72.4)
        assert outer["length"] == pytest.approx(35.0)
        assert groove["count"] == 4
        assert groove["pitch"] == pytest.approx(3.56)
        assert groove["angle"] == pytest.approx(40.0)
        built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
        assert built["ok"] is True and built["solid_valid"] is True
        assert built["bounding_box_mm"]["xlen"] == pytest.approx(72.4)
        assert built["bounding_box_mm"]["zlen"] == pytest.approx(35.0)
        assert any(feature["type"] == "groove_pattern" for feature in built["features_applied"])
        assert not any("outside the turned-part axial envelope" in warning for warning in built["build_warnings"])
        return

    assert spec["part_class"] == "TURNED"
    if filename.startswith("10. TATA 6PK PULLEY"):
        assert any(
            feature["type"] == "outer_cylinder"
            and feature["diameter"] == pytest.approx(72.4)
            for feature in spec["features"]
        )
        groove = next(
            feature for feature in spec["features"]
            if feature["type"] == "groove_pattern"
        )
        assert groove["count"] == 6
        assert groove["pitch"] == pytest.approx(3.56)
        assert groove["angle"] == pytest.approx(40.0)
        assert groove["depth_estimated"] is True
    if filename.startswith("14. DT PULLEY"):
        assert any(
            "SCALE" in view["label"].upper() and view["ignore_for_inspection"]
            for view in layout["views"]
        )
    outer = next(feature for feature in spec["features"] if feature["type"] == "outer_cylinder")
    assert 5.0 < outer["diameter"] < max_span
    assert outer["length"] is not None and 5.0 < outer["length"] < max_span

    built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
    assert built["ok"] is True
    assert built["solid_valid"] is True
    assert max(built["bounding_box_mm"].values()) < max_span
    assert Path(built["step_path"]).is_file()
    assert Path(built["stl_path"]).is_file()
    if filename.startswith("10. TATA 6PK PULLEY"):
        assert any(feature["type"] == "groove_pattern" for feature in built["features_applied"])
        assert any("estimated" in warning.lower() and "depth" in warning.lower() for warning in built["build_warnings"])


def test_p15_pulley_uses_live_pattern_dimensions_and_builds_reviewable_geometry(tmp_path: Path) -> None:
    drawing_path = (
        Path(__file__).resolve().parent.parent
        / "New folder"
        / "data"
        / "7. P15 mt pulley(1).pdf"
    )
    if not drawing_path.exists():
        pytest.skip(f"Missing dataset drawing: {drawing_path}")

    page = ingest_drawing(drawing_path, max_pages=1)[0]
    layout = analyze_layout(
        page.gray_image,
        page.tokens,
        page.callouts,
        embedded_images=page.embedded_images,
    )
    detected = detect_items(
        page.gray_image,
        page.tokens,
        page.callouts,
        layout,
        embedded_images=page.embedded_images,
    )
    associated = associate_characteristics(page.gray_image, detected["items"], layout)
    validated = validate_items(associated, layout)
    views_res = analyze_views(validated, layout=layout, gray=page.gray_image, tokens=page.tokens)
    spec = extract_features(
        views_res,
        validated["characteristics"],
        layout=layout,
        gray=page.gray_image,
    )

    assert spec["model_pattern"]["key"] == "hollow_idler_pulley_groove"
    params = spec["model_pattern"]["parameters"]
    sources = spec["model_pattern"]["parameter_sources"]
    assert params["outer_dia"] == pytest.approx(72.0)
    assert params["recess_id"] == pytest.approx(66.0)
    assert params["bore_id"] == pytest.approx(55.0)
    assert params["total_width"] == pytest.approx(31.0)
    assert all(not source.startswith("registered pattern template") for source in sources.values())

    features = {feature["type"]: feature for feature in spec["features"]}
    assert features["outer_cylinder"]["diameter"] == pytest.approx(72.0)
    assert features["outer_cylinder"]["length"] == pytest.approx(31.0)
    assert features["through_hole"]["diameter"] == pytest.approx(55.0)
    assert not any(
        warning.startswith("Outer diameter was not explicitly dimensioned")
        for warning in spec["build_warnings"]
    )

    built = build_solid_from_features(spec, out_dir=tmp_path, stem=drawing_path.stem)
    assert built["ok"] is True and built["solid_valid"] is True
    assert built["bounding_box_mm"]["xlen"] == pytest.approx(72.0)
    assert built["bounding_box_mm"]["ylen"] == pytest.approx(72.0)
    assert built["bounding_box_mm"]["zlen"] == pytest.approx(31.0)

    validation = validate_3d_model(
        built,
        spec,
        views_result=views_res,
        layout=layout,
        gray=page.gray_image,
        out_dir=tmp_path,
        stem=drawing_path.stem,
    )
    assert validation["weight"]["passed"] is True
    assert validation["weight"]["relative_diff"] < 0.1
    assert validation["reprojection"]["passed"] is True
    assert validation["reprojection"]["match_score"] >= 0.45
