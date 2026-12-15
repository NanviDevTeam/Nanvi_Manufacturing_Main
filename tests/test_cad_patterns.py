from __future__ import annotations

import math

import pytest

from inspection.build3d import build_solid_from_features
from inspection.patterns import hole_pattern_positions
from inspection.reconstruction import build_feature_tree


def assert_positions_approx(actual, expected) -> None:
    assert len(actual) == len(expected)
    for actual_position, expected_position in zip(actual, expected):
        assert actual_position == pytest.approx(expected_position)


@pytest.mark.parametrize(
    ("feature", "expected"),
    [
        (
            {"pattern_type": "corners", "spacing_x": 20, "spacing_y": 10},
            [(-10, -5), (-10, 5), (10, -5), (10, 5)],
        ),
        (
            {"pattern_type": "grid", "nx": 3, "ny": 2, "spacing_x": 4, "spacing_y": 6},
            [(-4, -3), (0, -3), (4, -3), (-4, 3), (0, 3), (4, 3)],
        ),
        (
            {"pattern_type": "staggered", "nx": 3, "spacing_x": 4, "spacing_y": 6},
            [(-4, -3), (0, -3), (4, -3), (-2, 3), (2, 3)],
        ),
    ],
)
def test_linear_hole_pattern_layouts(feature, expected) -> None:
    assert_positions_approx(hole_pattern_positions(feature), expected)


def test_generated_pattern_can_be_centered_on_prismatic_base() -> None:
    positions = hole_pattern_positions(
        {"pattern_type": "corners", "spacing_x": 20, "spacing_y": 10},
        default_center=(20, 15),
    )

    assert_positions_approx(positions, [(10, 10), (10, 20), (30, 10), (30, 20)])


def test_bolt_circle_positions_include_center_and_start_angle() -> None:
    positions = hole_pattern_positions({
        "pattern_type": "pcd",
        "hole_count": 4,
        "pcd_diameter": 20,
        "center": [1, 2],
        "start_angle": 90,
    })

    assert_positions_approx(positions, [(1, 12), (-9, 2), (1, -8), (11, 2)])


def test_incomplete_pattern_uses_explicit_detected_positions() -> None:
    positions = hole_pattern_positions({
        "pattern_type": "grid",
        "positions": [[3, 4], [8, 4]],
    })

    assert positions == [(3, 4), (8, 4)]


def test_invalid_or_excessive_pattern_is_rejected() -> None:
    with pytest.raises(ValueError, match="positions or complete"):
        hole_pattern_positions({
            "pattern_type": "grid",
            "nx": 100,
            "ny": 100,
            "spacing_y": 2,
        })
    with pytest.raises(ValueError, match="limit"):
        hole_pattern_positions({
            "pattern_type": "pcd",
            "hole_count": 513,
            "pcd_diameter": 20,
        })


def test_feature_tree_accepts_complete_parametric_patterns_and_flags_missing_fields() -> None:
    complete = build_feature_tree({
        "part_class": "PRISMATIC",
        "features": [{
            "type": "hole_pattern",
            "diameter": 3,
            "pattern_type": "grid",
            "nx": 3,
            "ny": 2,
            "spacing_x": 10,
            "spacing_y": 8,
        }],
    })
    incomplete = build_feature_tree({
        "part_class": "PRISMATIC",
        "features": [{
            "type": "hole_pattern",
            "diameter": 3,
            "pattern_type": "staggered",
            "nx": 3,
            "spacing_x": 10,
        }],
    })

    assert complete["features"][0]["missing_fields"] == []
    assert incomplete["features"][0]["missing_fields"] == ["spacing_y"]


@pytest.mark.parametrize("backend", ["cadquery", "build123d"])
def test_square_grid_pattern_builds_on_prismatic_parts(tmp_path, backend: str) -> None:
    result = build_solid_from_features(
        {
            "part_class": "PRISMATIC",
            "unit": "mm",
            "features": [
                {"type": "base_block", "length": 40, "width": 30, "thickness": 5},
                {
                    "type": "hole_pattern",
                    "diameter": 3,
                    "shape": "square",
                    "pattern_type": "grid",
                    "nx": 2,
                    "ny": 2,
                    "spacing_x": 10,
                    "spacing_y": 8,
                    "through": True,
                },
            ],
        },
        out_dir=tmp_path / backend,
        stem="grid_pattern",
        backend=backend,
    )

    assert result["ok"] is True
    assert result["solid_valid"] is True
    assert result["volume_mm3"] == pytest.approx(40 * 30 * 5 - 4 * 3 * 3 * 5, abs=1.0)
    assert any(feature["type"] == "hole_pattern" for feature in result["features_applied"])


def test_pcd_pattern_auto_selects_flange_end_of_turned_part(tmp_path) -> None:
    base_features = [
        {"type": "outer_cylinder", "diameter": 72.1, "length": 41.3},
        {"type": "step", "diameter": 39.83, "length": 36.7, "qty": 1},
    ]
    base = build_solid_from_features(
        {"part_class": "TURNED", "unit": "mm", "features": base_features},
        out_dir=tmp_path / "base",
        stem="flanged_base",
        backend="cadquery",
    )
    patterned = build_solid_from_features(
        {
            "part_class": "TURNED",
            "unit": "mm",
            "features": base_features + [{
                "type": "hole_pattern",
                "diameter": 6.4,
                "pattern_type": "pcd",
                "pcd_diameter": 54,
                "hole_count": 8,
                "through": True,
            }],
        },
        out_dir=tmp_path / "patterned",
        stem="flanged_pcd",
        backend="cadquery",
    )
    expected_removed_volume = 8 * math.pi * (6.4 / 2.0) ** 2 * 4.6

    assert base["ok"] is True
    assert patterned["ok"] is True
    assert patterned["solid_valid"] is True
    assert patterned["volume_mm3"] == pytest.approx(base["volume_mm3"] - expected_removed_volume, abs=2.0)
    assert patterned["bounding_box_mm"]["xlen"] == pytest.approx(72.1, abs=0.1)
    assert any(feature["type"] == "hole_pattern" for feature in patterned["features_applied"])
