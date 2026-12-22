"""Tests for Shapely-backed 2D geometry processing in the 3D CAD pipeline."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import pytest

from inspection.build3d import build_solid_from_features
from inspection.geometry2d import (
    chain_segments_into_loops,
    clean_polygon_points,
    clip_polygon_to_bounds,
    extract_loop_hierarchy,
    offset_polygon,
    point_to_polygon_distance,
    polygon_area,
    polygon_contains_point,
    polygon_contains_polygon,
    polygon_iou,
    polygon_signed_area,
    polygons_intersection_area,
    validate_hole_positions_in_profile,
)
from inspection.vector_loops import extract_dxf_closed_profiles


def test_clean_polygon_repairs_self_intersection_and_orients_ccw() -> None:
    # Bow-tie with one larger lobe (0..20, 0..10) twisted through a smaller crossing triangle
    bowtie = [(0, 0), (20, 0), (20, 10), (0, 10), (15, 5), (0, 0)]
    cleaned = clean_polygon_points(bowtie, min_area=1.0, ccw=True)
    assert len(cleaned) >= 3
    assert polygon_signed_area(cleaned) > 0.0

    # Clockwise rectangle with duplicate and collinear vertices -> clean 4-point CCW rectangle
    cw_noisy = [(0, 0), (0, 0), (0, 50), (0, 100), (50, 100), (100, 100), (100, 0), (50, 0)]
    rect = clean_polygon_points(cw_noisy, ccw=True)
    assert len(rect) == 4
    assert polygon_signed_area(rect) == pytest.approx(10000.0)


def test_chain_segments_nodes_crossings_tjunctions_and_prunes_spurs() -> None:
    # Outer 100x60 rectangle split down the middle (T-junctions at x=50) + crossing lines + dangling spur
    segs = [
        ((0, 0), (100, 0)),
        ((100, 0), (100, 60)),
        ((100, 60), (0, 60)),
        ((0, 60), (0, 0)),
        # Internal parting line meeting top & bottom edges at T-junctions
        ((50, 0), (50, 60)),
        # Crossing spur extending outside
        ((100, 20), (130, 20)),
        # Tiny gap at corner (0.02 mm within snap_tol=0.05)
        ((100.02, 0.0), (100, 0.0)),
    ]
    loops = chain_segments_into_loops(segs, snap_tol=0.05)
    assert len(loops) >= 1
    # Largest merged outer loop must recover full 100 x 60 = 6000 mm^2 silhouette
    assert polygon_area(loops[0]) == pytest.approx(6000.0, abs=1.0)
    assert len(loops[0]) == 4


def test_concave_containment_distances_iou_clip_and_offset() -> None:
    # L-shaped profile: [0..80, 0..30] U [0..30, 30..70]
    l_shape = [(0, 0), (80, 0), (80, 30), (30, 30), (30, 70), (0, 70)]

    assert polygon_contains_point(l_shape, (15, 55)) is True
    assert polygon_contains_point(l_shape, (60, 55)) is False  # inside notch!
    assert polygon_contains_point(l_shape, (30, 30)) is True  # exact concave corner

    # U-shaped cutout wholly inside the horizontal arm vs window sticking into the notch
    u_inside = [(10, 5), (70, 5), (70, 25), (60, 25), (60, 12), (20, 12), (20, 25), (10, 25)]
    cutout_outside = [(40, 10), (70, 10), (70, 50), (40, 50)]
    assert polygon_contains_polygon(l_shape, u_inside) is True
    assert polygon_contains_polygon(l_shape, cutout_outside) is False

    # Distance to boundary from inside notch vs inside material
    assert point_to_polygon_distance((60, 55), l_shape, to_boundary=True) == pytest.approx(25.0)
    assert point_to_polygon_distance((15, 15), l_shape, to_boundary=True) == pytest.approx(15.0)

    # IoU & intersection area
    sq_a = [(0, 0), (10, 0), (10, 10), (0, 10)]
    sq_b = [(5, 0), (15, 0), (15, 10), (5, 10)]
    assert polygons_intersection_area(sq_a, sq_b) == pytest.approx(50.0)
    assert polygon_iou(sq_a, sq_b) == pytest.approx(50.0 / 150.0)

    # Clipping & offsetting
    clipped = clip_polygon_to_bounds(sq_a, 0, 0, 6, 8)
    assert polygon_area(clipped) == pytest.approx(48.0)

    expanded = offset_polygon(sq_a, 2.0, join_style="mitre")
    assert polygon_area(expanded) == pytest.approx(196.0, abs=0.5)


def test_extract_loop_hierarchy_rejects_partial_overlap_and_dedups() -> None:
    outer = [(0, 0), (100, 0), (100, 60), (0, 60)]
    outer_dup_cw = list(reversed(outer))
    inner = [(10, 10), (30, 10), (30, 25), (10, 25)]
    straddling = [(80, 10), (120, 10), (120, 30), (80, 30)]

    out_lp, inner_lps = extract_loop_hierarchy([outer, outer_dup_cw, inner, straddling])
    assert out_lp is not None and polygon_area(out_lp) == pytest.approx(6000.0)
    assert len(inner_lps) == 1
    assert polygon_area(inner_lps[0]) == pytest.approx(300.0)


def test_validate_hole_positions_in_concave_profile() -> None:
    l_shape = [(0, 0), (80, 0), (80, 30), (30, 30), (30, 70), (0, 70)]
    issues = validate_hole_positions_in_profile(
        l_shape,
        [
            {"position": (15, 50), "radius": 5.0, "label": "ok_hole"},
            {"position": (60, 50), "radius": 5.0, "label": "notch_hole"},
            {"position": (28, 15), "radius": 5.0, "label": "close_a"},
            {"position": (35, 15), "radius": 5.0, "label": "close_b"},
        ],
    )
    kinds = {item["kind"] for item in issues}
    assert "outside_profile" in kinds
    assert "hole_overlap" in kinds
    # close_b at x=35 r=5 is far from edge (y=15 -> dist=15); notch_hole is outside
    assert any(item.get("hole") == "notch_hole" for item in issues)


def test_dxf_extraction_with_crossing_parting_line_and_cutout(tmp_path: Path) -> None:
    dxf_path = tmp_path / "crossed_plate.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Two crossing rectangles forming a 100x60 outer plate with an internal line
    msp.add_line((0, 0), (100, 0))
    msp.add_line((100, 0), (100, 60))
    msp.add_line((100, 60), (0, 60))
    msp.add_line((0, 60), (0, 0))
    # Internal crossing line extending past top boundary
    msp.add_line((45, -10), (45, 75))
    # Inner circle inside plate & stray circle outside plate
    msp.add_circle((20, 30), radius=4.0)
    msp.add_circle((140, 30), radius=4.0)
    doc.saveas(str(dxf_path))

    prof = extract_dxf_closed_profiles(dxf_path)
    assert prof["outer_loop"] is not None
    assert prof["bounds"] == pytest.approx([100.0, 60.0])
    assert len(prof["inner_circles"]) == 1
    assert prof["inner_circles"][0]["position"] == pytest.approx([20.0, 30.0])


@pytest.mark.parametrize("backend", ["cadquery", "build123d"])
def test_build_solid_handles_noisy_cw_profile_and_warns_on_hole_in_notch(tmp_path: Path, backend: str) -> None:
    # L-shaped top profile wound CW with duplicate & collinear vertices
    noisy_l = [
        [0, 0], [0, 0], [0, 50], [30, 50],
        [30, 30], [55, 30], [80, 30], [80, 0], [40, 0],
    ]
    spec = {
        "part_class": "PRISMATIC",
        "unit": "mm",
        "features": [
            {"type": "base_block", "length": 80.0, "width": 50.0, "thickness": 12.0, "outline": noisy_l},
            {"type": "through_hole", "diameter": 8.0, "position": [15.0, 25.0]},
            {"type": "through_hole", "diameter": 8.0, "position": [60.0, 42.0]},  # inside notch!
        ],
    }
    res = build_solid_from_features(spec, out_dir=tmp_path / backend, stem="shapely_l", backend=backend)
    assert res["ok"] is True
    assert res["solid_valid"] is True
    assert any("outside the 2D part profile" in w for w in res["build_warnings"])
    bb = res["bounding_box_mm"]
    assert bb["xlen"] == pytest.approx(80.0, abs=0.1)
    assert bb["ylen"] == pytest.approx(50.0, abs=0.1)
    assert bb["zlen"] == pytest.approx(12.0, abs=0.1)
