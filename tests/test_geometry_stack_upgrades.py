"""Tests for Rtree, SciPy, Trimesh QA, and PyVista headless preview upgrades."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from inspection.build3d import build_solid_from_features
from inspection.features import extract_features
from inspection.mesh_qa import inspect_mesh_quality
from inspection.parser import parse_dimension
from inspection.preview3d import pyvista_available, render_mesh_multiview_preview
from inspection.spatial_index import (
    SpatialRectIndex,
    chamfer_surface_distance,
    optimal_assign_cost_matrix,
)
from inspection.validate3d import validate_3d_model


def test_rtree_spatial_rect_index() -> None:
    items = [
        ("a", (0, 0, 10, 10)),
        ("b", (25, 0, 10, 10)),
        ("c", (200, 200, 20, 20)),
        ("d", (5, 5, 8, 8)),
    ]
    idx = SpatialRectIndex(items)
    assert idx.backend == "rtree"
    assert len(idx) == 4

    ov = {payload for _, payload in idx.query_overlapping((2, 2, 4, 4))}
    assert ov == {"a", "d"}

    within = idx.query_within_distance((10, 0, 2, 2), max_distance=15.0)
    names = [payload for _, _, payload in within]
    assert "a" in names and "d" in names and "b" in names and "c" not in names

    nearest = idx.nearest_k((198, 198, 1, 1), k=1)
    assert len(nearest) == 1 and nearest[0][2] == "c"


def test_scipy_hungarian_assignment_and_kdtree_chamfer() -> None:
    # Row 0 prefers col 0 slightly, col 1 moderately; Row 1 ONLY fits col 0 well.
    # Greedy (row 0 -> col 0) costs 1.0 + 9.0 = 10.0; Hungarian (row 0 -> col 1, row 1 -> col 0) costs 2.0 + 0.5 = 2.5!
    cost = [
        [1.0, 2.0],
        [0.5, 9.0],
    ]
    matches = optimal_assign_cost_matrix(cost, max_cost=10.0)
    match_map = {r: c for r, c, _ in matches}
    assert match_map == {0: 1, 1: 0}

    # Row 2 exceeds max_cost everywhere -> dropped cleanly
    cost_partial = [
        [0.2, 5.0],
        [5.0, 0.3],
        [5.0, 5.0],
    ]
    p_matches = optimal_assign_cost_matrix(cost_partial, max_cost=1.0)
    assert len(p_matches) == 2

    # cKDTree Chamfer & Hausdorff distance
    a = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    b = np.array([[0.0, 1.0], [10.0, 1.0], [10.0, 11.0]])
    dist = chamfer_surface_distance(a, b)
    assert dist["chamfer_mean"] == pytest.approx(1.0)
    assert dist["hausdorff_max"] == pytest.approx(1.0)


def test_trimesh_qa_and_pyvista_preview_via_validate3d(tmp_path: Path) -> None:
    spec = {
        "part_class": "PRISMATIC",
        "unit": "mm",
        "features": [
            {"type": "base_block", "length": 60.0, "width": 40.0, "thickness": 15.0},
            {"type": "through_hole", "diameter": 12.0, "position": [30.0, 20.0]},
        ],
    }
    built = build_solid_from_features(spec, out_dir=tmp_path, stem="qa_block", backend="cadquery")
    assert built["ok"] is True and built["solid_valid"] is True

    mq = inspect_mesh_quality(built["stl_path"], brep_volume_mm3=built["volume_mm3"])
    assert mq["passed"] is True
    assert mq["is_watertight"] is True
    assert mq["is_winding_consistent"] is True
    assert mq["face_count"] > 12
    assert mq["brep_volume_rel_diff"] < 0.02
    assert len(mq["center_of_mass_mm"]) == 3

    # Test non-watertight mesh detection (drop one triangle face)
    import trimesh

    open_mesh = trimesh.load(built["stl_path"], force="mesh")
    open_mesh.update_faces(np.arange(len(open_mesh.faces)) > 0)
    open_stl = tmp_path / "open_broken.stl"
    open_mesh.export(str(open_stl))
    mq_open = inspect_mesh_quality(open_stl, auto_repair=False)
    assert mq_open["is_watertight"] is False
    assert mq_open["passed"] is False

    # Validate full Stage 8 integration + optional PyVista 2x2 preview
    v3d = validate_3d_model(built, spec, out_dir=tmp_path, stem="qa_block", render_preview=True)
    assert v3d["mesh_quality"]["passed"] is True
    assert Path(v3d["glb_path"]).is_file()
    if pyvista_available():
        pv_png = render_mesh_multiview_preview(built["stl_path"], tmp_path / "direct_pv.png")
        assert pv_png is not None and pv_png.is_file() and pv_png.stat().st_size > 2000
        assert "preview_path" in v3d and Path(v3d["preview_path"]).is_file()


def test_extract_features_hungarian_assigns_multiple_hole_diameters() -> None:
    gray = np.full((300, 440), 255, dtype=np.uint8)
    # 100 x 60 mm plate at 3 px/mm -> 300 x 180 px at (70, 60)
    cv2.rectangle(gray, (70, 60), (370, 240), 0, 2)
    # One Ø10 hole (r=15 px) at X=25, Y=30 and one Ø20 hole (r=30 px) at X=75, Y=30
    cv2.circle(gray, (145, 150), 15, 0, 2)
    cv2.circle(gray, (295, 150), 30, 0, 2)

    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "PRISMATIC", "confidence": 0.95},
        "views": [
            {
                "id": 1,
                "label": "Top View",
                "type": "top",
                "bbox": [50, 40, 340, 220],
                "_geom": {"geometry_bbox_px": [70, 60, 300, 180]},
                "scale": {"calibrated": True, "px_per_unit": 3.0, "unit": "mm"},
                "dims_in_view": [
                    {"id": "d1", "cls": "linear_dim", "text": "100", "parsed": parse_dimension("100")},
                    {"id": "d2", "cls": "linear_dim", "text": "60", "parsed": parse_dimension("60")},
                    {"id": "d3", "cls": "linear_dim", "text": "THICKNESS 10", "parsed": parse_dimension("THICKNESS 10")},
                    {"id": "h1", "cls": "diameter_dim", "text": "Ø10 THRU", "parsed": parse_dimension("Ø10 THRU")},
                    {"id": "h2", "cls": "diameter_dim", "text": "Ø20 THRU", "parsed": parse_dimension("Ø20 THRU")},
                ],
            }
        ],
    }

    spec = extract_features(views_res, gray=gray)
    holes = [f for f in spec["features"] if f.get("type") in ("hole", "through_hole")]
    by_d = {round(float(h["diameter"]), 1): h["position"] for h in holes}
    assert 10.0 in by_d and 20.0 in by_d
    assert by_d[10.0][0] == pytest.approx(25.0, abs=2.0)
    assert by_d[20.0][0] == pytest.approx(75.0, abs=2.0)
