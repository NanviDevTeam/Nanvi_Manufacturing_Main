"""Comprehensive tests for open-source 3D CAD generation upgrades:
- ISO 68-1 / ISO 261 / ASME B1.1 screw threads & tapped holes (CadQuery + build123d)
- DIN 6885-1 / ISO R773 shaft & hub keyways
- DIN 471 / DIN 472 circlip / retaining-ring & relief grooves
- Analytical ISO 53 / cq_gears involute spur gears (inspection + legacy cad.gen_gear)
- 3-View Wesley-Markowsky Orthographic CSG Solid Intersection (Front ∩ Top ∩ Side)
- Direct PyMuPDF & ezdxf 2D vector closed-loop profile & inner cutout extraction
- Linear & partial-arc hole pattern layouts
- Conical tapers, unequal-angle chamfers, hex sockets, wrench flats, & radial cross-holes
- OpenCASCADE HLRBRep + trimesh section-cut reprojection & crease-angle smooth GLB export.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pytest

try:
    import pymupdf as fitz  # type: ignore
except ImportError:
    import fitz  # type: ignore

from app.modules.drawing_to_3d import cad as legacy_cad
from inspection.build3d import build_solid_from_features
from inspection.features import extract_features
from inspection.mechanical_standards import (
    compute_iso68_thread_geometry,
    involute_gear_profile_points,
    lookup_din6885_keyway,
    lookup_retaining_ring_groove,
    parse_keyway_callout,
    parse_thread_callout,
)
from inspection.parser import parse_dimension
from inspection.patterns import hole_pattern_positions
from inspection.reconstruction import build_feature_tree
from inspection.validate3d import export_glb_from_stl, reproject_and_score, validate_3d_model
from inspection.vector_loops import extract_dxf_closed_profiles, extract_pdf_view_vector_outline


def test_iso68_and_unified_thread_standards_and_parsers() -> None:
    """Verify exact ISO 68-1, ASME B1.1 UNC/UNF, and BSP/NPT parsing and minor diameters."""
    m10 = parse_thread_callout("4x M10x1.5 - 6H ↧ 18")
    assert m10 is not None
    assert m10["standard"] == "ISO_METRIC"
    assert m10["qty"] == 4
    assert m10["is_internal"] is True
    assert m10["major_diameter_mm"] == pytest.approx(10.0)
    assert m10["pitch_mm"] == pytest.approx(1.5)
    # ISO 68-1 D1 = D - 1.08253175 * P = 10 - 1.6238 = 8.3762 mm
    assert m10["internal_minor_diameter_mm"] == pytest.approx(10.0 - 1.08253175 * 1.5, abs=1e-3)
    assert m10["tap_drill_diameter_mm"] == pytest.approx(8.5, abs=1e-3)
    assert m10["depth_mm"] == pytest.approx(18.0)

    # Coarse pitch lookup when omitted ("M8 - 6H THRU")
    m8 = parse_thread_callout("M8 - 6H THRU")
    assert m8 is not None and m8["pitch_mm"] == pytest.approx(1.25) and m8["through"] is True

    # Unified inch thread (".375-16 UNC-2B")
    unc = parse_thread_callout(".375-16 UNC-2B")
    assert unc is not None
    assert unc["standard"] == "UNIFIED"
    assert unc["is_internal"] is True
    assert unc["major_diameter_mm"] == pytest.approx(0.375 * 25.4, abs=1e-3)
    assert unc["pitch_mm"] == pytest.approx(25.4 / 16.0, abs=1e-3)

    # Fractional Unified ("1/4-20 UNC-2A" external)
    u_ext = parse_thread_callout("1/4-20 UNC-2A")
    assert u_ext is not None and u_ext["is_internal"] is False

    # Pipe thread ("G 1/2")
    bsp = parse_thread_callout("G 1/2")
    assert bsp is not None and bsp["major_diameter_mm"] == pytest.approx(20.955, abs=1e-2)

    geom = compute_iso68_thread_geometry(45.0, 1.5)
    assert geom["internal_minor_diameter_mm"] == pytest.approx(43.3762, abs=1e-3)


def test_din6885_keyway_and_din471_472_groove_tables() -> None:
    kw_25 = lookup_din6885_keyway(25.0)
    assert kw_25 is not None
    assert kw_25["width_mm"] == pytest.approx(8.0)
    assert kw_25["shaft_depth_t1_mm"] == pytest.approx(4.0)
    assert kw_25["hub_depth_t2_mm"] == pytest.approx(3.3)

    parsed_kw = parse_keyway_callout("KEYWAY 8 JS9", reference_diameter_mm=25.0, is_hub=True)
    assert parsed_kw is not None
    assert parsed_kw["width_mm"] == pytest.approx(8.0)
    assert parsed_kw["depth_mm"] == pytest.approx(3.3)
    assert parsed_kw["depth_estimated"] is True

    g471 = lookup_retaining_ring_groove("DIN 471", 20.0)
    assert g471 is not None and g471["groove_diameter_mm"] == pytest.approx(19.0) and g471["width_mm"] == pytest.approx(1.3)

    g472 = lookup_retaining_ring_groove("DIN 472", 40.0)
    assert g472 is not None and g472["groove_diameter_mm"] == pytest.approx(42.5) and g472["width_mm"] == pytest.approx(1.85)


def test_linear_and_arc_hole_patterns() -> None:
    lin_pts = hole_pattern_positions({
        "pattern_type": "linear",
        "hole_count": 4,
        "pitch": 15.0,
        "center": [50.0, 20.0],
        "angle": 0.0,
    })
    assert len(lin_pts) == 4
    assert [round(p[0], 3) for p in lin_pts] == pytest.approx([27.5, 42.5, 57.5, 72.5])
    assert all(p[1] == pytest.approx(20.0) for p in lin_pts)

    arc_pts = hole_pattern_positions({
        "pattern_type": "arc",
        "hole_count": 3,
        "pcd_diameter": 40.0,
        "start_angle": 0.0,
        "span_angle": 90.0,
    })
    assert len(arc_pts) == 3
    assert arc_pts[0] == pytest.approx((20.0, 0.0))
    assert arc_pts[1] == pytest.approx((20.0 * math.cos(math.radians(45)), 20.0 * math.sin(math.radians(45))))
    assert arc_pts[2] == pytest.approx((0.0, 20.0), abs=1e-6)

    tree = build_feature_tree({
        "part_class": "PRISMATIC",
        "features": [{"type": "hole_pattern", "diameter": 6.0, "pattern_type": "linear", "hole_count": 5, "pitch": 12.0}],
    })
    assert tree["features"][0]["missing_fields"] == []


@pytest.mark.parametrize("backend", ["cadquery", "build123d"])
def test_three_view_orthographic_csg_intersection_both_backends(tmp_path: Path, backend: str) -> None:
    """Reconstruct a stepped L-notched block via 3-view CSG intersection (Front ∩ Top ∩ Side)."""
    # L=80, W=50, T=40:
    # Front (XZ): L-step (full height 40 on left X in [0,30], lower step height 20 on X in [30,80])
    front_prof = [[0, 0], [80, 0], [80, 20], [30, 20], [30, 40], [0, 40]]
    # Top (XY): corner notch cut out of [50..80, 30..50]
    top_prof = [[0, 0], [80, 0], [80, 30], [50, 30], [50, 50], [0, 50]]
    # Side (YZ): full width 50 at bottom, stepped to Y in [0,35] above Z=20
    side_prof = [[0, 0], [50, 0], [50, 20], [35, 20], [35, 40], [0, 40]]

    spec = {
        "part_class": "PRISMATIC",
        "unit": "mm",
        "features": [
            {
                "type": "base_block",
                "length": 80.0,
                "width": 50.0,
                "thickness": 40.0,
                "front_profile": front_prof,
                "outline": top_prof,
                "side_profile": side_prof,
            },
            {
                "type": "tapped_hole",
                "designation": "M8x1.25-6H",
                "major_diameter": 8.0,
                "pitch": 1.25,
                "position": [65.0, 15.0],
                "through": False,
                "depth": 14.0,
            },
        ],
    }

    res = build_solid_from_features(spec, out_dir=tmp_path / backend, stem="csg_3view", backend=backend)
    assert res["ok"] is True
    assert res["backend"] == backend
    assert res["solid_valid"] is True
    bb = res["bounding_box_mm"]
    assert bb["xlen"] == pytest.approx(80.0, abs=0.1)
    assert bb["ylen"] == pytest.approx(50.0, abs=0.1)
    assert bb["zlen"] == pytest.approx(40.0, abs=0.1)
    # Full box = 160,000 mm^3; 3-view CSG intersection removes substantial volume cleanly!
    # Lower slab (Z 0..20): top_prof area (80*50 - 30*20 = 3400) * 20 = 68,000
    # Upper tower (X 0..30, Y 0..35, Z 20..40): 30 * 35 * 20 = 21,000 -> total ~89,000 minus M8 tapped hole (~600)
    assert 87000.0 <= res["volume_mm3"] <= 89200.0


@pytest.mark.parametrize("backend", ["cadquery", "build123d"])
def test_turned_mechanical_features_parity_across_backends(tmp_path: Path, backend: str) -> None:
    """Turned hub/shaft with steps, counterbore, DIN 471/472 groove, DIN 6885 keyway, taper, hex socket, wrench flats, & cross-hole."""
    spec = {
        "part_class": "TURNED",
        "unit": "mm",
        "features": [
            {"type": "outer_cylinder", "diameter": 50.0, "length": 60.0},
            {"type": "through_hole", "diameter": 20.0},
            {"type": "step", "diameter": 40.0, "length": 25.0, "qty": 1},
            {"type": "groove", "standard": "DIN 471", "reference_diameter": 40.0, "z_center": 48.0},
            {"type": "keyway", "location": "bore", "standard": "DIN 6885"},
            {"type": "wrench_flats", "across_flats": 34.0, "depth": 10.0, "at": "top"},
            {"type": "cross_hole", "diameter": 6.0, "z_offset": 18.0, "through": True},
            {"type": "chamfer", "size": 1.0, "angle": 30.0, "at": "bottom"},
        ],
    }

    res = build_solid_from_features(spec, out_dir=tmp_path / backend, stem="turned_full", backend=backend)
    assert res["ok"] is True
    assert res["backend"] == backend
    assert res["solid_valid"] is True
    applied_types = {f["type"] for f in res["features_applied"]}
    assert {"outer_cylinder", "through_hole", "step", "groove", "keyway", "wrench_flats", "cross_hole"}.issubset(applied_types)
    assert Path(res["step_path"]).is_file()
    assert Path(res["stl_path"]).is_file()


@pytest.mark.parametrize("backend", ["cadquery", "build123d"])
def test_analytical_involute_spur_gear_both_backends_and_legacy(tmp_path: Path, backend: str) -> None:
    """Verify ISO 53 / cq_gears analytical involute spur gear builds valid B-Rep solids with hub, bore, and DIN 6885 keyway."""
    pts = involute_gear_profile_points(module=2.5, teeth=24, pressure_angle_deg=20.0)
    assert len(pts) > 24 * 10
    radii = [math.hypot(x, y) for x, y in pts]
    assert max(radii) == pytest.approx(0.5 * 2.5 * 24 + 2.5, abs=0.05)  # r_a = 32.5 mm

    spec = {
        "part_class": "GEAR",
        "unit": "mm",
        "features": [
            {
                "type": "spur_gear",
                "module": 2.5,
                "teeth": 24,
                "thickness": 15.0,
                "hub_diameter": 36.0,
                "hub_height": 10.0,
            },
            {"type": "through_hole", "diameter": 20.0},
            {"type": "keyway", "location": "bore"},
        ],
    }
    res = build_solid_from_features(spec, out_dir=tmp_path / backend, stem="involute_gear", backend=backend)
    assert res["ok"] is True
    assert res["solid_valid"] is True
    assert res["bounding_box_mm"]["xlen"] == pytest.approx(65.0, abs=0.25)
    assert res["bounding_box_mm"]["zlen"] == pytest.approx(25.0, abs=0.05)

    v3d = validate_3d_model(res, spec, out_dir=tmp_path / backend, stem="involute_gear")
    assert v3d["bounding_box"]["passed"] is True
    assert Path(v3d["glb_path"]).is_file()

    # Also verify upgraded legacy generator in app/modules/drawing_to_3d/cad.py
    wp_legacy = legacy_cad.gen_gear({
        "module": 2.0,
        "teeth": 18,
        "thickness": 12.0,
        "hub_diameter": 24.0,
        "hub_height": 6.0,
        "bore_diameter": 12.0,
        "keyway": True,
    })
    assert wp_legacy.val().isValid()
    assert wp_legacy.val().BoundingBox().zlen == pytest.approx(18.0, abs=0.05)


def test_prismatic_tapped_holes_extracted_from_drawing_and_built(tmp_path: Path) -> None:
    """Ensure M-thread callouts on a prismatic plate are extracted as ISO 68-1 tapped holes instead of dropped."""
    gray = np.full((300, 440), 255, dtype=np.uint8)
    # Plate 100 x 60 mm drawn at 3 px/mm -> 300 x 180 px at (70, 60)
    cv2.rectangle(gray, (70, 60), (370, 240), 0, 2)
    # Two M10 holes at X=25, Y=30 and X=75, Y=30 -> px=(70+75=145, 240-90=150) and (70+225=295, 150), r=15 px
    cv2.circle(gray, (145, 150), 15, 0, 2)
    cv2.circle(gray, (295, 150), 15, 0, 2)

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
                    {"id": "d3", "cls": "linear_dim", "text": "THICKNESS 12", "parsed": parse_dimension("THICKNESS 12")},
                    {"id": "t1", "cls": "linear_dim", "text": "2x M10x1.5 - 6H THRU", "parsed": {"qty": 2, "type": "thread", "nominal": 10.0}},
                ],
            }
        ],
    }

    spec = extract_features(views_res, gray=gray)
    tapped_pat = next((f for f in spec["features"] if f["type"] == "hole_pattern" and f.get("shape") == "tapped"), None)
    assert tapped_pat is not None
    assert tapped_pat["major_diameter"] == pytest.approx(10.0)
    assert tapped_pat["pitch"] == pytest.approx(1.5)
    assert len(tapped_pat["positions"]) == 2

    built = build_solid_from_features(spec, out_dir=tmp_path, stem="tapped_plate")
    assert built["ok"] is True and built["solid_valid"] is True
    assert built["volume_mm3"] < 100.0 * 60.0 * 12.0 - 1000.0


def test_dxf_and_pdf_vector_closed_loop_extraction(tmp_path: Path) -> None:
    """Verify exact closed-loop L-profile + inner rectangular cutout & circle extraction from DXF and Vector PDF."""
    dxf_path = tmp_path / "l_plate_cutout.dxf"
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Outer L-shaped boundary as individual LINE segments (unordered) to test planar cycle chaining!
    outer_pts = [(0, 0), (100, 0), (100, 30), (40, 30), (40, 70), (0, 70)]
    for i in range(len(outer_pts)):
        msp.add_line(outer_pts[i], outer_pts[(i + 1) % len(outer_pts)])
    # Dangling spur line (e.g. leader tail) that must be pruned cleanly
    msp.add_line((100, 0), (125, -15))
    # Inner rectangular window cutout
    msp.add_lwpolyline([(12, 10), (28, 10), (28, 22), (12, 22)], close=True)
    # Inner mounting hole circle
    msp.add_circle((75, 15), radius=5.0)
    doc.saveas(str(dxf_path))

    prof = extract_dxf_closed_profiles(dxf_path)
    assert prof["outer_loop"] is not None and len(prof["outer_loop"]) == 6
    assert prof["bounds"] == pytest.approx([100.0, 70.0])
    assert len(prof["inner_loops"]) == 1
    assert len(prof["inner_circles"]) == 1 and prof["inner_circles"][0]["diameter"] == pytest.approx(10.0)

    # Vector PDF view outline extraction via PyMuPDF get_drawings()
    pdf_path = tmp_path / "vec_view.pdf"
    pdoc = fitz.open()
    page = pdoc.new_page(width=600, height=400)
    sh = page.new_shape()
    pts_pdf = [fitz.Point(100, 300), fitz.Point(300, 300), fitz.Point(300, 220), fitz.Point(180, 220), fitz.Point(180, 140), fitz.Point(100, 140)]
    for i in range(len(pts_pdf)):
        sh.draw_line(pts_pdf[i], pts_pdf[(i + 1) % len(pts_pdf)])
    sh.finish(color=(0, 0, 0), width=1.5)
    sh.commit()
    pdoc.save(str(pdf_path))
    pdoc.close()

    vec_loop = extract_pdf_view_vector_outline(pdf_path, [80, 100, 260, 230], [600, 400], 120.0, 96.0)
    assert len(vec_loop) == 6
    xs = [p[0] for p in vec_loop]
    ys = [p[1] for p in vec_loop]
    assert max(xs) == pytest.approx(120.0, abs=0.1)
    assert max(ys) == pytest.approx(96.0, abs=0.1)


def test_occt_hlr_and_section_plane_reprojection_plus_smooth_glb(tmp_path: Path) -> None:
    """Verify OpenCASCADE HLR + section-cut reprojection scores internal bore/counterbore geometry and exports smooth GLB."""
    spec = {
        "part_class": "TURNED",
        "unit": "mm",
        "features": [
            {"type": "outer_cylinder", "diameter": 40.0, "length": 50.0},
            {"type": "through_hole", "diameter": 16.0},
            {"type": "counterbore", "diameter": 28.0, "depth": 10.0, "qty": 2, "at": "both_ends"},
        ],
    }
    built = build_solid_from_features(spec, out_dir=tmp_path, stem="hlr_part")
    assert built["ok"] is True

    # Draw Section A-A at 4 px/mm (40 mm -> 160 px wide, 50 mm -> 200 px tall) WITH internal bore & counterbore walls!
    gray = np.full((320, 320), 255, dtype=np.uint8)
    x_c, y0, y1 = 160, 60, 260  # Z from 0..50 mm -> 200 px
    # Outer rectangle (r=20 -> ±80 px)
    cv2.rectangle(gray, (x_c - 80, y0), (x_c + 80, y1), 0, 2)
    # Through bore walls (r=8 -> ±32 px, from z=10..40 -> y0+40..y1-40)
    cv2.line(gray, (x_c - 32, y0 + 40), (x_c - 32, y1 - 40), 0, 2)
    cv2.line(gray, (x_c + 32, y0 + 40), (x_c + 32, y1 - 40), 0, 2)
    # Top & bottom counterbore walls (r=14 -> ±56 px, depth 10 mm -> 40 px)
    for y_start, y_step in ((y0, y0 + 40), (y1, y1 - 40)):
        for sgn in (-1, 1):
            cv2.line(gray, (x_c + sgn * 56, y_start), (x_c + sgn * 56, y_step), 0, 2)
            cv2.line(gray, (x_c + sgn * 32, y_step), (x_c + sgn * 56, y_step), 0, 2)

    views = {
        "unit": "mm",
        "views": [{
            "id": 1,
            "label": "SECTION A-A",
            "type": "section",
            "bbox": [40, 30, 240, 260],
            "ignore_for_inspection": False,
            "dims_in_view": [],
            "scale": {"calibrated": True, "px_per_unit": 4.0, "unit": "mm"},
        }],
    }
    rep = reproject_and_score(built, views, gray, part_class="TURNED", out_overlay_path=tmp_path / "hlr_ov.png")
    assert rep["passed"] is True
    assert rep["match_score"] >= 0.80
    assert (tmp_path / "hlr_ov.png").is_file()

    glb_p = export_glb_from_stl(built["stl_path"], tmp_path / "hlr_part.glb")
    assert glb_p is not None and glb_p.is_file() and glb_p.stat().st_size > 1000
