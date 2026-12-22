"""End-to-end tests for direct vector PDF -> Shapely -> weighted least-squares -> analytic CadQuery revolve."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

try:
    import pymupdf as fitz  # type: ignore
except ImportError:
    import fitz  # type: ignore

from inspection.build3d import build_solid_from_features
from inspection.features import extract_features
from inspection.revolved_solver import solve_revolved_section_from_pdf
from inspection.validate3d import validate_3d_model

MM_TO_PT = 72.0 / 25.4


def _write_flanged_bush_pdf(path: Path, *, draw_scale_err: float = 1.0, hatch: bool = False) -> None:
    """Create a realistic flanged-bush section PDF (OD 50, step 40, bore 20, L 30, flange 6, R1, 2x0.5x45°)."""
    doc = fitz.open()
    page = doc.new_page(width=297 * MM_TO_PT, height=210 * MM_TO_PT)
    sh = page.new_shape()

    cx, cy = 120.0, 100.0  # section center in mm
    s = draw_scale_err
    # Half profile in (z, r) mm: z in [0, 30], flange z in [0, 6] r=25, body z in [6, 30] r=20, bore r=10
    z0, zf, z1 = (0.0 - 15.0) * s, (6.0 - 15.0) * s, (30.0 - 15.0) * s
    rb, rs, ro = 10.0 * s, 20.0 * s, 25.0 * s
    ch, rf = 0.5 * s, 1.0 * s

    def draw_half(sign_r: float) -> None:
        pts_mm = [
            (z0, rb),
            (z1, rb),
            (z1, rs - ch),
            (z1 - ch, rs),
            (zf + rf, rs),
        ]
        # Approximate R1 fillet arc with smooth polyline (CAD export style)
        for k in range(1, 9):
            ang = math.radians(270.0 - 90.0 * (k / 8.0))
            pts_mm.append((zf + rf + rf * math.cos(ang), rs + rf + rf * math.sin(ang)))
        pts_mm.extend([
            (zf, ro - ch),
            (zf - ch, ro),
            (z0, ro),
            (z0, rb),
        ])
        for i in range(len(pts_mm) - 1):
            p0 = fitz.Point((cx + pts_mm[i][0]) * MM_TO_PT, (cy - sign_r * pts_mm[i][1]) * MM_TO_PT)
            p1 = fitz.Point((cx + pts_mm[i + 1][0]) * MM_TO_PT, (cy - sign_r * pts_mm[i + 1][1]) * MM_TO_PT)
            sh.draw_line(p0, p1)

        if hatch:
            # Add 45° evenly-spaced hatch lines inside the rectangular body strip (z0..zf, rb..ro-ch) and (zf+rf..z1, rb..rs-ch)
            for c_off in range(-40, 40, 3):
                # simple clipped hatch lines against lower body box [z0, z1] x [rb, rs]
                hpts = []
                for zt in (z0, z1):
                    rt = zt + c_off
                    if rb < rt < rs - 0.8:
                        hpts.append((zt, rt))
                for rt in (rb, rs):
                    zt = rt - c_off
                    if z0 < zt < z1 - 0.8:
                        hpts.append((zt, rt))
                if len(hpts) >= 2:
                    p0 = fitz.Point((cx + hpts[0][0]) * MM_TO_PT, (cy - sign_r * hpts[0][1]) * MM_TO_PT)
                    p1 = fitz.Point((cx + hpts[1][0]) * MM_TO_PT, (cy - sign_r * hpts[1][1]) * MM_TO_PT)
                    sh.draw_line(p0, p1)

    draw_half(1.0)
    draw_half(-1.0)
    sh.finish(color=(0, 0, 0), width=0.7 if not hatch else 0.4)
    sh.commit()

    # Centerline (dashed, must be ignored as outline)
    cl = page.new_shape()
    cl.draw_line(fitz.Point((cx - 22) * MM_TO_PT, cy * MM_TO_PT), fitz.Point((cx + 22) * MM_TO_PT, cy * MM_TO_PT))
    cl.finish(color=(0.3, 0.3, 0.3), width=0.25, dashes="[4 2] 0")
    cl.commit()

    # Exact engineering dimensions around the section view
    page.insert_text(((cx - 6) * MM_TO_PT, (cy - 36) * MM_TO_PT), "30.2", fontsize=9)
    page.insert_text(((cx - 6) * MM_TO_PT, (cy - 32.5) * MM_TO_PT), "29.8", fontsize=9)
    page.insert_text(((cx - 14) * MM_TO_PT, (cy - 28) * MM_TO_PT), "6", fontsize=9)
    page.insert_text(((cx + 22) * MM_TO_PT, (cy - 10) * MM_TO_PT), "Ø50±0.1", fontsize=9)
    page.insert_text(((cx + 22) * MM_TO_PT, (cy - 2) * MM_TO_PT), "Ø40.1", fontsize=9)
    page.insert_text(((cx + 22) * MM_TO_PT, (cy + 1.5) * MM_TO_PT), "39.9", fontsize=9)
    page.insert_text(((cx + 22) * MM_TO_PT, (cy + 10) * MM_TO_PT), "Ø20±0.05", fontsize=9)
    page.insert_text(((cx - 2) * MM_TO_PT, (cy - 25) * MM_TO_PT), "R1", fontsize=9)
    page.insert_text(((cx - 22) * MM_TO_PT, (cy - 24) * MM_TO_PT), "2X 0.5 X 45°", fontsize=9)
    page.insert_text((210 * MM_TO_PT, 185 * MM_TO_PT), "MATERIAL: ALUMINIUM 6061", fontsize=8)
    page.insert_text((210 * MM_TO_PT, 192 * MM_TO_PT), "SCALE 1:1", fontsize=8)

    doc.save(str(path))
    doc.close()


def test_revolved_solver_dimensions_win_over_offscale_drawing(tmp_path: Path) -> None:
    pdf_path = tmp_path / "offscale_flanged_bush.pdf"
    # Intentionally drawn 1.0% off-scale: printed dimensions MUST still win to ~1e-4 mm!
    _write_flanged_bush_pdf(pdf_path, draw_scale_err=1.01, hatch=False)

    sol = solve_revolved_section_from_pdf(pdf_path)
    assert sol is not None
    assert sol["outer_diameter_mm"] == pytest.approx(50.0, abs=1e-3)
    assert sol["bore_diameter_mm"] == pytest.approx(20.0, abs=1e-3)
    assert sol["length_mm"] == pytest.approx(30.0, abs=1e-3)
    assert any(s["kind"] == "arc" for s in sol["profile_segments"])

    spec = {
        "part_class": "TURNED",
        "unit": "mm",
        "features": [{
            "type": "revolved_profile",
            "profile_segments": sol["profile_segments"],
            "outer_diameter": sol["outer_diameter_mm"],
            "length": sol["length_mm"],
            "unit": "mm",
        }],
    }
    built = build_solid_from_features(spec, out_dir=tmp_path, stem="offscale_bush", backend="cadquery")
    assert built["ok"] is True and built["solid_valid"] is True
    bb = built["bounding_box_mm"]
    assert bb["xlen"] == pytest.approx(50.0, abs=0.05)
    assert bb["ylen"] == pytest.approx(50.0, abs=0.05)
    assert bb["zlen"] == pytest.approx(30.0, abs=0.05)

    v3d = validate_3d_model(built, spec, out_dir=tmp_path, stem="offscale_bush")
    assert v3d["bounding_box"]["passed"] is True
    assert v3d["mesh_quality"]["passed"] is True
    assert v3d["mesh_quality"]["is_watertight"] is True


def test_extract_features_uses_direct_revolved_pdf_solver(tmp_path: Path) -> None:
    pdf_path = tmp_path / "bush_pipeline.pdf"
    _write_flanged_bush_pdf(pdf_path, draw_scale_err=1.0, hatch=False)

    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "TURNED", "confidence": 0.95},
        "views": [],
    }
    spec = extract_features(views_res, source_path=pdf_path)
    rev_feats = [f for f in spec["features"] if f["type"] == "revolved_profile"]
    assert len(rev_feats) == 1
    assert rev_feats[0]["outer_diameter"] == pytest.approx(50.0, abs=1e-3)
    assert rev_feats[0]["bore_diameter"] == pytest.approx(20.0, abs=1e-3)
    assert rev_feats[0]["length"] == pytest.approx(30.0, abs=1e-3)

    built = build_solid_from_features(spec, out_dir=tmp_path, stem="pipeline_bush")
    assert built["ok"] is True and built["solid_valid"] is True
    assert 32400.0 <= built["volume_mm3"] <= 32550.0
