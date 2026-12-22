"""Tests for DrawTo3D-inspired PDF rawdict vector extraction, symbol recovery,
hatched section polygonization, and analytic threePointArc revolved builds.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

try:
    import pymupdf as fitz  # type: ignore
except ImportError:
    import fitz  # type: ignore

from inspection.build3d import build_solid_from_features
from inspection.hatch_section import (
    extract_hatched_material_polygons,
    find_hatch_lines,
    find_mirrored_section_pairs,
)
from inspection.ingest import ingest_drawing
from inspection.parser import parse_dimension
from inspection.pdf_vector_extract import decode_cad_symbol_text, extract_pdf_vector_data


def test_cad_symbol_font_decoding_and_parser() -> None:
    assert decode_cad_symbol_text("25 \x01# 0.1") == "25 ± 0.1"
    assert decode_cad_symbol_text("45$") == "45°"
    assert decode_cad_symbol_text("⌀12.5") == "Ø12.5"
    assert decode_cad_symbol_text("R0.5 (4X)") == "4X R0.5"

    p_pm = parse_dimension("25 \x01#0.1")
    assert p_pm["nominal"] == pytest.approx(25.0)
    assert p_pm["tol_plus"] == pytest.approx(0.1)
    assert abs(float(p_pm["tol_minus"])) == pytest.approx(0.1)

    p_qty = parse_dimension("R0.5 (4X)")
    assert p_qty["qty"] == 4
    assert p_qty["nominal"] == pytest.approx(0.5)


def test_pdf_rawdict_recovers_vector_diameter_degree_basic_and_rotation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "cad_symbols.pdf"
    doc = fitz.open()
    page = doc.new_page(width=500, height=350)

    # 1) Plain text "25.0" with a vector-drawn Ø (circle + diagonal slash) directly to its left
    page.insert_text((100, 100), "25.0", fontsize=12)
    sh = page.new_shape()
    # Circle of diameter 9 pt centered at (91, 96)
    cx, cy, r = 91.0, 96.0, 4.5
    sh.draw_circle(fitz.Point(cx, cy), r)
    # Diagonal slash across the circle
    sh.draw_line(fitz.Point(cx - 5.0, cy + 5.5), fitz.Point(cx + 5.0, cy - 5.5))
    sh.finish(color=(0, 0, 0), width=1.0)
    sh.commit()

    # 2) Plain text "45" with a vector-drawn degree circle at top-right
    page.insert_text((220, 100), "45", fontsize=12)
    sh2 = page.new_shape()
    sh2.draw_circle(fitz.Point(236.5, 91.5), 1.8)
    sh2.finish(color=(0, 0, 0), width=0.8)
    sh2.commit()

    # 3) Basic dimension "18.0" framed tightly by a rectangle
    page.insert_text((320, 100), "18.0", fontsize=12)
    sh3 = page.new_shape()
    sh3.draw_rect(fitz.Rect(317, 86, 349, 104))
    sh3.finish(color=(0, 0, 0), width=0.8)
    sh3.commit()

    # 4) CAD symbol font text "12 \x01#0.2"
    page.insert_text((100, 160), "12 \x01#0.2", fontsize=12)

    # 5) Check surface-finish checkmark beneath "6.3"
    page.insert_text((220, 180), "6.3", fontsize=12)
    sh4 = page.new_shape()
    sh4.draw_line(fitz.Point(225, 192), fitz.Point(217, 178))
    sh4.draw_line(fitz.Point(225, 192), fitz.Point(242, 168))
    sh4.finish(color=(0, 0, 0), width=0.8)
    sh4.commit()

    doc.save(str(pdf_path))
    doc.close()

    with fitz.open(str(pdf_path)) as doc2:
        tokens, vec_segs, meta = extract_pdf_vector_data(doc2[0], dpi_scale=300.0 / 72.0, page_num=1)

    texts = [t["text"] for t in tokens]
    assert "Ø25.0" in texts
    assert "45°" in texts
    assert meta["vector_diameter_recovered"] >= 1
    assert meta["vector_degree_recovered"] >= 1
    assert meta["basic_box_count"] >= 1
    assert meta["surface_finish_count"] >= 1
    assert len(vec_segs) > 0

    tok_18 = next(t for t in tokens if t["text"] == "18.0")
    assert tok_18.get("is_basic") is True
    tok_63 = next(t for t in tokens if t["text"] == "6.3")
    assert tok_63.get("is_surface_finish") is True

    # Confirm ingest_drawing picks up the upgraded rawdict layer seamlessly
    pages = ingest_drawing(pdf_path)
    assert len(pages) == 1
    assert pages[0].page_kind == "VECTOR"
    ing_texts = [t["text"] for t in pages[0].tokens]
    assert "Ø25.0" in ing_texts
    assert "45°" in ing_texts


def test_hatched_section_polygonization_and_mirrored_pair() -> None:
    # Build two symmetric hatched rectangles representing upper & lower halves of a bushing section
    # Lower half: x in [10, 50], y in [10, 25] (area=600)
    # Upper half: x in [10, 50], y in [45, 60] (area=600)
    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for y0, y1 in ((10.0, 25.0), (45.0, 60.0)):
        segs.extend([
            ((10.0, y0), (50.0, y0)),
            ((50.0, y0), (50.0, y1)),
            ((50.0, y1), (10.0, y1)),
            ((10.0, y1), (10.0, y0)),
        ])
        # 45-degree hatch lines spaced every 4.0 mm clipped strictly inside the rectangle
        # y = x + c
        for c in range(int(y0 - 50), int(y1 - 10) + 1, 4):
            pts = []
            for x_try in (10.0, 50.0):
                y_try = x_try + c
                if y0 <= y_try <= y1:
                    pts.append((x_try, y_try))
            for y_try in (y0, y1):
                x_try = y_try - c
                if 10.0 < x_try < 50.0:
                    pts.append((x_try, y_try))
            if len(pts) >= 2:
                segs.append((pts[0], pts[1]))

    hl = find_hatch_lines(segs, scanned=False)
    assert len(hl) >= 12
    polys = extract_hatched_material_polygons(segs, scanned=False)
    assert len(polys) == 2
    assert all(pytest.approx(600.0, abs=5.0) == float(p.area) for p in polys)
    pairs = find_mirrored_section_pairs(polys)
    assert len(pairs) == 1


def test_analytic_three_point_arc_revolved_profile(tmp_path: Path) -> None:
    # Build a bushing profile (z in [0, 20], bore r=10, OD r=20) with a smooth R=2 analytic fillet!
    r_arc = 2.0
    z_mid = 18.0 + r_arc * math.sin(math.radians(45))
    r_mid = 18.0 + r_arc * math.cos(math.radians(45))
    spec = {
        "part_class": "TURNED",
        "unit": "mm",
        "features": [
            {
                "type": "revolved_profile",
                "profile_segments": [
                    {"kind": "line", "start": [0.0, 10.0], "end": [20.0, 10.0]},
                    {"kind": "line", "start": [20.0, 10.0], "end": [20.0, 18.0]},
                    {"kind": "arc", "start": [20.0, 18.0], "mid": [z_mid, r_mid], "end": [18.0, 20.0]},
                    {"kind": "line", "start": [18.0, 20.0], "end": [0.0, 20.0]},
                    {"kind": "line", "start": [0.0, 20.0], "end": [0.0, 10.0]},
                ],
            }
        ],
    }
    res = build_solid_from_features(spec, out_dir=tmp_path, stem="arc_bushing", backend="cadquery")
    assert res["ok"] is True
    assert res["solid_valid"] is True
    # Plain bushing without fillet has volume pi*(20^2 - 10^2)*20 = 18849.56 mm^3; R2 fillet removes a small exact volume
    assert 18650.0 < res["volume_mm3"] < 18845.0
    bb = res["bounding_box_mm"]
    assert bb["xlen"] == pytest.approx(40.0, abs=0.05)
    assert bb["zlen"] == pytest.approx(20.0, abs=0.05)
