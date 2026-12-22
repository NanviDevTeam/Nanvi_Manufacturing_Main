"""Dimension-driven revolved conversion from a section view (synthetic drawing)."""

import json
import math

import cadquery as cq
import pytest

from core.analysis.section_profile import section_to_part
from core.builders.revolved import build_revolved
from core.importers import load_drawing
from core.pipeline import convert, main
from tests.sample_drawings import SECTION_TRUTH, make_section_pdf

T = SECTION_TRUTH


def truth_solid() -> cq.Solid:
    zl, zr = -T["length"] / 2, T["length"] / 2
    zf = zl + T["flange"]
    rF, rB, rb, c, f = T["od_flange"] / 2, T["od_body"] / 2, T["bore"] / 2, T["chamfer"], T["fillet"]
    m = (zf + f - f * math.cos(math.pi / 4), rB + f - f * math.sin(math.pi / 4))
    wp = (
        cq.Workplane("XZ")
        .moveTo(rb, zl)
        .lineTo(rb, zr)
        .lineTo(rB - c, zr)
        .lineTo(rB, zr - c)
        .lineTo(rB, zf + f)
        .threePointArc((m[1], m[0]), (rB + f, zf))
        .lineTo(rF, zf)
        .lineTo(rF, zl + c)
        .lineTo(rF - c, zl)
        .close()
    )
    return wp.revolve(360, (0, 0, 0), (0, 1, 0)).val()


@pytest.fixture(scope="module")
def section_pdf(tmp_path_factory):
    return make_section_pdf(tmp_path_factory.mktemp("sec") / "bush_section.pdf")


@pytest.fixture(scope="module")
def sloppy_pdf(tmp_path_factory):
    return make_section_pdf(tmp_path_factory.mktemp("sec2") / "bush_sloppy.pdf", distort=1.008)


def _check(part):
    solid = build_revolved(part)
    assert solid.isValid()
    ref = truth_solid()
    assert solid.Volume() == pytest.approx(ref.Volume(), rel=1e-9)
    # identical shape: the symmetric difference is empty
    assert solid.cut(ref).Volume() + ref.cut(solid).Volume() < 1e-6
    return solid


def test_profile_from_section(section_pdf):
    doc = load_drawing(section_pdf)
    res = section_to_part(doc.pages[0], 1.0)
    kinds = [s.face for s in res.part.segments]
    assert kinds.count("cone") == 2 and kinds.count("torus") == 1
    used = " ".join(res.used.values())
    for expect in ("Ø50", "Ø40", "Ø20", "axial distance 30", "axial distance 6", "R1", "0.5×45°"):
        assert expect in used
    _check(res.part)


def test_dimensions_override_off_scale_geometry(sloppy_pdf):
    doc = load_drawing(sloppy_pdf)
    res = section_to_part(doc.pages[0], 1.0)
    _check(res.part)


def test_pipeline_and_cli(section_pdf, tmp_path, capsys):
    out = tmp_path / "bush.step"
    res = convert(section_pdf, out)
    assert out.exists() and res.checks["valid"]
    assert res.checks["diameters"] == [20.0, 40.0, 50.0]
    assert res.checks["mass_kg"] == pytest.approx(truth_solid().Volume() * 2.70e-6, rel=1e-3)
    back = cq.importers.importStep(str(out)).val()
    assert back.Volume() == pytest.approx(truth_solid().Volume(), rel=1e-6)

    out2 = tmp_path / "cli.step"
    assert main([str(section_pdf), "-o", str(out2), "--compare", str(out)]) == 0
    rep = json.loads(out2.with_suffix(".report.json").read_text(encoding="utf-8"))
    assert rep["comparison"]["pass"] is True
    assert rep["comparison"]["max_deviation_mm"] < 1e-3
    assert "PASS" in capsys.readouterr().out


def test_face_info_links_dimensions(section_pdf, tmp_path):
    from core.validate.face_info import describe_faces

    res = convert(section_pdf)
    infos = describe_faces(res.solid, res.dimension_use)
    by_title = {i.title: i for i in infos}
    assert any("Ø50±0.1" in d for d in by_title["Cylinder Ø50.000"].dims)
    assert any("R1" in d for d in by_title["Fillet R1.000"].dims)
    chamfers = [i for i in infos if i.kind == "cone"]
    assert len(chamfers) == 2 and all("0.5 X 45" in i.dims[0] for i in chamfers)
    planes = [i for i in infos if i.kind == "plane"]
    assert any(any("30.2/29.8" in d for d in p.dims) for p in planes)


def test_preview_png(section_pdf, tmp_path):
    pytest.importorskip("pyvista")
    from core.export.preview import render_png

    res = convert(section_pdf)
    out = render_png(res.solid, tmp_path / "p.png", size_px=(400, 300))
    assert out.exists() and out.stat().st_size > 5000
