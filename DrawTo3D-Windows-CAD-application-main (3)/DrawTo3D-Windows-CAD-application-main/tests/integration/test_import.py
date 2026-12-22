import time

import pytest

from core.importers import load_drawing
from core.models.drawing import Projection, SegmentKind, Units
from core.models.recipe import PartRecipe
from tests.sample_drawings import make_sample_pdf


def test_pdf_import_geometry_and_text(sample_pdf):
    doc = load_drawing(sample_pdf)
    page = doc.pages[0]
    assert page.width_mm == pytest.approx(420, abs=0.01)
    assert page.height_mm == pytest.approx(297, abs=0.01)
    texts = {t.text for t in page.texts}
    assert {"Ø40", "Ø20.00", "20.02", "20.00", "30"} <= texts
    # Rotated dimension text keeps its angle
    rot = next(t for t in page.texts if t.text == "Ø40")
    assert abs(rot.angle) == pytest.approx(90, abs=0.5)
    # Dashed hidden lines survive
    assert any(s.dashed for s in page.segments)
    # Circles arrive as beziers; their extent must be Ø40 within 0.05 mm
    pts = [p for s in page.segments if s.kind == SegmentKind.BEZIER for p in s.points if p[0] > 150]
    xs = [p[0] for p in pts]
    assert max(xs) - min(xs) == pytest.approx(40, abs=0.05)
    # A text position is exact: "30" was placed with its baseline at x=90 mm
    t30 = next(t for t in page.texts if t.text == "30")
    assert t30.origin[0] == pytest.approx(90, abs=0.01)


def test_pdf_title_block(sample_pdf):
    tb = load_drawing(sample_pdf).title_block
    assert tb.title == "GUIDE BUSH"
    assert tb.drawing_number == "DT3-0042"
    assert tb.revision == "B"
    assert tb.material == "STEEL C45"
    assert tb.sheet_scale == (1, 2)
    assert tb.units == Units.MM
    assert tb.projection == Projection.THIRD_ANGLE
    assert tb.general_tolerances.linear == {1: 0.1, 2: 0.05}
    assert tb.general_tolerances.angular_deg == 0.5
    assert tb.mass_kg == pytest.approx(0.19)
    assert tb.confidential and "CONFIDENTIAL" in tb.confidential_words
    assert not [f for f in tb.flags if f.level == "question"]


def test_pdf_inch_first_angle(tmp_path):
    p = make_sample_pdf(tmp_path / "x.pdf", projection="FIRST ANGLE PROJECTION", units_line="DIMENSIONS ARE IN INCHES")
    tb = load_drawing(p).title_block
    assert tb.units == Units.INCH
    assert tb.projection == Projection.FIRST_ANGLE


def test_dxf_import(sample_dxf):
    doc = load_drawing(sample_dxf)
    page = doc.pages[0]
    kinds = {s.kind for s in page.segments}
    assert {SegmentKind.LINE, SegmentKind.ARC, SegmentKind.CIRCLE} <= kinds
    circle = next(s for s in page.segments if s.kind == SegmentKind.CIRCLE and s.radius == pytest.approx(20))
    assert circle.center is not None
    assert any(s.dashed for s in page.segments)
    meas = sorted(d.measurement for d in page.source_dimensions if d.measurement is not None)
    assert meas == pytest.approx([30.0, 40.0])
    assert any(d.text_override == "40 ±0.1" for d in page.source_dimensions)
    assert doc.title_block.title == "DXF BUSH"
    assert doc.title_block.units == Units.MM


def test_dxf_inch_units_scale_to_mm(tmp_path):
    from tests.sample_drawings import make_sample_dxf

    doc = load_drawing(make_sample_dxf(tmp_path / "in.dxf", insunits=1))
    meas = sorted(d.measurement for d in doc.pages[0].source_dimensions if d.measurement is not None)
    assert meas == pytest.approx([30 * 25.4, 40 * 25.4])


def test_dwg_without_converter_gives_clear_message(tmp_path, monkeypatch):
    import core.importers.dxf as dxfmod

    monkeypatch.setattr(dxfmod, "find_oda_converter", lambda: None)
    f = tmp_path / "a.dwg"
    f.write_bytes(b"AC1032")
    with pytest.raises(dxfmod.DwgConverterMissing, match="export the drawing as DXF"):
        load_drawing(f)


def test_damaged_picture_is_reported(tmp_path):
    f = tmp_path / "scan.png"
    f.write_bytes(b"")
    with pytest.raises(ValueError, match="not a picture"):
        load_drawing(f)


def test_recipe_roundtrip(tmp_path, sample_pdf):
    doc = load_drawing(sample_pdf)
    r = PartRecipe(source_drawing=str(sample_pdf), title_block=doc.title_block)
    r.save(tmp_path / "x.d3d.json")
    assert PartRecipe.load(tmp_path / "x.d3d.json") == r


def test_import_is_fast(sample_pdf):
    t = time.perf_counter()
    load_drawing(sample_pdf)
    assert time.perf_counter() - t < 2.0


def test_dxf_dimension_text_is_placed_and_readable(sample_dxf):
    page = load_drawing(sample_dxf).pages[0]
    t30 = next(t for t in page.texts if t.text == "30")
    # Text is centred on model x=15; the Ø40 circle is centred on model x=80
    circle = next(s for s in page.segments if s.kind == SegmentKind.CIRCLE and s.radius == pytest.approx(20))
    assert (t30.bbox[0] + t30.bbox[2]) / 2 - circle.center[0] == pytest.approx(15 - 80, abs=0.5)
    assert t30.size == pytest.approx(3.5)
    t40 = next(t for t in page.texts if "40" in t.text and "0.1" in t.text)
    assert t40.text == "40 ±0.1"
    assert t40.angle == pytest.approx(90)
    assert t40.bbox[3] - t40.bbox[1] > t40.bbox[2] - t40.bbox[0]  # vertical text box


def test_dxf_text_alignment_anchor(tmp_path):
    import ezdxf
    from ezdxf.enums import TextEntityAlignment

    doc = ezdxf.new()
    doc.header["$INSUNITS"] = 4
    msp = doc.modelspace()
    msp.add_line((0, 0), (100, 0))
    msp.add_text("RIGHT", height=5).set_placement((100, 10), align=TextEntityAlignment.BOTTOM_RIGHT)
    doc.saveas(tmp_path / "a.dxf")
    t = load_drawing(tmp_path / "a.dxf").pages[0].texts[0]
    assert t.bbox[2] == pytest.approx(100 + 5, abs=0.01)  # right edge at the anchor (+margin)
