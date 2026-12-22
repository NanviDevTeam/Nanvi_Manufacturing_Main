"""Sheets in other companies' styles: off-centre bores, sideways lettering, sheets lying on their side."""

import math

import numpy as np
import pymupdf
import pytest

from core.analysis.dim_parse import DimKind, collect_dimensions
from core.builders.revolved import build_revolved
from core.importers import load_drawing, scan_file
from core.importers.ocr import Word
from core.pipeline import convert
from core.validate.drawing_check import reasons

MM = 72 / 25.4
BODY, HEAD, BORE, OFFSET, LENGTH, HEAD_LENGTH = 20.0, 26.0, 10.0, 3.0, 36.0, 10.0


def make_sleeve(path, scale=2.0, offset=OFFSET, stated=None):
    """Section of a sleeve standing upright, its bore ``offset`` beside the axis; drawn at ``scale``."""
    doc = pymupdf.open()
    page = doc.new_page(width=420 * MM, height=297 * MM)
    cx, top = 110.0, 60.0

    def P(x, y):
        return pymupdf.Point(x * MM, y * MM)

    def Q(x, z):  # part coordinates
        return P(cx + x * scale, top + z * scale)

    walls = []
    for side in (-1, 1):
        inner = offset + side * BORE / 2
        z = LENGTH - HEAD_LENGTH
        walls.append(
            [
                (inner, 0),
                (side * BODY / 2, 0),
                (side * BODY / 2, z),
                (side * HEAD / 2, z),
                (side * HEAD / 2, LENGTH),
                (inner, LENGTH),
            ]
        )
    heavy = page.new_shape()
    for w in walls:
        heavy.draw_polyline([Q(*p) for p in [*w, w[0]]])
    for z in (0, LENGTH):
        heavy.draw_line(Q(offset - BORE / 2, z), Q(offset + BORE / 2, z))
    heavy.finish(width=0.5 * MM, closePath=False)
    heavy.commit()

    from shapely.geometry import LineString, Polygon

    thin = page.new_shape()
    for w in walls:
        area = Polygon(w).buffer(-1e-6)
        for c in np.arange(-60, 60, 1.6):
            hit = area.intersection(LineString([(-40, c - 40), (60, c + 60)]))
            for g in getattr(hit, "geoms", [hit]):
                if g.length > 0.2:
                    thin.draw_line(Q(*g.coords[0]), Q(*g.coords[-1]))
    thin.draw_rect(pymupdf.Rect(10 * MM, 10 * MM, 410 * MM, 287 * MM))
    thin.finish(width=0.18 * MM, closePath=False)
    thin.commit()

    def text(x, y, s, turn=0):
        page.insert_text(P(x, y), s, fontsize=3.5 * MM, fontname="helv", rotate=turn)

    bottom = top + LENGTH * scale
    text(cx - 8, top - 12, f"Ø{BODY:g}±0.1")
    text(cx - 8, bottom + 22, f"Ø{HEAD:g}±0.2")
    text(cx - 8, bottom + 10, f"Ø{BORE:g}±0.1")
    text(cx - 30, top - 4, f"{stated or OFFSET:g}±0.1")
    text(cx + 45, top + 45, f"{LENGTH:g}±0.1", 90)
    text(cx + 38, bottom - 5, f"{HEAD_LENGTH:g}±0.1", 90)
    text(cx - 12, bottom + 34, "SECTION A-A")
    text(300, 270, f"SCALE  {scale:g}:1")
    doc.save(str(path))
    doc.close()
    return path


def truth(offset=OFFSET):
    area = math.pi / 4
    return area * (HEAD**2 * HEAD_LENGTH + BODY**2 * (LENGTH - HEAD_LENGTH) - BORE**2 * LENGTH)


def test_off_centre_bore(tmp_path):
    res = convert(make_sleeve(tmp_path / "sleeve.pdf"), tmp_path / "sleeve.step")
    assert res.verification["verdict"] != "FAIL", reasons(res.verification)
    assert res.recipe.revolved.bore_offset == pytest.approx(OFFSET)
    assert res.solid.Volume() == pytest.approx(truth(), rel=1e-4)
    assert not [n for n in res.recipe.revolved.notes if "not used" in n or "Ø0.000" in n]
    assert abs(res.solid.Center().x) > 0.5  # the bore really lies to one side
    assert (tmp_path / "sleeve.step").exists()


def test_off_centre_bore_follows_the_chosen_size(tmp_path):
    path = make_sleeve(tmp_path / "sleeve.pdf", stated=3.04)
    res = convert(path)
    assert res.recipe.revolved.bore_offset == pytest.approx(3.04)


def test_centred_bore_stays_a_plain_turned_part(tmp_path):
    res = convert(make_sleeve(tmp_path / "bush.pdf", offset=0.0))
    assert res.recipe.revolved.bore is None
    assert res.solid.Volume() == pytest.approx(truth(), rel=1e-4)


def test_bore_round_trip(tmp_path):
    part = convert(make_sleeve(tmp_path / "sleeve.pdf")).recipe.revolved
    again = type(part).model_validate_json(part.model_dump_json())
    assert build_revolved(again).Volume() == pytest.approx(truth(), rel=1e-4)


def test_sideways_text_is_read(tmp_path):
    page = load_drawing(make_sleeve(tmp_path / "sleeve.pdf")).pages[0]
    found = {d.parsed.value: d for d in collect_dimensions(page) if d.parsed.kind == DimKind.LINEAR}
    assert found[LENGTH].parsed.upper == pytest.approx(LENGTH + 0.1)
    x0, y0, x1, y1 = found[LENGTH].bbox  # in the coordinates of the sheet, taller than wide
    assert y1 - y0 > x1 - x0 and 150 < x0 < 160


def test_few_matching_diameters_are_not_passed(tmp_path):
    """A view that fits the printed sizes only by chance must never count as a good model."""
    from core.pipeline import ConversionResult
    from core.validate.drawing_check import verify

    res = convert(make_sleeve(tmp_path / "bush.pdf", offset=0.0))
    assert res.verification["verdict"] != "FAIL"
    res.section.doubt = "Only 1 of the 3 printed Ø sizes fit the model."
    v = verify(ConversionResult(**{**res.__dict__, "verification": None}))
    assert v["verdict"] == "FAIL" and any("1 of the 3" in r for r in reasons(v))


@pytest.mark.parametrize("turns", [0, 1, 3])
def test_sheet_on_its_side_is_turned_upright(monkeypatch, turns):
    """The way up is the one in which words can be read."""
    sheet = np.full((300, 400), 255, np.uint8)
    sheet[:20, :20] = 0  # marks the top left corner
    words = [Word("LETTERING", 0, 0, 1, 1)] * 20
    monkeypatch.setattr("core.importers.ocr.read_words", lambda im, again=True: words if im[0, 0] == 0 else [])
    assert scan_file.quarter_turns(np.rot90(sheet, -turns)) == turns
