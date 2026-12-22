"""The form for a sheet that cannot be read starts with what the round view and the section show."""

import math

import pytest

from core.analysis.end_views import suggest
from core.builders.revolved import build_revolved
from core.importers import load_drawing
from core.manual import InputError, PartInput, to_part

MM = 72 / 25.4
R, T = 24.0, 10.0  # a disc Ø48 x 10 with R2 at the left end
BORE, BORE_T = 13.0, 4.0  # Ø26 x 4 from the left
OFF, HOLE, POCKET, POCKET_T = 6.0, 4.5, 12.0, 3.0  # Ø9 through and Ø24 x 3 from the right, 6 below the axis
FLATS, HEX_UP, HEX_T = 5.0, 18.0, 6.0  # hexagon from the right, 18 above the axis


def make_offset_disc(path, upright=False, picture=False):
    """Round view, section to its right (or below it), no readable size on the sheet."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=420 * MM, height=297 * MM)
    cx, cy, x0 = 90.0, 120.0, 160.0

    def at(x, y):
        return pymupdf.Point(*((y, x) if upright else (x, y))) * MM

    def line(a, b, w=0.5):
        page.draw_line(at(*a), at(*b), width=w * MM)

    for dy, r in ((0, R), (0, BORE), (OFF, HOLE)):
        page.draw_circle(at(cx, cy + dy), r * MM, width=0.5 * MM)
    side = FLATS / math.sqrt(3)
    corner = [(cx + side * math.cos(k * math.pi / 3), cy - HEX_UP + side * math.sin(k * math.pi / 3)) for k in range(6)]
    for a, b in zip(corner, corner[1:] + corner[:1], strict=True):
        line(a, b)
    line((cx, cy - R - 5), (cx, cy + R + 5), 0.18)  # centre lines, as on every sheet
    line((cx - 4, cy - HEX_UP), (cx + 4, cy - HEX_UP), 0.18)
    x1 = x0 + T
    line((x0, cy - R + 2), (x0, cy + R - 2))
    line((x1, cy - R), (x1, cy + R))
    for s in (-1, 1):
        line((x0 + 2, cy + s * R), (x1, cy + s * R))
        mid = (x0 + 2 - 2 * math.sqrt(0.5), cy + s * (R - 2 + 2 * math.sqrt(0.5)))
        sh = page.new_shape()
        k = 0.5523 * 2
        a, b = (x0, cy + s * (R - 2)), (x0 + 2, cy + s * R)
        sh.draw_bezier(at(*a), at(x0, a[1] + s * k), at(b[0] - k, b[1]), at(*b))
        sh.finish(width=0.5 * MM)
        sh.commit()
        assert abs(math.hypot(mid[0] - x0 - 2, mid[1] - cy - s * (R - 2)) - 2) < 1e-9
        line((x0, cy + s * BORE), (x0 + BORE_T, cy + s * BORE))
        line((x1 - POCKET_T, cy + OFF + s * POCKET), (x1, cy + OFF + s * POCKET))
        line((x0 + BORE_T, cy + OFF + s * HOLE), (x1 - POCKET_T, cy + OFF + s * HOLE))
        line((x1 - HEX_T, cy - HEX_UP + s * FLATS / 2 * 1.0), (x1, cy - HEX_UP + s * FLATS / 2 * 1.0))
    line((x0 + BORE_T, cy - BORE), (x0 + BORE_T, cy + BORE))
    line((x1 - POCKET_T, cy + OFF - POCKET), (x1 - POCKET_T, cy + OFF + POCKET))
    line((x1 - HEX_T, cy - HEX_UP - FLATS / 2), (x1 - HEX_T, cy - HEX_UP + FLATS / 2))
    for y in (cy - R, cy + R):  # thin dimension lines that run on from the outline
        line((x0 + 2, y), (x0 - 20, y), 0.18)
    line((x0 - 15, cy - R), (x0 - 15, cy + R), 0.18)
    # the pocket is seen from the other end
    far = 250.0
    for dy, r in ((0, R), (OFF, POCKET), (OFF, HOLE)):
        page.draw_circle(at(far, cy + dy), r * MM, width=0.5 * MM)
    page.insert_text((20 * MM, 280 * MM), "SCALE 1:1", fontsize=10)
    doc.save(path)
    return path


@pytest.mark.parametrize("upright", [False, True])
def test_every_hole_is_suggested_with_its_place_and_depth(tmp_path, upright):
    got = suggest(load_drawing(make_offset_disc(tmp_path / "r.pdf", upright)).pages[0])
    part = got.part
    assert part.outside == [(48.0, 10.0)]
    assert part.inside == [(26.0, 4.0), (0.0, 6.0)]
    assert part.edges == {"left": ("round", 2.0)}
    cuts = {(c.shape, c.size, c.x, c.y, c.end, c.depth) for c in part.cuts}
    assert cuts == {
        ("round", 9.0, -6.0, 0.0, "left", 0.0),
        ("round", 24.0, -6.0, 0.0, "right", 3.0),
        ("hexagon", 5.0, 18.0, 0.0, "right", 6.0),
    }
    assert len(got.holes) == 3 and all("measured" in w for w in got.holes)
    assert build_revolved(to_part(part)).isValid()


def test_a_bare_disc_is_no_suggestion(tmp_path):
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page(width=420 * MM, height=297 * MM)
    page.draw_circle((200, 200), 60, width=1.4)
    page.draw_rect(pymupdf.Rect(400, 140, 430, 260), width=1.4)
    page.insert_text((20, 800), "SCALE 1:1")
    doc.save(tmp_path / "d.pdf")
    assert suggest(load_drawing(tmp_path / "d.pdf").pages[0]) is None


def test_rims():
    from math import pi

    plain = build_revolved(to_part(PartInput([(20, 10)]))).Volume()
    bevel = build_revolved(to_part(PartInput([(20, 10)], edges={"right": ("chamfer", 1)}))).Volume()
    assert plain - bevel == pytest.approx(2 * pi * 0.5 * (10 - 1 / 3), rel=1e-6)
    both = build_revolved(to_part(PartInput([(20, 10)], edges={"left": ("round", 2), "right": ("round", 1)})))
    assert both.isValid() and both.Volume() < plain
    with pytest.raises(InputError, match="does not fit"):
        to_part(PartInput([(20, 10)], edges={"left": ("round", 10)}))


def test_a_whole_sheet_pasted_as_a_picture_is_read_at_its_own_size(tmp_path):
    """An A3 sheet shrunk to 70 % on an A3 page: its sizes are those of the sheet, not of the page."""
    import pymupdf

    src = pymupdf.open(make_offset_disc(tmp_path / "r.pdf"))
    pix = src[0].get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
    doc = pymupdf.open()
    page = doc.new_page(width=420 * MM, height=297 * MM)
    page.insert_image(pymupdf.Rect(30, 30, 30 + 0.7 * page.rect.width, 30 + 0.7 * page.rect.height), pixmap=pix)
    for i in range(80):
        page.draw_line((900, 10 + 8 * i), (1180, 10 + 8 * i))
    page.insert_text((950, 800), "SCALE 1:1")
    doc.save(tmp_path / "p.pdf")
    loaded = load_drawing(tmp_path / "p.pdf")
    assert any("read by itself" in w for w in loaded.import_warnings)
    part = suggest(loaded.pages[0]).part
    assert part.outside[0] == pytest.approx((48, 10), abs=0.15)
    assert {(c.shape, round(c.size), round(c.x)) for c in part.cuts} >= {("round", 24, -6), ("round", 9, -6), ("hexagon", 5, 18)}


def test_the_form_shows_the_suggestion(qapp, tmp_path):
    from app.widgets.part_dialog import PartDialog

    got = suggest(load_drawing(make_offset_disc(tmp_path / "r.pdf")).pages[0])
    dlg = PartDialog(None, "", got)
    assert dlg.ok.isEnabled()
    assert dlg.part() == got.part
    assert "measured" in dlg.holes.item(0, dlg.holes.fields).text()
