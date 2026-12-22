"""Many different revolved parts: each drawing is generated from a known profile and must
convert back to exactly that solid (volume, length, outside diameter)."""

import pytest

from core.pipeline import convert
from tests.sample_drawings import make_revolved_pdf, revolved_truth

SPOOL = [(0, 8), (60, 8), (60, 25), (50, 25), (50, 15), (10, 15), (10, 25), (0, 25)]
STEPPED = [(0, 6), (20, 6), (20, 10), (45, 10), (45, 18), (0, 18)]
COLLAR = [(0, 10), (30, 10), (30, 22), (24, 22), (24, 15), (0, 15)]

CASES = {
    "tube_as_long_as_wide": dict(profile=[(0, 10), (40, 10), (40, 20), (0, 20)]),
    "spool": dict(profile=SPOOL),
    "stepped_bore": dict(profile=STEPPED),
    "solid_shaft": dict(profile=[(0, 0), (80, 0), (80, 8), (55, 8), (55, 12), (20, 12), (20, 10), (0, 10)]),
    "vertical_axis": dict(profile=COLLAR, vertical=True),
    "scale_2_to_1": dict(profile=[(0, 4), (20, 4), (20, 9), (14, 9), (14, 6), (0, 6)], scale=2.0),
    "scale_1_to_2": dict(profile=[(0, 40), (180, 40), (180, 95), (150, 95), (150, 60), (0, 60)], scale=0.5),
    "limit_dimensions": dict(profile=[(0, 12), (35, 12), (35, 30), (28, 30), (28, 20), (0, 20)], tol="limits"),
    "conical_side": dict(profile=[(0, 8), (40, 8), (40, 20), (25, 20), (10, 14), (0, 14)]),
    "drawn_3pct_off_scale": dict(profile=STEPPED, draw_error=0.97),
    "stated_scale_wrong": dict(profile=[(0, 40), (180, 40), (180, 95), (150, 95), (150, 60), (0, 60)], scale=0.5, draw_error=1.6),
    "label_section_view": dict(profile=COLLAR, label="SECTION VIEW B-B"),
    "no_label": dict(profile=COLLAR, label=""),
    "label_joined": dict(profile=COLLAR, label="SECTION-AA"),
    "one_stroke_width_hatched": dict(profile=SPOOL, hatched=True),
}


@pytest.mark.parametrize("name", list(CASES))
def test_revolved_variety(name, tmp_path):
    kw = CASES[name]
    pdf = make_revolved_pdf(tmp_path / f"{name}.pdf", **kw)
    res = convert(str(pdf))
    truth = revolved_truth(kw["profile"])
    assert res.solid.isValid()
    assert res.solid.Volume() == pytest.approx(truth.Volume(), rel=1e-6)
    bb, tb = res.solid.BoundingBox(), truth.BoundingBox()
    assert bb.zlen == pytest.approx(tb.zlen, abs=1e-4)
    assert max(bb.xlen, bb.ylen) == pytest.approx(max(tb.xlen, tb.ylen), abs=1e-4)


def test_flat_plate_is_refused(tmp_path):
    import pymupdf as fitz

    from tests.sample_drawings import MM, _p

    doc = fitz.open()
    page = doc.new_page(width=297 * MM, height=210 * MM)
    sh = page.new_shape()
    sh.draw_rect(fitz.Rect(*_p(100, 80), *_p(160, 110)))
    sh.draw_circle(_p(130, 95), 5 * MM)
    sh.finish(width=0.5 * MM, color=(0, 0, 0))
    sh.commit()
    for x, y, t in [(125, 75, "60"), (165, 96, "30"), (136, 90, "Ø10")]:
        page.insert_text(_p(x, y), t, fontsize=3.5 * MM, fontname="helv")
    pdf = tmp_path / "plate.pdf"
    doc.save(str(pdf))
    with pytest.raises(RuntimeError, match="could not read this drawing by itself"):
        convert(str(pdf))
