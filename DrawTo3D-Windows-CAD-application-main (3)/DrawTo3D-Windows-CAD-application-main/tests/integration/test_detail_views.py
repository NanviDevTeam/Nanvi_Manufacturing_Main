"""Enlarged detail views: a 5:1 detail shows a groove the 1:1 section leaves out (or repeats it)."""

import pytest

from core.pipeline import convert
from tests.sample_drawings import DETAIL_TRUTH, make_detail_pdf, revolved_truth


@pytest.mark.parametrize("simplified", [True, False], ids=["main-view-simplified", "main-view-complete"])
def test_detail_view_groove(simplified, tmp_path):
    pdf = make_detail_pdf(tmp_path / "grooved_tube.pdf", simplified=simplified)
    res = convert(str(pdf))
    truth = revolved_truth(DETAIL_TRUTH)
    assert res.solid.isValid()
    assert res.solid.Volume() == pytest.approx(truth.Volume(), rel=1e-6)
    used = {d["text"]: d["used_for"] for d in res.dimension_use}
    # the groove's own dimensions, written next to the detail, drive the model
    assert "cylinder r=19" in used["Ø38±0.05"]
    assert "axial distance 4" in used["4±0.05"]
    assert "axial distance 22" in used["22±0.05"]
    notes = " ".join(res.recipe.revolved.notes)
    assert "Detail B (5:1)" in notes
    if simplified:
        assert "taken from the detail" in notes


def test_detail_label_and_scale_found(tmp_path):
    from core.analysis import detail_views as dvw
    from core.analysis import section_profile as sp
    from core.importers import load_drawing

    page = load_drawing(make_detail_pdf(tmp_path / "d.pdf")).pages[0]
    _, _, bb, scale = sp.find_section_view(page)
    w = sp._outline_width(page)
    clusters = sp._clusters([s for s in page.segments if abs(s.width - w) < 0.02 and len(s.points) >= 2])
    found = dvw.find_detail_views(page, sp.label_rows(page), clusters, bb, scale)
    assert [(d.name, d.scale) for d in found] == [("B", 5.0)]
    assert dvw.detail_circle(page, "B", bb, sp.label_rows(page)) is not None
