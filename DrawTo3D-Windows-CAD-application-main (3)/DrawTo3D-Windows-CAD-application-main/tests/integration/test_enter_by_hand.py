"""A sheet that cannot be read still leads to a model: measured sizes to confirm, or a part entered by hand."""

import math

import cadquery as cq
import pytest

from core.builders.revolved import build_revolved
from core.choices import questions
from core.importers import load_drawing
from core.manual import InputError, PartInput, build_by_hand, steps_of, to_part
from core.models.recipe import Cut
from core.pipeline import convert, read_section
from tests.integration.test_drawing_styles import BODY, BORE, HEAD, HEAD_LENGTH, LENGTH, make_sleeve, truth

Q = math.pi / 4


def test_steps_bore_and_holes():
    part = PartInput(
        outside=[(40, 8)],
        inside=[(22, 3.5), (0, 4.5)],
        cuts=[Cut(size=8, y=-5), Cut(shape="hexagon", size=6, y=14, end="right", depth=5)],
    )
    solid = build_revolved(to_part(part))
    hexagon = 6**2 * math.sqrt(3) / 2
    # the Ø8 hole lies inside the Ø22 recess, so there it removes nothing more; the hexagon starts above the recess floor
    want = Q * 40**2 * 8 - Q * 22**2 * 3.5 - Q * 8**2 * 4.5 - hexagon * 5
    overlap = solid.Volume() - want
    assert solid.isValid() and 0 <= overlap < hexagon * 0.5
    assert isinstance(solid, cq.Solid)


@pytest.mark.parametrize(
    "part, says",
    [
        (PartInput(outside=[]), "at least one"),
        (PartInput(outside=[(20, 10)], inside=[(20, 10)]), "does not fit"),
        (PartInput(outside=[(20, 10)], inside=[(10, 12)]), "longer"),
        (PartInput(outside=[(20, 10)], inside=[(10, 10)], bore_offset=6), "does not fit"),
        (PartInput(outside=[(20, 10)], cuts=[Cut(size=3, x=40)]), "outside the part"),
    ],
)
def test_impossible_sizes_are_explained(part, says):
    with pytest.raises(InputError, match=says):
        to_part(part)


def test_entered_part_is_never_called_checked(tmp_path):
    doc = load_drawing(make_sleeve(tmp_path / "s.pdf", offset=0.0))
    part = PartInput(outside=[(BODY, LENGTH - HEAD_LENGTH), (HEAD, HEAD_LENGTH)], inside=[(BORE, LENGTH)])
    res = build_by_hand(doc, part, tmp_path / "s.step")
    assert res.solid.Volume() == pytest.approx(truth(), rel=1e-6)
    assert res.verification["verdict"] == "NOT CHECKED" and (tmp_path / "s.step").exists()
    assert res.report()["notes_for_review"]


def test_a_read_profile_is_the_start_for_the_form(tmp_path):
    part = steps_of(convert(make_sleeve(tmp_path / "s.pdf", offset=0.0)).recipe.revolved)
    assert sorted(part.outside) == sorted([(BODY, LENGTH - HEAD_LENGTH), (HEAD, HEAD_LENGTH)])
    assert part.inside == [(BORE, LENGTH)]


def _unreadable(tmp_path):
    """A drawing whose Ø signs were lost: only plain numbers are left."""
    doc = load_drawing(make_sleeve(tmp_path / "s.pdf", offset=0.0))
    page = doc.pages[0]
    for t in page.texts:
        t.text = t.text.replace("Ø", "?")
    return doc


def test_lost_diameter_signs_lead_to_questions(tmp_path):
    doc = _unreadable(tmp_path)
    asked = questions(read_section(doc))
    measured = {q.suggested: q for q in asked if q.measured}
    assert {BODY, HEAD, BORE, LENGTH} <= set(measured)
    assert all(q.must_confirm for q in measured.values())
    unconfirmed = read_section(doc)
    assert "nobody has confirmed" in unconfirmed.doubt
    sure = read_section(doc, {q.key: q.suggested for q in asked})
    assert not sure.doubt
    assert build_revolved(sure.part).Volume() == pytest.approx(truth(), rel=1e-3)


def test_one_corrected_size_gives_the_scale(tmp_path):
    """The sheet was printed at half size and no number could be read."""
    doc = _unreadable(tmp_path)
    doc.pages[0].texts = [t for t in doc.pages[0].texts if not any(c.isdigit() for c in t.text)]
    doc.title_block = None
    asked = questions(read_section(doc))
    assert asked and max(q.measured for q in asked if q.kind == "diameter") == pytest.approx(2 * HEAD, rel=0.01)
    sure = read_section(doc, {q.key: q.measured / 2 for q in asked if q.measured})
    assert not sure.doubt and build_revolved(sure.part).Volume() == pytest.approx(truth(), rel=0.01)


def test_the_window_offers_the_form_instead_of_an_error(qapp, monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from app.main_window import MainWindow
    from app.widgets.part_dialog import PartDialog
    from core.pipeline import NotReadable

    errors, shown = [], []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: errors.append(a[2]))
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    win = MainWindow()
    win.open_file(str(make_sleeve(tmp_path / "s.pdf", offset=0.0)), blocking=True)

    def fill(dlg):
        shown.append(dlg.part())  # it opens with what the app read
        for table in (dlg.outside, dlg.inside):
            while table.rowCount():
                table.drop()
        dlg.outside.add((30, 10))
        dlg.inside.add((12, 10))
        assert dlg.ok.isEnabled(), dlg.status.text()
        return PartDialog.Accepted

    monkeypatch.setattr(PartDialog, "exec", fill)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "hand.step"), ""))

    def unreadable(progress=None, cancelled=None):
        raise NotReadable("No section view found.")

    from PySide6.QtCore import QEventLoop, QTimer

    loop, poll = QEventLoop(), QTimer()  # two jobs in a row: the failed reading, then the entered part
    poll.timeout.connect(lambda: loop.quit() if win._job is None and getattr(win, "last_conversion", None) else None)
    win._run_job(lambda r: None, "Conversion", unreadable)
    poll.start(10)
    QTimer.singleShot(30000, loop.quit)
    loop.exec()
    poll.stop()
    assert len(shown) == 1 and not errors
    assert sorted(shown[0].outside) == sorted([(BODY, LENGTH - HEAD_LENGTH), (HEAD, HEAD_LENGTH)])
    assert shown[0].inside == [(BORE, LENGTH)]
    assert win.last_conversion.solid.Volume() == pytest.approx(Q * (30**2 - 12**2) * 10, rel=1e-6)
    assert (tmp_path / "hand.step").exists()
    win.close()


def test_measured_sizes_follow_a_corrected_one(qapp, tmp_path):
    from app.widgets.values_dialog import ValuesDialog

    doc = _unreadable(tmp_path)
    doc.pages[0].texts = [t for t in doc.pages[0].texts if not any(c.isdigit() for c in t.text)]
    doc.title_block = None
    asked = questions(read_section(doc))
    dlg = ValuesDialog(asked)
    r = next(i for i, q in enumerate(asked) if q.measured and abs(q.measured - 2 * HEAD) < 0.5)
    dlg.edits[r].setText("26")
    got = sorted(v for q, v in zip(asked, dlg.values().values(), strict=True) if q.measured)
    for want in (BORE, BODY, HEAD, LENGTH):
        assert min(abs(g - want) for g in got) < 0.15
    assert not dlg.ok.isEnabled()  # each still has to be confirmed


def test_confirmed_measurements_are_never_a_clean_pass(tmp_path, monkeypatch):
    """The model agrees with the outline it was measured from, whatever the sizes: the user has to compare them."""
    from core.validate.drawing_check import reasons

    doc = _unreadable(tmp_path)
    monkeypatch.setattr("core.importers.load_drawing", lambda *a, **k: doc)
    asked = questions(read_section(doc))
    res = convert(doc.source_path, values={q.key: q.suggested for q in asked})
    assert res.verification["verdict"] == "PASS WITH CHECKS"
    assert any("not read from it" in r for r in reasons(res.verification))
