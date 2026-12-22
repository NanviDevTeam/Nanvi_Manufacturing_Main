"""Sizes inside a tolerance: suggested by the app, chosen by the user, built and checked."""

import json

import pytest

from core.annotations import Placed
from core.choices import Question, ValueNotAllowed, keys_of, parse_value, propose, remember, remembered
from core.importers import load_drawing
from core.pipeline import convert, main
from tests.sample_drawings import make_revolved_pdf

SPOOL = [(0, 8), (60, 8), (60, 25), (50, 25), (50, 15), (10, 15), (10, 25), (0, 25)]


@pytest.fixture(scope="module")
def spool(tmp_path_factory):
    pdf = make_revolved_pdf(tmp_path_factory.mktemp("c") / "spool.pdf", SPOOL, tol="limits")
    return str(pdf), propose(load_drawing(pdf))


def _pick(qs, text):
    return next(q for q in qs if text in q.text)


def test_suggestions_are_the_middle_and_change_nothing(spool):
    pdf, qs = spool
    q = _pick(qs, "30.05/29.95")
    assert (q.lower, q.upper, q.suggested) == pytest.approx((29.95, 30.05, 30.0))
    assert q.allowed == "29.95 – 30.05" and not q.must_confirm
    assert [n for n, _ in q.options] == ["Middle", "Lowest", "Highest"]
    a, b = convert(pdf), convert(pdf, values={q.key: q.suggested for q in qs})
    assert a.checks["volume_mm3"] == b.checks["volume_mm3"]


def test_chosen_sizes_are_built_labelled_and_checked(spool):
    pdf, qs = spool
    dia, length = _pick(qs, "30.05/29.95"), _pick(qs, "60.05/59.95")
    res = convert(pdf, values={dia.key: 30.03, length.key: 59.96})
    assert 30.03 in res.checks["diameters"]
    zs = [z for s in res.section.part.segments for z in (s.start[0], s.end[0])]
    assert max(zs) - min(zs) == pytest.approx(59.96, abs=1e-6)
    assert "Ø30.03 (30.05/29.95)" in {a.text for a in res.section.annotations}
    row = next(r for r in res.verification["dimensions"] if r["target"] == 30.03)
    assert row["status"] == "PASS" and row["measured"] == 30.03 and row["confirmed_by_user"]
    assert res.verification["verdict"] != "FAIL"
    use = next(d for d in res.report()["dimensions"] if d["build_value"] == 30.03)
    assert use["suggested_value"] == 30.0 and use["confirmed_by_user"]


def test_linked_widths_follow_inside_their_limits(spool):
    _, qs = spool
    length = _pick(qs, "60.05/59.95")
    base = {q.key: q.suggested for q in qs}
    got = qs.fit(base, {length.key: 59.96})
    moved = {k for k in got if abs(got[k] - base[k]) > 1e-9}
    assert got[length.key] == 59.96 and 2 <= len(moved) <= 3
    assert all(q.problem(got[q.key]) is None for q in qs)


def _chain():
    """5.74 + 21.00 + 5.74 = 32.48, symmetric about 0."""
    from core.chain import Chain

    rows = [({0: -1, 1: 1}, 5.74), ({1: -1, 2: 1}, 21.0), ({0: -1, 3: 1}, 32.48), ({0: 1, 3: 1}, 0.0), ({1: 1, 2: 1}, 0.0)]
    base = {0: 5.74, 1: 21.0, 2: 32.48}
    return Chain(4, rows, {0: 0, 1: 1, 2: 2}), base, {0: (5.49, 5.99), 1: (20.75, 21.25), 2: (32.28, 32.68)}


def test_chain_keeps_the_fixed_size_exactly():
    chain, base, limits = _chain()
    assert chain.closed == {0, 1, 2} and chain.fit(base, limits, {}) == base
    got = chain.fit(base, limits, {0: 5.7})
    assert got[0] == 5.7 and 2 * got[0] + got[1] == pytest.approx(got[2], abs=1e-9)
    assert sum(abs(got[k] - base[k]) > 1e-9 for k in got) == 2  # only one other size moves
    got = chain.fit(base, limits, {0: 5.6, 1: 21.2})
    assert got[2] == pytest.approx(32.4)


def test_chain_refuses_what_cannot_fit():
    from core.chain import ChainConflict

    chain, base, limits = _chain()
    with pytest.raises(ChainConflict):
        chain.fit(base, limits, {0: 5.49})
    assert chain.reach(0, base, limits, {0: 5.49}) == pytest.approx((5.515, 5.965))


def test_every_size_can_go_to_either_end(spool):
    pdf, qs = spool
    for end in ("lower", "upper"):
        res = convert(pdf, values={q.key: getattr(q, end) for q in qs if q.kind == "diameter"})
        assert res.checks["valid"] and res.verification["dimension_summary"]["FAIL"] == 0


def test_a_size_outside_the_limits_is_refused(spool):
    pdf, qs = spool
    q = _pick(qs, "30.05/29.95")
    assert "above the largest" in q.problem(30.06) and "below the smallest" in q.problem(29.94)
    assert q.problem(30.05) is None and q.problem(float("nan")) and q.problem(0)
    with pytest.raises(ValueNotAllowed, match="above the largest"):
        convert(pdf, values={q.key: 30.06})


def test_max_note_must_be_confirmed(tmp_path):
    pdf = make_revolved_pdf(tmp_path / "c.pdf", SPOOL, fillet_note="R1.5 MIN", chamfer=None)
    doc = load_drawing(pdf)
    from core.pipeline import read_section

    sec = read_section(doc)
    k = next(a.index for a in sec.annotations if a.kind == "diameter")
    pd = sec.dims[k].parsed
    pd.lower = pd.upper = None
    pd.limit_kind = "MAX"
    from core.choices import questions

    q = questions(sec)[0]  # unclear sizes come first
    assert q.must_confirm and q.allowed.endswith("or less") and q.problem(q.suggested + 0.01)


def test_a_note_that_disagrees_with_the_drawn_size_must_be_confirmed(tmp_path):
    from core.choices import questions
    from core.pipeline import read_section

    sec = read_section(load_drawing(make_revolved_pdf(tmp_path / "c.pdf", SPOOL)))
    k = next(a.index for a in sec.annotations)
    from core.models.dimension import DimKind

    pd = sec.dims[k].parsed
    pd.kind, pd.value, pd.lower, pd.upper = DimKind.RADIUS, 1.5, None, None
    sec.drawn[k] = 1.0
    sec.annotations = [Placed("radius", "R1.5", value=1.5, index=k)]
    (q,) = questions(sec)
    assert q.must_confirm and ("As drawn", 1.0) in q.options and "drawn as 1.00" in q.why


def test_typed_numbers():
    assert [parse_value(t) for t in ("54,97", " 54.97 ", "Ø54.97")] == [54.97] * 3
    for bad in ("", "abc", "1,2,3"):
        with pytest.raises(ValueError):
            parse_value(bad)


def test_answers_are_remembered_per_drawing(tmp_path, spool):
    pdf, _ = spool
    store, other = tmp_path / "v.json", tmp_path / "other.pdf"
    other.write_bytes(b"x")
    remember(pdf, {"k": 1.25}, store)
    assert remembered(pdf, store) == {"k": 1.25} and remembered(other, store) == {}
    store.write_text("broken", encoding="utf-8")
    assert remembered(pdf, store) == {}


def test_repeated_texts_have_their_own_keys(spool):
    res = convert(spool[0])
    keys = keys_of(res.section.dims)
    assert len(set(keys)) == len(keys)


def test_command_line(spool, tmp_path, capsys):
    out = tmp_path / "s.step"
    assert main([spool[0], "--list-values"]) == 0
    assert "30.05/29.95" in capsys.readouterr().out
    assert main([spool[0], "-o", str(out), "--set", "30.05/29.95=30.02"]) == 0
    assert 30.02 in json.loads(out.with_suffix(".report.json").read_text(encoding="utf-8"))["checks"]["diameters"]
    for bad in ("30.05/29.95=31", "99=1", "30.05/29.95=x"):
        with pytest.raises(SystemExit):
            main([spool[0], "-o", str(out), "--set", bad])


# ----------------------------------------------------------------------------- the table in the app
def _questions():
    return [
        Question("r", "4X R1.5 MIN", "radius", 1.5, None, 1.5, "Smallest size the note allows", True, [("Minimum", 1.5)]),
        Question("d", "Ø54.98/54.96", "diameter", 54.96, 54.98, 54.97, "Middle", False, [("Middle", 54.97), ("Highest", 54.98)]),
    ]


@pytest.fixture
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    yield QApplication.instance() or QApplication([])


def test_table_insists_only_on_unclear_sizes(qapp):
    from app.widgets.values_dialog import OWN, ValuesDialog

    dlg = ValuesDialog(_questions())
    assert dlg.ticks[1] is None and not dlg.ok.isEnabled()
    dlg.ticks[0].setChecked(True)
    assert dlg.ok.isEnabled() and dlg.values() == {"r": 1.5, "d": 54.97}
    dlg.edits[1].setText("54,99")
    assert not dlg.ok.isEnabled() and "above the largest" in dlg.status.text()
    dlg.edits[1].setText("54,975")
    assert dlg.ok.isEnabled() and dlg.values()["d"] == 54.975 and dlg.combos[1].currentText() == OWN
    dlg.combos[1].setCurrentIndex(1)
    dlg._picked(1)
    assert dlg.values()["d"] == 54.98
    dlg.edits[0].setText("2")  # a new size needs a new confirmation
    assert not dlg.ok.isEnabled()
    dlg.use_suggestions()
    assert dlg.values() == {"r": 1.5, "d": 54.97} and not dlg.ok.isEnabled()


def test_table_moves_linked_widths_and_refuses_conflicts(qapp):
    from types import SimpleNamespace

    from app.widgets.values_dialog import ValuesDialog
    from core.analysis.dim_parse import parse_limit_pair
    from core.choices import OpenSizes

    chain, base, limits = _chain()
    raws = ["5.99/5.49", "21.25/20.75", "32.68/32.28"]
    dims = [SimpleNamespace(raw=t, parsed=parse_limit_pair(*t.split("/"))) for t in raws]
    qs = [
        Question(k, t, "linear", *limits[i], base[i], "Middle") for i, (k, t) in enumerate(zip(keys_of(dims), raws, strict=True))
    ]
    dlg = ValuesDialog(OpenSizes(qs, SimpleNamespace(chain=chain, dims=dims)))
    dlg.edits[0].setText("5.70")
    a, b, total = dlg.values().values()
    assert a == 5.7 and 2 * a + b == pytest.approx(total) and len(dlg._moved) == 1 and dlg.ok.isEnabled()
    dlg.edits[2].setText("32.48")  # the overall length is now fixed too: the middle has to follow
    assert dlg.values()[qs[1].key] == pytest.approx(21.08)
    dlg.edits[0].setText("5.49")
    assert not dlg.ok.isEnabled() and "does not add up" in dlg.status.text() and "would fit" in dlg.status.text()
    dlg.use_suggestions()
    assert list(dlg.values().values()) == [5.74, 21.0, 32.48] and dlg.ok.isEnabled()


def test_table_starts_with_the_remembered_sizes(qapp):
    from app.widgets.values_dialog import ValuesDialog

    dlg = ValuesDialog(_questions(), {"r": 1.8, "d": 60.0})  # 60 is no longer allowed
    assert dlg.values() == {"r": 1.8, "d": 54.97} and dlg.ticks[0].isChecked() and dlg.ok.isEnabled()


def test_convert_asks_then_builds_at_the_answers(qapp, spool, tmp_path, monkeypatch):
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    import core.choices as choices
    from app.main_window import MainWindow
    from app.widgets.values_dialog import ValuesDialog

    store, out = tmp_path / "v.json", tmp_path / "s.step"
    monkeypatch.setattr(choices, "_store_file", lambda: store)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    errors = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: errors.append(a[-1]))
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: errors.append(a[-1]))

    def answer(self):
        r = next(i for i, q in enumerate(self.questions) if "30.05/29.95" in q.text)
        self.edits[r].setText("30.04")
        assert self.ok.isEnabled()
        return ValuesDialog.Accepted

    monkeypatch.setattr(ValuesDialog, "exec", answer)
    win = MainWindow()
    win.open_file(spool[0], blocking=True)
    win.convert_dialog()
    loop, timer = QEventLoop(), QTimer()
    QTimer.singleShot(60000, loop.quit)
    timer.timeout.connect(lambda: loop.quit() if errors or (getattr(win, "last_conversion", None) and not win._job) else None)
    timer.start(20)
    loop.exec()
    assert not errors and 30.04 in win.last_conversion.checks["diameters"]
    assert 30.04 in choices.remembered(spool[0]).values()
    built = [win.dim_table.item(r, 3).text() for r in range(win.dim_table.rowCount()) if win.dim_table.item(r, 3)]
    assert "30.04" in built
    win.close()
