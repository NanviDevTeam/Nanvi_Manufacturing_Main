"""Every conversion is checked against its drawing, and the app shows the result."""

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.pipeline import convert
from core.validate import drawing_check
from tests.sample_drawings import make_revolved_pdf, revolved_truth

PART = [(0, 10), (30, 10), (30, 22), (24, 22), (24, 15), (0, 15)]
WRONG = [(0, 10.3), (30, 10.3), (30, 22), (24, 22), (24, 15), (0, 15)]


@pytest.fixture(scope="module")
def pdf(tmp_path_factory):
    return make_revolved_pdf(tmp_path_factory.mktemp("c") / "part.pdf", PART)


def test_convert_runs_the_check_and_reports_it(pdf):
    res = convert(str(pdf))
    assert res.verification["verdict"] == "PASS"
    rep = json.loads(json.dumps(res.report(), allow_nan=False))  # strict JSON, no arrays
    assert rep["verification"]["verdict"] == "PASS"
    assert not [k for k in rep["verification"]["profile"] if k.startswith("_")]


def test_open_limits_are_strict_json():
    v = {"dimensions": [{"lower": 1.5, "upper": float("inf")}], "_x": object()}
    assert drawing_check.public(v) == {"dimensions": [{"lower": 1.5, "upper": None}]}


def test_crashing_check_is_never_a_pass(pdf, monkeypatch):
    def boom(*a):
        raise ValueError("boom")

    monkeypatch.setattr(drawing_check, "verify", boom)
    res = convert(str(pdf))
    assert res.verification["verdict"] == "NOT CHECKED"
    assert "boom" in drawing_check.reasons(res.verification)[0]


def test_check_view_shows_pass_fail_and_clears(pdf):
    from PySide6.QtWidgets import QApplication

    from app.widgets.check_view import CheckView

    app = QApplication.instance() or QApplication([])
    res = convert(str(pdf))
    view = CheckView()
    view.resize(700, 600)
    view.set_result(res.verification)
    assert view.banner.text().startswith("PASSED")
    assert view.table.rowCount() == len(res.verification["dimensions"])
    res.solid = revolved_truth(WRONG)
    view.set_result(drawing_check.verify(res))
    assert view.banner.text().startswith("FAILED")
    assert view.table.item(0, 5).text() == "Wrong"  # problems come first
    assert not view.grab().isNull()
    view.clear()
    assert view.table.rowCount() == 0 and "Not converted" in view.banner.text()
    app.processEvents()
