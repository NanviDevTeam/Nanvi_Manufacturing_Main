"""The strict check must accept a right model and reject wrong ones."""

import pytest

from core.pipeline import convert
from core.validate.drawing_check import verify
from tests.sample_drawings import make_revolved_pdf, revolved_truth

PART = [(0, 10), (30, 10), (30, 22), (24, 22), (24, 15), (0, 15)]


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return convert(str(make_revolved_pdf(tmp_path_factory.mktemp("v") / "part.pdf", PART)))


def test_right_model_passes(result):
    v = verify(result)
    assert v["solid"]["status"] == v["profile"]["status"] == "PASS"
    assert v["dimension_summary"]["FAIL"] == 0 and v["dimension_summary"]["PASS"] >= 5
    assert v["verdict"] != "FAIL"


@pytest.mark.parametrize(
    "wrong",
    [
        [(0, 10.3), (30, 10.3), (30, 22), (24, 22), (24, 15), (0, 15)],  # bore 0.6 mm too big
        [(0, 10), (30, 10), (30, 22), (23.5, 22), (23.5, 15), (0, 15)],  # flange 0.5 mm too thick
        [(0, 10), (30, 10), (30, 22), (27, 22), (27, 19), (24, 19), (24, 15), (0, 15)],  # extra step, no dimension on it
        [(0, 1000), (30, 1000), (30, 2200), (24, 2200), (24, 1500), (0, 1500)],  # wildly out of scale
    ],
)
def test_wrong_model_fails(result, wrong, monkeypatch):
    monkeypatch.setattr(result, "solid", revolved_truth(wrong))
    assert verify(result)["verdict"] == "FAIL"
