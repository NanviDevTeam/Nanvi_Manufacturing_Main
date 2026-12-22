import math

import pytest

from core.annotations import Placed, fmt, layout, printed_text, text_width
from core.models.recipe import ProfileSegment

BOX = [(-10, 20), (10, 20), (10, 30), (-10, 30)]
SEGS = [ProfileSegment(kind="line", start=a, end=b) for a, b in zip(BOX, BOX[1:] + BOX[:1], strict=True)]


def _by_text(lay):
    return {s.label.text: s for s in lay.shapes}


def test_number_format():
    assert [fmt(v) for v in (32.48, 4.0, 39.965, 21.0000001)] == ["32.48", "4.00", "39.965", "21.00"]


def test_diameter_line_spans_the_diameter_right_of_the_part():
    s = _by_text(layout(SEGS, [Placed("diameter", "Ø60", a=30.0)]))["Ø60.00"]
    assert {tip[1] for tip, _ in s.arrows} == {30.0, -30.0}
    assert s.label.vertical and min(tip[0] for tip, _ in s.arrows) > 10


def test_widths_stack_above_without_overlapping():
    placed = [Placed("linear", "", a=a, b=b) for a, b in ((-10, 10), (-10, -6), (-5, 5), (-2, 0), (6, 10))]
    lay = layout(SEGS, placed)
    assert len(lay.shapes) == 5
    boxes = []
    for s in lay.shapes:
        (a, y), (b, _) = (tip for tip, _ in s.arrows)
        assert y > 30 and s.label.text == fmt(abs(b - a))
        w = text_width(s.label.text, lay.text_height) / 2
        boxes.append((y, min(a, b, s.label.at[0] - w), max(a, b, s.label.at[0] + w)))
    for i, (y, a, b) in enumerate(boxes):
        assert not any(y == y2 and a < b2 and a2 < b for y2, a2, b2 in boxes[i + 1 :])


def test_same_width_is_shown_once_and_the_driving_one_wins():
    lay = layout(SEGS, [Placed("linear", "(20)", a=-10, b=10, reference=True), Placed("linear", "20", a=-10, b=10)])
    assert [(s.raw, s.reference) for s in lay.shapes] == [("20", False)]


def test_leader_ends_on_the_feature():
    lay = layout(
        SEGS, [Placed("radius", "R1.5", value=1.5, points=[(10, 30), (-10, 30)]), Placed("angle", "", value=40, points=[(0, 25)])]
    )
    s = _by_text(lay)
    assert s["R1.50"].arrows[0][0] == (-10, 30)
    assert math.hypot(*s["R1.50"].arrows[0][1]) == pytest.approx(1)
    assert "40.00°" in s


@pytest.mark.parametrize(
    "raw,kind,value,pair,shown",
    [
        ("54.98/54.96", "diameter", 54.97, True, "Ø54.97 (54.98/54.96)"),
        ("54,98/54,96", "diameter", 54.97, True, "Ø54,97 (54,98/54,96)"),
        ("60.5/60.0", "diameter", 60.25, True, "Ø60.25 (60.5/60.0)"),
        ("2X R 0.50/0.20", "radius", 0.35, True, "2X R0.35 (0.50/0.20)"),
        ("41.0°/39.0°", "angle", 40.0, True, "40.0° (41.0/39.0)"),
        ("1.00/0.75 X 45°", "chamfer", 0.875, True, "0.875 × 45° (1.00/0.75)"),
        ("24.44 0/-0.5", "linear", 24.44, False, "24.44 0/-0.5"),
        ("85 ±0,3", "diameter", 85.0, False, "Ø85 ±0,3"),
        ("32,5 \x01#0,1", "linear", 32.5, False, "32,5 ±0,1"),
        ("(10.5)", "linear", 10.5, False, "(10.5)"),
    ],
)
def test_labels_repeat_the_sheet_digit_for_digit(raw, kind, value, pair, shown):
    assert printed_text(raw, kind, value, pair, 45.0) == shown
