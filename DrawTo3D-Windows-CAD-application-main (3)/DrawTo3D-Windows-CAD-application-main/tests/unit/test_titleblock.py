import pytest

from core.analysis.titleblock import (
    parse_general_tolerances,
    parse_mass_kg,
    parse_projection,
    parse_scale,
    parse_title_block,
    parse_units,
)
from core.models.drawing import Page, Projection, TextSpan, Units


@pytest.mark.parametrize(
    "text,expected",
    [("1:1", (1, 1)), ("2 : 1", (2, 1)), ("SCALE 1:2", (1, 2)), ("1:2.5", (1, 2.5)), ("NTS", None), (None, None), ("0:1", None)],
)
def test_parse_scale(text, expected):
    assert parse_scale(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ALL DIMENSIONS ARE IN MILLIMETERS", Units.MM),
        ("DIMENSIONS IN MM", Units.MM),
        ("DIMENSIONS ARE IN INCHES", Units.INCH),
        ("UNITS: IN", Units.INCH),
        ("DIMENSIONS IN MM [INCHES]", Units.MM),
        ("NO UNITS HERE", None),
    ],
)
def test_parse_units(text, expected):
    assert parse_units(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("THIRD ANGLE PROJECTION", Projection.THIRD_ANGLE),
        ("3RD ANGLE", Projection.THIRD_ANGLE),
        ("First-angle projection", Projection.FIRST_ANGLE),
        ("1ST ANGLE", Projection.FIRST_ANGLE),
        ("nothing", Projection.UNKNOWN),
        ("FIRST ANGLE / THIRD ANGLE", Projection.UNKNOWN),
    ],
)
def test_parse_projection(text, expected):
    assert parse_projection(text) == expected


def test_general_tolerances_formats():
    gt = parse_general_tolerances(["TOLERANCES: X.X ±0.1   X.XX ±0.05", "X ±0.5", "ANGULAR ±0.5°", ".XXX +/- 0.005"])
    assert gt.linear == {1: 0.1, 2: 0.05, 0: 0.5, 3: 0.005}
    assert gt.angular_deg == 0.5


def test_general_tolerances_words_and_minutes():
    gt = parse_general_tolerances(["ONE PLACE DECIMAL ±0.2", "TWO PLACE DECIMAL ±0.02", "ANGLES ±30'"])
    assert gt.linear == {1: 0.2, 2: 0.02}
    assert gt.angular_deg == pytest.approx(0.5)


@pytest.mark.parametrize(
    "rows,expected",
    [(["MASS: 0.190 kg"], 0.19), (["WEIGHT 190 g"], 0.19), (["MASS 1 LB"], 0.45359237), (["nothing"], None)],
)
def test_mass(rows, expected):
    assert parse_mass_kg(rows) == (pytest.approx(expected) if expected else None)


def _span(text, x, y, size=3.0):
    return TextSpan(text=text, bbox=(x, y - size, x + 0.6 * size * len(text), y), origin=(x, y), size=size)


def test_missing_fields_are_flagged_not_guessed():
    page = Page(index=0, width_mm=420, height_mm=297, texts=[_span("HELLO", 10, 10)])
    tb = parse_title_block(page)
    assert tb.units == Units.MM  # spec default ...
    fields = {f.field: f.level for f in tb.flags}
    assert fields["units"] == "question"  # ... but the user is asked to confirm
    assert fields["projection"] == "question"
    assert fields["scale"] == "warning"
    assert tb.projection == Projection.UNKNOWN


def test_detail_view_scale_is_not_sheet_scale():
    page = Page(
        index=0,
        width_mm=420,
        height_mm=297,
        texts=[_span("DETAIL B SCALE 2:1", 300, 270), _span("SCALE", 20, 100), _span("1:1", 40, 100)],
    )
    assert parse_title_block(page).sheet_scale == (1, 1)


def _tspan(text, x0, y0, x1, y1, size):
    from core.models.drawing import TextSpan

    return TextSpan(text=text, bbox=(x0, y0, x1, y1), origin=(x0, y1), size=size, angle=0.0)


def _tpage(spans):
    from core.models.drawing import Page

    return Page(index=0, width_mm=841, height_mm=594, segments=[], texts=spans)


def test_value_in_same_cell_below_right_of_label():
    from core.analysis.titleblock import find_field

    # Layout of a real A1 sheet: big value text sits lower-right of its label, a smaller
    # unrelated field ("1 OF 1") is straight below.
    page = _tpage(
        [
            _tspan("DRAWING NUMBER:", 733.7, 549.8, 774.7, 557.5, 4.55),
            _tspan("12345-67", 770.9, 553.5, 820.8, 571.2, 10.4),
            _tspan("1 OF 1", 761.2, 567.8, 779.8, 574.5, 3.9),
            _tspan("TITLE:", 688.8, 527.6, 705.1, 535.4, 4.55),
            _tspan("IDLER PULLEY", 731.1, 534.0, 777.9, 545.0, 6.5),
            _tspan("SCALE", 688.5, 567.3, 702.2, 575.1, 4.55),
            _tspan("1:1", 714.5, 567.8, 721.5, 574.5, 3.9),
            _tspan("1", 804.5, 579.7, 808.9, 592.2, 7.35),
        ]
    )
    assert find_field(page, "drawing_number") == "12345-67"
    assert find_field(page, "title") == "IDLER PULLEY"
    assert find_field(page, "scale") == "1:1"


def test_latest_revision_from_revision_table():
    from core.analysis.titleblock import latest_revision

    rows = ["B01", "C01", "C02", "D01", "E01", "F01", "G01"]
    spans = [_tspan("REVISION HISTORY", 733.9, 19.9, 765.1, 25.5, 3.25), _tspan("REV", 679.1, 25.9, 684.9, 31.5, 3.25)]
    spans += [_tspan(r, 679.1, 31.9 + 6 * k, 684.9, 37.5 + 6 * k, 3.25) for k, r in enumerate(rows)]
    spans.append(_tspan("A", 829.9, 551.7, 834.3, 564.2, 7.35))  # zone letter far below: not part of the table
    assert latest_revision(_tpage(spans)) == "G01"


def test_mass_units():
    from core.analysis.titleblock import parse_mass_kg

    assert parse_mass_kg(["CALCULATED WEIGHT: 188gms"]) == 0.188
    assert parse_mass_kg(["ESTIMATED WEIGHT BEFORE PAINT: 551 grams"]) == 0.551
    assert parse_mass_kg(["ESTIMATED MASS: 0.279 kg"]) == 0.279
