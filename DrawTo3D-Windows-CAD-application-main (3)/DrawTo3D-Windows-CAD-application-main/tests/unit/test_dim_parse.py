import pytest

from core.analysis.dim_parse import NotADimension, parse_dim_text, parse_limit_pair
from core.models.dimension import DimKind

A = pytest.approx

CASES = [
    # text, kind, value, lower, upper, multiplier, reference, limit, angle
    ("25", DimKind.LINEAR, 25, None, None, 1, False, None, None),
    ("25.4", DimKind.LINEAR, 25.4, None, None, 1, False, None, None),
    (".5", DimKind.LINEAR, 0.5, None, None, 1, False, None, None),
    ("Ø25", DimKind.DIAMETER, 25, None, None, 1, False, None, None),
    ("ø 12.5", DimKind.DIAMETER, 12.5, None, None, 1, False, None, None),
    ("⌀8", DimKind.DIAMETER, 8, None, None, 1, False, None, None),
    ("DIA 30", DimKind.DIAMETER, 30, None, None, 1, False, None, None),
    ("30 DIA", None, None, None, None, None, None, None, None),  # not supported order -> rejected
    ("R1.5", DimKind.RADIUS, 1.5, None, None, 1, False, None, None),
    ("4X R1.5", DimKind.RADIUS, 1.5, None, None, 4, False, None, None),
    ("4X R1.5 MIN", DimKind.RADIUS, 1.5, None, None, 4, False, "MIN", None),
    ("R2 MAX", DimKind.RADIUS, 2, None, None, 1, False, "MAX", None),
    ("SR4", DimKind.SPHERICAL_RADIUS, 4, None, None, 1, False, None, None),
    ("8X 0.25 X 45° MAX", DimKind.CHAMFER, 0.25, None, None, 8, False, "MAX", 45),
    ("8X 0.25 X 45$ MAX", DimKind.CHAMFER, 0.25, None, None, 8, False, "MAX", 45),
    ("1 X 45°", DimKind.CHAMFER, 1, None, None, 1, False, None, 45),
    ("0.5 X 30°", DimKind.CHAMFER, 0.5, None, None, 1, False, None, 30),
    ("C1", DimKind.CHAMFER, 1, None, None, 1, False, None, 45),
    ("2X C0.5", DimKind.CHAMFER, 0.5, None, None, 2, False, None, 45),
    ("25±0.1", DimKind.LINEAR, 25, 24.9, 25.1, 1, False, None, None),
    ("25 ± 0.05", DimKind.LINEAR, 25, 24.95, 25.05, 1, False, None, None),
    ("25 +/- 0.2", DimKind.LINEAR, 25, 24.8, 25.2, 1, False, None, None),
    ("Ø20±0.02", DimKind.DIAMETER, 20, 19.98, 20.02, 1, False, None, None),
    ("25 +0.1/-0", DimKind.LINEAR, 25, 25.0, 25.1, 1, False, None, None),
    ("25 +0.1 -0.05", DimKind.LINEAR, 25, 24.95, 25.1, 1, False, None, None),
    ("Ø10 +0.015/-0", DimKind.DIAMETER, 10, 10.0, 10.015, 1, False, None, None),
    ("(10.5)", DimKind.LINEAR, 10.5, None, None, 1, True, None, None),
    ("( 10.5 )", DimKind.LINEAR, 10.5, None, None, 1, True, None, None),
    ("(Ø40)", DimKind.DIAMETER, 40, None, None, 1, True, None, None),
    ("[30.48]", DimKind.LINEAR, 30.48, None, None, 1, False, None, None),
    ("30°", DimKind.ANGLE, 30, None, None, 1, False, None, None),
    ("45$", DimKind.ANGLE, 45, None, None, 1, False, None, None),
    ("M8x1.25", DimKind.THREAD, 8, None, None, 1, False, None, None),
    ("M8", DimKind.THREAD, 8, None, None, 1, False, None, None),
    ("4X M6", DimKind.THREAD, 6, None, None, 4, False, None, None),
    ("4.0 MIN", DimKind.LINEAR, 4.0, None, None, 1, False, "MIN", None),
    ("4.0 MIN THICKNESS", DimKind.LINEAR, 4.0, None, None, 1, False, "MIN", None),
    ("6X Ø6.6 THRU", DimKind.DIAMETER, 6.6, None, None, 6, False, None, None),
    ("12 TYP", DimKind.LINEAR, 12, None, None, 1, False, None, None),
    ("Ø50 PCD", DimKind.DIAMETER, 50, None, None, 1, False, None, None),
]


@pytest.mark.parametrize("text,kind,value,lower,upper,mult,ref,limit,angle", CASES)
def test_parse(text, kind, value, lower, upper, mult, ref, limit, angle):
    if kind is None:
        with pytest.raises(NotADimension):
            parse_dim_text(text)
        return
    pd = parse_dim_text(text)
    assert pd.kind == kind
    assert pd.value == A(value)
    assert pd.lower == (A(lower) if lower is not None else None)
    assert pd.upper == (A(upper) if upper is not None else None)
    assert pd.multiplier == mult
    assert pd.is_reference == ref
    assert pd.limit_kind == limit
    assert pd.angle_deg == (A(angle) if angle is not None else None)


@pytest.mark.parametrize(
    "text",
    [
        "MATERIAL: SAE J403 1018 STEEL",
        "04APR16",
        "SCALE 2:1",
        "12345-67",
        "ECR 12345",
        "SHEET 1 OF 1",
        "(10.5",
        "2 X 3",
        "TEST HUBLOAD: 1,428 N",
        "Y14.5M-2009",
    ],
)
def test_not_dimensions(text):
    with pytest.raises(NotADimension):
        parse_dim_text(text)


def test_basic_box_flag():
    assert parse_dim_text("[30.48]").is_basic


def test_thread_metadata():
    pd = parse_dim_text("M8x1.25")
    assert pd.thread == "M8x1.25"
    assert pd.flags


@pytest.mark.parametrize(
    "up,low,nominal",
    [
        ("70.25", "69.75", 70.0),
        ("54.98", "54.96", 54.97),
        ("32.68", "32.28", 32.48),
        ("5.99", "5.49", 5.74),
        ("69.75", "70.25", 70.0),
    ],
)
def test_limit_pairs_build_at_mid_band(up, low, nominal):
    pd = parse_limit_pair(up, low)
    assert pd.value == A(nominal)
    assert pd.lower < pd.upper


def test_min_max_flagged_for_review():
    assert parse_dim_text("4X R1.5 MIN").flags
    assert parse_dim_text("8X 0.25 X 45° MAX").flags


@pytest.mark.parametrize(
    "text, kind, value, mult",
    [
        ("5x 20° ±0.5°", DimKind.ANGLE, 20.0, 5),
        ("5x 20±0.5°", DimKind.ANGLE, 20.0, 5),
        ("R0,5 (4X)", DimKind.RADIUS, 0.5, 4),
        ("11X R0.48 R0.40 MIN", DimKind.RADIUS, 0.48, 11),
        ("54,98", DimKind.LINEAR, 54.98, 1),
    ],
)
def test_callout_styles_from_other_cad_systems(text, kind, value, mult):
    d = parse_dim_text(text)
    assert (d.kind, d.value, d.multiplier) == (kind, pytest.approx(value), mult)


def test_tolerance_table_row_is_not_a_dimension():
    with pytest.raises(NotADimension):
        parse_dim_text("2 PLACE")


def test_callouts_above_each_other_are_not_limits():
    with pytest.raises(NotADimension):
        parse_limit_pair("79", "R0.5")
