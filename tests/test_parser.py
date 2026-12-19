"""Pytest suite for /inspection/parser.py (Stage 1: pure-Python OCR/PDF text parser)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inspection.parser import (  # noqa: E402
    DimensionSpec,
    GDTFrame,
    GeneralToleranceLookup,
    check_dual_unit_match,
    get_general_tolerance,
    parse_dimension,
    parse_dual_token,
    parse_gdt_frame,
    parse_general_tolerance,
    parse_text,
)


# ---------------------------------------------------------------------------
# 1. Required explicit dimension test cases
# ---------------------------------------------------------------------------

def test_dim_2x_diameter_symmetric():
    d = parse_dimension("2x Ø17.5 ±0.2")
    assert d is not None
    assert d["qty"] == 2
    assert d["type"] == "diameter"
    assert d["nominal"] == 17.5
    assert d["tol_plus"] == 0.2
    assert d["tol_minus"] == 0.2
    assert d["min"] == 17.3
    assert d["max"] == 17.7
    assert d["unit"] == "mm"
    assert d["is_reference"] is False
    assert d["kind"] == "DIMENSION"


def test_dim_unilateral_plus_zero():
    d = parse_dimension("10.3 +0.2/0")
    assert d is not None
    assert d["qty"] == 1
    assert d["type"] == "linear"
    assert d["nominal"] == 10.3
    assert d["tol_plus"] == 0.2
    assert d["tol_minus"] == 0.0
    assert d["min"] == 10.3
    assert d["max"] == 10.5
    assert d["is_reference"] is False


def test_dim_unilateral_zero_minus():
    d = parse_dimension("10.3 +0/-0.5")
    assert d is not None
    assert d["nominal"] == 10.3
    assert d["tol_plus"] == 0.0
    assert d["tol_minus"] == 0.5
    assert d["min"] == 9.8
    assert d["max"] == 10.3


def test_dim_radius_max_only():
    d = parse_dimension("R8 MAX")
    assert d is not None
    assert d["type"] == "radius"
    assert d["nominal"] == 8.0
    assert d["tol_plus"] == 0.0
    assert d["tol_minus"] == 8.0
    assert d["min"] == 0.0
    assert d["max"] == 8.0
    assert d["is_reference"] is False


def test_dim_reference_brackets():
    d = parse_dimension("(42.15)")
    assert d is not None
    assert d["kind"] == "REFERENCE"
    assert d["is_reference"] is True
    assert d["nominal"] == 42.15
    assert d["min"] is None
    assert d["max"] is None


def test_dim_angle_with_tolerance():
    d = parse_dimension("26.57° ±0.20°")
    assert d is not None
    assert d["type"] == "angle"
    assert d["nominal"] == 26.57
    assert d["tol_plus"] == 0.2
    assert d["tol_minus"] == 0.2
    assert d["min"] == 26.37
    assert d["max"] == 26.77
    assert d["unit"] == "deg"


def test_dim_leading_zero_less_inches():
    d = parse_dimension(".250 ±.005")
    assert d is not None
    assert d["type"] == "linear"
    assert d["nominal"] == 0.25
    assert d["tol_plus"] == 0.005
    assert d["tol_minus"] == 0.005
    assert d["min"] == 0.245
    assert d["max"] == 0.255
    assert d["unit"] == "in"
    assert d["decimals"] == 3


def test_dim_stacked_space_separated():
    d = parse_dimension("68 +0.2 -0.5")
    assert d is not None
    assert d["type"] == "linear"
    assert d["nominal"] == 68.0
    assert d["tol_plus"] == 0.2
    assert d["tol_minus"] == 0.5
    assert d["min"] == 67.5
    assert d["max"] == 68.2


def test_dim_2x_3_symmetric():
    d = parse_dimension("2x 3 ±0.1")
    assert d is not None
    assert d["qty"] == 2
    assert d["type"] == "linear"
    assert d["nominal"] == 3.0
    assert d["tol_plus"] == 0.1
    assert d["tol_minus"] == 0.1
    assert d["min"] == 2.9
    assert d["max"] == 3.1


def test_dim_46_9_symmetric():
    d = parse_dimension("46.9 ±0.2")
    assert d is not None
    assert d["nominal"] == 46.9
    assert d["tol_plus"] == 0.2
    assert d["tol_minus"] == 0.2
    assert d["min"] == 46.7
    assert d["max"] == 47.1


def test_dim_diameter_24():
    d = parse_dimension("Ø24 ±0.2")
    assert d is not None
    assert d["type"] == "diameter"
    assert d["nominal"] == 24.0
    assert d["tol_plus"] == 0.2
    assert d["tol_minus"] == 0.2
    assert d["min"] == 23.8
    assert d["max"] == 24.2


# ---------------------------------------------------------------------------
# 2. Additional dimension types & tolerance forms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,expected_qty,expected_type,expected_nom,expected_min,expected_max",
    [
        ("4X Ø10 ±0.1", 4, "diameter", 10.0, 9.9, 10.1),
        ("2 x ⌀12.0 +0.1/0", 2, "diameter", 12.0, 12.0, 12.1),
        ("ø8.5 ±0.05", 1, "diameter", 8.5, 8.45, 8.55),
        ("∅20.0 +0/-0.1", 1, "diameter", 20.0, 19.9, 20.0),
        ("10.3/10.5", 1, "linear", 10.4, 10.3, 10.5),
        ("Ø24.8/25.0", 1, "diameter", 24.9, 24.8, 25.0),
        ("10.3 - 10.5", 1, "linear", 10.4, 10.3, 10.5),
        ("2x 45° / 0.5", 2, "chamfer", 0.5, None, None),
        ("0.5 x 45° ±0.1", 1, "chamfer", 0.5, 0.4, 0.6),
        ("2x C1.5", 2, "chamfer", 1.5, None, None),
        ("↓15 ±0.2", 1, "depth", 15.0, 14.8, 15.2),
        ("12.5 DEEP ±0.1", 1, "depth", 12.5, 12.4, 12.6),
        ("30 +0.3/+0.1", 1, "linear", 30.0, 30.1, 30.3),
        ("30 -0.1/-0.3", 1, "linear", 30.0, 29.7, 29.9),
        ("R5.5 MIN", 1, "radius", 5.5, 5.5, None),
        ("1.250 ±.005 in", 1, "linear", 1.25, 1.245, 1.255),
    ],
)
def test_additional_dimension_forms(
    raw: str,
    expected_qty: int,
    expected_type: str,
    expected_nom: float,
    expected_min: float | None,
    expected_max: float | None,
):
    d = parse_dimension(raw)
    assert d is not None
    assert d["qty"] == expected_qty
    assert d["type"] == expected_type
    assert d["nominal"] == expected_nom
    assert d["min"] == expected_min
    assert d["max"] == expected_max


def test_chamfer_angle_metadata():
    d = parse_dimension("2x 45° / 0.5")
    assert d is not None
    assert d["type"] == "chamfer"
    assert d["chamfer_angle"] == 45.0
    assert d["nominal"] == 0.5
    assert d["qty"] == 2
    assert d["unit"] == "mm"


def test_reference_diameter_not_inspected_even_with_general_tol():
    lookup = parse_general_tolerance("ISO 2768-f")
    d = parse_dimension("(Ø42.15)", general_tolerance=lookup)
    assert d is not None
    assert d["kind"] == "REFERENCE"
    assert d["is_reference"] is True
    assert d["type"] == "diameter"
    assert d["tol_plus"] is None
    assert d["min"] is None
    assert d["max"] is None


# ---------------------------------------------------------------------------
# 3. GD&T feature control frame tests
# ---------------------------------------------------------------------------

def test_gdt_perpendicularity_mmc_datum():
    g = parse_gdt_frame("⊥ Ø0.1 Ⓜ B")
    assert g is not None
    assert g["symbol"] == "⊥"
    assert g["characteristic"] == "perpendicularity"
    assert g["value"] == 0.1
    assert g["diameter_zone"] is True
    assert g["datums"] == ["B"]
    assert "MMC" in g["modifiers"]
    assert "Ø" in g["modifiers"]


def test_gdt_parallelism():
    g = parse_gdt_frame("// 0.2 B")
    assert g is not None
    assert g["symbol"] == "//"
    assert g["characteristic"] == "parallelism"
    assert g["value"] == 0.2
    assert g["diameter_zone"] is False
    assert g["datums"] == ["B"]
    assert g["modifiers"] == []


def test_gdt_flatness():
    g = parse_gdt_frame("▱ 0.1")
    assert g is not None
    assert g["symbol"] == "▱"
    assert g["characteristic"] == "flatness"
    assert g["value"] == 0.1
    assert g["datums"] == []
    assert g["modifiers"] == []


def test_gdt_position():
    g = parse_gdt_frame("⊕ Ø0.02 A")
    assert g is not None
    assert g["symbol"] == "⊕"
    assert g["characteristic"] == "position"
    assert g["value"] == 0.02
    assert g["diameter_zone"] is True
    assert g["datums"] == ["A"]
    assert g["modifiers"] == ["Ø"]


@pytest.mark.parametrize(
    "frame_text,exp_char,exp_val,exp_datums,exp_mods",
    [
        ("— 0.05", "straightness", 0.05, [], []),
        ("○ 0.02", "circularity", 0.02, [], []),
        ("⌭ 0.04", "cylindricity", 0.04, [], []),
        ("∠ 0.15 A", "angularity", 0.15, ["A"], []),
        ("◎ Ø0.05 A", "concentricity", 0.05, ["A"], ["Ø"]),
        ("⌯ 0.08 A", "symmetry", 0.08, ["A"], []),
        ("↗ 0.03 A-B", "circular_runout", 0.03, ["A-B"], []),
        ("⌰ 0.05 A B", "total_runout", 0.05, ["A", "B"], []),
        ("⌒ 0.2 A", "profile_of_line", 0.2, ["A"], []),
        ("⌓ 0.4 A B C", "profile_of_surface", 0.4, ["A", "B", "C"], []),
        ("⊕ Ø0.15 Ⓛ Ⓟ A B", "position", 0.15, ["A", "B"], ["Ø", "LMC", "P"]),
    ],
)
def test_gdt_all_14_symbols_and_modifiers(
    frame_text: str,
    exp_char: str,
    exp_val: float,
    exp_datums: list[str],
    exp_mods: list[str],
):
    g = parse_gdt_frame(frame_text)
    assert g is not None
    assert g["characteristic"] == exp_char
    assert g["value"] == exp_val
    assert g["datums"] == exp_datums
    for m in exp_mods:
        assert m in g["modifiers"]


# ---------------------------------------------------------------------------
# 4. General tolerance parsing & lookup tests
# ---------------------------------------------------------------------------

def test_general_tolerance_place_decimal_and_angle():
    txt = "0 PLACE ±1, 1 PLACE ±0.5, 2 PLACE ±0.25, ANGLE ±2°"
    lookup = parse_general_tolerance(txt)
    assert isinstance(lookup, GeneralToleranceLookup)
    assert lookup.get_general_tolerance(50, 0) == 1.0
    assert lookup.get_general_tolerance(46.9, 1) == 0.5
    assert lookup.get_general_tolerance(12.34, 2) == 0.25
    assert lookup.get_general_tolerance(30, 0, is_angle=True) == 2.0
    assert get_general_tolerance(46.9, 1, lookup) == 0.5


def test_general_tolerance_iso_2768_fein():
    lookup = parse_general_tolerance("ISO 2768-f / Toleranzklasse fein")
    assert lookup.iso_class == "f"
    assert lookup.get_general_tolerance(2.0, 0) == 0.05
    assert lookup.get_general_tolerance(5.0, 0) == 0.05
    assert lookup.get_general_tolerance(18.0, 1) == 0.1
    assert lookup.get_general_tolerance(60.0, 1) == 0.15
    assert lookup.get_general_tolerance(200.0, 0) == 0.2
    assert lookup.get_general_tolerance(600.0, 0) == 0.3
    assert lookup.get_general_tolerance(1500.0, 0) == 0.5
    assert lookup.get_general_tolerance(45.0, 0, is_angle=True) == 1.0


def test_general_tolerance_applied_when_missing():
    lookup = parse_general_tolerance("0 PLACE ±1, 1 PLACE ±0.5, 2 PLACE ±0.25, ANGLE ±2°")
    d = parse_dimension("46.9", general_tolerance=lookup)
    assert d is not None
    assert d["tol_plus"] == 0.5
    assert d["tol_minus"] == 0.5
    assert d["min"] == 46.4
    assert d["max"] == 47.4
    assert d["note"] == "tolerance assumed from general tolerance (Decimal Place General Tolerance)"
    assert d["needs_review"] is False
    assert d["confidence"] >= 0.90

    # Without an extracted general tolerance table/standard -> still needs_review=True with clear reason
    d_missing = parse_dimension("46.9", general_tolerance=None)
    assert d_missing is not None
    assert d_missing["tol_plus"] is None
    assert d_missing["needs_review"] is True
    assert "tolerance missing" in (d_missing["note"] or "")

    # An unverified/empty-standard lookup must still flag needs_review and penalize confidence
    unverified_lookup = GeneralToleranceLookup(standard="Unspecified", iso_class="m")
    d_unverified = parse_dimension("46.9", general_tolerance=unverified_lookup)
    assert d_unverified is not None
    assert d_unverified["needs_review"] is True
    assert d_unverified["confidence"] < 0.90

    # Clean general tolerance does not suppress review when an OCR heuristic was also needed
    iso_m = parse_general_tolerance("ISO 2768-mK")
    d_heur = parse_dimension("08", general_tolerance=iso_m)
    assert d_heur is not None
    assert d_heur["needs_review"] is True
    assert "tolerance assumed from general tolerance (ISO 2768-mK)" in (d_heur["note"] or "")


def test_parse_text_applies_general_tolerance_across_lines():
    raw_lines = [
        "ISO 2768-f / Toleranzklasse fein",
        "2x Ø17.5",
        "46.9 ±0.2",
        "(42.15)",
        "⊥ Ø0.1 Ⓜ B",
    ]
    out = parse_text(raw_lines)
    assert out["general_tolerance"]["iso_class"] == "f"
    assert len(out["dimensions"]) == 3
    assert len(out["gdt_frames"]) == 1

    assumed_dim = out["dimensions"][0]
    assert assumed_dim["nominal"] == 17.5
    assert assumed_dim["tol_plus"] == 0.1
    assert assumed_dim["min"] == 17.4
    assert assumed_dim["max"] == 17.6
    assert assumed_dim["note"] == "tolerance assumed from general tolerance (ISO 2768-f)"
    assert assumed_dim["needs_review"] is False

    explicit_dim = out["dimensions"][1]
    assert explicit_dim["nominal"] == 46.9
    assert explicit_dim["tol_plus"] == 0.2
    assert explicit_dim["note"] is None

    ref_dim = out["dimensions"][2]
    assert ref_dim["is_reference"] is True
    assert ref_dim["kind"] == "REFERENCE"
    assert ref_dim["min"] is None


# ---------------------------------------------------------------------------
# 5. At least 10 deliberately messy OCR strings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "messy_ocr,exp_type,exp_nom,exp_tp,exp_tm,exp_qty",
    [
        ("n17.5 +-0.2", "diameter", 17.5, 0.2, 0.2, 1),
        ("2 x n 24 t 0.2", "diameter", 24.0, 0.2, 0.2, 2),
        ("4 X ⌀ 12 , 5 +/- 0 , 15", "diameter", 12.5, 0.15, 0.15, 4),
        ("17 . 5 t0 . 2", "linear", 17.5, 0.2, 0.2, 1),
        (". 250 +/- . 005", "linear", 0.25, 0.005, 0.005, 1),
        ("68   + 0.2   - 0.5", "linear", 68.0, 0.2, 0.5, 1),
        ("10,3 +0,2 / 0", "linear", 10.3, 0.2, 0.0, 1),
        ("2x 45 ° / 0 , 5", "chamfer", 0.5, None, None, 2),
        ("r 8  max", "radius", 8.0, 0.0, 8.0, 1),
        ("( 42 , 15 )", "linear", 42.15, None, None, 1),
        ("26 , 57 ° t 0 , 20 °", "angle", 26.57, 0.2, 0.2, 1),
        ("@18.0 +- 0.1", "diameter", 18.0, 0.1, 0.1, 1),
        ("p72.40", "diameter", 72.4, None, None, 1),
        ("↓ 12 , 5 t 0.2", "depth", 12.5, 0.2, 0.2, 1),
    ],
)
def test_messy_ocr_dimensions(
    messy_ocr: str,
    exp_type: str,
    exp_nom: float,
    exp_tp: float | None,
    exp_tm: float | None,
    exp_qty: int,
):
    d = parse_dimension(messy_ocr)
    assert d is not None
    assert d["type"] == exp_type
    assert d["nominal"] == exp_nom
    assert d["tol_plus"] == exp_tp
    assert d["tol_minus"] == exp_tm
    assert d["qty"] == exp_qty


@pytest.mark.parametrize(
    "messy_gdt,exp_char,exp_val,exp_datums,exp_mods",
    [
        ("| ⊕ | Ø 0.05 (M) | A | B |", "position", 0.05, ["A", "B"], ["Ø", "MMC"]),
        ("⟂ @0,10 M B C", "perpendicularity", 0.1, ["B", "C"], ["Ø", "MMC"]),
        ("// 0 , 20 B", "parallelism", 0.2, ["B"], []),
        ("[_] 0.08", "flatness", 0.08, [], []),
    ],
)
def test_messy_ocr_gdt_frames(
    messy_gdt: str,
    exp_char: str,
    exp_val: float,
    exp_datums: list[str],
    exp_mods: list[str],
):
    g = parse_gdt_frame(messy_gdt)
    assert g is not None
    assert g["characteristic"] == exp_char
    assert g["value"] == exp_val
    assert g["datums"] == exp_datums
    for m in exp_mods:
        assert m in g["modifiers"]


def test_dataclass_structures_exposed():
    assert isinstance(DimensionSpec(1, "linear", 10.0, 0.1, 0.1, 9.9, 10.1, "mm", False, "10 ±0.1", 0.96, False).to_dict(), dict)
    assert isinstance(GDTFrame("▱", "flatness", 0.1).to_dict(), dict)


# ---------------------------------------------------------------------------
# 6. Step 2 diagnostic OCR regression cases & heuristic review guardrails
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,exp_type,exp_nom,exp_qty,exp_depth",
    [
        ("6 8 . 1", "linear", 68.1, 1, None),
        ("3 4 . 4", "linear", 34.4, 1, None),
        ("6 4±0 . 1", "linear", 64.0, 1, None),
        ("76 . 95 MIN", "linear", 76.95, 1, None),
        ("08 4X THRU", "diameter", 8.0, 4, None),
        ("THICKNESS 10", "linear", 10.0, 1, None),
        ("4X01.0001.500", "diameter", 1.0, 4, 1.5),
        ("4X 01.000  1.500", "diameter", 1.0, 4, 1.5),
        ("01.00010.000", "diameter", 1.0, 1, 10.0),
        ("01.250.250", "diameter", 1.25, 1, 0.25),
        ("02.000V2.000", "diameter", 2.0, 1, 2.0),
        ("020", "diameter", 20.0, 1, None),
        ("030", "diameter", 30.0, 1, None),
        ("45° typ-", "angle", 45.0, 1, None),
        ("5.000-", "linear", 5.0, 1, None),
    ],
)
def test_diagnostic_failing_ocr_strings_parsed_with_guardrails(
    raw: str,
    exp_type: str,
    exp_nom: float,
    exp_qty: int,
    exp_depth: float | None,
):
    d = parse_dimension(raw)
    assert d is not None, f"Expected parse_dimension({raw!r}) to succeed"
    assert d["type"] == exp_type
    assert d["nominal"] == exp_nom
    assert d["qty"] == exp_qty
    assert d["depth"] == exp_depth
    # Every heuristic guess / untoleranced diagnostic string must flag needs_review;
    # heuristic guesses & split OCR numbers must also lower confidence below 0.90.
    assert d["needs_review"] is True
    heuristic_raws = {
        "6 8 . 1",
        "3 4 . 4",
        "6 4±0 . 1",
        "76 . 95 MIN",
        "08 4X THRU",
        "4X01.0001.500",
        "4X 01.000  1.500",
        "01.00010.000",
        "01.250.250",
        "02.000V2.000",
        "020",
        "030",
    }
    if raw in heuristic_raws:
        assert d["confidence"] < 0.90
    if raw in ("08 4X THRU", "4X01.0001.500", "01.00010.000", "01.250.250", "02.000V2.000", "020", "030"):
        assert "heuristically" in (d["note"] or "").lower()
    if raw == "08 4X THRU":
        assert d["thru"] is True
    if raw == "THICKNESS 10":
        assert d["is_thickness"] is True
    if raw == "01.250.250":
        assert d["unit"] == "in"
    if raw == "6 4±0 . 1":
        assert d["tol_plus"] == 0.1 and d["tol_minus"] == 0.1
        assert d["min"] == 63.9 and d["max"] == 64.1


@pytest.mark.parametrize(
    "part_no",
    [
        "5710157-01000",
        "5710157-02000",
        "9611104-01000",
        "6313603-01000",
        "12345-001",
    ],
)
def test_dash_part_numbers_rejected(part_no: str):
    assert parse_dimension(part_no) is None


def test_general_tolerance_x_placeholder_and_ocr_dropped_dot():
    l1 = parse_general_tolerance("X.X = ±.030, X.XX = ±0.010, X.XXX = ±0.005, ANGLES = ±1°")
    assert l1.place_tolerances == {1: 0.03, 2: 0.01, 3: 0.005}
    assert l1.angular_tolerance == 1.0

    l2 = parse_general_tolerance("TOLERANCES: XX=±.030 XXX=±0.010 XXXX=±0.005 ANGLES=±1")
    assert l2.place_tolerances == {1: 0.03, 2: 0.01, 3: 0.005}
    assert l2.angular_tolerance == 1.0


def test_dual_dimensioning_parsing_and_crosscheck():
    # Inline clean bracket dual matching conversion
    d1 = parse_dimension("2X R1 +1.0/-0.5 [.039 +.039/-.019]")
    assert d1 is not None
    assert d1["qty"] == 2
    assert d1["type"] == "radius"
    assert d1["nominal"] == 1.0
    assert d1["unit"] == "mm"
    assert d1["alt_value"] == pytest.approx(0.039)
    assert d1["alt_unit"] == "in"
    assert d1["needs_review"] is False

    d2 = parse_dimension("30.4 [1.20]", general_tolerance=parse_general_tolerance("ISO 2768-mK"))
    assert d2 is not None
    assert d2["nominal"] == pytest.approx(30.4)
    assert d2["unit"] == "mm"
    assert d2["alt_value"] == pytest.approx(1.20)
    assert d2["alt_unit"] == "in"
    assert d2["needs_review"] is False

    # Dual mismatch triggers needs_review with reason "dual-unit mismatch"
    bad_inline = parse_dimension("201 [1.39]", general_tolerance=parse_general_tolerance("ISO 2768-mK"))
    assert bad_inline is not None
    assert bad_inline["alt_value"] == pytest.approx(1.39)
    assert bad_inline["alt_unit"] == "in"
    assert bad_inline["needs_review"] is True
    assert "dual-unit mismatch" in (bad_inline["note"] or "").lower()

    # OCR damaged inline bracket ('[' dropped, ']' kept) + mismatch
    bad_dmg = parse_dimension("30.4 20]")
    assert bad_dmg is not None
    assert bad_dmg["nominal"] == pytest.approx(30.4)
    assert bad_dmg["alt_value"] == pytest.approx(20.0)
    assert bad_dmg["alt_unit"] == "in"
    assert bad_dmg["needs_review"] is True
    assert "dual-unit mismatch" in (bad_dmg["note"] or "").lower()

    # Standalone dual tokens (including OCR-damaged brackets)
    dt1 = parse_dual_token("[.039 +.039/-.019]", primary_unit="mm", require_bracket=True)
    assert dt1 is not None and dt1["alt_value"] == pytest.approx(0.039) and dt1["alt_unit"] == "in"
    dt2 = parse_dual_token("[1.20]", primary_unit="mm", require_bracket=True)
    assert dt2 is not None and dt2["alt_value"] == pytest.approx(1.20) and dt2["alt_unit"] == "in"
    dt3 = parse_dual_token("20]", primary_unit="mm", require_bracket=True)
    assert dt3 is not None and dt3["alt_value"] == pytest.approx(20.0) and dt3["bracket_damaged"] is True
    dt4 = parse_dual_token(". 039+.039", primary_unit="mm", require_bracket=False)
    assert dt4 is not None and dt4["alt_value"] == pytest.approx(0.039) and dt4["alt_unit"] == "in"

    ok, _ = check_dual_unit_match(30.4, "mm", 1, 1.20, "in", 2)
    assert ok is True
    ok_bad, msg_bad = check_dual_unit_match(30.4, "mm", 1, 20.0, "in", 0)
    assert ok_bad is False and msg_bad is not None and "dual-unit mismatch" in msg_bad


@pytest.mark.parametrize("raw_gdt", ["00,2 [.008] A", "00,2 [.008]A", "| 0.2 | A |", "0.15 A"])
def test_gdt_missed_symbol_treated_as_gdt_candidate(raw_gdt: str):
    # Must never be parsed as linear_dim
    assert parse_dimension(raw_gdt) is None

    g = parse_gdt_frame(raw_gdt)
    assert g is not None
    assert g["kind"] == "GDT"
    assert g["datums"] == ["A"]
    assert g["needs_review"] is True
    assert "gd&t symbol not recognised" in (g["note"] or "").lower()
    if "00,2" in raw_gdt:
        assert g["value"] == pytest.approx(0.2)
        assert g["alt_value"] == pytest.approx(0.008)
        assert g["alt_unit"] == "in"


def test_trailing_no_quantity_and_embedded_paragraph_callouts():
    from inspection.detect import _extract_paragraph_callout_specs

    d1 = parse_dimension("54±0.2 - 1 NO")
    assert d1 is not None
    assert d1["nominal"] == pytest.approx(54.0)
    assert d1["tol_plus"] == pytest.approx(0.2)
    assert d1["tol_minus"] == pytest.approx(0.2)
    assert d1["qty"] == 1

    d2 = parse_dimension("54±0.2-2N0's")
    assert d2 is not None
    assert d2["tol_plus"] == pytest.approx(0.2)
    assert d2["qty"] == 2

    specs1 = _extract_paragraph_callout_specs('TO SU1T BSW 3/8"X5/8" ON PCD 54±0.2 - 1 NO')
    assert any(s[0] == "diameter_dim" and s[2].get("kind") == "THREAD" and s[2]["nominal"] == pytest.approx(0.375) for s in specs1)
    assert any("PCD" in s[1] and s[2]["nominal"] == pytest.approx(54.0) and s[2]["tol_plus"] == pytest.approx(0.2) for s in specs1)

    specs2 = _extract_paragraph_callout_specs("DRILL  9. 5±0.1 X 18 DEEP - 2NO' s")
    assert len(specs2) == 1
    assert specs2[0][2]["nominal"] == pytest.approx(9.5)
    assert specs2[0][2]["tol_plus"] == pytest.approx(0.1)
    assert specs2[0][2]["depth"] == pytest.approx(18.0)
    assert specs2[0][2]["qty"] == 2

    specs3 = _extract_paragraph_callout_specs("OVER 2.5±0.01 GAUGE BALL")
    assert len(specs3) == 1
    assert specs3[0][0] == "diameter_dim"
    assert specs3[0][2]["nominal"] == pytest.approx(2.5)
    assert specs3[0][2]["tol_plus"] == pytest.approx(0.01)

    g1 = parse_gdt_frame("0. 3A[8]")
    assert g1 is not None
    assert g1["datums"] == ["A", "B"]
    assert g1.get("alt_value") is None

    g2 = parse_gdt_frame("0.3 AB]")
    assert g2 is not None
    assert g2["datums"] == ["A", "B"]

    d_fit = parse_dimension("28 +0.021/0 H7")
    assert d_fit is not None
    assert d_fit["nominal"] == pytest.approx(28.0)
    assert d_fit["tol_plus"] == pytest.approx(0.021)
    assert d_fit["tol_minus"] == pytest.approx(0.0)


def test_international_and_proe_engineering_patterns():
    # Pro/E '#' (+/-) and '$' (deg) normalization + '@N PLACES' must not become ØN
    d_ang = parse_dimension("40$#1$")
    assert d_ang is not None
    assert d_ang["type"] == "angle"
    assert d_ang["nominal"] == pytest.approx(40.0)
    assert d_ang["tol_plus"] == pytest.approx(1.0)

    assert parse_dimension("@6 PLACES") is None
    d_places = parse_dimension("R0.5 @6 PLACES")
    assert d_places is not None
    assert d_places["type"] == "radius"
    assert d_places["nominal"] == pytest.approx(0.5)
    assert d_places["qty"] == 6

    # International / prose chamfers & OCR degree fixes
    d_fr_ch = parse_dimension("10 à 45°")
    assert d_fr_ch is not None
    assert d_fr_ch["type"] == "chamfer"
    assert d_fr_ch["nominal"] == pytest.approx(10.0)

    d_prose_ch = parse_dimension("Chamfer 5 at 45 deg.")
    assert d_prose_ch is not None
    assert d_prose_ch["type"] == "chamfer"
    assert d_prose_ch["nominal"] == pytest.approx(5.0)

    d_ocr_ch = parse_dimension("5x450")
    assert d_ocr_ch is not None
    assert d_ocr_ch["type"] == "chamfer"
    assert d_ocr_ch["nominal"] == pytest.approx(5.0)

    d_prime_ang = parse_dimension("8X 45'")
    assert d_prime_ang is not None
    assert d_prime_ang["type"] == "angle"
    assert d_prime_ang["qty"] == 8
    assert d_prime_ang["nominal"] == pytest.approx(45.0)

    # Prose holes / PCD / compound / OCR diameter symbols
    d_pcd = parse_dimension("4 holes equally spaced on Ø40")
    assert d_pcd is not None
    assert d_pcd["type"] == "diameter"
    assert d_pcd["qty"] == 4
    assert d_pcd["nominal"] == pytest.approx(40.0)

    d_thr = parse_dimension("3 holes M8 depth 25")
    assert d_thr is not None
    assert d_thr["qty"] == 3
    assert d_thr["nominal"] == pytest.approx(8.0)

    for raw_dia, expected in [("@ 70", 70.0), ("D86", 86.0), ("①4", 4.0), ("Ø50 Hole", 50.0), ("12Hole-Ø20", 20.0)]:
        d = parse_dimension(raw_dia)
        assert d is not None, raw_dia
        assert d["type"] == "diameter", raw_dia
        assert d["nominal"] == pytest.approx(expected), raw_dia

    d_r_trail = parse_dimension("R1,50X10")
    assert d_r_trail is not None
    assert d_r_trail["type"] == "radius"
    assert d_r_trail["qty"] == 10
    assert d_r_trail["nominal"] == pytest.approx(1.5)

    # Non-dimension noise must be rejected cleanly
    assert parse_dimension("12345 mm^3") is None
    assert parse_dimension("1 de 1") is None
    assert parse_dimension("3x40(40) 111") is None

    # GD&T MMC normalization & bogus zero-tolerance rejection
    g_mmc = parse_gdt_frame("⌖ 0 0.1 M B M")
    assert g_mmc is not None
    assert g_mmc["value"] == pytest.approx(0.1)
    assert g_mmc["diameter_zone"] is True
    assert g_mmc["material_condition"] == "MMC"
    assert g_mmc["datums"] == ["B"]

    assert parse_gdt_frame("// 00") is None
    assert parse_gdt_frame("5.1B") is None


def test_merge_asme_stacked_limit_dimensions():
    from inspection.ingest import merge_nearby_tokens

    # High-over-low ASME limit stack ("44.60" directly above "44.45") merges to range
    toks = [
        {"text": "44.60", "bbox": [100, 100, 60, 22], "conf": 0.99},
        {"text": "44.45", "bbox": [100, 126, 60, 22], "conf": 0.99},
    ]
    merged = merge_nearby_tokens(toks)
    texts = [m["text"] for m in merged]
    assert any("44.45-44.60" in t for t in texts), texts

    # Ordinate column (3+ vertically stacked decreasing/increasing values) must NOT merge
    ord_toks = [
        {"text": "6.10", "bbox": [200, 100, 55, 20], "conf": 0.99},
        {"text": "5.75", "bbox": [200, 124, 55, 20], "conf": 0.99},
        {"text": "5.40", "bbox": [200, 148, 55, 20], "conf": 0.99},
    ]
    merged_ord = merge_nearby_tokens(ord_toks)
    assert len(merged_ord) == 3




