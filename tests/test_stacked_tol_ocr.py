"""Tests for stacked-tolerance OCR recovery and parser safety guards."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from inspection.parser import parse_dimension, parse_general_tolerance
from inspection.stacked_tol_ocr import (
    looks_like_stacked_tol_artifact,
    read_stacked_tolerance_crop,
)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("3.5.8.1", True),
        ("3.5.8. 1", True),
        ("(3.5.8.1 )", True),
        ("22:0:9", True),
        ("3x68:89", True),
        ("( 22:8:1g )", True),
        ("1:2", False),
        ("3:1", False),
        ("SCALE 3:1", False),
        ("3.5 +0/-0.1", False),
        ("Ø22 -0.09/-0.15", False),
        ("46.9 ±0.2", False),
    ],
)
def test_looks_like_stacked_tol_artifact(text: str, expected: bool) -> None:
    assert looks_like_stacked_tol_artifact(text) is expected


def test_parser_skips_general_tolerance_when_explicit_tol_suffix_unparsed() -> None:
    gt = parse_general_tolerance("1 PLACE ±0.5 ; 2 PLACE ±0.25 ; ANGLE ±2°")
    gt.place_tolerances[0] = 2.0

    for raw in ("3.5.8.1", "22:0:9", "3x68:89"):
        parsed = parse_dimension(raw, default_unit="mm", general_tolerance=gt)
        assert parsed is not None
        assert parsed["tol_plus"] is None
        assert parsed["tol_minus"] is None
        assert parsed["min"] is None
        assert parsed["max"] is None
        assert parsed["needs_review"] is True


def test_parser_still_applies_general_tolerance_to_clean_nominal() -> None:
    gt = parse_general_tolerance("1 PLACE ±0.5 ; 2 PLACE ±0.25 ; ANGLE ±2°")
    gt.place_tolerances[0] = 2.0

    parsed = parse_dimension("3.75", default_unit="mm", general_tolerance=gt)
    assert parsed is not None
    assert parsed["min"] == pytest.approx(3.5)
    assert parsed["max"] == pytest.approx(4.0)


def test_stacked_tol_ocr_real_retainer_crops() -> None:
    sheet_path = Path("data/outputs/c454456a53db/inspection/sheet_gray.png")
    if not sheet_path.is_file():
        pytest.skip("Sample rendered sheet not available locally")

    img = cv2.imread(str(sheet_path), cv2.IMREAD_GRAYSCALE)
    assert img is not None

    cases = [
        ([816, 865, 62, 31], "3.5.8. 1", "linear", 1, 3.5, 3.4, 3.5, False),
        ([278, 1346, 73, 22], "(3.5.8.1 )", "linear", 1, 3.5, 3.4, 3.5, True),
        ([836, 605, 26, 79], "22:0:9", "diameter", 1, 22.0, 21.85, 21.91, False),
        ([1595, 486, 27, 67], "3x68:89", "linear", 3, 6.0, 6.05, 6.2, False),
        ([144, 1097, 34, 105], "( 22:8:1g )", "diameter", 1, 22.0, 21.85, 21.91, True),
        ([1133, 539, 27, 79], "8.1±0.2", "diameter", 1, 8.1, 8.1, 8.3, False),
    ]
    for bbox, raw, exp_type, exp_qty, exp_nom, exp_min, exp_max, exp_ref in cases:
        res = read_stacked_tolerance_crop(img, bbox, raw_text=raw, default_unit="mm")
        assert res is not None, f"Failed to recover {raw} at {bbox}"
        p = res["parsed"]
        assert p["type"] == exp_type, f"{raw}: {res['text']}"
        assert p["qty"] == exp_qty, f"{raw}: {res['text']}"
        assert p["nominal"] == pytest.approx(exp_nom), f"{raw}: {res['text']}"
        assert p["min"] == pytest.approx(exp_min), f"{raw}: {res['text']}"
        assert p["max"] == pytest.approx(exp_max), f"{raw}: {res['text']}"
        assert p["is_reference"] is exp_ref, f"{raw}: {res['text']}"

    # True single-row ± callouts must NOT be misclassified as stacked tolerances
    for bbox, raw in (
        ([1167, 629, 29, 78], "21±0.2"),
        ([727, 601, 21, 82], "39.5±0.2"),
        ([296, 574, 21, 51], "5±0.025"),
        ([1078, 389, 41, 23], "8±0.1"),
    ):
        assert read_stacked_tolerance_crop(img, bbox, raw_text=raw, default_unit="mm") is None
