"""Pytest suite for Stage 3: detect.py, associate.py, validate.py, and debug overlay."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from inspection.associate import associate_characteristics
from inspection.detect import (
    DETECTION_CLASSES,
    compute_completeness_summary,
    detect_items,
    normalize_yolo_class,
    run_yolo_detection,
)
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.parser import parse_dimension, parse_gdt_frame
from inspection.validate import render_debug_overlay, validate_items


def _make_blank_sheet(w: int = 1200, h: int = 850) -> np.ndarray:
    img = np.full((h, w), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (w - 20, h - 20), 0, 2)
    return img


def test_taxonomy_mapping_and_offline_fallback() -> None:
    assert len(DETECTION_CLASSES) == 10
    assert normalize_yolo_class("dim") == "linear_dim"
    assert normalize_yolo_class("FCF") == "gdt_frame"
    assert normalize_yolo_class("Datum Tag") == "datum_label"
    assert normalize_yolo_class("bubble") == "balloon"
    assert normalize_yolo_class("Surface Roughness") == "surface_finish"

    img = _make_blank_sheet(800, 600)
    raw, status = run_yolo_detection(img)
    # In environments without local .pt weights or ultralytics, fallback works honestly without error
    if not status["weights_found"]:
        assert raw == []
        assert status["used_fallback_rules"] is True


def test_injected_yolo_model_integration_with_rule_enrichment() -> None:
    img = _make_blank_sheet(900, 700)

    class _MockBox:
        def __init__(self, cls_id: int, conf: float, xyxy: list[float]) -> None:
            self.cls = [cls_id]
            self.conf = [conf]
            self.xyxy = [xyxy]

    class _MockResult:
        names = {0: "diameter", 1: "gdt", 2: "bubble", 3: "datum"}
        boxes = [
            _MockBox(0, 0.91, [100, 120, 260, 160]),
            _MockBox(1, 0.87, [100, 220, 290, 265]),
            _MockBox(2, 0.94, [310, 115, 355, 160]),
            _MockBox(3, 0.88, [400, 300, 440, 340]),
        ]

    class _MockYolo:
        def predict(self, *args, **kwargs):  # noqa: ANN002, ANN003
            return [_MockResult()]

    tokens = [
        {"text": "Ø17.5 ±0.2", "bbox": [110, 128, 130, 24], "confidence": 0.95, "source": "pymupdf"},
        {"text": "⊥ Ø0.1 Ⓜ B", "bbox": [110, 228, 160, 24], "confidence": 0.92, "source": "pymupdf"},
        {"text": "3", "bbox": [324, 128, 16, 20], "confidence": 0.97, "source": "pymupdf"},
        {"text": "A", "bbox": [412, 310, 16, 20], "confidence": 0.93, "source": "pymupdf"},
    ]

    det = detect_items(img, tokens, callouts=tokens, layout={}, yolo_model=_MockYolo())
    assert det["yolo_status"]["backend"] == "injected_yolo"
    assert det["yolo_status"]["mapped_count"] == 4

    by_cls = {it["cls"]: it for it in det["items"]}
    assert by_cls["diameter_dim"]["source"] == "yolo+rule"
    assert by_cls["diameter_dim"]["parsed"]["nominal"] == pytest.approx(17.5)
    assert by_cls["gdt_frame"]["parsed"]["datums"] == ["B"]
    assert by_cls["balloon"]["balloon_number"] == 3
    assert by_cls["datum_label"]["parsed"]["datum"] == "A"


def test_rule_based_detects_all_classes_and_ignores_isometric_and_title_block() -> None:
    img = _make_blank_sheet(1200, 900)
    # Draw an existing balloon circle around "5" and a square box around datum "A"
    cv2.circle(img, (150, 160), 22, 0, 2)
    cv2.rectangle(img, (480, 260), (520, 300), 0, 2)

    layout = {
        "title_block": {
            "bbox": [750, 720, 430, 160],
            "metadata": {"units": "mm", "general_tolerance_text": "ISO 2768-mK"},
        },
        "revision_table": {"bbox": [850, 20, 330, 100]},
        "notes_area": {
            "bbox": [40, 740, 500, 130],
            "numbered_notes": [
                {"number": 1, "text": "BREAK SHARP EDGES 0.5 MAX", "bbox": [50, 760, 320, 22]},
            ],
        },
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [60, 80, 620, 520], "ignore_for_inspection": False},
            {"id": 2, "view_type": "isometric", "label": "Isometric View", "bbox": [760, 150, 380, 360], "ignore_for_inspection": True},
        ],
    }

    tokens = [
        {"text": "5", "bbox": [143, 150, 14, 20], "confidence": 0.96, "source": "pymupdf"},
        {"text": "2x", "bbox": [210, 148, 28, 22], "confidence": 0.94, "source": "pymupdf"},
        {"text": "Ø17.5 ±0.2", "bbox": [244, 148, 110, 22], "confidence": 0.95, "source": "pymupdf"},
        {"text": "46.9 ±0.2", "bbox": [120, 230, 95, 22], "confidence": 0.95, "source": "pymupdf"},
        {"text": "R8 MAX", "bbox": [260, 230, 78, 22], "confidence": 0.94, "source": "pymupdf"},
        {"text": "26.57° ±0.20°", "bbox": [120, 310, 125, 22], "confidence": 0.93, "source": "pymupdf"},
        {"text": "2x 45° / 0.5", "bbox": [290, 310, 120, 22], "confidence": 0.92, "source": "pymupdf"},
        # Split horizontal GD&T tokens
        {"text": "⊥", "bbox": [120, 390, 20, 22], "confidence": 0.91, "source": "ocr"},
        {"text": "Ø0.1", "bbox": [148, 390, 42, 22], "confidence": 0.91, "source": "ocr"},
        {"text": "Ⓜ", "bbox": [196, 390, 20, 22], "confidence": 0.91, "source": "ocr"},
        {"text": "B", "bbox": [224, 390, 18, 22], "confidence": 0.91, "source": "ocr"},
        # Datum box A and hyphenated -B-
        {"text": "A", "bbox": [492, 270, 16, 20], "confidence": 0.94, "source": "pymupdf"},
        {"text": "-B-", "bbox": [540, 270, 36, 20], "confidence": 0.93, "source": "pymupdf"},
        # Surface finish
        {"text": "Ra 1.6", "bbox": [120, 460, 68, 22], "confidence": 0.92, "source": "pymupdf"},
        # Item inside ignored isometric view (must NOT appear in active items)
        {"text": "99.9 ±0.5", "bbox": [850, 260, 95, 22], "confidence": 0.95, "source": "pymupdf"},
        # Title block metadata dimension noise (must be ignored)
        {"text": "1:2", "bbox": [820, 780, 40, 22], "confidence": 0.95, "source": "pymupdf"},
        {"text": "05/07/15", "bbox": [900, 780, 75, 22], "confidence": 0.95, "source": "pymupdf"},
    ]

    det = detect_items(img, tokens, callouts=tokens, layout=layout)
    counts = det["counts_by_class"]
    for cls_name in DETECTION_CLASSES:
        assert counts[cls_name] >= 1, f"Missing detected class: {cls_name}"

    texts = [it["text"] for it in det["items"]]
    assert not any("99.9" in t for t in texts)
    assert any("99.9" in it["text"] for it in det["ignored_items"])
    diam = next(it for it in det["items"] if it["cls"] == "diameter_dim")
    assert diam["parsed"]["qty"] == 2
    assert diam["parsed"]["nominal"] == pytest.approx(17.5)


def test_leader_line_association_beats_proximity_and_datum_stem_links() -> None:
    """Balloon #7 sits slightly closer to Dim Y horizontally, but its bent leader connects to Dim X."""
    img = _make_blank_sheet(1000, 700)

    # Part rectangle geometry in center
    cv2.rectangle(img, (320, 220), (660, 440), 0, 2)
    cv2.circle(img, (490, 330), 45, 0, 2)

    # Dim X bbox=[380, 120, 120, 28], Dim Y bbox=[120, 290, 120, 28]
    # Balloon #7 centered at (240, 165) -> closer to Dim Y? Distance to Y=(290-185)=105, Distance to X=(380-260)=120.
    # Draw explicit bent leader from balloon #7 (260, 165) -> (330, 134) -> (380, 134) into Dim X!
    cv2.circle(img, (240, 165), 20, 0, 2)
    cv2.line(img, (260, 160), (330, 134), 0, 2)
    cv2.line(img, (330, 134), (382, 134), 0, 2)

    # Balloon #12 at (80, 480) with NO leader line -> tests nearest_neighbor fallback to Dim Y
    cv2.circle(img, (80, 480), 20, 0, 2)

    # Datum [A] at (472, 485, 36, 36) with vertical stem to bottom edge y=440
    cv2.rectangle(img, (472, 485), (508, 521), 0, 2)
    cv2.line(img, (490, 485), (490, 440), 0, 2)

    detected = [
        {
            "id": "b7",
            "cls": "balloon",
            "bbox": [220, 145, 40, 40],
            "text": "7",
            "confidence": 0.96,
            "parsed": {"balloon_number": 7},
            "balloon_number": 7,
            "balloon_source": "existing",
            "view_id": 1,
        },
        {
            "id": "b12",
            "cls": "balloon",
            "bbox": [60, 460, 40, 40],
            "text": "12",
            "confidence": 0.96,
            "parsed": {"balloon_number": 12},
            "balloon_number": 12,
            "balloon_source": "existing",
            "view_id": 1,
        },
        {
            "id": "dim_x",
            "cls": "linear_dim",
            "bbox": [385, 120, 120, 28],
            "text": "68 +0.2 -0.5",
            "confidence": 0.94,
            "parsed": parse_dimension("68 +0.2 -0.5"),
            "view_id": 1,
        },
        {
            "id": "dim_y",
            "cls": "diameter_dim",
            "bbox": [120, 285, 125, 28],
            "text": "Ø24 ±0.2",
            "confidence": 0.94,
            "parsed": parse_dimension("Ø24 ±0.2"),
            "view_id": 1,
        },
        {
            "id": "dat_a",
            "cls": "datum_label",
            "bbox": [472, 485, 36, 36],
            "text": "A",
            "confidence": 0.95,
            "parsed": {"datum": "A"},
            "view_id": 1,
        },
        {
            "id": "gdt_1",
            "cls": "gdt_frame",
            "bbox": [560, 480, 160, 32],
            "text": "⊥ Ø0.1 Ⓜ A",
            "confidence": 0.93,
            "parsed": parse_gdt_frame("⊥ Ø0.1 Ⓜ A"),
            "view_id": 1,
        },
    ]

    assoc = associate_characteristics(img, detected, layout={"views": [{"id": 1, "label": "Front View", "bbox": [50, 50, 850, 580]}]})
    assert assoc["has_existing_balloons"] is True

    by_id = {it["id"]: it for it in assoc["all_items"]}
    # Leader tracing or row alignment must beat naive proximity: b7 links to dim_x, NOT dim_y.
    assert by_id["dim_x"]["balloon_number"] == 7
    assert by_id["dim_x"]["balloon_source"] == "existing"
    assert by_id["dim_x"]["association_method"] in ("leader_line", "row_alignment")

    # b12 had no leader -> falls back to nearest neighbor dim_y
    assert by_id["dim_y"]["balloon_number"] == 12
    assert by_id["dim_y"]["association_method"] in ("nearest", "nearest_neighbor")

    # Datum [A] links to horizontal part edge via stem and cross-links to gdt_1
    assert by_id["dat_a"]["linked_feature"]["feature_type"] in ("edge", "surface_point")
    assert by_id["dat_a"]["linked_feature"]["method"] == "datum_stem"
    assert "gdt_1" in by_id["dat_a"]["parsed"]["linked_gdt_ids"]


def test_auto_numbering_order_and_duplicate_values_across_views() -> None:
    img = _make_blank_sheet(1000, 700)
    layout = {
        "views": [
            {"id": 1, "label": "Front View", "bbox": [40, 40, 440, 600], "ignore_for_inspection": False},
            {"id": 2, "label": "Side View", "bbox": [520, 40, 440, 600], "ignore_for_inspection": False},
        ]
    }
    # Same value Ø10 ±0.1 appears in BOTH Front View and Side View; reference dim (42.15) is excluded
    detected = [
        {"id": "v2_dim", "cls": "diameter_dim", "bbox": [600, 100, 110, 24], "text": "Ø10 ±0.1", "confidence": 0.9, "view_id": 2, "view_label": "Side View", "parsed": parse_dimension("Ø10 ±0.1")},
        {"id": "v1_right", "cls": "linear_dim", "bbox": [300, 103, 100, 24], "text": "46.9 ±0.2", "confidence": 0.9, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("46.9 ±0.2")},
        {"id": "v1_left", "cls": "diameter_dim", "bbox": [100, 100, 110, 24], "text": "Ø10 ±0.1", "confidence": 0.9, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("Ø10 ±0.1")},
        {"id": "v1_bottom", "cls": "linear_dim", "bbox": [120, 280, 100, 24], "text": "2x 3 ±0.1", "confidence": 0.9, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("2x 3 ±0.1")},
        {"id": "v1_ref", "cls": "linear_dim", "bbox": [220, 400, 80, 24], "text": "(42.15)", "confidence": 0.9, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("(42.15)")},
    ]

    assoc = associate_characteristics(img, detected, layout=layout)
    assert assoc["has_existing_balloons"] is False
    chars = assoc["characteristics"]
    # Both views kept separately -> 4 inspectable characteristics, 1 reference item
    assert len(chars) == 4
    assert len(assoc["reference_items"]) == 1
    assert assoc["reference_items"][0]["balloon_number"] is None

    # Order: View 1 top row (left before right, even with 3px y-jitter), View 1 bottom row, View 2
    assert [c["id"] for c in chars] == ["v1_left", "v1_right", "v1_bottom", "v2_dim"]
    assert [c["balloon_number"] for c in chars] == [1, 2, 3, 4]
    assert all(c["balloon_source"] == "auto" for c in chars)


def test_preserve_software_added_balloons() -> None:
    img = _make_blank_sheet(600, 400)
    detected = [
        {"id": "c1", "cls": "linear_dim", "bbox": [100, 100, 90, 24], "text": "10 ±0.1", "confidence": 0.9, "balloon_number": 10, "parsed": parse_dimension("10 ±0.1")},
        {"id": "c2", "cls": "linear_dim", "bbox": [250, 100, 90, 24], "text": "20 ±0.1", "confidence": 0.9, "balloon_number": 20, "parsed": parse_dimension("20 ±0.1")},
    ]
    assoc = associate_characteristics(img, detected)
    assert [c["balloon_number"] for c in assoc["characteristics"]] == [10, 20]


def test_validate_all_seven_rules_and_debug_overlay(tmp_path: Path) -> None:
    img = _make_blank_sheet(1000, 700)

    items = [
        # Normal dimensions establishing drawing size range ~10..80 mm
        {"id": "ok1", "cls": "linear_dim", "bbox": [80, 100, 90, 24], "text": "25 ±0.2", "confidence": 0.95, "balloon_number": 1, "parsed": parse_dimension("25 ±0.2")},
        {"id": "ok2", "cls": "linear_dim", "bbox": [80, 140, 95, 24], "text": "10.3 +0.2/0", "confidence": 0.95, "balloon_number": 2, "parsed": parse_dimension("10.3 +0.2/0")},
        {"id": "ok3", "cls": "chamfer_dim", "bbox": [80, 180, 110, 24], "text": "2x 45° / 0.5 ±0.1", "confidence": 0.95, "balloon_number": 3, "parsed": parse_dimension("2x 45° / 0.5 ±0.1")},
        {"id": "ok_in", "cls": "linear_dim", "bbox": [80, 220, 100, 24], "text": ".250 ±.005", "confidence": 0.95, "balloon_number": 4, "parsed": parse_dimension(".250 ±.005")},
        # Rule 1: tolerance_missing
        {"id": "miss_tol", "cls": "linear_dim", "bbox": [260, 100, 60, 24], "text": "40", "confidence": 0.95, "balloon_number": 5, "parsed": parse_dimension("40")},
        # Rule 2: nominal <= 0
        {"id": "zero_nom", "cls": "linear_dim", "bbox": [260, 140, 90, 24], "text": "0 ±0.1", "confidence": 0.95, "balloon_number": 6, "parsed": parse_dimension("0 ±0.1")},
        # Rule 3: min >= max (explicit limit violation)
        {"id": "bad_lim", "cls": "linear_dim", "bbox": [260, 180, 90, 24], "text": "10.5/10.3", "confidence": 0.95, "balloon_number": 7, "parsed": {"nominal": 10.4, "tol_plus": -0.1, "tol_minus": 0.1, "min": 10.5, "max": 10.3, "unit": "mm"}},
        # Rule 4: very tight <= 0.01 (and verify +0.2/0 ok2 & 0.005" ok_in did NOT false-trigger)
        {"id": "tight", "cls": "diameter_dim", "bbox": [260, 220, 110, 24], "text": "Ø12 ±0.01", "confidence": 0.95, "balloon_number": 8, "parsed": parse_dimension("Ø12 ±0.01")},
        # Rule 5: GD&T missing datum (perpendicularity needs datum) vs flatness (form, does NOT need datum)
        {"id": "gdt_bad", "cls": "gdt_frame", "bbox": [450, 100, 90, 26], "text": "⊥ 0.05", "confidence": 0.95, "balloon_number": 9, "parsed": parse_gdt_frame("⊥ 0.05")},
        {"id": "gdt_flat", "cls": "gdt_frame", "bbox": [450, 140, 90, 26], "text": "▱ 0.1", "confidence": 0.95, "balloon_number": 10, "parsed": parse_gdt_frame("▱ 0.1")},
        # Rule 6: duplicate balloon (#11 twice)
        {"id": "dup1", "cls": "linear_dim", "bbox": [450, 180, 90, 24], "text": "30 ±0.2", "confidence": 0.95, "balloon_number": 11, "parsed": parse_dimension("30 ±0.2")},
        {"id": "dup2", "cls": "linear_dim", "bbox": [450, 220, 90, 24], "text": "50 ±0.2", "confidence": 0.95, "balloon_number": 11, "parsed": parse_dimension("50 ±0.2")},
        # Rule 7: wildly outside drawing size range
        {"id": "outlier", "cls": "linear_dim", "bbox": [650, 100, 120, 24], "text": "9500 ±0.5", "confidence": 0.95, "balloon_number": 12, "parsed": parse_dimension("9500 ±0.5")},
    ]

    val = validate_items(items)
    by_id = {it["id"]: it for it in val["items"]}

    assert by_id["ok1"]["needs_review"] is False
    assert by_id["ok2"]["needs_review"] is False  # 10.3 +0.2/0 unilateral must NOT fail missing or tight!
    assert by_id["ok3"]["needs_review"] is False  # 0.5 chamfer must NOT trigger lower outlier
    assert by_id["ok_in"]["needs_review"] is False  # ±0.005 in (~0.127mm) must NOT trigger <=0.01mm very tight
    assert by_id["gdt_flat"]["needs_review"] is False  # flatness has no required datum

    assert "tolerance_missing" in by_id["miss_tol"]["validation_flags"]
    assert by_id["miss_tol"]["needs_review"] is True
    assert by_id["miss_tol"]["confidence"] < 0.95

    assert "non_positive_nominal" in by_id["zero_nom"]["validation_flags"]
    assert "invalid_limits" in by_id["bad_lim"]["validation_flags"]
    assert "very_tight" in by_id["tight"]["validation_flags"]
    assert any("very tight" in m.lower() for m in by_id["tight"]["validation_messages"])
    assert "gdt_missing_datum" in by_id["gdt_bad"]["validation_flags"]
    assert "duplicate_balloon" in by_id["dup1"]["validation_flags"]
    assert "duplicate_balloon" in by_id["dup2"]["validation_flags"]
    assert "out_of_size_range" in by_id["outlier"]["validation_flags"]

    overlay_path = tmp_path / "debug_validation.png"
    out_p = render_debug_overlay(img, val, out_path=overlay_path)
    assert out_p.exists() and out_p.stat().st_size > 1000
    rendered = cv2.imread(str(out_p))
    assert rendered is not None and rendered.shape[:2] == img.shape[:2]


@pytest.mark.parametrize("sample_rel", ["samples/plate_120x80x10.pdf", "samples/demo_block_inches.webp"])
def test_stage3_pipeline_on_real_samples(tmp_path: Path, sample_rel: str) -> None:
    sample_path = Path(__file__).resolve().parent.parent / sample_rel
    if not sample_path.exists():
        pytest.skip(f"Missing sample file: {sample_path}")

    pages = ingest_drawing(sample_path, max_pages=1)
    assert len(pages) == 1
    pg = pages[0]
    layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
    det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
    assoc = associate_characteristics(pg.gray_image, det["items"], layout)
    val = validate_items(assoc, layout)

    assert len(val["characteristics"]) >= 1
    assert all(c["balloon_number"] is not None for c in val["characteristics"])
    out_img = tmp_path / f"debug_{sample_path.stem}.png"
    render_debug_overlay(pg.gray_image, val, layout=layout, out_path=out_img)
    assert out_img.exists() and out_img.stat().st_size > 5000


def test_detect_filters_sheet_border_zone_markers_via_sheet_border() -> None:
    """Border zone digits/letters outside or along layout['sheet_border'] are skipped even near wide views."""
    img = np.full((1200, 1800), 255, dtype=np.uint8)
    cv2.rectangle(img, (80, 75), (1720, 1125), 0, 2)
    layout = {
        "sheet_border": [80, 75, 1640, 1050],
        "views": [
            # Wide front view whose 22% assignment margin would reach above y=75!
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [110, 190, 1400, 620], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        # Zone markers outside sheet_border top/left/right margins & inside thin border strip
        {"text": "8", "bbox": [220, 32, 22, 28], "confidence": 0.92, "source": "ocr"},
        {"text": "6", "bbox": [820, 35, 22, 28], "confidence": 0.91, "source": "ocr"},
        {"text": "2", "bbox": [1450, 35, 22, 28], "confidence": 0.93, "source": "ocr"},
        {"text": "D", "bbox": [24, 380, 22, 28], "confidence": 0.90, "source": "ocr"},
        {"text": "B", "bbox": [1750, 720, 22, 28], "confidence": 0.90, "source": "ocr"},
        {"text": "4", "bbox": [95, 86, 20, 24], "confidence": 0.90, "source": "ocr"},
        # Genuine bare integer dimension strictly inside the view box (must be KEPT!)
        {"text": "4", "bbox": [650, 310, 24, 28], "confidence": 0.95, "source": "ocr"},
    ]
    det = detect_items(img, tokens, callouts=tokens, layout=layout)
    texts = [it["text"] for it in det["items"]]
    assert texts == ["4"]
    assert det["items"][0]["bbox"] == [650, 310, 24, 28]


def test_detect_filters_frame_labels_inside_fallback_border_band() -> None:
    img = np.full((900, 1400), 255, dtype=np.uint8)
    layout = {
        "sheet_border": [0, 0, 1400, 900],
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [100, 100, 1100, 650], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        # A grid label inset slightly from the image edge, as on scans with no detected frame.
        {"text": "8", "bbox": [200, 18, 24, 24], "confidence": 0.95, "source": "ocr"},
        # An identical value in the drawing view remains a valid callout.
        {"text": "8", "bbox": [500, 250, 24, 24], "confidence": 0.95, "source": "ocr"},
    ]

    det = detect_items(img, tokens, callouts=tokens, layout=layout)

    detected = [(item["text"], item["bbox"]) for item in det["items"] if item["cls"] == "linear_dim"]
    assert detected == [("8", [500, 250, 24, 24])]


def test_detect_filters_border_marker_even_when_view_bbox_overlaps_frame() -> None:
    img = np.full((900, 1400), 255, dtype=np.uint8)
    layout = {
        "sheet_border": [60, 60, 1280, 780],
        "inner_frames": [[200, 150, 1000, 600]],
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [120, 70, 1100, 700], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        # A sheet-zone marker from either frame can fall inside an overextended detected view box.
        {"text": "2", "bbox": [700, 68, 18, 20], "confidence": 0.95, "source": "ocr"},
        {"text": "3", "bbox": [700, 152, 18, 20], "confidence": 0.95, "source": "ocr"},
        # A genuine dimension with the same value inside the view remains valid.
        {"text": "2", "bbox": [500, 250, 20, 20], "confidence": 0.95, "source": "ocr"},
    ]

    det = detect_items(img, tokens, callouts=tokens, layout=layout)

    detected = [(item["text"], item["bbox"]) for item in det["items"] if item["cls"] == "linear_dim"]
    assert detected == [("2", [500, 250, 20, 20])]


def test_detect_filters_numbered_balloons_over_border_zone_labels_only() -> None:
    img = np.full((900, 1400), 255, dtype=np.uint8)
    layout = {
        "sheet_border": [60, 60, 1280, 780],
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [120, 150, 1100, 650], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        # A two-digit detected balloon beside the original frame-zone index "8".
        {"text": "40", "bbox": [200, 64, 28, 24], "confidence": 0.95, "source": "ocr"},
        {"text": "8", "bbox": [232, 64, 18, 24], "confidence": 0.95, "source": "ocr"},
        # Keep a two-digit value in the frame strip when it has no neighboring zone index.
        {"text": "32", "bbox": [800, 64, 28, 24], "confidence": 0.95, "source": "ocr"},
        # A genuine value inside the drawing view must remain unaffected.
        {"text": "40", "bbox": [500, 250, 30, 24], "confidence": 0.95, "source": "ocr"},
    ]

    det = detect_items(img, tokens, callouts=tokens, layout=layout)

    detected = [(item["text"], item["bbox"]) for item in det["items"] if item["cls"] == "linear_dim"]
    assert ("40", [200, 64, 28, 24]) not in detected
    assert ("32", [800, 64, 28, 24]) in detected
    assert ("40", [500, 250, 30, 24]) in detected


def test_detect_filters_sequential_numeric_border_zones_without_suppressing_dimensions() -> None:
    img = np.full((900, 1400), 255, dtype=np.uint8)
    layout = {
        "sheet_border": [60, 60, 1280, 780],
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [120, 150, 1100, 650], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        {"text": str(number), "bbox": [180 + (number - 40) * 120, 64, 28, 24], "confidence": 0.95, "source": "ocr"}
        for number in range(40, 48)
    ]
    tokens.extend(
        [
            # An isolated value in the same frame strip is not enough to call it a grid label.
            {"text": "32", "bbox": [1200, 64, 28, 24], "confidence": 0.95, "source": "ocr"},
            {"text": "40", "bbox": [500, 250, 30, 24], "confidence": 0.95, "source": "ocr"},
        ]
    )

    det = detect_items(img, tokens, callouts=tokens, layout=layout)

    detected = [(item["text"], item["bbox"]) for item in det["items"] if item["cls"] == "linear_dim"]
    assert not any(text in {str(n) for n in range(40, 48)} and bbox[1] == 64 for text, bbox in detected)
    assert ("32", [1200, 64, 28, 24]) in detected
    assert ("40", [500, 250, 30, 24]) in detected


@pytest.mark.parametrize(
    "callout,exp_qty,exp_nom,exp_depth,exp_unit",
    [
        ("Ø10 ↓15", 1, 10.0, 15.0, "mm"),
        ("4x Ø8.5 x 12 DEEP", 4, 8.5, 12.0, "mm"),
        ("4X Ø8.5 12.5 DEEP", 4, 8.5, 12.5, "mm"),
        ("Ø10.3 DEPTH 15", 1, 10.3, 15.0, "mm"),
        ("2x Ø17.5 DP 3", 2, 17.5, 3.0, "mm"),
        ("Ø10 ±0.1 ↓15 ±0.2", 1, 10.0, 15.0, "mm"),
        ("Ø10 / ↓15", 1, 10.0, 15.0, "mm"),
        ("Ø.500 ↧ 1.250", 1, 0.5, 1.25, "in"),
    ],
)
def test_detect_keeps_depth_on_hole_depth_callouts(
    callout: str,
    exp_qty: int,
    exp_nom: float,
    exp_depth: float,
    exp_unit: str,
) -> None:
    img = _make_blank_sheet(1000, 700)
    layout = {"views": [{"id": 1, "view_type": "front", "label": "Front View", "bbox": [80, 80, 700, 500], "ignore_for_inspection": False}]}
    tok = [{"text": callout, "bbox": [220, 220, 190, 26], "confidence": 0.95, "source": "ocr"}]
    det = detect_items(img, tok, callouts=tok, layout=layout)
    dims = [it for it in det["items"] if it["cls"] == "diameter_dim"]
    assert len(dims) == 1
    p = dims[0]["parsed"]
    assert p["qty"] == exp_qty
    assert p["nominal"] == pytest.approx(exp_nom)
    assert p["depth"] == pytest.approx(exp_depth)
    assert p["unit"] == exp_unit


def test_detect_merges_stacked_hole_and_depth_tokens_and_deduplicates_balloon_ocr() -> None:
    img = _make_blank_sheet(1200, 800)
    # Balloon #10, #20, #30 circles
    cv2.circle(img, (180, 160), 30, 0, 2)
    cv2.circle(img, (180, 280), 30, 0, 2)
    cv2.circle(img, (180, 400), 30, 0, 2)
    # Part hole circle with two side-by-side non-balloon tokens (must NOT be misclassified as a balloon)
    cv2.circle(img, (650, 450), 36, 0, 2)

    layout = {
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [80, 80, 950, 620], "ignore_for_inspection": False},
        ]
    }
    tokens = [
        # Multi-pass OCR overlapping duplicate reads inside balloons
        {"text": "10", "bbox": [162, 148, 36, 24], "confidence": 0.998, "source": "rapidocr"},
        {"text": "6", "bbox": [163, 149, 34, 22], "confidence": 0.73, "source": "rapidocr"},
        {"text": "20", "bbox": [162, 268, 36, 24], "confidence": 0.999, "source": "rapidocr"},
        {"text": "2", "bbox": [161, 267, 36, 26], "confidence": 0.62, "source": "rapidocr"},
        {"text": "30", "bbox": [162, 388, 36, 24], "confidence": 0.999, "source": "rapidocr"},
        # Stacked hole + depth callout tokens
        {"text": "2x Ø10 ±0.1", "bbox": [420, 180, 140, 24], "confidence": 0.95, "source": "ocr"},
        {"text": "↓15", "bbox": [455, 208, 48, 22], "confidence": 0.94, "source": "ocr"},
        # Side-by-side tokens inside real part hole circle (should stay separate / not become balloon)
        {"text": "12", "bbox": [618, 442, 24, 18], "confidence": 0.90, "source": "ocr"},
        {"text": "14", "bbox": [656, 442, 24, 18], "confidence": 0.90, "source": "ocr"},
    ]
    det = detect_items(img, tokens, callouts=tokens, layout=layout)
    balloons = sorted(it["balloon_number"] for it in det["items"] if it["cls"] == "balloon")
    assert balloons == [10, 20, 30]
    # None of the duplicate balloon digits ('10', '6', '20', '2', '30') may leak as fake linear_dim items
    lin_texts = [it["text"] for it in det["items"] if it["cls"] == "linear_dim"]
    assert not any(t in lin_texts for t in ("10", "6", "20", "2", "30"))

    holes = [it for it in det["items"] if it["cls"] == "diameter_dim"]
    assert len(holes) == 1
    assert holes[0]["parsed"]["nominal"] == pytest.approx(10.0)
    assert holes[0]["parsed"]["qty"] == 2
    assert holes[0]["parsed"]["depth"] == pytest.approx(15.0)


def test_detect_dual_dimensioning_attachment_crosscheck_and_gdt_missed_symbol() -> None:
    """Dual bracket/damaged-bracket values attach to primary callouts; missed-symbol GD&T is not linear_dim."""
    img = _make_blank_sheet(1400, 950)
    layout = {
        "title_block": {
            "bbox": [950, 750, 420, 180],
            "metadata": {"units": "mm", "general_tolerance_text": "ISO 2768-mK"},
        },
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [60, 60, 1200, 660], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        # 1. Valid metric + bracket dual "[1.20]" + overlapping damaged "20]" pass -> clean "[1.20]" attaches
        {"text": "30.4", "bbox": [160, 150, 65, 28], "confidence": 0.96, "source": "ocr"},
        {"text": "[1.20]", "bbox": [158, 182, 82, 28], "confidence": 0.94, "source": "ocr"},
        {"text": "20]", "bbox": [190, 184, 52, 24], "confidence": 0.72, "source": "ocr"},
        # 2. Metric callout + OCR-damaged bracketless secondary ". 039+.039"
        {"text": "2X R1 +1.0/-0.5", "bbox": [420, 150, 160, 28], "confidence": 0.95, "source": "ocr"},
        {"text": ". 039+.039", "bbox": [465, 182, 120, 28], "confidence": 0.85, "source": "ocr"},
        # 3. Damaged-bracket mismatch without clean bracket twin ("20]" below "18.5") -> mismatch!
        {"text": "18.5", "bbox": [160, 320, 65, 28], "confidence": 0.95, "source": "ocr"},
        {"text": "20]", "bbox": [165, 352, 58, 28], "confidence": 0.88, "source": "ocr"},
        # 4. Inline clean "[.039 +.039/-.019]" on callout
        {"text": "10.0 [.394]", "bbox": [420, 320, 140, 28], "confidence": 0.96, "source": "ocr"},
        # 5. Missed-symbol GD&T callout "00,2 [.008] A"
        {"text": "00,2 [.008] A", "bbox": [740, 220, 190, 32], "confidence": 0.92, "source": "ocr"},
    ]
    det = detect_items(img, tokens, callouts=tokens, layout=layout)
    items = det["items"]

    # Must produce exactly 5 items (4 dims + 1 gdt_frame), NEVER separate items for "[1.20]", "20]", or ". 039+.039"
    assert len(items) == 5

    by_nom = {round(float(it["parsed"].get("nominal", -1)), 2): it for it in items if it["cls"] != "gdt_frame"}
    assert set(by_nom.keys()) == {30.4, 1.0, 18.5, 10.0}

    # 30.4 got [1.20] cleanly (did not let overlapping 20] create a mismatch or extra item)
    assert by_nom[30.4]["parsed"]["alt_value"] == pytest.approx(1.20)
    assert by_nom[30.4]["parsed"]["alt_unit"] == "in"
    assert by_nom[30.4]["needs_review"] is False

    # 2X R1 absorbed ". 039+.039"
    assert by_nom[1.0]["parsed"]["alt_value"] == pytest.approx(0.039)
    assert by_nom[1.0]["parsed"]["alt_unit"] == "in"

    # 18.5 + orphan "20]" flagged "dual-unit mismatch"
    assert by_nom[18.5]["parsed"]["alt_value"] == pytest.approx(20.0)
    assert by_nom[18.5]["parsed"]["alt_unit"] == "in"
    assert by_nom[18.5]["needs_review"] is True
    assert "dual-unit mismatch" in (by_nom[18.5]["parsed"]["note"] or "").lower()

    # 10.0 [.394] converted cleanly
    assert by_nom[10.0]["parsed"]["alt_value"] == pytest.approx(0.394)
    assert by_nom[10.0]["parsed"]["alt_unit"] == "in"

    # 00,2 [.008] A -> gdt_frame, NOT linear_dim
    gdts = [it for it in items if it["cls"] == "gdt_frame"]
    assert len(gdts) == 1
    g = gdts[0]
    assert g["needs_review"] is True
    assert g["parsed"]["value"] == pytest.approx(0.2)
    assert g["parsed"]["datums"] == ["A"]
    assert g["parsed"]["alt_value"] == pytest.approx(0.008)
    assert g["parsed"]["alt_unit"] == "in"
    assert any("gd&t symbol not recognised" in m.lower() for m in g["validation_messages"])


def test_detect_completeness_signal_flags_possibly_incomplete_even_with_zero_review() -> None:
    """Title-block tokens are excluded from BODY completeness, while unclaimed BODY tokens flag incomplete & create review candidates."""
    img = _make_blank_sheet(1400, 950)
    layout = {
        "sheet_size": [1400, 950],
        "title_block": {"bbox": [900, 720, 480, 210], "metadata": {"units": "mm", "general_tolerance_text": "ISO 2768-mK"}},
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [80, 80, 760, 620], "ignore_for_inspection": False},
        ],
    }
    clean_tokens = [
        {"text": "113", "bbox": [200, 200, 45, 22], "confidence": 0.98, "source": "ocr"},
        {"text": "[4.4488]", "bbox": [200, 224, 70, 22], "confidence": 0.96, "source": "ocr"},
        {"text": "85", "bbox": [400, 250, 40, 22], "confidence": 0.98, "source": "ocr"},
    ]
    tb_noise = [
        {"text": f"REV {100 + k}", "bbox": [940, 740 + (k % 10) * 18, 90, 14], "confidence": 0.95, "source": "ocr"}
        for k in range(20)
    ]

    # 1. Title-block noise alone must NOT trigger incomplete completeness or missed-callout candidates
    det_clean = detect_items(img, clean_tokens + tb_noise, callouts=clean_tokens + tb_noise, layout=layout)
    assert det_clean["completeness"]["items_detected"] == 2
    assert det_clean["completeness"]["body_digit_tokens"] == 3
    assert det_clean["completeness"]["body_unclaimed"] == 0
    assert det_clean["completeness"]["ratio"] == pytest.approx(0.0)
    assert det_clean["completeness"]["possibly_incomplete"] is False
    assert all(it["needs_review"] is False for it in det_clean["items"])

    # 2. Unclaimed BODY tokens flag possibly_incomplete (even when active items have needs_review=False) AND emit Pass 5 candidates
    body_unclaimed = [
        {"text": f"{101 + k}-{201 + k}-{301 + k}", "bbox": [120 + (k % 5) * 130, 320 + (k // 5) * 70, 90, 18], "confidence": 0.95, "source": "ocr"}
        for k in range(18)
    ]
    det = detect_items(img, clean_tokens + tb_noise + body_unclaimed, callouts=clean_tokens + tb_noise + body_unclaimed, layout=layout)
    assert det["completeness"]["items_detected"] == 2
    assert det["completeness"]["body_digit_tokens"] >= 20
    assert det["completeness"]["body_unclaimed"] >= 18
    assert det["completeness"]["ratio"] > 0.75
    assert det["completeness"]["possibly_incomplete"] is True
    assert det["completeness"]["status"] == "possibly incomplete"

    # Active parsed items themselves stayed needs_review=False; unclaimed body tokens became Pass 5 review candidates
    real_items = [it for it in det["items"] if "possible_missed_callout" not in (it.get("validation_flags") or [])]
    missed_cands = [it for it in det["items"] if "possible_missed_callout" in (it.get("validation_flags") or [])]
    assert len(real_items) == 2
    assert all(it["needs_review"] is False for it in real_items)
    assert len(missed_cands) >= 18
    assert all(it["needs_review"] is True and it["parsed"].get("note") == "possible missed callout" for it in missed_cands)
    assert compute_completeness_summary(real_items, clean_tokens + tb_noise + body_unclaimed, layout=layout)["possibly_incomplete"] is True


def test_pill_balloons_antialiased_rails_tall_pymupdf_and_sub_balloons() -> None:
    """Pill balloons detect anti-aliased rails (~204), tall PyMuPDF bboxes (>1.25*ph), sub-IDs (3A/25A/21-1), and filter border zones 13..24."""
    from PIL import Image, ImageDraw
    from inspection.detect import _extract_clean_pill_digit_crop, _normalize_rec_pill_text

    pil_im = Image.new("L", (1400, 900), 255)
    dr = ImageDraw.Draw(pil_im)
    dr.rectangle([60, 60, 1340, 840], outline=0, width=2)

    # 1. Anti-aliased pill with 204-gray rails (thin CAD PDF stroke) containing "17"
    dr.rounded_rectangle([200, 200, 280, 222], radius=11, outline=204, width=1)
    # 2. Stadium pill height=43 and PyMuPDF token height=54 (> 1.25 * 43) containing "25A"
    dr.rounded_rectangle([400, 200, 526, 243], radius=21, outline=0, width=2)
    # 3. Stadium pill height=30 and PyMuPDF token height=38 (> 1.25 * 30) containing "3A"
    dr.rounded_rectangle([400, 320, 490, 350], radius=15, outline=0, width=2)
    # 4. Border grid cell "14" outside sheet_border at top edge (must be filtered!)
    dr.rounded_rectangle([600, 2, 824, 60], radius=15, outline=0, width=2)
    img = np.array(pil_im, dtype=np.uint8)

    layout = {
        "sheet_border": [60, 60, 1280, 780],
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [120, 120, 1100, 600], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        {"text": "17", "bbox": [230, 198, 20, 26], "confidence": 1.0, "source": "pymupdf"},
        {"text": "25A", "bbox": [436, 196, 54, 54], "confidence": 1.0, "source": "pymupdf"},
        {"text": "3A", "bbox": [430, 316, 30, 38], "confidence": 1.0, "source": "pymupdf"},
        {"text": "14", "bbox": [700, 12, 24, 38], "confidence": 1.0, "source": "pymupdf"},
    ]

    det = detect_items(img, tokens, callouts=tokens, layout=layout)
    balloons = sorted(str(it["balloon_number"]) for it in det["items"] if it["cls"] == "balloon")
    assert balloons == ["17", "25A", "3A"]

    # Recognition normalization keeps digit-led sub-balloons but rejects legend badges like "SC" -> "5C"
    assert _normalize_rec_pill_text("25A") == "25A"
    assert _normalize_rec_pill_text("21-1", has_hyphen=True) == "21-1"
    assert _normalize_rec_pill_text("SC") is None
    assert _normalize_rec_pill_text("KEY") is None

    # Wide hollow pill crop keeps rightmost "-1" of "21-1" instead of clipping by 0.20 * pw
    wide_img = np.full((60, 160), 255, dtype=np.uint8)
    cv2.rectangle(wide_img, (10, 15), (124, 45), 0, 2)
    cv2.putText(wide_img, "21-1", (44, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
    sub, dcomps, _, _ = _extract_clean_pill_digit_crop(wide_img, [10, 15, 114, 30], "hollow")
    assert sub is not None and len(dcomps) >= 3


