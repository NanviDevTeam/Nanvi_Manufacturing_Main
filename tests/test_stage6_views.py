"""Pytest suite for Stage 6: views.py classification, scale calibration, view links & TURNED/PRISMATIC."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from inspection.associate import associate_characteristics
from inspection.detect import detect_items
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.parser import parse_dimension
from inspection.report import export_json
from inspection.validate import validate_items
from inspection.views import VIEW_TYPES, analyze_views, parse_view_scale


def test_parse_view_scale_never_assumes_1_to_1() -> None:
    assert parse_view_scale("SCALE 2:1") == {"text": "2:1", "ratio": 2.0}
    assert parse_view_scale("DETAIL B (1:2)") == {"text": "1:2", "ratio": 0.5}
    assert parse_view_scale("SCALE 2.000") == {"text": "SCALE 2.000", "ratio": 2.0}
    assert parse_view_scale("NO SCALE INFO") is None


def test_part_classifier_finds_title_outside_ocr_token_tail() -> None:
    tokens = [{"text": "PIVOT SHAFT", "bbox": [760, 690, 120, 24], "confidence": 0.9}]
    tokens.extend(
        {"text": f"NOTE {i}", "bbox": [20 + (i % 5) * 100, 20 + (i // 5) * 25, 60, 16], "confidence": 0.9}
        for i in range(90)
    )
    layout = {
        "sheet_size": [1000, 800],
        "title_block": {"metadata": {}, "lines": []},
        "views": [],
    }

    result = analyze_views([], layout=layout, tokens=tokens)
    assert result["part_classification"]["part_class"] == "TURNED"
    assert any("SHAFT" in item for item in result["part_classification"]["evidence"])


def test_projection_1st_vs_3rd_angle_section_detail_links_and_scale_conversion(tmp_path: Path) -> None:
    """Verify 1st/3rd angle placement, A-A cutting arrows, DETAIL B 2:1 calibration, and views.json schema."""
    W, H = 1400, 950
    img = np.full((H, W), 255, dtype=np.uint8)
    # Front view body (300x200 px representing a 60x40 mm rectangular flange -> 5 px/mm)
    cv2.rectangle(img, (480, 360), (780, 560), 0, 2)
    # Side view to the left (100x200 px)
    cv2.rectangle(img, (180, 360), (280, 560), 0, 2)
    # Detail B zoomed 2:1 (160x160 px -> 10 px/mm)
    cv2.rectangle(img, (980, 140), (1140, 300), 0, 2)
    # Section A-A view below (300x160 px)
    cv2.rectangle(img, (480, 680), (780, 840), 0, 2)

    layout = {
        "sheet_size": [W, H],
        "title_block": {
            "metadata": {"units": "mm", "projection": "first_angle", "scale": "1:1"},
            "lines": [],
        },
        "views": [
            {"id": 1, "view_type": "view", "label": "View 1", "bbox": [450, 320, 380, 280], "ignore_for_inspection": False},
            {"id": 2, "view_type": "view", "label": "View 2", "bbox": [140, 320, 180, 280], "ignore_for_inspection": False},
            {"id": 3, "view_type": "view", "label": "View 3", "bbox": [940, 100, 240, 260], "ignore_for_inspection": False},
            {"id": 4, "view_type": "view", "label": "View 4", "bbox": [450, 640, 380, 240], "ignore_for_inspection": False},
        ],
    }

    tokens = [
        # Cutting-plane arrows A - A across Front view
        {"text": "A", "bbox": [470, 448, 16, 22], "confidence": 0.95, "source": "pymupdf"},
        {"text": "A", "bbox": [790, 448, 16, 22], "confidence": 0.95, "source": "pymupdf"},
        # Section title under View 4
        {"text": "SECTION A-A", "bbox": [560, 855, 130, 24], "confidence": 0.96, "source": "pymupdf"},
        # Detail callout near Front view + Detail title under View 3 at SCALE 2:1
        {"text": "SEE DETAIL B", "bbox": [740, 330, 110, 20], "confidence": 0.95, "source": "pymupdf"},
        {"text": "DETAIL B", "bbox": [1010, 315, 95, 22], "confidence": 0.96, "source": "pymupdf"},
        {"text": "SCALE 2:1", "bbox": [1010, 342, 95, 22], "confidence": 0.96, "source": "pymupdf"},
    ]

    chars = [
        {"id": "c1", "cls": "linear_dim", "bbox": [580, 325, 90, 24], "text": "60 ±0.1", "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("60 ±0.1")},
        {"id": "c2", "cls": "linear_dim", "bbox": [800, 450, 80, 24], "text": "40 ±0.1", "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("40 ±0.1")},
    ]

    # Run via Stage 4 JSON input shape as well!
    stage4_json_path = tmp_path / "stage4_report.json"
    export_json(
        {"characteristics": chars, "reference_items": [], "datum_links": [], "notes": []},
        layout=layout,
        out_path=stage4_json_path,
        drawing_name="synthetic_views.pdf",
    )
    loaded_stage4 = json.loads(stage4_json_path.read_text(encoding="utf-8"))

    views_json_path = tmp_path / "views.json"
    res = analyze_views(loaded_stage4, layout=layout, gray=img, tokens=tokens, out_path=views_json_path)
    assert views_json_path.is_file()
    persisted = json.loads(views_json_path.read_text(encoding="utf-8"))

    by_id = {v["id"]: v for v in persisted["views"]}
    assert by_id[1]["type"] == "front"
    # First-angle projection: view to the LEFT of front is RIGHT_SIDE
    assert by_id[2]["type"] == "side"
    assert by_id[2]["projection_role"] == "right_side"
    assert by_id[3]["type"] == "detail"
    assert by_id[4]["type"] == "section"

    # Pixel-to-unit calibration: View 1 (~300px = 60mm -> 5 px/mm) -> Detail B SCALE 2:1 -> ~10 px/mm!
    assert by_id[1]["scale"]["assumed_1_to_1"] is False
    assert by_id[1]["scale"]["px_per_unit"] == pytest.approx(5.0, rel=0.15)
    assert by_id[3]["scale"]["ratio"] == pytest.approx(2.0)
    assert by_id[3]["scale"]["px_per_unit"] == pytest.approx(10.0, rel=0.15)
    assert by_id[3]["real_bbox_units"]["part_width"] == pytest.approx(16.0, rel=0.15)

    # View links: section <-> front, detail <-> front, side <-> front
    front_links = {(l["view_id"], l["relation"]) for l in by_id[1]["linked_views"]}
    assert any(vid == 4 and "cuts_" in rel for vid, rel in front_links)
    assert any(vid == 3 and "detail_circle_" in rel for vid, rel in front_links)

    # Required schema keys on every view
    for v in persisted["views"]:
        for req_k in ("type", "scale", "bbox", "linked_views", "dims_in_view"):
            assert req_k in v
        assert v["type"] in VIEW_TYPES


def test_ambiguous_part_classification_triggers_needs_review() -> None:
    """When neither concentric turned cues nor clear prismatic pattern cues are present, needs_review=True."""
    W, H = 600, 400
    img = np.full((H, W), 255, dtype=np.uint8)
    layout = {"sheet_size": [W, H], "views": [{"id": 1, "view_type": "front", "label": "Front View", "bbox": [50, 50, 300, 200], "ignore_for_inspection": False}]}
    res = analyze_views([], layout=layout, gray=img, tokens=[])
    pc = res["part_classification"]
    assert pc["needs_review"] is True
    assert pc["confidence"] < 0.65


@pytest.mark.parametrize(
    "sample_rel,expected_class",
    [
        ("samples/pdf1.png", "TURNED"),                # Outside Tube spacer (concentric circles + Section A-A)
        ("samples/test_6313603_render.png", "TURNED"), # Ring spacer (concentric circles + Section A-A)
        ("samples/6210287.png", "TURNED"),             # Turned Central Pin with Section A-A & Detail A/B (SCALE 2.000)
        ("samples/plate_120x80x10.pdf", "PRISMATIC"),  # Prismatic 4-hole mounting plate
        ("samples/demo_block_inches.webp", "PRISMATIC"), # Prismatic machined mounting block
    ],
)
def test_real_spacer_turned_and_mounting_block_prismatic_samples(
    tmp_path: Path, sample_rel: str, expected_class: str
) -> None:
    """Run full Stage 1-6 pipeline on real spacer (turned) and mounting-block (prismatic) drawings."""
    sample_path = Path(__file__).resolve().parent.parent / sample_rel
    if not sample_path.exists():
        pytest.skip(f"Missing sample: {sample_path}")

    pages = ingest_drawing(sample_path, max_pages=1)
    pg = pages[0]
    layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
    det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
    assoc = associate_characteristics(pg.gray_image, det["items"], layout)
    val = validate_items(assoc, layout)

    s4_json = tmp_path / f"{sample_path.stem}_stage4.json"
    export_json(val, layout, out_path=s4_json, drawing_name=sample_path.name)
    stage4_data = json.loads(s4_json.read_text(encoding="utf-8"))

    views_out = tmp_path / f"{sample_path.stem}_views.json"
    res = analyze_views(stage4_data, layout=layout, gray=pg.gray_image, tokens=pg.tokens, out_path=views_out)
    assert views_out.is_file()
    assert len(res["views"]) >= 1

    pc = res["part_classification"]
    assert pc["part_class"] == expected_class, (
        f"{sample_rel} classified as {pc['part_class']} (score T={pc['turned_score']} P={pc['prismatic_score']}), "
        f"evidence={pc['evidence']}"
    )
    assert pc["confidence"] >= 0.65

    # Central Pin sample must detect scaled Detail view(s) >= 2.0
    if sample_path.name == "6210287.png":
        detail_views = [v for v in res["views"] if v["type"] == "detail"]
        assert len(detail_views) >= 1
        assert any(v["scale"].get("ratio") == pytest.approx(2.0) for v in detail_views)


def test_synthetic_plain_turned_sleeve() -> None:
    """Plain turned sleeve: concentric end view + axis-symmetric section profile -> TURNED."""
    W, H = 1000, 600
    img = np.full((H, W), 255, dtype=np.uint8)
    # View 1: End view (concentric circles at center 250, 300; OD r=100, ID r=50)
    cv2.circle(img, (250, 300), 100, 0, 2)
    cv2.circle(img, (250, 300), 50, 0, 2)
    # View 2: Side/Section view (cylinder rectangle 300x200 at 550, 200; center bore lines)
    cv2.rectangle(img, (550, 200), (850, 400), 0, 2)
    cv2.line(img, (550, 250), (850, 250), 0, 1)
    cv2.line(img, (550, 350), (850, 350), 0, 1)

    layout = {
        "sheet_size": [W, H],
        "views": [
            {"id": 1, "view_type": "view", "label": "End View", "bbox": [100, 150, 300, 300], "ignore_for_inspection": False},
            {"id": 2, "view_type": "section", "label": "Section A-A", "bbox": [520, 160, 360, 280], "ignore_for_inspection": False},
        ],
        "title_block": {"metadata": {"units": "mm", "title": "SLEEVE"}},
    }
    chars = [
        {"id": "c1", "type": "diameter_dim", "characteristic": "Ø60 ±0.1", "nominal": 60.0, "qty": 1, "view_id": 1},
        {"id": "c2", "type": "diameter_dim", "characteristic": "Ø30 ±0.1", "nominal": 30.0, "qty": 1, "view_id": 1},
        {"id": "c3", "type": "linear_dim", "characteristic": "100 ±0.2", "nominal": 100.0, "qty": 1, "view_id": 2},
    ]
    res = analyze_views(chars, layout=layout, gray=img, tokens=[])
    pc = res["part_classification"]
    assert pc["part_class"] == "TURNED"
    assert pc["confidence"] >= 0.75
    assert pc["needs_review"] is False
    assert any("concentric" in e.lower() or "turned" in e.lower() for e in pc["evidence"])


def test_synthetic_plate_with_4_holes() -> None:
    """Plate with 4 holes: rectangular face with 4 non-concentric holes -> PRISMATIC."""
    W, H = 1000, 600
    img = np.full((H, W), 255, dtype=np.uint8)
    # View 1: Plate face (rectangular outline 320x220 at 120, 180; 4 non-concentric corner holes)
    cv2.rectangle(img, (120, 180), (440, 400), 0, 2)
    cv2.circle(img, (170, 230), 16, 0, 2)
    cv2.circle(img, (390, 230), 16, 0, 2)
    cv2.circle(img, (170, 350), 16, 0, 2)
    cv2.circle(img, (390, 350), 16, 0, 2)
    # View 2: Side view (thin plate rectangle 60x220)
    cv2.rectangle(img, (600, 180), (660, 400), 0, 2)

    layout = {
        "sheet_size": [W, H],
        "views": [
            {"id": 1, "view_type": "front", "label": "Front View", "bbox": [100, 150, 360, 280], "ignore_for_inspection": False},
            {"id": 2, "view_type": "side", "label": "Side View", "bbox": [580, 150, 120, 280], "ignore_for_inspection": False},
        ],
        "title_block": {"metadata": {"units": "mm", "title": "MOUNTING PLATE"}},
    }
    chars = [
        {"id": "c1", "type": "linear_dim", "characteristic": "140 ±0.2", "nominal": 140.0, "qty": 1, "view_id": 1},
        {"id": "c2", "type": "linear_dim", "characteristic": "90 ±0.2", "nominal": 90.0, "qty": 1, "view_id": 1},
        {"id": "c3", "type": "linear_dim", "characteristic": "12 ±0.1", "nominal": 12.0, "qty": 1, "view_id": 2},
        {"id": "c4", "type": "diameter_dim", "characteristic": "4X Ø10", "nominal": 10.0, "qty": 4, "view_id": 1},
    ]
    res = analyze_views(chars, layout=layout, gray=img, tokens=[])
    pc = res["part_classification"]
    assert pc["part_class"] == "PRISMATIC"
    assert pc["confidence"] >= 0.75
    assert pc["needs_review"] is False
    assert any("prismatic" in e.lower() or "rectangular" in e.lower() or "hole pattern" in e.lower() for e in pc["evidence"])


def test_synthetic_block_with_3_stepped_diameters_in_plan_view() -> None:
    """Block with 3 stepped diameters in plan view: rectangular block with counterbores -> PRISMATIC."""
    W, H = 1000, 600
    img = np.full((H, W), 255, dtype=np.uint8)
    # View 1: Plan view (rectangular outline 280x240 at 120, 180; 3 concentric stepped holes in rectangular face)
    cv2.rectangle(img, (120, 180), (400, 420), 0, 2)
    cv2.circle(img, (260, 300), 70, 0, 2)
    cv2.circle(img, (260, 300), 45, 0, 2)
    cv2.circle(img, (260, 300), 25, 0, 2)
    # View 2: Front view (asymmetric block profile 280x150)
    cv2.rectangle(img, (550, 220), (830, 370), 0, 2)
    cv2.rectangle(img, (550, 220), (650, 280), 0, 2)

    layout = {
        "sheet_size": [W, H],
        "views": [
            {"id": 1, "view_type": "top", "label": "Plan View", "bbox": [100, 150, 320, 300], "ignore_for_inspection": False},
            {"id": 2, "view_type": "front", "label": "Front View", "bbox": [530, 180, 320, 220], "ignore_for_inspection": False},
        ],
        "title_block": {"metadata": {"units": "mm", "title": "STEPPED MOUNTING BLOCK"}},
    }
    chars = [
        {"id": "c1", "type": "linear_dim", "characteristic": "100", "nominal": 100.0, "qty": 1, "view_id": 1},
        {"id": "c2", "type": "linear_dim", "characteristic": "80", "nominal": 80.0, "qty": 1, "view_id": 1},
        {"id": "c3", "type": "linear_dim", "characteristic": "50", "nominal": 50.0, "qty": 1, "view_id": 2},
        {"id": "c4", "type": "diameter_dim", "characteristic": "Ø40", "nominal": 40.0, "qty": 1, "view_id": 1},
        {"id": "c5", "type": "diameter_dim", "characteristic": "Ø25", "nominal": 25.0, "qty": 1, "view_id": 1},
        {"id": "c6", "type": "diameter_dim", "characteristic": "Ø12", "nominal": 12.0, "qty": 1, "view_id": 1},
    ]
    res = analyze_views(chars, layout=layout, gray=img, tokens=[])
    pc = res["part_classification"]
    assert pc["part_class"] == "PRISMATIC"
    assert pc["confidence"] >= 0.70
    assert pc["needs_review"] is False


def test_synthetic_turned_part_with_cross_hole() -> None:
    """Turned part with a cross hole: turned sleeve/pin with cross hole -> TURNED (not penalized)."""
    W, H = 1000, 600
    img = np.full((H, W), 255, dtype=np.uint8)
    # View 1: End view (turned cylinder OD r=90, center bore r=45)
    cv2.circle(img, (250, 300), 90, 0, 2)
    cv2.circle(img, (250, 300), 45, 0, 2)
    # View 2: Side view (turned cylinder 300x180 at 550, 210 with a cross hole r=15 drilled through center)
    cv2.rectangle(img, (550, 210), (850, 390), 0, 2)
    cv2.circle(img, (700, 300), 15, 0, 2)

    layout = {
        "sheet_size": [W, H],
        "views": [
            {"id": 1, "view_type": "view", "label": "End View", "bbox": [120, 160, 260, 280], "ignore_for_inspection": False},
            {"id": 2, "view_type": "side", "label": "Side View", "bbox": [520, 170, 360, 260], "ignore_for_inspection": False},
        ],
        "title_block": {"metadata": {"units": "mm", "title": "CROSS DRILLED PIN"}},
    }
    chars = [
        {"id": "c1", "type": "diameter_dim", "characteristic": "Ø50 ±0.1", "nominal": 50.0, "qty": 1, "view_id": 1},
        {"id": "c2", "type": "diameter_dim", "characteristic": "Ø24 ±0.1", "nominal": 24.0, "qty": 1, "view_id": 1},
        {"id": "c3", "type": "linear_dim", "characteristic": "80 ±0.2", "nominal": 80.0, "qty": 1, "view_id": 2},
        {"id": "c4", "type": "diameter_dim", "characteristic": "Ø10 THRU", "nominal": 10.0, "qty": 1, "view_id": 2},
    ]
    res = analyze_views(chars, layout=layout, gray=img, tokens=[])
    pc = res["part_classification"]
    assert pc["part_class"] == "TURNED"
    assert pc["confidence"] >= 0.75
    assert pc["needs_review"] is False


def test_synthetic_ambiguous_drawing_expects_unknown() -> None:
    """Ambiguous drawing: weak/conflicting geometric cues -> UNKNOWN with needs_review=True."""
    W, H = 800, 500
    img = np.full((H, W), 255, dtype=np.uint8)
    # Generic ambiguous sketch: single triangle without concentric circles, diameters, or bolt patterns
    pts = np.array([[200, 350], [350, 180], [500, 350]], np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=0, thickness=2)

    layout = {
        "sheet_size": [W, H],
        "views": [
            {"id": 1, "view_type": "view", "label": "View 1", "bbox": [150, 140, 400, 240], "ignore_for_inspection": False},
        ],
        "title_block": {"metadata": {"units": "mm", "title": "CONCEPT SKETCH"}},
    }
    res = analyze_views([], layout=layout, gray=img, tokens=[])
    pc = res["part_classification"]
    assert pc["part_class"] == "UNKNOWN"
    assert pc["needs_review"] is True
    assert pc["confidence"] <= 0.55
    assert len(pc["evidence"]) >= 1
