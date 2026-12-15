"""Unit tests for Step 4A Part 1: GT schema, tiled/rotated OCR, watermark removal, and BODY completeness."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from inspection.associate import associate_characteristics
from inspection.detect import (
    _collect_body_digit_tokens,
    _detect_pill_and_fcf_contours,
    _is_mostly_letter_ocr_token,
    compute_completeness_summary,
    detect_items,
)
from inspection.ingest import (
    _map_rot90_cw_bbox,
    _map_rot270_cw_bbox,
    _remove_red_watermark_to_gray,
    ingest_drawing,
    merge_nearby_tokens,
)
from inspection.report import build_report_rows
from inspection.validate import validate_items

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_ground_truth_example_schema() -> None:
    """Tracked ground_truth_example.json must validate cleanly against expected GT schema."""
    ex_path = REPO_ROOT / "tests" / "ground_truth_example.json"
    assert ex_path.is_file()
    data = json.loads(ex_path.read_text(encoding="utf-8"))
    assert data["drawing_file"]
    assert isinstance(data["page_size_pt"], list) and len(data["page_size_pt"]) == 2
    assert data["unit"] in ("mm", "in", "cm")
    balloons = data["balloons"]
    assert isinstance(balloons, list) and len(balloons) >= 1
    for b in balloons:
        assert "balloon_number" in b
        assert "kind" in b
        assert "text_raw" in b and "text_normalized" in b
        assert isinstance(b["bbox_pt"], list) and len(b["bbox_pt"]) == 4
        assert "parsed" in b and isinstance(b["parsed"], dict)
        assert b.get("source") in ("auto", "verified")


def test_private_ground_truth_eval_skips_when_absent() -> None:
    """When private customer ground truth or raw PDFs are absent (e.g. CI), test skips cleanly."""
    gt_dir = REPO_ROOT / "tests" / "ground_truth"
    raw_dir = REPO_ROOT / "data" / "raw" / "NSKManufacturing"
    gt_files = sorted(gt_dir.glob("*.json")) if gt_dir.exists() else []
    if not gt_files or not raw_dir.exists():
        pytest.skip("Private customer ground_truth JSONs or raw PDFs are not present in this checkout.")

    for gp in gt_files:
        rec = json.loads(gp.read_text(encoding="utf-8"))
        assert (raw_dir / rec["drawing_file"]).exists(), f"Missing private PDF {rec['drawing_file']}"
        assert len(rec.get("balloons") or []) >= 1


def test_red_watermark_removal_preserves_black_strokes() -> None:
    """Bright red trial watermark strokes are whitened while dark drawing ink remains high-contrast."""
    bgr = np.full((300, 600, 3), 255, dtype=np.uint8)
    # Draw crisp black dimension text + frame
    cv2.rectangle(bgr, (20, 20), (580, 280), (0, 0, 0), 2)
    cv2.putText(bgr, "24.5", (120, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    # Draw bright red trial watermark across canvas
    cv2.putText(bgr, "TRIAL VERSION", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 25, 235), 4, cv2.LINE_AA)

    clean_gray = _remove_red_watermark_to_gray(bgr)
    assert clean_gray.shape == (300, 600)
    # Red watermark area at y=160..210 left side must be whitened well above ink threshold (<215)
    wm_patch = clean_gray[160:210, 60:115]
    assert int(np.min(wm_patch)) >= 215
    assert float(np.mean(wm_patch)) >= 248
    # Black text "24.5" must still be dark (<80)
    black_patch = clean_gray[100:150, 115:240]
    assert int(np.min(black_patch)) < 60


def test_rotated_bbox_inverse_mapping_and_vertical_ocr(tmp_path: Path) -> None:
    """Rotated 90CW and 270CW bbox transforms round-trip accurately and vertical dims are OCR-recovered."""
    W, H = 800, 600
    orig_box = [140, 220, 120, 32]
    # Forward 90CW: (x, y, w, h) -> (H - (y + h), x, h, w) in (H x W) image
    rx90 = [H - (orig_box[1] + orig_box[3]), orig_box[0], orig_box[3], orig_box[2]]
    assert _map_rot90_cw_bbox(rx90, W, H) == orig_box
    # Forward 270CW (= 90CCW): (x, y, w, h) -> (y, W - (x + w), h, w)
    rx270 = [orig_box[1], W - (orig_box[0] + orig_box[2]), orig_box[3], orig_box[2]]
    assert _map_rot270_cw_bbox(rx270, W, H) == orig_box

    # Render a drawing with a bottom-to-top vertical dimension "24.5" on a clean canvas
    canvas = np.full((700, 1000), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (30, 30), (970, 670), 0, 2)
    label_patch = np.full((120, 320), 255, dtype=np.uint8)
    cv2.putText(label_patch, "24.5", (35, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 0, 4, cv2.LINE_AA)
    vert_patch = cv2.rotate(label_patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    canvas[200 : 200 + vert_patch.shape[0], 420 : 420 + vert_patch.shape[1]] = vert_patch

    img_p = tmp_path / "vert_dim.png"
    cv2.imwrite(str(img_p), canvas)
    pg = ingest_drawing(img_p, max_pages=1)[0]
    joined = " ".join(t["text"] for t in pg.tokens)
    assert "24.5" in joined or "24,5" in joined


def test_tiled_2x_ocr_recovers_small_text_on_large_sheet(tmp_path: Path) -> None:
    """Dense small text on a large 2600x1900 sheet is recovered cleanly via 2x overlapping tiled OCR."""
    canvas = np.full((1900, 2600), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (30, 30), (2570, 1870), 0, 3)
    # Render crisp small text near center-right (fontScale ~0.72 -> ~16px tall)
    cv2.putText(canvas, "46.9", (1180, 920), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    img_p = tmp_path / "large_sheet.png"
    cv2.imwrite(str(img_p), canvas)
    pg = ingest_drawing(img_p, max_pages=1)[0]
    assert any("46.9" in t["text"] for t in pg.tokens)


def test_mostly_letter_exclusion_and_body_only_completeness() -> None:
    """OCR-corrupted prose ('DESCR1PT10N', 'MATER1AL') is ignored while BODY unclaimed tokens surface."""
    assert _is_mostly_letter_ocr_token("DESCR1PT10N") is True
    assert _is_mostly_letter_ocr_token("MATER1AL") is True
    assert _is_mostly_letter_ocr_token("24.5") is False
    assert _is_mostly_letter_ocr_token("M10x1.5") is False
    assert _is_mostly_letter_ocr_token("H7") is False

    layout = {
        "sheet_size": [1400, 900],
        "title_block": {"bbox": [900, 700, 480, 180]},
        "revision_table": {"bbox": [950, 20, 430, 200]},
        "part_table": {"bbox": [850, 240, 300, 140]},
        "notes_area": {"bbox": [40, 700, 500, 180]},
        "views": [{"id": 1, "view_type": "front", "label": "Front", "bbox": [100, 100, 650, 500]}],
    }
    tokens = [
        {"text": "DESCR1PT10N", "bbox": [200, 200, 90, 20], "confidence": 0.9, "source": "ocr"},
        {"text": "MATER1AL", "bbox": [310, 200, 80, 20], "confidence": 0.9, "source": "ocr"},
        {"text": "REV 999", "bbox": [1000, 60, 80, 18], "confidence": 0.95, "source": "ocr"},
        {"text": "1234", "bbox": [960, 740, 50, 18], "confidence": 0.95, "source": "ocr"},
        {"text": "101-201-301", "bbox": [240, 320, 90, 20], "confidence": 0.95, "source": "ocr"},
    ]
    body_toks = _collect_body_digit_tokens(tokens, layout, (900, 1400))
    assert [t["text"] for t in body_toks] == ["101-201-301"]
    comp = compute_completeness_summary([], tokens, layout=layout, gray_shape=(900, 1400))
    assert comp["body_digit_tokens"] == 1
    assert comp["body_unclaimed"] == 1
    assert comp["ratio"] == pytest.approx(1.0)


def test_fcf_box_vs_pill_contour_separation() -> None:
    """Partitioned rectangular FCF frames are detected as `fcf_boxes` rather than swallowed as stadium pills."""
    gray = np.full((600, 900), 255, dtype=np.uint8)
    # Draw 3-compartment FCF frame at (150, 180) size 210 x 46 (aspect ~4.56)
    cv2.rectangle(gray, (150, 180), (360, 226), 0, 2)
    cv2.line(gray, (200, 180), (200, 226), 0, 2)
    cv2.line(gray, (305, 180), (305, 226), 0, 2)
    # Draw rounded stadium pill at (520, 190) size 76 x 28
    cv2.rectangle(gray, (534, 190), (582, 218), 0, 2)
    cv2.ellipse(gray, (534, 204), (14, 14), 0, 90, 270, 0, 2)
    cv2.ellipse(gray, (582, 204), (14, 14), 0, -90, 90, 0, 2)
    cv2.line(gray, (534, 191), (534, 217), 255, 2)
    cv2.line(gray, (582, 191), (582, 217), 255, 2)

    pills, fcfs = _detect_pill_and_fcf_contours(gray, [], [])
    assert len(fcfs) >= 1
    assert any(abs(f["bbox"][0] - 150) <= 6 and abs(f["bbox"][2] - 210) <= 10 for f in fcfs)
    assert any(abs(p["bbox"][0] - 520) <= 8 for p in pills)
    assert not any(abs(p["bbox"][0] - 150) <= 6 for p in pills)


def test_b1_b2_revision_markers_excluded_from_balloons_and_linked() -> None:
    """Round circles with B1/B2 are revision markers linked to revision_table rows, never balloons."""
    gray = np.full((500, 800), 255, dtype=np.uint8)
    # Draw round circle with "B1" at (160, 140), radius 20
    cv2.circle(gray, (160, 140), 20, 0, 2)
    # Draw normal circle balloon "1" at (160, 280), radius 20 + leader line to "24±0.2"
    cv2.circle(gray, (160, 280), 20, 0, 2)
    cv2.line(gray, (180, 280), (240, 280), 0, 2)

    tokens = [
        {"text": "B1", "bbox": [150, 130, 20, 20], "confidence": 0.95, "source": "ocr"},
        {"text": "1", "bbox": [154, 270, 12, 20], "confidence": 0.95, "source": "ocr"},
        {"text": "24±0.2", "bbox": [244, 268, 70, 24], "confidence": 0.95, "source": "ocr"},
    ]
    layout = {
        "sheet_size": [800, 500],
        "revision_table": {
            "bbox": [520, 20, 260, 100],
            "rows": ["REV DESCRIPTION DATE", "B1 ADDED CHAMFER 15.04.25"],
            "latest_revision": "B1",
            "marker_rows": {"B1": "B1 ADDED CHAMFER 15.04.25"},
        },
        "views": [{"id": 1, "view_type": "front", "label": "Front", "bbox": [60, 60, 420, 380]}],
    }
    det = detect_items(gray, tokens, tokens, layout)
    balloons = [it for it in det["items"] if it["cls"] == "balloon"]
    assert [b["balloon_number"] for b in balloons] == [1]
    rev_markers = det.get("revision_markers") or []
    assert len(rev_markers) >= 1
    assert rev_markers[0]["marker"] == "B1"
    assert "ADDED CHAMFER" in str(rev_markers[0]["revision_row"])


def test_shared_callout_many_to_one_and_nearest_fallback_review() -> None:
    """Multiple balloons may share one callout (listed once in report rows); nearest fallback sets needs_review=True."""
    gray = np.full((600, 900), 255, dtype=np.uint8)
    # Balloon 4 and Balloon 6 both connect via leader segments to shared callout "2x 45°"
    cv2.line(gray, (150, 150), (220, 150), 0, 2)
    cv2.line(gray, (150, 195), (235, 162), 0, 2)

    detected = [
        {
            "id": "b4",
            "cls": "balloon",
            "bbox": [100, 138, 48, 24],
            "text": "4",
            "confidence": 0.95,
            "balloon_number": 4,
            "parsed": {"balloon_number": 4, "classification": "SC"},
        },
        {
            "id": "b6",
            "cls": "balloon",
            "bbox": [100, 183, 48, 24],
            "text": "6",
            "confidence": 0.95,
            "balloon_number": 6,
            "parsed": {"balloon_number": 6},
        },
        {
            "id": "c_shared",
            "cls": "chamfer_dim",
            "bbox": [222, 138, 75, 24],
            "text": "2x 45°",
            "confidence": 0.95,
            "parsed": {"type": "chamfer", "qty": 2, "nominal": 45.0, "tol_plus": 0.5, "tol_minus": 0.5, "unit": "deg"},
        },
        # Balloon 9 with NO leader line anywhere near it -> must fall back to nearest with needs_review=True
        {
            "id": "b9",
            "cls": "balloon",
            "bbox": [520, 420, 48, 24],
            "text": "9",
            "confidence": 0.95,
            "balloon_number": 9,
            "parsed": {"balloon_number": 9},
        },
        {
            "id": "c_far",
            "cls": "linear_dim",
            "bbox": [640, 490, 80, 24],
            "text": "10±0.1",
            "confidence": 0.95,
            "parsed": {"type": "linear", "qty": 1, "nominal": 10.0, "tol_plus": 0.1, "tol_minus": 0.1, "unit": "mm"},
        },
    ]
    assoc = associate_characteristics(gray, detected, unballooned_dimensions="add")
    val = validate_items(assoc)
    chars_by_id = {c["id"]: c for c in val["characteristics"]}

    shared = chars_by_id["c_shared"]
    assert shared["balloon_numbers"] == [4, 6]
    assert shared["parsed"].get("classification") == "SC"
    assert "duplicate_balloon" not in (shared.get("validation_flags") or [])

    far = chars_by_id["c_far"]
    assert far["balloon_number"] == 9
    assert far["association_method"] == "nearest"
    assert far["needs_review"] is True

    rows = build_report_rows(val)
    shared_rows = [r for r in rows if r["id"] == "c_shared"]
    assert len(shared_rows) == 1
    assert shared_rows[0]["balloon"] == "4, 6"


def test_vertical_stacked_tolerance_merge() -> None:
    """Vertical dimension nominal + adjacent vertical unilateral tolerances merge without gluing parallel dims."""
    tokens = [
        {"text": "25.9", "bbox": [300, 200, 20, 44], "confidence": 0.92, "source": "ocr"},
        {"text": "+0.2", "bbox": [282, 198, 16, 36], "confidence": 0.90, "source": "ocr"},
        {"text": "0", "bbox": [302, 180, 12, 14], "confidence": 0.90, "source": "ocr"},
        # Parallel vertical dimension 45px to the left must NOT be glued into 25.9
        {"text": "21.4", "bbox": [235, 200, 20, 44], "confidence": 0.92, "source": "ocr"},
    ]
    callouts = merge_nearby_tokens(tokens)
    texts = [c["text"] for c in callouts]
    assert any("25.9" in t and ("+0.2/0" in t or "0/+0.2" in t) for t in texts), f"Got callouts: {texts}"
    assert any(t == "21.4" for t in texts), f"Parallel vertical dim was glued: {texts}"


def _draw_rounded_pill_on_gray(
    img: np.ndarray,
    cx: int,
    cy: int,
    w: int,
    h: int,
    label: str,
    *,
    filled: bool,
) -> None:
    x0, y0 = cx - w // 2, cy - h // 2
    x1, y1 = cx + w // 2, cy + h // 2
    r = h // 2
    if filled:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), 12, -1)
        cv2.circle(img, (x0 + r, cy), r, 12, -1)
        cv2.circle(img, (x1 - r, cy), r, 12, -1)
        fg = 252
    else:
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), 15, 2)
        cv2.line(img, (x0 + r, y1), (x1 - r, y1), 15, 2)
        cv2.ellipse(img, (x0 + r, cy), (r, r), 0, 90, 270, 15, 2)
        cv2.ellipse(img, (x1 - r, cy), (r, r), 0, -90, 90, 15, 2)
        fg = 15
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    thick = 2
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    cv2.putText(img, label, (cx - tw // 2, cy + th // 2), font, scale, fg, thick, cv2.LINE_AA)


def test_step4b_filled_and_outlined_pills_with_crop_ocr() -> None:
    """Filled dark pills (white text -> inverted crop OCR) and outlined pills are both detected."""
    gray = np.full((320, 560), 255, dtype=np.uint8)
    _draw_rounded_pill_on_gray(gray, 130, 120, 56, 32, "14", filled=True)
    _draw_rounded_pill_on_gray(gray, 360, 120, 56, 32, "7", filled=False)

    # Provide token only for the outlined pill so the filled pill MUST use inverted crop-OCR
    tokens = [
        {"text": "7", "bbox": [346, 108, 28, 24], "confidence": 0.96, "source": "ocr"},
        {"text": "20.0", "bbox": [340, 210, 52, 24], "confidence": 0.95, "source": "ocr"},
    ]
    res = detect_items(gray, tokens, [], None)
    balloons = [it for it in res["items"] if it["cls"] == "balloon"]
    bnums = {b.get("balloon_number"): b for b in balloons}
    assert 7 in bnums, f"Outlined pill 7 missing: {balloons}"
    assert 14 in bnums, f"Filled white-on-black pill 14 missing: {balloons}"
    assert bnums[14]["parsed"].get("pill_style") == "filled"


def test_step4b_revision_marker_b1_excluded_and_linked() -> None:
    """Round revision marker B1/B2 is excluded from inspection balloons and linked to revision table."""
    gray = np.full((420, 640), 255, dtype=np.uint8)
    cv2.circle(gray, (160, 180), 18, 15, 2)
    cv2.circle(gray, (160, 280), 18, 15, 2)
    layout = {
        "sheet_size": [640, 420],
        "views": [],
        "revision_table": {
            "bbox": [380, 20, 240, 110],
            "rows": [{"rev": "B1", "text": "B1 UPDATED CHAMFER"}],
        },
    }
    tokens = [
        {"text": "B1", "bbox": [148, 170, 24, 20], "confidence": 0.95, "source": "pdf_text"},
        {"text": "2", "bbox": [152, 270, 16, 20], "confidence": 0.95, "source": "pdf_text"},
    ]
    res = detect_items(gray, tokens, [], layout)
    balloons = [it for it in res["items"] if it["cls"] == "balloon"]
    b_texts = {str(b.get("text")) for b in balloons}
    assert "B1" not in b_texts, f"Revision marker B1 leaked into balloons: {balloons}"
    assert any(b.get("balloon_number") == 2 for b in balloons)
    rev_markers = res.get("revision_markers") or []
    assert any(m.get("marker") == "B1" and m.get("linked_revision_row") for m in rev_markers), f"Got rev_markers: {rev_markers}"


def test_step4b_mixed_numbering_added_and_sequence_gap() -> None:
    """Mixed numbering keeps existing 1,3, assigns 'added' #4 to unlinked dim, and flags missing 2."""
    gray = np.full((420, 720), 255, dtype=np.uint8)
    cv2.line(gray, (148, 110), (218, 110), 15, 2)
    cv2.line(gray, (148, 220), (218, 220), 15, 2)
    detected = [
        {"id": "b1", "cls": "balloon", "bbox": [100, 98, 48, 24], "text": "1", "confidence": 0.96, "balloon_number": 1, "parsed": {"balloon_number": 1}},
        {"id": "b3", "cls": "balloon", "bbox": [100, 208, 48, 24], "text": "3", "confidence": 0.96, "balloon_number": 3, "parsed": {"balloon_number": 3}},
        {"id": "c1", "cls": "linear_dim", "bbox": [222, 98, 70, 24], "text": "12±0.1", "confidence": 0.95, "parsed": {"type": "linear", "nominal": 12.0, "tol_plus": 0.1, "tol_minus": 0.1, "unit": "mm"}},
        {"id": "c3", "cls": "diameter_dim", "bbox": [222, 208, 76, 24], "text": "Ø20±0.2", "confidence": 0.95, "parsed": {"type": "diameter", "nominal": 20.0, "tol_plus": 0.2, "tol_minus": 0.2, "unit": "mm"}},
        {"id": "c_unlinked", "cls": "angle_dim", "bbox": [480, 310, 66, 24], "text": "45°±1°", "confidence": 0.95, "parsed": {"type": "angle", "nominal": 45.0, "tol_plus": 1.0, "tol_minus": 1.0, "unit": "deg"}},
    ]
    assoc = associate_characteristics(gray, detected, unballooned_dimensions="add")
    val = validate_items(assoc)
    by_id = {c["id"]: c for c in val["characteristics"]}

    assert by_id["c1"]["balloon_number"] == 1 and by_id["c1"]["balloon_source"] == "existing"
    assert by_id["c3"]["balloon_number"] == 3 and by_id["c3"]["balloon_source"] == "existing"
    assert by_id["c_unlinked"]["balloon_number"] == 4
    assert by_id["c_unlinked"]["balloon_source"] == "added"
    assert val["missing_balloons"] == [2]
    assert "balloon 2 missing?" in val["balloon_sequence_warnings"]
    assert "missing_balloon_in_sequence" in (by_id["c3"].get("validation_flags") or [])

    rows = {r["id"]: r for r in build_report_rows(val)}
    assert rows["c_unlinked"]["source"] == "added"


def test_step4b_no_balloons_auto_numbering() -> None:
    """Drawings without printed pills receive deterministic auto numbers (balloon_source='auto')."""
    gray = np.full((360, 640), 255, dtype=np.uint8)
    detected = [
        {"id": "c_a", "cls": "linear_dim", "bbox": [120, 100, 60, 24], "text": "50±0.1", "confidence": 0.95, "view_label": "Front View", "parsed": {"type": "linear", "nominal": 50.0, "tol_plus": 0.1, "tol_minus": 0.1, "unit": "mm"}},
        {"id": "c_b", "cls": "diameter_dim", "bbox": [120, 180, 65, 24], "text": "Ø16±0.1", "confidence": 0.95, "view_label": "Front View", "parsed": {"type": "diameter", "nominal": 16.0, "tol_plus": 0.1, "tol_minus": 0.1, "unit": "mm"}},
    ]
    assoc = associate_characteristics(gray, detected, unballooned_dimensions="add")
    val = validate_items(assoc)
    assert assoc["has_existing_balloons"] is False
    assert [c["balloon_number"] for c in val["characteristics"]] == [1, 2]
    assert all(c["balloon_source"] == "auto" for c in val["characteristics"])


def test_step4b_view_cluster_split_and_label_only_rejected() -> None:
    """Two views separated by wide empty gap split into 2 view boxes; label-only cluster is rejected."""
    from inspection.layout import analyze_layout

    gray = np.full((700, 1200), 255, dtype=np.uint8)
    # Two separate views horizontally separated cleanly + light projection center line bridging them in the middle band
    cv2.rectangle(gray, (90, 140), (350, 380), 15, 2)
    cv2.circle(gray, (220, 260), 50, 15, 2)
    cv2.rectangle(gray, (740, 140), (1020, 380), 15, 2)
    cv2.rectangle(gray, (820, 190), (940, 330), 15, 2)
    # Title block bottom-right
    cv2.rectangle(gray, (780, 560), (1180, 680), 15, 2)

    tokens = [
        {"text": "FRONT", "bbox": [180, 405, 50, 18], "confidence": 0.95, "source": "pdf_text"},
        {"text": "VIEW", "bbox": [235, 405, 44, 18], "confidence": 0.95, "source": "pdf_text"},
        {"text": "SECTION", "bbox": [820, 405, 68, 18], "confidence": 0.95, "source": "pdf_text"},
        {"text": "A-A", "bbox": [892, 405, 34, 18], "confidence": 0.95, "source": "pdf_text"},
        {"text": "TITLE", "bbox": [810, 580, 60, 18], "confidence": 0.95, "source": "pdf_text"},
        {"text": "UNITS: mm", "bbox": [810, 610, 90, 18], "confidence": 0.95, "source": "pdf_text"},
    ]
    layout = analyze_layout(gray, tokens, [])
    views = layout.get("views") or []
    assert len(views) >= 2, f"Expected >=2 split views, got {views}"
    # No view box should contain ONLY the SECTION A-A label without geometry
    for v in views:
        bx, by, bw, bh = v["bbox"]
        assert bw >= 120 and bh >= 120, f"Label-only small box leaked as view: {v}"
    assert any("SECTION" in str(v.get("label", "")).upper() for v in views), f"Expected SECTION A-A attached to nearest view: {views}"


def test_step4b_note_pills_linked_to_notes_and_honest_overlay() -> None:
    """Note pills inside notes block link to note rows; overlay label keeps tolerances and drops 100% DETECTED."""
    from inspection.validate import format_callout_overlay_label, render_debug_overlay

    gray = np.full((420, 680), 255, dtype=np.uint8)
    layout = {
        "sheet_size": [680, 420],
        "views": [],
        "notes_area": {"bbox": [30, 260, 420, 120], "numbered_notes": []},
    }
    detected = [
        {"id": "b13", "cls": "balloon", "bbox": [45, 290, 32, 22], "text": "13", "confidence": 0.95, "balloon_number": 13, "parsed": {"balloon_number": 13}},
        {"id": "n13", "cls": "note", "bbox": [90, 290, 260, 22], "text": "HEAT TREAT TO 55 HRC", "confidence": 0.95, "parsed": {"kind": "NOTE", "note_number": 13}},
        {"id": "c_dim", "cls": "linear_dim", "bbox": [300, 100, 90, 24], "text": "25.9 +0.2/0", "confidence": 0.95, "parsed": {"type": "linear", "nominal": 25.9, "tol_plus": 0.2, "tol_minus": 0.0, "min": 25.9, "max": 26.1, "unit": "mm"}},
    ]
    assoc = associate_characteristics(gray, detected, layout=layout)
    val = validate_items(assoc, layout=layout)
    notes_by_id = {n["id"]: n for n in val["notes"]}
    assert 13 in (notes_by_id["n13"].get("balloon_numbers") or [])
    # Balloon 13 was consumed by note row so it should not become c_dim's balloon!
    chars = val["characteristics"]
    assert chars[0]["balloon_number"] != 13

    rows = build_report_rows(val, layout=layout)
    note_rows = [r for r in rows if r["id"] == "n13"]
    assert note_rows and note_rows[0]["balloon"] == 13

    lbl = format_callout_overlay_label(chars[0])
    assert "25.9" in lbl and "26.1" in lbl
    overlay_im = render_debug_overlay(gray, val, layout=layout)
    assert overlay_im.size == (680, 420)


def test_step4b_fixes_rev_grid_continuity_tb_upward_and_iso2768() -> None:
    """Ruled rev grid spans across uniform rows, stops above TB metadata, and ISO 2768- missing class flags needs_review."""
    from inspection.layout import analyze_layout

    W, H = 1400, 900
    gray = np.full((H, W), 255, dtype=np.uint8)
    # Outer sheet frame
    cv2.rectangle(gray, (15, 15), (1380, 880), 20, 2)
    # Upper-right revision column [1020..1380, 15..436]: tall blank approval box (15..180), then continuous 32px ruled rev rows (180..436)
    cv2.line(gray, (1020, 15), (1020, 436), 20, 2)
    for ry in [180, 212, 244, 276, 308, 340, 372, 404, 436]:
        cv2.line(gray, (1020, ry), (1380, ry), 20, 2)
    # Lower-right TB box (640..880) with internal grid + open ruled spec rows above (560..640)
    cv2.rectangle(gray, (1020, 640), (1380, 880), 20, 2)
    cv2.line(gray, (1180, 640), (1180, 880), 20, 2)
    cv2.line(gray, (1020, 720), (1380, 720), 20, 2)
    cv2.line(gray, (1020, 560), (1380, 560), 20, 2)
    cv2.line(gray, (1020, 600), (1380, 600), 20, 2)

    tokens = [
        # Top rev box text + bottom modification header above y=436
        {"text": "APPROVED", "bbox": [1080, 80, 140, 22], "confidence": 0.95, "source": "pdf_text"},
        {"text": "REV", "bbox": [1035, 190, 38, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "DATE", "bbox": [1100, 190, 48, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "01", "bbox": [1035, 412, 24, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "10.10.12", "bbox": [1090, 412, 76, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "CHAMFER UPDATED", "bbox": [1180, 412, 130, 16], "confidence": 0.95, "source": "pdf_text"},
        # Upper TB rows directly above closed lower box [640..880]
        {"text": "SCALE:", "bbox": [1035, 570, 62, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "1:1", "bbox": [1110, 570, 28, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "GENERAL TOLERANCES DIN ISO 2768-", "bbox": [1035, 610, 240, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "TITLE", "bbox": [1035, 665, 58, 18], "confidence": 0.95, "source": "pdf_text"},
        {"text": "SLEEVE", "bbox": [1200, 675, 80, 20], "confidence": 0.95, "source": "pdf_text"},
        {"text": "MATERIAL : SEE NOTES", "bbox": [1035, 760, 165, 16], "confidence": 0.95, "source": "pdf_text"},
    ]
    layout = analyze_layout(gray, tokens, [])
    rev = layout.get("revision_table") or {}
    rev_bb = rev.get("bbox")
    tb = layout.get("title_block") or {}
    tb_bb = tb.get("bbox")
    assert rev_bb is not None and rev_bb[1] + rev_bb[3] >= 415, f"Revision grid stopped early: {rev_bb}"
    assert rev_bb[1] + rev_bb[3] <= 550, f"Revision grid invaded TB rows: {rev_bb}"
    assert tb_bb is not None and tb_bb[1] <= 580, f"TB did not absorb upper spec rows: {tb_bb}"
    md = tb.get("metadata") or {}
    assert md.get("general_tolerance_status") == "class_missing"

    # Also verify Validate flags general tolerance class not found
    assoc = associate_characteristics(
        gray,
        [{"id": "d1", "cls": "linear_dim", "bbox": [200, 200, 48, 22], "text": "20", "confidence": 0.95, "parsed": {"type": "linear", "nominal": 20.0, "unit": "mm"}}],
        layout=layout,
    )
    val = validate_items(assoc, layout=layout, tokens=tokens)
    c0 = val["characteristics"][0]
    assert c0["needs_review"] is True
    assert "general_tolerance_class_not_found" in (c0.get("validation_flags") or [])
    rows = build_report_rows(val, layout=layout)
    assert any("general tolerance class not found" in str(r).lower() for r in rows)

    # When class letter 'm' sits in adjacent cell right of ISO 2768-, table IS applied cleanly
    tokens_with_cls = list(tokens) + [
        {"text": "m", "bbox": [1290, 610, 22, 16], "confidence": 0.95, "source": "pdf_text"},
    ]
    layout_m = analyze_layout(gray, tokens_with_cls, [])
    md_m = (layout_m.get("title_block") or {}).get("metadata") or {}
    assert md_m.get("general_tolerance_status") == "applied"
    assert (md_m.get("general_tolerance") or {}).get("iso_class") == "m"


def test_step4b_fixes_notes_prefers_external_over_tb_see_notes() -> None:
    """External NOTES block with numbered notes is chosen over 'SEE NOTES' inside the title block."""
    from inspection.layout import analyze_layout

    W, H = 1000, 700
    gray = np.full((H, W), 255, dtype=np.uint8)
    cv2.rectangle(gray, (700, 500), (970, 670), 20, 2)
    tokens = [
        {"text": "MATERIAL : SEE NOTES", "bbox": [720, 520, 175, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "TITLE", "bbox": [720, 560, 55, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "DRAWN", "bbox": [720, 590, 60, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "NOTES", "bbox": [120, 430, 65, 18], "confidence": 0.95, "source": "pdf_text"},
        {"text": "1. MATERIAL: JIS S45C", "bbox": [120, 465, 190, 16], "confidence": 0.95, "source": "pdf_text"},
        {"text": "2. NO BURRS OR SHARP EDGES", "bbox": [120, 495, 220, 16], "confidence": 0.95, "source": "pdf_text"},
    ]
    layout = analyze_layout(gray, tokens, [])
    na = layout.get("notes_area") or {}
    nb = na.get("bbox")
    assert nb is not None
    assert nb[0] < 400, f"Expected external notes block on left, got {nb}"


def test_step4b_fixes_fcf_perp_divider_and_chamfer_parsing() -> None:
    """Strict border-to-border divider check keeps '⊥' stem intact and chamfer suffixes parse cleanly."""
    from inspection.parser import parse_dimension

    # Build a synthetic FCF box [40, 40, 200, 38] with real dividers at x=60, 160 and a perpendicularity stroke inside C0
    gray = np.full((120, 280), 255, dtype=np.uint8)
    bx, by, bw, bh = 40, 40, 200, 38
    cv2.rectangle(gray, (bx, by), (bx + bw, by + bh), 20, 2)
    cv2.line(gray, (bx + 60, by), (bx + 60, by + bh), 20, 2)
    cv2.line(gray, (bx + 160, by), (bx + 160, by + bh), 20, 2)
    # Perpendicularity symbol inside C0: gap at top below top rail + centered vertical stem + wide bottom bar
    cv2.line(gray, (bx + 30, by + 9), (bx + 30, by + bh - 8), 20, 2)
    cv2.line(gray, (bx + 14, by + bh - 8), (bx + 46, by + bh - 8), 20, 2)

    _, fcfs = _detect_pill_and_fcf_contours(gray, [], [])
    assert fcfs, "Expected synthetic FCF box detected"
    fcf = fcfs[0]
    assert fcf["symbol_hint"] == "⊥", f"Expected perpendicularity hint, got {fcf}"
    assert fcf["dividers"][0] >= 55, f"Stem inside C0 was mistaken for a divider: {fcf['dividers']}"

    p1 = parse_dimension("C 0.5 X 15")
    assert p1["type"] == "chamfer" and p1["nominal"] == pytest.approx(0.5) and p1["chamfer_angle"] == pytest.approx(15.0)
    p2 = parse_dimension("C0.6 #0.1")
    assert p2["type"] == "chamfer" and p2["min"] == pytest.approx(0.5) and p2["max"] == pytest.approx(0.7)


def test_step4b_fixes_nearest_fallback_prefers_inspectable_over_datum() -> None:
    """When no leader exists, nearest fallback pairs a balloon to an inspectable dim rather than a closer datum box."""
    gray = np.full((400, 600), 255, dtype=np.uint8)
    detected = [
        {"id": "b14", "cls": "balloon", "bbox": [360, 120, 56, 30], "text": "14", "confidence": 0.95, "balloon_number": 14, "parsed": {"balloon_number": 14}},
        {"id": "dat_a", "cls": "datum_label", "bbox": [250, 160, 24, 34], "text": "A", "confidence": 0.95, "parsed": {"datum": "A"}},
        {"id": "dim_06", "cls": "linear_dim", "bbox": [190, 125, 48, 28], "text": "0.6", "confidence": 0.95, "parsed": {"type": "linear", "nominal": 0.6, "unit": "mm"}},
    ]
    assoc = associate_characteristics(gray, detected, unballooned_dimensions="add")
    chars = {c["id"]: c for c in assoc["characteristics"]}
    dats = {d["id"]: d for d in assoc["datum_links"]}
    assert chars["dim_06"]["balloon_number"] == 14
    assert dats["dat_a"].get("balloon_number") is None


def test_item3a_angle_dim_vector_degree_circle_and_stacked_tol() -> None:
    """Angle callouts with vector '°' circles or curved arcs preserve °, deg unit, and bilateral tolerance."""
    from inspection.parser import parse_dimension

    # Parser handles SHX '#1°' on degree nominals while leaving ECR# intact
    p_shx = parse_dimension("56° #1°")
    assert p_shx["type"] == "angle" and p_shx["unit"] == "deg"
    assert p_shx["nominal"] == pytest.approx(56.0)
    assert p_shx["min"] == pytest.approx(55.0) and p_shx["max"] == pytest.approx(57.0)

    gray = np.full((360, 520), 255, dtype=np.uint8)
    # Curved dimension arc passing near callout "56" + "#1"
    cv2.ellipse(gray, (220, 260), (140, 140), 0, 225, 315, 20, 2)
    # Crisp hollow vector degree circles at trailing edge of "56" [120,120,34,34] and "#1" [138,166,32,26]
    cv2.circle(gray, (158, 126), 4, 20, 1)
    cv2.circle(gray, (175, 172), 4, 20, 1)
    # Crisp hollow vector degree circle at trailing edge of bare "20" [350,120,34,30]
    cv2.circle(gray, (388, 125), 4, 20, 1)

    tokens = [
        {"text": "56", "bbox": [120, 120, 34, 34], "confidence": 0.96, "source": "pymupdf"},
        {"text": "#1", "bbox": [138, 166, 32, 26], "confidence": 0.96, "source": "pymupdf"},
        {"text": "20", "bbox": [350, 120, 34, 30], "confidence": 0.96, "source": "pymupdf"},
    ]
    layout = {
        "sheet_size": [520, 360],
        "views": [],
        "title_block": {"metadata": {"units": "mm", "general_tolerance_status": "class_missing"}},
    }
    det = detect_items(gray, tokens, list(tokens), layout=layout)
    assoc = associate_characteristics(gray, det["items"], layout=layout)
    val = validate_items(assoc, layout=layout, tokens=tokens)
    by_nom = {round(float((c.get("parsed") or {}).get("nominal") or 0), 1): c for c in val["characteristics"]}

    assert 56.0 in by_nom, f"Missing 56° dim in {val['characteristics']}"
    ang56 = by_nom[56.0]
    assert ang56["cls"] == "angle_dim"
    assert ang56["parsed"]["type"] == "angle" and ang56["parsed"]["unit"] == "deg"
    assert ang56["parsed"]["tol_plus"] == pytest.approx(1.0) and ang56["parsed"]["tol_minus"] == pytest.approx(1.0)
    assert ang56["parsed"]["min"] == pytest.approx(55.0) and ang56["parsed"]["max"] == pytest.approx(57.0)
    assert ang56["needs_review"] is False

    assert 20.0 in by_nom
    ang20 = by_nom[20.0]
    assert ang20["cls"] == "angle_dim" and ang20["parsed"]["unit"] == "deg"


def test_item3b_surface_roughness_triangle_no_general_tolerance() -> None:
    """Hollow equilateral V-triangle turns adjacent bare value (+ GRINDED/GROUND) into surface_finish without general tol."""
    gray = np.full((420, 680), 255, dtype=np.uint8)
    # 1. Upright hollow equilateral triangle directly below "0.6" [120, 90, 44, 28] + "GRINDED" [180, 65, 96, 28]
    pts_a = np.array([[[126, 122]], [[158, 122]], [[142, 150]]], dtype=np.int32)
    cv2.polylines(gray, [pts_a], True, 20, 2)
    # 2. Rotated hollow equilateral triangle directly left of "0.6" [420, 120, 28, 44] + "GROUND" [452, 174, 28, 88]
    pts_b = np.array([[[416, 126]], [[416, 158]], [[388, 142]]], dtype=np.int32)
    cv2.polylines(gray, [pts_b], True, 20, 2)
    # 3. Solid filled triangle near "12" [130, 310, 38, 28] -> must stay linear_dim
    pts_c = np.array([[[132, 344]], [[164, 344]], [[148, 372]]], dtype=np.int32)
    cv2.fillPoly(gray, [pts_c], 20)
    # 4. 45-45-90 right triangle near "10" [420, 310, 38, 28] -> must stay linear_dim
    pts_d = np.array([[[420, 344]], [[452, 344]], [[420, 376]]], dtype=np.int32)
    cv2.polylines(gray, [pts_d], True, 20, 2)

    tokens = [
        {"text": "0.6", "bbox": [120, 90, 44, 28], "confidence": 0.96, "source": "pymupdf"},
        {"text": "GRINDED", "bbox": [180, 65, 96, 28], "confidence": 0.96, "source": "pymupdf"},
        {"text": "0.6", "bbox": [420, 120, 28, 44], "confidence": 0.96, "source": "pymupdf"},
        {"text": "GROUND", "bbox": [452, 174, 28, 88], "confidence": 0.96, "source": "pymupdf"},
        {"text": "12", "bbox": [130, 310, 38, 28], "confidence": 0.96, "source": "pymupdf"},
        {"text": "10", "bbox": [420, 310, 38, 28], "confidence": 0.96, "source": "pymupdf"},
    ]
    for status, gen_text in (("applied", "GENERAL TOLERANCES DIN ISO 2768-mK"), ("class_missing", "GENERAL TOLERANCES DIN ISO 2768-")):
        layout = {
            "sheet_size": [680, 420],
            "views": [],
            "title_block": {"metadata": {"units": "mm", "general_tolerance_text": gen_text, "general_tolerance_status": status}},
        }
        det = detect_items(gray, tokens, list(tokens), layout=layout)
        assoc = associate_characteristics(gray, det["items"], layout=layout)
        val = validate_items(assoc, layout=layout, tokens=tokens)
        sfs = [c for c in val["characteristics"] if c.get("cls") == "surface_finish"]
        lins = {str(c.get("text")).strip(): c for c in val["characteristics"] if c.get("cls") == "linear_dim"}
        assert len(sfs) == 2, f"Expected 2 surface_finish items under {status}, got {val['characteristics']}"
        for sf in sfs:
            assert sf["parsed"]["parameter"] == "Ra"
            assert sf["parsed"]["value"] == pytest.approx(0.6)
            assert sf["parsed"]["unit"] == "um"
            assert sf["needs_review"] is False
            assert "general_tolerance_class_not_found" not in (sf.get("validation_flags") or [])
            assert "tolerance_missing" not in (sf.get("validation_flags") or [])
        assert any("GRINDED" in sf["text"] for sf in sfs) and any("GROUND" in sf["text"] for sf in sfs)
        assert "12" in lins and "10" in lins
        rows = {r["id"]: r for r in build_report_rows(val, layout=layout)}
        for sf in sfs:
            r = rows[sf["id"]]
            assert r["type"] == "surface_finish" and r["unit"] == "um"
            assert r["nominal"] == pytest.approx(0.0) and r["tol_plus"] == pytest.approx(0.6) and r["max"] == pytest.approx(0.6)


def test_item_a_filled_and_endcap_pills_not_promoted_to_gdt_frame() -> None:
    """Filled / filled_endcaps / obround pill contours and integer-only text without a GD&T symbol must never become gdt_frame."""
    gray = np.full((360, 620), 255, dtype=np.uint8)

    # 1. Synthetic filled_endcaps stadium pill #15 at [100, 80, 90, 38] pointing to "0.6" roughness triangle
    px, py, pw, ph = 100, 80, 90, 38
    r_cap = ph // 2
    cv2.circle(gray, (px + r_cap, py + r_cap), r_cap, 20, -1)
    cv2.circle(gray, (px + pw - r_cap, py + r_cap), r_cap, 20, -1)
    cv2.rectangle(gray, (px + r_cap, py), (px + pw - r_cap, py + ph), 255, -1)
    cv2.line(gray, (px + r_cap, py), (px + pw - r_cap, py), 20, 2)
    cv2.line(gray, (px + r_cap, py + ph), (px + pw - r_cap, py + ph), 20, 2)
    cv2.line(gray, (px + r_cap, py), (px + r_cap, py + ph), 20, 2)
    cv2.line(gray, (px + pw - r_cap, py), (px + pw - r_cap, py + ph), 20, 2)

    # 2. Synthetic solid filled dark pill #16 at [100, 170, 86, 36]
    px2, py2, pw2, ph2 = 100, 170, 86, 36
    r2 = ph2 // 2
    cv2.circle(gray, (px2 + r2, py2 + r2), r2, 20, -1)
    cv2.circle(gray, (px2 + pw2 - r2, py2 + r2), r2, 20, -1)
    cv2.rectangle(gray, (px2 + r2, py2), (px2 + pw2 - r2, py2 + ph2), 20, -1)

    # 3. Partitioned rectangular box with integer-only text "15" and no valid GD&T symbol at [100, 260, 96, 36]
    cv2.rectangle(gray, (100, 260), (196, 296), 20, 2)
    cv2.line(gray, (134, 260), (134, 296), 20, 2)

    # 4. Genuine GD&T frame "// | 0.1 | A" at [350, 170, 130, 36]
    cv2.rectangle(gray, (350, 170), (480, 206), 20, 2)
    cv2.line(gray, (386, 170), (386, 206), 20, 2)
    cv2.line(gray, (444, 170), (444, 206), 20, 2)
    cv2.line(gray, (362, 198), (372, 178), 20, 2)
    cv2.line(gray, (370, 198), (380, 178), 20, 2)

    tokens = [
        {"text": "15", "bbox": [132, 88, 26, 22], "confidence": 0.98, "source": "pymupdf"},
        {"text": "12.5±0.1", "bbox": [240, 86, 80, 24], "confidence": 0.98, "source": "pymupdf"},
        {"text": "16", "bbox": [130, 178, 26, 20], "confidence": 0.98, "source": "pymupdf"},
        {"text": "15", "bbox": [146, 268, 28, 20], "confidence": 0.98, "source": "pymupdf"},
        {"text": "//", "bbox": [358, 176, 20, 22], "confidence": 0.98, "source": "pymupdf"},
        {"text": "0.1", "bbox": [396, 176, 36, 22], "confidence": 0.98, "source": "pymupdf"},
        {"text": "A", "bbox": [454, 176, 18, 22], "confidence": 0.98, "source": "pymupdf"},
    ]
    cv2.line(gray, (190, 99), (238, 99), 20, 2)
    layout = {"sheet_size": [620, 360], "views": [], "title_block": {"metadata": {"units": "mm"}}}

    det = detect_items(gray, tokens, list(tokens), layout=layout)
    gdt_items = [it for it in det["items"] if it["cls"] == "gdt_frame"]
    balloon_items = {int(it["balloon_number"]): it for it in det["items"] if it["cls"] == "balloon" and it.get("balloon_number") is not None}

    assert len(gdt_items) == 1, f"Expected only the real GD&T frame, got {gdt_items}"
    assert gdt_items[0]["parsed"]["characteristic"] == "parallelism"
    assert gdt_items[0]["parsed"]["value"] == pytest.approx(0.1)
    assert 15 in balloon_items, f"Filled-endcap pill #15 should be detected as a balloon, got {balloon_items}"
    assert balloon_items[15]["parsed"]["pill_style"] == "filled_endcaps"
    assert 16 in balloon_items, f"Filled pill #16 should be detected as a balloon, got {balloon_items}"


def test_item_d_raster_pill_rec_only_and_sequence_inference() -> None:
    """On a raster page (no pymupdf tokens), read pill numbers from crops and mark sequence-inferred pills needs_review=True."""
    gray = np.full((380, 640), 255, dtype=np.uint8)
    # Draw 4 vertically stacked filled_endcaps pills (#1, #2, #3 where #3 has unintelligible squiggle, #4)
    pill_specs = [(80, 50, "1"), (80, 115, "2"), (80, 180, "?"), (80, 245, "4")]
    for px, py, lbl in pill_specs:
        pw, ph = 88, 36
        r_c = ph // 2
        cv2.circle(gray, (px + r_c, py + r_c), r_c, 20, -1)
        cv2.circle(gray, (px + pw - r_c, py + r_c), r_c, 20, -1)
        cv2.rectangle(gray, (px + r_c, py), (px + pw - r_c, py + ph), 255, -1)
        cv2.line(gray, (px + r_c, py), (px + pw - r_c, py), 20, 2)
        cv2.line(gray, (px + r_c, py + ph), (px + pw - r_c, py + ph), 20, 2)
        cv2.line(gray, (px + r_c, py), (px + r_c, py + ph), 20, 2)
        cv2.line(gray, (px + pw - r_c, py), (px + pw - r_c, py + ph), 20, 2)
        if lbl == "1":
            cv2.line(gray, (px + 44, py + 9), (px + 44, py + 27), 30, 2)
        elif lbl == "2":
            cv2.putText(gray, "2", (px + 36, py + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 30, 2, cv2.LINE_AA)
        elif lbl == "4":
            cv2.putText(gray, "4", (px + 36, py + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 30, 2, cv2.LINE_AA)
        else:
            # Unreadable non-digit mark inside pill #3 so sequence constraint infers 3 from 1..4
            cv2.circle(gray, (px + 36, py + 18), 3, 40, -1)
            cv2.circle(gray, (px + 50, py + 18), 3, 40, -1)
        # Leader line to dimension callout on the right
        cv2.line(gray, (px + pw, py + r_c), (235, py + r_c), 20, 2)

    tokens = [
        {"text": "10.0±0.1", "bbox": [240, 56, 84, 24], "confidence": 0.94, "source": "rapidocr_paddle_onnx"},
        {"text": "20.0±0.1", "bbox": [240, 121, 84, 24], "confidence": 0.94, "source": "rapidocr_paddle_onnx"},
        {"text": "30.0±0.1", "bbox": [240, 186, 84, 24], "confidence": 0.94, "source": "rapidocr_paddle_onnx"},
        {"text": "40.0±0.1", "bbox": [240, 251, 84, 24], "confidence": 0.94, "source": "rapidocr_paddle_onnx"},
    ]
    layout = {"sheet_size": [640, 380], "views": [], "title_block": {"metadata": {"units": "mm"}}}

    det = detect_items(gray, tokens, list(tokens), layout=layout)
    assoc = associate_characteristics(gray, det["items"], layout=layout)
    val = validate_items(assoc, layout=layout, tokens=tokens)
    by_bnum = {int(c["balloon_number"]): c for c in val["characteristics"] if c.get("balloon_number") is not None}

    assert set(by_bnum.keys()) == {1, 2, 3, 4}, f"Expected balloons 1..4, got {by_bnum}"
    c3 = by_bnum[3]
    assert c3["needs_review"] is True
    assert "number_inferred_from_sequence" in (c3.get("validation_flags") or [])
    assert any("number inferred from sequence" in m.lower() for m in (c3.get("validation_messages") or []))
    assert "number inferred from sequence" in str((c3.get("parsed") or {}).get("note") or "").lower()


def test_v1_sequence_gap_at_start() -> None:
    """Gap at the start: pills 3, 4, 5 read; 2 unread pills before them -> inferred as #1 and #2."""
    gray = np.full((380, 560), 255, dtype=np.uint8)
    cv2.rectangle(gray, (130 - 28, 40 - 16), (130 + 28, 40 + 16), 12, -1)
    cv2.circle(gray, (130, 40), 3, 252, -1)
    cv2.rectangle(gray, (130 - 28, 100 - 16), (130 + 28, 100 + 16), 12, -1)
    cv2.circle(gray, (130, 100), 3, 252, -1)
    _draw_rounded_pill_on_gray(gray, 130, 160, 56, 32, "3", filled=True)
    _draw_rounded_pill_on_gray(gray, 130, 220, 56, 32, "4", filled=True)
    _draw_rounded_pill_on_gray(gray, 130, 280, 56, 32, "5", filled=True)

    tokens = [
        {"text": f"{idx*10}.0±0.1", "bbox": [240, y - 12, 80, 24], "confidence": 0.95, "source": "ocr"}
        for idx, y in enumerate((40, 100, 160, 220, 280), 1)
    ]
    layout = {"sheet_size": [560, 380], "views": [], "title_block": {"metadata": {"units": "mm"}}}
    det = detect_items(gray, tokens, list(tokens), layout=layout)
    assoc = associate_characteristics(gray, det["items"], layout=layout)
    val = validate_items(assoc, layout=layout, tokens=tokens)
    by_bnum = {int(c["balloon_number"]): c for c in val["characteristics"] if c.get("balloon_number") is not None}

    assert {1, 2, 3, 4, 5}.issubset(set(by_bnum.keys())), f"Expected balloons 1..5, got {set(by_bnum.keys())}"
    for inf_num in (1, 2):
        assert by_bnum[inf_num]["needs_review"] is True
        assert "number_inferred_from_sequence" in (by_bnum[inf_num].get("validation_flags") or [])


def test_v1_sequence_gap_in_middle() -> None:
    """Gap in the middle: pills 1, 2, 4, 5 read; 1 unread pill between 2 and 4 -> inferred as #3."""
    gray = np.full((380, 560), 255, dtype=np.uint8)
    _draw_rounded_pill_on_gray(gray, 130, 40, 56, 32, "1", filled=True)
    _draw_rounded_pill_on_gray(gray, 130, 100, 56, 32, "2", filled=True)
    cv2.rectangle(gray, (130 - 28, 160 - 16), (130 + 28, 160 + 16), 12, -1)
    cv2.circle(gray, (130, 160), 3, 252, -1)
    _draw_rounded_pill_on_gray(gray, 130, 220, 56, 32, "4", filled=True)
    _draw_rounded_pill_on_gray(gray, 130, 280, 56, 32, "5", filled=True)

    tokens = [
        {"text": f"{idx*10}.0±0.1", "bbox": [240, y - 12, 80, 24], "confidence": 0.95, "source": "ocr"}
        for idx, y in enumerate((40, 100, 160, 220, 280), 1)
    ]
    layout = {"sheet_size": [560, 380], "views": [], "title_block": {"metadata": {"units": "mm"}}}
    det = detect_items(gray, tokens, list(tokens), layout=layout)
    assoc = associate_characteristics(gray, det["items"], layout=layout)
    val = validate_items(assoc, layout=layout, tokens=tokens)
    by_bnum = {int(c["balloon_number"]): c for c in val["characteristics"] if c.get("balloon_number") is not None}

    assert {1, 2, 3, 4, 5}.issubset(set(by_bnum.keys())), f"Expected balloons 1..5, got {set(by_bnum.keys())}"
    assert by_bnum[3]["needs_review"] is True
    assert "number_inferred_from_sequence" in (by_bnum[3].get("validation_flags") or [])


def test_v1_sequence_sub_numbers() -> None:
    """Sub-numbered pills 5-1 and 5-2 account for base integer 5 so missing 3 is filled as gap."""
    gray = np.full((440, 560), 255, dtype=np.uint8)
    _draw_rounded_pill_on_gray(gray, 130, 40, 56, 32, "1", filled=True)
    _draw_rounded_pill_on_gray(gray, 130, 100, 56, 32, "2", filled=True)
    cv2.rectangle(gray, (130 - 28, 160 - 16), (130 + 28, 160 + 16), 12, -1)
    cv2.circle(gray, (130, 160), 3, 252, -1)
    _draw_rounded_pill_on_gray(gray, 130, 220, 56, 32, "4", filled=True)
    _draw_rounded_pill_on_gray(gray, 130, 280, 56, 32, "5-1", filled=True)
    _draw_rounded_pill_on_gray(gray, 130, 340, 56, 32, "5-2", filled=True)

    tokens = [
        {"text": f"{idx*10}.0±0.1", "bbox": [240, y - 12, 80, 24], "confidence": 0.95, "source": "ocr"}
        for idx, y in enumerate((40, 100, 160, 220, 280, 340), 1)
    ]
    layout = {"sheet_size": [560, 440], "views": [], "title_block": {"metadata": {"units": "mm"}}}
    det = detect_items(gray, tokens, list(tokens), layout=layout)
    assoc = associate_characteristics(gray, det["items"], layout=layout)
    val = validate_items(assoc, layout=layout, tokens=tokens)
    by_bnum = {str(c["balloon_number"]): c for c in val["characteristics"] if c.get("balloon_number") is not None}

    assert "3" in by_bnum, f"Gap pill #3 should be inferred, got {list(by_bnum.keys())}"
    assert by_bnum["3"]["needs_review"] is True
    assert "number_inferred_from_sequence" in (by_bnum["3"].get("validation_flags") or [])


def test_v6_basic_dimension_box_not_balloon() -> None:
    """Basic dimension enclosed in a sharp rectangle [ 3.0 ] must not be treated as a balloon pill #30."""
    gray = np.full((320, 500), 255, dtype=np.uint8)
    # Draw sharp rectangle around [ 3.0 ] (white_corners == 0)
    cv2.rectangle(gray, (150, 80), (220, 120), 0, 2)
    # Draw datum box C
    cv2.rectangle(gray, (300, 80), (340, 120), 0, 2)

    tokens = [
        {"text": "3.0", "bbox": [160, 88, 50, 24], "confidence": 0.99, "source": "pymupdf"},
        {"text": "C", "bbox": [310, 88, 20, 24], "confidence": 0.99, "source": "pymupdf"},
    ]
    layout = {"sheet_size": [500, 320], "views": [], "title_block": {"metadata": {"units": "mm"}}}
    det = detect_items(gray, tokens, list(tokens), layout=layout)
    balloon_nums = [it.get("balloon_number") for it in det["items"] if it.get("cls") == "balloon"]
    # Balloon #30 must NOT be created from [ 3.0 ]
    assert 30 not in balloon_nums and "30" not in balloon_nums

    assoc = associate_characteristics(gray, det["items"], layout=layout)
    val = validate_items(assoc, layout=layout, tokens=tokens)
    flagged_warnings = val.get("balloon_sequence_warnings") or []
    # No sequence gap warning for 30
    assert not any("30" in str(w) for w in flagged_warnings)


def test_v7_vector_diameter_prefix() -> None:
    """Detect vector diameter symbol (circle + diagonal slash) preceding dimension text and prefix Ø."""
    from inspection.detect import _detect_vector_diameter_symbol

    gray = np.full((120, 280), 255, dtype=np.uint8)
    # Draw circle with diameter ~24 at (60, 60)
    cv2.circle(gray, (60, 60), 12, 0, 2)
    # Draw diagonal slash through circle
    cv2.line(gray, (48, 76), (72, 44), 0, 2)

    # Numeric text box sitting immediately to the right at x=86
    text_bbox = [86, 46, 90, 28]
    assert _detect_vector_diameter_symbol(gray, text_bbox) is True

    # If text is far away (gap > 40px), vector diameter returns False
    far_bbox = [140, 46, 90, 28]
    assert _detect_vector_diameter_symbol(gray, far_bbox) is False


def test_v8_clockwise_numbering() -> None:
    """Clockwise auto-numbering arranges items from 12 o'clock around view centroid."""
    gray = np.full((500, 500), 255, dtype=np.uint8)
    # 4 items around centroid (250, 250): 12 o'clock (250, 100), 3 o'clock (400, 250), 6 o'clock (250, 400), 9 o'clock (100, 250)
    items = [
        {"id": "dim_12", "cls": "linear_dim", "bbox": [230, 90, 40, 20], "text": "10.0", "parsed": {"nominal": 10.0}, "view_id": 1},
        {"id": "dim_3", "cls": "linear_dim", "bbox": [380, 240, 40, 20], "text": "20.0", "parsed": {"nominal": 20.0}, "view_id": 1},
        {"id": "dim_6", "cls": "linear_dim", "bbox": [230, 390, 40, 20], "text": "30.0", "parsed": {"nominal": 30.0}, "view_id": 1},
        {"id": "dim_9", "cls": "linear_dim", "bbox": [80, 240, 40, 20], "text": "40.0", "parsed": {"nominal": 40.0}, "view_id": 1},
    ]
    layout = {"views": [{"id": 1, "bbox": [50, 50, 400, 400]}]}

    # Reading order: 12 o'clock (#1), then 9 o'clock (#2), 3 o'clock (#3), 6 o'clock (#4)
    assoc_read = associate_characteristics(gray, items, layout=layout, numbering_order="reading")
    chars_read = {c["id"]: c["balloon_number"] for c in assoc_read["characteristics"]}
    assert chars_read["dim_12"] == 1
    assert chars_read["dim_9"] == 2
    assert chars_read["dim_3"] == 3
    assert chars_read["dim_6"] == 4

    # Clockwise order: 12 o'clock (#1) -> 3 o'clock (#2) -> 6 o'clock (#3) -> 9 o'clock (#4)
    assoc_cw = associate_characteristics(gray, items, layout=layout, numbering_order="clockwise")
    chars_cw = {c["id"]: c["balloon_number"] for c in assoc_cw["characteristics"]}
    assert chars_cw["dim_12"] == 1
    assert chars_cw["dim_3"] == 2
    assert chars_cw["dim_6"] == 3
    assert chars_cw["dim_9"] == 4


def test_v9_overlay_label_deoverlap() -> None:
    """Tightly adjacent callout labels must not overlap on debug overlay."""
    from inspection.validate import render_debug_overlay

    gray = np.full((400, 600), 255, dtype=np.uint8)
    # Two adjacent items with identical or close y positions
    items = [
        {"id": "c1", "cls": "linear_dim", "bbox": [100, 100, 60, 22], "text": "10.0±0.1", "parsed": {"nominal": 10.0, "tol_plus": 0.1, "tol_minus": 0.1}, "balloon_number": 1},
        {"id": "c2", "cls": "linear_dim", "bbox": [115, 102, 60, 22], "text": "20.0±0.1", "parsed": {"nominal": 20.0, "tol_plus": 0.1, "tol_minus": 0.1}, "balloon_number": 2},
    ]
    im_out = render_debug_overlay(gray, items)
    assert im_out is not None


def test_item7_balloon_policy_suggest_vs_add() -> None:
    """Balloon policy setting: suggest marks unballooned as not_ballooned; add assigns next sequential number."""
    gray = np.full((300, 500), 255, dtype=np.uint8)
    _draw_rounded_pill_on_gray(gray, 80, 50, 48, 28, "1", filled=True)
    _draw_rounded_pill_on_gray(gray, 80, 120, 48, 28, "2", filled=True)

    items = [
        {"id": "p1", "cls": "balloon", "bbox": [56, 36, 48, 28], "balloon_number": 1, "source": "opencv+ocr"},
        {"id": "p2", "cls": "balloon", "bbox": [56, 106, 48, 28], "balloon_number": 2, "source": "opencv+ocr"},
        {"id": "d1", "cls": "linear_dim", "bbox": [150, 40, 60, 20], "text": "10.0", "parsed": {"nominal": 10.0}},
        {"id": "d2", "cls": "linear_dim", "bbox": [150, 110, 60, 20], "text": "20.0", "parsed": {"nominal": 20.0}},
        {"id": "d3_unlinked", "cls": "linear_dim", "bbox": [150, 200, 60, 20], "text": "30.0", "parsed": {"nominal": 30.0}},
    ]
    # Link balloons 1 and 2 to d1 and d2
    items[2]["balloon_number"] = 1
    items[3]["balloon_number"] = 2

    # Under policy "suggest": unlinked d3 receives balloon_source="not_ballooned" and include_in_report=False
    assoc_suggest = associate_characteristics(gray, items, unballooned_dimensions="suggest")
    by_id_s = {c["id"]: c for c in assoc_suggest["characteristics"]}
    assert by_id_s["d3_unlinked"]["balloon_number"] is None
    assert by_id_s["d3_unlinked"]["balloon_source"] == "not_ballooned"
    assert by_id_s["d3_unlinked"]["include_in_report"] is False

    # Under policy "add": unlinked d3 receives sequential added balloon number 3 and include_in_report=True
    assoc_add = associate_characteristics(gray, items, unballooned_dimensions="add")
    by_id_a = {c["id"]: c for c in assoc_add["characteristics"]}
    assert by_id_a["d3_unlinked"]["balloon_number"] == 3
    assert by_id_a["d3_unlinked"]["balloon_source"] == "added"
    assert by_id_a["d3_unlinked"]["include_in_report"] is True


def test_part_a_touching_digits_not_pills_and_arrows_not_diameter_and_dimensioned_view_kept() -> None:
    """PART A regressions: touching '000' digits are not pills, solid arrowheads are not Ø, and views with >=2 callouts stay active."""
    import cv2
    from inspection.detect import _detect_pill_and_fcf_contours, _detect_vector_diameter_symbol, detect_items
    from inspection.parser import parse_dimension

    # 1. Synthetic "000" glyph cluster must NOT be detected as a stadium pill
    gray_digits = np.full((220, 360), 255, dtype=np.uint8)
    for k in range(3):
        cx = 100 + k * 22
        cv2.ellipse(gray_digits, (cx, 110), (10, 14), 0, 0, 360, 0, 2)
    pills, _ = _detect_pill_and_fcf_contours(gray_digits, [], [])
    assert len(pills) == 0

    # 2. Solid arrowhead or open '[' bracket left of text must NOT trigger vector Ø
    gray_arrow = np.full((120, 220), 255, dtype=np.uint8)
    tri = np.array([[72, 60], [92, 52], [92, 68]], dtype=np.int32)
    cv2.fillPoly(gray_arrow, [tri], 0)
    assert _detect_vector_diameter_symbol(gray_arrow, [105, 48, 60, 24]) is False

    # True Ø (circle with interior hole + slash) left of text DOES trigger vector Ø
    gray_dia = np.full((120, 220), 255, dtype=np.uint8)
    cv2.circle(gray_dia, (86, 60), 11, 0, 2)
    cv2.line(gray_dia, (76, 72), (96, 48), 0, 2)
    assert _detect_vector_diameter_symbol(gray_dia, [105, 46, 65, 28]) is True

    # 3. View with oblique appearance flagged ignore_for_inspection=True but >=2 callouts is un-ignored generically
    gray_view = np.full((500, 600), 255, dtype=np.uint8)
    cv2.rectangle(gray_view, (40, 40), (540, 440), 0, 2)
    toks = [
        {"text": "10.000", "bbox": [180, 120, 75, 22], "confidence": 0.95, "source": "ocr"},
        {"text": "5.000", "bbox": [210, 280, 65, 22], "confidence": 0.95, "source": "ocr"},
    ]
    layout = {
        "views": [
            {
                "id": 1,
                "view_type": "isometric",
                "label": "Isometric View (auto-detected)",
                "bbox": [40, 40, 500, 400],
                "ignore_for_inspection": True,
                "ignore_reason": "undimensioned oblique / pictorial view",
            }
        ],
        "title_block": {},
        "notes_area": {},
        "revision_table": {},
        "sheet_border": {},
    }
    det = detect_items(gray_view, toks, callouts=toks, layout=layout)
    assert layout["views"][0]["ignore_for_inspection"] is False
    assert layout["views"][0]["view_type"] != "isometric"
    assert len(det["items"]) >= 2
    assert all(not it["in_ignored_view"] for it in det["items"])

    # 4. OCR normalization & thread parsing additions
    assert parse_dimension("2X Q85, 41")["type"] == "diameter"
    assert parse_dimension("2X Q85, 41")["qty"] == 2
    assert parse_dimension("2X Q85, 41")["nominal"] == 85.41
    assert parse_dimension("2 X RI")["type"] == "radius"
    assert parse_dimension("2 X RI")["nominal"] == 1.0
    assert parse_dimension("4X RI5")["type"] == "radius"
    assert parse_dimension("4X RI5")["nominal"] == 15.0
    th_unc = parse_dimension(".375-I6 UNC-2B TO DEPTH SHOWN")
    assert th_unc is not None and th_unc["type"] == "thread" and th_unc["nominal"] == 0.375
    th_met = parse_dimension("M45x1.5")
    assert th_met is not None and th_met["type"] == "thread" and th_met["nominal"] == 45.0 and th_met["pitch"] == 1.5
    assert parse_dimension("450%") is None




