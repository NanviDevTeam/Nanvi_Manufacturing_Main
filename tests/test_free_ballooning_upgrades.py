"""Tests for the zero-cost ($0 API, Apache/MIT/BSD) ballooning upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from openpyxl import load_workbook
from pypdf import PdfReader

from inspection.as9102_export import AS9102_COLUMNS, export_as9102_excel, export_vector_ballooned_pdf
from inspection.balloon_layout import solve_collision_free_layout
from inspection.ingest import assess_image_clarity
from inspection.layout import analyze_layout
from inspection.sheet_zones import (
    compute_zone_for_bbox,
    count_unresolved_critical_flags,
    detect_handwritten_redlines,
    detect_zone_grid,
)
from inspection.validate import render_printable_balloon_sheet, validate_items


def test_hybrid_clarity_reads_ocr_image_tokens() -> None:
    gray = np.full((600, 800), 255, dtype=np.uint8)
    tokens = [
        {"text": "75.0", "bbox": [100, 100, 60, 22], "confidence": 0.62, "source": "ocr-image"},
        *[{"text": str(i), "bbox": [100 + i * 25, 140, 20, 20], "confidence": 0.65, "source": "ocr-image"} for i in range(12)],
        {"text": "J1", "bbox": [500, 500, 25, 20], "confidence": 1.0, "source": "pymupdf"},
    ]
    res = assess_image_clarity(gray, tokens, page_kind="HYBRID", orig_width=800, orig_height=600, ocr_engine="rapidocr_paddle_onnx")
    assert res["token_count"] == 13
    assert res["stamp_overlay_tokens"] == 1
    assert res["mean_conf"] > 0.60
    assert res["is_clear"] is False
    assert "low_ocr_confidence" in res["reasons"]


def test_collision_free_layout_zero_overlaps_on_dense_sheet() -> None:
    w, h = 1400, 1000
    gray = np.full((h, w), 255, dtype=np.uint8)
    reqs = []
    obs = []
    # 30 tightly packed dimensions inside a central cluster
    for i in range(30):
        col = i % 6
        row = i // 6
        x0 = 420 + col * 92
        y0 = 320 + row * 56
        tb = (x0, y0, x0 + 78, y0 + 28)
        obs.append(tb)
        reqs.append({"key": f"b{i}", "target_box": tb, "pill_w": 54, "pill_h": 30})
    placements, stats = solve_collision_free_layout(
        reqs,
        width=w,
        height=h,
        header_h=40,
        obstacle_boxes=obs,
        ink_gray=gray,
        view_bboxes=[[400, 300, 580, 320]],
    )
    assert len(placements) == 30
    assert stats["balloon_balloon_overlaps"] == 0
    assert stats["balloon_obstacle_overlaps"] == 0


def test_zone_grid_detection_and_lookup() -> None:
    w, h = 1000, 800
    border = [40, 40, 920, 720]
    tokens = [
        {"text": "D", "bbox": [10, 120, 18, 22]},
        {"text": "C", "bbox": [10, 300, 18, 22]},
        {"text": "B", "bbox": [10, 480, 18, 22]},
        {"text": "A", "bbox": [10, 660, 18, 22]},
        {"text": "6", "bbox": [100, 10, 18, 20]},
        {"text": "5", "bbox": [250, 10, 18, 20]},
        {"text": "4", "bbox": [400, 10, 18, 20]},
        {"text": "3", "bbox": [550, 10, 18, 20]},
        {"text": "2", "bbox": [700, 10, 18, 20]},
        {"text": "1", "bbox": [850, 10, 18, 20]},
    ]
    grid = detect_zone_grid(tokens, border, w, h)
    assert grid["detected"] is True
    assert compute_zone_for_bbox([230, 105, 60, 30], grid) == "D5"
    assert compute_zone_for_bbox([820, 640, 60, 30], grid) == "A1"


def test_zero_guess_guards_catch_34011_silent_false_greens() -> None:
    layout = {
        "sheet_size": [3300, 2550],
        "sheet_border": [202, 200, 2867, 2001],
        "title_block": {"bbox": [736, 1704, 2331, 509], "metadata": {"units": "mm"}},
        "revision_table": {"bbox": [2240, 309, 896, 1398]},
    }
    items = [
        {
            "id": "g4",
            "cls": "gdt_frame",
            "balloon_number": 4,
            "balloon_source": "existing",
            "text": "⌰ 10.131A",
            "original_value": "⌰ 10.131A",
            "bbox": [598, 257, 235, 50],
            "confidence": 0.92,
            "parsed": {"characteristic": "total_runout", "value": 0.131, "datums": ["A"], "unit": "mm"},
        },
        {
            "id": "g8",
            "cls": "linear_dim",
            "balloon_number": 8,
            "balloon_source": "existing",
            "text": '2X 7.0"',
            "original_value": '2X 7.0"',
            "bbox": [1066, 812, 148, 35],
            "confidence": 0.87,
            "parsed": {"nominal": 7.0, "tol_plus": 0.25, "tol_minus": 0.25, "min": 6.75, "max": 7.25, "qty": 2, "unit": "in"},
        },
        {
            "id": "g9",
            "cls": "linear_dim",
            "balloon_number": 9,
            "balloon_source": "existing",
            "text": "SECT1ON A-A",
            "original_value": "SECT1ON A-A",
            "bbox": [1100, 1080, 200, 35],
            "confidence": 0.90,
            "parsed": {"nominal": 1.0, "tol_plus": 0.25, "tol_minus": 0.25, "min": 0.75, "max": 1.25, "unit": "mm"},
        },
        {
            "id": "rev_leak",
            "cls": "chamfer_dim",
            "balloon_number": None,
            "balloon_source": "not_ballooned",
            "text": "c5 G4",
            "original_value": "c5 G4",
            "bbox": [1994, 866, 126, 37],
            "confidence": 0.85,
            "parsed": {"nominal": 5.0, "tol_plus": 0.25, "tol_minus": 0.25, "min": 4.75, "max": 5.25, "unit": "mm"},
        },
    ]
    tokens = [{"text": "REFER TO NOTE 6 FOR GAGE POINTS", "bbox": [300, 1400, 400, 30]}]
    assoc = {"characteristics": items, "reference_items": [], "balloons": [], "datum_links": [], "notes": [], "all_items": items}
    val = validate_items(assoc, layout, tokens=tokens)
    by_id = {x["id"]: x for x in val["characteristics"]}

    assert "fcf_border_digit_suspect" in by_id["g4"]["validation_flags"]
    assert by_id["g4"]["needs_review"] is True

    assert "angle_quote_confusion" in by_id["g8"]["validation_flags"]
    assert by_id["g8"]["needs_review"] is True

    assert "view_label_hijack" in by_id["g9"]["validation_flags"]
    assert by_id["g9"]["needs_review"] is True

    assert "rev_table_leakage" in by_id["rev_leak"]["validation_flags"]
    assert by_id["rev_leak"]["needs_review"] is True

    gate = count_unresolved_critical_flags(val)
    assert gate["can_release"] is False
    assert gate["export_status"] == "DRAFT"


def test_as9102_excel_and_vector_pdf_exports(tmp_path: Path) -> None:
    src_img = tmp_path / "sheet.png"
    arr = np.full((600, 800, 3), 255, dtype=np.uint8)
    cv2.rectangle(arr, (40, 40), (760, 560), (0, 0, 0), 2)
    cv2.imwrite(str(src_img), arr)

    val = {
        "characteristics": [
            {
                "id": "c1",
                "cls": "diameter_dim",
                "balloon_number": 1,
                "balloon_source": "auto",
                "sheet": 1,
                "zone": "D5",
                "classification": "KEY",
                "text": "4X Ø10.0 ±0.1",
                "original_value": "4X Ø10.0 ±0.1",
                "bbox": [200, 200, 120, 30],
                "confidence": 0.96,
                "needs_review": False,
                "validation_flags": [],
                "validation_messages": [],
                "parsed": {"type": "diameter", "nominal": 10.0, "tol_plus": 0.1, "tol_minus": 0.1, "unit": "mm", "qty": 4},
            }
        ],
        "reference_items": [],
        "datum_links": [],
        "notes": [{"balloon_number": 2, "zone": "B4", "text": "BREAK SHARP EDGES"}],
        "missing_balloons": [],
        "missing_tail_balloons": [],
        "handwritten_redlines": [],
    }
    layout = {"title_block": {"metadata": {"drawing_number": "D-100", "revision": "A", "units": "mm"}}}
    xlsx_p = tmp_path / "as9102.xlsx"
    meta = export_as9102_excel(val, layout, out_path=xlsx_p, drawing_name="sheet.png", sheet_count=2)
    assert meta["export_gate"]["can_release"] is True
    wb = load_workbook(xlsx_p, data_only=False)
    assert wb.sheetnames == ["Summary & Sign-Off", "Inspection Characteristics", "Notes & Redlines", "Audit Trail"]
    ws = wb["Inspection Characteristics"]
    assert tuple(ws.cell(1, c).value for c in range(1, len(AS9102_COLUMNS) + 1)) == AS9102_COLUMNS
    assert ws["A2"].value == "1"
    assert ws["B2"].value == "1 of 2"
    assert ws["C2"].value == "D5"
    assert ws["D2"].value == "KEY"
    assert ws["F2"].value == 4

    # Render collision-free printable + vector PDF
    pr = render_printable_balloon_sheet(arr, val, layout=layout, settings={"balloon_mode": "fresh"})
    assert pr.size == (800, 600)
    pdf_p = tmp_path / "ballooned.pdf"
    export_vector_ballooned_pdf(src_img, val, image_size=(800, 600), out_path=pdf_p, mode="released")
    rd = PdfReader(str(pdf_p))
    assert len(rd.pages) == 1


def test_real_34011_59_redline_layout_and_guard_regression() -> None:
    st_path = Path("data/outputs/b885ce3c5b00/inspection/inspection_state.json")
    img_path = Path("data/outputs/b885ce3c5b00/inspection/sheet_gray.png")
    if not (st_path.is_file() and img_path.is_file()):
        pytest.skip("Cached 34011-59 fixture not present")

    st = json.loads(st_path.read_text(encoding="utf-8"))
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    tokens = st["tokens"]

    # 1. Clarity check must actually inspect the 282 ocr-image tokens now
    cl = assess_image_clarity(gray, tokens, page_kind="HYBRID", orig_width=gray.shape[1], orig_height=gray.shape[0], ocr_engine="rapidocr_paddle_onnx")
    assert cl["token_count"] >= 200
    assert cl["stamp_overlay_tokens"] >= 5

    # 2. Layout fix: notes_area must not swallow title_block
    ly = analyze_layout(gray, tokens, [])
    tb = (ly.get("title_block") or {}).get("bbox")
    na = (ly.get("notes_area") or {}).get("bbox")
    if tb and na:
        # notes_area bottom must stay above or nearly flush with title_block top
        assert na[1] + na[3] <= tb[1] + 4

    # 3. Handwritten redline detector must catch bottom margin note on 34011-59
    rls = detect_handwritten_redlines(gray, layout=ly, tokens=tokens)
    assert any(r["kind"] == "margin_handwriting" for r in rls), f"Expected bottom margin handwriting flag, got {rls}"

    # 4. Re-validate cached 34011-59 characteristics -> silent false greens #4 and #8 MUST now be flagged!
    old_val = st["validated"]
    new_val = validate_items(old_val, ly, tokens=tokens)
    by_b = {x.get("balloon_number"): x for x in new_val["characteristics"] if x.get("balloon_number") is not None}
    assert by_b[4]["needs_review"] is True
    assert "fcf_border_digit_suspect" in by_b[4]["validation_flags"]
    assert by_b[8]["needs_review"] is True
    assert "angle_quote_confusion" in by_b[8]["validation_flags"]
    assert 21 in new_val["missing_tail_balloons"]
    assert 22 in new_val["missing_tail_balloons"]


def test_reusable_company_layout_profile_scales_across_sheet_sizes(tmp_path: Path) -> None:
    from inspection.template_profiles import (
        apply_profile_to_layout,
        delete_profile,
        list_profiles,
        save_profile_from_layout,
    )

    store = tmp_path / "profiles.json"
    a3_layout = {
        "title_block": {"bbox": [1000, 1400, 1000, 600], "metadata": {"units": "mm", "general_tolerance_text": "0 PLACE ±1 ; 1 PLACE ±0.5 ; 2 PLACE ±0.25"}},
        "revision_table": {"bbox": [1500, 100, 480, 1200]},
        "notes_area": {"bbox": [100, 1400, 800, 500]},
    }
    rec = save_profile_from_layout("Customer X ISO", a3_layout, img_size=(2000, 2000), settings={"balloon_mode": "preserve_existing"}, store_path=store)
    assert rec["name"] == "Customer X ISO"
    assert len(list_profiles(store)) == 1

    # Apply profile saved on 2000x2000 to a completely different 4000x3000 sheet!
    applied = apply_profile_to_layout({}, rec, img_size=(4000, 3000))
    assert applied["revision_table"]["bbox"] == [3000, 150, 960, 1800]
    assert applied["title_block"]["metadata"]["units"] == "mm"
    pt_map = applied["title_block"]["metadata"]["general_tolerance"]["place_tolerances"]
    assert float(pt_map.get(2, pt_map.get("2"))) == pytest.approx(0.25)
    assert applied["applied_profile"]["name"] == "Customer X ISO"
    assert delete_profile(rec["id"], store_path=store) is True
    assert list_profiles(store) == []


def test_targeted_recheck_handles_duplicates_missing_and_deleted() -> None:
    from inspection.targeted_recheck import run_targeted_recheck

    gray = np.full((600, 900), 255, dtype=np.uint8)
    # Render a fake balloon #1 and #3, leave #2 genuinely absent (deleted on drawing)
    val = {
        "characteristics": [
            {"id": "a", "cls": "linear_dim", "balloon_number": 1, "balloon_bbox": [50, 100, 40, 26], "bbox": [110, 100, 60, 24], "text": "10.0"},
            {"id": "b", "cls": "linear_dim", "balloon_number": 3, "balloon_bbox": [50, 200, 40, 26], "bbox": [110, 200, 60, 24], "text": "20.0"},
            {"id": "c1", "cls": "linear_dim", "balloon_number": 4, "balloon_bbox": [50, 300, 40, 26], "bbox": [110, 300, 60, 24], "text": "30.0"},
            {"id": "c2", "cls": "linear_dim", "balloon_number": 4, "balloon_bbox": [50, 300, 40, 26], "bbox": [110, 330, 60, 24], "text": "31.0"},
        ],
        "reference_items": [],
        "notes": [],
        "balloons": [],
        "missing_balloons": [2],
        "missing_tail_balloons": [],
    }
    layout = {"revision_table": {"rows": ["REV B: REMOVED DIMENSION 2"]}}
    out, summary = run_targeted_recheck(val, gray, layout=layout, tokens=[])
    assert summary["duplicates_checked"] == 1
    assert summary["missing_checked"] == 1
    assert summary["missing_recovered"] == 0
    assert summary["missing_not_found"] == 1
    # Never invents deleted #2!
    assert all(x.get("balloon_number") != 2 for x in out["characteristics"] + out["notes"])
    assert any(d.get("hint") == "possible_deleted_on_drawing" for d in summary["details"])
    # Flags same-pill duplicate honestly!
    c_items = [x for x in out["characteristics"] if x["id"] in ("c1", "c2")]
    assert all("duplicate_same_pill" in x["validation_flags"] and x["needs_review"] is True for x in c_items)
