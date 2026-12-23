"""Tests for the Shapely + 3-engine ensemble Rescanner (`Rescan Area`)."""

from __future__ import annotations

import numpy as np

from inspection.rescanner import (
    _balloon_polygons,
    _cluster_and_vote,
    _normalize_eng_text,
    merge_rescanned_region,
    rescan_region_items,
)


def _blank_sheet(w: int = 800, h: int = 600) -> np.ndarray:
    return np.full((h, w), 255, dtype=np.uint8)


def test_normalize_eng_text_cleans_common_ocr_quirks() -> None:
    assert _normalize_eng_text("Ro .3") == "R0.3"
    assert _normalize_eng_text("RO . 4") == "R0.4"
    assert _normalize_eng_text("ø25,0") == "Ø25.0"
    assert _normalize_eng_text("R0.3 /") == "R0.3"


def test_cluster_and_vote_masks_balloons_and_keeps_r03_r04_separate() -> None:
    bpolys = _balloon_polygons([{"bbox": [600, 1088, 55, 20]}, {"bbox": [600, 1128, 55, 20]}], pad=3.0)
    detections = [
        # Pre-printed balloon digits MUST be dropped!
        {"text": "25", "bbox": [615, 1090, 20, 16], "confidence": 1.0, "engine": "easyocr", "angle": 0},
        {"text": "26", "bbox": [615, 1130, 20, 16], "confidence": 1.0, "engine": "rapidocr", "angle": 0},
        # R0.3 cluster (3 engines agree!)
        {"text": "R0.3", "bbox": [548, 1088, 44, 24], "confidence": 0.99, "engine": "rapidocr", "angle": -30},
        {"text": "Ro .3", "bbox": [549, 1089, 43, 23], "confidence": 0.55, "engine": "easyocr", "angle": -30},
        {"text": "R0.3", "bbox": [550, 1088, 42, 24], "confidence": 0.72, "engine": "tesseract", "angle": -30},
        # R0.4 cluster (distinct item right below!)
        {"text": "R0.4", "bbox": [548, 1128, 44, 24], "confidence": 0.99, "engine": "rapidocr", "angle": -30},
        {"text": "RO . 4", "bbox": [549, 1129, 43, 23], "confidence": 0.78, "engine": "easyocr", "angle": -30},
        {"text": "R04", "bbox": [550, 1128, 42, 24], "confidence": 0.65, "engine": "tesseract", "angle": -30},
        # Stray neighbor outside user box (tail of Ra6.3)
        {"text": "3/", "bbox": [512, 1070, 18, 22], "confidence": 0.80, "engine": "rapidocr", "angle": 0},
    ]

    items = _cluster_and_vote(detections, "mm", [524, 1082, 164, 95], bpolys)
    assert [it["text"] for it in items] == ["R0.3", "R0.4"]
    assert all(it["cls"] == "radius_dim" for it in items)
    assert items[0]["consensus_votes"] == 3
    assert items[0]["needs_review"] is False
    assert items[1]["consensus_votes"] == 2  # rapidocr + easyocr agree on R0.4


def test_rescan_raster_runs_auto_angles_and_maps_sheet_coords() -> None:
    gray = _blank_sheet(800, 600)
    calls: list[int] = []

    def stub_ocr(bgr: np.ndarray, page: int = 1, use_crop_cache: bool = False):
        calls.append(1)
        if len(calls) == 1:
            return [
                {"text": "Ø25.0 ±0.1", "bbox": [80, 120, 260, 80], "confidence": 0.96},
                # Outside box far away -> should be filtered out after mapping back.
                {"text": "999", "bbox": [2400, 2400, 60, 40], "confidence": 0.90},
            ]
        return []

    res = rescan_region_items(
        gray,
        [200, 150, 160, 90],
        existing_tokens=[],
        layout={"title_block": {"metadata": {"units": "mm"}}},
        use_multi_angle=True,
        use_vlm_fallback=False,
        ocr_fn=stub_ocr,
    )

    assert 0 in res["angles_run"]
    assert res["used_vector_tokens"] == 0
    assert len(res["items"]) == 1

    item = res["items"][0]
    assert item["source"] == "rescan_region"
    assert item["rescanned_bbox"] == [200, 150, 160, 90]
    assert item["parsed"]["nominal"] == 25.0
    assert item["parsed"]["tol_plus"] == 0.1


def test_rescan_pure_vector_pdf_skips_hybrid_and_masks_balloons() -> None:
    gray = _blank_sheet(1000, 700)

    def empty_ocr(bgr: np.ndarray, page: int = 1, use_crop_cache: bool = False):
        return []

    vec_tokens = [
        {"text": "40°", "bbox": [310, 210, 48, 28], "confidence": 1.0, "source": "pymupdf"},
        # Inside balloon -> MUST be masked out!
        {"text": "25", "bbox": [390, 210, 24, 18], "confidence": 1.0, "source": "pymupdf"},
    ]

    # Pure vector PDF -> keeps 40° and drops balloon 25
    res_vec = rescan_region_items(
        gray,
        [290, 190, 150, 80],
        existing_tokens=vec_tokens,
        existing_balloons=[{"bbox": [380, 206, 52, 24]}],
        page_kind="VECTOR",
        layout={"title_block": {"metadata": {"units": "mm"}}},
        use_multi_angle=False,
        use_vlm_fallback=False,
        ocr_fn=empty_ocr,
    )
    assert res_vec["used_vector_tokens"] == 1
    assert [it["text"] for it in res_vec["items"]] == ["40°"]

    # HYBRID PDF -> ignores vector stamp tokens so balloon stamps don't leak
    res_hyb = rescan_region_items(
        gray,
        [290, 190, 150, 80],
        existing_tokens=vec_tokens,
        existing_balloons=[{"bbox": [380, 206, 52, 24]}],
        page_kind="HYBRID",
        layout={"title_block": {"metadata": {"units": "mm"}}},
        use_multi_angle=False,
        use_vlm_fallback=False,
        ocr_fn=empty_ocr,
    )
    assert res_hyb["used_vector_tokens"] == 0


def test_rescan_vlm_fallback_reads_normalized_text_payload(monkeypatch) -> None:
    gray = _blank_sheet(600, 400)

    def empty_ocr(bgr: np.ndarray, page: int = 1, use_crop_cache: bool = False):
        return []

    captured: dict[str, object] = {}

    def fake_vlm(crop_gray, ocr_text="", ocr_parsed=None, **kwargs):
        captured.update(kwargs)
        return {
            "shadow_only": False,
            "vlm": {
                "status": "ok",
                "normalized_text": "Ø.500 ±.005",
                "confidence": 0.91,
            },
        }

    monkeypatch.setattr("inspection.ai_assist.recover_callout_crop_with_gemini", fake_vlm)

    res = rescan_region_items(
        gray,
        [100, 100, 140, 80],
        existing_tokens=[],
        layout={"title_block": {"metadata": {"units": "in"}}},
        preferred_unit="in",
        use_multi_angle=False,
        use_vlm_fallback=True,
        ocr_fn=empty_ocr,
    )

    assert captured.get("default_unit") == "in"
    assert len(res["items"]) == 1
    it = res["items"][0]
    assert it["cls"] == "diameter_dim"
    assert it["parsed"]["nominal"] == 0.5
    assert it["parsed"]["unit"] == "in"
    assert it["source"] == "rescan_region"
    assert it["needs_review"] is True


def test_merge_rescanned_region_never_duplicates_balloon_numbers() -> None:
    # Reproduce the exact [36, 36] bug seen in audit_events!
    validated = {
        "characteristics": [
            {"id": "c1", "balloon_number": 1, "bbox": [40, 40, 60, 30], "text": "10", "needs_review": False, "validation_flags": []},
            {"id": "c2", "balloon_number": 36, "bbox": [546, 1085, 45, 22], "text": "25", "needs_review": True, "validation_flags": []},
            {"id": "c3", "balloon_number": 36, "bbox": [548, 1125, 45, 22], "text": "R0.3-0.4", "needs_review": True, "validation_flags": []},
            {"id": "c4", "balloon_number": 27, "bbox": [535, 1190, 60, 30], "text": "R0.2MAX", "needs_review": False, "validation_flags": []},
        ],
        "reference_items": [],
        "notes": [],
        "validation_summary": {"total_items": 4, "needs_review_count": 2, "flag_counts": {}},
    }
    rescanned = [
        {"id": "r1", "bbox": [548, 1088, 44, 24], "text": "R0.3", "needs_review": False, "validation_flags": []},
        {"id": "r2", "bbox": [548, 1128, 44, 24], "text": "R0.4", "needs_review": False, "validation_flags": []},
    ]
    merged, summary = merge_rescanned_region(validated, rescanned, [524, 1082, 164, 95])
    assigned = summary["assigned_balloons"]
    assert len(assigned) == len(set(assigned)) == 2
    assert assigned == [36, 37]
    assert merged["validation_summary"]["total_items"] == 4
    assert merged["validation_summary"]["needs_review_count"] == 0


def test_merge_already_ballooned_pairs_preprinted_balloons_and_never_invents_new() -> None:
    validated = {
        "has_existing_balloons": True,
        "balloons": [
            {"id": "b25", "balloon_number": 25, "text": "25", "bbox": [598, 1088, 55, 19], "linked_to_id": "old_fused"},
            {"id": "b26", "balloon_number": 26, "text": "26", "bbox": [599, 1128, 55, 20], "linked_to_id": "old_fused"},
            {"id": "b16", "balloon_number": 16, "text": "16", "bbox": [1623, 622, 55, 20], "linked_to_id": None},
        ],
        "characteristics": [
            {"id": "old_fused", "balloon_number": 25, "balloon_source": "existing", "bbox": [546, 1085, 60, 75], "text": "R0.3-0.4"},
            {"id": "c27", "balloon_number": 27, "balloon_source": "existing", "bbox": [535, 1190, 60, 30], "text": "R0.2MAX"},
        ],
        "reference_items": [],
        "notes": [],
    }
    # Case 1: Box contains R0.3, R0.4, AND extra unballooned 9.9 -> pairs 25 & 26, skips 9.9 (NO balloon 28!)
    rescanned_a = [
        {"id": "r1", "bbox": [549, 1088, 46, 37], "text": "R0.3"},
        {"id": "r2", "bbox": [552, 1130, 46, 31], "text": "R0.4"},
        {"id": "r_extra", "bbox": [530, 1105, 25, 18], "text": "9.9"},
    ]
    merged_a, sm_a = merge_rescanned_region(validated, rescanned_a, [524, 1082, 164, 95])
    assert sm_a["assigned_balloons"] == [25, 26]
    assert sm_a["skipped_unballooned"] == ["9.9"]
    assert all(c["balloon_number"] in (25, 26, 27) for c in merged_a["characteristics"])
    # Check balloon links were updated!
    b_map = {b["balloon_number"]: b for b in merged_a["balloons"]}
    assert b_map[25]["linked_to_id"] == "r1"
    assert b_map[26]["linked_to_id"] == "r2"

    # Case 2: Box contains 17 + pre-printed balloon 16 -> assigns 16 (NO invented 28!)
    merged_b, sm_b = merge_rescanned_region(
        validated,
        [{"id": "r17", "bbox": [1601, 622, 18, 20], "text": "17"}],
        [1587, 605, 105, 49],
    )
    assert sm_b["assigned_balloons"] == [16]
    assert any(c["balloon_number"] == 16 and c["text"] == "17" and c["balloon_source"] == "existing" for c in merged_b["characteristics"])

    # Case 3: Already-ballooned drawing, user boxes value with NO balloon and NO existing item -> skipped!
    merged_c, sm_c = merge_rescanned_region(
        validated,
        [{"id": "r_lone", "bbox": [900, 300, 30, 20], "text": "5.5"}],
        [890, 290, 60, 40],
    )
    assert sm_c.get("skipped_no_balloon") is True
    assert sm_c["assigned_balloons"] == []
    assert len(merged_c["characteristics"]) == len(validated["characteristics"])


def test_notes_mode_detection_grouping_and_bilingual_balloon_safety() -> None:
    from inspection.rescanner import _group_note_items, _looks_like_notes_region, _merge_visual_rows

    assert _looks_like_notes_region(["NOTE", "1. MATERIAL: AISI 1015", "2. HEAT TREATMENT"]) is True
    assert _looks_like_notes_region(["R0.3", "R0.4"]) is False
    assert _looks_like_notes_region(["17"]) is False

    raw_lines = [
        {"text": "NOTE", "bbox": [686, 1548, 40, 18], "confidence": 1.0},
        {"text": "1.MATERIAL:#Q235AISI/ASTM1015", "bbox": [686, 1568, 322, 16], "confidence": 0.96},
        {"text": "2.TO HEAT TREATMENT.", "bbox": [686, 1587, 300, 15], "confidence": 0.94},
        {"text": "HV300-400 (ALL SURFACE)", "bbox": [717, 1607, 260, 14], "confidence": 0.91},
        {"text": "THICKNESS", "bbox": [717, 1701, 89, 15], "confidence": 0.99},
        {"text": "5µm MIN", "bbox": [908, 1700, 80, 16], "confidence": 0.91},
    ]
    rows = _merge_visual_rows(raw_lines, row_tol=9.0)
    assert any("THICKNESS : 5µm MIN" in r["text"] for r in rows)

    tess_lines = [
        "NOTE",
        "1. MATERIAL: #Q235 AISI / ASTM 1015",
        "2. TO HEAT TREATMENT.",
        "HV300-400 (ALL SURFACE)",
        "THICKNESS : 5µm MIN",
    ]
    in_box_bals = [
        {"balloon_number": 28, "bbox": [627, 1567, 53, 19], "linked_to_id": "en_28"},
        {"balloon_number": 29, "bbox": [628, 1585, 53, 19], "linked_to_id": "en_29"},
    ]
    notes = _group_note_items(rows, in_box_bals, [618, 1538, 630, 232], tess_lines=tess_lines, engines_used=["tesseract", "rapidocr"])
    assert len(notes) == 2
    assert all(n["cls"] == "note" and n["category"] == "note" for n in notes)
    assert "MATERIAL" in notes[0]["text"] and "ASTM 1015" in notes[0]["text"]
    assert "HV300-400" in notes[1]["text"] and "THICKNESS : 5µm MIN" in notes[1]["text"]

    # Bilingual safety: updating English note #28/#29 on the right must NOT delete Japanese note #28 on the left!
    validated = {
        "has_existing_balloons": True,
        "balloons": [
            {"balloon_number": 28, "bbox": [116, 1566, 54, 19], "linked_to_id": "jp_28"},
            {"balloon_number": 28, "bbox": [627, 1567, 53, 19], "linked_to_id": "en_28"},
            {"balloon_number": 29, "bbox": [628, 1585, 53, 19], "linked_to_id": "en_29"},
        ],
        "characteristics": [
            {"id": "jp_28", "balloon_number": 28, "balloon_source": "existing", "bbox": [180, 1566, 200, 18], "text": "材質: 12L14"},
            {"id": "en_28", "balloon_number": 28, "balloon_source": "existing", "bbox": [686, 1568, 300, 16], "text": "OLD"},
            {"id": "en_29", "balloon_number": 29, "balloon_source": "existing", "bbox": [686, 1587, 300, 16], "text": "OLD"},
        ],
        "reference_items": [],
        "notes": [],
    }
    merged, sm = merge_rescanned_region(validated, notes, [618, 1538, 630, 232])
    assert sm["assigned_balloons"] == [28, 29]
    assert any(c["id"] == "jp_28" for c in merged["characteristics"])



def test_merge_rescanned_region_preserves_items_on_empty_rescan() -> None:
    validated = {
        "characteristics": [
            {"id": "c1", "balloon_number": 7, "bbox": [210, 210, 50, 25], "text": "2X85"},
        ],
        "reference_items": [],
        "notes": [],
    }
    merged, summary = merge_rescanned_region(validated, [], [200, 200, 80, 60])
    assert len(merged["characteristics"]) == 1
    assert merged["characteristics"][0]["balloon_number"] == 7
    assert summary["removed_count"] == 0
    assert summary["skipped_empty_delete"] is True


def test_api_registers_rescan_region_route() -> None:
    from inspection import api as insp_api

    paths = {getattr(r, "path", "") for r in insp_api.router.routes}
    assert "/api/inspection/projects/{pid}/rescan-region" in paths or "/projects/{pid}/rescan-region" in paths
    assert "/api/inspection/projects/{pid}/rescan-regions" in paths or "/projects/{pid}/rescan-regions" in paths
    assert "/api/inspection/projects/{pid}/rescan-preview" in paths or "/projects/{pid}/rescan-preview" in paths
    assert "/api/inspection/projects/{pid}/rescan-apply" in paths or "/projects/{pid}/rescan-apply" in paths
    apply_body = insp_api.RescanApplyBody(
        boxes=[
            insp_api.RescanApplyBox(
                bbox=[10, 20, 100, 80],
                items=[insp_api.RescanApplyItem(balloon_number="18", value="Ø58.3±0.2", type="diameter", bbox=[12, 22, 60, 24])],
            )
        ]
    )
    assert len(apply_body.boxes) == 1
    assert apply_body.generate_reports is False
    body = insp_api.RescanRegionBody(bbox=[10, 20, 100, 80])
    assert body.use_multi_angle is True
    assert body.fast_mode is True
    assert body.generate_reports is False
    batch_body = insp_api.RescanRegionsBody(bboxes=[[10, 20, 100, 80], [200, 300, 120, 60]])
    assert len(batch_body.bboxes) == 2
    assert batch_body.fast_mode is True
    assert batch_body.generate_reports is False


def test_rescanner_fixes_leader_stubs_compound_calls_and_full_sheet_guard() -> None:
    assert _normalize_eng_text("-R34") == "R34"
    assert _normalize_eng_text("0.50 X 0.50 -") == "0.50 X 0.50"
    assert _normalize_eng_text("3.2/") == "3.2"
    assert _normalize_eng_text("-0.25") == "-0.25"

    # Full-sheet box must be rejected safely!
    gray = _blank_sheet(1000, 800)
    big_res = rescan_region_items(gray, [10, 10, 950, 750], use_vlm_fallback=False, ocr_fn=lambda *a, **k: [])
    assert big_res.get("skipped_too_large") is True
    assert big_res["items"] == []

    # Compound callout 0.50 X 0.50 suppresses split rotated fragments & 'I' -> '1' inside IDENTIFIER RING!
    detections = [
        {"text": "0.50 X 0.50 -", "bbox": [858, 1034, 240, 36], "confidence": 0.98, "engine": "rapidocr", "angle": 0},
        {"text": "50 X", "bbox": [898, 1034, 108, 36], "confidence": 0.90, "engine": "rapidocr", "angle": 30},
        {"text": "0.50", "bbox": [858, 1034, 100, 36], "confidence": 0.99, "engine": "rapidocr", "angle": -33},
        {"text": "IDENTIFIER RING", "bbox": [858, 1070, 300, 30], "confidence": 0.97, "engine": "rapidocr", "angle": 0},
        {"text": "1", "bbox": [863, 1070, 16, 27], "confidence": 0.85, "engine": "easyocr", "angle": 0},
    ]
    items = _cluster_and_vote(detections, "mm", [818, 965, 387, 190], [])
    assert [it["text"] for it in items] == ["0.50 X 0.50"]


def test_balloon_classification_tag_pattern_excludes_key_from_values() -> None:
    from inspection.drawing_patterns import BALLOON_CLASSIFICATION_TAG_RE

    for tag in ("KEY", "KC", "SC", "CC", "CTQ", "MAJOR", "MINOR", "KEY CHARACTERISTIC"):
        assert BALLOON_CLASSIFICATION_TAG_RE.match(tag)
    for val in ("0.13", "0.10", "↗ 0.13 A", "R0.3", "17"):
        assert not BALLOON_CLASSIFICATION_TAG_RE.match(val)


def test_rescanner_joins_vector_tol_suppresses_gp_and_prose_digits() -> None:
    from inspection.rescanner import _merge_adjacent_vector_tokens

    joined = _merge_adjacent_vector_tokens(
        [
            {"text": "58,3", "bbox": [1941, 407, 66, 47]},
            {"text": "±", "bbox": [2007, 407, 10, 47]},
            {"text": "0,2", "bbox": [2017, 407, 50, 47]},
            {"text": "GP", "bbox": [2112, 444, 33, 47]},
            {"text": "1.5", "bbox": [2114, 444, 50, 47]},
        ]
    )
    assert any(t["text"] == "58,3±0,2" for t in joined)

    # `GP 1.5` must be suppressed so `58.3±0.2` wins for balloon #18!
    dets = [
        {"text": "58,3±0,2", "bbox": [1941, 407, 126, 47], "confidence": 1.0, "engine": "pymupdf", "angle": 0},
        {"text": "GP", "bbox": [2112, 444, 33, 47], "confidence": 1.0, "engine": "pymupdf", "angle": 0},
        {"text": "1.5", "bbox": [2114, 444, 50, 47], "confidence": 1.0, "engine": "pymupdf", "angle": 0},
        {"text": "FACES", "bbox": [1427, 809, 83, 47], "confidence": 1.0, "engine": "pymupdf", "angle": 0},
        {"text": "77", "bbox": [1430, 814, 18, 25], "confidence": 0.9, "engine": "rapidocr", "angle": 90},
    ]
    items = _cluster_and_vote(dets, "mm", [950, 370, 1300, 520], [])
    texts = [it["text"] for it in items]
    assert "58.3±0.2" in texts
    assert "1.5" not in texts
    assert "77" not in texts



