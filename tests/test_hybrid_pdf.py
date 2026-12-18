"""Unit and integration tests for hybrid PDF classification, ingest, nested frames, view splitting, leader/GD&T sanity, completeness, and CADSY/auto-balloon fixes.

All fixtures are fully synthetic (no customer drawings or private data).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

from inspection.associate import associate_characteristics
from inspection.detect import compute_completeness_summary, detect_items
from inspection.ingest import ingest_drawing
from inspection.layout import _has_circular_face, analyze_layout
from inspection.parser import parse_dimension
from inspection.validate import validate_items
from tools.make_hybrid_pdf import (
    build_synthetic_dev_vector_and_gt,
    create_hybrid_pdf,
    create_pure_raster_pdf,
    evaluate_pdf_against_gt,
)
from tools.pdf_kind import classify_pdf_page


def _make_raster_png_bytes(width: int = 800, height: int = 600, *, text: str = "42.5 ±0.1", rotated_90: bool = False) -> bytes:
    img = np.full((height, width), 255, dtype=np.uint8)
    cv2.rectangle(img, (80, 120), (width - 80, height - 120), 0, 3)
    cv2.circle(img, (width // 2, height // 2), 60, 0, 2)
    cv2.putText(img, text, (160, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2, cv2.LINE_AA)
    if rotated_90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_pdf_kind_classifier_synthetic_vector_raster_hybrid(tmp_path: Path) -> None:
    """Classify completely synthetic VECTOR, RASTER, and HYBRID PDFs accurately."""
    # 1. Pure VECTOR
    vec_p = tmp_path / "vec.pdf"
    d1 = pymupdf.open()
    p1 = d1.new_page(width=1000, height=700)
    p1.draw_rect(pymupdf.Rect(20, 20, 980, 680), width=1.5)
    p1.draw_rect(pymupdf.Rect(150, 150, 450, 350), width=1.5)
    for idx in range(12):
        p1.insert_text((60 + (idx % 4) * 200, 80 + (idx // 4) * 180), f"DIM {idx + 10}.0", fontsize=12)
    d1.save(str(vec_p))
    d1.close()

    # 2. Pure RASTER (full-sheet embedded bitmap, no vector text)
    ras_p = tmp_path / "ras.pdf"
    d2 = pymupdf.open()
    p2 = d2.new_page(width=1000, height=700)
    p2.insert_image(p2.rect, stream=_make_raster_png_bytes(1000, 700), keep_proportion=False)
    d2.save(str(ras_p))
    d2.close()

    # 3. HYBRID (vector outer frame + title block words + 45% embedded raster bitmap)
    hyb_p = tmp_path / "hyb.pdf"
    d3 = pymupdf.open()
    p3 = d3.new_page(width=1000, height=700)
    p3.draw_rect(pymupdf.Rect(20, 20, 980, 680), width=1.5)
    for k in range(30):
        p3.draw_line((620, 480 + k * 5), (960, 480 + k * 5), width=0.5)
    p3.insert_text((640, 520), "MATERIAL: STEEL   DWG NO: OUTER-123   SCALE: 1:1", fontsize=10)
    p3.insert_text((640, 560), "DRAWN: ENG   CHECKED: QA   REV: A", fontsize=10)
    p3.insert_image(pymupdf.Rect(50, 50, 650, 575), stream=_make_raster_png_bytes(900, 750), keep_proportion=False)
    d3.save(str(hyb_p))
    d3.close()

    with pymupdf.open(str(vec_p)) as doc:
        r_vec = classify_pdf_page(doc[0])
    with pymupdf.open(str(ras_p)) as doc:
        r_ras = classify_pdf_page(doc[0])
    with pymupdf.open(str(hyb_p)) as doc:
        r_hyb = classify_pdf_page(doc[0])

    assert r_vec.kind == "VECTOR"
    assert r_ras.kind == "RASTER"
    assert r_hyb.kind == "HYBRID"
    assert r_hyb.image_coverage >= 0.40
    assert r_hyb.words_outside_images >= 5


def test_hybrid_pdf_unread_image_blocks_ok_completeness() -> None:
    """An embedded image >= 5% that was skipped (not OCR'd) must yield 'image content not read' and block 'ok'."""
    gray = np.full((600, 800), 255, dtype=np.uint8)
    # Draw busy un-covered drawing ink in center
    cv2.rectangle(gray, (100, 100), (480, 420), 0, 2)
    cv2.putText(gray, "55.0", (200, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2)
    comp = compute_completeness_summary(
        items=[{"id": "x1", "cls": "linear_dim", "bbox": [600, 500, 40, 20], "confidence": 0.70, "needs_review": False}],
        tokens=[{"text": "SCALE", "bbox": [600, 500, 40, 20], "source": "pymupdf"}],
        layout={"sheet_size": [800, 600], "views": []},
        gray=gray,
        embedded_images=[{"xref": 1, "coverage": 0.48, "ocr_applied": False, "bbox_px": [60, 60, 480, 400]}],
    )
    assert comp["status"] == "image content not read"
    assert comp["status"] != "ok"
    assert comp["possibly_incomplete"] is True
    assert comp["image_content_not_read"] is True
    assert comp["ink_checked"] is True
    assert comp["unexplained_ink_ratio"] > 0.0

    # Overall confidence for 1 item on this unread busy sheet must never show ~70%!
    val = validate_items(
        {"characteristics": [{"id": "x1", "cls": "linear_dim", "bbox": [600, 500, 40, 20], "confidence": 0.70, "parsed": {"nominal": 10}}], "completeness": comp},
        layout={"sheet_size": [800, 600], "views": [], "embedded_images": [{"coverage": 0.48}]},
    )
    assert val["validation_summary"]["overall_confidence_pct"] <= 35


def test_hybrid_ingest_rotated_image_and_pure_vector_fast_path(tmp_path: Path) -> None:
    """Hybrid PDF runs OCR on embedded image regions (with source='ocr-image' & pymupdf dedup), while pure vector stays OCR-free."""
    vec_p = tmp_path / "pure_vec.pdf"
    dv = pymupdf.open()
    pv = dv.new_page(width=1000, height=700)
    pv.draw_rect(pymupdf.Rect(30, 30, 970, 670), width=1.5)
    pv.insert_text((250, 250), "40.0±0.1", fontsize=14)
    pv.insert_text((750, 620), "SCALE: 1:1", fontsize=11)
    dv.save(str(vec_p))
    dv.close()

    res_vec = ingest_drawing(vec_p, max_pages=1)[0]
    assert res_vec.page_kind == "VECTOR"
    assert res_vec.ocr_engine is None
    assert all(t.get("source") == "pymupdf" for t in res_vec.tokens)

    # Now create a hybrid PDF with a 90-deg rotated embedded image in the PDF transform
    hyb_p = tmp_path / "rot_hyb.pdf"
    dh = pymupdf.open()
    ph = dh.new_page(width=1200, height=850)
    ph.draw_rect(pymupdf.Rect(20, 20, 1180, 830), width=1.5)
    ph.insert_text((840, 760), "DWG NO: FRAME-99   UNITS: MM", fontsize=12)
    ph.insert_image(
        pymupdf.Rect(80, 80, 760, 620),
        stream=_make_raster_png_bytes(900, 720, text="62.5±0.1", rotated_90=True),
        rotate=270,
        keep_proportion=False,
    )
    dh.save(str(hyb_p))
    dh.close()

    res_hyb = ingest_drawing(hyb_p, max_pages=1)[0]
    assert res_hyb.page_kind == "HYBRID"
    assert res_hyb.has_text_layer is True
    assert res_hyb.embedded_image_coverage >= 0.30
    assert all(e.get("ocr_applied") for e in res_hyb.embedded_images)
    assert any(t.get("source") == "pymupdf" for t in res_hyb.tokens)
    assert any(t.get("source") == "ocr-image" for t in res_hyb.tokens)


def test_nested_frames_cjk_notes_legend_exclusion_and_whitespace_views() -> None:
    """Nested inner TB/rev/notes/legend excluded from dims/balloons; CJK kept as notes only; multi-view split without positional Front/Top spam."""
    H, W = 1200, 1600
    gray = np.full((H, W), 255, dtype=np.uint8)
    # Outer border + Outer TB
    cv2.rectangle(gray, (20, 20), (W - 20, H - 20), 0, 2)
    cv2.rectangle(gray, (1150, 960), (W - 20, H - 20), 0, 2)

    # Inner frame (like an embedded drawing sheet [40, 40, 1080, 860])
    fx0, fy0, fw, fh = 40, 40, 1080, 860
    cv2.rectangle(gray, (fx0, fy0), (fx0 + fw, fy0 + fh), 0, 2)
    # Inner title block bottom-right of inner frame
    cv2.rectangle(gray, (680, 720), (1120, 900), 0, 2)
    cv2.line(gray, (680, 790), (1120, 790), 0, 1)
    # Inner revision table top-right of inner frame
    cv2.rectangle(gray, (800, 40), (1120, 150), 0, 2)
    cv2.line(gray, (800, 90), (1120, 90), 0, 1)

    # Three distinct views separated by clean white space inside inner frame
    cv2.rectangle(gray, (100, 120), (360, 340), 0, 3)  # View A (left)
    cv2.rectangle(gray, (470, 120), (730, 340), 0, 3)  # View B (middle)
    cv2.rectangle(gray, (160, 450), (540, 680), 0, 3)  # View C (bottom, unaligned -> not 1-to-1 ortho!)

    # Legend sample pill inside inner TB ("CHARACTERISTIC CONTROL No." + pill 18)
    px, py = 700, 825
    cv2.rectangle(gray, (px, py), (px + 48, py + 24), 0, -1)

    tokens = [
        # Outer TB metadata
        {"text": "DWG NO: OUTER-555", "bbox": [1170, 990, 210, 20], "source": "pymupdf"},
        {"text": "MATERIAL: SAE 1020", "bbox": [1170, 1030, 210, 20], "source": "pymupdf"},
        {"text": "SCALE: 1:1", "bbox": [1170, 1070, 120, 20], "source": "pymupdf"},
        # Inner TB metadata (must NOT overwrite outer)
        {"text": "DRAWN", "bbox": [700, 740, 60, 16], "source": "ocr-image"},
        {"text": "CHECKED", "bbox": [820, 740, 80, 16], "source": "ocr-image"},
        {"text": "DWG NO: INNER-999", "bbox": [940, 740, 150, 16], "source": "ocr-image"},
        {"text": "SCALE: 2:1", "bbox": [700, 765, 95, 16], "source": "ocr-image"},
        {"text": "CHARACTERISTIC CONTROL No.", "bbox": [765, 828, 220, 18], "source": "ocr-image"},
        {"text": "18", "bbox": [px + 12, py + 4, 24, 16], "source": "ocr-image"},
        # Inner Revision Table
        {"text": "REV", "bbox": [815, 52, 40, 16], "source": "ocr-image"},
        {"text": "DATE", "bbox": [880, 52, 50, 16], "source": "ocr-image"},
        {"text": "DESCRIPTION", "bbox": [960, 52, 110, 16], "source": "ocr-image"},
        {"text": "A 2024/01/15 MODIFIED", "bbox": [815, 105, 220, 16], "source": "ocr-image"},
        # Inner Japanese/CJK notes (must never become dimensions)
        {"text": "注記 1. バリなきこと", "bbox": [690, 560, 220, 20], "source": "ocr-image"},
        {"text": "一般公差 ±0.2", "bbox": [690, 595, 190, 20], "source": "ocr-image"},
        # View callouts + explicit view label
        {"text": "50.0±0.1", "bbox": [180, 85, 90, 22], "source": "ocr-image"},
        {"text": "SECTION A-A", "bbox": [520, 355, 130, 20], "source": "ocr-image"},
    ]
    emb_info = [{"xref": 1, "coverage": 0.48, "ocr_applied": True, "bbox_px": [fx0, fy0, fw, fh]}]
    lay = analyze_layout(gray, tokens, tokens, embedded_images=emb_info)

    assert lay["title_block"]["metadata"]["drawing_number"] == "OUTER-555"
    assert lay["title_block"]["metadata"]["scale"] == "1:1"
    assert lay["inner_title_block"] is not None
    assert lay["inner_revision"] is not None
    assert lay["inner_notes"] is not None
    # Views must be split out of the single whole-image cluster and never have a whole-image "Front View"
    non_iso = [v for v in lay["views"] if not v["ignore_for_inspection"]]
    assert len(non_iso) >= 2
    assert not any(v["label"] == "Front View" and v["bbox"][2] * v["bbox"][3] >= 0.55 * fw * fh for v in non_iso)
    assert any("SECTION A-A" in v["label"] for v in non_iso)

    det = detect_items(gray, tokens, tokens, layout=lay, embedded_images=emb_info)
    # CJK never becomes a dimension; legend #18 never becomes a balloon
    dim_texts = [it["text"] for it in det["items"] if it["cls"] in ("linear_dim", "diameter_dim", "gdt_frame")]
    assert not any("注記" in t or "一般公差" in t for t in dim_texts)
    assert not any(it["cls"] == "balloon" and str(it.get("balloon_number")) == "18" for it in det["items"])


def test_leader_same_view_sanity_and_bare_number_gdt_unverified() -> None:
    """Cross-view / long leaders rejected (except notes); bare number without GD&T symbol never typed gdt_frame."""
    gray = np.full((600, 1200), 255, dtype=np.uint8)
    # Long leader connecting pill in View 1 to dimension in View 2
    cv2.line(gray, (170, 200), (880, 200), 0, 2)
    # Partitioned rectangular box at [200, 350, 100, 40] containing only bare "1" (no GD&T symbol strokes in C0!)
    cv2.rectangle(gray, (200, 350), (300, 390), 0, 2)
    cv2.line(gray, (238, 350), (238, 390), 0, 2)

    layout = {
        "sheet_size": [1200, 600],
        "views": [
            {"id": 1, "view_type": "view", "label": "View 1", "bbox": [60, 60, 360, 440], "ignore_for_inspection": False},
            {"id": 2, "view_type": "view", "label": "View 2", "bbox": [740, 60, 380, 440], "ignore_for_inspection": False},
        ],
    }
    tokens = [
        {"text": "1", "bbox": [255, 360, 18, 22], "confidence": 0.92, "source": "ocr-image"},
    ]
    det = detect_items(gray, tokens, tokens, layout=layout)
    gdt_items = [it for it in det["items"] if it["cls"] == "gdt_frame"]
    assert len(gdt_items) == 0, f"Bare '1' without recognized GD&T symbol must not be gdt_frame: {gdt_items}"
    unv_items = [it for it in det["items"] if "gdt_symbol_unverified" in (it.get("validation_flags") or [])]
    assert len(unv_items) >= 1
    assert unv_items[0]["needs_review"] is True
    assert "GD&T symbol unverified" in (unv_items[0].get("validation_messages") or [])

    # Cross-view balloon association check: View 1 pill #5 must NOT pair across views to View 2 dimension
    cross_items = [
        {"id": "b_v1", "cls": "balloon", "bbox": [130, 184, 34, 34], "text": "5", "view_id": 1, "balloon_number": 5, "parsed": {"balloon_number": 5}},
        {"id": "d_v2", "cls": "linear_dim", "bbox": [880, 188, 90, 24], "text": "45.0 ±0.1", "view_id": 2, "parsed": parse_dimension("45.0 ±0.1")},
    ]
    assoc = associate_characteristics(gray, cross_items, layout=layout, unballooned_dimensions="auto_add")
    b_out = assoc["balloons"][0]
    assert b_out.get("linked_to_id") != "d_v2"


def test_cadsy_datum_box_compound_hole_isometric_ring_and_auto_add() -> None:
    """Verify square datum box [B] isn't misread as balloon #8, compound spotface parses cleanly, isometric ellipses ignored, and auto_add balloons all dims."""
    # 1. Compound hole callout with spotface & depth
    d_comp = parse_dimension("Ø60 THRU ⌴ Ø64 SF ↧ 3")
    assert d_comp is not None
    assert d_comp["type"] == "diameter"
    assert d_comp["nominal"] == pytest.approx(60.0)
    assert d_comp["thru"] is True
    assert "spotface" in (d_comp.get("note") or "").lower()

    # 2. Isometric ellipses must NOT fool _has_circular_face
    iso_crop = np.full((240, 340), 255, dtype=np.uint8)
    cv2.ellipse(iso_crop, (170, 120), (110, 58), 0, 0, 360, 0, 2)
    cv2.ellipse(iso_crop, (170, 120), (65, 34), 0, 0, 360, 0, 2)
    assert _has_circular_face(iso_crop) is False

    # 3. Square datum box [B] stays datum_label (not balloon #8), and auto_add balloons dimensions
    gray = np.full((420, 700), 255, dtype=np.uint8)
    cv2.rectangle(gray, (120, 150), (174, 204), 0, 2)  # crisp 54x54 datum box [B]
    cv2.rectangle(gray, (320, 90), (420, 210), 0, 2)
    tokens = [
        {"text": "B", "bbox": [138, 165, 18, 22], "confidence": 0.96, "source": "ocr"},
        {"text": "40.0 ±0.1", "bbox": [330, 55, 85, 22], "confidence": 0.96, "source": "ocr"},
        {"text": "Ø25 ±0.05", "bbox": [450, 140, 90, 22], "confidence": 0.96, "source": "ocr"},
    ]
    layout = {"sheet_size": [700, 420], "views": [{"id": 1, "view_type": "front", "label": "Front View", "bbox": [80, 40, 520, 300], "ignore_for_inspection": False}]}
    det = detect_items(gray, tokens, tokens, layout=layout)
    assert not any(it["cls"] == "balloon" for it in det["items"])
    assert any(it["cls"] == "datum_label" and it["parsed"]["datum"] == "B" for it in det["items"])
    assoc = associate_characteristics(gray, det["items"], layout=layout, unballooned_dimensions="auto_add")
    nums = [c.get("balloon_number") for c in assoc["characteristics"]]
    assert nums == [1, 2]
    assert all(c.get("balloon_source") == "auto" for c in assoc["characteristics"])


def test_make_hybrid_pdf_and_before_after_evaluation(tmp_path: Path) -> None:
    """Generate a 150 DPI hybrid PDF from a synthetic dev vector PDF, verify before/after eval metrics."""
    vec_p, gt = build_synthetic_dev_vector_and_gt(tmp_path / "dev_vec.pdf")
    hyb_p = tmp_path / "dev_hybrid_150.pdf"
    ras_p = tmp_path / "dev_raster_150.pdf"

    info = create_hybrid_pdf(vec_p, hyb_p, bitmap_dpi=150, draw_rect_pt=gt["draw_rect_pt"])
    create_pure_raster_pdf(vec_p, ras_p, bitmap_dpi=150)
    assert info["embedded_images"] >= 1
    assert info["coverage"] >= 0.05
    assert info["text_words_kept"] >= 5

    m_vec = evaluate_pdf_against_gt(vec_p, gt, mode_label="VECTOR")
    m_before = evaluate_pdf_against_gt(hyb_p, gt, mode_label="HYBRID_BEFORE", simulate_skip_image_ocr=True)
    m_after = evaluate_pdf_against_gt(hyb_p, gt, mode_label="HYBRID_AFTER", simulate_skip_image_ocr=False)

    assert m_vec.recall >= 0.75
    assert m_before.completeness_status == "image content not read"
    assert m_before.recall < m_after.recall
    assert m_after.recall >= 0.75
    assert m_after.balloon_accuracy >= 0.50


def test_capsule_pill_balloon_overlay_preserves_colors(tmp_path: Path) -> None:
    """Verify stadium/capsule pill balloons render cleanly for KEY/MINOR/TOOLING while preserving semantic colors."""
    from inspection.validate import render_debug_overlay

    canvas = np.full((360, 760, 3), 255, dtype=np.uint8)
    # Note: bbox is [x, y, w, h]; pill badge renders immediately to the left of bbox
    items = [
        {
            "id": "b1",
            "balloon_number": 1,
            "balloon_source": "existing",
            "classification": "KEY",
            "cls": "linear_dim",
            "characteristic": "40 ±0.1",
            "bbox": [110, 120, 90, 28],
            "needs_review": False,
        },
        {
            "id": "b2",
            "balloon_number": 2,
            "balloon_source": "auto",
            "classification": "MINOR",
            "cls": "diameter_dim",
            "characteristic": "Ø12",
            "bbox": [290, 120, 80, 28],
            "needs_review": False,
        },
        {
            "id": "b3",
            "balloon_number": 3,
            "balloon_source": "added",
            "classification": "TOOLING",
            "cls": "radius_dim",
            "characteristic": "R0.4",
            "bbox": [460, 120, 80, 28],
            "needs_review": False,
        },
        {
            "id": "b4",
            "balloon_number": 4,
            "balloon_source": "existing",
            "classification": "TOOLING",
            "cls": "gdt_frame",
            "characteristic": "// 0.1 A",
            "bbox": [630, 120, 90, 28],
            "needs_review": True,
            "validation_flags": ["unverified"],
        },
        {
            "id": "b5_pill",
            "cls": "balloon",
            "balloon_source": "auto",
            "bbox": [60, 240, 44, 24],
            "needs_review": False,
        },
    ]
    out_png = tmp_path / "pill_overlay.png"
    res_img = render_debug_overlay(canvas, items, out_path=out_png)
    assert res_img is not None
    assert out_png.is_file()

    rendered = cv2.imread(str(out_png), cv2.IMREAD_COLOR)  # BGR
    assert rendered is not None

    def _has_color_in_pill_zone(bx: int, by: int, bh: int, pred) -> bool:
        x0, x1 = max(0, bx - 70), max(1, bx - 2)
        y0, y1 = max(0, by - 16), min(360, by + bh + 16)
        roi = rendered[y0:y1, x0:x1]
        b, g, r = roi[:, :, 0].astype(int), roi[:, :, 1].astype(int), roi[:, :, 2].astype(int)
        return bool(np.any(pred(r, g, b)))

    # Green (existing), Blue (auto), Purple (added), Red (needs_review)
    assert _has_color_in_pill_zone(110, 120, 28, lambda r, g, b: (g > r + 40) & (g > b + 40))
    assert _has_color_in_pill_zone(290, 120, 28, lambda r, g, b: (b > r + 40) & (b > g + 20))
    assert _has_color_in_pill_zone(460, 120, 28, lambda r, g, b: (r > g + 30) & (b > g + 30))
    assert _has_color_in_pill_zone(630, 120, 28, lambda r, g, b: (r > g + 40) & (r > b + 40))


def test_gdt_sync_auto_fills_all_nine_columns_and_leaves_two_manual(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 9 system columns auto-fill for detected 2D symbols/measurements while 2 engineer columns remain manual."""
    import json
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db import Base, DrawingProject, GdtFeasibilityRecord
    import app.modules.drawing_to_3d.feasibility_service as feasibility_service

    monkeypatch.setattr(feasibility_service, "DATA_DIR", tmp_path)

    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(eng)
    Session = sessionmaker(bind=eng, autoflush=False, expire_on_commit=False)

    pid = "test_gdt_9cols"
    insp_dir = tmp_path / "outputs" / pid / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)
    insp_state = {
        "validated": {
            "characteristics": [
                {"id": "c1", "cls": "gdt_frame", "characteristic": "// 0.1 A", "original_value": "// 0.1 A", "parsed": {"nominal": None}},
                {"id": "c2", "cls": "surface_finish", "characteristic": "Ra 0.8", "original_value": "Ra 0.8", "parsed": {"nominal": 0.8}},
                {"id": "c3", "cls": "diameter_dim", "characteristic": "60 THRU  Ø64 SF  3", "original_value": "60 THRU  Ø64 SF  3", "parsed": {"type": "diameter", "nominal": 60.0}},
                {"id": "c4", "cls": "radius_dim", "characteristic": "R0.4", "original_value": "R0.4", "parsed": {"type": "radius", "nominal": 0.4}},
                {"id": "c5", "cls": "linear_dim", "characteristic": "39.5±0.2", "original_value": "39.5±0.2", "parsed": {"type": "linear", "nominal": 39.5, "tol_plus": 0.2, "tol_minus": 0.2}},
            ]
        },
        "layout": {"title_block": {"metadata": {"material": "Steel"}}},
    }
    (insp_dir / "inspection_state.json").write_text(json.dumps(insp_state), encoding="utf-8")

    with Session() as db:
        proj = DrawingProject(
            id=pid,
            drawing_name="synthetic_gdt.pdf",
            original_file="synthetic_gdt.pdf",
            file_type="pdf",
            analysis_json=json.dumps({"intelligence": {"geometry_classification": {"part_geometry_type": "prismatic_milled"}}}),
        )
        db.add(proj)
        db.commit()

        rows = feasibility_service.sync_project_gdt_feasibility(db, proj)
        assert len(rows) == 1

        orm_rows = db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.drawing_id == pid).all()
        assert len(orm_rows) == 1
        specs = {r.original_value for r in orm_rows}
        assert "// 0.1 A" in specs
        assert "Ra 0.8" not in specs
        assert "60 THRU  Ø64 SF  3" not in specs
        assert "R0.4" not in specs
        assert "39.5±0.2" not in specs

        for r in orm_rows:
            assert r.category
            assert r.symbol
            assert r.control_name
            assert r.original_value
            assert r.tolerance_zone
            assert r.modifier
            assert r.datums_json  # always JSON list (e.g. '["A"]' or '[]')
            assert r.inspection_instrument
            assert r.system_achievable in ("Yes", "Verification Required", "No")
            assert r.engineer_achievable == "Pending Verification"
            assert r.engineer_comments == ""

        par_row = next(r for r in orm_rows if r.original_value == "// 0.1 A")
        assert par_row.symbol in ("∥", "//")
        assert json.loads(par_row.datums_json) == ["A"]

        # Persist engineer manual decision & comment, then ensure re-sync never overwrites them
        feasibility_service.update_gdt_feasibility_decisions(
            db,
            proj,
            [{"id": par_row.id, "engineer_achievable": "Yes", "engineer_comments": "CMM verified"}],
        )
        feasibility_service.sync_project_gdt_feasibility(db, proj)
        refreshed = db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.id == par_row.id).first()
        assert refreshed is not None
        assert refreshed.engineer_achievable == "Yes"
        assert refreshed.engineer_comments == "CMM verified"


def test_measurement_feasibility_drives_3d_and_readonly_ui() -> None:
    """Verify Step 2 Measurement Feasibility entries feed 3D characteristics and Feature Validation stays read-only."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from app.db import Base, DrawingParameter, DrawingProject
    from inspection.api import _characteristics_from_measurement_feasibility

    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(eng)
    Session = sessionmaker(bind=eng, autoflush=False, expire_on_commit=False)

    with Session() as db:
        proj = DrawingProject(
            id="mf_3d_test",
            drawing_name="mf.png",
            original_file="mf.png",
            file_type="png",
            analysis_json="{}",
        )
        db.add(proj)
        db.add(DrawingParameter(
            id="dp1",
            drawing_id="mf_3d_test",
            serial_number=1,
            parameter_key="k1",
            original_value="Ø12",
            interpreted_value='{"nominal": 12.0, "unit": "mm"}',
            category="diameter",
        ))
        db.add(DrawingParameter(
            id="dp2",
            drawing_id="mf_3d_test",
            serial_number=2,
            parameter_key="k2",
            original_value="50±0.1",
            interpreted_value='{"nominal": 50.0, "unit": "mm"}',
            category="linear",
        ))
        db.commit()

        chars = _characteristics_from_measurement_feasibility(db, "mf_3d_test", {"characteristics": []})
        by_spec = {c["original_value"]: c for c in chars}
        assert "Ø12" in by_spec and by_spec["Ø12"]["cls"] == "diameter_dim"
        assert by_spec["Ø12"]["parsed"]["nominal"] == pytest.approx(12.0)
        assert "50±0.1" in by_spec and by_spec["50±0.1"]["cls"] == "linear_dim"
        assert by_spec["50±0.1"]["parsed"]["nominal"] == pytest.approx(50.0)

    root = Path(__file__).resolve().parent.parent
    html_txt = (root / "app" / "static" / "index.html").read_text(encoding="utf-8")
    js_txt = (root / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "measFeasBuild3dBtn" in html_txt
    assert "Measurement Feasibility 3D Validation" in html_txt
    assert 'id="inspRebuildFeaturesBtn"' in html_txt and "hidden" in html_txt
    assert "inspFeatureTbl" in html_txt and "inspFeatureTbl" in js_txt

