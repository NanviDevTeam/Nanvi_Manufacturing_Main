"""Pytest suite for Stage 2: /inspection/ingest.py and /inspection/layout.py."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inspection.ingest import (  # noqa: E402
    assess_image_clarity,
    available_ocr_engines,
    ingest_drawing,
    merge_nearby_tokens,
)
from inspection.layout import analyze_layout  # noqa: E402
from inspection.parser import parse_dimension  # noqa: E402

SAMPLES = ROOT / "samples"


def _build_synthetic_cad_pdf(pdf_path: Path) -> Path:
    """Create a realistic engineering drawing PDF with a real PyMuPDF text layer."""
    doc = pymupdf.open()
    page = doc.new_page(width=1190, height=842)  # A3 landscape in pt

    # Outer border
    page.draw_rect(pymupdf.Rect(25, 25, 1165, 817), width=1.5)

    # Top-right Revision Table
    rev_rect = pymupdf.Rect(820, 25, 1165, 130)
    page.draw_rect(rev_rect, width=1.2)
    page.draw_line((820, 50), (1165, 50), width=0.8)
    page.draw_line((820, 78), (1165, 78), width=0.8)
    page.insert_text((832, 43), "REVISIONS", fontsize=10)
    page.insert_text((832, 68), "REV  DESCRIPTION           DATE", fontsize=8)
    page.insert_text((832, 96), "A    INITIAL RELEASE       2026-01-10", fontsize=8)
    page.insert_text((832, 118), "B    UPDATED BORE TOL      2026-05-14", fontsize=8)

    # Bottom-right Title Block
    tb_rect = pymupdf.Rect(730, 610, 1165, 817)
    page.draw_rect(tb_rect, width=1.2)
    for yy in (650, 690, 730, 770):
        page.draw_line((730, yy), (1165, yy), width=0.8)
    page.draw_line((950, 610), (950, 817), width=0.8)
    page.insert_text((740, 634), "MATERIAL: AISI 304 STAINLESS STEEL", fontsize=9)
    page.insert_text((960, 634), "DWG NO: DWG-9042", fontsize=9)
    page.insert_text((740, 674), "FINISH: Ra 1.6 um PASSIVATED", fontsize=9)
    page.insert_text((960, 674), "REV: B", fontsize=9)
    page.insert_text((740, 714), "SCALE: 1:1", fontsize=9)
    page.insert_text((960, 714), "WEIGHT: 2.4 kg", fontsize=9)
    page.insert_text((740, 754), "THIRD ANGLE PROJECTION", fontsize=9)
    page.insert_text((960, 754), "DIMENSIONS ARE IN MM", fontsize=9)
    page.insert_text((740, 796), "0 PLACE ±1, 1 PLACE ±0.5, 2 PLACE ±0.25, ANGLE ±2°", fontsize=8)

    # Bottom-left Numbered Notes Area
    page.insert_text((45, 650), "NOTES:", fontsize=10)
    page.insert_text((45, 672), "1. REMOVE ALL BURRS AND SHARP EDGES.", fontsize=9)
    page.insert_text((45, 692), "2. BREAK ALL CORNERS 0.5 X 45° MIN.", fontsize=9)
    page.insert_text((45, 712), "3. HEAT TREAT PER AMS 2759.", fontsize=9)

    # Front View (left-center) with stacked tolerance "10.3 +0.2 / 0"
    page.draw_rect(pymupdf.Rect(110, 140, 340, 320), width=1.4)
    page.draw_circle((225, 230), 38, width=1.2)
    page.insert_text((195, 118), "2x Ø17.5 ±0.2", fontsize=10)
    # Stacked tolerance right beside Front View
    page.insert_text((352, 234), "10.3", fontsize=10)
    page.insert_text((382, 224), "+0.2", fontsize=8)
    page.insert_text((386, 238), "0", fontsize=8)

    # Section A-A (middle)
    page.draw_rect(pymupdf.Rect(470, 140, 620, 320), width=1.4)
    page.insert_text((495, 348), "SECTION A-A", fontsize=10)
    page.insert_text((490, 122), "46.9", fontsize=10)

    # Detail B (lower-middle)
    page.draw_circle((520, 480), 45, width=1.4)
    page.insert_text((485, 545), "DETAIL B", fontsize=10)
    page.insert_text((575, 480), "R8 MAX", fontsize=9)

    # Isometric View (top-center-right, oblique 30-deg diamond box, NO dimensions)
    iso_pts = [(850, 260), (950, 202), (1050, 260), (950, 318), (850, 260)]
    for a, b in zip(iso_pts, iso_pts[1:]):
        page.draw_line(a, b, width=1.4)
    page.draw_line((850, 260), (850, 340), width=1.4)
    page.draw_line((950, 318), (950, 398), width=1.4)
    page.draw_line((1050, 260), (1050, 340), width=1.4)
    page.draw_line((850, 340), (950, 398), width=1.4)
    page.draw_line((950, 398), (1050, 340), width=1.4)
    page.insert_text((895, 422), "ISOMETRIC VIEW", fontsize=10)

    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_available_ocr_engines_reports_real_backends():
    engines = available_ocr_engines()
    assert isinstance(engines, list)
    assert len(engines) >= 1


def test_pdf_with_text_layer_uses_pymupdf_no_ocr(tmp_path: Path):
    pdf_path = _build_synthetic_cad_pdf(tmp_path / "synthetic_part.pdf")
    pages = ingest_drawing(pdf_path)
    assert len(pages) == 1
    pg = pages[0]

    assert pg.has_text_layer is True
    assert pg.ocr_engine is None
    assert pg.gray_image is not None
    assert len(pg.tokens) > 20
    assert all(t["source"] == "pymupdf" and t["confidence"] == 1.0 for t in pg.tokens)
    assert all(len(t["bbox"]) == 4 and t["bbox"][2] > 0 and t["bbox"][3] > 0 for t in pg.tokens)

    # Stacked "10.3", "+0.2", "0" should be merged into a single tolerance callout
    callout_texts = [c["text"] for c in pg.callouts]
    assert any("10.3" in ct and "+0.2/0" in ct for ct in callout_texts), callout_texts

    stacked_callout = next(ct for ct in callout_texts if "10.3" in ct and "+0.2/0" in ct)
    parsed = parse_dimension(stacked_callout)
    assert parsed is not None
    assert parsed["nominal"] == 10.3
    assert parsed["tol_plus"] == 0.2
    assert parsed["tol_minus"] == 0.0

    # Layout analysis on text-layer PDF
    layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
    tb = layout["title_block"]
    assert tb["bbox"] is not None
    md = tb["metadata"]
    assert md["material"] and "304" in md["material"]
    assert md["finish"] and "1.6" in md["finish"]
    assert md["scale"] == "1:1"
    assert md["projection"] == "third_angle"
    assert md["units"] == "mm"
    assert md["drawing_number"] == "DWG-9042"
    assert md["revision"] == "B"
    assert md["weight"] and "2.4" in md["weight"]
    assert md["general_tolerance"] is not None
    assert md["general_tolerance"]["place_tolerances"][1] == 0.5
    assert md["general_tolerance"]["place_tolerances"][2] == 0.25

    # Revision table
    rev = layout["revision_table"]
    assert rev is not None
    assert rev["bbox"] is not None
    assert rev["latest_revision"] == "B"

    # Numbered NOTES
    notes = layout["notes_area"]["numbered_notes"]
    assert [n["number"] for n in notes] == [1, 2, 3]
    assert "BURRS" in notes[0]["text"].upper()
    assert "AMS 2759" in notes[2]["text"].upper()

    # Views separated & isometric flagged to ignore
    views = layout["views"]
    v_types = {v["view_type"] for v in views}
    assert "section" in v_types
    assert "detail" in v_types
    assert "isometric" in v_types
    iso_views = [v for v in views if v["view_type"] == "isometric"]
    assert all(v["ignore_for_inspection"] is True for v in iso_views)
    non_iso = [v for v in views if v["view_type"] != "isometric"]
    assert all(v["ignore_for_inspection"] is False for v in non_iso)


def test_scanned_pdf_rasterizes_and_runs_ocr(tmp_path: Path):
    # First create PDF with text, render to PNG (raster), embed PNG into PDF with NO text layer
    vec_pdf = _build_synthetic_cad_pdf(tmp_path / "vec.pdf")
    doc_vec = pymupdf.open(str(vec_pdf))
    pix = doc_vec[0].get_pixmap(dpi=150)
    png_bytes = pix.tobytes("png")
    doc_vec.close()

    scan_pdf = tmp_path / "scanned.pdf"
    doc_scan = pymupdf.open()
    pg_scan = doc_scan.new_page(width=pix.width, height=pix.height)
    pg_scan.insert_image(pg_scan.rect, stream=png_bytes)
    doc_scan.save(str(scan_pdf))
    doc_scan.close()

    pages = ingest_drawing(scan_pdf)
    assert len(pages) == 1
    pg = pages[0]
    assert pg.has_text_layer is False
    assert pg.ocr_engine is not None
    assert len(pg.tokens) > 10
    assert all(0.0 <= t["confidence"] <= 1.0 and t["source"] == pg.ocr_engine for t in pg.tokens)


def test_skewed_image_is_deskewed_and_denoised(tmp_path: Path):
    img = np.full((900, 1200), 255, dtype=np.uint8)
    cv2.rectangle(img, (220, 220), (980, 680), 0, 3)
    cv2.putText(img, "120.0 +-0.2", (470, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    mat = cv2.getRotationMatrix2D((600, 450), 3.2, 1.0)
    tilted = cv2.warpAffine(img, mat, (1200, 900), borderValue=255)
    img_path = tmp_path / "tilted.png"
    cv2.imwrite(str(img_path), tilted)

    pages = ingest_drawing(img_path)
    pg = pages[0]
    assert pg.has_text_layer is False
    assert pg.ocr_engine is not None
    assert abs(pg.deskew_angle) >= 2.0


def test_merge_nearby_tokens_stacked_tolerances_and_qty():
    toks = [
        {"text": "10.3", "bbox": [100, 100, 40, 18], "confidence": 0.98, "source": "pymupdf"},
        {"text": "+0.2", "bbox": [146, 92, 30, 14], "confidence": 0.97, "source": "pymupdf"},
        {"text": "0", "bbox": [148, 109, 14, 14], "confidence": 0.96, "source": "pymupdf"},
        {"text": "68 +0.2", "bbox": [300, 200, 70, 18], "confidence": 0.95, "source": "rapidocr_paddle_onnx"},
        {"text": "-0.5", "bbox": [345, 222, 26, 14], "confidence": 0.94, "source": "rapidocr_paddle_onnx"},
        {"text": "2x", "bbox": [100, 300, 22, 18], "confidence": 0.99, "source": "pymupdf"},
        {"text": "Ø17.5", "bbox": [128, 300, 48, 18], "confidence": 0.99, "source": "pymupdf"},
        {"text": "±0.2", "bbox": [182, 300, 36, 18], "confidence": 0.99, "source": "pymupdf"},
        # Separate independent dimensions should stay unglued
        {"text": "Ø12", "bbox": [500, 400, 30, 18], "confidence": 0.99, "source": "pymupdf"},
        {"text": "Ø24", "bbox": [540, 400, 30, 18], "confidence": 0.99, "source": "pymupdf"},
    ]
    callouts = merge_nearby_tokens(toks)
    texts = [c["text"] for c in callouts]
    assert "10.3 +0.2/0" in texts
    assert "68 +0.2/-0.5" in texts
    assert "2x Ø17.5 ±0.2" in texts
    assert "Ø12" in texts and "Ø24" in texts


def test_layout_yolo_extra_signal_integration():
    gray = np.full((1000, 1400), 255, dtype=np.uint8)
    cv2.rectangle(gray, (80, 120), (500, 520), 0, 3)
    yolo_dets = [{"class": "isometric_view", "conf": 0.91, "box": [80, 120, 500, 520]}]
    lay = analyze_layout(gray, tokens=[], yolo_detections=yolo_dets)
    assert lay["yolo_signals_used"] == 1
    iso = [v for v in lay["views"] if v["view_type"] == "isometric"]
    assert len(iso) == 1
    assert iso[0]["ignore_for_inspection"] is True
    assert iso[0]["source"] == "contour_rules+yolo"


def test_samples_folder_ingestion_and_layout():
    for name in ("plate_120x80x10.pdf", "hex_nut_5710157.pdf", "plate_120x80x10.png", "demo_block_inches.webp"):
        p = SAMPLES / name
        if not p.exists():
            continue
        pages = ingest_drawing(p, max_pages=1)
        assert len(pages) == 1
        pg = pages[0]
        assert len(pg.tokens) > 0
        lay = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
        assert len(lay["views"]) >= 1
        if "plate_120x80x10" in name:
            front_views = [v for v in lay["views"] if v["view_type"] == "front"]
            assert len(front_views) == 1
            # Hollow plate outline + 4 corner holes stays cohesive (major portion of plate width/height)
            assert front_views[0]["bbox"][2] >= int(0.55 * pg.gray_image.shape[1])
            assert front_views[0]["bbox"][3] >= int(0.45 * pg.gray_image.shape[0])
        if name == "demo_block_inches.webp":
            assert lay["title_block"]["metadata"]["units"] == "in"
            assert lay["title_block"]["metadata"]["scale"] == "1:5"


def test_contour_fill_keeps_hollow_plate_with_holes_as_one_view():
    H, W = 1200, 1800
    gray = np.full((H, W), 255, dtype=np.uint8)
    # Large hollow rectangular plate > 60% of sheet width (must NOT be stripped as outer border!)
    cv2.rectangle(gray, (300, 220), (1500, 980), 0, 4)
    # Four corner holes deep inside the plate interior
    for cx, cy in ((420, 340), (1380, 340), (420, 860), (1380, 860)):
        cv2.circle(gray, (cx, cy), 42, 0, 3)
    lay = analyze_layout(gray, tokens=[])
    assert len(lay["views"]) == 1
    assert lay["views"][0]["view_type"] == "front"
    vx, vy, vw, vh = lay["views"][0]["bbox"]
    assert vw >= 1150 and vh >= 720


def test_diagnostic_ocr_metadata_units_weight_scale_projection_and_tolerances():
    from inspection.layout import _extract_title_block_metadata, _group_tokens_into_lines

    # 1) Inch drawing OCR variants ("DINIENSIONSARE", "NINCHES", "2024SCALE 1:5", "WEIGHT SHEET 1/1", XX=/XXX=/XXXX=)
    tb_toks_in = [
        {"text": "THEINRORMATION", "bbox": [390, 760, 140, 18]},
        {"text": "DINIENSIONSARE", "bbox": [540, 760, 130, 18]},
        {"text": "CONTANEDNTHS", "bbox": [405, 780, 140, 18]},
        {"text": "NINCHES", "bbox": [560, 780, 85, 18]},
        {"text": "TOLERANCES:", "bbox": [540, 800, 110, 18]},
        {"text": "XX=±.030", "bbox": [540, 822, 95, 18]},
        {"text": "XXX=±0.010", "bbox": [540, 844, 105, 18]},
        {"text": "XXXX=±0.005", "bbox": [540, 866, 115, 18]},
        {"text": "ANGLES=±1", "bbox": [540, 888, 95, 18]},
        {"text": "7/17/2024SCALE", "bbox": [620, 980, 120, 20]},
        {"text": "1:5", "bbox": [745, 980, 35, 20]},
        {"text": "WEIGHT", "bbox": [625, 955, 65, 20]},
        {"text": "SHEET", "bbox": [950, 955, 55, 20]},
        {"text": "1/1", "bbox": [1010, 955, 35, 20]},
    ]
    md_in = _extract_title_block_metadata(tb_toks_in, [], _group_tokens_into_lines(tb_toks_in))
    assert md_in["units"] == "in"
    assert md_in["scale"] == "1:5"
    assert md_in["weight"] is None  # Must NOT grab '1' from 'SHEET 1/1'
    assert md_in["material"] is None  # Must NOT extract 'DINIENSIONSARE'
    gt = md_in["general_tolerance"]
    assert gt is not None
    assert gt["place_tolerances"].get(1) == pytest.approx(0.03)
    assert gt["place_tolerances"].get(2) == pytest.approx(0.01)
    assert gt["place_tolerances"].get(3) == pytest.approx(0.005)
    assert gt["angular_tolerance"] == pytest.approx(1.0)

    # 2) Metric OCR variants: split "SCALE 2" + "000", "WE1GHT(REFERENCE)= 0 . 72 KGSHECT | oF 1"
    tb_toks_metric1 = [
        {"text": "DWG NO.", "bbox": [2100, 2100, 70, 20]},
        {"text": "REVIS1ONS", "bbox": [2100, 2130, 95, 20]},  # next line — must NOT match!
        {"text": "1/17/20", "bbox": [2884, 2320, 70, 24]},
        {"text": "SCALE", "bbox": [2960, 2320, 55, 24]},
        {"text": "2", "bbox": [3020, 2320, 16, 24]},
        {"text": "000", "bbox": [3044, 2325, 40, 20]},
        {"text": "WE1GHT(REFERENCE)=", "bbox": [3110, 2320, 180, 24]},
        {"text": "0 . 72", "bbox": [3295, 2320, 50, 24]},
        {"text": "KGSHECT", "bbox": [3350, 2320, 70, 24]},
        {"text": "MATERIAL:", "bbox": [2100, 2160, 80, 20]},
        {"text": "MATER1AL TOLERANCES:", "bbox": [2100, 2135, 160, 20]},
        {"text": "ENGINEERINGREVIE", "bbox": [2100, 2185, 130, 20]},
    ]
    notes_lines = [
        "NOTES:",
        "MATERIAL:",
        "MATERIAL :",
        "CARBONSTEELPERAISII020OREQUIVALENT.",
        "CARBON STEEL PER AISII020 OR EQUIVALENT.",
        "UNLESS OTHERWISE SPECIFIED. DIMENS1ONAL TOLERANCES PER ISO 2768-mK",
    ]
    md_m1 = _extract_title_block_metadata(tb_toks_metric1, notes_lines, _group_tokens_into_lines(tb_toks_metric1))
    assert md_m1["scale"] == "2.000"
    assert md_m1["weight"] == "0.72 kg"
    assert md_m1["drawing_number"] is None
    assert md_m1["material"] and "CARBON STEEL" in md_m1["material"].upper()
    assert md_m1["general_tolerance"] is not None
    assert md_m1["general_tolerance"]["iso_class"] == "m"
    assert "0.72" not in (md_m1["general_tolerance_text"] or "")

    # 3) Comma-decimal scale/weight + projection OCR typo ("KIRD ANGLEPROJECTION")
    tb_toks_metric2 = [
        {"text": "SCALE2,000", "bbox": [1400, 1248, 95, 20]},
        {"text": "WE1GHT", "bbox": [1500, 1248, 65, 20]},
        {"text": "(REFERENCE1:0,1", "bbox": [1570, 1248, 120, 20]},
        {"text": "KGSMEET", "bbox": [1695, 1248, 70, 20]},
        {"text": "KIRD ANGLEPROJECTION", "bbox": [1198, 1210, 190, 24]},
    ]
    md_m2 = _extract_title_block_metadata(tb_toks_metric2, [], _group_tokens_into_lines(tb_toks_metric2))
    assert md_m2["scale"] == "2.000"
    assert md_m2["weight"] == "0.1 kg"
    assert md_m2["projection"] == "third_angle"

    # 4) Ambiguous OCR bar '| 4 . 6 KG' or 'SCALE 000' -> must NOT silently fabricate digits
    tb_toks_ambig = [
        {"text": "SCALE", "bbox": [2100, 3090, 55, 24]},
        {"text": "000", "bbox": [2165, 3090, 40, 24]},
        {"text": "WE1GHT (REFERENCE)= | 4 . 6 KG SHECT", "bbox": [2220, 3090, 280, 24]},
    ]
    md_ambig = _extract_title_block_metadata(tb_toks_ambig, [], _group_tokens_into_lines(tb_toks_ambig))
    assert md_ambig["scale"] is None
    assert md_ambig["weight"] is None


def test_part_table_and_unnumbered_notes_excluded_from_views():
    H, W = 1200, 1800
    gray = np.full((H, W), 255, dtype=np.uint8)
    # Sheet frame
    cv2.rectangle(gray, (25, 25), (W - 25, H - 25), 0, 2)
    # Top-left PART NO. / variant table
    cv2.rectangle(gray, (25, 25), (340, 130), 0, 2)
    # Main part view in center-left
    cv2.rectangle(gray, (240, 360), (760, 740), 0, 3)

    tokens = [
        {"text": "PART NO.", "bbox": [45, 40, 80, 18]},
        {"text": "COMMENTS", "bbox": [195, 40, 95, 18]},
        {"text": "5710157-01000", "bbox": [45, 72, 125, 16]},
        {"text": "RIGHT HAND THREAD", "bbox": [185, 72, 135, 16]},
        {"text": "5710157-02000", "bbox": [45, 98, 125, 16]},
        {"text": "LEFT HAND THREAD", "bbox": [185, 98, 130, 16]},
        {"text": "NOTES:", "bbox": [980, 360, 70, 20]},
        {"text": "MATERIAL: HARDWARE STEEL, CLASS 10 PER DIN 934.", "bbox": [980, 392, 420, 18]},
        {"text": "FINISH:PLATING A3C (ISO 4042), DACROMET 500,", "bbox": [980, 422, 400, 18]},
        {"text": "3.T.S.C.= TO THEORETICAL SHARP CORNER.", "bbox": [980, 452, 360, 18]},
        {"text": "TOLERANCES PER ISO 2768-mK:", "bbox": [980, 482, 290, 18]},
        {"text": "DIMENSION RANGE 0.5 UP TO 6", "bbox": [980, 510, 280, 16]},
        {"text": "TOLERANCE ±0.1 ±0.2 ±0.3", "bbox": [980, 536, 260, 16]},
    ]
    lay = analyze_layout(gray, tokens)
    assert lay["part_table"] is not None
    assert "5710157-01000" in " ".join(lay["part_table"]["rows"])
    assert any(n["number"] == 3 and "THEORETICAL SHARP CORNER" in n["text"] for n in lay["notes_area"]["numbered_notes"])
    assert any("DACROMET" in r for r in lay["notes_area"]["raw_lines"])
    assert lay["title_block"]["metadata"]["finish"] and "DACROMET" in lay["title_block"]["metadata"]["finish"].upper()
    # Neither PART NO. table nor NOTES block should show up as a drawing view
    assert len(lay["views"]) == 1
    assert lay["views"][0]["view_type"] == "front"


def test_item_b_legend_inside_title_block_subcell_carved_out():
    """When KEY / MINOR / TOOLING CHARACTERISTIC legend sits inside a title-block sub-cell, detect it and carve its box out of title_block."""
    H, W = 1200, 1800
    gray = np.full((H, W), 255, dtype=np.uint8)
    # Sheet frame
    cv2.rectangle(gray, (25, 25), (W - 25, H - 25), 0, 2)
    # Main part view
    cv2.rectangle(gray, (200, 220), (880, 680), 0, 3)

    # Large bottom-right table grid enclosing both a left legend sub-cell [900..1280, 820..1150] and right title block [1280..1770, 820..1150]
    cv2.rectangle(gray, (900, 820), (1770, 1150), 0, 2)
    cv2.line(gray, (1280, 820), (1280, 1150), 0, 2)
    cv2.line(gray, (900, 960), (1770, 960), 0, 2)
    cv2.line(gray, (1280, 1050), (1770, 1050), 0, 2)

    # Draw sample pills to the left of legend rows inside [920..985]
    # Row 1 (KEY): solid filled black pill
    cv2.rectangle(gray, (930, 848), (980, 870), 10, -1)
    # Row 2 (MINOR): filled-endcaps pill
    cv2.rectangle(gray, (930, 888), (945, 910), 10, -1)
    cv2.rectangle(gray, (965, 888), (980, 910), 10, -1)
    cv2.rectangle(gray, (930, 888), (980, 910), 10, 2)
    # Row 3 (TOOLING): hollow outlined pill
    cv2.rectangle(gray, (930, 928), (980, 950), 10, 2)

    tokens = [
        {"text": "KEY CHARACTERISTIC", "bbox": [1005, 850, 190, 18]},
        {"text": "MINOR CHARACTERISTIC", "bbox": [1005, 890, 205, 18]},
        {"text": "TOOLING CHARACTERISTIC", "bbox": [1005, 930, 220, 18]},
        {"text": "TITLE: SLEEVE", "bbox": [1310, 860, 160, 22]},
        {"text": "MATERIAL: JIS S45C", "bbox": [1310, 910, 200, 20]},
        {"text": "SCALE: 1:1", "bbox": [1310, 990, 120, 20]},
        {"text": "DRAWN BY: GATES", "bbox": [1480, 990, 170, 20]},
        {"text": "DRAWING NUMBER: I83116", "bbox": [1310, 1080, 250, 22]},
        {"text": "REV: 04", "bbox": [1600, 1080, 90, 22]},
    ]

    lay = analyze_layout(gray, tokens)
    assert lay["legend"] is not None, "Legend inside title-block sub-cell should be detected"
    assert len(lay["legend"]["rows"]) == 3
    assert lay["legend"]["style_map"].get("filled") == "KEY"
    assert lay["legend"]["style_map"].get("filled_endcaps") == "MINOR"
    assert lay["legend"]["style_map"].get("hollow") == "TOOLING"

    tb_box = lay["title_block"]["bbox"]
    leg_box = lay["legend"]["bbox"]
    assert tb_box is not None and leg_box is not None
    # Verify the legend sub-box was carved out of title_block (disjoint horizontally or vertically)
    ix0 = max(tb_box[0], leg_box[0])
    iy0 = max(tb_box[1], leg_box[1])
    ix1 = min(tb_box[0] + tb_box[2], leg_box[0] + leg_box[2])
    iy1 = min(tb_box[1] + tb_box[3], leg_box[1] + leg_box[3])
    inter_area = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    assert inter_area == 0, f"title_block {tb_box} and legend {leg_box} must be disjoint after carving"
    assert lay["title_block"]["metadata"]["material"] == "JIS S45C"
    assert lay["title_block"]["metadata"]["scale"] == "1:1"


def test_ocr_read_embedded_drawing_and_scale_view_remain_inspectable():
    gray = np.full((900, 1400), 255, dtype=np.uint8)
    cv2.rectangle(gray, (60, 60), (1340, 840), 0, 3)
    cv2.circle(gray, (450, 380), 105, 0, 3)
    cv2.circle(gray, (450, 380), 35, 0, 3)
    cv2.line(gray, (250, 380), (650, 380), 0, 2)
    cv2.putText(gray, "55.0", (520, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
    cv2.putText(gray, "SCALE 3:1", (500, 540), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1)
    tokens = [
        {"text": "55.0", "bbox": [520, 315, 70, 30], "confidence": 0.95, "source": "ocr"},
        {"text": "SCALE 3:1", "bbox": [500, 515, 130, 30], "confidence": 0.95, "source": "ocr"},
    ]

    layout = analyze_layout(
        gray,
        tokens,
        tokens,
        embedded_images=[
            {
                "coverage": 0.79,
                "bbox_px": [60, 60, 1280, 780],
                "ocr_applied": True,
                "ocr_callout_count": 0,
            }
        ],
    )

    scale_views = [view for view in layout["views"] if view["label"] == "SCALE 3:1"]
    assert layout["inner_frames"]
    assert scale_views
    assert all(not view["ignore_for_inspection"] for view in scale_views)


def test_assess_image_clarity_flags_unclear_and_passes_crisp_drawings():
    gray = np.full((800, 1200), 255, dtype=np.uint8)
    cv2.rectangle(gray, (50, 50), (1100, 750), 0, 2)

    low_conf_toks = [
        {"text": f"TOK{i}", "bbox": [100 + (i % 10) * 80, 100 + (i // 10) * 40, 40, 18], "confidence": 0.68}
        for i in range(70)
    ]
    unclear = assess_image_clarity(
        gray,
        low_conf_toks,
        page_kind="RASTER",
        orig_width=618,
        orig_height=437,
        ocr_engine="rapidocr",
    )
    assert unclear["is_clear"] is False
    assert "upload a clear image" in unclear["message"].lower()

    crisp_toks = [
        {"text": f"10.{i}", "bbox": [120 + i * 60, 120, 40, 18], "confidence": 0.96}
        for i in range(12)
    ]
    crisp_small = assess_image_clarity(
        gray,
        crisp_toks,
        page_kind="RASTER",
        orig_width=528,
        orig_height=690,
        ocr_engine="rapidocr",
    )
    assert crisp_small["is_clear"] is True
    assert crisp_small["message"] == ""

    vec = assess_image_clarity(gray, [], page_kind="VECTOR", orig_width=1000, orig_height=800, ocr_engine=None)
    assert vec["is_clear"] is True


def test_spaced_notes_block_lines_stay_separated():
    H, W = 1200, 1800
    gray = np.full((H, W), 255, dtype=np.uint8)
    cv2.rectangle(gray, (25, 25), (W - 25, H - 25), 0, 2)
    cv2.rectangle(gray, (400, 150), (900, 450), 0, 3)

    tokens = [
        {"text": "NOTES:", "bbox": [120, 620, 90, 24]},
        {"text": "NO BURRS DETRIMENTAL TO FUNCTION", "bbox": [120, 660, 420, 24]},
        {"text": "SAFE HANDLING IS PERMISSIBLE", "bbox": [120, 686, 360, 24]},
        {"text": "THE STANDARD CONTACT FIT IS SPECIFIED HERE", "bbox": [120, 740, 480, 24]},
        {"text": "MEASUREMENTS TAKEN BEFORE SPLIT BUSHING", "bbox": [120, 795, 480, 24]},
    ]
    lay = analyze_layout(gray, tokens)
    notes = lay["notes_area"]["numbered_notes"]
    assert len(notes) == 3
    assert "SAFE HANDLING" in notes[0]["text"]
    assert "CONTACT FIT" in notes[1]["text"]
    assert "SPLIT BUSHING" in notes[2]["text"]

