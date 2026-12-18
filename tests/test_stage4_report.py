"""Pytest suite for Stage 4: Excel (openpyxl), PDF, JSON, and LibreOffice recalculation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import fitz
import numpy as np
import pytest
from openpyxl import load_workbook

from inspection.associate import associate_characteristics
from inspection.detect import detect_items
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.parser import parse_dimension, parse_gdt_frame
from inspection.report import (
    EXCEL_COLUMNS,
    export_excel,
    export_json,
    export_pdf,
    generate_inspection_reports,
    recalculate_and_verify_xlsx,
)
from inspection.validate import render_debug_overlay, validate_items


def _sample_validated_fixture() -> tuple[np.ndarray, dict, dict, dict]:
    img = np.full((800, 1100), 255, dtype=np.uint8)
    cv2.rectangle(img, (20, 20), (1080, 780), 0, 2)
    cv2.rectangle(img, (180, 150), (500, 420), 0, 2)
    cv2.circle(img, (340, 285), 40, 0, 2)

    layout = {
        "sheet_size": [1100, 800],
        "title_block": {
            "bbox": [650, 620, 420, 150],
            "metadata": {
                "drawing_number": "DWG-4001",
                "revision": "B",
                "material": "6061-T6 ALUMINUM",
                "finish": "ANODIZE CLEAR",
                "scale": "1:1",
                "projection": "third_angle",
                "units": "mm",
                "weight": "0.42 KG",
                "general_tolerance_text": "ISO 2768-mK",
            },
        },
        "notes_area": {
            "bbox": [40, 640, 480, 120],
            "numbered_notes": [
                {"number": 1, "text": "DEBURR ALL SHARP EDGES", "bbox": [50, 650, 300, 20]},
                {"number": 2, "text": "CLEAN BEFORE ANODIZE", "bbox": [50, 680, 300, 20]},
            ],
        },
        "views": [
            {"id": 1, "label": "Front View", "view_type": "front", "bbox": [80, 80, 600, 500], "ignore_for_inspection": False},
        ],
    }

    p_ref = parse_dimension("(42.15)")
    detected = [
        {"id": "d1", "cls": "diameter_dim", "bbox": [240, 95, 130, 24], "text": "2x Ø17.5 ±0.2", "confidence": 0.95, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("2x Ø17.5 ±0.2")},
        {"id": "d2", "cls": "linear_dim", "bbox": [240, 460, 120, 24], "text": "10.3 +0.2/0", "confidence": 0.94, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("10.3 +0.2/0")},
        {"id": "d3", "cls": "radius_dim", "bbox": [540, 180, 95, 24], "text": "R8 MAX", "confidence": 0.92, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("R8 MAX")},
        {"id": "d4", "cls": "linear_dim", "bbox": [540, 240, 80, 24], "text": "35", "confidence": 0.55, "view_id": 1, "view_label": "Front View", "parsed": parse_dimension("35")},  # missing tol + low confidence
        {"id": "d5", "cls": "gdt_frame", "bbox": [540, 310, 150, 26], "text": "⊥ Ø0.1 Ⓜ A", "confidence": 0.91, "view_id": 1, "view_label": "Front View", "parsed": parse_gdt_frame("⊥ Ø0.1 Ⓜ A")},
        {"id": "d_ref", "cls": "linear_dim", "bbox": [110, 300, 85, 24], "text": "(42.15)", "confidence": 0.96, "view_id": 1, "view_label": "Front View", "parsed": p_ref},
        {"id": "dat_a", "cls": "datum_label", "bbox": [320, 425, 36, 36], "text": "A", "confidence": 0.95, "view_id": 1, "view_label": "Front View", "parsed": {"datum": "A"}},
        {"id": "n1", "cls": "note", "bbox": [50, 650, 300, 20], "text": "DEBURR ALL SHARP EDGES", "confidence": 0.95, "parsed": {"note_number": 1}},
        {"id": "n2", "cls": "note", "bbox": [50, 680, 300, 20], "text": "CLEAN BEFORE ANODIZE", "confidence": 0.95, "parsed": {"note_number": 2}},
    ]
    assoc = associate_characteristics(img, detected, layout=layout)
    val = validate_items(assoc, layout=layout)
    info = {"ocr_engine": "pymupdf", "has_text_layer": True, "yolo_status": {"message": "No weights; used rules."}}
    return img, layout, val, info


def test_excel_structure_formulas_styling_and_summary_sheet(tmp_path: Path) -> None:
    img, layout, val, info = _sample_validated_fixture()
    reports = generate_inspection_reports(
        val,
        layout,
        output_dir=tmp_path,
        stem="part_4001",
        gray_image=img,
        drawing_name="part_4001.pdf",
        drawing_info=info,
        run_libreoffice=True,
    )

    xlsx_path = Path(reports["xlsx_path"])
    pdf_path = Path(reports["pdf_path"])
    json_path = Path(reports["json_path"])
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 4000
    assert pdf_path.exists() and pdf_path.stat().st_size > 4000
    assert json_path.exists() and json_path.stat().st_size > 1000

    # Verify PDF opens cleanly in PyMuPDF with >= 1 page
    pdf_doc = fitz.open(pdf_path)
    assert pdf_doc.page_count >= 1
    pdf_text = "\n".join(pg.get_text("text") for pg in pdf_doc)
    assert "INSPECTION REPORT" in pdf_text
    assert "6061-T6 ALUMINUM" in pdf_text
    assert "REF" in pdf_text
    pdf_doc.close()

    # Verify JSON export
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["drawing"]["name"] == "part_4001.pdf"
    assert payload["title_block"]["drawing_number"] == "DWG-4001"
    assert payload["summary"]["inspectable_count"] == 5
    assert payload["summary"]["reference_count"] == 1
    assert len(payload["assumptions"]) >= 4

    # Verify Excel workbook structure, formulas, fonts, highlights, grey rows, yellow Measured
    wb = load_workbook(xlsx_path, data_only=False)
    assert wb.sheetnames == ["Inspection Report", "Notes & Summary"]

    ws = wb["Inspection Report"]
    headers = tuple(ws.cell(1, c).value for c in range(1, 16))
    assert headers == EXCEL_COLUMNS
    assert ws.freeze_panes == "A2"
    assert ws.auto_filter.ref == f"A1:O{ws.max_row}"

    # Verify Arial font on every populated cell in both sheets
    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is not None:
                    assert cell.font.name == "Arial"

    # Locate rows by Specification (col 4 = D) substring
    row_by_char = {str(ws.cell(r, 4).value or ""): r for r in range(2, ws.max_row + 1)}

    # Row for 2x Ø17.5 ±0.2 -> inspectable formula row
    # H=Nominal, I=Tol+, J=Tol-, K=Min, L=Max, M=Suggested method, N=Measured, O=Result
    r_diam = next(r for k, r in row_by_char.items() if "17.5" in k)
    assert ws[f"H{r_diam}"].value == pytest.approx(17.5)
    assert ws[f"I{r_diam}"].value == pytest.approx(0.2)
    assert ws[f"J{r_diam}"].value == pytest.approx(0.2)
    assert ws[f"K{r_diam}"].value == f"=H{r_diam}-J{r_diam}"
    assert ws[f"L{r_diam}"].value == f"=H{r_diam}+I{r_diam}"
    assert ws[f"N{r_diam}"].value is None
    assert ws[f"N{r_diam}"].fill.start_color.rgb.endswith("FFF59D")  # Yellow empty Measured
    assert ws[f"O{r_diam}"].value == f'=IF(N{r_diam}="","",IF(AND(N{r_diam}>=K{r_diam},N{r_diam}<=L{r_diam}),"PASS","FAIL"))'
    assert ws[f"H{r_diam}"].font.color.rgb.endswith("0000CC")  # Blue extracted input

    # Row for R8 MAX -> Min = H-J (8-8=0), Max = H+I (8+0=8), Result formula
    r_max = next(r for k, r in row_by_char.items() if "R8" in k)
    assert ws[f"H{r_max}"].value == pytest.approx(8.0)
    assert ws[f"J{r_max}"].value == pytest.approx(8.0)
    assert ws[f"K{r_max}"].value == f"=H{r_max}-J{r_max}"
    assert ws[f"L{r_max}"].value == f"=H{r_max}+I{r_max}"
    assert ws[f"O{r_max}"].value == f'=IF(N{r_max}="","",IF(AND(N{r_max}>=K{r_max},N{r_max}<=L{r_max}),"PASS","FAIL"))'

    # Row for "35" -> low-confidence / missing tolerance highlighted (light coral FEE2E2)
    r_low = next(r for k, r in row_by_char.items() if k.strip() == "35")
    assert ws[f"D{r_low}"].fill.start_color.rgb.endswith("FEE2E2")
    assert ws[f"N{r_low}"].fill.start_color.rgb.endswith("FFF59D")

    # Verify grey rows for REF, datum, and notes (Category is col 3 = C; Serial/Balloon is col 1 = A; Result is col 15 = O)
    row_types = {ws.cell(r, 3).value: r for r in range(2, ws.max_row + 1)}
    r_ref = row_types["reference"]
    assert ws.cell(r_ref, 1).value == "REF"
    assert ws.cell(r_ref, 15).value == "REF"
    assert ws.cell(r_ref, 4).fill.start_color.rgb.endswith("E5E7EB")

    r_dat = row_types["datum"]
    assert ws.cell(r_dat, 4).fill.start_color.rgb.endswith("E5E7EB")

    r_note = row_types["note"]
    assert ws.cell(r_note, 4).fill.start_color.rgb.endswith("E5E7EB")

    # Verify Sheet "Notes & Summary" COUNTIF formulas, metadata, notes, assumptions
    ws_sum = wb["Notes & Summary"]
    all_sum_vals = [c.value for r_cells in ws_sum.iter_rows() for c in r_cells if c.value is not None]
    formulas_sum = [v for v in all_sum_vals if isinstance(v, str) and v.startswith("=COUNTIF(")]
    assert len(formulas_sum) == 4  # PASS, FAIL, Pending, REF
    assert any('"PASS"' in f for f in formulas_sum)
    assert any('"FAIL"' in f for f in formulas_sum)
    assert any('""' in f for f in formulas_sum)
    assert any("DWG-4001" == str(v) for v in all_sum_vals)
    assert any("DEBURR ALL SHARP EDGES" == str(v) for v in all_sum_vals)
    assert any("ISO 2768-mK" in str(v) for v in all_sum_vals)


def test_libreoffice_recalculation_mocked_and_honest_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    img, layout, val, info = _sample_validated_fixture()
    xlsx_path = tmp_path / "lo_test.xlsx"
    res_no_lo = export_excel(val, layout, out_path=xlsx_path, drawing_name="test.pdf", drawing_info=info, run_libreoffice=True)
    # Without LibreOffice installed on host, must report honestly without error
    if not res_no_lo["recalculation"]["libreoffice_available"]:
        assert res_no_lo["recalculation"]["recalculated"] is False
        assert res_no_lo["recalculation"]["zero_formula_errors"] is True

    # Test LibreOffice success branch by simulating soffice output copy
    monkeypatch.setattr("inspection.report._find_libreoffice", lambda: "mock_soffice")

    def _fake_subproc(cmd, capture_output, text, timeout, check):  # noqa: ANN001
        out_dir = Path(cmd[cmd.index("--outdir") + 1])
        src = Path(cmd[-1])
        shutil.copy2(src, out_dir / src.name)
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr("inspection.report.subprocess.run", _fake_subproc)
    recalc = recalculate_and_verify_xlsx(xlsx_path)
    assert recalc["libreoffice_available"] is True
    assert recalc["recalculated"] is True
    assert recalc["zero_formula_errors"] is True
    assert recalc["formula_errors"] == []


def test_stage1_to_stage4_end_to_end_on_real_sample(tmp_path: Path) -> None:
    sample_path = Path(__file__).resolve().parent.parent / "samples" / "plate_120x80x10.pdf"
    if not sample_path.exists():
        pytest.skip("Sample file not present")

    pages = ingest_drawing(sample_path, max_pages=1)
    pg = pages[0]
    layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
    det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
    assoc = associate_characteristics(pg.gray_image, det["items"], layout)
    val = validate_items(assoc, layout)
    overlay = render_debug_overlay(pg.gray_image, val, layout=layout)

    reports = generate_inspection_reports(
        val,
        layout,
        output_dir=tmp_path,
        stem="plate_boc",
        overlay_image=overlay,
        drawing_name=sample_path.name,
        drawing_info={"ocr_engine": pg.ocr_engine, "has_text_layer": pg.has_text_layer, "yolo_status": det["yolo_status"]},
        run_libreoffice=True,
    )
    assert Path(reports["xlsx_path"]).exists()
    assert Path(reports["pdf_path"]).exists()
    assert Path(reports["json_path"]).exists()


def test_general_tolerance_note_visible_in_excel_pdf_json(tmp_path: Path) -> None:
    from inspection.parser import parse_general_tolerance

    img, layout, _, info = _sample_validated_fixture()
    lookup = parse_general_tolerance("ISO 2768-mK")
    p_assumed = parse_dimension("25", general_tolerance=lookup)
    p_missing = parse_dimension("40", general_tolerance=None)
    assert p_assumed is not None and p_assumed["needs_review"] is False
    assert p_missing is not None and p_missing["needs_review"] is True

    detected = [
        {"id": "d_gen", "cls": "linear_dim", "bbox": [240, 140, 80, 24], "text": "25", "confidence": p_assumed["confidence"], "needs_review": p_assumed["needs_review"], "view_id": 1, "view_label": "Front View", "parsed": p_assumed},
        {"id": "d_mis", "cls": "linear_dim", "bbox": [240, 200, 80, 24], "text": "40", "confidence": p_missing["confidence"], "needs_review": p_missing["needs_review"], "view_id": 1, "view_label": "Front View", "parsed": p_missing},
    ]
    assoc = associate_characteristics(img, detected, layout=layout)
    val = validate_items(assoc, layout=layout)
    by_txt = {c["text"]: c for c in val["characteristics"]}
    assert by_txt["25"]["needs_review"] is False
    assert by_txt["40"]["needs_review"] is True

    reports = generate_inspection_reports(
        val,
        layout,
        output_dir=tmp_path,
        stem="gen_tol_vis",
        gray_image=img,
        drawing_name="gen_tol_vis.pdf",
        drawing_info=info,
        run_libreoffice=True,
    )
    expected_note = "tolerance assumed from general tolerance (ISO 2768-mK)"

    wb = load_workbook(reports["xlsx_path"], data_only=False)
    ws = wb["Inspection Report"]
    notes_col = [str(ws.cell(r, 5).value or "") for r in range(2, ws.max_row + 1)]
    assert any(expected_note in n for n in notes_col)
    assert any("Tolerance missing" in n or "no general tolerance" in n for n in notes_col)

    pdf_doc = fitz.open(reports["pdf_path"])
    pdf_txt = " ".join(" ".join(pg.get_text("text") for pg in pdf_doc).split())
    pdf_doc.close()
    assert expected_note in pdf_txt
    assert "applied to 1 dimension(s)" in pdf_txt

    payload = json.loads(Path(reports["json_path"]).read_text(encoding="utf-8"))
    assert any(expected_note in str(r.get("notes") or "") for r in payload["report_rows"])
    assert any(expected_note in str((c.get("parsed") or {}).get("note") or "") for c in payload["characteristics"])


def test_completeness_signal_flagged_possibly_incomplete_in_excel_and_json_summary(tmp_path: Path) -> None:
    """High unclaimed BODY digit ratio flags 'possibly incomplete' in Excel & JSON and surfaces missed-callout review rows."""
    img = np.full((800, 1200), 255, dtype=np.uint8)
    layout = {
        "sheet_size": [1200, 800],
        "title_block": {"bbox": [750, 620, 420, 160], "metadata": {"units": "mm", "general_tolerance_text": "ISO 2768-mK"}},
        "views": [{"id": 1, "label": "Front View", "view_type": "front", "bbox": [60, 60, 660, 520], "ignore_for_inspection": False}],
    }
    tokens = [
        {"text": "113", "bbox": [220, 120, 42, 22], "confidence": 0.99, "source": "ocr"},
        {"text": "85", "bbox": [360, 120, 40, 22], "confidence": 0.99, "source": "ocr"},
    ] + [
        {"text": f"{101 + i}-{201 + i}-{301 + i}", "bbox": [100 + (i % 5) * 115, 220 + (i // 5) * 75, 90, 16], "confidence": 0.95, "source": "ocr"}
        for i in range(18)
    ]

    det = detect_items(img, tokens, callouts=tokens, layout=layout)
    real_items = [it for it in det["items"] if "possible_missed_callout" not in (it.get("validation_flags") or [])]
    missed_cands = [it for it in det["items"] if "possible_missed_callout" in (it.get("validation_flags") or [])]
    assert len(real_items) == 2
    assert all(it["needs_review"] is False for it in real_items)
    assert len(missed_cands) >= 16
    assert det["completeness"]["possibly_incomplete"] is True

    assoc = associate_characteristics(img, det["items"], layout=layout, completeness=det["completeness"])
    val = validate_items(assoc, layout=layout)
    val_real = [c for c in val["characteristics"] if "possible_missed_callout" not in (c.get("validation_flags") or [])]
    assert all(c["needs_review"] is False for c in val_real)
    val_missed = [c for c in val["characteristics"] if "possible_missed_callout" in (c.get("validation_flags") or [])]
    assert len(val_missed) >= 16 and all(c["needs_review"] is True for c in val_missed)

    rep = generate_inspection_reports(
        val,
        layout,
        output_dir=tmp_path,
        stem="comp_incomplete",
        gray_image=img,
        drawing_name="sparse.png",
        drawing_info={"ocr_engine": "rapidocr", "has_text_layer": False, "completeness": det["completeness"]},
        run_libreoffice=True,
    )

    payload = json.loads(Path(rep["json_path"]).read_text(encoding="utf-8"))
    assert payload["summary"]["possibly_incomplete"] is True
    assert payload["summary"]["completeness_status"] == "possibly incomplete"
    assert payload["summary"]["items_detected"] == 2
    assert payload["summary"]["body_digit_tokens"] >= 18
    assert payload["summary"]["body_unclaimed"] >= 16
    assert payload["summary"]["ratio"] > 0.70

    wb = load_workbook(rep["xlsx_path"], data_only=False)
    ws_sum = wb["Notes & Summary"]
    sum_texts = [str(c.value) for row in ws_sum.iter_rows() for c in row if c.value is not None]
    assert "possibly incomplete" in sum_texts
    assert any("Unclaimed Body Digit" in t for t in sum_texts)

    ws_rep = wb["Inspection Report"]
    notes_col = [str(ws_rep.cell(r, 5).value or "") for r in range(2, ws_rep.max_row + 1)]
    assert any("possible missed callout" in n for n in notes_col)

