"""Pytest suite for Stage 5: Review UI, /feedback/ YOLO loop, train_from_feedback, and 3-type e2e."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.main import app
from inspection.associate import associate_characteristics
from inspection.detect import DETECTION_CLASSES, detect_items
from inspection.feedback import CLASS_TO_ID, list_feedback_records, save_correction
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.report import generate_inspection_reports
from inspection.validate import render_debug_overlay, render_printable_balloon_sheet, validate_items, verify_and_recover_results
from train_from_feedback import inspect_yolo_feedback_dataset, train_yolo_from_feedback


def _build_vector_pdf_with_balloons(path: Path) -> Path:
    """(a) Create a real vector PDF with text layer + black balloons + leader lines."""
    doc = fitz.open()
    pg = doc.new_page(width=1100, height=780)
    sh = pg.new_shape()

    # Outer border + part rectangle + title block box
    sh.draw_rect(fitz.Rect(20, 20, 1080, 760))
    sh.draw_rect(fitz.Rect(220, 220, 620, 480))
    sh.draw_circle(fitz.Point(420, 350), 45)
    sh.draw_rect(fitz.Rect(680, 600, 1060, 745))
    sh.draw_rect(fitz.Rect(402, 520, 438, 556))  # Datum box A
    sh.draw_line(fitz.Point(420, 520), fitz.Point(420, 480))

    # Balloons 1, 2, 3 with leader lines toward dimensions
    # Balloon 1 -> (140, 145) -> leader to "2x 17.5 ±0.2" at (250, 145)
    sh.draw_circle(fitz.Point(140, 145), 18)
    sh.draw_line(fitz.Point(158, 145), fitz.Point(242, 145))

    # Balloon 2 -> (140, 250) -> bent leader to "10.3 +0.2/0" at (260, 195)
    sh.draw_circle(fitz.Point(140, 250), 18)
    sh.draw_line(fitz.Point(158, 245), fitz.Point(210, 200))
    sh.draw_line(fitz.Point(210, 200), fitz.Point(252, 200))

    # Balloon 3 -> (740, 290) -> leader to "40" (missing tolerance -> triggers review!) at (650, 290)
    sh.draw_circle(fitz.Point(760, 295), 18)
    sh.draw_line(fitz.Point(742, 295), fitz.Point(700, 295))

    sh.finish(color=(0, 0, 0), width=1.8)
    sh.commit()

    # Vector text elements (PyMuPDF extracts directly with has_text_layer=True)
    pg.insert_text((135, 150), "1", fontsize=14)
    pg.insert_text((135, 255), "2", fontsize=14)
    pg.insert_text((755, 300), "3", fontsize=14)

    pg.insert_text((250, 150), "2x Ø17.5 ±0.2", fontsize=14)
    pg.insert_text((255, 205), "10.3 +0.2/0", fontsize=14)
    pg.insert_text((650, 300), "Ø8 ±0.005", fontsize=14)  # triggers very_tight review flag
    pg.insert_text((660, 380), "⊥ Ø0.1 Ⓜ A", fontsize=14)
    pg.insert_text((660, 440), "(42.15)", fontsize=14)
    pg.insert_text((414, 544), "A", fontsize=15)

    # Title block metadata
    pg.insert_text((700, 635), "MATERIAL: 304 STAINLESS", fontsize=11)
    pg.insert_text((700, 660), "DWG NO: VEC-1001  REV: A", fontsize=11)
    pg.insert_text((700, 685), "UNITS: mm  SCALE: 1:1", fontsize=11)
    pg.insert_text((700, 710), "ISO 2768-f", fontsize=11)

    doc.save(path)
    doc.close()
    return path


def _build_screenshot_png_with_blue_balloons(path: Path) -> Path:
    """(b) Create a crisp PNG screenshot with software-added BLUE balloons & tolerance edge cases."""
    img = np.full((760, 1100, 3), 255, dtype=np.uint8)
    # Sheet border & part geometry
    cv2.rectangle(img, (20, 20), (1080, 740), (0, 0, 0), 2)
    cv2.rectangle(img, (250, 200), (620, 460), (0, 0, 0), 2)
    cv2.circle(img, (435, 330), 42, (0, 0, 0), 2)

    # Title block on bottom right
    cv2.rectangle(img, (680, 590), (1080, 740), (0, 0, 0), 2)
    cv2.putText(img, "MATERIAL: AL 6061", (700, 635), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.putText(img, "UNITS: mm  SCALE: 1:1", (700, 675), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.putText(img, "REV: B  FINISH: ANODIZE", (700, 715), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

    blue = (225, 105, 30)  # BGR rich software-annotation blue

    # Characteristic 1: "Ø24 ±0.2" with blue balloon #10
    cv2.putText(img, "O24 +-0.2", (280, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
    cv2.circle(img, (180, 128), 28, blue, 3)
    cv2.putText(img, "10", (162, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.75, blue, 2)
    cv2.line(img, (208, 128), (272, 128), blue, 2)

    # Characteristic 2: "R8 MAX" with blue balloon #20
    cv2.putText(img, "R8 MAX", (670, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
    cv2.circle(img, (860, 232), 28, blue, 3)
    cv2.putText(img, "20", (842, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, blue, 2)
    cv2.line(img, (832, 232), (790, 232), blue, 2)

    # Characteristic 3: "30 ±0.005" -> VERY TIGHT (triggers review!) with blue balloon #30
    cv2.putText(img, "30 +-0.005", (670, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)
    cv2.circle(img, (900, 332), 28, blue, 3)
    cv2.putText(img, "30", (882, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.75, blue, 2)
    cv2.line(img, (872, 332), (835, 332), blue, 2)

    # Characteristic 4: "// 0.2" -> GD&T missing datum (triggers review!)
    cv2.putText(img, "// 0.2", (280, 535), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 2)

    cv2.imwrite(str(path), img)
    return path


def test_review_ui_feedback_loop_and_report_regeneration(tmp_path: Path) -> None:
    """Test UI preservation, API review edit/add/delete, report regeneration, and YOLO /feedback/."""
    from fastapi import UploadFile
    from app.db import SessionLocal
    from app.main import index
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection.api import (
        ReviewUpdateBody,
        EditableRow,
        download_inspection_artifact,
        get_feedback_summary,
        get_inspection_project,
        update_inspection_report,
        upload_inspection_drawing,
    )

    # 1. Existing UI, Nanvi logo, CSS & Stage 5 Review controls + routes stay intact
    registered_paths = set(app.openapi()["paths"].keys())
    assert "/api/inspection/upload" in registered_paths
    assert "/api/inspection/projects/{pid}" in registered_paths
    assert "/api/inspection/projects/{pid}/report" in registered_paths
    assert "/api/inspection/projects/{pid}/download/{kind}" in registered_paths
    assert "/api/inspection/feedback" in registered_paths

    root_resp = index()
    html_text = Path(root_resp.path).read_text(encoding="utf-8")
    assert "/static/nanvi_logo.png" in html_text
    assert 'id="inspReviewTbl"' in html_text
    assert 'id="inspReviewImg"' in html_text
    assert 'id="inspSaveRegenBtn"' in html_text

    css_text = (Path(root_resp.path).parent / "app.css").read_text(encoding="utf-8")
    assert ".row-low-conf" in css_text and "#fef9c3" in css_text.lower()

    # 2. Upload drawing via FastAPI endpoint handler (vector PDF with balloons -> < 1s)
    pdf_path = _build_vector_pdf_with_balloons(tmp_path / "vec_part.pdf")
    fb_dir = tmp_path / "feedback_test"

    with SessionLocal() as db:
        with pdf_path.open("rb") as fh:
            up_file = UploadFile(filename="vec_part.pdf", file=io.BytesIO(fh.read()))
            up_res = upload_inspection_drawing(file=up_file, db=db)
        pid = up_res["project_id"]

        try:
            # 3. Fetch inspection project + verify download endpoints
            body = get_inspection_project(pid, db=db)
            assert body["drawing_name"] == "vec_part.pdf"
            assert len(body["rows"]) >= 3
            assert Path(download_inspection_artifact(pid, "overlay", db=db).path).is_file()
            assert Path(download_inspection_artifact(pid, "xlsx", db=db).path).is_file()
            assert Path(download_inspection_artifact(pid, "pdf", db=db).path).is_file()

            # 4. User edits row 1, adds a new row, and deletes one row -> regenerate Excel/PDF + save /feedback/
            rows = list(body["rows"])
            inspect_rows = [r for r in rows if r["category"] == "inspectable"]
            assert len(inspect_rows) >= 2
            edited_target = inspect_rows[0]
            deleted_target = inspect_rows[-1]

            kept_rows = [r for r in rows if r["id"] != deleted_target["id"]]
            for r in kept_rows:
                if r["id"] == edited_target["id"]:
                    r["characteristic"] = "2x Ø17.8 ±0.15"
                    r["nominal"] = 17.8
                    r["tol_plus"] = 0.15
                    r["tol_minus"] = 0.15

            kept_rows.append(
                {
                    "id": None,
                    "balloon": 99,
                    "view": "Front View",
                    "type": "radius",
                    "characteristic": "R6 ±0.2",
                    "unit": "mm",
                    "nominal": 6.0,
                    "tol_plus": 0.2,
                    "tol_minus": 0.2,
                    "notes": "Reviewer added",
                    "category": "inspectable",
                    "confidence": 1.0,
                    "needs_review": False,
                    "bbox": [300, 300, 90, 24],
                }
            )

            req_body = ReviewUpdateBody(
                rows=[EditableRow(**{k: r.get(k) for k in EditableRow.model_fields if k in r}) for r in kept_rows],
                deleted_ids=[deleted_target["id"]],
                save_feedback=True,
            )
            updated = update_inspection_report(pid, body=req_body, feedback_dir=str(fb_dir), db=db)
            assert updated["feedback_saved"] == 3  # 1 edit + 1 add + 1 delete

            # Verify Excel reflects edited + added row cleanly (Specification is col 4 = D)
            xlsx_path = Path(download_inspection_artifact(pid, "xlsx", db=db).path)
            wb = load_workbook(xlsx_path, data_only=False)
            ws = wb["Inspection Report"]
            chars_col = [str(ws.cell(r, 4).value or "") for r in range(2, ws.max_row + 1)]
            assert any("17.8" in c for c in chars_col)
            assert any("R6" in c for c in chars_col)

            # Verify PDF regenerated cleanly
            pdf_out = Path(download_inspection_artifact(pid, "pdf", db=db).path)
            assert pdf_out.stat().st_size > 3000
            pdf_chk = fitz.open(pdf_out)
            pdf_txt = "\n".join(p.get_text("text") for p in pdf_chk)
            assert "17.8" in pdf_txt and "R6" in pdf_txt
            pdf_chk.close()

            # Verify `/feedback/` YOLO dataset structure (images + labels + records + data.yaml + classes.txt)
            fb_summary = get_feedback_summary(feedback_dir=str(fb_dir))
            assert fb_summary["total_records"] == 3
            assert fb_summary["yolo_images"] == 3
            assert fb_summary["yolo_labels"] == 3
            assert (fb_dir / "classes.txt").is_file()
            assert (fb_dir / "data.yaml").is_file()

            actions_seen = {}
            for rec in fb_summary["records"]:
                actions_seen[rec["action"]] = rec
                assert Path(rec["crop_image_path"]).is_file()
                lbl_txt = Path(rec["yolo_label_path"]).read_text(encoding="utf-8").strip()
                if rec["action"] == "delete":
                    assert lbl_txt == ""  # empty negative label in YOLO
                else:
                    parts = lbl_txt.split()
                    assert len(parts) == 5
                    cid = int(parts[0])
                    assert 0 <= cid < len(DETECTION_CLASSES)
                    coords = [float(v) for v in parts[1:]]
                    assert all(0.0 <= v <= 1.0 for v in coords)
            assert set(actions_seen.keys()) == {"edit", "add", "delete"}

            # 5. Test train_from_feedback.py (dry-run + mocked Ultralytics YOLO trainer)
            ds_stats = inspect_yolo_feedback_dataset(fb_dir)
            assert ds_stats["matched_pair_count"] == 3
            assert ds_stats["negative_samples"] == 1

            dry = train_yolo_from_feedback(fb_dir, dry_run=True)
            assert dry["ok"] is True and dry["trained"] is False

            out_wt = tmp_path / "trained_models" / "drawing_yolo.pt"

            class _MockTrainerYOLO:
                def __init__(self, weights_arg: str) -> None:
                    self.weights_arg = weights_arg

                def train(self, **kwargs):  # noqa: ANN003
                    run_w = Path(kwargs["project"]) / kwargs["name"] / "weights"
                    run_w.mkdir(parents=True, exist_ok=True)
                    (run_w / "best.pt").write_bytes(b"MOCK_FINE_TUNED_YOLO_PT")
                    return SimpleNamespace(save_dir=str(run_w.parent))

            trained_res = train_yolo_from_feedback(
                fb_dir,
                output_weights=out_wt,
                epochs=3,
                yolo_cls=_MockTrainerYOLO,
            )
            assert trained_res["ok"] is True and trained_res["trained"] is True
            assert out_wt.is_file() and out_wt.read_bytes() == b"MOCK_FINE_TUNED_YOLO_PT"
        finally:
            delete_project(pid, db=db)


def test_end_to_end_three_drawing_types_and_print_review_reasons(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end Stages 1-4 verification across:
    (a) vector PDF with balloons,
    (b) screenshot PNG with software-added blue balloons,
    (c) inch-unit machined block image with no balloons (`samples/demo_block_inches.webp`).
    Prints how many items needed review and why.
    """
    vec_pdf = _build_vector_pdf_with_balloons(tmp_path / "type_a_vector_balloons.pdf")
    blue_png = _build_screenshot_png_with_blue_balloons(tmp_path / "type_b_blue_balloons.png")
    inch_img = Path(__file__).resolve().parent.parent / "samples" / "demo_block_inches.webp"
    assert inch_img.is_file()

    cases = [
        ("a_vector_pdf_with_balloons", vec_pdf, "existing_pdf"),
        ("b_screenshot_png_blue_balloons", blue_png, "existing_blue"),
        ("c_inch_machined_block_no_balloons", inch_img, "auto_none"),
    ]

    summaries: dict[str, dict] = {}
    print("\n=== STAGE 5 THREE-DRAWING END-TO-END REVIEW REPORT ===")
    for tag, src_path, mode in cases:
        pages = ingest_drawing(src_path, max_pages=1)
        pg = pages[0]
        layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
        det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
        assoc = associate_characteristics(pg.gray_image, det["items"], layout)
        val = validate_items(assoc, layout)

        out_dir = tmp_path / tag
        overlay = render_debug_overlay(pg.gray_image, val, layout=layout, out_path=out_dir / "overlay.png")
        rep = generate_inspection_reports(
            val,
            layout,
            output_dir=out_dir,
            stem=tag,
            overlay_image=overlay,
            drawing_name=src_path.name,
            drawing_info={
                "ocr_engine": pg.ocr_engine,
                "has_text_layer": pg.has_text_layer,
                "yolo_status": det["yolo_status"],
            },
            run_libreoffice=True,
        )

        assert Path(rep["xlsx_path"]).is_file()
        assert Path(rep["pdf_path"]).is_file()
        assert Path(rep["json_path"]).is_file()

        chars = val["characteristics"]
        review_items = [c for c in chars if c.get("needs_review")]
        reasons = []
        for rv in review_items:
            why = "; ".join(rv.get("validation_messages") or []) or (
                f"Low confidence ({rv.get('confidence'):.2f})"
            )
            reasons.append(f"Balloon #{rv.get('balloon_number')} ({rv.get('text')!r}): {why}")

        print(f"[{tag}] total_chars={len(chars)} | needs_review={len(review_items)} | unit={(layout['title_block']['metadata'].get('units') or 'mm')}")
        for r_line in reasons:
            print(f"   -> {r_line}")

        summaries[tag] = {
            "pg": pg,
            "layout": layout,
            "det": det,
            "assoc": assoc,
            "val": val,
            "review_items": review_items,
        }

        if mode == "existing_pdf":
            assert pg.has_text_layer is True
            assert assoc["has_existing_balloons"] is True
            bnums = {c.get("balloon_number") for c in chars if c.get("balloon_number") is not None}
            assert {1, 2, 3}.issubset(bnums)
            assert any("very_tight" in (rv.get("validation_flags") or []) for rv in review_items)
        elif mode == "existing_blue":
            assert pg.has_text_layer is False
            assert assoc["has_existing_balloons"] is True
            bnums = {c.get("balloon_number") for c in chars if c.get("balloon_number") is not None}
            assert {10, 20, 30}.issubset(bnums)
            all_flags = {f for rv in review_items for f in (rv.get("validation_flags") or [])}
            assert "very_tight" in all_flags or "gdt_missing_datum" in all_flags
        elif mode == "auto_none":
            assert assoc["has_existing_balloons"] is False
            assert len(chars) >= 8
            assert all(c["balloon_source"] == "auto" for c in chars)
            # Isometric view excluded
            assert any(v.get("ignore_for_inspection") for v in layout["views"])

    captured = capsys.readouterr()
    assert "needs_review=" in captured.out


def test_step4b_crop_ocr_move_renumber_and_honesty_ui(tmp_path: Path) -> None:
    """Step 4B: /crop-ocr, box move/renumber feedback, UI canvas/columns, and annotate honesty."""
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d import annotate
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection.api import (
        CropOcrBody,
        EditableRow,
        ReviewUpdateBody,
        crop_ocr_callout,
        get_feedback_summary,
        get_inspection_project,
        update_inspection_report,
        upload_inspection_drawing,
    )
    import io

    # 1. Honesty checks on UI static assets and annotate.py source
    ui_dir = Path(__file__).resolve().parent.parent / "app" / "static"
    html_txt = (ui_dir / "index.html").read_text(encoding="utf-8")
    js_txt = (ui_dir / "app.js").read_text(encoding="utf-8")
    ann_txt = Path(annotate.__file__).read_text(encoding="utf-8")
    assert 'id="inspImgCanvas"' in html_txt
    assert 'id="inspCanvasModeSeg"' in html_txt
    assert 'id="inspNumberingOrder"' in html_txt
    assert "/settings" in js_txt
    import re as _re
    tbl_m = _re.search(r'<table[^>]*id="inspReviewTbl"[^>]*>\s*<thead>\s*<tr>(.*?)</tr>', html_txt, _re.DOTALL)
    assert tbl_m is not None
    tbl_headers = [h.strip() for h in _re.findall(r"<th>(.*?)</th>", tbl_m.group(1))]
    assert tbl_headers == [
        "Serial / Balloon Number",
        "Name / Part Description",
        "Category",
        "Specification",
        "Description",
        "Key Parameter",
        "Unit",
        "Nominal",
        "Tol+",
        "Tol-",
        "Min",
        "Max",
        "Action",
    ]
    assert "Parameter" not in tbl_headers
    assert "View" not in tbl_headers
    assert "Source" not in tbl_headers
    assert "Needs Review" not in tbl_headers
    assert "Conf" not in tbl_headers
    assert "Notes / Alerts" not in tbl_headers
    assert "/crop-ocr" in js_txt and "/api/inspection/projects/" in js_txt
    assert "100% Verified" not in js_txt
    assert "100% DETECTED" not in ann_txt

    # Annotate.render never claims plain CYLINDER when an angle exists
    gray_demo = np.full((320, 480), 255, dtype=np.uint8)
    out_ann = tmp_path / "ann_honest.png"
    annotate.render(
        gray_demo,
        [{"kind": "angle", "value": 45.0, "text": "45°", "bbox": [60, 60, 40, 20], "confidence": 0.9}],
        {"ok": True, "part_type": "cylinder", "measurements": [{"what": "OD", "measured": "20 mm"}], "zone_bottom": 300, "unit": "mm"},
        out_ann,
        notes_info=None,
    )
    assert out_ann.is_file() and out_ann.stat().st_size > 2000

    # 2. FastAPI /crop-ocr + move + renumber end-to-end
    pdf_path = _build_vector_pdf_with_balloons(tmp_path / "step4b_vec.pdf")
    fb_dir = tmp_path / "fb_step4b"
    with SessionLocal() as db:
        with pdf_path.open("rb") as fh:
            up_res = upload_inspection_drawing(file=UploadFile(filename="step4b_vec.pdf", file=io.BytesIO(fh.read())), db=db)
        pid = up_res["project_id"]
        try:
            proj_data = get_inspection_project(pid, db=db)
            assert "layout" in proj_data and "drawing_size" in proj_data
            assert "missing_balloons" in proj_data and "balloon_sequence_warnings" in proj_data

            # Run crop-ocr on an existing callout region -> returns source='added' row with parsed value
            crop_out = crop_ocr_callout(pid, CropOcrBody(bbox=[220, 120, 175, 50]), db=db)
            new_row = crop_out["row"]
            assert new_row["source"] == "added"
            assert isinstance(new_row["balloon"], int) and new_row["balloon"] >= 4
            assert new_row["bbox"] == [220, 120, 175, 50]

            rows = list(proj_data["rows"])
            inspect_rows = [r for r in rows if r["category"] == "inspectable"]
            assert len(inspect_rows) >= 2
            moved_target = inspect_rows[0]
            renum_target = inspect_rows[1]

            for r in rows:
                if r["id"] == moved_target["id"]:
                    r["bbox"] = [r["bbox"][0] + 15, r["bbox"][1] + 10, r["bbox"][2], r["bbox"][3]]
                elif r["id"] == renum_target["id"]:
                    r["balloon"] = 77
            rows.append(new_row)

            req_body = ReviewUpdateBody(
                rows=[EditableRow(**{k: r.get(k) for k in EditableRow.model_fields if k in r}) for r in rows],
                deleted_ids=[],
                save_feedback=True,
            )
            upd = update_inspection_report(pid, body=req_body, feedback_dir=str(fb_dir), db=db)
            assert upd["feedback_saved"] == 3  # 1 add + 1 move + 1 renumber
            actions = {rec["action"] for rec in get_feedback_summary(feedback_dir=str(fb_dir))["records"]}
            assert actions == {"add", "move", "renumber"}
        finally:
            delete_project(pid, db=db)


def test_corrupt_xlsx_triggers_is_zipfile_regeneration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A truncated/corrupt inspection_report.xlsx is detected by zipfile.is_zipfile and regenerated cleanly."""
    import zipfile
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import report as insp_report
    from inspection.api import _inspection_dir, get_inspection_project, upload_inspection_drawing

    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    pdf_path = _build_vector_pdf_with_balloons(tmp_path / "corrupt_xlsx.pdf")
    with SessionLocal() as db:
        with pdf_path.open("rb") as fh:
            up_res = upload_inspection_drawing(file=UploadFile(filename="corrupt_xlsx.pdf", file=io.BytesIO(fh.read())), db=db)
        pid = up_res["project_id"]
        try:
            xlsx_path = _inspection_dir(pid) / "inspection_report.xlsx"
            assert zipfile.is_zipfile(xlsx_path)
            xlsx_path.write_bytes(b"corrupted-not-a-zip-stream")
            assert not zipfile.is_zipfile(xlsx_path)

            body = get_inspection_project(pid, db=db)
            assert body["report_error"] is None
            assert len(body["rows"]) >= 1
            assert zipfile.is_zipfile(xlsx_path)
            wb = load_workbook(xlsx_path, data_only=False)
            assert "Inspection Report" in wb.sheetnames
        finally:
            delete_project(pid, db=db)


def test_bad_zipfile_during_report_generation_returns_report_error_not_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If BadZipFile occurs during report generation, GET /projects/{pid} returns 200 + report_error instead of 500."""
    import zipfile
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import api as insp_api
    from inspection import report as insp_report

    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    pdf_path = _build_vector_pdf_with_balloons(tmp_path / "badzip_graceful.pdf")
    with SessionLocal() as db:
        with pdf_path.open("rb") as fh:
            up_res = insp_api.upload_inspection_drawing(
                file=UploadFile(filename="badzip_graceful.pdf", file=io.BytesIO(fh.read())),
                db=db,
            )
        pid = up_res["project_id"]
        try:
            def _boom(*args, **kwargs):  # noqa: ANN002, ANN003
                raise zipfile.BadZipFile("File is not a zip file")

            monkeypatch.setattr(insp_api, "generate_inspection_reports", _boom)
            body = insp_api.get_inspection_project(pid, refresh=True, db=db)
            assert body["report_error"] and "BadZipFile" in body["report_error"]
            assert len(body["rows"]) >= 1
        finally:
            delete_project(pid, db=db)


def test_concurrent_get_project_refresh_is_serialized_and_produces_valid_xlsx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent refresh calls for the same project are serialized by _project_lock and yield a valid .xlsx."""
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import report as insp_report
    from inspection.api import _inspection_dir, get_inspection_project, upload_inspection_drawing

    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    pdf_path = _build_vector_pdf_with_balloons(tmp_path / "concurrent_refresh.pdf")
    with SessionLocal() as db:
        with pdf_path.open("rb") as fh:
            up_res = upload_inspection_drawing(
                file=UploadFile(filename="concurrent_refresh.pdf", file=io.BytesIO(fh.read())),
                db=db,
            )
        pid = up_res["project_id"]

    def _worker() -> dict:
        with SessionLocal() as thread_db:
            return get_inspection_project(pid, refresh=True, db=thread_db)

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: _worker(), range(4)))
        assert all(res["report_error"] is None for res in results)
        xlsx_path = _inspection_dir(pid) / "inspection_report.xlsx"
        assert zipfile.is_zipfile(xlsx_path)
        wb = load_workbook(xlsx_path, data_only=False)
        assert "Inspection Report" in wb.sheetnames
    finally:
        with SessionLocal() as db:
            delete_project(pid, db=db)


def test_a3_numbering_order_setting_defaults_to_reading_and_toggles_clockwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A3: API exposes settings with numbering_order='reading' default and updates cleanly to 'clockwise'."""
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import report as insp_report
    from inspection.api import (
        InspectionSettingsBody,
        get_inspection_project,
        update_inspection_settings,
        upload_inspection_drawing,
    )

    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    inch_img = Path(__file__).resolve().parent.parent / "samples" / "demo_block_inches.webp"
    with SessionLocal() as db:
        with inch_img.open("rb") as fh:
            up_res = upload_inspection_drawing(
                file=UploadFile(filename="demo_block_inches.webp", file=io.BytesIO(fh.read())),
                db=db,
            )
        pid = up_res["project_id"]
        try:
            assert up_res["settings"]["numbering_order"] == "reading"
            got_default = get_inspection_project(pid, db=db)
            assert got_default["settings"]["numbering_order"] == "reading"

            updated = update_inspection_settings(
                pid,
                InspectionSettingsBody(numbering_order="clockwise"),
                db=db,
            )
            assert updated["settings"]["numbering_order"] == "clockwise"
            reloaded = get_inspection_project(pid, db=db)
            assert reloaded["settings"]["numbering_order"] == "clockwise"
        finally:
            delete_project(pid, db=db)


def test_two_step_verification_and_clarity_api_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-step verification recovers split tolerances, unlinked balloon->ref items, general tolerances, and exposes clarity/verification via API."""
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import report as insp_report
    from inspection.api import _public_response, get_inspection_project, upload_inspection_drawing
    from inspection.parser import parse_dimension

    # 1. Synthetic two-step recovery check
    gray = np.full((600, 900), 255, dtype=np.uint8)
    # Draw ink resembling ± in the 30px gap between [100..138, 100..145] and [168..218, 100..145]
    cv2.line(gray, (143, 120), (162, 120), 20, 3)
    cv2.line(gray, (152, 110), (152, 130), 20, 3)
    cv2.line(gray, (143, 136), (162, 136), 20, 3)

    c_left = {
        "id": "c_left",
        "cls": "dimension",
        "bbox": [100, 100, 38, 45],
        "text": "31",
        "confidence": 0.98,
        "source": "pdf",
        "parsed": parse_dimension("31"),
        "balloon_number": 1,
        "balloon_source": "existing",
        "association_method": "leader_line",
    }
    c_right = {
        "id": "c_right",
        "cls": "dimension",
        "bbox": [168, 100, 50, 45],
        "text": "0.2",
        "confidence": 0.98,
        "source": "pdf",
        "parsed": parse_dimension("0.2"),
        "balloon_number": None,
        "balloon_source": None,
    }
    c_gen = {
        "id": "c_gen",
        "cls": "dimension",
        "bbox": [400, 100, 55, 30],
        "text": "25.4",
        "confidence": 0.98,
        "source": "pdf",
        "parsed": parse_dimension("25.4"),
        "balloon_number": 3,
        "balloon_source": "existing",
    }
    ref_25 = {
        "id": "ref_25",
        "cls": "dimension",
        "bbox": [520, 240, 55, 25],
        "text": "(25)",
        "confidence": 0.95,
        "source": "pdf",
        "parsed": parse_dimension("(25)"),
        "balloon_number": None,
        "balloon_source": None,
    }
    b_unlinked = {
        "id": "b_2",
        "cls": "balloon",
        "bbox": [240, 236, 70, 30],
        "text": "2",
        "confidence": 1.0,
        "source": "opencv+pdf",
        "balloon_number": 2,
        "balloon_source": "existing",
        "linked_to_id": None,
    }
    base_assoc = {
        "characteristics": [c_left, c_right, c_gen],
        "reference_items": [ref_25],
        "balloons": [b_unlinked],
        "datum_links": [],
        "notes": [],
        "has_existing_balloons": True,
    }
    layout = {
        "title_block": {
            "bbox": [650, 450, 220, 120],
            "metadata": {},
            "units": "mm",
            "general_tolerances": "0 PLACE ±1  1 PLACE ±0.25",
        },
        "views": [],
    }
    val1 = validate_items(base_assoc, layout)
    val2 = verify_and_recover_results(
        val1,
        [],
        [],
        layout,
        gray,
        image_clarity={"is_clear": True, "quality": "clear", "message": ""},
    )
    verif = val2["verification"]
    assert verif["two_step_verified"] is True
    assert verif["step2_recovered"]["split_tolerances_merged"] == 1
    assert verif["step2_recovered"]["unlinked_balloons_linked"] == 1
    assert verif["step2_recovered"]["general_tolerances_applied"] >= 1
    merged_item = next(c for c in val2["characteristics"] if c.get("balloon_number") == 1)
    assert merged_item["text"] == "31 ± 0.2"
    assert merged_item["parsed"]["tol_plus"] == pytest.approx(0.2)
    assert merged_item["parsed"]["min"] == pytest.approx(30.8)
    assert merged_item["parsed"]["max"] == pytest.approx(31.2)
    linked_ref = next(c for c in val2["characteristics"] if c.get("balloon_number") == 2)
    assert linked_ref["parsed"]["nominal"] == pytest.approx(25.0)
    assert linked_ref["parsed"]["is_reference"] is False

    # Overlay warning renders cleanly for unclear images
    val2_unclear = dict(val2)
    val2_unclear["image_clarity"] = {"is_clear": False, "quality": "unclear", "message": "Please upload a clear image."}
    overlay_path = render_debug_overlay(gray, val2_unclear, layout, out_path=tmp_path / "unclear_overlay.png")
    assert Path(overlay_path).is_file()

    # 2. API response exposes clarity_warning, image_clarity & verification
    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    inch_img = Path(__file__).resolve().parent.parent / "samples" / "demo_block_inches.webp"
    with SessionLocal() as db:
        with inch_img.open("rb") as fh:
            up_res = upload_inspection_drawing(
                file=UploadFile(filename="demo_block_inches.webp", file=io.BytesIO(fh.read())),
                db=db,
            )
        pid = up_res["project_id"]
        try:
            got = get_inspection_project(pid, db=db)
            assert got["image_clarity"]["is_clear"] is True
            assert got["clarity_warning"] is None
            assert got["verification"]["two_step_verified"] is True
            mock_unclear = _public_response(
                pid,
                {
                    "drawing_name": "blurry.png",
                    "layout": {},
                    "validated": val2_unclear,
                    "drawing_info": {"image_clarity": val2_unclear["image_clarity"], "verification": verif},
                },
            )
            assert mock_unclear["image_clarity"]["is_clear"] is False
            assert "upload a clear image" in (mock_unclear["clarity_warning"] or "").lower()
        finally:
            delete_project(pid, db=db)


def test_printable_balloon_sheet_and_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shop-floor printable balloon sheet preserves existing overlay/original modes and exposes printable PNG & PDF downloads."""
    from fastapi.datastructures import UploadFile
    from PIL import Image
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import report as insp_report
    from inspection.api import download_inspection_artifact, get_inspection_project, upload_inspection_drawing
    from inspection.parser import parse_dimension

    # 1. Standalone renderer preserves sheet dimensions (W x H) for 1:1 canvas alignment
    gray = np.full((600, 900), 255, dtype=np.uint8)
    cv2.rectangle(gray, (40, 40), (860, 560), 0, 2)
    val_mock = {
        "all_items": [
            {
                "id": "c1",
                "cls": "linear_dim",
                "bbox": [180, 140, 110, 28],
                "text": "28 ±0.1",
                "balloon_number": 1,
                "parsed": parse_dimension("28 ±0.1"),
            },
            {
                "id": "c2",
                "cls": "gdt_frame",
                "bbox": [350, 220, 140, 32],
                "text": "⊥ 0.05 A",
                "balloon_number": 2,
                "parsed": {"kind": "GDT", "classification": "KEY"},
            },
        ],
        "notes": [
            {
                "id": "n1",
                "cls": "note",
                "bbox": [120, 420, 260, 24],
                "text": "BREAK SHARP EDGES",
                "balloon_number": 3,
                "parsed": {"note_number": 3},
            }
        ],
        "reference_items": [
            {
                "id": "r1",
                "cls": "linear_dim",
                "bbox": [520, 420, 80, 24],
                "text": "(12)",
                "balloon_number": 4,
                "parsed": {"is_reference": True, "kind": "REFERENCE"},
            }
        ],
        "verification": {"two_step_verified": True},
        "image_clarity": {"is_clear": True, "quality": "clear", "message": ""},
    }
    out_png = render_printable_balloon_sheet(gray, val_mock, out_path=tmp_path / "shop_print.png", title="Test Part")
    assert Path(out_png).is_file()
    with Image.open(out_png) as im:
        assert im.size == (900, 600)
        # Ensure notes from val_mock["notes"] (not just all_items) are boxed cleanly on the print sheet
        arr = np.array(im)
        note_edge_region = arr[410:455, 110:390]
        assert int(np.sum(np.min(note_edge_region, axis=2) < 235)) > 100

    # 2. API generates and serves both printable PNG & PDF without removing overlay/original
    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    inch_img = Path(__file__).resolve().parent.parent / "samples" / "demo_block_inches.webp"
    with SessionLocal() as db:
        with inch_img.open("rb") as fh:
            up_res = upload_inspection_drawing(
                file=UploadFile(filename="demo_block_inches.webp", file=io.BytesIO(fh.read())),
                db=db,
            )
        pid = up_res["project_id"]
        try:
            got = get_inspection_project(pid, db=db)
            assert "/download/overlay" in got["urls"]["overlay"]
            assert "/download/original" in got["urls"]["original"]
            assert "/download/printable?" in got["urls"]["printable"]
            assert "/download/printable_pdf?" in got["urls"]["printable_pdf"]

            dl_png = download_inspection_artifact(pid, "printable", db=db)
            dl_pdf = download_inspection_artifact(pid, "printable_pdf", db=db)
            assert Path(dl_png.path).is_file() and Path(dl_png.path).read_bytes().startswith(b"\x89PNG")
            assert Path(dl_pdf.path).is_file() and Path(dl_pdf.path).read_bytes().startswith(b"%PDF-")
        finally:
            delete_project(pid, db=db)


def test_balloon_modes_preserve_by_default_and_keep_fresh_as_an_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep printed balloon numbers by default; fresh numbering remains an explicit option."""
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import report as insp_report
    from inspection.api import get_inspection_project, update_inspection_settings, InspectionSettingsBody, upload_inspection_drawing

    gray = np.full((600, 900), 255, dtype=np.uint8)
    cv2.rectangle(gray, (40, 40), (860, 560), 0, 2)
    detected_with_printed = [
        {"id": "b1", "cls": "balloon", "bbox": [100, 120, 40, 24], "text": "13", "balloon_number": 13},
        {"id": "c1", "cls": "linear_dim", "bbox": [220, 120, 90, 24], "text": "28 ±0.1", "parsed": {"nominal": 28.0, "tol_plus": 0.1, "tol_minus": 0.1}},
        {"id": "c2", "cls": "diameter_dim", "bbox": [220, 200, 110, 24], "text": "Ø12 ±0.05", "parsed": {"nominal": 12.0, "tol_plus": 0.05, "tol_minus": 0.05}},
        {"id": "n1", "cls": "note", "bbox": [120, 420, 240, 24], "text": "DEBURR EDGES", "balloon_number": 7, "parsed": {"note_number": 7}},
    ]
    assoc_fresh = associate_characteristics(gray, detected_with_printed, {}, ignore_existing_balloons=True)
    assert assoc_fresh["has_existing_balloons"] is False
    assert assoc_fresh["existing_balloons_ignored"] is True
    assert assoc_fresh["missing_balloons"] == []
    assert [c["balloon_number"] for c in assoc_fresh["characteristics"]] == [1, 2]
    assert [n["balloon_number"] for n in assoc_fresh["notes"]] == [3]

    # End-to-end API preserves printed balloon numbers by default.
    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    vec_pdf = _build_vector_pdf_with_balloons(tmp_path / "fresh_vec.pdf")
    with SessionLocal() as db:
        with vec_pdf.open("rb") as fh:
            up_res = upload_inspection_drawing(file=UploadFile(filename="fresh_vec.pdf", file=io.BytesIO(fh.read())), db=db)
        pid = up_res["project_id"]
        try:
            got_pres = get_inspection_project(pid, db=db)
            assert got_pres["settings"]["balloon_mode"] == "preserve_existing"
            assert got_pres["missing_balloons"] == []
            insp_b = [r["balloon"] for r in got_pres["rows"] if r["category"] == "inspectable"]
            assert {1, 2, 3}.issubset(set(insp_b))

            got_fresh = update_inspection_settings(pid, InspectionSettingsBody(balloon_mode="fresh"), db=db)
            assert got_fresh["settings"]["balloon_mode"] == "fresh"
            assert got_fresh["missing_balloons"] == []
            fresh_b = [r["balloon"] for r in got_fresh["rows"] if r["category"] == "inspectable"]
            assert fresh_b == list(range(1, len(fresh_b) + 1))
        finally:
            delete_project(pid, db=db)


def test_recommended_column_order_roundtrip_persistence_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editable Parameter, Name/Part Description, Specification, Category, Description, Key Parameter, optional View persist to API, Excel, PDF & JSON."""
    from fastapi.datastructures import UploadFile
    from app.db import SessionLocal
    from app.modules.drawing_to_3d.routes import delete_project
    from inspection import report as insp_report
    from inspection.api import (
        EditableRow,
        ReviewUpdateBody,
        download_inspection_artifact,
        get_inspection_project,
        update_inspection_report,
        upload_inspection_drawing,
    )

    monkeypatch.setattr(insp_report, "_find_libreoffice", lambda: None)
    vec_pdf = _build_vector_pdf_with_balloons(tmp_path / "cols_vec.pdf")
    with SessionLocal() as db:
        with vec_pdf.open("rb") as fh:
            up_res = upload_inspection_drawing(file=UploadFile(filename="cols_vec.pdf", file=io.BytesIO(fh.read())), db=db)
        pid = up_res["project_id"]
        try:
            proj = get_inspection_project(pid, db=db)
            rows = list(proj["rows"])
            target = next(r for r in rows if r["category"] == "inspectable")
            orig_source = target["source"]

            # Edit every recommended column including clearing optional View
            target["parameter"] = "17.50 +/- 0.20 (extracted)"
            target["part_description"] = "Main Pulley Bore"
            target["characteristic"] = "Ø17.50 ±0.20"
            target["specification"] = "Ø17.50 ±0.20"
            target["type"] = "diameter"
            target["description"] = "Check with bore gauge after finish grind"
            target["notes"] = "Check with bore gauge after finish grind"
            target["classification"] = "KEY"
            target["view"] = ""

            req = ReviewUpdateBody(
                rows=[EditableRow(**{k: r.get(k) for k in EditableRow.model_fields if k in r}) for r in rows],
                deleted_ids=[],
                save_feedback=False,
                rebuild_3d=False,
            )
            upd = update_inspection_report(pid, body=req, db=db)
            saved_row = next(r for r in upd["rows"] if r["id"] == target["id"])
            assert saved_row["parameter"] == "17.50 +/- 0.20 (extracted)"
            assert saved_row["part_description"] == "Main Pulley Bore"
            assert saved_row["specification"] == "Ø17.50 ±0.20"
            assert saved_row["characteristic"] == "Ø17.50 ±0.20"
            assert saved_row["type"] == "diameter"
            assert saved_row["description"] == "Check with bore gauge after finish grind"
            assert saved_row["classification"] == "KEY"
            assert saved_row["key_parameter"] == "KEY"
            assert saved_row["view"] == ""
            assert saved_row["source"] == orig_source  # preserved internally

            # Reload from cached state to confirm persistence
            reloaded = get_inspection_project(pid, db=db)
            reloaded_row = next(r for r in reloaded["rows"] if r["id"] == target["id"])
            assert reloaded_row["part_description"] == "Main Pulley Bore"
            assert reloaded_row["description"] == "Check with bore gauge after finish grind"
            assert reloaded_row["view"] == ""

            # Verify Excel columns & values match updated order (Parameter & View removed, Category between Name/Part Description and Specification)
            xlsx_path = Path(download_inspection_artifact(pid, "xlsx", db=db).path)
            wb = load_workbook(xlsx_path, data_only=False)
            ws = wb["Inspection Report"]
            hdrs = [ws.cell(1, c).value for c in range(1, 16)]
            assert hdrs[:6] == [
                "Serial / Balloon Number",
                "Name / Part Description",
                "Category",
                "Specification",
                "Description",
                "Key Parameter",
            ]
            assert "Parameter" not in hdrs
            assert "View" not in hdrs
            match_r = next(r for r in range(2, ws.max_row + 1) if ws.cell(r, 2).value == "Main Pulley Bore")
            assert ws.cell(match_r, 3).value == "diameter"
            assert ws.cell(match_r, 4).value == "Ø17.50 ±0.20"
            assert ws.cell(match_r, 5).value == "Check with bore gauge after finish grind"
            assert ws.cell(match_r, 6).value == "KEY"

            # Verify PDF & JSON contain edited values
            pdf_doc = fitz.open(Path(download_inspection_artifact(pid, "pdf", db=db).path))
            pdf_txt = "\n".join(pg.get_text("text") for pg in pdf_doc)
            pdf_doc.close()
            assert "Main Pulley Bore" in pdf_txt
            assert "Check with bore gauge" in pdf_txt

            json_payload = json.loads(Path(download_inspection_artifact(pid, "json", db=db).path).read_text(encoding="utf-8"))
            jrow = next(r for r in json_payload["report_rows"] if r["id"] == target["id"])
            assert jrow["part_description"] == "Main Pulley Bore"
            assert jrow["parameter"] == "17.50 +/- 0.20 (extracted)"
            assert jrow["description"] == "Check with bore gauge after finish grind"
        finally:
            delete_project(pid, db=db)
