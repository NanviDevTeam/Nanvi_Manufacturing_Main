"""Pytest suite for Stage 8: validate3d.py (bbox, density weight, reprojection, GLB) + UI/API rebuild."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import fitz
import numpy as np
import pytest
from fastapi import UploadFile

from app.db import SessionLocal
from app.main import app, index
from app.modules.drawing_to_3d.routes import delete_project
from inspection.api import (
    FeaturesUpdateBody,
    build_inspection_3d,
    download_inspection_artifact,
    update_inspection_features,
    upload_inspection_drawing,
)
from inspection.associate import associate_characteristics
from inspection.build3d import build_solid_from_features
from inspection.detect import detect_items
from inspection.features import extract_features
from inspection.feedback import list_feedback_records
from inspection.ingest import ingest_drawing
from inspection.layout import analyze_layout
from inspection.parser import parse_dimension
from inspection.validate import validate_items
from inspection.validate3d import (
    check_bounding_box,
    check_material_weight,
    lookup_material_density,
    parse_drawing_weight_grams,
    reproject_and_score,
    validate_3d_model,
)
from inspection.views import analyze_views


def _build_spacer_vector_pdf(path: Path, *, weight_text: str = "WEIGHT: 128 g approx") -> Path:
    """Create a realistic vector spacer PDF (TURNED: Ø24 OD, L=46.9, Ø10.3 thru, 2x Ø17.5x3 cbore, SAE 1020)."""
    doc = fitz.open()
    pg = doc.new_page(width=1100, height=780)
    sh = pg.new_shape()

    # Outer border + Title block
    sh.draw_rect(fitz.Rect(20, 20, 1080, 760))
    sh.draw_rect(fitz.Rect(680, 595, 1060, 745))

    # Top/End view (concentric circles: OD 24 -> r=80, cbore 17.5 -> r=58, thru 10.3 -> r=34)
    sh.draw_circle(fitz.Point(280, 230), 80)
    sh.draw_circle(fitz.Point(280, 230), 58)
    sh.draw_circle(fitz.Point(280, 230), 34)

    # Section A-A view (rectangular spacer side profile 46.9 x 24 at ~6.67 px/mm -> ~313 x 160 px)
    sh.draw_rect(fitz.Rect(200, 460, 513, 620))
    sh.draw_line(fitz.Point(200, 482), fitz.Point(220, 482))  # cbore step
    sh.draw_line(fitz.Point(220, 482), fitz.Point(220, 598))
    sh.draw_line(fitz.Point(200, 598), fitz.Point(220, 598))

    sh.finish(color=(0, 0, 0), width=1.8)
    sh.commit()

    # Cutting arrows A - A
    pg.insert_text((170, 235), "A", fontsize=14)
    pg.insert_text((385, 235), "A", fontsize=14)
    pg.insert_text((310, 648), "SECTION A-A", fontsize=13)

    pg.insert_text((240, 125), "Ø24 ±0.2", fontsize=14)
    pg.insert_text((245, 345), "2x 45° / 0.5", fontsize=13)
    pg.insert_text((310, 445), "46.9 ±0.2", fontsize=14)
    pg.insert_text((215, 515), "Ø10.3 +0.2/0", fontsize=13)
    pg.insert_text((350, 535), "2x Ø17.5 ±0.2", fontsize=13)
    pg.insert_text((365, 560), "2x 3 ±0.1", fontsize=13)

    # Title block: SAE 1020 steel (7.85 g/cm^3), weight (~128 g)
    pg.insert_text((700, 625), "MATERIAL: SAE 1020 STEEL", fontsize=11)
    pg.insert_text((700, 650), "DWG NO: SPC-2401  REV: A", fontsize=11)
    pg.insert_text((700, 675), "UNITS: mm  SCALE: 1:1", fontsize=11)
    pg.insert_text((700, 700), weight_text, fontsize=11)

    doc.save(path)
    doc.close()
    return path


def test_material_density_and_weight_parsing_with_mismatch_flag() -> None:
    d_steel, _ = lookup_material_density("SAE 1018 CARBON STEEL")
    assert d_steel == pytest.approx(7.85)
    d_en1apb, _ = lookup_material_density("EN1APb")
    assert d_en1apb == pytest.approx(7.85)
    d_alu, _ = lookup_material_density("Aluminum 7075-T6")
    assert d_alu == pytest.approx(2.81)

    assert parse_drawing_weight_grams("128 g approx") == pytest.approx(128.0)
    assert parse_drawing_weight_grams("0.341 kg") == pytest.approx(341.0)
    assert parse_drawing_weight_grams("WEIGHT (GR) 82") == pytest.approx(82.0)

    # 10 x 10 x 10 cm = 1000 cm^3 block of 7075 Al -> 2810 g
    dummy_build = {"ok": True, "volume_mm3": 1000.0 * 1000.0, "bounding_box_mm": {"xlen": 100.0, "ylen": 100.0, "zlen": 100.0}}
    ok_wt = check_material_weight(dummy_build, material_override="Aluminum 7075", drawing_weight_override="2.80 kg")
    assert ok_wt["passed"] is True

    # >10% mismatch -> failed!
    bad_wt = check_material_weight(dummy_build, material_override="Aluminum 7075", drawing_weight_override="1.50 kg")
    assert bad_wt["passed"] is False
    assert bad_wt["relative_diff"] > 0.10


@pytest.mark.parametrize(("drawing_unit", "px_per_unit"), [("mm", 1.0), ("in", 25.4)])
def test_reprojection_uses_calibrated_drawing_scale(
    tmp_path: Path,
    drawing_unit: str,
    px_per_unit: float,
) -> None:
    trimesh = pytest.importorskip("trimesh")
    gray = np.full((220, 280), 255, dtype=np.uint8)
    cv2.rectangle(gray, (90, 60), (190, 160), 0, 2)
    cv2.rectangle(gray, (10, 10), (55, 55), 0, 2)
    views = {
        "unit": drawing_unit,
        "views": [
            {
                "id": 1,
                "label": "Front View",
                "type": "front",
                "bbox": [40, 20, 200, 180],
                "ignore_for_inspection": False,
                "dims_in_view": [],
                "scale": {"px_per_unit": px_per_unit, "calibrated": True},
            },
            {
                "id": 2,
                "label": "Detail A",
                "type": "detail",
                "bbox": [0, 0, 70, 70],
                "ignore_for_inspection": False,
                "dims_in_view": [],
                "scale": {"px_per_unit": px_per_unit, "calibrated": True},
            },
        ],
    }

    scores = []
    for name, size in (("matching", 100), ("undersized", 50)):
        stl_path = tmp_path / f"{name}.stl"
        trimesh.creation.box(extents=[size, size, size]).export(str(stl_path))
        result = reproject_and_score(
            {"stl_path": str(stl_path)},
            views,
            gray,
            part_class="PRISMATIC",
        )
        scores.append(result["view_scores"][0])

    assert scores[0]["calibrated_scale_used"] is True
    assert scores[0]["px_per_mm"] == pytest.approx(1.0)
    assert scores[0]["score"] > scores[1]["score"] + 0.25
    assert len(result["view_scores"]) == 1
    assert result["view_scores"][0]["view_type"] == "front"


def test_stage8_end_to_end_spacer_pdf_turned_and_mounting_block_prismatic(tmp_path: Path) -> None:
    """Full Stages 1->8 end-to-end on (1) Turned Spacer PDF and (2) Prismatic Mounting Block."""
    # --- 1. TURNED SPACER PDF ---
    spacer_pdf = _build_spacer_vector_pdf(tmp_path / "spacer_turned.pdf", weight_text="WEIGHT: 128 g approx")
    pg = ingest_drawing(spacer_pdf, max_pages=1)[0]
    layout = analyze_layout(pg.gray_image, pg.tokens, pg.callouts)
    det = detect_items(pg.gray_image, pg.tokens, pg.callouts, layout)
    assoc = associate_characteristics(pg.gray_image, det["items"], layout)
    val = validate_items(assoc, layout)
    views_res = analyze_views(val, layout=layout, gray=pg.gray_image, tokens=pg.tokens, out_path=tmp_path / "spacer_views.json")
    assert views_res["part_classification"]["part_class"] == "TURNED"

    feats = extract_features(views_res, val["characteristics"], layout=layout, gray=pg.gray_image)
    b3d = build_solid_from_features(feats, out_dir=tmp_path / "spacer_cad", stem="spacer")
    assert b3d["ok"] is True

    v3d = validate_3d_model(b3d, feats, views_result=views_res, layout=layout, gray=pg.gray_image, out_dir=tmp_path / "spacer_cad", stem="spacer")
    assert v3d["bounding_box"]["passed"] is True
    assert v3d["weight"]["passed"] is True  # ~123g SAE 1020 steel vs 128g approx (<5% diff!)
    assert v3d["reprojection"]["match_score"] is not None
    assert Path(v3d["reprojection"]["overlay_path"]).is_file()
    assert Path(v3d["glb_path"]).is_file()
    assert v3d["needs_review"] is False

    # Force a >10% weight mismatch -> must set needs_review=True with clear message
    v3d_bad_wt = validate_3d_model(b3d, feats, views_result=views_res, layout=layout, gray=pg.gray_image, drawing_weight_override="250 g")
    assert v3d_bad_wt["weight"]["passed"] is False
    assert v3d_bad_wt["needs_review"] is True
    assert any("Weight mismatch" in m for m in v3d_bad_wt["messages"])

    # --- 2. PRISMATIC MOUNTING BLOCK (`samples/plate_120x80x10.pdf` / `samples/demo_block_inches.webp`) ---
    for sample_rel in ("samples/plate_120x80x10.pdf", "samples/demo_block_inches.webp"):
        sample_p = Path(__file__).resolve().parent.parent / sample_rel
        if not sample_p.exists():
            continue
        p_pg = ingest_drawing(sample_p, max_pages=1)[0]
        p_lay = analyze_layout(p_pg.gray_image, p_pg.tokens, p_pg.callouts)
        p_det = detect_items(p_pg.gray_image, p_pg.tokens, p_pg.callouts, p_lay)
        p_assoc = associate_characteristics(p_pg.gray_image, p_det["items"], p_lay)
        p_val = validate_items(p_assoc, p_lay)
        p_views = analyze_views(p_val, layout=p_lay, gray=p_pg.gray_image, tokens=p_pg.tokens)
        assert p_views["part_classification"]["part_class"] == "PRISMATIC"

        p_feats = extract_features(p_views, p_val["characteristics"], layout=p_lay, gray=p_pg.gray_image)
        sub = tmp_path / sample_p.stem
        p_build = build_solid_from_features(p_feats, out_dir=sub, stem=sample_p.stem)
        p_v3d = validate_3d_model(p_build, p_feats, views_result=p_views, layout=p_lay, gray=p_pg.gray_image, out_dir=sub, stem=sample_p.stem)
        assert "bounding_box" in p_v3d
        assert "weight" in p_v3d
        assert "reprojection" in p_v3d
        if p_build["ok"]:
            assert Path(p_build["step_path"]).is_file()
            assert Path(p_build["stl_path"]).is_file()
            assert Path(p_v3d["glb_path"]).is_file()


def test_stage8_ui_viewer_feature_edit_rebuild_and_feedback(tmp_path: Path) -> None:
    """Verify UI has Three.js wireframe/section-cut/feature-editor/download links + API rebuild saves feedback."""
    paths = set(app.openapi()["paths"].keys())
    assert "/api/inspection/projects/{pid}/build3d" in paths
    assert "/api/inspection/projects/{pid}/features" in paths

    html_text = Path(index().path).read_text(encoding="utf-8")
    app_js = (Path(__file__).resolve().parent.parent / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "/static/nanvi_logo.png" in html_text
    assert 'id="sectionCutToggle"' in html_text
    assert 'id="inspFeatureTbl"' in html_text
    assert 'id="dlInsp3dStep"' in html_text
    assert 'id="dlInsp3dStl"' in html_text
    assert 'id="dlInsp3dXlsx"' in html_text
    assert 'id="dlInsp3dPdf"' in html_text
    assert "if (!stage3d) stage3d = await runInspectionBuild3d(true, false);" in app_js
    assert "if (!stage3d && !isUnclearImg)" not in app_js
    assert "Provisional model only:" in app_js

    spacer_pdf = _build_spacer_vector_pdf(tmp_path / "ui_spacer.pdf")
    fb_dir = tmp_path / "fb_3d"

    with SessionLocal() as db:
        with spacer_pdf.open("rb") as fh:
            up_res = upload_inspection_drawing(file=UploadFile(filename="ui_spacer.pdf", file=io.BytesIO(fh.read())), db=db)
        pid = up_res["project_id"]

        try:
            res_3d = build_inspection_3d(pid, refresh=True, db=db)
            assert res_3d["build3d"]["ok"] is True
            assert Path(download_inspection_artifact(pid, "step", db=db).path).is_file()
            assert Path(download_inspection_artifact(pid, "stl", db=db).path).is_file()
            assert Path(download_inspection_artifact(pid, "glb", db=db).path).is_file()
            assert Path(download_inspection_artifact(pid, "reprojection", db=db).path).is_file()

            # Edit outer_cylinder diameter 24 -> 30 via feature endpoint -> rebuild + save to /feedback/
            edited_feats = [dict(f) for f in res_3d["feature_spec"]["features"]]
            outer_idx = next(i for i, f in enumerate(edited_feats) if f.get("type") == "outer_cylinder")
            edited_feats[outer_idx]["diameter"] = 30.0

            rebuilt = update_inspection_features(
                pid,
                body=FeaturesUpdateBody(features=edited_feats, part_class="TURNED", unit="mm", save_feedback=True),
                feedback_dir=str(fb_dir),
                db=db,
            )
            assert rebuilt["build3d"]["ok"] is True
            assert rebuilt["build3d"]["bounding_box_mm"]["xlen"] == pytest.approx(30.0, abs=0.1)
            assert rebuilt["feedback_saved"] == 1

            fb_recs = list_feedback_records(fb_dir)
            assert fb_recs["total_records"] == 1
            assert fb_recs["yolo_images"] == 1
            assert fb_recs["yolo_labels"] == 1
        finally:
            delete_project(pid, db=db)
