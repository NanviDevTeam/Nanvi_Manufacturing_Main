"""Tests for Diagram/BoC-Table placement & table-driven 3D CAD rebuild (without disturbing 3D models)."""

from __future__ import annotations

import io
import re
import sys
from collections import Counter
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, ImageDraw
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import Base  # noqa: E402
from app.modules.drawing_to_3d import services  # noqa: E402
from inspection import api as insp_api  # noqa: E402
from inspection.features import extract_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = ROOT / "app" / "static" / "index.html"


def _screen_block(html: str, screen_id: str) -> str:
    m = re.search(
        rf'<section[^>]*data-screen="{screen_id}"[^>]*>(.*?)</section>',
        html,
        re.DOTALL,
    )
    assert m is not None, f'Could not find data-screen="{screen_id}" section'
    return m.group(1)


def test_diagram_in_module2_table_in_module3_and_3d_preserved() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")

    ids = re.findall(r'\bid="([^"]+)"', html)
    dups = {k: v for k, v in Counter(ids).items() if v > 1}
    assert not dups, f"Duplicate DOM IDs found in index.html: {dups}"

    s2 = _screen_block(html, "2")
    s3 = _screen_block(html, "3")
    s4 = _screen_block(html, "4")
    s9 = _screen_block(html, "9")

    # Diagram lives in Module 2 (Measurement Feasibility Study)
    for dom_id in ("inspImgPane", "inspReviewImg", "inspImgCanvas", "inspCanvasModeSeg", "inspImgModeSeg"):
        assert f'id="{dom_id}"' in s2, f"Expected diagram element #{dom_id} inside Module 2"
        assert f'id="{dom_id}"' not in s9, f"Did not expect moved diagram element #{dom_id} inside Module 9"

    # Characteristics-to-3D table lives in Module 3 (Manufacturing Feasibility Study)
    for dom_id in ("inspReviewTbl", "inspValueMode", "inspNumberingOrder", "inspSaveRegenBtn", "measBuild3dGo5Btn"):
        assert f'id="{dom_id}"' in s3, f"Expected table control #{dom_id} inside Module 3"
        assert f'id="{dom_id}"' not in s9, f"Did not expect moved table control #{dom_id} inside Module 9"

    # 3D Model module retains interactive viewer & Stage 6-8 controls built from the table
    for dom_id in ("viewer", "insp3dCard", "sectionCutToggle", "inspFeatureTbl", "dlInsp3dStep", "dlInsp3dStl"):
        assert f'id="{dom_id}"' in s4

    # Removed UI sections must no longer appear in index.html
    for removed_id in (
        "notesInfoCard",
        "routingTbl",
        "missing",
        "timeline",
        "editorCard",
        "warns",
        "previewNotesCard",
        "parametricBuilderDetails",
        "partType",
        "genBtn",
        "autoCard",
        "geoStats",
    ):
        assert f'id="{removed_id}"' not in html, f"Expected removed UI section #{removed_id} to be absent"

    # app.js builds 3D automatically and exclusively from the Editable Characteristics table
    app_js = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
    assert "function autoGenerate" not in app_js
    assert "function renderGeometry" not in app_js
    assert "function renderEditor" not in app_js
    assert "function renderRoutingTable" not in app_js
    assert "scheduleAutoTableBuild3d" in app_js
    assert "runInspectionBuild3d" in app_js

    # Module 9 retains export deliverables
    for dom_id in ("dlInspXlsxBtn", "dlInspPdfBtn", "dlInspJsonBtn", "exports"):
        assert f'id="{dom_id}"' in s9


def test_extract_features_honors_value_mode_unit_and_excludes_deg() -> None:
    views_res = {
        "unit": "mm",
        "part_classification": {"part_class": "PRISMATIC", "confidence": 0.95, "needs_review": False},
        "views": [
            {"id": "v_front", "label": "Front View", "type": "front", "ignore_for_inspection": False, "scale": {}, "dims_in_view": []},
            {"id": "v_side", "label": "Side View", "type": "side", "ignore_for_inspection": False, "scale": {}, "dims_in_view": []},
        ],
    }
    chars = [
        {
            "id": "d_len",
            "cls": "linear_dim",
            "text": "100 ±1.0",
            "view_id": "v_front",
            "view_label": "Front View",
            "parsed": {"type": "linear", "nominal": 100.0, "tol_plus": 1.0, "tol_minus": 2.0, "min": 98.0, "max": 101.0, "unit": "mm"},
        },
        {
            "id": "d_wid",
            "cls": "linear_dim",
            "text": "50 +0.5/-1.5",
            "view_id": "v_front",
            "view_label": "Front View",
            "parsed": {"type": "linear", "nominal": 50.0, "tol_plus": 0.5, "tol_minus": 1.5, "min": 48.5, "max": 50.5, "unit": "mm"},
        },
        {
            "id": "d_thk",
            "cls": "linear_dim",
            "text": "1.0 in",
            "view_id": "v_side",
            "view_label": "Side View",
            "parsed": {"type": "linear", "nominal": 1.0, "tol_plus": 0.1, "tol_minus": 0.1, "min": 0.9, "max": 1.1, "unit": "in"},
        },
        {
            "id": "d_ang",
            "cls": "linear_dim",
            "text": "45° typ",
            "view_id": "v_front",
            "view_label": "Front View",
            "unit": "deg",
            "parsed": {"type": "angle", "nominal": 45.0, "unit": "deg"},
        },
    ]

    spec_nom = extract_features(views_res, chars, value_mode="nominal")
    base_nom = spec_nom["features"][0]
    assert base_nom["length"] == pytest.approx(100.0, abs=1e-3)
    assert base_nom["width"] == pytest.approx(50.0, abs=1e-3)
    assert base_nom["thickness"] == pytest.approx(25.4, abs=1e-2)

    spec_min = extract_features(views_res, chars, value_mode="min")
    base_min = spec_min["features"][0]
    assert base_min["length"] == pytest.approx(98.0, abs=1e-3)
    assert base_min["width"] == pytest.approx(48.5, abs=1e-3)
    assert base_min["thickness"] == pytest.approx(0.9 * 25.4, abs=1e-2)

    spec_max = extract_features(views_res, chars, value_mode="max")
    base_max = spec_max["features"][0]
    assert base_max["length"] == pytest.approx(101.0, abs=1e-3)
    assert base_max["width"] == pytest.approx(50.5, abs=1e-3)
    assert base_max["thickness"] == pytest.approx(1.1 * 25.4, abs=1e-2)


def test_api_report_table_edit_rebuilds_3d_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(services, "UPLOADS", uploads_dir)

    db_file = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    img_path = tmp_path / "block.png"
    im = Image.new("RGB", (900, 620), "white")
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, 880, 600], outline="black", width=2)
    dr.rectangle([100, 120, 420, 320], outline="black", width=3)
    dr.text((220, 92), "80 ±0.5", fill="black")
    dr.text((435, 210), "50", fill="black")
    dr.rectangle([540, 120, 620, 320], outline="black", width=3)
    dr.text((555, 92), "20", fill="black")
    dr.text((540, 340), "SIDE VIEW", fill="black")
    im.save(img_path)

    with TestingSession() as db:
        up_file = UploadFile(filename="block.png", file=io.BytesIO(img_path.read_bytes()))
        up = insp_api.upload_inspection_drawing(file=up_file, db=db)
        pid = up["project_id"]

        rows = [
            insp_api.EditableRow(
                id="r_len", balloon="1", source="added", view="Front View", type="linear",
                characteristic="90 ±2.0", unit="mm", nominal=90.0, tol_plus=2.0, tol_minus=2.0,
                min=88.0, max=92.0, category="inspectable",
            ),
            insp_api.EditableRow(
                id="r_wid", balloon="2", source="added", view="Front View", type="linear",
                characteristic="60", unit="mm", nominal=60.0, tol_plus=1.0, tol_minus=3.0,
                min=57.0, max=61.0, category="inspectable",
            ),
            insp_api.EditableRow(
                id="r_thk", balloon="3", source="added", view="Side View", type="linear",
                characteristic="15", unit="mm", nominal=15.0, tol_plus=0.5, tol_minus=0.5,
                min=14.5, max=15.5, category="inspectable",
            ),
        ]
        rep_data = insp_api.update_inspection_report(
            pid=pid,
            body=insp_api.ReviewUpdateBody(rows=rows, deleted_ids=[], save_feedback=False, rebuild_3d=True, value_mode="nominal"),
            db=db,
        )
        assert rep_data["stage3d"]["build3d"]["ok"] is True
        bb1 = rep_data["stage3d"]["build3d"]["bounding_box_mm"]
        bbox_nom = sorted([bb1["xlen"], bb1["ylen"], bb1["zlen"]])
        assert bbox_nom == pytest.approx([15.0, 60.0, 90.0], abs=1e-2)

        # Edit Characteristic string ("90 ±2.0" -> "110 ±4.0") & build at Min
        rows_char_edit = [
            insp_api.EditableRow(**{**rows[0].model_dump(), "characteristic": "110 ±4.0"}),
            rows[1],
            rows[2],
        ]
        rep_data2 = insp_api.update_inspection_report(
            pid=pid,
            body=insp_api.ReviewUpdateBody(rows=rows_char_edit, deleted_ids=[], save_feedback=False, rebuild_3d=True, value_mode="min"),
            db=db,
        )
        assert rep_data2["rows"][0]["nominal"] == pytest.approx(110.0)
        assert rep_data2["rows"][0]["min"] == pytest.approx(106.0)
        # Immutable original_value stays locked to initial extracted/created value
        assert rep_data2["rows"][0]["original_value"] == "90 ±2.0"
        bb2 = rep_data2["stage3d"]["build3d"]["bounding_box_mm"]
        bbox_min = sorted([bb2["xlen"], bb2["ylen"], bb2["zlen"]])
        assert bbox_min == pytest.approx([14.5, 57.0, 106.0], abs=1e-2)

        glb_resp = insp_api.download_inspection_artifact(pid=pid, kind="glb", db=db)
        assert Path(glb_resp.path).stat().st_size > 200


def test_turned_spacer_circular_front_bore_and_section_counterbore(tmp_path: Path) -> None:
    from inspection.build3d import build_solid_from_features

    views_res = {
        "unit": "mm",
        "part_classification": {
            "part_class": "TURNED",
            "confidence": 0.98,
            "needs_review": False,
            "evidence": [
                "Printed drawing title identifies turned component ('SPACER').",
                "Section view exhibits stepped diameters (2 distinct Ø values: [10.3, 24.0]).",
            ],
        },
        "views": [
            {"id": "v_front", "label": "Front View", "type": "front", "ignore_for_inspection": False, "scale": {}, "dims_in_view": []},
            {"id": "v_sec", "label": "Section - Aa", "type": "section", "ignore_for_inspection": False, "scale": {}, "dims_in_view": []},
        ],
    }
    chars = [
        {"id": "c_od", "cls": "diameter_dim", "text": "Ø24", "view_id": "v_front", "view_label": "Front View", "parsed": {"type": "diameter", "nominal": 24.0, "unit": "mm", "qty": 1}},
        {"id": "c_tol", "cls": "linear_dim", "text": "0.2", "view_id": "v_front", "view_label": "Front View", "parsed": {"type": "linear", "nominal": 0.2, "unit": "mm", "qty": 1}},
        {"id": "c_id", "cls": "diameter_dim", "text": "Ø10.3+0.2", "view_id": "v_front", "view_label": "Front View", "parsed": {"type": "diameter", "nominal": 10.3, "tol_plus": 0.2, "tol_minus": 0.0, "min": 10.3, "max": 10.5, "unit": "mm", "qty": 1}},
        {"id": "c_cb", "cls": "diameter_dim", "text": "2x n 17.5 0.2", "view_id": "v_sec", "view_label": "Section - Aa", "parsed": {"type": "diameter", "nominal": 17.5, "unit": "mm", "qty": 2}},
        {"id": "c_cbd", "cls": "linear_dim", "text": "2x 0.5", "view_id": "v_sec", "view_label": "Section - Aa", "parsed": {"type": "linear", "nominal": 0.5, "unit": "mm", "qty": 2}},
        {"id": "c_len", "cls": "linear_dim", "text": "46.9", "view_id": "v_sec", "view_label": "Section - Aa", "parsed": {"type": "linear", "nominal": 46.9, "unit": "mm", "qty": 1}},
    ]
    spec = extract_features(views_res, chars, value_mode="nominal")
    ft_types = {f["type"]: f for f in spec["features"]}
    assert "outer_cylinder" in ft_types and ft_types["outer_cylinder"]["diameter"] == pytest.approx(24.0) and ft_types["outer_cylinder"]["length"] == pytest.approx(46.9)
    assert "through_hole" in ft_types and ft_types["through_hole"]["diameter"] == pytest.approx(10.3)
    assert "counterbore" in ft_types and ft_types["counterbore"]["diameter"] == pytest.approx(17.5) and ft_types["counterbore"]["depth"] == pytest.approx(0.5)
    assert "step" not in ft_types

    b3d = build_solid_from_features(spec, out_dir=tmp_path, stem="spacer_hollow")
    assert b3d["ok"] is True
    assert b3d["bounding_box_mm"] == pytest.approx({"xlen": 24.0, "ylen": 24.0, "zlen": 46.9}, abs=1e-2)
    assert b3d["volume_mm3"] < 18500.0  # hollow bore reduces solid volume (~20900 -> ~17150)
