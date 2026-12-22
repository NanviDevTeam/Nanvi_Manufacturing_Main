"""Tests for DrawTo3D hybrid precision cross-check layer on ballooning."""

from __future__ import annotations

from pathlib import Path

import pytest

from inspection import drawto3d_balloon_assist as ba
from inspection import drawto3d_engine as d23


def _sample_pdf() -> Path:
    return d23.get_source_dir() / "tests" / "data" / "sample_flanged_bush.pdf"


def test_symbol_normalization_and_parse_rescue() -> None:
    sample = _sample_pdf()
    val = {
        "characteristics": [
            {
                "id": "c_sym",
                "cls": "diameter_dim",
                "original_value": "⌀25 \x01#0.1",
                "confidence": 0.6,
                "parsed": {},
            },
            {
                "id": "c_gdt",
                "cls": "gdt_frame",
                "original_value": "⊥ 0.05 A",
                "confidence": 0.9,
                "parsed": {"nominal": 0.05, "type": "gdt"},
            },
            {
                "id": "c_sf",
                "cls": "surface_finish",
                "original_value": "Ra 1.6",
                "confidence": 0.9,
                "parsed": {"nominal": 1.6, "type": "surface_finish"},
            },
        ]
    }
    out, summary = ba.cross_check_ballooning(sample, val, page_size=(1000.0, 700.0))
    assert summary["ok"] is True
    assert summary["rescued_parse_count"] == 1
    assert summary["d23_dimensions_count"] > 0
    assert len(summary["missing_callouts"]) > 0

    rescued = out["characteristics"][0]
    assert rescued["d23_rescued_parse"] is True
    assert rescued["parsed"]["nominal"] == pytest.approx(25.0)
    assert rescued["parsed"]["type"] == "diameter"
    assert rescued["parsed"]["tol_plus"] == pytest.approx(0.1)
    assert rescued["parsed"]["tol_minus"] == pytest.approx(0.1)
    assert rescued["d23_normalized_text"] == "Ø25 ±0.1"

    # GD&T and surface finish items must remain completely untouched.
    assert "d23_verified" not in out["characteristics"][1]
    assert "d23_conflict" not in out["characteristics"][1]
    assert "d23_verified" not in out["characteristics"][2]
    assert "d23_conflict" not in out["characteristics"][2]


def test_spatial_agreement_and_conflict_flagging() -> None:
    sample = _sample_pdf()
    doc = d23.load_document(sample)
    page = doc.pages[0]
    d23.ensure_drawto3d_loaded()
    from core.analysis.dim_parse import collect_dimensions

    cands = collect_dimensions(page)
    dia_cand = next(c for c in cands if c.parsed.kind.value == "diameter" and c.parsed.value is not None)
    lin_cand = next(c for c in cands if c.parsed.kind.value == "linear" and c.parsed.value is not None)

    sx = 1000.0 / page.width_mm
    sy = 700.0 / page.height_mm

    def px_box(bb):
        return [bb[0] * sx, bb[1] * sy, bb[2] * sx, bb[3] * sy]

    val = {
        "characteristics": [
            # Exact match but missed Ø symbol -> vector Ø should upgrade it to diameter!
            {
                "id": "match_dia",
                "cls": "linear_dim",
                "original_value": f"{dia_cand.parsed.value:g}",
                "bbox": px_box(dia_cand.bbox),
                "confidence": 0.80,
                "parsed": {"nominal": float(dia_cand.parsed.value), "type": "linear"},
            },
            # Deliberate OCR misread (+1.0 mm off) -> must flag needs_review & d23_conflict!
            {
                "id": "bad_lin",
                "cls": "linear_dim",
                "original_value": f"{lin_cand.parsed.value + 1.0:g}",
                "bbox": px_box(lin_cand.bbox),
                "confidence": 0.90,
                "needs_review": False,
                "parsed": {"nominal": float(lin_cand.parsed.value) + 1.0, "type": "linear"},
            },
        ]
    }
    out, summary = ba.cross_check_ballooning(sample, val, page_size=(1000.0, 700.0))
    assert summary["ok"] is True
    assert summary["engine_source"] == "pdf_vector"
    assert summary["symbol_upgraded_count"] == 1
    assert summary["conflict_count"] == 1

    up_item = out["characteristics"][0]
    assert up_item["parsed"]["type"] == "diameter"
    assert up_item["d23_symbol_upgraded"] is True

    bad_item = out["characteristics"][1]
    assert bad_item["d23_conflict"] is True
    assert bad_item["needs_review"] is True
    assert bad_item["d23_vector_value"] == pytest.approx(float(lin_cand.parsed.value))
    assert "DrawTo3D" in bad_item["d23_note"]


def test_prepass_overrides_tokens_and_renders_overlay(tmp_path: Path) -> None:
    import numpy as np

    sample = _sample_pdf()
    doc = d23.load_document(sample)
    page = doc.pages[0]
    img_w, img_h = 1200, 848
    sx, sy = img_w / page.width_mm, img_h / page.height_mm
    first_span = next(sp for sp in page.texts if any(ch.isdigit() for ch in sp.text))
    bx0, by0, bx1, by1 = first_span.bbox
    noisy_box = [int(bx0 * sx), int(by0 * sy), max(4, int((bx1 - bx0) * sx)), max(4, int((by1 - by0) * sy))]

    existing = [
        {"text": "BAD_OCR_999", "bbox": noisy_box, "conf": 0.62, "source": "ocr"},
        {"text": "⊥ 0.05 A", "bbox": [40, 40, 90, 22], "conf": 0.90, "source": "ocr"},
    ]
    gray = np.full((img_h, img_w), 255, dtype=np.uint8)
    overlay_p = tmp_path / "drawto3d_text_overlay.png"
    merged, info = ba.prepass_override_tokens(
        sample,
        existing,
        gray_image=gray,
        page_size=(img_w, img_h),
        overlay_path=overlay_p,
    )
    assert info["ok"] is True
    assert info["source"] == "drawto3d_vector"
    assert info["d23_spans"] > 0
    assert info["overridden_tokens"] >= 1
    assert info["added_tokens"] > 0
    assert info["overlay_written"] is True
    assert overlay_p.is_file() and overlay_p.stat().st_size > 1000

    # Noisy overlapping OCR token must be replaced by DrawTo3D's exact text.
    assert merged[0].get("d23_overridden") is True
    assert merged[0]["orig_ocr_text"] == "BAD_OCR_999"
    # GD&T token must remain completely untouched.
    assert merged[1]["text"] == "⊥ 0.05 A"


def test_crosscheck_endpoint_works_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from app.db import DrawingProject, SessionLocal
    from app.main import app
    from app.modules.drawing_to_3d import services

    sample = _sample_pdf()
    monkeypatch.setattr(services, "OUTPUTS", tmp_path / "outputs")
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)

    client = TestClient(app)
    with sample.open("rb") as fh:
        up = client.post("/api/inspection/upload", files={"file": (sample.name, fh.read(), "application/pdf")})
    assert up.status_code == 200, up.text
    pid = up.json()["project_id"]
    try:
        xc = client.post(f"/api/inspection/projects/{pid}/drawto3d/crosscheck-balloons")
        assert xc.status_code == 200, xc.text
        di = xc.json()["drawing_info"]
        assert di["drawto3d_crosscheck"]["ok"] is True
        assert di["drawto3d_crosscheck"]["engine_source"] == "pdf_vector"
        assert di["drawto3d_crosscheck"]["d23_dimensions_count"] > 0

        ov = client.get(f"/api/inspection/projects/{pid}/drawto3d/text-overlay")
        assert ov.status_code == 200 and len(ov.content) > 1000
    finally:
        with SessionLocal() as db:
            proj = db.get(DrawingProject, pid)
            if proj:
                db.delete(proj)
                db.commit()
