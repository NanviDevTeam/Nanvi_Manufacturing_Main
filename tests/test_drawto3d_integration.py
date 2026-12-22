"""End-to-end tests verifying top-to-bottom DrawTo3D integration in Nanvi."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from inspection import drawto3d_engine as d23


def _sample_flanged_bush() -> Path:
    return d23.get_source_dir() / "tests" / "data" / "sample_flanged_bush.pdf"


def test_drawto3d_source_parity_on_flanged_bush(tmp_path: Path) -> None:
    """Adapter must produce the exact same solid, checks, and verdict as DrawTo3D core.pipeline."""
    d23.ensure_drawto3d_loaded()
    from core.pipeline import convert

    sample = _sample_flanged_bush()
    direct = convert(sample, step_path=tmp_path / "direct.step")
    adapted = d23.convert_with_drawto3d(sample, tmp_path, stem="adapted")

    assert adapted["build3d"]["ok"] is True
    assert adapted["drawto3d"]["verdict"] == direct.verification["verdict"]
    assert adapted["build3d"]["volume_mm3"] == pytest.approx(direct.checks["volume_mm3"], rel=1e-6)
    assert adapted["drawto3d"]["checks"]["diameters"] == direct.checks["diameters"]
    assert adapted["drawto3d"]["checks"]["fillet_radii"] == direct.checks["fillet_radii"]
    assert len(adapted["drawto3d"]["dimension_use"]) == len(direct.dimension_use)
    assert len(adapted["drawto3d"]["face_info"]) == len(direct.solid.Faces())
    assert adapted["drawto3d"]["annotations"] is not None
    assert Path(adapted["build3d"]["step_path"]).is_file()
    assert Path(adapted["build3d"]["stl_path"]).is_file()
    assert Path(adapted["build3d"]["glb_path"]).is_file()
    assert Path(adapted["drawto3d"]["report_path"]).is_file()
    rep = json.loads(Path(adapted["drawto3d"]["report_path"]).read_text(encoding="utf-8"))
    assert rep["family"] == "revolved"
    assert rep["checks"]["volume_mm3"] == pytest.approx(direct.checks["volume_mm3"], rel=1e-6)


def test_drawto3d_open_sizes_validation_and_custom_rebuild(tmp_path: Path) -> None:
    """Open tolerance sizes must validate limits and rebuild the solid at the chosen value."""
    sample = _sample_flanged_bush()
    opened = d23.get_open_sizes(sample)
    assert opened["ok"] is True
    assert opened["count"] > 0

    dia_q = next(q for q in opened["questions"] if q["lower"] is not None and q["upper"] is not None and q["kind"] == "diameter")
    # Out-of-limits value must be rejected.
    bad = d23.validate_open_sizes(sample, {dia_q["key"]: dia_q["upper"] + 5.0}, last_key=dia_q["key"])
    assert bad["ok"] is False

    # Upper-limit value must be accepted and actually built into the solid.
    good = d23.validate_open_sizes(sample, {dia_q["key"]: dia_q["upper"]}, last_key=dia_q["key"])
    assert good["ok"] is True
    rebuilt = d23.convert_with_drawto3d(sample, tmp_path, stem="chosen", values={dia_q["key"]: dia_q["upper"]})
    assert rebuilt["build3d"]["ok"] is True
    assert round(float(dia_q["upper"]), 4) in rebuilt["drawto3d"]["checks"]["diameters"]


def test_drawto3d_materials_and_manual_build(tmp_path: Path) -> None:
    """All 14 DrawTo3D materials must be exposed, and manual build must create exact solid."""
    mats = d23.list_materials()
    assert len(mats) == 14
    names = {m["name"] for m in mats}
    assert {"Standard", "Polished steel", "Brass", "Oak", "Clear glass"}.issubset(names)

    sample = _sample_flanged_bush()
    manual = d23.build_manual_part(
        sample,
        {
            "outside": [{"diameter": 50.0, "length": 10.0}, {"diameter": 40.0, "length": 20.0}],
            "inside": [{"diameter": 20.0, "length": 30.0}],
            "bore_offset": 0.0,
            "edges": {"left": {"kind": "chamfer", "size": 1.0}},
            "cuts": [],
        },
        tmp_path,
        stem="manual",
        material_name="Brass",
    )
    assert manual["build3d"]["ok"] is True
    assert manual["drawto3d"]["mode"] == "manual"
    assert manual["drawto3d"]["appearance"] == "Brass"
    assert manual["drawto3d"]["verdict"] == "NOT CHECKED"
    expected_approx = (
        math.pi * (25.0**2) * 10.0
        + math.pi * (20.0**2) * 20.0
        - math.pi * (10.0**2) * 30.0
    )
    assert abs(manual["build3d"]["volume_mm3"] - expected_approx) / expected_approx < 0.02
    assert Path(manual["build3d"]["step_path"]).is_file()
    assert Path(manual["build3d"]["glb_path"]).is_file()


def test_inspection_api_uses_drawto3d_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Upload a real DrawTo3D PDF through /api/inspection and verify all endpoints."""
    from fastapi.testclient import TestClient

    from app.db import SessionLocal
    from app.main import app
    from app.modules.drawing_to_3d import services

    sample = _sample_flanged_bush()
    monkeypatch.setattr(services, "OUTPUTS", tmp_path / "outputs")
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)

    client = TestClient(app)
    with sample.open("rb") as fh:
        up = client.post(
            "/api/inspection/upload",
            files={"file": (sample.name, fh.read(), "application/pdf")},
        )
    assert up.status_code == 200, up.text
    pid = up.json()["project_id"]

    # Build 3D via main endpoint (now DrawTo3D top-to-bottom).
    b3d = client.post(f"/api/inspection/projects/{pid}/build3d?refresh=true")
    assert b3d.status_code == 200, b3d.text
    payload = b3d.json()
    assert payload["engine"] == "drawto3d"
    assert payload["build3d"]["ok"] is True
    assert payload["drawto3d"]["verdict"] == "PASS"

    # Materials & open sizes & face-info endpoints.
    mats = client.get(f"/api/inspection/projects/{pid}/drawto3d/materials")
    assert mats.status_code == 200 and len(mats.json()["materials"]) == 14

    osizes = client.get(f"/api/inspection/projects/{pid}/drawto3d/open-sizes")
    assert osizes.status_code == 200 and osizes.json()["count"] > 0

    finfo = client.get(f"/api/inspection/projects/{pid}/drawto3d/face-info")
    assert finfo.status_code == 200 and len(finfo.json()["face_info"]) > 0

    # Download artifacts directly from DrawTo3D (independent of Stage 1-5 inspection state).
    for kind in ("step", "stl", "glb", "drawto3d-report", "cutaway"):
        dl = client.get(f"/api/inspection/projects/{pid}/drawto3d/download/{kind}")
        assert dl.status_code == 200 and len(dl.content) > 100, f"{kind} download failed"

    # Legacy 3D endpoints must be disconnected (HTTP 410 Gone).
    assert client.put(f"/api/inspection/projects/{pid}/features", json={"features": []}).status_code == 410
    assert client.get(f"/api/inspection/projects/{pid}/feature-tree").status_code == 410
    assert client.post(f"/api/inspection/projects/{pid}/feature-tree/answers", json={"answers": []}).status_code == 410
    assert client.post(f"/api/d3/projects/{pid}/generate", json={"part_type": "box", "params": {}}).status_code == 410

    # Standalone DrawTo3D convert endpoint requires zero project/OCR/BoC state.
    with sample.open("rb") as fh:
        sc = client.post(
            "/api/inspection/drawto3d/convert",
            files={"file": (sample.name, fh.read(), "application/pdf")},
        )
    assert sc.status_code == 200, sc.text
    assert sc.json()["drawto3d"]["verdict"] == "PASS"
    assert sc.json()["build3d"]["ok"] is True

    # Switch material & confirm STEP/appearance updated.
    mres = client.post(f"/api/inspection/projects/{pid}/drawto3d/material", json={"material": "Copper"})
    assert mres.status_code == 200
    assert mres.json()["drawto3d"]["appearance"] == "Copper"

    # Clean up test DB row so we leave app DB tidy.
    from app.db import DrawingProject

    with SessionLocal() as db:
        proj = db.get(DrawingProject, pid)
        if proj:
            db.delete(proj)
            db.commit()
