"""Tests for dedicated per-tab and per-sub-tab Excel (.xlsx) & PDF (.pdf) section exports."""
from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
import sys

from openpyxl import load_workbook
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import Base, DrawingProject  # noqa: E402
from app.modules.drawing_to_3d import feasibility_service, routes  # noqa: E402
from app.modules.drawing_to_3d.section_exporters import (  # noqa: E402
    build_section_report_spec,
    render_report_pdf,
    render_report_xlsx,
)


def _isolated_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "section_exports.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    monkeypatch.setattr(feasibility_service, "DATA_DIR", tmp_path)
    return Session


def test_all_db_backed_tabs_export_valid_xlsx_and_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Session = _isolated_session(tmp_path, monkeypatch)
    pid = "proj_sec_exp"
    insp_dir = tmp_path / "outputs" / pid / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)
    (insp_dir / "inspection_state.json").write_text(
        json.dumps({
            "rows": [
                {
                    "id": "r1",
                    "balloon": 1,
                    "type": "diameter",
                    "category": "inspectable",
                    "characteristic": "Ø60.99 ±0.25",
                    "specification": "Ø60.99 ±0.25",
                    "original_value": "Ø60.99 ±0.25",
                    "part_description": "Outer Diameter",
                    "unit": "mm",
                    "nominal": 60.99,
                    "tol_plus": 0.25,
                    "tol_minus": 0.25,
                    "view": "SECTION A-A",
                    "classification": "K",
                },
                {
                    "id": "r2",
                    "balloon": 2,
                    "type": "gdt:circular_runout",
                    "category": "inspectable",
                    "characteristic": "↗ 0.25 C D",
                    "specification": "↗ 0.25 C D",
                    "original_value": "↗ 0.25 C D",
                    "part_description": "Main Runout",
                    "unit": "mm",
                    "nominal": 0.0,
                    "tol_plus": 0.25,
                    "tol_minus": 0.0,
                    "view": "SECTION A-A",
                    "classification": "K",
                },
            ],
            "validated": {"characteristics": [], "has_existing_balloons": True},
        }),
        encoding="utf-8",
    )

    with Session() as db:
        proj = DrawingProject(
            id=pid,
            drawing_name="pulley_export.pdf",
            original_file=str(tmp_path / "pulley_export.pdf"),
            file_type="pdf",
            processing_status="completed",
            analysis_json=json.dumps({"notes_info": {"material": "EN8D"}}),
        )
        db.add(proj)
        db.commit()

        sections = (
            "model_3d",
            "ballooning",
            "characteristics",
            "feasibility_study",
            "gdt",
            "tfc",
            "inspection_stats",
            "metrology_halved",
            "metrology_log",
        )
        for sec in sections:
            spec = build_section_report_spec(db, proj, sec)
            xlsx_bytes = render_report_xlsx(spec)
            pdf_bytes = render_report_pdf(spec)

            wb = load_workbook(BytesIO(xlsx_bytes))
            ws = wb.active
            assert ws.max_row >= 3, f"{sec} xlsx had too few rows"
            assert pdf_bytes.startswith(b"%PDF"), f"{sec} pdf invalid header"
            assert len(pdf_bytes) > 800, f"{sec} pdf unexpectedly small"

            # Verify FastAPI route handler returns valid Response for both formats
            r_xl = routes.export_project_section(pid, sec, "xlsx", sess=None, db=db)
            assert r_xl.status_code == 200
            assert "spreadsheetml" in r_xl.media_type
            r_pdf = routes.export_project_section(pid, sec, "pdf", sess=None, db=db)
            assert r_pdf.status_code == 200
            assert r_pdf.media_type == "application/pdf"


def test_dynamic_calculator_subtabs_export_valid_xlsx_and_pdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Session = _isolated_session(tmp_path, monkeypatch)
    with Session() as db:
        for sec in ("metrology_calc", "metrology_cmm", "metrology_spc"):
            body = routes.SectionExportBody(
                title=f"Test {sec}",
                subtitle="Standalone calculator test",
                meta=[["Mode", "Standalone"], ["Unit", "mm"]],
                tables=[
                    {
                        "title": "Computed Results",
                        "headers": ["Metric", "Value", "Status"],
                        "rows": [["Cp / Cpk", "1.45 / 1.38", "PASS"], ["Deviation", "+0.012 mm", "PASS"]],
                    }
                ],
            )
            r_xl = routes.export_dynamic_section(sec, "xlsx", body, sess=None, db=db)
            assert r_xl.status_code == 200
            wb = load_workbook(BytesIO(r_xl.body))
            assert wb.active.max_row >= 5

            r_pdf = routes.export_dynamic_section(sec, "pdf", body, sess=None, db=db)
            assert r_pdf.status_code == 200
            assert r_pdf.body.startswith(b"%PDF")
