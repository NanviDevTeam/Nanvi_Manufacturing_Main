"""Tests for strict GD&T-only symbol enforcement and universal multi-module sync with unlimited re-entry."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import Base, DrawingParameter, DrawingProject, GdtFeasibilityRecord  # noqa: E402
from app.modules.drawing_to_3d import feasibility_service, routes  # noqa: E402
from app.modules.drawing_to_3d.intelligence import (  # noqa: E402
    VALID_GDT_CATEGORIES,
    VALID_GDT_CONTROL_KEYS,
    is_valid_gdt_control,
    parse_feature_control_frame,
)
from app.modules.feasibility_report import generator as egf01_gen  # noqa: E402
from app.modules.metrology import service as metrology_service  # noqa: E402


def _make_db_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "strict_gdt_sync.db"
    eng = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    monkeypatch.setattr(feasibility_service, "DATA_DIR", tmp_path)
    monkeypatch.setattr(egf01_gen, "DB_PATH", db_file)
    return Session


def test_parse_fcf_accepts_all_14_gdt_symbols_and_rejects_non_gdt() -> None:
    valid_samples = [
        ("[⎯|0.05]", "straightness", "Form"),
        ("[⏥|0.03]", "flatness", "Form"),
        ("[○|0.02]", "circularity", "Form"),
        ("[⌭|0.02]", "cylindricity", "Form"),
        ("[⌒|0.05|A]", "profile_line", "Profile"),
        ("[⌓|0.10|A|B]", "profile_surface", "Profile"),
        ("[∠|0.05|A]", "angularity", "Orientation"),
        ("[⊥|0.005|A|B]", "perpendicularity", "Orientation"),
        ("⟂ 0.02 A", "perpendicularity", "Orientation"),
        ("[∥|0.05|A]", "parallelism", "Orientation"),
        ("[⌖|Ø0.25Ⓜ|A|B|C]", "position", "Location"),
        ("[◎|Ø0.04|A]", "concentricity", "Location"),
        ("[⌯|0.05|A]", "symmetry", "Location"),
        ("↗ 0.25 C D", "circular_runout", "Runout"),
        ("[⌰|0.03|A]", "total_runout", "Runout"),
        ("TOTAL RUNOUT 0.04 A", "total_runout", "Runout"),
    ]
    for raw, exp_key, exp_cat in valid_samples:
        parsed = parse_feature_control_frame(raw)
        assert parsed is not None, f"Expected valid GD&T for {raw!r}"
        assert parsed["control_key"] == exp_key, f"{raw!r} -> {parsed}"
        assert parsed["category"] == exp_cat
        assert is_valid_gdt_control(
            control_key=parsed["control_key"],
            category=parsed["category"],
            symbol=parsed["symbol"],
            raw=raw,
        )

    rejected_samples = [
        "Ø60.99 ±0.25",
        "12.22",
        "↔ 13 ±0.25",
        "2x 50 ±0.25",
        "2x 67.0 MIN.",
        "24.44 0/-0.5",
        "Ø39.96 +0.02/-0.01",
        "R0.4",
        "Ra 0.8",
        "√ 1.6",
        "M10x1.5",
        "45° ±0.5°",
        "⌴ Ø12 ↧ 5",
        "⌵ Ø10x90°",
        "↕ 8.5",
        "random text",
    ]
    for bad in rejected_samples:
        assert parse_feature_control_frame(bad) is None, f"Non-GD&T must be rejected: {bad!r}"


def test_gdt_section_excludes_linear_size_and_purges_legacy_non_gdt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Session = _make_db_session(tmp_path, monkeypatch)
    pid = "proj_2s101g"
    insp_dir = tmp_path / "outputs" / pid / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)
    insp_state = {
        "project_id": pid,
        "layout": {"title_block": {"metadata": {"material": "Mild Steel"}}},
        "validated": {
            "characteristics": [
                {"id": "r1", "cls": "diameter_dim", "text": "Ø60.99 ±0.25", "original_value": "Ø60.99 ±0.25", "parsed": {"type": "diameter", "nominal": 60.99, "tol_plus": 0.25, "tol_minus": 0.25}},
                {"id": "r2", "cls": "linear_dim", "text": "12.22", "original_value": "12.22", "parsed": {"type": "linear", "nominal": 12.22, "tol_plus": 0.25, "tol_minus": 0.25}},
                {"id": "r3", "cls": "gdt_frame", "text": "↗ 0.25 C D", "original_value": "↗ 0.25 C D", "parsed": {"characteristic": "circular_runout", "symbol": "↗", "value": 0.25, "datums": ["C", "D"]}},
                {"id": "r4", "cls": "linear_dim", "text": "2x 50 ±0.25", "original_value": "2x 50 ±0.25", "parsed": {"type": "linear", "nominal": 50.0, "tol_plus": 0.25, "tol_minus": 0.25}},
                {"id": "r5", "cls": "surface_finish", "text": "Ra 1.6", "original_value": "Ra 1.6", "parsed": {"parameter": "Ra", "value": 1.6}},
            ],
            "all_items": [],
        },
        "rows": [
            {"id": "r1", "balloon": 1, "type": "diameter", "category": "inspectable", "characteristic": "Ø60.99 ±0.25", "specification": "Ø60.99 ±0.25", "original_value": "Ø60.99 ±0.25", "part_description": "", "unit": "mm", "nominal": 60.99, "tol_plus": 0.25, "tol_minus": 0.25},
            {"id": "r2", "balloon": 2, "type": "linear", "category": "inspectable", "characteristic": "12.22", "specification": "12.22", "original_value": "12.22", "part_description": "", "unit": "mm", "nominal": 12.22, "tol_plus": 0.25, "tol_minus": 0.25},
            {"id": "r3", "balloon": 3, "type": "gdt:circular_runout", "category": "inspectable", "characteristic": "↗ 0.25 C D", "specification": "↗ 0.25 C D", "original_value": "↗ 0.25 C D", "part_description": "", "unit": "mm", "nominal": 0.0, "tol_plus": 0.25, "tol_minus": 0.0},
            {"id": "r4", "balloon": 4, "type": "linear", "category": "inspectable", "characteristic": "2x 50 ±0.25", "specification": "2x 50 ±0.25", "original_value": "2x 50 ±0.25", "part_description": "", "unit": "mm", "nominal": 50.0, "tol_plus": 0.25, "tol_minus": 0.25},
            {"id": "r5", "balloon": 5, "type": "surface_finish", "category": "inspectable", "characteristic": "Ra 1.6", "specification": "Ra 1.6", "original_value": "Ra 1.6", "part_description": "", "unit": "um", "nominal": 0.0, "tol_plus": 1.6, "tol_minus": 0.0},
        ],
    }
    (insp_dir / "inspection_state.json").write_text(json.dumps(insp_state), encoding="utf-8")

    with Session() as db:
        proj = DrawingProject(id=pid, drawing_name="2.S101G.pdf", original_file="2.S101G.pdf", file_type="pdf")
        db.add(proj)
        # Seed legacy non-GD&T rows (including one previously marked Yes!) to prove they are purged
        db.add(GdtFeasibilityRecord(
            id="legacy_lin_1",
            drawing_id=pid,
            characteristic_key="linear:12.22",
            category="Linear Size",
            symbol="↔",
            control_name="Linear Feature Size",
            original_value="12.22",
            engineer_achievable="Yes",
            engineer_comments="Old non-GD&T comment",
        ))
        db.add(GdtFeasibilityRecord(
            id="legacy_dia_1",
            drawing_id=pid,
            characteristic_key="diameter:60.99",
            category="Size / Hole",
            symbol="Ø",
            control_name="Diameter / Bore",
            original_value="Ø60.99 ±0.25",
            engineer_achievable="Pending Verification",
            engineer_comments="",
        ))
        db.commit()

        gdts = feasibility_service.sync_project_gdt_feasibility(db, proj)
        assert len(gdts) == 1
        assert gdts[0]["category"] == "Runout"
        assert gdts[0]["symbol"] == "↗"
        assert gdts[0]["control_name"] == "Circular Runout"
        assert gdts[0]["original_value"] == "↗ 0.25 C D"
        assert gdts[0]["datums"] == ["C", "D"]
        assert all(g["category"] in VALID_GDT_CATEGORIES for g in gdts)

        # Verify legacy non-GD&T rows were physically deleted from DB
        orm_all = db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.drawing_id == pid).all()
        assert len(orm_all) == 1

        # Reject non-GD&T manual additions
        for bad_input in ("Ø60.99 ±0.25", "↔ 25 ±0.1", "12.22", "Ra 0.8", "R5"):
            with pytest.raises(ValueError, match="Only valid ASME Y14.5 / ISO 1101 GD&T"):
                feasibility_service.add_and_evaluate_gdt_characteristic(db, proj, bad_input)

        # Accept valid GD&T manual addition (using standard ⊥ symbol)
        added = feasibility_service.add_and_evaluate_gdt_characteristic(db, proj, "[⊥|0.02|A|B]")
        assert added["category"] == "Orientation"
        assert added["control_name"] == "Perpendicularity"
        assert added["datums"] == ["A", "B"]


def test_universal_two_way_sync_and_unlimited_reentry_across_all_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Session = _make_db_session(tmp_path, monkeypatch)
    pid = "proj_univ_sync"
    insp_dir = tmp_path / "outputs" / pid / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)
    state_file = insp_dir / "inspection_state.json"

    def _write_insp(rows):
        payload = {
            "project_id": pid,
            "layout": {"title_block": {"metadata": {"material": "EN8 Steel"}}},
            "validated": {
                "characteristics": [
                    {
                        "id": r["id"],
                        "cls": "gdt_frame" if str(r["type"]).startswith("gdt") else "linear_dim",
                        "text": r["characteristic"],
                        "original_value": r["original_value"],
                        "part_description": r.get("part_description", ""),
                        "parsed": {
                            "characteristic": r["type"].split(":", 1)[1] if ":" in r["type"] else None,
                            "nominal": r.get("nominal"),
                            "tol_plus": r.get("tol_plus"),
                            "tol_minus": r.get("tol_minus"),
                            "value": r.get("tol_plus") if str(r["type"]).startswith("gdt") else None,
                            "unit": r.get("unit", "mm"),
                        },
                    }
                    for r in rows
                ],
                "all_items": [
                    {"id": r["id"], "text": r["characteristic"], "part_description": r.get("part_description", "")}
                    for r in rows
                ],
            },
            "rows": rows,
        }
        state_file.write_text(json.dumps(payload), encoding="utf-8")

    _write_insp([
        {"id": "row_lin", "balloon": 1, "type": "linear", "category": "inspectable", "characteristic": "50 ±0.1", "specification": "50 ±0.1", "original_value": "50 ±0.1", "part_description": "Base Length", "unit": "mm", "nominal": 50.0, "tol_plus": 0.1, "tol_minus": 0.1},
        {"id": "row_gdt", "balloon": 2, "type": "gdt:circular_runout", "category": "inspectable", "characteristic": "↗ 0.25 C D", "specification": "↗ 0.25 C D", "original_value": "↗ 0.25 C D", "part_description": "Journal Runout", "unit": "mm", "nominal": 0.0, "tol_plus": 0.25, "tol_minus": 0.0},
    ])

    with Session() as db:
        proj = DrawingProject(id=pid, drawing_name="universal.pdf", original_file="universal.pdf", file_type="pdf")
        db.add(proj)
        db.commit()

        # Initial universal sync + initialize EG-F-01
        sync0 = feasibility_service.propagate_universal_sync(db, proj)
        assert len(sync0["parameters"]) == 2
        assert len(sync0["gdt_controls"]) == 1
        gdt_p = next(p for p in sync0["parameters"] if p["inspection_row_id"] == "row_gdt")
        gdt_rec = sync0["gdt_controls"][0]
        egf0 = egf01_gen.get_or_create_egf01(db, proj)
        assert len(egf0["rows"]) >= 2

        # 1. Edit in Manufacturing Feasibility Study (#mfgFeasTbl) -> propagates to GD&T, TFC, Statistics, EG-F-01, IWS, Metrology
        feasibility_service.update_parameter_feasibility(
            db,
            proj,
            [{
                "id": gdt_p["id"],
                "parameter_description": "Main Bearing Runout",
                "measurement_system": "Zeiss CMM + V-Block",
                "measurement_feasibility": "Yes",
                "measurement_comments": "CMM program verified",
                "manufacturing_process": "CNC Finish Turning",
                "manufacturing_feasibility": "Yes",
                "manufacturing_comments": "Single setup between centers",
            }],
        )
        gdt_after_mfs = feasibility_service.sync_project_gdt_feasibility(db, proj)[0]
        assert gdt_after_mfs["engineer_achievable"] == "Yes"
        assert gdt_after_mfs["engineer_comments"] == "Single setup between centers"
        assert gdt_after_mfs["inspection_instrument"] == "Zeiss CMM + V-Block"
        assert gdt_after_mfs["recommended_process"] == "CNC Finish Turning"
        insp_disk = json.loads(state_file.read_text(encoding="utf-8"))
        assert next(r for r in insp_disk["rows"] if r["id"] == "row_gdt")["part_description"] == "Main Bearing Runout"
        egf1 = egf01_gen.get_or_create_egf01(db, proj)
        egf_gdt_row = next(r for r in egf1["rows"] if r.get("param_id") == gdt_p["id"])
        assert egf_gdt_row["characteristic"] == "Main Bearing Runout"
        assert egf_gdt_row["instrument"] == "Zeiss CMM + V-Block"
        assert egf_gdt_row["mfg_process"] == "CNC Finish Turning"
        assert egf_gdt_row["mfg_feasible"] == "YES"

        # 2. Re-enter / change in GD&T (#gdtControlsTbl) -> propagates BACK to MFS, TFC, Stats, EG-F-01, IWS, Metrology
        feasibility_service.update_gdt_feasibility_decisions(
            db,
            proj,
            [{
                "id": gdt_rec["id"],
                "engineer_achievable": "No",
                "engineer_comments": "Requires cylindrical grinding due to concentricity stackup",
                "inspection_instrument": "Roundness Tester (Talyrond)",
            }],
        )
        params_after_gdt = feasibility_service.sync_project_parameters(db, proj)
        gdt_p2 = next(p for p in params_after_gdt if p["id"] == gdt_p["id"])
        assert gdt_p2["manufacturing_feasibility"] == "No"
        assert gdt_p2["manufacturing_comments"] == "Requires cylindrical grinding due to concentricity stackup"
        assert gdt_p2["measurement_system"] == "Roundness Tester (Talyrond)"

        tfc2 = feasibility_service.get_or_init_tfc(db, proj)
        assert tfc2["summary"]["gdt"]["no"] == 1
        assert tfc2["summary"]["manufacturing"]["no"] == 1

        egf2 = egf01_gen.get_or_create_egf01(db, proj)
        egf_gdt_row2 = next(r for r in egf2["rows"] if r.get("param_id") == gdt_p["id"])
        assert egf_gdt_row2["mfg_feasible"] == "NO"
        assert "cylindrical grinding" in egf_gdt_row2["mfg_reason"]
        assert egf_gdt_row2["instrument"] == "Roundness Tester (Talyrond)"

        iws2 = feasibility_service.get_inspection_work_standard(db, proj)
        iws_gdt = next(r for r in iws2["rows"] if r["id"] == gdt_p["id"])
        assert iws_gdt["measurement_system"] == "Roundness Tester (Talyrond)"

        metro2 = metrology_service.get_project_metrology_workspace(db, proj)
        assert metro2["gdt_controls"][0]["engineer_achievable"] == "No"
        assert metro2["gdt_controls"][0]["inspection_instrument"] == "Roundness Tester (Talyrond)"

        # 3. Re-enter AGAIN multiple times (No -> Pending Verification -> Yes) -> never locked out
        for status_val, cmt_val in (
            ("Pending Verification", "Awaiting fixture quote"),
            ("Yes", "Approved with steady rest"),
        ):
            feasibility_service.update_gdt_feasibility_decisions(
                db,
                proj,
                [{"id": gdt_rec["id"], "engineer_achievable": status_val, "engineer_comments": cmt_val}],
            )
            p_chk = next(p for p in feasibility_service.sync_project_parameters(db, proj) if p["id"] == gdt_p["id"])
            assert p_chk["manufacturing_feasibility"] == status_val
            assert p_chk["manufacturing_comments"] == cmt_val

        # 4. Edit Review Section (#inspReviewTbl): change specification, balloon, and add a new GD&T row + delete linear row
        _write_insp([
            {"id": "row_gdt", "balloon": 7, "type": "gdt:circular_runout", "category": "inspectable", "characteristic": "↗ 0.15 C D", "specification": "↗ 0.15 C D", "original_value": "↗ 0.25 C D", "part_description": "Updated Journal Runout", "unit": "mm", "nominal": 0.0, "tol_plus": 0.15, "tol_minus": 0.0},
            {"id": "row_flat", "balloon": 8, "type": "gdt:flatness", "category": "inspectable", "characteristic": "[⏥|0.02]", "specification": "[⏥|0.02]", "original_value": "[⏥|0.02]", "part_description": "Mounting Face", "unit": "mm", "nominal": 0.0, "tol_plus": 0.02, "tol_minus": 0.0},
        ])
        sync3 = feasibility_service.propagate_universal_sync(db, proj)
        assert len(sync3["parameters"]) == 2  # deleted row_lin pruned!
        assert {p["inspection_row_id"] for p in sync3["parameters"]} == {"row_gdt", "row_flat"}
        p_gdt3 = next(p for p in sync3["parameters"] if p["inspection_row_id"] == "row_gdt")
        assert p_gdt3["original_value"] == "↗ 0.15 C D"
        assert p_gdt3["balloon_number"] == "7"
        assert p_gdt3["parameter_description"] == "Updated Journal Runout"
        assert len(sync3["gdt_controls"]) == 2
        g_runout3 = next(g for g in sync3["gdt_controls"] if g["inspection_row_id"] == "row_gdt")
        assert g_runout3["original_value"] == "↗ 0.15 C D"
        assert g_runout3["tolerance_zone"] == "0.15 mm"
        assert g_runout3["engineer_achievable"] == "Yes"  # preserved across spec edit!
        g_flat3 = next(g for g in sync3["gdt_controls"] if g["inspection_row_id"] == "row_flat")
        assert g_flat3["symbol"] == "⏥"
        assert g_flat3["category"] == "Form"


def test_egf01_autofills_strictly_from_user_inputs_and_preserves_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EG-F-01 must NOT invent Turning/CNC/YES/Y/VMS when user hasn't answered; once user enters inputs
    in Manufacturing/Measurement Feasibility, TFC, and Metrology, EG-F-01 auto-fills them cleanly."""
    from app.modules.feasibility_report import export_egf01_excel, export_egf01_pdf

    SessionMaker = _make_db_session(tmp_path, monkeypatch)
    pid = "proj_egf_autofill"
    insp_dir = tmp_path / "outputs" / pid / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)
    (insp_dir / "inspection_state.json").write_text(
        json.dumps({
            "rows": [
                {
                    "id": "r_od",
                    "balloon": 1,
                    "type": "diameter",
                    "category": "inspectable",
                    "characteristic": "Ø60.99 ±0.25",
                    "specification": "Ø60.99 ±0.25",
                    "original_value": "Ø60.99 ±0.25",
                    "part_description": "",
                    "unit": "mm",
                    "nominal": 60.99,
                    "tol_plus": 0.25,
                    "tol_minus": 0.25,
                    "view": "SECTION A-A",
                    "classification": "K",
                },
                {
                    "id": "r_len",
                    "balloon": 2,
                    "type": "linear",
                    "category": "inspectable",
                    "characteristic": "24.44 ±0.5",
                    "specification": "24.44 ±0.5",
                    "original_value": "24.44 ±0.5",
                    "part_description": "",
                    "unit": "mm",
                    "nominal": 24.44,
                    "tol_plus": 0.5,
                    "tol_minus": 0.5,
                    "view": "SECTION A-A",
                    "classification": "none",
                },
            ],
            "validated": {"characteristics": [], "has_existing_balloons": True},
        }),
        encoding="utf-8",
    )

    with SessionMaker() as db:
        proj = DrawingProject(
            id=pid,
            drawing_name="pulley_test.pdf",
            original_file=str(tmp_path / "pulley_test.pdf"),
            file_type="pdf",
            processing_status="completed",
            analysis_json=json.dumps({"notes_info": {"material": "EN8D", "revision": "Rev B"}}),
        )
        db.add(proj)
        db.commit()

        # Seed calibrated metrology instruments in isolated DB
        from app.db import MetrologyInstrument, MetrologyRecord
        db.add(
            MetrologyInstrument(
                id="inst_om_t1",
                instrument_code="OM-001",
                instrument_type="micrometer",
                make_model="Mitutoyo Outside Micrometer 293-240-30",
                resolution="0.001",
                unit="mm",
                calibration_status="Calibrated",
            )
        )
        db.commit()

        # 1. Before any user input -> NO fabricated Turning/CNC/YES/Y/VMS!
        egf_init = egf01_gen.get_or_create_egf01(db, proj)
        row_od0 = next(r for r in egf_init["rows"] if r.get("inspection_row_id") == "r_od")
        row_len0 = next(r for r in egf_init["rows"] if r.get("inspection_row_id") == "r_len")
        assert row_od0["mfg_process"] == ""
        assert row_od0["machine_name"] == ""
        assert row_od0["mfg_feasible"] == ""
        assert row_od0["instrument"] == ""
        assert row_od0["least_count"] == ""
        assert row_od0["meas_feasible"] == ""
        assert row_len0["mfg_feasible"] == ""
        assert row_len0["meas_feasible"] == ""
        assert egf_init["summary"]["mfg_yes"] == 0
        assert egf_init["summary"]["meas_yes"] == 0
        assert egf_init["summary"]["mfg_pending"] >= 2

        # 2. User fills Manufacturing & Measurement Feasibility for row 1 (leaving row 2 Pending)
        feasibility_service.update_parameter_feasibility(
            db,
            proj,
            [{
                "id": row_od0["param_id"],
                "parameter_description": "Pulley Outer Diameter",
                "manufacturing_process": "CNC Finish Turning",
                "manufacturing_feasibility": "Yes",
                "manufacturing_comments": "Single setup CNC finish pass",
                "measurement_system": "Outside Micrometer (0.001 mm)",
                "measurement_feasibility": "Yes",
                "measurement_comments": "Verified 10:1 gauge capability",
            }],
        )
        # User also signs off TFC & approves Material Readiness
        feasibility_service.update_tfc_decisions(
            db,
            proj,
            [{"item_key": "material_readiness", "feasibility_status": "Yes", "engineer_comments": "EN8D stock confirmed"}],
            sign_off_status="Feasible",
            signed_by="Muthu",
        )
        # User logs 2 Step 10 Metrology readings for row 1 -> auto-computes Cp / Cpk & Gauge No.
        for val in ("60.98", "61.00"):
            db.add(
                MetrologyRecord(
                    id=f"mr_{val}",
                    drawing_id=pid,
                    characteristic_id=row_od0["param_id"],
                    balloon_number="1",
                    feature_name="Pulley Outer Diameter",
                    instrument_id="inst_om_t1",
                    instrument_code="OM-001",
                    lsl="60.74",
                    usl="61.24",
                    observed_value=val,
                    corrected_value=val,
                    conformity_status="PASS",
                )
            )
        db.commit()

        # 3. Fetch EG-F-01 -> Row 1 auto-filled from user inputs; Row 2 remains cleanly Pending!
        egf_filled = egf01_gen.get_or_create_egf01(db, proj)
        row_od1 = next(r for r in egf_filled["rows"] if r.get("inspection_row_id") == "r_od")
        row_len1 = next(r for r in egf_filled["rows"] if r.get("inspection_row_id") == "r_len")
        mat_row = next(r for r in egf_filled["rows"] if r.get("characteristic") == "MATERIAL")

        assert row_od1["characteristic"] == "Pulley Outer Diameter"
        assert row_od1["mfg_process"] == "CNC Finish Turning"
        assert row_od1["machine_name"] == "CNC Turning"
        assert row_od1["mfg_feasible"] == "YES"
        assert row_od1["mfg_reason"] == "Single setup CNC finish pass"
        assert row_od1["instrument"] == "Outside Micrometer (0.001 mm)"
        assert row_od1["least_count"] == "0.001"
        assert row_od1["gauge_photo_no"] == "OM-001"
        assert row_od1["meas_feasible"] == "Y"
        assert row_od1["meas_reason"] == "Verified 10:1 gauge capability"
        assert "Cp " in row_od1["capability"] and "Cpk " in row_od1["capability"]

        assert row_len1["mfg_feasible"] == ""
        assert row_len1["meas_feasible"] == ""
        assert row_len1["mfg_process"] == ""
        assert row_len1["instrument"] == ""

        assert mat_row["mfg_feasible"] == "YES"
        assert mat_row["mfg_reason"] == "EN8D stock confirmed"
        assert egf_filled["signoff"]["prepared_by_vendor"]["name"] == "Muthu"
        assert egf_filled["header"]["rev_no_date"] == "Rev B"

        # 4. Saving EG-F-01 back must keep row 2 as Pending Verification (not turn it into Yes!)
        egf01_gen.sync_egf01_edits_to_project(db, proj, egf_filled["rows"])
        params_after = feasibility_service.sync_project_parameters(db, proj)
        p_len_after = next(p for p in params_after if p["inspection_row_id"] == "r_len")
        assert p_len_after["manufacturing_feasibility"] == "Pending Verification"
        assert p_len_after["measurement_feasibility"] == "Pending Verification"

        # 5. Excel & PDF exports work cleanly with mixed YES / Pending rows
        xlsx_bytes = export_egf01_excel(egf_filled)
        pdf_bytes = export_egf01_pdf(egf_filled)
        assert len(xlsx_bytes) > 1000
        assert pdf_bytes.startswith(b"%PDF")
