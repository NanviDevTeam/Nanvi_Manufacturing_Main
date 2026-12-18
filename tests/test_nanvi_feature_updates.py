"""End-to-end verification tests for Nanvi Manufacturing AI Feature Updates.

Verifies:
1. Nine reorganized modules in exact order & removed duplicate/unnecessary nav entries.
2. Original Drawing Dimension Protection (immutable `original_value` vs separate `interpreted_value`).
3. Parameter Table columns (`Serial Number`, `Parameter`, `Parameter Description`, `Specification`,
   `Measurement System`, `Feasibility Status`, `Engineer Comments`) and removal of visible
   `Unit`, `Type Badge`, and `Confidence Level` columns.
4. Realistic GD&T capability evaluation (rejecting ultra-tight/unconstrained controls, flagging
   verification required) + persistent Yes/No/Pending Verification and Engineer Comments.
5. Persistent TFC, Inspection Statistics, and Inspection Work Standard backends without duplicates.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import (  # noqa: E402
    Base,
    DrawingParameter,
    DrawingProject,
    ExtractedDimension,
    GdtFeasibilityRecord,
    TfcDecisionRecord,
)
from app.modules.drawing_to_3d import feasibility_service, routes, services  # noqa: E402
from app.modules.drawing_to_3d.intelligence import evaluate_gdt_characteristic_feasibility  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = ROOT / "app" / "static" / "index.html"
APP_JS = ROOT / "app" / "static" / "app.js"


def test_navigation_has_exact_nine_modules_and_clean_parameter_headers() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    js = APP_JS.read_text(encoding="utf-8")

    # Verify all 9 pipeline stages exist in exact order in the main UI stepper and sidebar hubs are clear
    assert 'id="stepper"' in html
    assert 'id="modensisHubs"' in html
    assert 'class="substeps"' not in html
    steps_m = re.search(r'const STEPS = \[(.*?)\];', js, re.DOTALL)
    assert steps_m is not None
    step_labels = re.findall(r'"\d+\.\s*([^"]+)"', steps_m.group(1))
    assert step_labels == [
        "Upload",
        "Measurement Feasibility Study",
        "Manufacturing Feasibility Study",
        "3D Model",
        "GD&T",
        "TFC",
        "Quotation",
        "Inspection Statistics",
        "Inspection Work Standard",
    ]
    assert '"7. Quotation"' in js and '"8. Inspection Statistics"' in js and '"9. Inspection Work Standard"' in js

    # Verify Parameter Table (#dimTbl) replaces Feature Name with Parameter Description & omits Unit/Type Badge/Confidence Level
    dim_m = re.search(r'<table class="tbl feas-tbl" id="dimTbl">\s*<thead>\s*<tr>(.*?)</tr>', html, re.DOTALL)
    assert dim_m is not None
    dim_headers = [h.strip() for h in re.findall(r"<th>(.*?)</th>", dim_m.group(1))]
    assert dim_headers == [
        "Serial Number",
        "Parameter",
        "Parameter Description",
        "Specification",
        "Measurement System",
        "Feasibility Status",
        "Engineer Comments",
    ]
    assert "Unit" not in dim_headers
    assert "Type / Badge" not in dim_headers
    assert "Confidence" not in dim_headers
    assert "Feature / Name" not in dim_headers
    assert "Feature Name" not in dim_headers

    # Verify GD&T table has Manufacturing Tolerance Achievable? and Engineer Comments columns
    gdt_m = re.search(r'<table class="tbl feas-tbl" id="gdtControlsTbl">\s*<thead>\s*<tr>(.*?)</tr>', html, re.DOTALL)
    assert gdt_m is not None
    gdt_headers = [h.replace("&amp;", "&").strip() for h in re.findall(r"<th>(.*?)</th>", gdt_m.group(1))]
    assert "Manufacturing Tolerance Achievable?" in gdt_headers
    assert "Engineer Comments" in gdt_headers


def test_gdt_feasibility_evaluates_realistic_machining_limits() -> None:
    # 1. Impossible 0.002 mm positional tolerance on Stainless Steel 316 -> MUST NOT be marked Yes
    tight = evaluate_gdt_characteristic_feasibility(
        {"control_key": "position", "name": "Position", "category": "Location", "tolerance": 0.002, "modifier": "RFS", "datums": ["A", "B"]},
        material_name="Stainless Steel 316",
        geom_type="prismatic_milled",
        part_envelope_mm=120.0,
    )
    assert tight["system_achievable"] == "No"
    assert "0.002" in tight["system_reason"] or "CNC" in tight["system_reason"]

    # 2. Missing datum on Orientation control -> MUST be marked No with reason
    no_datum = evaluate_gdt_characteristic_feasibility(
        {"control_key": "perpendicularity", "name": "Perpendicularity", "category": "Orientation", "tolerance": 0.05, "modifier": "RFS", "datums": []},
        material_name="Mild Steel",
    )
    assert no_datum["system_achievable"] == "No"
    assert "datum" in no_datum["system_reason"].lower()

    # 3. Missing machine records / missing tolerance -> Verification Required (never auto-Yes)
    missing_info = evaluate_gdt_characteristic_feasibility(
        {"control_key": "flatness", "name": "Flatness", "category": "Form", "tolerance": None, "modifier": "RFS", "datums": []},
        has_machine_records=False,
    )
    assert missing_info["system_achievable"] == "Verification Required"

    # 4. Realistic 0.25 mm MMC position with Datums A|B|C on Mild Steel -> Achievable
    feasible = evaluate_gdt_characteristic_feasibility(
        {"control_key": "position", "name": "Position", "category": "Location", "tolerance": 0.25, "modifier": "MMC", "datums": ["A", "B", "C"]},
        material_name="Mild Steel",
        geom_type="prismatic_milled",
        part_envelope_mm=120.0,
    )
    assert feasible["system_achievable"] == "Yes"


def test_immutable_original_values_and_persistent_feasibility_tfc_stats_iws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = tmp_path / "feature_updates.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    monkeypatch.setattr(feasibility_service, "DATA_DIR", tmp_path)

    with TestingSession() as db:
        proj = DrawingProject(
            id="proj_feat_01",
            drawing_name="shaft_housing.pdf",
            original_file=str(tmp_path / "shaft_housing.pdf"),
            file_type="pdf",
            processing_status="analysed",
            analysis_json=json.dumps({
                "ocr_text_found": ["1st Angle ISO", "[⌖|Ø0.003|A|B]", "[⏥|0.05]"],
                "notes": ["Material: Stainless Steel 316", "Surface finish Ra 0.8"],
                "notes_info": {
                    "material": "Stainless Steel 316",
                    "surface_finish": "Ra 0.8",
                    "tolerance_standard": "ISO 2768-mK",
                },
            }),
        )
        db.add(proj)
        db.flush()

        # Add exact unrounded original strings (e.g. "25.400 +0.015/-0.000")
        dim1 = ExtractedDimension(
            drawing_id=proj.id,
            dimension_name="outer_diameter_1",
            dimension_value=25.4,
            unit="mm",
            confidence=96.0,
            source_location="inside drawing (point value)",
            manually_verified=False,
            original_text="25.400 +0.015/-0.000",
            original_value=25.4,
            original_value_str="25.400 +0.015/-0.000",
        )
        db.add(dim1)
        db.commit()
        db.refresh(proj)

        # 1. Verify update_dimensions updates interpreted numeric value WITHOUT altering original_value_str or original_text
        services.update_dimensions(db, proj, [{"id": dim1.id, "value": 25.41, "unit": "mm", "manually_verified": True}])
        db.refresh(dim1)
        assert dim1.dimension_value == pytest.approx(25.41)
        assert dim1.original_value == pytest.approx(25.4)
        assert dim1.original_text == "25.400 +0.015/-0.000"
        assert dim1.original_value_str == "25.400 +0.015/-0.000"
        assert json.loads(dim1.interpreted_value_json)["numeric_value"] == pytest.approx(25.41)

        # 2. Sync & persist Measurement + Manufacturing Feasibility without losing original_value or duplicating rows
        params_res = routes.get_project_parameters(proj.id, db=db)
        params = params_res["parameters"]
        assert len(params) >= 2  # dim + surface finish note
        p_od = next(x for x in params if x["original_value"] == "25.400 +0.015/-0.000")
        assert p_od["measurement_feasibility"] == "Pending Verification"
        assert "unit" in p_od["internal_meta"]  # retained internally

        routes.save_parameter_feasibility(
            proj.id,
            routes.ParameterFeasibilityBody(items=[
                routes.ParameterFeasibilityItem(
                    id=p_od["id"],
                    parameter_description="Precision outer journal OD",
                    measurement_feasibility="Yes",
                    measurement_comments="Verify with 0.001 mm micrometer",
                    manufacturing_feasibility="No",
                    manufacturing_comments="Requires cylindrical grinding setup",
                    work_standard_status="Yes",
                    work_standard_comments="100% first-off inspection",
                )
            ]),
            db=db,
        )
        # Verify repeated sync creates NO duplicates and preserves immutable original_value & engineer decisions
        routes.get_project_parameters(proj.id, db=db)
        all_p_rows = db.query(DrawingParameter).filter(DrawingParameter.drawing_id == proj.id).all()
        assert len(all_p_rows) == len(params)
        reloaded_od = next(r for r in all_p_rows if r.id == p_od["id"])
        assert reloaded_od.original_value == "25.400 +0.015/-0.000"
        assert reloaded_od.parameter_description == "Precision outer journal OD"
        assert reloaded_od.measurement_feasibility == "Yes"
        assert reloaded_od.manufacturing_feasibility == "No"
        assert reloaded_od.work_standard_status == "Yes"

        # 3. Verify GD&T feasibility evaluation distinguishes system assessment from engineer decision and persists
        gdt_res = routes.get_gdt_feasibility(proj.id, db=db)
        gdts = gdt_res["gdt_controls"]
        assert len(gdts) >= 2
        g_pos = next(g for g in gdts if "0.003" in g["original_value"])
        assert g_pos["system_achievable"] == "No"
        assert g_pos["engineer_achievable"] == "Pending Verification"

        routes.save_gdt_feasibility(
            proj.id,
            routes.GdtFeasibilityBody(items=[
                routes.GdtFeasibilityItem(
                    id=g_pos["id"],
                    engineer_achievable="No",
                    engineer_comments="Tight 3 um concentric position not achievable without jig bore/grind",
                )
            ]),
            db=db,
        )
        gdt_reloaded = routes.get_gdt_feasibility(proj.id, db=db)["gdt_controls"]
        assert len(db.query(GdtFeasibilityRecord).filter(GdtFeasibilityRecord.drawing_id == proj.id).all()) == len(gdts)
        g_pos_reloaded = next(g for g in gdt_reloaded if g["id"] == g_pos["id"])
        assert g_pos_reloaded["engineer_achievable"] == "No"
        assert "jig bore" in g_pos_reloaded["engineer_comments"]
        assert g_pos_reloaded["system_achievable"] == "No"  # system assessment preserved distinctly

        # 4. Verify TFC rollup does NOT treat Pending Verification as Yes, and persists sign-off
        tfc = routes.get_tfc(proj.id, db=db)
        assert tfc["summary"]["gdt"]["pending"] >= 1
        assert tfc["summary"]["gdt"]["yes"] == 0
        routes.save_tfc(
            proj.id,
            routes.TfcUpdateBody(
                items=[
                    routes.TfcItemUpdate(
                        item_key="gdt_achievability",
                        feasibility_status="No",
                        engineer_comments="Need drawing tolerance relaxation request to ±0.015 mm",
                    )
                ],
                sign_off_status="Feasible with Modifications",
                signed_by="Muthu",
            ),
            db=db,
        )
        tfc_reloaded = routes.get_tfc(proj.id, db=db)
        assert tfc_reloaded["sign_off_status"] == "Feasible with Modifications"
        assert tfc_reloaded["signed_by"] == "Muthu"
        tfc_rows = db.query(TfcDecisionRecord).filter(TfcDecisionRecord.drawing_id == proj.id).all()
        assert len(tfc_rows) == 25
        tfc_keys = {r.item_key for r in tfc_rows}
        for expected_key in (
            "plating_surface_treatment",
            "corrosion_testing_plan",
            "lessons_learned_8d",
            "functional_surface_roughness",
            "rust_protection_packaging",
            "hydrogen_embrittlement_controls",
            "product_definition_completeness",
            "engineering_performance_specs",
            "process_capability_cpk",
            "production_capacity",
            "material_handling_efficiency",
            "capital_equipment_cost",
            "tooling_cost_feasibility",
            "alternative_mfg_methods_cost",
            "spc_requirement",
            "spc_similar_products",
            "spc_process_stability",
            "spc_cpk_threshold",
        ):
            assert expected_key in tfc_keys
        for item in tfc_reloaded["items"]:
            assert "nsk" not in item["item_title"].lower()
            assert "nsk" not in item["criteria"].lower()

        # 5. Verify Inspection Statistics & Inspection Work Standard match persisted data
        stats = routes.get_inspection_statistics(proj.id, db=db)
        assert stats["totals"]["total_parameters"] == len(params)
        assert stats["totals"]["gdt_characteristics"] == len(gdts)
        assert stats["feasibility_breakdown"]["measurement"]["yes"] == 1
        assert stats["feasibility_breakdown"]["manufacturing"]["no"] == 1

        iws = routes.get_inspection_work_standard(proj.id, db=db)
        iws_od = next(r for r in iws["rows"] if r["id"] == p_od["id"])
        assert iws_od["specification"] == "25.400 +0.015/-0.000"
        assert iws_od["feasibility_status"] == "Yes"
        assert iws_od["engineer_comments"] == "100% first-off inspection"


def test_unified_feasibility_empty_defaults_suggestions_and_two_way_description_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measurement System, Manufacturing Process, and Parameter Description default empty; datalists exist; description syncs two-way with inspection_state.json."""
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'id="measSystemSuggestions"' in html
    assert 'id="mfgProcessSuggestions"' in html
    assert "Coordinate Measuring Machine (CMM)" in html
    assert "3-Axis CNC Milling" in html

    monkeypatch.setattr(feasibility_service, "DATA_DIR", tmp_path)
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)

    pid = "proj_sync_1"
    insp_dir = tmp_path / "outputs" / pid / "inspection"
    insp_dir.mkdir(parents=True, exist_ok=True)
    state_file = insp_dir / "inspection_state.json"
    state_file.write_text(
        json.dumps(
            {
                "project_id": pid,
                "validated": {
                    "all_items": [{"id": "row_1", "text": "Ø25 ±0.05", "part_description": ""}],
                    "characteristics": [{"id": "row_1", "text": "Ø25 ±0.05", "part_description": ""}],
                },
                "rows": [
                    {
                        "id": "row_1",
                        "balloon": 1,
                        "type": "diameter",
                        "category": "inspectable",
                        "characteristic": "Ø25 ±0.05",
                        "original_value": "Ø25 ±0.05",
                        "part_description": "",
                        "nominal": 25.0,
                        "tol_plus": 0.05,
                        "tol_minus": 0.05,
                        "unit": "mm",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with Session() as db:
        proj = DrawingProject(id=pid, drawing_name="sync_test.pdf", original_file="sync_test.pdf", file_type="pdf")
        db.add(proj)
        db.commit()

        # 1. Defaults must all be empty unless user enters values
        params = feasibility_service.sync_project_parameters(db, proj)
        assert len(params) == 1
        p0 = params[0]
        assert p0["parameter_description"] == ""
        assert p0["measurement_system"] == ""
        assert p0["manufacturing_process"] == ""
        assert p0["inspection_row_id"] == "row_1"

        # 2. User edits Parameter Description + picks Measurement System & Manufacturing Process in Unified Feasibility -> syncs back to inspection_state.json
        updated = feasibility_service.update_parameter_feasibility(
            db,
            proj,
            [
                {
                    "id": p0["id"],
                    "parameter_description": "Main Shaft Bore",
                    "measurement_system": "Dial Bore Gauge",
                    "manufacturing_process": "CNC Turning & Boring",
                }
            ],
        )
        assert updated[0]["parameter_description"] == "Main Shaft Bore"
        assert updated[0]["measurement_system"] == "Dial Bore Gauge"
        assert updated[0]["manufacturing_process"] == "CNC Turning & Boring"
        insp_after = json.loads(state_file.read_text(encoding="utf-8"))
        assert insp_after["rows"][0]["part_description"] == "Main Shaft Bore"
        assert insp_after["validated"]["characteristics"][0]["part_description"] == "Main Shaft Bore"

        # 3. User clears Measurement System, Manufacturing Process, and Parameter Description -> stays empty on re-sync & clears inspection_state.json
        cleared = feasibility_service.update_parameter_feasibility(
            db,
            proj,
            [
                {
                    "id": p0["id"],
                    "parameter_description": "",
                    "measurement_system": "",
                    "manufacturing_process": "",
                }
            ],
        )
        assert cleared[0]["parameter_description"] == ""
        assert cleared[0]["measurement_system"] == ""
        assert cleared[0]["manufacturing_process"] == ""
        insp_cleared = json.loads(state_file.read_text(encoding="utf-8"))
        assert insp_cleared["rows"][0]["part_description"] == ""
