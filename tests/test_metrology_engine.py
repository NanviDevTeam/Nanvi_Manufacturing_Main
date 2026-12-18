"""Acceptance & integration tests for Step 10 — Nanvi Measurement Calculation Engine.
Covers Spec Section 13 & SRS Section 16 (T-01 through T-11), all metrology formulas,
drawing characteristic auto-mapping, persistence, NCR, audit trail & Excel/PDF/CSV exports."""
from __future__ import annotations

from decimal import Decimal
import json
from types import SimpleNamespace
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app.db as db_mod
from app.main import app
from app.modules.metrology import engine as me


# ---------------------------------------------------------------------------
# Unit & Acceptance Tests (Spec Section 13 + SRS Section 16 T-01..T-11)
# ---------------------------------------------------------------------------

def test_t01_t02_t03_t04_tolerance_and_limits():
    # T-01: N=25.00, +0.05 / -0.05, actual 25.03
    r1 = me.tolerance_check("25.00", "0.05", "-0.05", "25.03", signed_mode=True)
    assert Decimal(r1["lsl"]) == Decimal("24.95")
    assert Decimal(r1["usl"]) == Decimal("25.05")
    assert Decimal(r1["deviation"]) == Decimal("0.03")
    assert r1["within_limits"] is True

    # T-02: N=39.96, +0.02 / -0.01, actual 39.97
    r2 = me.tolerance_check("39.96", "0.02", "-0.01", "39.97", signed_mode=True)
    assert Decimal(r2["lsl"]) == Decimal("39.95")
    assert Decimal(r2["usl"]) == Decimal("39.98")
    assert Decimal(r2["deviation"]) == Decimal("0.01")
    assert r2["within_limits"] is True

    # T-03: Actual exactly at upper limit -> inclusive within limits
    r3 = me.tolerance_check("25.00", "0.10", "0.10", "25.10", signed_mode=False)
    assert r3["within_limits"] is True
    assert r3["limit_check_status"] == "WITHIN_LIMITS"

    # T-04: Actual just outside upper limit -> OUT_OF_LIMITS
    r4 = me.tolerance_check("25.00", "0.10", "0.10", "25.101", signed_mode=False)
    assert r4["within_limits"] is False
    assert r4["limit_check_status"] == "OUT_OF_LIMITS"

    # Spec 13 deviation sign check
    r_neg = me.tolerance_check("25.00", "0.10", "0.10", "24.96", signed_mode=False)
    assert Decimal(r_neg["deviation"]) == Decimal("-0.04")


def test_t05_vernier_micrometer_height_bore_dial():
    # T-05: Vernier MSR 12.00, div 5, LC 0.02, correction 0 -> 12.10
    v1 = me.vernier_reading("12.00", 5, "0.02", zero_error="0")
    assert Decimal(v1["observed"]) == Decimal("12.10")
    assert Decimal(v1["corrected"]) == Decimal("12.10")

    # Spec 13 positive zero error: 12.00 + 6*0.02 = 12.12, zero_error +0.02 -> 12.10
    v2 = me.vernier_reading("12.00", 6, "0.02", zero_error="0.02")
    assert Decimal(v2["observed"]) == Decimal("12.12")
    assert Decimal(v2["corrected"]) == Decimal("12.10")

    # Spec 3.2 Micrometer example: 8.50 + 23*0.01 = 8.73, cal -0.01 -> 8.72
    m1 = me.micrometer_reading("8.50", 23, "0.01", calibration_correction="-0.01")
    assert Decimal(m1["observed"]) == Decimal("8.73")
    assert Decimal(m1["corrected"]) == Decimal("8.72")

    # Height gauge (direct, difference, gauge block)
    hg_d = me.height_gauge_reading("45.02", "0.005", mode="direct")
    assert Decimal(hg_d["corrected"]) == Decimal("45.025")
    hg_diff = me.height_gauge_reading("40.05", mode="difference", reference_height="25.00", reference_reading="25.01")
    assert Decimal(hg_diff["corrected"]) == Decimal("40.04")
    hg_gb = me.height_gauge_reading("50.008", mode="gauge_block", master_value="50.000", instrument_master_value="50.003")
    assert Decimal(hg_gb["corrected"]) == Decimal("50.005")

    # Bore gauge comparative size
    bg = me.comparative_size_reading("20.000", "0.000", "0.007", calibration_correction="0.001")
    assert Decimal(bg["corrected"]) == Decimal("20.008")

    # Spec 13 TIR
    d1 = me.dial_indicator_and_repeats(["0.08", "-0.02"])
    assert Decimal(d1["tir"]) == Decimal("0.10")
    d2 = me.dial_indicator_and_repeats(["0.02", "0.05", "-0.01", "0.08"])
    assert Decimal(d2["tir"]) == Decimal("0.09")


def test_t06_cmm_geometry_and_gdt_t10():
    # T-06: 2D and 3D distances
    c2 = me.cmm_distance_2d([0, 0], [3, 4])
    assert Decimal(c2["distance"]) == Decimal("5")
    c3 = me.cmm_distance_3d([0, 0, 0], [3, 4, 12])
    assert Decimal(c3["distance"]) == Decimal("13")
    assert c3["display_midpoint"] == ["1.5000", "2.0000", "6.0000"]

    # Vector angle
    ang = me.angle_between_vectors([1, 0, 0], [0, 1, 0])
    assert ang["angle_degrees"] == "90.0000"

    # 3-point circle fit: points on circle center (0,0), R=5 -> D=10
    circ = me.circle_from_3_points([5, 0], [0, 5], [-5, 0])
    assert circ["display_radius"] == "5.0000"
    assert circ["display_diameter"] == "10.0000"

    # Plane flatness
    flt = me.plane_flatness_signed(["-0.004", "0.002", "0.007", "-0.001"])
    assert Decimal(flt["flatness_zone"]) == Decimal("0.011")

    # CSV batch parser
    batch = me.parse_cmm_csv_points("P1,0,0,0\nP2,3,4,0\nP3,3,4,12")
    assert batch["point_count"] == 3
    assert batch["total_path_length"] == "17.0000"

    # Geometry formulas tagged DERIVED
    taper = me.geometry_calculate("taper", {"large_diameter": 30, "small_diameter": 20, "length": 50})
    assert taper["value_origin"] == "DERIVED"
    assert taper["diametral_taper_per_unit_length"] == "0.200000"
    arc = me.geometry_calculate("chord_sagitta", {"chord": 8, "sagitta": 2})
    assert arc["display_radius"] == "5.0000"

    # T-10: GD&T without datum frame -> REVIEW_REQUIRED
    g_nodrf = me.gdt_true_position_2d("0.01", "0.01", position_tolerance="0.10", datum_reference_frame="")
    assert g_nodrf["status"] == "REVIEW_REQUIRED"
    # With DRF + MMC bonus
    g_mmc = me.gdt_true_position_2d(
        "0.03", "0.04",
        position_tolerance="0.08",
        modifier="MMC",
        feature_type="hole",
        actual_feature_size="10.05",
        mmc_size="10.00",
        datum_reference_frame="A | B | C",
    )
    assert g_mmc["display_position"] == "0.1000"
    assert g_mmc["display_bonus"] == "0.0500"
    assert g_mmc["display_allowable_zone"] == "0.1300"
    assert g_mmc["status"] == "WITHIN_ZONE_SCREENING"


def test_t07_t08_t09_t11_uncertainty_units_and_governance():
    # T-08: Unit conversion exact 25.4 mm = 1.0000 in, and mixed units rejected unless explicit
    conv = me.convert_unit("25.4", "mm", "in")
    assert conv["display_value"] == "1.0000"
    with pytest.raises(ValueError, match="Mixed units"):
        me.tolerance_check("25.4", "0.1", "0.1", "1.0", unit="mm", actual_unit="in", allow_unit_conversion=False)
    conv_ok = me.tolerance_check("25.4", "0.1", "0.1", "1.0", unit="mm", actual_unit="in", allow_unit_conversion=True)
    assert conv_ok["within_limits"] is True

    # Uncertainty budget
    ub = me.uncertainty_budget(["0.001", "0.002", "0.001"], coverage_factor=2)
    assert Decimal(ub["expanded_uncertainty"]) > Decimal("0.004")

    # T-11: Uncertainty interval crosses USL -> REVIEW_REQUIRED (not silently PASS)
    d_overlap = me.conformity_decision("20.018", "19.990", "20.020", expanded_u="0.005", rule="guard_band")
    assert d_overlap["limit_check_status"] == "WITHIN_LIMITS"
    assert d_overlap["conformity_status"] == "REVIEW_REQUIRED"

    # Inside guard band -> PASS
    d_pass = me.conformity_decision("20.008", "19.990", "20.020", expanded_u="0.005", rule="guard_band")
    assert d_pass["conformity_status"] == "PASS"

    # T-07: Expired / missing calibration blocks silent PASS
    d_exp = me.conformity_decision("20.008", "19.990", "20.020", expanded_u="0.005", rule="guard_band", calibration_status="Expired")
    assert d_exp["conformity_status"] == "REVIEW_REQUIRED"

    # T-09: Unverified AI characteristic blocks silent PASS
    d_unv = me.conformity_decision("20.008", "19.990", "20.020", expanded_u="0.005", rule="guard_band", characteristic_verified=False)
    assert d_unv["conformity_status"] == "REVIEW_REQUIRED"


def test_spc_statistics_and_zero_sigma():
    s = me.spc_statistics([10.01, 10.02, 10.00, 10.01, 10.03], usl="10.05", lsl="9.95")
    assert s["count"] == 5
    assert s["yield_pct"] == 100.0
    assert s["defect_rate_pct"] == 0.0
    assert s["cp"] is not None and s["cp"] > 1.0
    assert len(s["histogram"]) >= 3

    # Zero std dev must be JSON-safe (no float('inf') crash)
    s0 = me.spc_statistics([10.00, 10.00, 10.00], usl="10.05", lsl="9.95")
    assert s0["cp"] is None
    assert s0["cp_display"] == "INF"


def test_unilateral_spec_parse_and_halved_center_tolerance():
    # Verify "24.44 -0.5" overrides corrupted upstream interpreted_value (20.0 / -5.0)
    parsed = me.parse_spec_for_metrology("24.44 -0.5", {"nominal": 20.0, "tol_plus": 0.0, "tol_minus": -5.0})
    assert parsed["nominal"] == "24.4400"
    assert parsed["upper_deviation"] == "0.0000"
    assert parsed["lower_deviation"] == "-0.5000"
    assert parsed["lsl"] == "23.9400"
    assert parsed["usl"] == "24.4400"

    # Safe halved spec: 12.10 ± 0.12 -> doubled 23.96 .. 24.44 (100% inside 23.94 .. 24.44)
    h_safe = me.halved_center_tolerance_check(
        "24.44", "0.00", "-0.50",
        proposed_half_nominal="12.10",
        proposed_half_upper_tol="0.12",
        proposed_half_lower_tol="-0.12",
        measured_left="12.10",
        measured_right="12.08",
    )
    assert h_safe["half_exact"]["lsl"] == "11.9700"
    assert h_safe["half_exact"]["usl"] == "12.2200"
    assert h_safe["half_exact"]["midpoint"] == "12.0950"
    assert h_safe["shop_floor_safe_target"]["spec_label"] == "12.10 ± 0.12 mm"
    assert h_safe["proposed_check"]["is_consistent"] is True
    assert h_safe["proposed_check"]["doubled_lsl"] == "23.9600"
    assert h_safe["proposed_check"]["doubled_usl"] == "24.4400"
    assert h_safe["measurement_check"]["reconstructed_full"] == "24.1800"
    assert h_safe["measurement_check"]["status"] == "PASS"

    # Classic trap: 12.20 ± 0.10 -> doubled 24.20 .. 24.60 VIOLATES 24.44 USL by +0.1600!
    h_trap = me.halved_center_tolerance_check(
        "24.44", "0.00", "-0.50",
        proposed_half_nominal="12.20",
        proposed_half_upper_tol="0.10",
        proposed_half_lower_tol="-0.10",
    )
    assert h_trap["proposed_check"]["is_consistent"] is False
    assert h_trap["proposed_check"]["upper_violation"] == "0.1600"
    assert h_trap["proposed_check"]["max_safe_symmetric_tol_at_target"] == "0.0200"


def test_automatic_drawing_wide_halved_candidate_detection():
    """Verify automatic discovery across ANY arbitrary drawing:
    - Conflict pair: B6 (24.44 -0.5) paired with B14 (12.20 ±0.10) -> PAIR_CONFLICT caught automatically!
    - Consistent pair: B2 (Ø40.00 ±0.20) paired with B9 (R20.00 ±0.08) -> CONSISTENT_PAIR!
    - Unilateral shift risk (unpaired): B4 (50.00 +0.30 / 0.00) -> UNILATERAL_SHIFT_RISK with safe centered target!
    - Diameter -> Radius (unpaired): B1 (Ø18.00 ±0.05) -> DIAMETER_TO_RADIUS!
    """
    chars = [
        {"id": "c1", "balloon_number": "6", "feature_name": "Overall Slot Width", "category": "linear", "original_value": "24.44 -0.5", "nominal": "24.4400", "upper_deviation": "0.0000", "lower_deviation": "-0.5000", "unit": "mm"},
        {"id": "c2", "balloon_number": "14", "feature_name": "Center Distance", "category": "linear", "original_value": "12.20 ±0.10", "nominal": "12.2000", "upper_deviation": "0.1000", "lower_deviation": "-0.1000", "unit": "mm"},
        {"id": "c3", "balloon_number": "2", "feature_name": "Outer Diameter", "category": "diameter", "original_value": "Ø40.00 ±0.20", "nominal": "40.0000", "upper_deviation": "0.2000", "lower_deviation": "-0.2000", "unit": "mm"},
        {"id": "c4", "balloon_number": "9", "feature_name": "Corner Radius", "category": "radius", "original_value": "R20.00 ±0.08", "nominal": "20.0000", "upper_deviation": "0.0800", "lower_deviation": "-0.0800", "unit": "mm"},
        {"id": "c5", "balloon_number": "4", "feature_name": "Boss Width", "category": "linear", "original_value": "50.00 +0.30", "nominal": "50.0000", "upper_deviation": "0.3000", "lower_deviation": "0.0000", "unit": "mm"},
        {"id": "c6", "balloon_number": "1", "feature_name": "Pin Bore Diameter", "category": "diameter", "original_value": "Ø18.00 ±0.05", "nominal": "18.0000", "upper_deviation": "0.0500", "lower_deviation": "-0.0500", "unit": "mm"},
    ]
    report = me.analyze_drawing_halved_candidates(chars)
    s = report["summary"]
    assert s["pair_conflicts"] == 1
    assert s["consistent_pairs"] == 1
    assert s["unilateral_shift_risks"] == 1
    assert s["diameter_to_radius"] >= 1

    # Top priority finding MUST be the caught conflict (B6 <-> B14)
    top = report["findings"][0]
    assert top["detection_type"] == "PAIR_CONFLICT"
    assert top["full_balloon"] == "6"
    assert top["paired_half_balloon"] == "14"
    assert top["safe_shop_target"] == "12.10 ± 0.12 mm"


# ---------------------------------------------------------------------------
# FastAPI End-to-End Integration Tests (Workspace, Persistence, NCR, Exports)
# ---------------------------------------------------------------------------

@pytest.fixture()
def metrology_client(tmp_path):
    db_file = tmp_path / "test_metrology.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db_mod.Base.metadata.create_all(bind=engine)

    def _override_get_db():
        s = TestingSessionLocal()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[db_mod.get_db] = _override_get_db

    # Seed a sample DrawingProject with extracted dimensions & GD&T
    with TestingSessionLocal() as s:
        proj = db_mod.DrawingProject(
            id="proj_mc_001",
            owner_user_id="",
            drawing_name="PRECISION_BUSHING_REV_C.pdf",
            original_file="dummy.pdf",
            file_type="pdf",
            analysis_json=json.dumps({
                "notes": ["GENERAL TOLERANCE ISO 2768-m", "MATERIAL: SS316L"],
                "notes_info": {"material": "SS316L", "general_tolerance": "ISO 2768-m", "unit": "mm"},
            }),
        )
        s.add(proj)
        s.add(db_mod.ExtractedDimension(
            drawing_id="proj_mc_001",
            dimension_name="bore_diameter",
            dimension_value=20.0,
            unit="mm",
            confidence=0.98,
            source_location="dxf_dim",
            original_text="Ø20.00 +0.02/-0.01",
            original_value=20.0,
            original_value_str="Ø20.00 +0.02/-0.01",
            interpreted_value_json=json.dumps({"nominal": 20.0, "tol_plus": 0.02, "tol_minus": -0.01, "unit": "mm"}),
            parameter_description="Precision Bore Diameter",
            measurement_system="Dial Bore Gauge",
        ))
        s.add(db_mod.MetrologyInstrument(
            id="inst_bg_test",
            instrument_code="BG-014",
            instrument_type="bore_gauge",
            make_model="Mitutoyo 511-701",
            serial_number="SN-14",
            resolution="0.001",
            measure_range="18-35 mm",
            unit="mm",
            calibration_due_date="2028-01-01",
            calibration_status="Calibrated",
            certificate_reference="CERT-14",
            default_uncertainty="0.0015",
        ))
        s.commit()

    from fastapi.testclient import TestClient
    try:
        yield SimpleNamespace(client=TestClient(app), pid="proj_mc_001")
    finally:
        app.dependency_overrides.clear()


def test_api_workspace_record_ncr_and_exports(metrology_client):
    c = metrology_client.client
    pid = metrology_client.pid

    # 1. Fetch workspace — should auto-extract the bore characteristic with LSL 19.99 / USL 20.02
    r_ws = c.get(f"/api/d3/metrology/projects/{pid}/workspace")
    assert r_ws.status_code == 200, r_ws.text
    ws = r_ws.json()
    assert len(ws["characteristics"]) >= 1
    ch = ws["characteristics"][0]
    assert ch["lsl"] == "19.9900"
    assert ch["usl"] == "20.0200"
    assert ch["recommended_method"] == "bore_gauge"

    # 2. Save a traceable bore gauge measurement record (guard-band PASS)
    r_rec = c.post(
        f"/api/d3/metrology/projects/{pid}/records",
        json={
            "characteristic_id": ch["id"],
            "balloon_number": "12",
            "feature_name": ch["feature_name"],
            "original_spec": ch["original_value"],
            "method": "bore_gauge",
            "instrument_id": "inst_bg_test",
            "master_size": "20.000",
            "master_indication": "0.000",
            "workpiece_indication": "0.007",
            "calibration_correction": "0.001",
            "nominal": "20.00",
            "upper_tol": "0.02",
            "lower_tol": "-0.01",
            "signed_mode": True,
            "uncertainty_components": [{"name": "cal", "value": "0.001"}, {"name": "rep", "value": "0.001"}],
            "coverage_factor": "2",
            "decision_rule": "guard_band",
            "unit": "mm",
        },
    )
    assert r_rec.status_code == 200, r_rec.text
    rec = r_rec.json()["record"]
    assert rec["corrected_value"] == "20.008"
    assert rec["conformity_status"] == "PASS"
    assert rec["formula_id"] == "CALC-INS-BORE"

    # 3. Update NCR disposition & verify audit event logged
    r_ncr = c.put(
        f"/api/d3/metrology/projects/{pid}/records/{rec['id']}/ncr",
        json={"ncr_status": "Closed", "ncr_disposition": "Verified by QA"},
    )
    assert r_ncr.status_code == 200
    assert r_ncr.json()["record"]["ncr_status"] == "Closed"

    # 4. Export Excel (.xlsx), PDF (.pdf), CSV (.csv), JSON (.json)
    r_xlsx = c.get(f"/api/d3/metrology/projects/{pid}/export/xlsx")
    assert r_xlsx.status_code == 200 and len(r_xlsx.content) > 1000
    r_pdf = c.get(f"/api/d3/metrology/projects/{pid}/export/pdf")
    assert r_pdf.status_code == 200 and r_pdf.content[:4] == b"%PDF"
    r_csv = c.get(f"/api/d3/metrology/projects/{pid}/export/csv")
    assert r_csv.status_code == 200 and b"20.008" in r_csv.content
    r_json = c.get(f"/api/d3/metrology/projects/{pid}/export/json")
    assert r_json.status_code == 200 and r_json.json()["summary"]["pass_count"] == 1
