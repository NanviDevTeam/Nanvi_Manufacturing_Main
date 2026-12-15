"""Initial verification tests for Multi-Format Quotation Automation (Format 01)."""
from io import BytesIO
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from app.main import app
from app.modules.quotations.templates.format_01 import calculate_format_01, get_reference_sample_inputs


def test_format_01_matches_nsk_reference_exact():
    inputs = get_reference_sample_inputs()
    res = calculate_format_01(inputs)

    mat = res["material"]
    assert mat["input_weight_kg"] == 2.61
    assert mat["input_rm_cost_pc"] == 182.68
    assert mat["scrap_weight_pc_kg"] == 0.76
    assert mat["scrap_cost_pc"] == 14.59
    assert mat["total_material_cost_pc"] == 168.09

    proc = res["process"]
    assert proc["total_process_cost_pc"] == 991.25

    tr = res["transportation"]
    assert tr["total_cost_per_trip"] == 4744.00
    assert tr["profit_on_total_trip"] == 474.40
    assert tr["forwarding_cost_c"] == 104.37

    pk = res["packing"]
    assert pk["part_no_of_pcs"] == 12
    assert pk["bin_no_of_pcs"] == 22.20
    assert pk["bin_cost_pc"] == 1.33
    assert pk["total_packing_cost_d"] == 32.00

    oth = res["other"]
    assert oth["icc_cost_pc"] == 4.57
    assert oth["admin_cost_pc"] == 28.98
    assert oth["oh_cost_pc"] == 49.56
    assert oth["rejection_cost_pc"] == 23.19
    assert oth["profit_cost_pc"] == 115.93
    assert oth["total_other_cost_e"] == 222.23

    summ = res["summary"]
    assert summ["total_purchasing_price_pc"] == 1517.95
    assert summ["taper_lock_bush_cost"] == 1141.51
    assert summ["total_cost_per_piece_rs"] == 2659.46


def test_quotations_v2_api_and_exports():
    client = TestClient(app)

    tpl_res = client.get("/api/quotations-v2/templates")
    assert tpl_res.status_code == 200
    templates = tpl_res.json()["templates"]
    assert len(templates) == 5
    assert templates[0]["format_id"] == "format_01"
    assert templates[0]["status"] == "active"

    md_res = client.get("/api/quotations-v2/master-data")
    assert md_res.status_code == 200
    assert len(md_res.json()["master_data"]["materials"]) >= 1

    sample = get_reference_sample_inputs()
    calc_res = client.post("/api/quotations-v2/calculate", json={"format_id": "format_01", "inputs": sample})
    assert calc_res.status_code == 200
    assert calc_res.json()["result"]["summary"]["total_cost_per_piece_rs"] == 2659.46

    # Save, Duplicate, Update, Delete lifecycle
    create_res = client.post("/api/quotations-v2/records", json={
        "format_id": "format_01",
        "status": "final",
        "inputs": sample,
    })
    assert create_res.status_code == 200
    qid = create_res.json()["id"]

    dup_res = client.post(f"/api/quotations-v2/records/{qid}/duplicate")
    assert dup_res.status_code == 200
    dup_id = dup_res.json()["id"]
    assert dup_res.json()["status"] == "draft"

    # Excel & PDF exports
    xlsx_res = client.get(f"/api/quotations-v2/records/{qid}/export/excel")
    assert xlsx_res.status_code == 200
    wb = load_workbook(BytesIO(xlsx_res.content), data_only=False)
    ws = wb.active
    assert ws["C1"].value == "GUIC - MACHINING PART QUOTATION"
    assert str(ws["J10"].value).startswith("=")

    pdf_res = client.get(f"/api/quotations-v2/records/{qid}/export/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF")

    assert client.delete(f"/api/quotations-v2/records/{dup_id}").status_code == 200
    assert client.delete(f"/api/quotations-v2/records/{qid}").status_code == 200


def test_formats_02_to_05_active_calculate_and_export():
    client = TestClient(app)

    tpl_res = client.get("/api/quotations-v2/templates")
    assert tpl_res.status_code == 200
    templates = tpl_res.json()["templates"]
    assert len(templates) == 5
    assert all(t["status"] == "active" for t in templates)
    assert all(t["supports_excel"] and t["supports_pdf"] for t in templates)

    for fid in ("format_02", "format_03", "format_04", "format_05"):
        st = client.get(f"/api/quotations-v2/templates/{fid}/starter?preset=sample")
        assert st.status_code == 200, f"{fid} starter failed: {st.text}"
        data = st.json()
        total = data["result"]["summary"]["total_cost_per_piece_rs"]
        assert total > 0
        assert len(data["result"]["summary"]["breakdown_bars"]) >= 4

        calc = client.post("/api/quotations-v2/calculate", json={"format_id": fid, "inputs": data["inputs"]})
        assert calc.status_code == 200
        assert calc.json()["result"]["summary"]["total_cost_per_piece_rs"] == total

        xlsx_res = client.post("/api/quotations-v2/export/excel", json={"format_id": fid, "inputs": data["inputs"]})
        assert xlsx_res.status_code == 200
        wb = load_workbook(BytesIO(xlsx_res.content), data_only=False)
        assert wb.active.max_row >= 12

        pdf_res = client.post("/api/quotations-v2/export/pdf", json={"format_id": fid, "inputs": data["inputs"]})
        assert pdf_res.status_code == 200
        assert pdf_res.content.startswith(b"%PDF")

        rec = client.post("/api/quotations-v2/records", json={"format_id": fid, "status": "draft", "inputs": data["inputs"]})
        assert rec.status_code == 200
        rid = rec.json()["id"]
        assert client.get(f"/api/quotations-v2/records/{rid}/export/excel").status_code == 200
        assert client.get(f"/api/quotations-v2/records/{rid}/export/pdf").status_code == 200
        assert client.delete(f"/api/quotations-v2/records/{rid}").status_code == 200
