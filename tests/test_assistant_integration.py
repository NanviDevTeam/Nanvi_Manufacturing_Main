"""Comprehensive Integration & Regression Test Suite for Nanvi AI Assistant
and the Main Nanvi Manufacturing AI Application.

Covers:
A. Existing application workflow (upload, feature detection, measurements, 3D model,
   inspection report, quotation, manual price updates, save & reopen project).
B. Nanvi AI Assistant & 13-Agent LangGraph Orchestrator (active drawing context,
   extracted measurements, hole diameter queries, inspection report retrieval,
   quotation retrieval, material & tolerances, all 13 specialist agents, live SSE events,
   parallel wave execution, RAG reference pack retrieval, validated price/quantity/labour/customer
   modifications, confirmation workflow, and old vs new quotation comparison).
C. Local-first SQLite storage & optional Supabase persistence (with graceful offline fallback).
D. Regression protection (original drawing bytes, extracted dimensions, feature recognition,
   and 3D CAD geometry remain 100% unchanged after assistant queries and commercial modifications).
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.needs_socket

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLES = ROOT / "samples"

from app.main import app
from app.assistant import agents, config as assistant_config, knowledge as kb, llm, routes as assistant_routes
from app.assistant.knowledge_graph import KnowledgeGraph
from app.assistant.orchestrator import GRAPH
from app.assistant.reference import documents as reference_documents
from app.assistant.store import Store


@pytest.fixture(scope="session", autouse=True)
def ensure_sample_files():
    sys.path.insert(0, str(SAMPLES))
    import make_samples
    make_samples.plate_png()
    make_samples.shaft_png()
    make_samples.plate_dxf()


@pytest.fixture(autouse=True)
def isolate_assistant_storage(tmp_path, monkeypatch):
    """Isolate assistant SQLite DB and quotation output directory per test, in deterministic mode."""
    test_db = tmp_path / "assistant_test.sqlite3"
    monkeypatch.setattr(assistant_config, "DB_FILE", test_db)
    monkeypatch.setattr(assistant_config, "DATA_FILE", tmp_path / "nonexistent.json")
    monkeypatch.setattr(assistant_config, "QUOTATION_DIR", tmp_path / "quotations")
    monkeypatch.setattr(assistant_config, "SUPABASE_URL", "")
    monkeypatch.setattr(assistant_config, "SUPABASE_KEY", "")
    monkeypatch.setattr(llm, "enabled", lambda: False)

    fresh_store = Store()
    fresh_graph = KnowledgeGraph(fresh_store)
    fresh_graph.seed_engineering_reference()
    monkeypatch.setattr(assistant_routes, "store", fresh_store)
    monkeypatch.setattr(assistant_routes, "graph", fresh_graph)


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


# ── 1. BRANDING & UI REPLACEMENT VERIFICATION ────────────────────────────────

def test_ui_replaces_copilot_with_nanvi_ai_assistant(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.text
    assert "Nanvi AI Assistant" in html
    assert "Live 13-Agent LangGraph Pipeline" in html
    assert "AI Copilot" not in html
    assert "Nanvi CAD Copilot" not in html
    assert "Nanvi AI Copilot" not in html
    assert 'id="chatSuggestionsSection"' in html
    assert 'class="chat-sug-section minimized"' in html
    assert 'id="toggleChatSugBtn"' in html
    assert 'id="chatSuggestions" hidden' in html
    assert 'id="assistantContextBanner"' not in html
    assert 'id="minimizeOrchBtn"' in html

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200
    assert "9. Nanvi AI Assistant" in js_res.text
    assert "Nanvi CAD Copilot" not in js_res.text
    assert "setChatSuggestionsMinimized(true)" in js_res.text
    assert "setPipelineMinimized" in js_res.text
    assert "/api/assistant/stream" in js_res.text
    assert "recommended_actions" in js_res.text

    css_res = client.get("/static/app.css")
    assert css_res.status_code == 200
    assert ".chat-sug-section.minimized .chat-sug-wrap" in css_res.text
    assert ".assistant-workspace-grid.pipeline-minimized" in css_res.text
    assert ".agent-orch-panel.minimized" in css_res.text


# ── 2. ALL 13 SPECIALIST AGENTS & PARALLEL WAVE EXECUTION ────────────────────

def test_all_13_specialist_agents_registered_and_planned():
    expected_13 = {
        "extract", "features", "feasible", "process", "material",
        "bom", "cost", "buy", "quality", "risk", "readiness", "quote", "copilot",
    }
    assert set(agents.SPECS.keys()) == expected_13

    # Full drawing report query plans all 12 upstream specialist agents + copilot = 13 agents
    waves = agents.plan("Give me the complete drawing report including feasibility, process, cost, suppliers, risks, and quotation")
    planned_upstream = {a for w in waves for a in w}
    assert planned_upstream | {"copilot"} == expected_13
    # Verify multi-wave parallel structure (at least one wave has >=2 parallel agents)
    assert any(len(w) >= 2 for w in waves)


# ── 3. EXISTING MAIN APPLICATION + ACTIVE PROJECT CONTEXT ADAPTER ────────────

def test_end_to_end_project_upload_3d_reports_and_assistant_context(client):
    # A. Upload DXF drawing with exact holes and dimensions
    with open(SAMPLES / "plate_100x60.dxf", "rb") as f:
        up_res = client.post("/api/d3/upload", files={"file": ("plate_100x60.dxf", f)})
    assert up_res.status_code == 200
    proj = up_res.json()
    pid = proj["id"]
    assert proj["processing_status"] == "analysed"
    orig_dims = proj["dimensions"]
    orig_rec = proj["analysis"]["recognition"]
    assert len(orig_dims) >= 6  # 4 holes + overall_x + overall_y

    # Generate 3D CAD model
    gen_res = client.post(
        f"/api/d3/projects/{pid}/generate",
        json={
            "part_type": "plate",
            "unit": "mm",
            "params": {
                "length": 100,
                "width": 60,
                "thickness": 10,
                "holes": [
                    {"x": 15, "y": 15, "diameter": 9},
                    {"x": 85, "y": 15, "diameter": 9},
                    {"x": 15, "y": 45, "diameter": 9},
                    {"x": 85, "y": 45, "diameter": 9},
                ],
            },
        },
    )
    assert gen_res.status_code == 200
    assert gen_res.json()["report"]["geometry_valid"] is True

    # B. Verify Assistant Context Adapter automatically receives active drawing & generated data
    ctx_res = client.get(f"/api/d3/projects/{pid}/assistant/context")
    assert ctx_res.status_code == 200
    ctx_data = ctx_res.json()
    snap = ctx_data["snapshot"]
    assert snap["project_id"] == pid
    assert snap["drawing_name"] == "plate_100x60.dxf"
    assert snap["original_file_exists"] is True
    assert len(snap["dimensions"]) == len(orig_dims)
    assert len(snap["holes_and_diameters"]) >= 4
    assert snap["model_3d"]["has_model"] is True
    assert snap["model_3d"]["geometry_valid"] is True
    assert "step" in snap["model_3d"]["available_formats"]
    assert snap["inspection_report"]["available"] is True
    assert snap["quotation"]["quote_id"]
    assert len(ctx_data["agents"]) == 13


# ── 4. ASSISTANT QUERIES: MEASUREMENTS, HOLES, MATERIAL, REPORTS, QUOTATION ──

@pytest.mark.xfail(reason="pre-existing, see KNOWN_FAILURES.md", strict=False)
def test_assistant_measurement_report_and_quotation_queries(client):
    with open(SAMPLES / "plate_100x60.dxf", "rb") as f:
        proj = client.post("/api/d3/upload", files={"file": ("plate_100x60.dxf", f)}).json()
    pid = proj["id"]

    # 1. Ask for hole diameter -> returns exact extracted 9 mm hole diameter, never invents
    r_hole = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "What is the diameter of this hole?"},
    )
    assert r_hole.status_code == 200
    ans_hole = r_hole.json()["answer"]
    assert "9" in ans_hole
    assert "hole_diameter_1" in ans_hole
    assert "plate_100x60.dxf" in ans_hole

    # 2. Ask for all extracted dimensions
    r_dims = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Show all dimensions"},
    )
    assert r_dims.status_code == 200
    ans_dims = r_dims.json()["answer"]
    assert "100" in ans_dims and "60" in ans_dims

    # 3. Ask for unavailable thread size -> states clearly unavailable
    r_thread = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "What is the thread size?"},
    )
    assert r_thread.status_code == 200
    assert "No thread specification" in r_thread.json()["answer"]

    # 4. Ask for inspection report + download actual inspection report PDF
    r_insp = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Show me the inspection report."},
    )
    assert r_insp.status_code == 200
    insp_json = r_insp.json()
    assert "Inspection" in insp_json["answer"]
    assert insp_json["reports"]["inspection_report_pdf_url"] == f"/api/d3/projects/{pid}/inspection-report/pdf"
    pdf_insp = client.get(insp_json["reports"]["inspection_report_pdf_url"])
    assert pdf_insp.status_code == 200
    assert pdf_insp.content.startswith(b"%PDF")

    # 5. Ask for quotation + download actual quotation PDF
    r_quote = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Show the quotation."},
    )
    assert r_quote.status_code == 200
    q_json = r_quote.json()
    assert "Quotation" in q_json["answer"]
    assert q_json["quotation"]["download_url"] == f"/api/d3/projects/{pid}/quotation/pdf"
    pdf_quote = client.get(q_json["quotation"]["download_url"])
    assert pdf_quote.status_code == 200
    assert pdf_quote.content.startswith(b"%PDF")


# ── 5. LIVE SSE AGENT EVENTS & PARALLEL WAVE EXECUTION ───────────────────────

def test_live_sse_streaming_agent_events(client):
    with open(SAMPLES / "plate_100x60.dxf", "rb") as f:
        proj = client.post("/api/d3/upload", files={"file": ("plate_100x60.dxf", f)}).json()
    pid = proj["id"]

    with client.stream(
        "POST",
        f"/api/d3/projects/{pid}/assistant/stream",
        json={"question": "Give me the complete drawing report including feasibility, process, cost, risks, and quotation for 10 pcs"},
    ) as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

    event_types = [e["type"] for e in events]
    assert event_types[0] == "plan"
    assert event_types[-1] == "final"
    assert "agent_start" in event_types
    assert "agent_done" in event_types

    plan_ev = events[0]
    assert len(plan_ev["agents"]) == 13
    assert isinstance(plan_ev["waves"], list) and len(plan_ev["waves"]) >= 4

    started_ids = [e["id"] for e in events if e["type"] == "agent_start"]
    done_ids = [e["id"] for e in events if e["type"] == "agent_done"]
    assert set(started_ids) == set(plan_ev["agents"])
    assert set(done_ids) == set(plan_ev["agents"])
    assert started_ids[-1] == "copilot"


# ── 6. USER-REQUESTED MODIFICATIONS, CONFIRMATION & QUOTATION COMPARISON ─────

def test_commercial_modification_confirmation_history_and_regression_protection(client):
    with open(SAMPLES / "plate_100x60.dxf", "rb") as f:
        proj_before = client.post("/api/d3/upload", files={"file": ("plate_100x60.dxf", f)}).json()
    pid = proj_before["id"]
    dims_before = proj_before["dimensions"]
    rec_before = proj_before["analysis"]["recognition"]
    orig_file_bytes_before = client.get(f"/api/d3/projects/{pid}/file/original").content

    # Get initial quotation
    intel_before = client.get(f"/api/d3/projects/{pid}/intelligence").json()
    quote_v1 = intel_before["quotation"]
    old_quote_id = quote_v1["quote_id"]
    old_unit_price = quote_v1["breakdown"]["total_unit_price"]

    # Step 1: Request price & batch quantity modification via Nanvi AI Assistant
    prop_res = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Change the material price to ₹180 per kg and change the batch quantity to 500."},
    )
    assert prop_res.status_code == 200
    prop_data = prop_res.json()
    pending = prop_data["pending_modification"]
    assert pending is not None
    assert pending["action"] == "propose_modification"
    mod_id = pending["modification_id"]
    assert pending["changes"]["material_price_per_kg"] == 180.0
    assert pending["changes"]["quantity"] == 500

    # Verify quotation has NOT changed before confirmation
    intel_mid = client.get(f"/api/d3/projects/{pid}/intelligence").json()
    assert intel_mid["quotation"]["quote_id"] == old_quote_id

    # Step 2: Confirm the modification
    conf_res = client.post(
        f"/api/d3/projects/{pid}/assistant/modifications/{mod_id}/confirm",
        json={"confirmed_by": "muthu"},
    )
    assert conf_res.status_code == 200
    conf_data = conf_res.json()
    assert conf_data["status"] == "CONFIRMED"
    quote_v2 = conf_data["quotation"]
    assert quote_v2["quote_id"] != old_quote_id
    assert quote_v2["quantity"] == 500
    assert quote_v2["previous_quote_id"] == old_quote_id

    # Step 3: Ask assistant to compare the old and new quotation
    cmp_res = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Compare the old and new quotation."},
    )
    assert cmp_res.status_code == 200
    cmp_ans = cmp_res.json()["answer"]
    assert old_quote_id in cmp_ans
    assert quote_v2["quote_id"] in cmp_ans
    assert "500 units" in cmp_ans

    # Step 4: Verify quotation history endpoint preserves both versions
    q_hist = client.get(f"/api/d3/projects/{pid}/quotation/history").json()
    assert q_hist["comparison"]["has_comparison"] is True
    assert len(q_hist["quotation_history"]) >= 1

    # Step 5: REGRESSION CHECK — Verify original drawing measurements, features, and original file are untouched
    proj_after = client.get(f"/api/d3/projects/{pid}").json()
    assert proj_after["dimensions"] == dims_before
    assert proj_after["analysis"]["recognition"] == rec_before
    orig_file_bytes_after = client.get(f"/api/d3/projects/{pid}/file/original").content
    assert orig_file_bytes_after == orig_file_bytes_before


# ── 7. RAG & ENGINEERING KNOWLEDGE RETRIEVAL ─────────────────────────────────

def test_rag_reference_pack_and_knowledge_graph_integration(client):
    ref_docs = reference_documents()
    assert len(ref_docs) == 11
    hits = kb.search_reference_pack("CNC machining rate card setup cost per hour", k=3)
    assert len(hits) >= 1
    assert hits[0]["source_status"] == "PUBLISHED"
    assert hits[0]["verification_status"] == "VERIFIED"

    stats = client.get("/api/knowledge-graph/statistics")
    assert stats.status_code == 200
    assert stats.json()["entities"] > 0


# ── 8. LOCAL-FIRST STORAGE & OPTIONAL SUPABASE FALLBACK ──────────────────────

def test_local_persistence_across_restart_and_supabase_fallback(tmp_path, monkeypatch):
    db_file = tmp_path / "persist_test.sqlite3"
    monkeypatch.setattr(assistant_config, "DB_FILE", db_file)
    monkeypatch.setattr(assistant_config, "SUPABASE_URL", "")
    monkeypatch.setattr(assistant_config, "SUPABASE_KEY", "")

    # 1. Local SQLite persistence across Store re-instantiation (simulated restart)
    store1 = Store()
    created_folder = store1.insert("folders", {"name": "Persisted Local Job"})
    store1.insert("assistant_conversations", {
        "project_id": "proj_123",
        "session_id": "sess_123",
        "role": "user",
        "content": "What is the material?",
    })

    # Re-instantiate Store pointing at same SQLite file
    store2 = Store()
    folders = store2.select("folders", id=created_folder["id"])
    assert len(folders) == 1 and folders[0]["name"] == "Persisted Local Job"
    convs = store2.select("assistant_conversations", project_id="proj_123")
    assert len(convs) == 1 and convs[0]["content"] == "What is the material?"

    # 2. Optional Supabase configured with mock remote client -> syncs remotely AND locally
    remote_calls = []

    class FakeSupabaseTable:
        def __init__(self, name):
            self.name = name
            self._data = []

        def insert(self, row):
            remote_calls.append(("insert", self.name, row["id"]))
            self._data = [row]
            return self

        def select(self, cols="*"):
            remote_calls.append(("select", self.name))
            return self

        def eq(self, k, v):
            return self

        def execute(self):
            class Resp:
                data = self._data
            return Resp()

    class FakeSupabaseClient:
        def table(self, name):
            return FakeSupabaseTable(name)

    monkeypatch.setattr(assistant_config, "SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setattr(assistant_config, "SUPABASE_KEY", "test-service-key")
    store_sb = Store()
    store_sb.sb = FakeSupabaseClient()
    row = store_sb.insert("folders", {"name": "Synced Folder"})
    assert ("insert", "folders", row["id"]) in remote_calls

    # 3. If Supabase is configured but temporarily unavailable, fallback safely to local SQLite without losing data
    class BrokenSupabaseClient:
        def table(self, name):
            raise ConnectionError("Supabase temporarily unreachable")

    store_broken = Store()
    store_broken.sb = BrokenSupabaseClient()
    safe_row = store_broken.insert("folders", {"name": "Local Fallback Folder"})
    assert store_broken.sb_error is not None
    # Verify record was preserved in local SQLite
    store_broken.sb = None
    recovered = store_broken.select("folders", id=safe_row["id"])
    assert len(recovered) == 1 and recovered[0]["name"] == "Local Fallback Folder"


# ── 9. LABOUR COST, MACHINING RATE, CUSTOMER DETAILS & ENGINEERING PROTECTION ─

def test_labour_machining_customer_modifications_and_engineering_data_protection(client):
    with open(SAMPLES / "plate_100x60.dxf", "rb") as f:
        proj = client.post("/api/d3/upload", files={"file": ("plate_100x60.dxf", f)}).json()
    pid = proj["id"]

    # 1. Labour cost modification + text confirmation ("confirm")
    r1 = client.post(f"/api/d3/projects/{pid}/chat", json={"question": "Update the labour cost to ₹150."})
    assert r1.status_code == 200
    assert r1.json()["pending_modification"]["changes"]["labour_per_unit"] == 150.0
    c1 = client.post(f"/api/d3/projects/{pid}/chat", json={"question": "confirm"})
    assert c1.status_code == 200
    assert c1.json()["modification_applied"]["status"] == "CONFIRMED"
    assert c1.json()["quotation"]["breakdown"]["labour_per_unit"] == 150.0

    # 2. Machining rate modification + cancellation
    r2 = client.post(f"/api/d3/projects/{pid}/chat", json={"question": "Modify the machining rate to ₹1800 per hour."})
    assert r2.status_code == 200
    mod2_id = r2.json()["pending_modification"]["modification_id"]
    cancel_res = client.post(f"/api/d3/projects/{pid}/assistant/modifications/{mod2_id}/cancel")
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "CANCELLED"

    # 3. Customer details modification
    r3 = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Change the customer details in the quotation to Apex Aerospace Ltd"},
    )
    assert r3.status_code == 200
    mod3_id = r3.json()["pending_modification"]["modification_id"]
    c3 = client.post(f"/api/d3/projects/{pid}/assistant/modifications/{mod3_id}/confirm")
    assert c3.status_code == 200
    assert c3.json()["quotation"]["customer_name"] == "Apex Aerospace Ltd"

    # 4. Attempt to silently alter read-only engineering dimension via chat -> protected
    r4 = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Change the hole diameter to 25 mm"},
    )
    assert r4.status_code == 200
    assert "read-only engineering data" in r4.json()["answer"]


# ── 10. STANDALONE /api/analyze & /api/quotations ORCHESTRATOR ENDPOINTS ─────

def test_standalone_analyze_and_quotations_endpoints_on_main_app(client):
    resp = client.post("/api/analyze", json={
        "query": "Can this part be CNC machined and what is the cost for 10 pcs?",
        "folder_name": "Fixture Plate",
        "documents": [{
            "name": "plate.txt",
            "text": "Fixture plate, mild steel IS 2062. Block 100 x 50 x 20 mm. 4 holes dia 10 mm +/-0.05 mm.",
        }],
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "mild steel" in data["results"]["extract"]["output"]["material"].lower()
    assert data["results"]["cost"]["output"]["total_estimated_cost"] > 0
    assert data["results"]["feasible"]["output"]["rule_check"]["status"] == "feasible"

    q_resp = client.post("/api/quotations", json={
        "query": "generate quotation for 5 pcs",
        "folder_name": "Fixture Plate",
        "customer_name": "Partner Engineering",
        "documents": [{
            "name": "plate.txt",
            "text": "Fixture plate, mild steel IS 2062. Block 100 x 50 x 20 mm. 4 holes dia 10 mm +/-0.05 mm.",
        }],
    })
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["quotation_id"].startswith("Q-")
    dl = client.get(q_data["download_url"])
    assert dl.status_code == 200 and dl.content.startswith(b"%PDF")


# ── 11. FOLLOW-UP CONTEXT, AGENT TIMEOUT FALLBACK & SUPABASE REST CLIENT ─────

def test_followup_conversation_history_and_persistence(client):
    with open(SAMPLES / "plate_100x60.dxf", "rb") as f:
        proj = client.post("/api/d3/upload", files={"file": ("plate_100x60.dxf", f)}).json()
    pid = proj["id"]

    # Turn 1: ask about quotation
    r1 = client.post(f"/api/d3/projects/{pid}/chat", json={"question": "Show the quotation"})
    assert r1.status_code == 200
    assert "Quotation" in r1.json()["answer"]

    # Turn 2: short follow-up referencing quantity ("what about 250 pcs?")
    r2 = client.post(f"/api/d3/projects/{pid}/chat", json={"question": "what about 250 pcs?"})
    assert r2.status_code == 200
    assert "250" in r2.json()["answer"]

    # Verify conversation history persisted in assistant store
    hist = client.get(f"/api/d3/projects/{pid}/assistant/history").json()
    assert len(hist["conversations"]) >= 4


def test_agent_llm_timeout_graceful_deterministic_fallback(monkeypatch):
    monkeypatch.setattr(llm, "enabled", lambda: True)

    async def slow_llm(*args, **kwargs):
        raise asyncio.TimeoutError("simulated LLM timeout")

    monkeypatch.setattr(agents, "_llm", slow_llm)
    spec = agents.SPECS["process"]
    st = {
        "query": "Choose process",
        "documents": [{"name": "plate.txt", "text": "Mild steel block 100 x 50 x 20 mm. 4 holes."}],
        "drawing_context": {},
        "agent_results": {
            "extract": {"status": "completed", "output": {"dimensions": [{"name": "length", "value_mm": 100}]}},
            "features": {"status": "completed", "output": {"features": [{"type": "hole", "quantity": 4}]}},
            "feasible": {"status": "completed", "output": {}},
            "material": {"status": "completed", "output": {"recommended": [{"name": "mild steel"}]}},
        },
    }
    res = asyncio.run(agents.run_agent(spec, st))
    assert res.status == "completed"
    assert res.output.get("operations")
    assert any("timed out" in w.lower() for w in res.warnings)


def test_supabase_rest_client_when_configured(tmp_path, monkeypatch):
    import httpx
    monkeypatch.setattr(assistant_config, "DB_FILE", tmp_path / "sb_rest.sqlite3")
    monkeypatch.setattr(assistant_config, "SUPABASE_URL", "https://myproj.supabase.co")
    monkeypatch.setattr(assistant_config, "SUPABASE_KEY", "srv_test_key")

    captured = []

    class FakeResp:
        content = b'[{"id":"f1","name":"Supabase Remote Folder"}]'
        def raise_for_status(self): pass
        def json(self): return [{"id": "f1", "name": "Supabase Remote Folder"}]

    class FakeHttpxClient:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def post(self, url, headers=None, json=None):
            captured.append(("POST", url, headers.get("apikey"), json.get("name")))
            return FakeResp()
        def get(self, url, headers=None, params=None):
            captured.append(("GET", url, headers.get("apikey"), params))
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeHttpxClient)
    st = Store()
    assert st.sb is not None
    row = st.insert("folders", {"id": "f1", "name": "Supabase Remote Folder"})
    assert row["name"] == "Supabase Remote Folder"
    got = st.select("folders", id="f1")
    assert got[0]["name"] == "Supabase Remote Folder"
    assert captured[0][0] == "POST" and "myproj.supabase.co/rest/v1/folders" in captured[0][1]
    assert captured[1][0] == "GET" and captured[1][2] == "srv_test_key"


# ── 12. GENERAL CONVERSATION LLM (WITHOUT DRAWING) & TARGETED ACTIONS ────────

def test_general_conversation_without_drawing_and_selective_actions(client, monkeypatch):
    # A. Offline conversational chat works normally without uploading a drawing
    r_hi = client.post("/api/assistant/chat", json={"question": "Hello!", "session_id": "gen_test"})
    assert r_hi.status_code == 200
    d_hi = r_hi.json()
    assert d_hi["mode"] == "general"
    assert "Nanvi AI Assistant" in d_hi["answer"]
    assert d_hi["recommended_actions"] == []

    # General chat history persistence & deletion
    h_res = client.get("/api/assistant/history?session_id=gen_test")
    assert h_res.status_code == 200
    assert len(h_res.json()["conversations"]) == 2
    del_res = client.delete("/api/assistant/history")
    assert del_res.status_code == 200 and del_res.json()["ok"] is True

    # B. General conversational LLM invokes complete_chat cleanly when LLM is enabled
    llm_calls = []

    async def fake_complete_chat(system, history, user_message, temperature=0.35, tier="chat"):
        llm_calls.append({"system": system, "user": user_message, "history_len": len(history)})
        return ("In CNC milling, a standard 3-axis vertical machining center typically holds ±0.025 mm to ±0.05 mm effortlessly.", "mock-chat-llm")

    monkeypatch.setattr(llm, "enabled", lambda: True)
    monkeypatch.setattr(llm, "complete_chat", fake_complete_chat)

    r_llm = client.post(
        "/api/assistant/chat",
        json={"question": "Explain CNC 3-axis milling accuracy cleanly.", "session_id": "gen_llm"},
    )
    assert r_llm.status_code == 200
    assert len(llm_calls) == 1
    assert "3-axis vertical machining center" in r_llm.json()["answer"]
    assert r_llm.json()["recommended_actions"] == []

    # C. Selective download actions: general/material/hole queries NEVER return quotation/report buttons;
    #    quotation or inspection report queries return ONLY their requested download actions.
    with open(SAMPLES / "plate_100x60.dxf", "rb") as f:
        proj = client.post("/api/d3/upload", files={"file": ("plate_100x60.dxf", f)}).json()
    pid = proj["id"]

    r_conv_proj = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Hey Nanvi, thanks for the help!"},
    )
    assert r_conv_proj.status_code == 200
    assert r_conv_proj.json()["recommended_actions"] == []

    r_hole = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "What is the diameter of this hole?"},
    )
    assert r_hole.status_code == 200
    assert r_hole.json()["recommended_actions"] == []

    r_quote = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Show the quotation."},
    )
    assert r_quote.status_code == 200
    assert r_quote.json()["recommended_actions"] == ["quotation_pdf"]

    r_insp = client.post(
        f"/api/d3/projects/{pid}/chat",
        json={"question": "Show me the inspection report."},
    )
    assert r_insp.status_code == 200
    assert set(r_insp.json()["recommended_actions"]) == {"inspection_report_pdf", "complete_report_png"}



