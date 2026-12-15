# Nanvi Manufacturing AI — Multi-Agent Orchestrator Integration Guide

## 1. Integration Architecture Overview

The **13-Agent LangGraph Multi-Agent Intelligence System** (`nanvi_llm_orct`) has been integrated directly into the main **Nanvi Manufacturing AI (`nanvi_drawing_to_3d`)** FastAPI application as **Nanvi AI Assistant** (Step 9), replacing the static offline AI Copilot while preserving every existing drawing-analysis, YOLO/OpenCV detection, OCR measurement extraction, 3D CAD generation, GD&T, and quotation workflow.

### Architectural Flow

1. **Primary Application (Source of Truth — `nanvi_drawing_to_3d`)**
   - Handles drawing ingestion (`PDF`, `PNG`, `JPG`, `WEBP`, `BMP`, `TIFF`, `DXF`, `DWG`), image preprocessing, OCR measurement extraction, feature recognition, CadQuery 3D solid modeling, GD&T analysis, and commercial costing.
   - Persists project data in `data/nanvi.db` and files under `data/uploads/{project_id}` and `data/outputs/{project_id}`.
   - **Strictly preserved:** No YOLO weights, detection classes, preprocessing, measurement extraction, GD&T formulas, or 3D CAD generation pipelines were altered.

2. **Project-Context Adapter (`app/assistant/project_adapter.py`)**
   - Reads the active `DrawingProject` from SQLAlchemy (`DrawingProject`, `ExtractedDimension`, `GeneratedModel`, `ReconstructionHistory`, `analysis_json`) and builds an authoritative `project_snapshot`.
   - Converts the snapshot into structured LangGraph `documents` and `drawing_context` (`build_orchestrator_documents_and_context`) without requiring users to re-upload drawings or inspection reports.
   - Enforces read-only protection on extracted engineering data (measurements, holes, 3D geometry) while separating editable commercial quotation fields.

3. **13-Agent LangGraph Master Orchestrator (`app/assistant/orchestrator.py` & `app/assistant/agents.py`)**
   - Plans and executes the 13 specialist agents in dependency-ordered waves with parallel execution inside each wave (`asyncio.gather`):
     1. `extract` — Read drawing (dimensions, tolerances, material, annotations)
     2. `features` — Find features (holes, bores, slots, threads, chamfers)
     3. `feasible` — Can it be made? (CNC machine capability & tolerance checks)
     4. `process` — Choose process (manufacturing routing & operation sequence)
     5. `material` — Material advice (alloy grade, properties, stock mass)
     6. `bom` — Parts list (BOM / assembly components, gated when applicable)
     7. `cost` — Estimate cost (raw stock, machining, setup, finishing, overhead)
     8. `buy` — Find suppliers (approved suppliers & lead times)
     9. `quality` — Inspection plan (metrology instruments, GD&T, CMM checklist)
     10. `risk` — Check risks (fit, tolerance, setup & quality risks)
     11. `readiness` — Quotation readiness (graph-backed specification recommendations)
     12. `quote` — Write quotation (commercial quotation synthesis & approval status)
     13. `copilot` — Nanvi AI Assistant response synthesis (final structured response)
   - Emits real-time execution events (`plan`, `agent_start`, `agent_done`, `final`, `error`) over Server-Sent Events (SSE).
   - Includes a 25-second per-agent LLM timeout guard and automatic deterministic CAD fallback when LLM calls fail or `GROQ_API_KEY` is unset.

4. **RAG & Engineering Knowledge Graph (`app/assistant/knowledge.py`, `reference.py`, `knowledge_graph.py`)**
   - Connects all 11 engineering PDF reference documents in `data/engineering_drawing_intelligence_reference_pack/` alongside the Knowledge Graph (`MATERIAL`, `MACHINE`, `MANUFACTURING_PROCESS`, `SUPPLIER`, `COST_RECORD`).
   - Preserves `source_status` (`PUBLISHED`, `USER`, `LLM`, `MOCK`) and `verification_status` (`VERIFIED`, `EXTRACTED`, `INFERRED`, `PENDING_APPROVAL`, `REJECTED`).
   - Always prioritizes active drawing data over generic reference records.

5. **Validated Commercial Modification Workflow (`app/assistant/modifications.py`)**
   - Detects commercial modification requests (material price/kg, raw material cost, batch quantity, labour cost, machining rate/cost, setup cost, overhead cost, customer details, material grade override).
   - Validates inputs, displays current vs proposed values and recalculated unit/batch totals, and creates a `PENDING` modification record requiring explicit user confirmation (`Confirm` button or `"confirm"` reply).
   - On confirmation: preserves the previous quotation in `quotation_versions` & `quotation_history`, updates `commercial_overrides` and `intelligence.quotation`, generates a new quotation PDF, and enables side-by-side comparison (`"Compare the old and new quotation"`).
   - Rejects silent chat edits to read-only engineering dimensions or 3D geometry.

6. **Frontend — Nanvi AI Assistant (`app/static/index.html`, `app/static/app.js`, `app/static/app.css`)**
   - Replaced all user-facing references to `AI Copilot` / `CAD Copilot` with `Nanvi AI Assistant`.
   - Removed the extra top context strip so the chat window fills maximum vertical space, keeping a compact active-project/general-chat status badge inline inside `.chat-header`.
   - Added a **`− Minimize` / `▴ Restore Pipeline`** toggle button alongside `⤢ Expand` on the **Live 13-Agent LangGraph Pipeline** card (`#agentPipelineCard`) so users can switch to a spacious full-width chat layout anytime, plus a collapsible **Quick Prompts** bar (`#chatSuggestionsSection`) that defaults to **minimized**.
   - Enhanced chat UX with rich Markdown rendering (headings, bullet/numbered lists, fenced code blocks), animated thinking/agent-status indicators, **normal conversational LLM mode** (`llm.complete_chat`, working both with and without an uploaded drawing), and **selective download buttons** (`recommended_actions`) shown inside chat responses only when inspection reports, quotations, or 3D models are requested or modified.
   - Persists and restores conversation history (`assistant_conversations`) and pending modification confirmation cards per project and for general sessions (`__general__`).

---

## 2. Environment Configuration Guide

Configuration files:
- `nanvi_drawing_to_3d/.env.example`
- `.env.example` (workspace root)

Copy `.env.example` to `.env` inside `nanvi_drawing_to_3d/.env`:

```dotenv
# Groq LLM (Optional — leave empty for deterministic CAD & reference-pack mode)
GROQ_API_KEY=
MODEL_FAST=openai/gpt-oss-20b
MODEL_STRONG=openai/gpt-oss-120b
MODEL_CHAT=openai/gpt-oss-120b
MODEL_VISION=meta-llama/llama-4-scout-17b-16e-instruct
MODEL_FALLBACK=openai/gpt-oss-20b

# Optional Supabase Persistence (Leave empty for default local-first SQLite mode)
SUPABASE_URL=
SUPABASE_KEY=
SUPABASE_SERVICE_KEY=
```

> **Security Note:** Never commit `.env` files containing live API keys or service-role secrets. Uploaded drawings and PDFs are processed strictly as untrusted data, and all database operations use parameterized queries with table/column allowlist validation (`app/assistant/store.py`).

---

## 3. Local Execution Instructions (No Supabase Required)

By default, the application operates 100% locally with zero external cloud dependencies:
- Main Drawing & 3D database: `nanvi_drawing_to_3d/data/nanvi.db`
- Orchestrator, Knowledge Graph, Conversations, Modifications & Quotation Versions: `nanvi_drawing_to_3d/data/store.sqlite3`
- Generated files & PDFs: `nanvi_drawing_to_3d/data/outputs/{project_id}/`

### Start the Application (Windows PowerShell)

From the workspace root:
```powershell
.\run.ps1
```
Or directly from `nanvi_drawing_to_3d`:
```powershell
Set-Location nanvi_drawing_to_3d
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Then open `http://127.0.0.1:8000` in your browser.

---

## 4. Optional Supabase Setup Guide

To enable remote Supabase persistence alongside local-first SQLite protection:
1. Open your Supabase project's **SQL Editor**.
2. Execute the complete schema migration in `nanvi_drawing_to_3d/database/schema.sql`. This creates:
   - `folders`, `documents`, `analysis_runs`, `agent_executions`, `human_approvals`
   - `engineering_entities`, `engineering_relationships`, `engineering_evidence`, `engineering_entity_versions`, `specification_selections`
   - `assistant_conversations`, `project_modifications`, `quotation_versions`
3. Set `SUPABASE_URL` and `SUPABASE_KEY` (or `SUPABASE_SERVICE_KEY`) in `nanvi_drawing_to_3d/.env`.
4. Restart the server. Verify `"database": "supabase"` at `GET /api/assistant/health`.
5. **Resilience Guarantee:** `Store` (`app/assistant/store.py`) always writes to local SQLite first and syncs to Supabase via `supabase-py` or its built-in PostgREST `httpx` client. If Supabase becomes temporarily unreachable, errors are logged safely without losing local records.

---

## 5. API Documentation

### Nanvi AI Assistant & Project Integration Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Main application + assistant health check |
| `GET` | `/api/assistant/health` | Assistant engine status (`LangGraph`, AI mode, `sqlite`/`supabase`) |
| `GET` | `/api/assistant/agents` | Lists all 13 specialist agents and roles |
| `POST` | `/api/assistant/stream` | General conversational LLM SSE stream (works without an uploaded drawing) |
| `POST` | `/api/assistant/chat` | Synchronous general conversational LLM endpoint |
| `GET` / `DELETE` | `/api/assistant/history` | Retrieves or clears persisted general conversation turns |
| `GET` | `/api/d3/projects/{pid}/assistant/context` | Returns active project snapshot, persisted conversations, pending modifications, and agent catalog |
| `POST` | `/api/d3/projects/{pid}/assistant/stream` | SSE endpoint streaming real-time `plan`, `agent_start`, `agent_done`, and `final` events |
| `POST` | `/api/d3/projects/{pid}/assistant/chat` | Synchronous JSON chat endpoint executing the 13-agent orchestrator |
| `POST` | `/api/d3/projects/{pid}/chat` | Unified Step 9 chat endpoint wired to the 13-agent LangGraph assistant |
| `POST` | `/api/d3/projects/{pid}/assistant/modifications/{mod_id}/confirm` | Confirms a pending commercial modification, preserves quotation version history, and regenerates quotation & PDF |
| `POST` | `/api/d3/projects/{pid}/assistant/modifications/{mod_id}/cancel` | Cancels a pending modification without changing project data |
| `GET` | `/api/d3/projects/{pid}/assistant/history` | Retrieves persisted assistant conversation turns and modification audit trail |
| `DELETE` | `/api/d3/projects/{pid}/assistant/history` | Clears assistant conversation history for the project |
| `GET` | `/api/d3/projects/{pid}/inspection-report/pdf` | Generates and serves the project's A4 Inspection Report PDF |
| `GET` | `/api/d3/projects/{pid}/quotation/history` | Returns current quotation, historical quotation versions, and old-vs-new delta comparison |

### Orchestrator, Quotation & Knowledge Graph Endpoints (Preserved from Project B)
- `POST /api/analyze/stream` & `POST /api/analyze` — Standalone/folder multi-agent orchestration (also supports `project_id` / `folder_id` linking to active `DrawingProject`)
- `POST /api/quotations` & `GET /api/quotations/{quotation_id}.pdf`
- `GET|POST /api/folders`, `GET|POST /api/folders/{fid}/documents`, `DELETE /api/documents/{did}`
- `GET|POST /api/approvals`, `GET /api/runs`, `GET /api/runs/{run_id}`
- `GET /api/knowledge-graph/statistics`, `/entities`, `/relationships`, `/search`, `/traverse`, `/evidence`, `/ingest`
- `POST /api/specification/recommendations`, `POST /api/specification/selections`

---

## 6. Modified & Newly Created Files

### Newly Created Files
- `nanvi_drawing_to_3d/app/assistant/__init__.py`
- `nanvi_drawing_to_3d/app/assistant/config.py`
- `nanvi_drawing_to_3d/app/assistant/schemas.py`
- `nanvi_drawing_to_3d/app/assistant/store.py`
- `nanvi_drawing_to_3d/app/assistant/llm.py`
- `nanvi_drawing_to_3d/app/assistant/cad_knowledge.py`
- `nanvi_drawing_to_3d/app/assistant/engineering.py`
- `nanvi_drawing_to_3d/app/assistant/reference.py`
- `nanvi_drawing_to_3d/app/assistant/knowledge.py`
- `nanvi_drawing_to_3d/app/assistant/knowledge_graph.py`
- `nanvi_drawing_to_3d/app/assistant/recommendations.py`
- `nanvi_drawing_to_3d/app/assistant/document_pipeline.py`
- `nanvi_drawing_to_3d/app/assistant/document_text.py`
- `nanvi_drawing_to_3d/app/assistant/drawing_context.py`
- `nanvi_drawing_to_3d/app/assistant/quotation_pdf.py`
- `nanvi_drawing_to_3d/app/assistant/agents.py`
- `nanvi_drawing_to_3d/app/assistant/orchestrator.py`
- `nanvi_drawing_to_3d/app/assistant/project_adapter.py`
- `nanvi_drawing_to_3d/app/assistant/modifications.py`
- `nanvi_drawing_to_3d/app/assistant/service.py`
- `nanvi_drawing_to_3d/app/assistant/routes.py`
- `nanvi_drawing_to_3d/data/engineering_drawing_intelligence_reference_pack/*` (11 engineering reference PDFs + README)
- `nanvi_drawing_to_3d/database/schema.sql`
- `nanvi_drawing_to_3d/.env.example` and `.env.example`
- `nanvi_drawing_to_3d/tests/test_assistant_integration.py`
- `nanvi_drawing_to_3d/INTEGRATION_ARCHITECTURE.md` (this document)

### Modified Files
- `nanvi_drawing_to_3d/app/main.py` — Mounted `assistant_router` and enriched `/api/health`
- `nanvi_drawing_to_3d/app/modules/drawing_to_3d/routes.py` — Preserved quotation version history on manual updates and wired `POST /api/d3/projects/{pid}/chat` to the 13-agent Nanvi AI Assistant
- `nanvi_drawing_to_3d/app/modules/drawing_to_3d/services.py` — Updated Step 9 label in offline help string (`AI Copilot` → `Nanvi AI Assistant`)
- `nanvi_drawing_to_3d/app/static/index.html` — Replaced Step 9 AI Copilot UI with Nanvi AI Assistant + Live 13-Agent LangGraph Pipeline
- `nanvi_drawing_to_3d/app/static/app.js` — Connected SSE live agent animation, project context banner, report actions, modification confirmation cards, and persistent conversation restore
- `nanvi_drawing_to_3d/app/static/app.css` — Added styles for the assistant workspace, SVG orchestration graph, 13 agent cards, modification confirmation card, and modal inspector
- `nanvi_drawing_to_3d/requirements.txt` — Added `pydantic>=2.0`, `python-dotenv`, `pypdf`, `reportlab`, `groq`, `langgraph`, `supabase`

---

## 7. Testing Report

### A. Integration & Intelligence Test Suites (Post-Integration)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_assistant_integration.py tests\test_intelligence.py -v
```
- **`tests/test_assistant_integration.py`: 13 passed**
  - UI branding verification (`AI Copilot` / `Nanvi CAD Copilot` replaced with `Nanvi AI Assistant` & `Live 13-Agent LangGraph Pipeline`)
  - All 13 specialist agents registered, planned in multi-wave parallel graph (`extract`, `features`, `feasible`, `process`, `material`, `bom`, `cost`, `buy`, `quality`, `risk`, `readiness`, `quote`, `copilot`)
  - Automatic project-context adapter retrieving active drawing, extracted dimensions, holes, 3D model status, inspection report, and quotation
  - Real measurement & hole diameter retrieval, unavailable thread reporting, inspection report PDF generation, and quotation PDF download
  - Live SSE event streaming (`plan` → `agent_start` → `agent_done` → `final`)
  - Commercial modifications (material price/kg, batch quantity, labour cost, machining rate, customer details), pending confirmation gate, cancellation, quotation version history, and old-vs-new comparison
  - Read-only engineering data protection (original drawing bytes, extracted dimensions, and recognition outputs remain unchanged)
  - RAG reference pack (11 PDFs) and Knowledge Graph verification
  - Local SQLite persistence across simulated restarts + Supabase REST client and offline fallback protection
  - Follow-up conversation context resolution and 25s agent LLM timeout fallback
  - Standalone `/api/analyze` and `/api/quotations` orchestration endpoints mounted on main app
- **`tests/test_intelligence.py`: 10 passed** (GD&T categories, feature control frames, MMC/LMC/RFS bonus tolerance, 6-DOF datums, projection angle detection, CAD knowledge, 8-agent intelligence graph, quotation PDF)
- **Total Integration + Intelligence: 23 / 23 passed**

### B. Main Drawing-to-3D Test Suite
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```
- **72 passed, 3 failed** out of 75 total tests (`test_assistant_integration.py`: 13/13 passed; `test_intelligence.py`: 10/10 passed; `test_drawing_to_3d.py`: 49/52 passed).
- **Pre-existing failures in `test_drawing_to_3d.py` (3 tests, unrelated to integration — drawing/OCR modules were kept untouched per strict preservation rules):**
  1. `test_hex_nut_pdf_is_read_and_built`: pre-existing uncommitted update in `app/modules/drawing_to_3d/autobuild.py` sets `bore_diameter = 45.0` while the legacy test asserts `43.376`.
  2. `test_works_without_tesseract_using_rapidocr`: pre-existing uncommitted update in `app/modules/drawing_to_3d/ocr.py` omits the legacy `"note"` dict key expected by the test.
  3. `test_user_roi_select_region`: legacy test sends `"drawing_zones"`/`"notes_zones"` while `RegionSelectBody` in `routes.py` uses `"drawing_regions"`/`"notes_regions"`.

### C. Project B (`nanvi_llm_orct`) Test Suite
- **`nanvi_llm_orct (2)/nanvi_llm_orct/backend/tests/test_flow.py`: 38 / 38 passed** (in local SQLite + deterministic mode).

### D. Live Server & Frontend Verification
- Verified `node --check app/static/app.js` exited with code `0`.
- Booted `uvicorn app.main:app` and verified live HTTP responses (`200 OK`) for `/api/health`, `/api/assistant/health`, `/api/assistant/agents` (13 agents), `/api/knowledge-graph/statistics` (23 verified entities, 10 relationships), `/`, `/static/app.js`, and `/static/app.css`.

