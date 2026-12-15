"""FastAPI routes for Nanvi AI Assistant (13-Agent LangGraph Orchestrator, Project Context,
Live SSE Agent Events, Safe Commercial Modifications, RAG Knowledge Graph, and Report Retrieval).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import DrawingProject, get_db, record_activity
from app.modules.drawing_to_3d import services as d3_services
from app.modules.drawing_to_3d.routes import optional_authenticated_session, require_step_access
from . import agents, config, llm
from .document_text import materialize
from .drawing_context import build_context
from .knowledge_graph import KnowledgeGraph
from .modifications import (
    cancel_modification,
    compare_quotations,
    confirm_modification,
    get_pending_modifications,
)
from .orchestrator import GRAPH
from .project_adapter import build_project_snapshot
from .quotation_pdf import generate_quotation_pdf
from .recommendations import RecommendationEngine
from .schemas import AnalyzeRequest, AssistantChatRequest, ModificationConfirmBody, QuotationRequest
from .service import AGENT_CATALOG, generate_inspection_report_pdf, stream_general_assistant, stream_project_assistant
from .store import Store

router = APIRouter(tags=["nanvi-ai-assistant"])
store = Store()
graph = KnowledgeGraph(store)
recommendations = RecommendationEngine(graph)
logger = logging.getLogger("nanvi.assistant.routes")


def _get_project(db: Session, pid: str, sess: dict | None = None) -> DrawingProject:
    if not pid or not re.fullmatch(r"[A-Za-z0-9_\-]+", pid):
        raise HTTPException(400, "Invalid project ID")
    p = db.get(DrawingProject, pid)
    if not p:
        raise HTTPException(404, "Drawing project not found")
    owner = (getattr(p, "owner_user_id", "") or "").strip()
    if sess:
        if owner != sess.get("user_id"):
            raise HTTPException(403, "Access denied: this drawing belongs to another user workspace.")
    else:
        if owner:
            raise HTTPException(403, "Authentication required to access this user workspace.")
    return p


def _log_drawing_context(context: dict):
    logger.info(
        "drawing_context active_document_ids=%s extracted_records=%d dimensions=%d "
        "overall_dimensions=%d material=%s reference_weight=%d tolerances=%d",
        context.get("document_ids", []),
        len(context.get("extraction_records", [])),
        len(context.get("dimensions", [])),
        len(context.get("overall_dimensions", [])),
        [item.get("original_text") for item in context.get("material", [])],
        len(context.get("reference_weight", [])),
        len(context.get("tolerances", [])),
    )


def _load_selections(req: AnalyzeRequest) -> list[dict]:
    if req.session_id:
        return store.select("specification_selections", session_id=req.session_id)
    if req.folder_id:
        return store.select("specification_selections", folder_id=req.folder_id)
    return []


# ── 1. ASSISTANT HEALTH & 13-AGENT CATALOG ───────────────────────────────────

@router.get("/api/assistant/health")
def assistant_health():
    prov = llm.active_provider()
    mode_lbl = (
        "AI-Assisted (Gemini 3.5 Flash-Lite)"
        if prov == "gemini"
        else ("AI-Assisted (Groq LLM)" if prov == "groq" else "Deterministic CAD & Rule Engine")
    )
    return {
        "ok": True,
        "status": "ok",
        "assistant_name": "Nanvi AI Assistant",
        "agents_count": len(AGENT_CATALOG),
        "orchestrator": "LangGraph",
        "ai": prov,
        "mode_label": mode_lbl,
        "database": "supabase" if store.sb else "sqlite",
        "local_sqlite_ready": True,
    }


@router.get("/api/assistant/agents")
def list_specialist_agents():
    return {"agents": AGENT_CATALOG, "total": len(AGENT_CATALOG)}


@router.post("/api/assistant/stream")
async def general_assistant_stream(
    body: AssistantChatRequest,
    sess: dict | None = Depends(optional_authenticated_session),
):
    require_step_access(sess, "assistant")
    owner_uid = (sess.get("user_id") or "") if sess else ""
    q = body.effective_query()

    async def sse():
        async for ev in stream_general_assistant(
            query=q,
            store=store,
            graph=graph,
            session_id=body.session_id or "general",
            owner_user_id=owner_uid,
        ):
            yield f"data: {json.dumps(ev, default=str)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/api/assistant/chat")
async def general_assistant_chat(
    body: AssistantChatRequest,
    sess: dict | None = Depends(optional_authenticated_session),
):
    require_step_access(sess, "assistant")
    owner_uid = (sess.get("user_id") or "") if sess else ""
    q = body.effective_query()
    final_ev: dict | None = None
    async for ev in stream_general_assistant(
        query=q,
        store=store,
        graph=graph,
        session_id=body.session_id or "general",
        owner_user_id=owner_uid,
    ):
        if ev.get("type") == "final":
            final_ev = ev
        elif ev.get("type") == "error":
            raise HTTPException(400, ev.get("message", "Assistant chat failed"))
    if not final_ev:
        raise HTTPException(500, "No response produced by Nanvi AI Assistant")
    record_activity(
        sess=sess,
        category="AI Assistant",
        action="ASSISTANT_CHAT",
        file_name="general_chat",
        status="success",
        summary=f"AI Copilot query: {q[:90]}",
        details={"query": q, "mode": final_ev.get("mode", "general"), "answer_preview": (final_ev.get("answer") or "")[:400]},
    )
    return {
        "question": q,
        "query": q,
        "mode": final_ev.get("mode", "general"),
        "answer": final_ev.get("answer", ""),
        "results": final_ev.get("results", {}),
        "recommended_actions": final_ev.get("recommended_actions", []),
        "rag_references": final_ev.get("rag_references", []),
    }


@router.get("/api/assistant/history")
def get_general_chat_history(
    session_id: str = "",
    sess: dict | None = Depends(optional_authenticated_session),
):
    require_step_access(sess, "assistant")
    owner_uid = (sess.get("user_id") or "") if sess else ""
    rows = store.select("assistant_conversations", project_id="__general__", owner_user_id=owner_uid)
    if session_id:
        rows = [r for r in rows if r.get("session_id") in (session_id, "general", "")]
    conversations = sorted(rows, key=lambda r: r.get("created_at", ""))
    return {"project_id": "__general__", "conversations": conversations[-50:]}


@router.delete("/api/assistant/history")
def clear_general_chat_history(sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, "assistant")
    owner_uid = (sess.get("user_id") or "") if sess else ""
    store.delete("assistant_conversations", project_id="__general__", owner_user_id=owner_uid)
    return {"ok": True, "project_id": "__general__"}


# ── 2. ACTIVE PROJECT CONTEXT, STREAMING CHAT, MODIFICATIONS & REPORTS ───────

@router.get("/api/d3/projects/{pid}/assistant/context")
def get_project_assistant_context(
    pid: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    p = _get_project(db, pid, sess)
    snapshot = build_project_snapshot(db, p, store=store)
    pending = get_pending_modifications(store, p.id)
    conversations = sorted(
        store.select("assistant_conversations", project_id=p.id),
        key=lambda r: r.get("created_at", ""),
    )
    return {
        "project_id": p.id,
        "drawing_name": p.drawing_name,
        "snapshot": snapshot,
        "pending_modifications": pending,
        "conversations": conversations[-50:],
        "agents": AGENT_CATALOG,
    }


@router.post("/api/d3/projects/{pid}/assistant/stream")
async def project_assistant_stream(
    pid: str,
    body: AssistantChatRequest,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    p = _get_project(db, pid, sess)
    q = body.effective_query()

    async def sse():
        async for ev in stream_project_assistant(
            db=db,
            p=p,
            query=q,
            store=store,
            graph=graph,
            session_id=body.session_id or f"proj_{p.id}",
            confirm_mod_id=body.confirm_modification_id,
            cancel_mod_id=body.cancel_modification_id,
        ):
            yield f"data: {json.dumps(ev, default=str)}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/api/d3/projects/{pid}/assistant/chat")
async def project_assistant_chat(
    pid: str,
    body: AssistantChatRequest,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    p = _get_project(db, pid, sess)
    q = body.effective_query()
    events_log: list[dict] = []
    plan_info: dict = {}
    final_ev: dict | None = None

    async for ev in stream_project_assistant(
        db=db,
        p=p,
        query=q,
        store=store,
        graph=graph,
        session_id=body.session_id or f"proj_{p.id}",
        confirm_mod_id=body.confirm_modification_id,
        cancel_mod_id=body.cancel_modification_id,
    ):
        if ev.get("type") == "plan":
            plan_info = ev
        elif ev.get("type") in ("agent_start", "agent_done"):
            events_log.append(ev)
        elif ev.get("type") == "final":
            final_ev = ev
        elif ev.get("type") == "error":
            raise HTTPException(400, ev.get("message", "Assistant execution failed"))

    if not final_ev:
        raise HTTPException(500, "No response produced by Nanvi AI Assistant")

    record_activity(
        db=db,
        sess=sess,
        category="AI Assistant",
        action="ASSISTANT_PROJECT_CHAT",
        project_id=p.id,
        file_name=p.drawing_name,
        status="success",
        summary=f"AI Copilot on '{p.drawing_name}': {q[:80]}",
        details={"query": q, "run_id": final_ev.get("run_id"), "answer_preview": (final_ev.get("answer") or "")[:400]},
    )

    return {
        "question": q,
        "query": q,
        "answer": final_ev.get("answer", ""),
        "run_id": final_ev.get("run_id"),
        "plan": plan_info,
        "agent_events": events_log,
        "results": final_ev.get("results", {}),
        "presentation": final_ev.get("presentation", {}),
        "quotation": final_ev.get("quotation"),
        "pending_modification": final_ev.get("pending_modification"),
        "modification_applied": final_ev.get("modification_applied"),
        "modification_cancelled": final_ev.get("modification_cancelled"),
        "recommended_actions": final_ev.get("recommended_actions", []),
        "project_context": final_ev.get("project_context", {}),
        "reports": final_ev.get("reports", {}),
        "rag_references": final_ev.get("rag_references", []),
    }


@router.post("/api/d3/projects/{pid}/assistant/modifications/{mod_id}/confirm")
def confirm_project_modification(
    pid: str,
    mod_id: str,
    body: ModificationConfirmBody | None = None,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    p = _get_project(db, pid, sess)
    try:
        who = (body.confirmed_by if body else None) or (sess.get("username") if sess else "engineer") or "engineer"
        res = confirm_modification(db, p, store, mod_id, confirmed_by=who)
        store.insert("assistant_conversations", {
            "project_id": p.id,
            "session_id": f"proj_{p.id}",
            "role": "assistant",
            "content": res["message"],
            "run_id": "",
            "owner_user_id": (sess.get("user_id") or "") if sess else "",
            "metadata": {"modification_applied": res},
        })
        return res
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/d3/projects/{pid}/assistant/modifications/{mod_id}/cancel")
def cancel_project_modification(
    pid: str,
    mod_id: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    p = _get_project(db, pid, sess)
    try:
        res = cancel_modification(store, p.id, mod_id)
        store.insert("assistant_conversations", {
            "project_id": p.id,
            "session_id": f"proj_{p.id}",
            "role": "assistant",
            "content": res["message"],
            "run_id": "",
            "owner_user_id": (sess.get("user_id") or "") if sess else "",
            "metadata": {"modification_cancelled": res},
        })
        return res
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/api/d3/projects/{pid}/assistant/history")
def get_project_chat_history(
    pid: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    p = _get_project(db, pid, sess)
    conversations = sorted(
        store.select("assistant_conversations", project_id=p.id),
        key=lambda r: r.get("created_at", ""),
    )
    modifications = sorted(
        store.select("project_modifications", project_id=p.id),
        key=lambda r: r.get("created_at", ""),
        reverse=True,
    )
    return {
        "project_id": p.id,
        "conversations": conversations,
        "modifications": modifications,
    }


@router.delete("/api/d3/projects/{pid}/assistant/history")
def clear_project_chat_history(
    pid: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    p = _get_project(db, pid, sess)
    store.delete("assistant_conversations", project_id=p.id)
    return {"ok": True, "project_id": p.id}


@router.get("/api/d3/projects/{pid}/inspection-report/pdf")
def download_inspection_report_pdf(
    pid: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, 4)
    p = _get_project(db, pid, sess)
    snapshot = build_project_snapshot(db, p, store=store)
    pdf_path = d3_services.OUTPUTS / p.id / f"inspection_report_{p.id}.pdf"
    generate_inspection_report_pdf(snapshot, pdf_path)
    if not pdf_path.exists():
        raise HTTPException(500, "Could not generate inspection report PDF")
    clean_name = re.sub(r"[^A-Za-z0-9._\-]+", "_", p.drawing_name or "Drawing")
    return FileResponse(
        pdf_path,
        filename=f"Inspection_Report_{clean_name}_{p.id}.pdf",
        media_type="application/pdf",
    )


@router.get("/api/d3/projects/{pid}/quotation/history")
def get_project_quotation_history(
    pid: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, 7)
    p = _get_project(db, pid, sess)
    snapshot = build_project_snapshot(db, p, store=store)
    comparison = compare_quotations(snapshot)
    return {
        "project_id": p.id,
        "current_quotation": snapshot.get("quotation"),
        "quotation_history": snapshot.get("quotation_history", []),
        "comparison": comparison,
    }


# ── 3. STANDALONE ORCHESTRATOR, QUOTATION & KNOWLEDGE GRAPH ENDPOINTS ────────

async def events(req: AnalyzeRequest, db: Session | None = None, sess: dict | None = None):
    q: asyncio.Queue = asyncio.Queue()
    project_id = req.project_id or req.folder_id
    if not req.documents and project_id and db is not None:
        proj = _get_project(db, project_id, sess)
        if proj is not None:
            async for ev in stream_project_assistant(
                db=db,
                p=proj,
                query=req.query,
                store=store,
                graph=graph,
                session_id=req.session_id or f"proj_{proj.id}",
            ):
                yield ev
            return

    try:
        docs = [materialize(d.model_dump()) for d in req.documents] or store.folder_documents(req.folder_id)
    except ValueError as exc:
        yield {"type": "error", "message": str(exc)}
        return

    async def work():
        try:
            if not docs:
                await q.put({"type": "error", "message": "This folder has no documents. Add a datasheet or select an active drawing project first."})
                return
            drawing_context = build_context(docs, req.folder_name)
            _log_drawing_context(drawing_context)
            s = await GRAPH.ainvoke(
                {
                    "query": req.query,
                    "folder_id": req.folder_id,
                    "folder_name": req.folder_name,
                    "session_id": req.session_id,
                    "documents": docs,
                    "graph_context": graph.retrieve_context(req.query),
                    "drawing_context": drawing_context,
                    "specification_selections": _load_selections(req),
                },
                config={"configurable": {"emit": q.put}},
            )
            quotation = None
            if re.search(r"\b(quot\w*|quat\w*|pricing|price|cost report|manufacturing cost)\b", req.query, re.I):
                quotation = generate_quotation_pdf(
                    s.get("drawing_context", {}),
                    s.get("agent_results", {}),
                    folder_name=req.folder_name,
                    quantity=agents.parse_qty_optional(req.query),
                    include_report=bool(re.search(r"\breport\b", req.query, re.I)),
                    report_answer=s.get("answer", ""),
                )
            run_id = None
            try:
                run_id = store.log_run(req, s["agent_results"], s["answer"], "completed")
            except Exception as e:
                logger.warning("store log_run error: %s", e)
            final = {"type": "final", "run_id": run_id, "answer": s["answer"], "results": s["agent_results"]}
            if quotation:
                final["quotation"] = quotation
            await q.put(final)
        except Exception as e:
            await q.put({"type": "error", "message": str(e)})
        finally:
            await q.put(None)

    task = asyncio.create_task(work())
    while (item := await q.get()) is not None:
        yield item
    await task


@router.post("/api/analyze/stream")
async def analyze_stream(
    req: AnalyzeRequest,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    async def sse():
        async for e in events(req, db=db, sess=sess):
            yield f"data: {json.dumps(e, default=str)}\n\n"
    return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@router.post("/api/analyze")
async def analyze(
    req: AnalyzeRequest,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, "assistant")
    last = None
    async for e in events(req, db=db, sess=sess):
        if e["type"] in ("final", "error"):
            last = e
    if last and last["type"] == "error":
        raise HTTPException(400, last["message"])
    return last


@router.post("/api/quotations")
async def create_quotation(
    req: QuotationRequest,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, 7)
    try:
        docs = [materialize(d.model_dump()) for d in req.documents] or store.folder_documents(req.folder_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not docs and (req.project_id or req.folder_id):
        proj = _get_project(db, req.project_id or req.folder_id, sess)
        if proj:
            snap = build_project_snapshot(db, proj, store=store)
            docs, _ = __import__("app.assistant.project_adapter", fromlist=["build_orchestrator_documents_and_context"]).build_orchestrator_documents_and_context(snap)
    if not docs:
        raise HTTPException(400, "This folder has no documents. Add the drawing before generating a quotation.")
    try:
        async def emit(_event):
            return None
        drawing_context = build_context(docs, req.folder_name)
        _log_drawing_context(drawing_context)
        s = await GRAPH.ainvoke(
            {
                "query": req.query or "generate quotation",
                "folder_id": req.folder_id,
                "folder_name": req.folder_name,
                "session_id": req.session_id,
                "documents": docs,
                "graph_context": graph.retrieve_context(req.query or "quotation"),
                "drawing_context": drawing_context,
                "specification_selections": _load_selections(req),
            },
            config={"configurable": {"emit": emit}},
        )
        quotation = generate_quotation_pdf(
            s.get("drawing_context", {}),
            s.get("agent_results", {}),
            folder_name=req.folder_name,
            customer_name=req.customer_name,
            customer_email=req.customer_email,
            quantity=req.quantity or agents.parse_qty_optional(req.query),
            drawing_reference=req.drawing_reference,
            include_report=req.include_report or bool(re.search(r"\breport\b", req.query, re.I)),
            report_answer=s.get("answer", ""),
        )
        return {
            **quotation,
            "answer": s.get("answer", ""),
            "results": s.get("agent_results", {}),
            "drawing_context": s.get("drawing_context", {}),
        }
    except Exception as exc:
        raise HTTPException(500, f"Quotation generation failed: {exc}") from exc


@router.get("/api/quotations/{quotation_id}.pdf")
def download_quotation(quotation_id: str):
    if not re.fullmatch(r"Q-\d{8}-[A-F0-9]{8}", quotation_id):
        raise HTTPException(400, "Invalid quotation identifier")
    path = config.QUOTATION_DIR / f"{quotation_id}.pdf"
    if not path.is_file():
        raise HTTPException(404, "Quotation not found")
    return FileResponse(path, media_type="application/pdf", filename=path.name)


# ---- folders & documents ----
class Name(BaseModel):
    name: str


class DocIn(BaseModel):
    name: str
    text: str = ""
    content_base64: str = ""


class ApprovalIn(BaseModel):
    run_id: str = ""
    agent_id: str = "quote"
    decision: str = "APPROVED"
    approved_by: str = "engineer"


class EntityIn(BaseModel):
    entity_type: str
    entity_name: str
    properties: dict = {}
    description: str = ""
    project_id: str | None = None
    source_document_id: str | None = None
    source_status: str = "LLM"
    verification_status: str = "INFERRED"


class RelationshipIn(BaseModel):
    source_entity_id: str
    relationship_type: str
    target_entity_id: str
    properties: dict = {}
    source_document_id: str | None = None
    evidence_id: str | None = None
    verification_status: str = "INFERRED"
    approval_status: str = "PENDING"


class GraphSearch(BaseModel):
    name: str = ""
    entity_type: str | None = None
    limit: int = 50
    offset: int = 0


class GraphTraverse(BaseModel):
    entity_id: str
    relationship_type: str | None = None
    direction: str = "both"
    max_depth: int = 3
    limit: int = 100


class GraphEvidenceIn(BaseModel):
    evidence_text: str
    entity_id: str | None = None
    relationship_id: str | None = None
    source_document_id: str | None = None
    page_number: int | None = None
    source_location: str | None = None
    evidence_type: str = "EXTRACTED"
    verification_status: str = "PENDING_APPROVAL"


class GraphIngest(BaseModel):
    entities: list[EntityIn] = []
    relationships: list[RelationshipIn] = []
    evidence: list[GraphEvidenceIn] = []


class RecommendationIn(BaseModel):
    field: str
    query: str = ""
    anchor_entity_ids: list[str] = []
    limit: int = 20


class SpecificationSelectionIn(BaseModel):
    session_id: str
    folder_id: str | None = None
    source_document_id: str | None = None
    field_name: str
    entity_id: str | None = None
    selected_value: dict | str | float | int | None = None
    provenance: str = "USER_CONFIRMED"


@router.post("/api/documents/extract")
def extract_uploaded_document(b: DocIn):
    try:
        return materialize(b.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/folders")
def folders():
    return [
        {**f, "documents": len(store.select("documents", folder_id=f["id"]))}
        for f in store.select("folders")
    ]


@router.post("/api/folders")
def new_folder(b: Name):
    return store.insert("folders", {"name": b.name})


@router.patch("/api/folders/{fid}")
def rename(fid: str, b: Name):
    store.update("folders", fid, {"name": b.name})
    return {"ok": True}


@router.delete("/api/folders/{fid}")
def del_folder(fid: str):
    store.delete("documents", folder_id=fid)
    store.delete("folders", id=fid)
    return {"ok": True}


@router.get("/api/folders/{fid}/documents")
def docs(fid: str):
    return store.select("documents", folder_id=fid)


@router.post("/api/folders/{fid}/documents")
def add_doc(fid: str, b: DocIn):
    try:
        mat = materialize(b.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    row = {
        "folder_id": fid,
        "name": mat["name"],
        "text": mat.get("text", ""),
        "document_type": mat.get("document_type", "text"),
        "ingestion_status": mat.get("ingestion_status", "ready"),
    }
    if mat.get("pages"):
        row["pages"] = mat["pages"]
    if mat.get("engineering_records"):
        row["engineering_records"] = mat["engineering_records"]
    return store.insert("documents", row)


@router.delete("/api/documents/{did}")
def del_doc(did: str):
    store.delete("documents", id=did)
    return {"ok": True}


@router.post("/api/approvals")
def create_approval(body: ApprovalIn):
    if body.decision.upper() not in {"APPROVED", "REJECTED", "NEEDS_CHANGES"}:
        raise HTTPException(400, "Invalid approval decision")
    return store.insert("human_approvals", {
        "run_id": body.run_id,
        "agent_id": body.agent_id,
        "decision": body.decision.upper(),
        "approved_by": body.approved_by,
    })


@router.get("/api/approvals")
def list_approvals(run_id: str | None = None):
    if run_id:
        return store.select("human_approvals", run_id=run_id)
    return store.select("human_approvals")


@router.get("/api/runs")
def list_runs(limit: int = 30):
    runs = sorted(store.select("analysis_runs"), key=lambda r: r.get("created_at", ""), reverse=True)[:limit]
    approvals = store.select("human_approvals")
    approvals_by_run: dict[str, list] = {}
    for a in approvals:
        if a.get("run_id"):
            approvals_by_run.setdefault(a["run_id"], []).append(a)
    return [
        {**r, "approvals": approvals_by_run.get(r["id"], [])}
        for r in runs
    ]


@router.get("/api/runs/{run_id}")
def get_run(run_id: str):
    runs = store.select("analysis_runs", id=run_id)
    if not runs:
        raise HTTPException(404, "Run not found")
    executions = store.select("agent_executions", run_id=run_id)
    approvals = store.select("human_approvals", run_id=run_id)
    return {**runs[0], "executions": executions, "approvals": approvals}


# ---- engineering knowledge graph ----
@router.get("/api/knowledge-graph/statistics")
def graph_statistics():
    entities = graph.search_entities(limit=200)
    if not entities:
        graph.seed_engineering_reference()
        entities = graph.search_entities(limit=200)
    relationships = store.select("engineering_relationships")
    return {
        "entities": len(entities),
        "relationships": len(relationships),
        "by_type": {
            t: sum(e["entity_type"] == t for e in entities)
            for t in sorted({e["entity_type"] for e in entities})
        },
        "by_status": {
            s: sum(e["verification_status"] == s for e in entities)
            for s in sorted({e["verification_status"] for e in entities})
        },
    }


@router.get("/api/knowledge-graph/entities")
def graph_entities(name: str = "", entity_type: str | None = None, limit: int = 50, offset: int = 0):
    try:
        return graph.search_entities(name, entity_type, limit, offset)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/knowledge-graph/entities")
def create_graph_entity(body: EntityIn):
    try:
        return graph.create_entity(**body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/knowledge-graph/entities/{entity_id}")
def get_graph_entity(entity_id: str):
    entity = graph.get_entity(entity_id)
    if not entity:
        raise HTTPException(404, "Entity not found")
    return entity


@router.get("/api/knowledge-graph/entities/{entity_id}/relationships")
def graph_relationships(entity_id: str):
    if not graph.get_entity(entity_id):
        raise HTTPException(404, "Entity not found")
    return graph.connected(entity_id, max_depth=1)


@router.post("/api/knowledge-graph/relationships")
def create_graph_relationship(body: RelationshipIn):
    try:
        return graph.create_relationship(**body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/knowledge-graph/relationships")
def all_graph_relationships(limit: int = 200, offset: int = 0):
    if limit < 1 or limit > 500:
        raise HTTPException(400, "limit must be between 1 and 500")
    return store.select("engineering_relationships")[offset:offset + limit]


@router.post("/api/knowledge-graph/search")
def search_graph(body: GraphSearch):
    try:
        return graph.search_entities(**body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/knowledge-graph/traverse")
def traverse_graph(body: GraphTraverse):
    try:
        return graph.connected(**body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/knowledge-graph/evidence/{entity_id}")
def graph_evidence(entity_id: str):
    if not graph.get_entity(entity_id):
        raise HTTPException(404, "Entity not found")
    return store.select("engineering_evidence", entity_id=entity_id)


@router.get("/api/knowledge-graph/entities/{entity_id}/versions")
def graph_versions(entity_id: str):
    if not graph.get_entity(entity_id):
        raise HTTPException(404, "Entity not found")
    return store.select("engineering_entity_versions", entity_id=entity_id)


@router.post("/api/knowledge-graph/entities/{entity_id}/approve")
def approve_graph_entity(entity_id: str):
    entity = graph.set_verification(entity_id, "VERIFIED", "api")
    if not entity:
        raise HTTPException(404, "Entity not found")
    return entity


@router.post("/api/knowledge-graph/entities/{entity_id}/reject")
def reject_graph_entity(entity_id: str):
    entity = graph.set_verification(entity_id, "REJECTED", "api")
    if not entity:
        raise HTTPException(404, "Entity not found")
    return entity


@router.post("/api/knowledge-graph/evidence")
def add_graph_evidence(body: GraphEvidenceIn):
    try:
        return graph.add_evidence(**body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/knowledge-graph/ingest")
def ingest_graph(body: GraphIngest):
    created_entities, created_relationships, created_evidence = [], [], []
    try:
        for entity in body.entities:
            created_entities.append(graph.create_entity(**entity.model_dump()))
        for relationship in body.relationships:
            created_relationships.append(graph.create_relationship(**relationship.model_dump()))
        for evidence in body.evidence:
            created_evidence.append(graph.add_evidence(**evidence.model_dump()))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {
        "entities": created_entities,
        "relationships": created_relationships,
        "evidence": created_evidence,
    }


@router.post("/api/specification/recommendations")
def specification_recommendations(body: RecommendationIn):
    try:
        if not graph.search_entities(entity_type="COST_RECORD", limit=1):
            graph.seed_engineering_reference()
        return recommendations.recommend(**body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/api/specification/selections")
def save_specification_selection(body: SpecificationSelectionIn):
    if body.provenance not in {"USER_PROVIDED", "USER_CONFIRMED"}:
        raise HTTPException(400, "Invalid selection provenance")
    if body.entity_id and not graph.get_entity(body.entity_id):
        raise HTTPException(400, "Selected graph entity does not exist")
    return store.insert("specification_selections", body.model_dump())


@router.get("/api/specification/selections/{session_id}")
def get_specification_selections(session_id: str):
    return store.select("specification_selections", session_id=session_id)
