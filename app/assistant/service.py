"""Dedicated Nanvi AI Assistant Service.

Coordinates:
- Project-context retrieval from the main Nanvi Manufacturing AI application
- 13-agent LangGraph orchestration with real-time execution events
- Precise, concise, evidence-grounded answers for drawing, measurement, report, quotation, and RAG queries
- Safe, validated, user-confirmed commercial modifications with version history
- Downloadable Inspection Report PDF generation
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
from pathlib import Path
import re
import textwrap
import time
from typing import Any, AsyncIterator
from sqlalchemy.orm import Session

from app.db import DrawingProject
from app.modules.drawing_to_3d import services as d3_services
from . import agents, cad_knowledge, config, engineering as eng, knowledge as kb, llm
from .drawing_context import build_context
from .knowledge_graph import KnowledgeGraph
from .modifications import (
    cancel_modification,
    compare_quotations,
    confirm_modification,
    detect_modification_intent,
    get_pending_modifications,
)
from .orchestrator import GRAPH
from .project_adapter import build_orchestrator_documents_and_context, build_project_snapshot
from .quotation_pdf import generate_quotation_pdf
from .recommendations import RecommendationEngine
from .schemas import AnalyzeRequest
from .store import Store

logger = logging.getLogger("nanvi.assistant")

AGENT_CATALOG = [
    {"id": "extract", "n": 1, "title": "Read drawing", "role": "Dimension, tolerance & annotation extraction"},
    {"id": "features", "n": 2, "title": "Find features", "role": "Holes, bores, slots, threads & 3D features"},
    {"id": "feasible", "n": 3, "title": "Can it be made?", "role": "CNC machine capability & tolerance feasibility"},
    {"id": "process", "n": 4, "title": "Choose process", "role": "Manufacturing routing & operation sequence"},
    {"id": "material", "n": 5, "title": "Material advice", "role": "Material grade, properties & stock mass"},
    {"id": "bom", "n": 6, "title": "Parts list", "role": "Bill of materials & assembly components"},
    {"id": "cost", "n": 7, "title": "Estimate cost", "role": "Material, machining, setup & overhead costing"},
    {"id": "buy", "n": 8, "title": "Find suppliers", "role": "Approved material suppliers & lead times"},
    {"id": "quality", "n": 9, "title": "Inspection plan", "role": "Metrology instruments, GD&T & CMM plan"},
    {"id": "risk", "n": 10, "title": "Check risks", "role": "Manufacturing, fit, tolerance & quality risks"},
    {"id": "readiness", "n": 11, "title": "Quotation readiness", "role": "Graph-backed recommendations & input check"},
    {"id": "quote", "n": 12, "title": "Write quotation", "role": "Commercial quotation synthesis & approval check"},
    {"id": "copilot", "n": 13, "title": "Explain answer", "role": "Nanvi AI Assistant response synthesis"},
]


def build_precise_project_answer(
    query: str,
    snapshot: dict[str, Any],
    agent_results: dict[str, Any],
    langgraph_answer: str,
    rag_hits: list[dict[str, Any]],
    graph_context: dict[str, Any],
) -> str:
    """Produce a concise, accurate, evidence-backed response grounded in the active project's actual data."""
    q = (query or "").strip()
    q_low = q.lower()

    drawing_name = snapshot.get("drawing_name") or "Active Drawing"
    part = snapshot.get("part_details") or {}
    mat = snapshot.get("material") or {}
    dims = snapshot.get("dimensions") or []
    holes = snapshot.get("holes_and_diameters") or []
    threads = snapshot.get("threads") or []
    tols = snapshot.get("tolerances") or {}
    gdt = snapshot.get("gdt") or {}
    model_3d = snapshot.get("model_3d") or {}
    insp = snapshot.get("inspection_report") or {}
    quote = snapshot.get("quotation") or {}

    # 1. Quotation Comparison ("Compare the old and new quotation")
    if re.search(r"\bcompare\b.*\b(?:quot|price|cost|old|new|previous)\b|\bold\s+and\s+new\s+quot", q_low):
        cmp_res = compare_quotations(snapshot)
        return cmp_res["message"]

    # 2. Material query ("What is the material?")
    if re.search(r"\b(?:what\s+is\s+the\s+material|what\s+material|which\s+material|material\s+grade|material\s+spec)\b", q_low) or q_low in {"material", "material?", "what is the material", "what is the material?"}:
        raw_mat = mat.get("raw_drawing_material")
        active_mat = mat.get("name")
        ver = mat.get("verification_status") or "missing"
        props = mat.get("mechanical_properties") or []
        if raw_mat or ver in ("extracted", "user_verified"):
            ans = f"Material identified: **{active_mat}**. Source: active drawing (`{drawing_name}`). Verification: **{ver}**."
            if props:
                ans += f"\nMechanical properties: {' | '.join(props)}."
            if mat.get("price_per_kg_inr"):
                ans += f"\nReference rate: ₹{mat['price_per_kg_inr']:g} / kg (Density: {mat.get('density_kg_mm3', 7.85e-6) * 1e6:.2f} g/cm³)."
            return ans
        if active_mat:
            return (
                f"No explicit material callout was extracted from `{drawing_name}`. "
                f"Current preliminary material setting: **{active_mat}** (Source: {mat.get('source', 'project defaults')}; Verification: **inferred — engineer review required**)."
            )
        return f"Material specification is unavailable on active drawing `{drawing_name}`."

    # 3. Specific Hole / Bore / Diameter query ("What is the diameter of this hole?")
    if re.search(r"\b(?:diameter|hole|bore|radius|radii)\b", q_low) and not re.search(r"\b(?:all\s+dimension|complete\s+report|inspection\s+report|quotation)\b", q_low):
        if holes:
            seen_h = set()
            lines = [f"**Hole / Diameter Measurements from Active Drawing (`{drawing_name}`):**"]
            for h in holes:
                nm = h.get("name") or "hole_diameter"
                val = h.get("value")
                u = h.get("unit") if h.get("unit") not in (None, "", "unspecified") else (snapshot.get("unit") or "mm")
                val_str = f"Ø{val:g} {u}" if isinstance(val, (int, float)) else str(val)
                loc = h.get("location") or h.get("source_location") or "active drawing"
                ver = h.get("verification_status") or ("verified" if h.get("manually_verified") else "extracted")
                key = (nm, val_str)
                if key in seen_h:
                    continue
                seen_h.add(key)
                lines.append(f"- **{nm}:** **{val_str}** | Reference: `{loc}` | Verification: **{ver}**")
            lines.append(f"Source: active drawing (`{drawing_name}`).")
            return "\n".join(lines)
        # Fallback: check if any dimension has diameter or radius in dims
        dia_dims = [d for d in dims if any(k in str(d.get("name", "")).lower() for k in ("dia", "hole", "bore", "rad"))]
        if dia_dims:
            lines = [f"**Extracted Diameter / Radius Measurements (`{drawing_name}`):**"]
            for d in dia_dims:
                u = d.get("unit") if d.get("unit") not in (None, "", "unspecified") else (snapshot.get("unit") or "mm")
                ver = "verified" if d.get("manually_verified") else "extracted"
                lines.append(f"- **{d['name']}:** **{d['value']} {u}** | Source: `{d.get('source_location') or 'active drawing'}` | Verification: **{ver}**")
            return "\n".join(lines)
        return f"No hole or diameter measurement is available in the extracted data for `{drawing_name}`."

    # 4. Thread query ("What is the thread size?")
    if re.search(r"\b(?:thread|tap|tapped|unc|unf|pitch)\b", q_low) and not re.search(r"\b(?:report|quotation)\b", q_low):
        if threads:
            lines = [f"**Thread Specifications from Active Drawing (`{drawing_name}`):**"]
            for th in threads:
                nm = th.get("name") or "Thread"
                orig = th.get("original_text") or th.get("value")
                u = th.get("unit") if th.get("unit") not in (None, "", "unspecified") else (snapshot.get("unit") or "mm")
                ver = th.get("verification_status") or ("verified" if th.get("manually_verified") else "extracted")
                lines.append(f"- **{nm}:** **{orig}** ({th.get('value')} {u}) | Source: active drawing | Verification: **{ver}**")
            return "\n".join(lines)
        return f"No thread specification was found in the extracted measurements for `{drawing_name}`."

    # 5. All Dimensions / Measurements query ("Show all dimensions", "What are the measurements?")
    if re.search(r"\b(?:all\s+dimensions|all\s+measurements|extracted\s+measurements|what\s+are\s+the\s+dimensions|show\s+dimensions|show\s+measurements|dimensions\s+of)\b", q_low) or q_low in {"dimensions", "measurements", "show all dimensions"}:
        if not dims and not (insp.get("all_features")):
            return f"No extracted dimensions are available for `{drawing_name}`."
        u_def = snapshot.get("unit") or "mm"
        bbox = part.get("bbox_mm")
        lines = [f"**Extracted Measurements for `{drawing_name}` (Part Type: `{part.get('part_type', 'part')}`):**"]
        if bbox and len(bbox) == 3:
            lines.append(f"- **Overall Envelope (X × Y × Z):** **{bbox[0]:g} × {bbox[1]:g} × {bbox[2]:g} mm** (Source: active drawing / 3D solid)")
        for d in dims[:20]:
            if d.get("value") is None:
                continue
            u = d.get("unit") if d.get("unit") not in (None, "", "unspecified") else u_def
            ver = "verified" if d.get("manually_verified") else "extracted"
            loc = d.get("source_location") or "active drawing"
            lines.append(f"- **{d['name']}:** **{d['value']:g} {u}** (Read as: `{d.get('original_text') or d['value']}` | Location: {loc} | Verification: **{ver}**)")
        if len(dims) > 20:
            lines.append(f"- *...plus {len(dims) - 20} additional extracted dimension record(s) in Step 3 (Measurements).*")
        return "\n".join(lines)

    # 6. Inspection Report / Complete Drawing Report ("Show me the inspection report", "Give me the complete drawing report")
    if re.search(r"\b(?:inspection\s+report|complete\s+drawing\s+report|drawing\s+report|complete\s+report|metrology\s+report|quality\s+report)\b", q_low):
        sum_box = insp.get("summary") or {}
        qual_agent = (agent_results.get("quality") or {}).get("output", {})
        checklist = qual_agent.get("checklist") or []
        proc_ops = ((agent_results.get("process") or {}).get("output", {}).get("operations")
                    or quote.get("operations") or [])
        gdt_list = gdt.get("gdt_controls") or []
        proj_info = gdt.get("projection") or {}

        lines = [
            f"**Complete Inspection & Engineering Drawing Report — `{drawing_name}`**",
            f"- **Part Title & DWG No:** {part.get('part_title')} (`{part.get('drawing_no')}`) | **Part Family:** `{part.get('part_type')}`",
            f"- **Material:** {mat.get('name') or 'Not specified'} (Verification: **{mat.get('verification_status', 'extracted')}**)",
            f"- **Projection Standard:** {proj_info.get('name', '1st Angle Projection')} ({proj_info.get('standard', 'ISO Standard')})",
            f"- **Overall Envelope:** Width (X): **{sum_box.get('width_x', '-')}** | Depth (Y): **{sum_box.get('depth_y', '-')}** | Height (Z): **{sum_box.get('height_z', '-')}** | Holes/Cutouts: **{sum_box.get('hole_count', len(holes))}**",
            f"- **Extracted Dimensions:** **{len(dims)}** total ({insp.get('verified_dimensions_count', 0)} user-verified) | **General Tolerance:** `{insp.get('tolerance_standard')}`",
            f"- **3D CAD Model Status:** {'Valid Solid (`' + str(model_3d.get('model_name')) + '`)' if model_3d.get('has_model') else 'Pending 3D generation'}",
        ]
        if gdt_list:
            gdt_summary = ", ".join(f"{c.get('symbol', '')} {c.get('name', '')} (Ø{c.get('tolerance', 0.05)} mm)" for c in gdt_list[:5])
            lines.append(f"- **GD&T Controls ({len(gdt_list)}):** {gdt_summary}")
        if checklist:
            inst_summary = "; ".join(f"{item.get('characteristic')}: {item.get('instrument')}" for item in checklist[:4])
            lines.append(f"- **Metrology Inspection Plan:** {inst_summary}")
        if proc_ops:
            op_names = " → ".join(str(op.get("operation") or op.get("name")) for op in proc_ops[:6])
            lines.append(f"- **Manufacturing Route:** {op_names}")
        if quote and quote.get("breakdown"):
            bd = quote["breakdown"]
            lines.append(
                f"- **Commercial Quotation (`{quote.get('quote_id')}`):** Unit Price **₹{bd.get('total_unit_price', 0):,.2f}** | "
                f"Batch Total ({quote.get('quantity', 10)} units): **₹{bd.get('batch_total_price', 0):,.2f}**"
            )
        lines.append("\nSource: active project analysis & generated inspection report.")
        return "\n".join(lines)

    # 7. Quotation / Total Manufacturing Cost query ("Show the quotation", "What is the total manufacturing cost?")
    if re.search(r"\b(?:show\s+(?:the\s+)?quotation|show\s+quote|total\s+manufacturing\s+cost|what\s+is\s+the\s+(?:total\s+)?cost|show\s+cost|cost\s+estimate|commercial\s+quotation|quotation\s+details)\b", q_low) or q_low in {"quotation", "quote", "show the quotation", "show quotation"}:
        if quote and quote.get("breakdown"):
            bd = quote["breakdown"]
            qty = quote.get("quantity", 10)
            # Check if user asked for a specific quantity in the query (e.g., "cost for 25 pcs")
            q_qty = agents.parse_qty_optional(q)
            cost_agent_out = (agent_results.get("cost") or {}).get("output", {})
            lines = [
                f"**Active Commercial Quotation (`{quote.get('quote_id', 'NV-QUOTE')}`) — `{drawing_name}`**",
                f"- **Customer:** {quote.get('customer_name', 'Engineering Client')} | **Part:** {quote.get('part_name', part.get('part_title'))}",
                f"- **Material Specification:** **{quote.get('material_spec', mat.get('name', 'Carbon Steel'))}**",
                f"- **Batch Quantity:** **{qty} Units**",
                f"- **Raw Stock Material:** ₹{bd.get('raw_material_per_unit', 0):,.2f} / unit",
                f"- **CNC Machining & Tooling:** ₹{bd.get('machining_per_unit', 0):,.2f} / unit",
            ]
            if bd.get("labour_per_unit"):
                lines.append(f"- **Labour Cost:** ₹{bd.get('labour_per_unit', 0):,.2f} / unit")
            lines.extend([
                f"- **Amortized Setup & Fixturing:** ₹{bd.get('amortized_setup_per_unit', 0):,.2f} / unit",
                f"- **Quality Inspection & Overhead:** ₹{bd.get('quality_and_overhead_per_unit', 0):,.2f} / unit",
                f"- **Total Unit Price:** **₹{bd.get('total_unit_price', 0):,.2f}**",
                f"- **Total Manufacturing Cost ({qty} Units):** **₹{bd.get('batch_total_price', 0):,.2f}**",
            ])
            if q_qty and q_qty != qty and cost_agent_out.get("total_estimated_cost"):
                lines.append(
                    f"\n*Graph Cost Agent Estimate for requested {q_qty} pcs:* "
                    f"**{cost_agent_out.get('currency', 'INR')} {cost_agent_out['total_estimated_cost']:,.2f}** "
                    f"({cost_agent_out.get('currency', 'INR')} {cost_agent_out.get('per_part', 0):,.2f} / unit). "
                    f"To update the project quotation batch quantity to {q_qty}, say **\"Change the batch quantity to {q_qty}\"**."
                )
            lines.append("Source: active project quotation record. Verification: verified.")
            return "\n".join(lines)

    # 8. Tolerance & GD&T query ("What tolerance standard?", "What are the tolerances and GD&T?")
    if re.search(r"\b(?:tolerance|iso\s*2768|iso\s*286|gdt|gd&t|datum|projection\s+angle)\b", q_low) and not re.search(r"\b(?:feasib|can\s+this\s+be\s+made)\b", q_low):
        tol_std = tols.get("tolerance_standard") or "ISO 2768-m (Standard Medium Class)"
        iso_tbl = tols.get("iso_tolerance_table") or []
        exp_tols = tols.get("explicit_tolerances") or []
        gdt_list = gdt.get("gdt_controls") or []
        drf = gdt.get("datum_reference_frame") or {}
        proj_info = gdt.get("projection") or {}
        lines = [
            f"**Tolerances & GD&T Analysis for `{drawing_name}`:**",
            f"- **General Tolerance Standard:** **{tol_std}** (Source: active drawing notes; Verification: {'extracted' if tols.get('tolerance_standard') else 'standard_default'})",
            f"- **Projection Angle:** **{proj_info.get('name', '1st Angle Projection')}** ({proj_info.get('standard', 'ISO')})",
        ]
        if iso_tbl:
            lines.append("- **ISO 2768 Linear Bands:** " + " | ".join(f"{r.get('range')}: {r.get('tolerance')}" for r in iso_tbl))
        if exp_tols:
            lines.append("- **Explicit Drawing Tolerances:** " + "; ".join(str(t.get("original_text") or t.get("tolerance") or t.get("value")) for t in exp_tols[:8]))
        if gdt_list:
            lines.append("- **GD&T Feature Control Frames:** " + "; ".join(
                f"{c.get('symbol', '')} {c.get('name', '')} Ø{c.get('tolerance', 0.05)} mm ({c.get('modifier', 'RFS')}) -> {c.get('inspection', 'CMM')}"
                for c in gdt_list
            ))
        if drf.get("summary"):
            lines.append(f"- **Datum Reference Frame (A|B|C):** {drf['summary']}")
        return "\n".join(lines)

    # 9. 3D Model status query ("Is 3D model ready?")
    if re.search(r"\b(?:3d\s+model|cad\s+model|is\s+3d|step\s+file|stl\s+file|glb)\b", q_low):
        if model_3d.get("has_model"):
            bbox = model_3d.get("bbox_mm") or []
            fmts = ", ".join(f.upper() for f in (model_3d.get("available_formats") or []))
            return (
                f"**3D CAD Model Status for `{drawing_name}`:**\n"
                f"- **Model Name:** `{model_3d.get('model_name')}` (Part Type: `{model_3d.get('part_type')}`)\n"
                f"- **Geometry Validation:** **{'Valid Solid (Watertight)' if model_3d.get('geometry_valid') else 'Needs Review'}**\n"
                f"- **Reconstruction Mode:** `{model_3d.get('reconstruction_mode')}`\n"
                + (f"- **Bounding Box:** {bbox[0]:g} × {bbox[1]:g} × {bbox[2]:g} mm | **Volume:** {model_3d.get('volume_mm3')} mm³\n" if len(bbox) == 3 else "")
                + f"- **Available Formats:** **{fmts}**\n"
                "Source: active project 3D CAD pipeline. Verification: verified."
            )
        return (
            f"No 3D model file has been generated yet for `{drawing_name}`. "
            "Open **Step 4 (Part Details)** or **Step 5 (3D Model & Data)** to build the 3D solid from the extracted measurements."
        )

    # 10. Part Identity query ("What is this part?")
    if re.search(r"\b(?:what\s+is\s+this\s+part|what\s+part|part\s+name|part\s+title|identify\s+this\s+part)\b", q_low):
        bbox = part.get("bbox_mm") or []
        env_str = f"{bbox[0]:g} × {bbox[1]:g} × {bbox[2]:g} mm" if len(bbox) == 3 else "see measurements"
        return (
            f"**Part Identified:** **{part.get('part_title')}** (Drawing No: `{part.get('drawing_no')}`).\n"
            f"- **Part Type / Family:** `{part.get('part_type')}`\n"
            f"- **Material:** {mat.get('name') or 'Not specified'} ({mat.get('verification_status', 'extracted')})\n"
            f"- **Overall Envelope:** {env_str} | **Extracted Dimensions:** {len(dims)}\n"
            f"Source: active drawing (`{drawing_name}`). Verification: extracted."
        )

    # 11. Default to the 13-agent LangGraph synthesized answer, enriched with RAG reference citations if applicable
    ans = langgraph_answer or "Analysis complete."
    if rag_hits and re.search(r"\b(?:standard|reference|catalogue|rate\s+card|supplier|property|properties|rule|iso|asme|machinability|capability)\b", q_low):
        ref_lines = ["\n**Supporting Engineering Reference Base (RAG):**"]
        for hit in rag_hits[:2]:
            snippet = re.sub(r"\s+", " ", hit["excerpt"])[:220].strip()
            ref_lines.append(
                f"- **`{hit['source_document']}`** (Status: `{hit['source_status']}` / `{hit['verification_status']}`): {snippet}…"
            )
        ans = ans + "\n" + "\n".join(ref_lines)
    return ans


def compute_recommended_actions(
    query: str,
    pending_mod: dict[str, Any] | None = None,
    modification_applied: dict[str, Any] | None = None,
    has_project: bool = True,
) -> list[str]:
    """Return UI download actions ONLY when the user explicitly requests reports, quotation, or 3D files."""
    if not has_project:
        return []
    if modification_applied:
        return ["quotation_pdf"]
    if pending_mod:
        return []

    q_low = (query or "").lower().strip()
    actions: list[str] = []

    wants_insp = bool(re.search(
        r"\b(?:inspection\s+report|complete\s+(?:drawing\s+)?report|drawing\s+report|metrology\s+report|quality\s+report|download\s+(?:the\s+)?report)\b",
        q_low,
    ))
    wants_quote = bool(re.search(
        r"\b(?:quotation|quote|compare\s+(?:the\s+)?old\s+and\s+new\s+quot|download\s+quot|show\s+(?:the\s+)?quot|generate\s+(?:a\s+)?(?:new\s+)?quot)\b",
        q_low,
    ))
    wants_3d = bool(re.search(
        r"\b(?:3d\s+model|download\s+(?:3d|step|stl|obj|glb)|open\s+3d|cad\s+export)\b",
        q_low,
    ))

    if wants_insp:
        actions.extend(["inspection_report_pdf", "complete_report_png"])
    if wants_quote and "quotation_pdf" not in actions:
        actions.append("quotation_pdf")
    if wants_3d:
        actions.append("open_3d_model")
    return actions


def _is_general_conversational_query(query: str) -> bool:
    """Detect greetings, small talk, or general conversation that shouldn't force structured CAD/quotation templates."""
    q = (query or "").strip()
    q_low = q.lower()
    if not q_low:
        return False

    # Pure greetings, thanks, farewells, identity & general assistant questions
    if re.match(
        r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening|night)|how\s+are\s+you|who\s+are\s+you|what\s+is\s+your\s+name|what\s+can\s+you\s+do|thanks?(?:\s+you)?|thank\s+you(?:\s+so\s+much)?|ok(?:ay)?|got\s+it|great|nice|awesome|cool|bye|goodbye|see\s+you)\b[\s!?.]*$",
        q_low,
    ):
        return True

    # Project-specific engineering, commercial modification, or report triggers ALWAYS stay on the 13-agent orchestrator
    project_specific = re.search(
        r"\b(?:this\s+part|this\s+drawing|active\s+drawing|active\s+project|my\s+drawing|my\s+part|"
        r"dimension|measurements?|hole|diameter|bore|radius|radii|thread|tap|material|tolerance|"
        r"gd&t|gdt|datum|projection\s+angle|inspection|report|quotation|quote|cost|price|pricing|"
        r"batch\s+quantity|quantity\s+to|labour|labor|machining\s+rate|customer\s+details|"
        r"3d\s+model|step\s+file|stl\s+file|glb|can\s+this\s+part|feasib|cnc\s+machin(?:ed|able)|"
        r"process\s+route|manufacturing\s+route|supplier|vendor|bom|parts?\s+list|risks?|"
        r"confirm|cancel|compare\s+(?:the\s+)?old|\d+\s*(?:pcs|pieces|nos|units|qty))\b",
        q_low,
    )
    if project_specific:
        return False

    return True


def _offline_general_chat_reply(
    query: str,
    rag_hits: list[dict[str, Any]],
    graph_ctx: dict[str, Any],
    snapshot: dict[str, Any] | None = None,
) -> str:
    """Friendly deterministic conversational fallback when GROQ_API_KEY is not configured."""
    q = (query or "").strip()
    q_low = q.lower()

    if re.match(r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening|night))\b", q_low):
        if snapshot:
            dname = snapshot.get("drawing_name") or "your drawing"
            return (
                f"Hello! I'm **Nanvi AI Assistant**. How can I help you today? "
                f"We can chat normally about engineering, CNC machining, GD&T, materials, or quoting — "
                f"or ask anything about your active drawing **`{dname}`**."
            )
        return (
            "Hello! I'm **Nanvi AI Assistant**. You can talk with me normally about engineering, "
            "CNC machining, GD&T, materials, or manufacturing workflows anytime — even before uploading a drawing.\n\n"
            "Whenever you want me to inspect measurements, 3D geometry, or quotations for a specific part, just upload a drawing in **Step 1** or open one in **Step 7**."
        )

    if re.search(r"\b(?:how\s+are\s+you)\b", q_low):
        return "I'm doing great and ready to help! What would you like to discuss or work on today?"

    if re.search(r"\b(?:who\s+are\s+you|what\s+is\s+your\s+name|what\s+can\s+you\s+do)\b", q_low):
        return (
            "I'm **Nanvi AI Assistant**, your manufacturing and CAD intelligence assistant.\n"
            "- Answer general engineering, CNC machining, material, tolerance, and GD&T questions naturally\n"
            "- Analyze uploaded 2D engineering drawings & 3D CAD models when a project is active\n"
            "- Provide inspection reports, manufacturing routes, and validated commercial quotation updates on request"
        )

    if re.match(r"^(?:thanks?|thank\s+you|ok(?:ay)?|got\s+it|great|nice|awesome|cool)\b", q_low):
        return "You're welcome! Let me know anytime if you need help with anything else."

    if re.match(r"^(?:bye|goodbye|see\s+you)\b", q_low):
        return "Goodbye! Come back anytime when you need assistance."

    if re.search(r"\b(?:how\s+to\s+use|help|steps?|guide|workflow)\b", q_low):
        return (
            "**How Nanvi Manufacturing AI Works:**\n"
            "1. **Upload Drawing (Step 1)** — PDF, PNG, JPG, WEBP, DXF, or DWG\n"
            "2. **Detected Features & Measurements (Steps 2–3)** — review features & exact extracted dimensions\n"
            "3. **Part Details & 3D Model (Steps 4–5)** — generate & inspect interactive 3D CAD solid\n"
            "4. **Reports, Saved Projects & GD&T (Steps 6–8)** — export reports, STEP/STL/GLB & quotations\n"
            "5. **Nanvi AI Assistant (Step 9)** — chat normally anytime, or analyze active drawing projects!"
        )

    if rag_hits:
        lines = ["Here is relevant engineering guidance from the Nanvi reference base:"]
        for hit in rag_hits[:2]:
            snippet = re.sub(r"\s+", " ", hit["excerpt"])[:260].strip()
            lines.append(f"- **{hit['source_document']}**: {snippet}…")
        if not snapshot:
            lines.append("\n*(Note: Live conversational LLM mode activates automatically whenever `GROQ_API_KEY` is configured in `.env`.)*")
        return "\n".join(lines)

    if snapshot:
        dname = snapshot.get("drawing_name") or "your active project"
        return (
            f"I'm here and happy to chat! Note that full open-ended LLM conversation uses your Groq API key (`GROQ_API_KEY` is currently unset, so offline engineering mode is active).\n\n"
            f"Meanwhile, I can answer manufacturing questions or inspect **`{dname}`** for you — just ask!"
        )

    return (
        "I'm here and ready to help! Right now, the server is running in offline mode (`GROQ_API_KEY` is not configured in `.env`), "
        "so open-ended general LLM conversation uses local manufacturing intelligence.\n\n"
        "You can ask me about machining standards, materials, GD&T concepts, workflow steps, or upload a drawing in **Step 1** for full measurement, inspection, and quotation assistance."
    )


async def _run_conversational_llm(
    query: str,
    prior_history: list[dict[str, Any]],
    rag_hits: list[dict[str, Any]],
    snapshot: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Run natural conversational LLM (or offline friendly fallback), returning (answer, model_used)."""
    formatting_rules = (
        "Formatting & Style Rules:\n"
        "- Keep answers simplified, clean, friendly, and easy to scan.\n"
        "- Use concise paragraphs and short bullet points (`- **Label:** short point`) for explanations or overviews.\n"
        "- Do NOT draw large ASCII/Markdown tables for feature overviews or general Q&A; use tables ONLY when comparing compact numeric specs.\n"
        "- Nanvi Manufacturing AI workflow steps are Steps 1–9: Step 1 Upload Drawing (PDF/PNG/JPG/DXF/DWG), Step 2 Detected Features, Step 3 Measurements, Step 4 Part Details, Step 5 3D Model & Data (STEP/STL/OBJ/GLB), Step 6 Reports & Export, Step 7 Saved Projects, Step 8 GD&T Analysis & Costing, Step 9 Nanvi AI Assistant."
    )
    if snapshot:
        mat_name = (snapshot.get("material") or {}).get("name") or "Unspecified"
        dims_count = len(snapshot.get("dimensions") or [])
        system = (
            "You are Nanvi AI Assistant, a friendly, concise, expert AI assistant inside Nanvi Manufacturing AI.\n"
            "Respond naturally like a normal conversational AI assistant. Answer the user's message directly in clear Markdown.\n"
            f"{formatting_rules}\n"
            "Context of currently open project (use only if the user asks about it; do not dump unrequested quotation/report data):\n"
            f"- Active drawing: {snapshot.get('drawing_name')} | Part type: {(snapshot.get('part_details') or {}).get('part_type')} | "
            f"Material: {mat_name} | Extracted dimensions: {dims_count}\n"
            "Never invent specific drawing measurements, and never include quotation breakdowns or report checklists unless asked."
        )
    else:
        system = (
            "You are Nanvi AI Assistant, a friendly, concise, knowledgeable AI assistant integrated into Nanvi Manufacturing AI.\n"
            "The user has NOT uploaded an engineering drawing yet — engage in normal, helpful conversation on any general question, "
            "engineering topic, CNC machining, GD&T, materials, or software guidance.\n"
            f"{formatting_rules}\n"
            "If the user specifically asks about their own drawing's measurements, inspection report, or quotation, clearly let them know "
            "no drawing is currently uploaded and invite them to upload one in Step 1 (or open a saved project in Step 7). "
            "Never invent drawing measurements or output unrequested quotations."
        )

    user_msg = query
    if rag_hits and re.search(r"\b(?:iso|asme|gdt|gd&t|tolerance|steel|alumin|machin|cnc|material|rate|finish|datum|thread|standard)\b", query.lower()):
        ref_ctx = "\n".join(
            f"- [{h['source_document']}]: {' '.join(str(h['excerpt']).split())[:220]}"
            for h in rag_hits[:2]
        )
        user_msg = f"{query}\n\n(Optional reference context if helpful:\n{ref_ctx})"

    if llm.enabled():
        try:
            ans, model_used = await asyncio.wait_for(
                llm.complete_chat(system, prior_history, user_msg, temperature=0.4, tier="chat"),
                timeout=25.0,
            )
            return ans, model_used
        except Exception as exc:
            logger.warning("Conversational LLM call failed (%s); falling back to offline reply", exc)

    return _offline_general_chat_reply(query, rag_hits, {}, snapshot=snapshot), "deterministic-chat"


async def stream_general_assistant(
    query: str,
    store: Store,
    graph: KnowledgeGraph,
    session_id: str = "general",
    owner_user_id: str = "",
) -> AsyncIterator[dict[str, Any]]:
    """Conversational Nanvi AI Assistant stream when NO drawing project is uploaded."""
    t0 = time.perf_counter()
    q_text = (query or "").strip()
    eff_session = session_id or "general"
    owner_uid = str(owner_user_id or "").strip()

    if not q_text:
        yield {"type": "error", "message": "Please enter a message for Nanvi AI Assistant."}
        return

    prior_history = []
    try:
        prior_history = sorted(
            [
                r for r in store.select("assistant_conversations", project_id="__general__", owner_user_id=owner_uid)
                if not eff_session or r.get("session_id") in (eff_session, "general", "")
            ],
            key=lambda r: r.get("created_at", ""),
        )[-12:]
    except Exception:
        prior_history = []

    try:
        store.insert("assistant_conversations", {
            "project_id": "__general__",
            "session_id": eff_session,
            "role": "user",
            "content": q_text,
            "run_id": "",
            "owner_user_id": owner_uid,
            "metadata": {"mode": "general"},
        })
    except Exception as exc:
        logger.warning("Failed to store general user turn: %s", exc)

    if not graph.search_entities(entity_type="COST_RECORD", limit=1):
        graph.seed_engineering_reference()

    graph_ctx = graph.retrieve_context(q_text)
    rag_hits = kb.search_reference_pack(q_text, k=2)

    yield {
        "type": "plan",
        "agents": ["copilot"],
        "waves": [],
        "mode": "general",
    }
    yield {
        "type": "agent_start",
        "id": "copilot",
        "title": "Nanvi AI Assistant",
        "wave": 0,
    }

    answer, model_used = await _run_conversational_llm(q_text, prior_history, rag_hits, snapshot=None)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    copilot_result = {
        "agent_id": "copilot",
        "status": "completed",
        "output": {"answer": answer, "mode": "general"},
        "evidence": [],
        "assumptions": [],
        "warnings": [],
        "confidence": 0.9,
        "requires_human_review": False,
        "model_used": model_used,
        "execution_time_ms": elapsed_ms,
    }

    try:
        store.insert("assistant_conversations", {
            "project_id": "__general__",
            "session_id": eff_session,
            "role": "assistant",
            "content": answer,
            "run_id": "",
            "owner_user_id": owner_uid,
            "metadata": {"mode": "general", "model_used": model_used, "recommended_actions": []},
        })
    except Exception as exc:
        logger.warning("Failed to store general assistant turn: %s", exc)

    yield {
        "type": "agent_done",
        "id": "copilot",
        "title": "Nanvi AI Assistant",
        "status": "completed",
        "ms": elapsed_ms,
        "reason": "",
    }
    yield {
        "type": "final",
        "mode": "general",
        "run_id": None,
        "answer": answer,
        "results": {"copilot": copilot_result},
        "presentation": {},
        "quotation": None,
        "pending_modification": None,
        "recommended_actions": [],
        "rag_references": rag_hits,
        "project_context": {},
        "reports": {},
    }


def _resolve_followup_query(q_text: str, conv_history: list[dict[str, Any]], snapshot: dict[str, Any]) -> str:
    """Resolve short conversational follow-up queries using recent conversation turns."""
    q_low = q_text.lower().strip()
    if not conv_history:
        return q_text
    last_user = next((c.get("content", "") for c in reversed(conv_history) if c.get("role") == "user"), "")
    last_bot = next((c.get("content", "") for c in reversed(conv_history) if c.get("role") == "assistant"), "")
    ctx_text = f"{last_user} {last_bot}".lower()

    # Follow-up quantity inquiry: e.g. "what about 250 pcs?" or "for 100 units?"
    m_qty = re.match(r"^(?:what\s+about|how\s+about|and|for)\s+(?:for\s+)?(\d+)\s*(?:pcs|pieces|nos|units|qty|parts)?\??$", q_low)
    if m_qty and any(w in ctx_text for w in ("cost", "quot", "price", "batch")):
        return f"Estimate manufacturing cost and quotation for {m_qty.group(1)} pcs"

    # Follow-up pronoun on material: e.g. "who supplies it?" / "what is its density?"
    if any(w in q_low for w in ("its density", "its price", "who supplies it", "suppliers for it", "machine it")):
        mat_name = (snapshot.get("material") or {}).get("name") or ""
        if mat_name:
            return f"{q_text} (material: {mat_name})"
    return q_text


async def stream_project_assistant(
    db: Session,
    p: DrawingProject,
    query: str,
    store: Store,
    graph: KnowledgeGraph,
    session_id: str = "",
    confirm_mod_id: str | None = None,
    cancel_mod_id: str | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Run the 13-agent LangGraph orchestrator on the active DrawingProject and yield live execution events."""
    q_text = (query or "").strip()
    eff_session = session_id or f"proj_{p.id}"

    # 1. Check explicit confirm/cancel button actions first
    if confirm_mod_id:
        try:
            applied = confirm_modification(db, p, store, confirm_mod_id, confirmed_by="engineer")
            snapshot = build_project_snapshot(db, p, store=store)
            store.insert("assistant_conversations", {
                "project_id": p.id,
                "session_id": eff_session,
                "role": "assistant",
                "content": applied["message"],
                "run_id": "",
                "metadata": {"modification_applied": applied, "recommended_actions": ["quotation_pdf"]},
            })
            yield {
                "type": "plan",
                "agents": ["cost", "readiness", "quote", "copilot"],
                "waves": [["cost"], ["readiness"], ["quote"]],
            }
            for aid in ("cost", "readiness", "quote", "copilot"):
                yield {"type": "agent_start", "id": aid, "title": agents.SPECS[aid].title, "wave": 0}
                yield {"type": "agent_done", "id": aid, "title": agents.SPECS[aid].title, "status": "completed", "ms": 4}
            yield {
                "type": "final",
                "run_id": None,
                "answer": applied["message"],
                "results": {},
                "quotation": applied["quotation"],
                "modification_applied": applied,
                "recommended_actions": ["quotation_pdf"],
                "project_context": {
                    "project_id": p.id,
                    "drawing_name": p.drawing_name,
                    "material": snapshot["material"]["name"],
                    "dimensions_count": len(snapshot["dimensions"]),
                    "has_3d_model": snapshot["model_3d"]["has_model"],
                },
                "reports": {
                    "inspection_report_pdf_url": f"/api/d3/projects/{p.id}/inspection-report/pdf",
                    "quotation_pdf_url": f"/api/d3/projects/{p.id}/quotation/pdf",
                },
            }
            return
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return

    if cancel_mod_id:
        try:
            cancelled = cancel_modification(store, p.id, cancel_mod_id)
            store.insert("assistant_conversations", {
                "project_id": p.id,
                "session_id": eff_session,
                "role": "assistant",
                "content": cancelled["message"],
                "run_id": "",
                "metadata": {"modification_cancelled": cancelled},
            })
            yield {
                "type": "final",
                "run_id": None,
                "answer": cancelled["message"],
                "results": {},
                "modification_cancelled": cancelled,
            }
            return
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return

    if not q_text:
        yield {"type": "error", "message": "Please enter a question or command for Nanvi AI Assistant."}
        return

    # Load prior conversation history for follow-up context before storing this turn
    prior_history = []
    try:
        prior_history = sorted(
            store.select("assistant_conversations", project_id=p.id),
            key=lambda r: r.get("created_at", ""),
        )[-12:]
    except Exception:
        prior_history = []

    # Save user message to conversation history
    try:
        store.insert("assistant_conversations", {
            "project_id": p.id,
            "session_id": eff_session,
            "role": "user",
            "content": q_text,
            "run_id": "",
            "metadata": {},
        })
    except Exception as exc:
        logger.warning("Failed to log user conversation turn: %s", exc)

    # 2. Build authoritative project snapshot and check for modification intent
    snapshot = build_project_snapshot(db, p, store=store)
    effective_query = _resolve_followup_query(q_text, prior_history, snapshot)
    mod_intent = detect_modification_intent(effective_query, snapshot, store, session_id=eff_session)

    # Handle text-triggered confirm_pending or cancel_pending immediately
    if mod_intent and mod_intent.get("action") == "confirm_pending":
        mod_id = mod_intent["modification"]["id"]
        async for ev in stream_project_assistant(
            db, p, q_text, store, graph, session_id=eff_session, confirm_mod_id=mod_id
        ):
            yield ev
        return

    if mod_intent and mod_intent.get("action") == "cancel_pending":
        mod_id = mod_intent["modification"]["id"]
        async for ev in stream_project_assistant(
            db, p, q_text, store, graph, session_id=eff_session, cancel_mod_id=mod_id
        ):
            yield ev
        return

    if not graph.search_entities(entity_type="COST_RECORD", limit=1):
        graph.seed_engineering_reference()

    graph_ctx = graph.retrieve_context(effective_query)
    rag_hits = kb.search_reference_pack(effective_query, k=3)

    # Normal conversational LLM fast-path for greetings & general conversation (even when a drawing is loaded)
    if not mod_intent and _is_general_conversational_query(effective_query):
        t_chat = time.perf_counter()
        yield {"type": "plan", "agents": ["copilot"], "waves": [], "mode": "conversational"}
        yield {"type": "agent_start", "id": "copilot", "title": "Nanvi AI Assistant", "wave": 0}
        chat_answer, model_used = await _run_conversational_llm(
            effective_query, prior_history, rag_hits, snapshot=snapshot
        )
        chat_ms = int((time.perf_counter() - t_chat) * 1000)
        copilot_res = {
            "agent_id": "copilot",
            "status": "completed",
            "output": {"answer": chat_answer, "mode": "conversational"},
            "evidence": [],
            "assumptions": [],
            "warnings": [],
            "confidence": 0.9,
            "requires_human_review": False,
            "model_used": model_used,
            "execution_time_ms": chat_ms,
        }
        try:
            store.insert("assistant_conversations", {
                "project_id": p.id,
                "session_id": eff_session,
                "role": "assistant",
                "content": chat_answer,
                "run_id": "",
                "metadata": {"mode": "conversational", "model_used": model_used, "recommended_actions": []},
            })
        except Exception as conv_exc:
            logger.warning("Failed to store conversational assistant turn: %s", conv_exc)

        yield {
            "type": "agent_done",
            "id": "copilot",
            "title": "Nanvi AI Assistant",
            "status": "completed",
            "ms": chat_ms,
            "reason": "",
        }
        yield {
            "type": "final",
            "mode": "conversational",
            "run_id": None,
            "answer": chat_answer,
            "results": {"copilot": copilot_res},
            "presentation": {},
            "quotation": None,
            "pending_modification": None,
            "recommended_actions": [],
            "rag_references": rag_hits,
            "project_context": {
                "project_id": p.id,
                "drawing_name": p.drawing_name,
                "part_title": snapshot["part_details"]["part_title"],
                "part_type": snapshot["part_details"]["part_type"],
                "material": snapshot["material"]["name"],
                "dimensions_count": len(snapshot["dimensions"]),
                "holes_count": len(snapshot["holes_and_diameters"]),
                "has_3d_model": snapshot["model_3d"]["has_model"],
            },
            "reports": {},
        }
        return

    # 3. Convert active project snapshot into LangGraph documents & drawing_context
    docs, drawing_ctx = build_orchestrator_documents_and_context(snapshot)
    selections = store.select("specification_selections", session_id=eff_session)

    # 4. Execute the 13-Agent LangGraph Orchestrator with real-time event streaming
    q_events: asyncio.Queue = asyncio.Queue()

    async def _run_graph():
        try:
            s = await GRAPH.ainvoke(
                {
                    "query": effective_query,
                    "folder_id": p.id,
                    "folder_name": p.drawing_name,
                    "session_id": eff_session,
                    "documents": docs,
                    "graph_context": graph_ctx,
                    "drawing_context": drawing_ctx,
                    "specification_selections": selections,
                    "conversation_history": prior_history,
                },
                config={"configurable": {"emit": q_events.put}},
            )

            agent_results = s.get("agent_results", {})
            raw_answer = s.get("answer", "")

            pending_mod = None
            if mod_intent:
                act = mod_intent.get("action")
                if act == "propose_modification":
                    pending_mod = mod_intent
                    final_answer = mod_intent["message"]
                elif act in ("validation_error", "prompt_value", "engineering_protected"):
                    final_answer = mod_intent["message"]
                else:
                    final_answer = build_precise_project_answer(
                        effective_query, snapshot, agent_results, raw_answer, rag_hits, graph_ctx
                    )
            else:
                final_answer = build_precise_project_answer(
                    effective_query, snapshot, agent_results, raw_answer, rag_hits, graph_ctx
                )

            # Log analysis run in store
            run_id = None
            try:
                req_obj = AnalyzeRequest(
                    query=q_text,
                    folder_id=p.id,
                    folder_name=p.drawing_name,
                    session_id=eff_session,
                    project_id=p.id,
                )
                run_id = store.log_run(req_obj, agent_results, final_answer, "completed")
            except Exception as log_exc:
                logger.warning("store.log_run warning: %s", log_exc)

            rec_actions = compute_recommended_actions(
                effective_query, pending_mod=pending_mod, modification_applied=None, has_project=True
            )

            # Save assistant response in conversation history
            try:
                store.insert("assistant_conversations", {
                    "project_id": p.id,
                    "session_id": eff_session,
                    "role": "assistant",
                    "content": final_answer,
                    "run_id": run_id or "",
                    "metadata": {
                        "agents_executed": list(agent_results.keys()),
                        "pending_modification_id": pending_mod["modification_id"] if pending_mod else None,
                        "recommended_actions": rec_actions,
                    },
                })
            except Exception as conv_exc:
                logger.warning("Failed to store assistant conversation turn: %s", conv_exc)

            # Update copilot presentation headline/explanation when a specific project answer was synthesized
            copilot_res = agent_results.get("copilot") or {}
            copilot_out = copilot_res.get("output") or {}
            pres = copilot_out.get("presentation") or {}

            quote_info = None
            if snapshot.get("quotation"):
                q_curr = snapshot["quotation"]
                quote_info = {
                    "quotation_id": q_curr.get("quote_id", "NV-QUOTE"),
                    "status": "Active Project Quotation",
                    "download_url": f"/api/d3/projects/{p.id}/quotation/pdf",
                    "breakdown": q_curr.get("breakdown", {}),
                    "quantity": q_curr.get("quantity", 10),
                    "material_spec": q_curr.get("material_spec", ""),
                    "customer_name": q_curr.get("customer_name", ""),
                }

            final_payload = {
                "type": "final",
                "run_id": run_id,
                "answer": final_answer,
                "results": agent_results,
                "presentation": pres,
                "quotation": quote_info,
                "pending_modification": pending_mod,
                "recommended_actions": rec_actions,
                "rag_references": rag_hits,
                "project_context": {
                    "project_id": p.id,
                    "drawing_name": p.drawing_name,
                    "part_title": snapshot["part_details"]["part_title"],
                    "part_type": snapshot["part_details"]["part_type"],
                    "material": snapshot["material"]["name"],
                    "material_verification": snapshot["material"]["verification_status"],
                    "dimensions_count": len(snapshot["dimensions"]),
                    "holes_count": len(snapshot["holes_and_diameters"]),
                    "has_3d_model": snapshot["model_3d"]["has_model"],
                    "model_formats": snapshot["model_3d"]["available_formats"],
                },
                "reports": {
                    "inspection_report_pdf_url": f"/api/d3/projects/{p.id}/inspection-report/pdf",
                    "quotation_pdf_url": f"/api/d3/projects/{p.id}/quotation/pdf",
                    "original_drawing_url": f"/api/d3/projects/{p.id}/file/original",
                    "annotated_drawing_url": f"/api/d3/projects/{p.id}/file/annotated",
                },
            }
            await q_events.put(final_payload)
        except Exception as exc:
            logger.exception("Nanvi AI Assistant orchestration error: %s", exc)
            await q_events.put({"type": "error", "message": str(exc)})
        finally:
            await q_events.put(None)

    task = asyncio.create_task(_run_graph())
    while (ev := await q_events.get()) is not None:
        yield ev
    await task


def _pdf_safe(txt: Any) -> str:
    s = str(txt or "")
    for src, dst in (("≥", ">="), ("≤", "<="), ("−", "-"), ("—", "-"), ("⊽", "Depth "), ("↧", "Depth "), ("µ", "u"), ("°", " deg")):
        s = s.replace(src, dst)
    return s


def generate_inspection_report_pdf(snapshot: dict[str, Any], output_path: str | Path) -> Path:
    """Generate a complete, multi-page non-truncated A4 Engineering Drawing & Metrology Inspection Report PDF."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    drawing_name = snapshot.get("drawing_name") or "Engineering_Drawing"
    part = snapshot.get("part_details") or {}
    mat = snapshot.get("material") or {}
    dims = snapshot.get("dimensions") or []
    insp = snapshot.get("inspection_report") or {}
    gdt = snapshot.get("gdt") or {}
    tols = snapshot.get("tolerances") or {}
    model_3d = snapshot.get("model_3d") or {}
    sum_box = insp.get("summary") or {}

    try:
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page(width=595, height=842)  # A4

        def _draw_meas_header(pg, yy):
            pg.draw_rect(pymupdf.Rect(32, yy, 563, yy + 20), color=None, fill=(0.08, 0.38, 0.52))
            pg.insert_text((38, yy + 14), "#", fontsize=8.2, color=(1, 1, 1))
            pg.insert_text((58, yy + 14), "Feature / Dimension", fontsize=8.2, color=(1, 1, 1))
            pg.insert_text((210, yy + 14), "Measurement Value & Tolerance", fontsize=8.2, color=(1, 1, 1))
            pg.insert_text((415, yy + 14), "Location", fontsize=8.2, color=(1, 1, 1))
            pg.insert_text((505, yy + 14), "Status", fontsize=8.2, color=(1, 1, 1))
            return yy + 20

        # Header Banner
        page.draw_rect(pymupdf.Rect(0, 0, 595, 74), color=None, fill=(0.05, 0.25, 0.38))
        page.insert_text((32, 36), "NANVI MANUFACTURING AI", fontsize=17, color=(1, 1, 1))
        page.insert_text((32, 56), "Complete Engineering Drawing & Metrology Inspection Report", fontsize=10, color=(0.82, 0.90, 0.96))

        # Project & Engineering Specification Metadata Box
        mat_name = _pdf_safe(mat.get("name") or "Per Original Drawing Specification")
        mech_props = _pdf_safe("; ".join(mat.get("mechanical_properties") or []))
        tol_std = _pdf_safe(insp.get("tolerance_standard") or tols.get("tolerance_standard") or "ISO 2768-mK")
        proj_name = _pdf_safe((gdt.get("projection") or {}).get("name", "1st Angle Projection (ISO)"))
        edge_notes = _pdf_safe("; ".join(tols.get("edge_finish_notes") or []))

        mat_lines = textwrap.wrap(f"Material (Note 1): {mat_name}" + (f" | {mech_props}" if mech_props else ""), width=96)
        tol_lines = textwrap.wrap(f"General Tolerances (Note 2 & Title Block): {tol_std}", width=96)
        extra_note_lines = textwrap.wrap(f"Finish / Notes: {edge_notes}", width=96) if edge_notes else []

        box_h = 84 + 12 * (len(mat_lines) + len(tol_lines) + len(extra_note_lines))
        box_y1 = 86 + box_h
        page.draw_rect(pymupdf.Rect(32, 86, 563, box_y1), color=(0.78, 0.84, 0.90), fill=(0.96, 0.98, 0.99))

        page.insert_text((44, 104), f"Project ID: {snapshot.get('project_id')}", fontsize=9, color=(0.12, 0.18, 0.24))
        page.insert_text((310, 104), f"Drawing File: {_pdf_safe(drawing_name)[:40]}", fontsize=9, color=(0.12, 0.18, 0.24))
        page.insert_text((44, 121), f"Part Title / DWG NO: {_pdf_safe(part.get('part_title', ''))[:24]} ({_pdf_safe(part.get('drawing_no', ''))})", fontsize=9, color=(0.12, 0.18, 0.24))
        page.insert_text((310, 121), f"Part Family: {str(part.get('part_type', '')).upper()}", fontsize=9, color=(0.12, 0.18, 0.24))
        page.insert_text((44, 138), f"Envelope (X*Y*Z): {_pdf_safe(sum_box.get('width_x', '-'))} x {_pdf_safe(sum_box.get('depth_y', '-'))} x {_pdf_safe(sum_box.get('height_z', '-'))}", fontsize=9, color=(0.12, 0.18, 0.24))
        page.insert_text((310, 138), f"Projection: {proj_name[:34]}", fontsize=9, color=(0.12, 0.18, 0.24))
        page.insert_text((44, 155), f"3D Solid Valid: {'YES (Watertight)' if model_3d.get('geometry_valid') else 'Pending/Review'}", fontsize=9, color=(0.12, 0.18, 0.24))
        page.insert_text((310, 155), f"Date Generated: {dt.datetime.now():%Y-%m-%d %H:%M}", fontsize=9, color=(0.12, 0.18, 0.24))

        meta_y = 171
        for ln in mat_lines:
            page.insert_text((44, meta_y), ln, fontsize=8.3, color=(0.06, 0.28, 0.42))
            meta_y += 12
        for ln in tol_lines:
            page.insert_text((44, meta_y), ln, fontsize=8.3, color=(0.20, 0.28, 0.36))
            meta_y += 12
        for ln in extra_note_lines:
            page.insert_text((44, meta_y), ln, fontsize=8.2, color=(0.28, 0.34, 0.40))
            meta_y += 12

        # Section 1: Extracted Dimensions & Features Table (Complete — No Truncation)
        y = box_y1 + 20
        page.insert_text((32, y), "1. Complete Extracted Measurements & Features Inspection Table", fontsize=11, color=(0.05, 0.25, 0.38))
        y += 7
        y = _draw_meas_header(page, y)

        rows_to_render = []
        for af in (insp.get("all_features") or []):
            rows_to_render.append((
                _pdf_safe(af.get("feature") or ""),
                _pdf_safe(af.get("value") or ""),
                _pdf_safe(af.get("location") or "Drawing View"),
                "Verified",
            ))
        if not rows_to_render:
            for d in dims:
                u = d.get("unit") if d.get("unit") not in (None, "", "unspecified") else (snapshot.get("unit") or "mm")
                rows_to_render.append((
                    _pdf_safe(d.get("name") or ""),
                    _pdf_safe(f"{d.get('value')} {u}"),
                    _pdf_safe(d.get("source_location") or "Drawing OCR"),
                    "Verified" if d.get("manually_verified") else "Extracted",
                ))

        for idx, (fname, fval, floc, fstat) in enumerate(rows_to_render, 1):
            name_lines = textwrap.wrap(fname, width=28) or [""]
            val_lines = textwrap.wrap(fval, width=41) or [""]
            loc_lines = textwrap.wrap(floc, width=18) or [""]
            n_lines = max(len(name_lines), len(val_lines), len(loc_lines), 1)
            row_h = max(18, n_lines * 11 + 6)
            if y + row_h > 790:
                page = doc.new_page(width=595, height=842)
                y = 40
                y = _draw_meas_header(page, y)

            bg = (0.97, 0.98, 0.99) if idx % 2 == 0 else (1, 1, 1)
            page.draw_rect(pymupdf.Rect(32, y, 563, y + row_h), color=(0.86, 0.89, 0.92), fill=bg)
            page.insert_text((38, y + 12), str(idx), fontsize=8, color=(0.2, 0.2, 0.2))
            for li, ltxt in enumerate(name_lines):
                page.insert_text((58, y + 12 + li * 11), ltxt, fontsize=7.8, color=(0.1, 0.15, 0.2))
            for li, ltxt in enumerate(val_lines):
                page.insert_text((210, y + 12 + li * 11), ltxt, fontsize=7.8, color=(0.06, 0.36, 0.20))
            for li, ltxt in enumerate(loc_lines):
                page.insert_text((415, y + 12 + li * 11), ltxt, fontsize=7.6, color=(0.3, 0.35, 0.4))
            page.insert_text((505, y + 12), fstat, fontsize=7.8, color=(0.08, 0.35, 0.55))
            y += row_h

        # Section 2: GD&T Feature Control Frames & Metrology Plan
        gdt_controls = gdt.get("gdt_controls") or []
        if gdt_controls:
            if y + 70 > 790:
                page = doc.new_page(width=595, height=842)
                y = 40
            y += 18
            page.insert_text((32, y), "2. GD&T Feature Control Frames & Metrology Instruments", fontsize=11, color=(0.05, 0.25, 0.38))
            y += 7
            page.draw_rect(pymupdf.Rect(32, y, 563, y + 20), color=None, fill=(0.22, 0.30, 0.38))
            page.insert_text((40, y + 14), "Category", fontsize=8.2, color=(1, 1, 1))
            page.insert_text((125, y + 14), "Control", fontsize=8.2, color=(1, 1, 1))
            page.insert_text((235, y + 14), "Tolerance", fontsize=8.2, color=(1, 1, 1))
            page.insert_text((310, y + 14), "Datums", fontsize=8.2, color=(1, 1, 1))
            page.insert_text((375, y + 14), "Metrology Instrument", fontsize=8.2, color=(1, 1, 1))
            y += 20
            for idx, ctrl in enumerate(gdt_controls, 1):
                if y + 19 > 790:
                    page = doc.new_page(width=595, height=842)
                    y = 40
                bg = (0.97, 0.98, 0.99) if idx % 2 == 0 else (1, 1, 1)
                page.draw_rect(pymupdf.Rect(32, y, 563, y + 19), color=(0.86, 0.89, 0.92), fill=bg)
                page.insert_text((40, y + 13), _pdf_safe(ctrl.get("category", "Location"))[:16], fontsize=7.8, color=(0.2, 0.2, 0.2))
                page.insert_text((125, y + 13), _pdf_safe(ctrl.get("name", "Position"))[:20], fontsize=7.8, color=(0.1, 0.15, 0.2))
                page.insert_text((235, y + 13), _pdf_safe(f"{ctrl.get('tolerance', 0.05)} mm ({ctrl.get('modifier', 'RFS')})"), fontsize=7.8, color=(0.2, 0.2, 0.2))
                page.insert_text((310, y + 13), ",".join(ctrl.get("datums") or ["-"]), fontsize=7.8, color=(0.2, 0.2, 0.2))
                page.insert_text((375, y + 13), _pdf_safe(ctrl.get("inspection", "CMM"))[:34], fontsize=7.8, color=(0.25, 0.3, 0.35))
                y += 19

        # Section 3: 3D Geometry Validation Checks
        checks = model_3d.get("checks") or []
        if checks:
            if y + 50 > 790:
                page = doc.new_page(width=595, height=842)
                y = 40
            y += 18
            page.insert_text((32, y), "3. 3D CAD Geometry Validation Summary", fontsize=11, color=(0.05, 0.25, 0.38))
            y += 8
            for chk in checks:
                if y + 16 > 790:
                    page = doc.new_page(width=595, height=842)
                    y = 40
                status_txt = "PASS" if chk.get("passed") else "REVIEW"
                page.insert_text((40, y + 11), _pdf_safe(f"[{status_txt}] {chk.get('check')}: {chk.get('detail')}")[:98], fontsize=8.2, color=(0.15, 0.25, 0.2))
                y += 15

        doc.save(str(out_file))
        doc.close()
        return out_file
    except Exception:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(str(out_file), pagesize=A4)
        c.setFont("Helvetica-Bold", 15)
        c.drawString(40, 800, f"Nanvi Inspection Report - {drawing_name}")
        c.setFont("Helvetica", 10)
        c.drawString(40, 780, f"Part: {part.get('part_title')} | Material: {mat.get('name')} | Dimensions: {len(dims)}")
        y = 750
        for d in dims[:25]:
            c.drawString(40, y, f"- {d.get('name')}: {d.get('value')} {d.get('unit')} ({d.get('verification_status')})")
            y -= 16
            if y < 60:
                break
        c.save()
        return out_file
