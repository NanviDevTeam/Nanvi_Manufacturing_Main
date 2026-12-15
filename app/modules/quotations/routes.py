"""FastAPI REST routes for Multi-Format Manufacturing Quotation Automation."""
from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from sqlalchemy.orm import Session

from app.db import DrawingProject, get_db, record_activity
from app.modules.drawing_to_3d.routes import optional_authenticated_session, require_step_access
from .branding import (
    delete_branding_asset,
    get_branding_asset_path,
    list_branding_assets,
    save_branding_asset,
    set_default_branding_asset,
)
from .exporters import export_quotation_excel, export_quotation_pdf
from .prefill import extract_diagram_prefill
from .schemas import (
    CalculateRequest,
    MasterDataItemBody,
    SaveQuotationRequest,
    UpdateQuotationRequest,
)
from .store import MASTER_CATEGORIES, QuotationStore
from .templates.registry import calculate_for_format, get_format_meta, get_starter_inputs, list_formats

router = APIRouter(prefix="/api/quotations-v2", tags=["quotations-v2"])
store = QuotationStore()


def _safe_filename(text: str, fallback: str = "Quotation") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (text or "").strip()).strip("_")
    return cleaned or fallback


def _check_quote_owner(rec: dict[str, Any], sess: dict | None) -> None:
    owner = (rec.get("owner_user_id") or "").strip()
    if sess:
        if owner != sess.get("user_id"):
            raise HTTPException(403, "Access denied: this quotation belongs to another user workspace.")
    else:
        if owner:
            raise HTTPException(403, "Authentication required to access this user quotation.")


@router.get("/templates")
def api_list_templates(sess: dict | None = Depends(optional_authenticated_session)):
    """Return all 5 quotation format templates and their status."""
    require_step_access(sess, 7)
    return {"templates": list_formats()}


@router.get("/templates/{format_id}/starter")
def api_get_starter(format_id: str, preset: str = Query("blank"), sess: dict | None = Depends(optional_authenticated_session)):
    """Return starter inputs and initial calculation for a quotation template."""
    require_step_access(sess, 7)
    meta = get_format_meta(format_id)
    if not meta:
        raise HTTPException(404, f"Unknown quotation format: {format_id}")
    if meta["status"] != "active":
        raise HTTPException(400, f"{meta['code']} is awaiting its reference template.")
    inputs = get_starter_inputs(format_id, preset=preset)
    result = calculate_for_format(format_id, inputs)
    return {"format": meta, "inputs": inputs, "result": result}


@router.post("/calculate")
def api_calculate_quotation(body: CalculateRequest, sess: dict | None = Depends(optional_authenticated_session)):
    """Calculate quotation costs live for the specified format and inputs."""
    require_step_access(sess, 7)
    meta = get_format_meta(body.format_id)
    if not meta:
        raise HTTPException(404, f"Unknown quotation format: {body.format_id}")
    if meta["status"] != "active":
        raise HTTPException(400, f"{meta['code']} is awaiting its reference template.")
    try:
        result = calculate_for_format(body.format_id, body.inputs)
        return {"format": meta, "result": result}
    except Exception as exc:
        raise HTTPException(422, f"Invalid quotation inputs: {exc}") from exc


@router.post("/export/excel")
def api_export_live_excel(body: CalculateRequest, sess: dict | None = Depends(optional_authenticated_session)):
    """Generate and download an Excel workbook directly from live inputs."""
    require_step_access(sess, 7)
    meta = get_format_meta(body.format_id)
    if not meta or meta["status"] != "active":
        raise HTTPException(400, f"Excel export is not configured for {body.format_id}.")
    try:
        result = calculate_for_format(body.format_id, body.inputs)
        xlsx_bytes = export_quotation_excel(body.format_id, result, raw_inputs=body.inputs)
    except Exception as exc:
        raise HTTPException(422, f"Excel export failed: {exc}") from exc
    hdr = result.get("header") or {}
    prefix = body.format_id.upper() if body.format_id != "format_01" else "GUIC"
    fname = _safe_filename(f"{prefix}_{hdr.get('part_number') or hdr.get('part_name') or 'Quotation'}") + ".xlsx"
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.post("/export/pdf")
def api_export_live_pdf(body: CalculateRequest, sess: dict | None = Depends(optional_authenticated_session)):
    """Generate and download a PDF quotation directly from live inputs."""
    require_step_access(sess, 7)
    meta = get_format_meta(body.format_id)
    if not meta or meta["status"] != "active":
        raise HTTPException(400, f"PDF export is not configured for {body.format_id}.")
    try:
        result = calculate_for_format(body.format_id, body.inputs)
        pdf_bytes = export_quotation_pdf(body.format_id, result)
    except Exception as exc:
        raise HTTPException(422, f"PDF export failed: {exc}") from exc
    hdr = result.get("header") or {}
    prefix = body.format_id.upper() if body.format_id != "format_01" else "GUIC"
    fname = _safe_filename(f"{prefix}_{hdr.get('part_number') or hdr.get('part_name') or 'Quotation'}") + ".pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ── Saved Quotations & Drafts ─────────────────────────────────────────────────
@router.get("/records")
def api_list_quotations(
    status: str | None = Query(None),
    format_id: str | None = Query(None),
    search: str | None = Query(None),
    project_id: str | None = Query(None),
    date_from: str | None = Query(None),
    date_to: str | None = Query(None),
    sess: dict | None = Depends(optional_authenticated_session),
):
    require_step_access(sess, 7)
    owner_filter = sess["user_id"] if sess else ""
    items = store.list_quotations(
        status=status,
        format_id=format_id,
        search=search,
        project_id=project_id,
        owner_user_id=owner_filter,
        date_from=date_from,
        date_to=date_to,
    )
    return {"records": items, "count": len(items)}


@router.post("/records")
def api_create_quotation(body: SaveQuotationRequest, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    meta = get_format_meta(body.format_id)
    if not meta or meta["status"] != "active":
        raise HTTPException(400, f"Unsupported or pending format: {body.format_id}")
    try:
        result = calculate_for_format(body.format_id, body.inputs)
    except Exception as exc:
        raise HTTPException(422, f"Validation error: {exc}") from exc
    rec = store.create_quotation(
        format_id=body.format_id,
        format_name=meta["name"],
        status=body.status,
        project_id=body.project_id,
        title=body.title,
        inputs=body.inputs,
        result=result,
        change_summary=body.change_summary or f"Saved as {body.status}",
        owner_user_id=sess["user_id"] if sess else "",
    )
    record_activity(
        sess=sess,
        category="Quotation",
        action="QUOTATION_CREATED",
        project_id=body.project_id or "",
        file_name=rec.get("quote_number") or rec.get("id") or body.format_id,
        status="success",
        summary=f"Created quotation {rec.get('quote_number')} ({meta['name']}, {body.status})",
        details={"quotation_id": rec.get("id"), "quote_number": rec.get("quote_number"), "format": body.format_id, "totals": (result or {}).get("totals")},
    )
    return rec


@router.get("/records/{qid}")
def api_get_quotation(qid: str, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    rec = store.get_quotation(qid)
    if not rec:
        raise HTTPException(404, "Quotation not found")
    _check_quote_owner(rec, sess)
    return rec


@router.put("/records/{qid}")
def api_update_quotation(qid: str, body: UpdateQuotationRequest, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    existing = store.get_quotation(qid)
    if not existing:
        raise HTTPException(404, "Quotation not found")
    _check_quote_owner(existing, sess)
    inputs = body.inputs if body.inputs is not None else existing["inputs"]
    try:
        result = calculate_for_format(existing["format_id"], inputs)
    except Exception as exc:
        raise HTTPException(422, f"Validation error: {exc}") from exc
    updated = store.update_quotation(
        qid,
        status=body.status,
        title=body.title,
        inputs=inputs,
        result=result,
        change_summary=body.change_summary,
    )
    record_activity(
        sess=sess,
        category="Quotation",
        action="QUOTATION_UPDATED",
        project_id=existing.get("project_id") or "",
        file_name=existing.get("quote_number") or qid,
        status="success",
        summary=f"Updated quotation {existing.get('quote_number')} ({body.change_summary or body.status or 'edit'})",
        details={"quotation_id": qid, "status": body.status, "totals": (result or {}).get("totals")},
    )
    return updated


@router.post("/records/{qid}/duplicate")
def api_duplicate_quotation(qid: str, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    existing = store.get_quotation(qid)
    if not existing:
        raise HTTPException(404, "Quotation not found")
    _check_quote_owner(existing, sess)
    dup = store.duplicate_quotation(qid, owner_user_id=sess["user_id"] if sess else "")
    if not dup:
        raise HTTPException(404, "Quotation not found")
    return dup


@router.delete("/records/{qid}")
def api_delete_quotation(qid: str, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    existing = store.get_quotation(qid)
    if not existing:
        raise HTTPException(404, "Quotation not found")
    _check_quote_owner(existing, sess)
    ok = store.delete_quotation(qid)
    if not ok:
        raise HTTPException(404, "Quotation not found")
    return {"deleted": True, "id": qid}


@router.get("/records/{qid}/export/excel")
def api_export_saved_excel(qid: str, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    rec = store.get_quotation(qid)
    if not rec:
        raise HTTPException(404, "Quotation not found")
    _check_quote_owner(rec, sess)
    xlsx_bytes = export_quotation_excel(rec["format_id"], rec["result"], raw_inputs=rec["inputs"])
    fname = _safe_filename(f"{rec['quote_number']}_{rec.get('part_number') or rec.get('part_name')}") + ".xlsx"
    record_activity(
        sess=sess,
        category="Quotation",
        action="QUOTATION_EXPORT_EXCEL",
        project_id=rec.get("project_id") or "",
        file_name=fname,
        status="success",
        summary=f"Exported quotation Excel '{fname}'",
        details={"quotation_id": qid, "quote_number": rec.get("quote_number")},
    )
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.get("/records/{qid}/export/pdf")
def api_export_saved_pdf(qid: str, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    rec = store.get_quotation(qid)
    if not rec:
        raise HTTPException(404, "Quotation not found")
    _check_quote_owner(rec, sess)
    pdf_bytes = export_quotation_pdf(rec["format_id"], rec["result"])
    fname = _safe_filename(f"{rec['quote_number']}_{rec.get('part_number') or rec.get('part_name')}") + ".pdf"
    record_activity(
        sess=sess,
        category="Quotation",
        action="QUOTATION_EXPORT_PDF",
        project_id=rec.get("project_id") or "",
        file_name=fname,
        status="success",
        summary=f"Exported quotation PDF '{fname}'",
        details={"quotation_id": qid, "quote_number": rec.get("quote_number")},
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


# ── Master Data Management ────────────────────────────────────────────────────
@router.get("/master-data")
def api_list_master_data(category: str | None = Query(None), sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    try:
        return {"master_data": store.list_master_data(category)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/master-data/{category}")
def api_upsert_master_data(category: str, body: MasterDataItemBody, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    if category not in MASTER_CATEGORIES:
        raise HTTPException(400, f"Invalid category: {category}")
    return store.upsert_master_data(category, body.name.strip(), body.data, item_id=body.id)


@router.delete("/master-data/{category}/{item_id}")
def api_delete_master_data(category: str, item_id: str, sess: dict | None = Depends(optional_authenticated_session)):
    require_step_access(sess, 7)
    if category not in MASTER_CATEGORIES:
        raise HTTPException(400, f"Invalid category: {category}")
    ok = store.delete_master_data(category, item_id)
    if not ok:
        raise HTTPException(404, "Master data item not found")
    return {"deleted": True, "id": item_id}


# ── Drawing Project Prefill Helper ────────────────────────────────────────────
@router.get("/project-prefill/{pid}")
def api_project_prefill(pid: str, format_id: str = Query("format_01"), sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Extract part name, number, material, weight, and envelope dimensions from a Nanvi DrawingProject."""
    require_step_access(sess, 7)
    p = db.get(DrawingProject, pid)
    if not p:
        raise HTTPException(404, "Project not found")
    owner = (p.owner_user_id or "").strip()
    if sess and owner != sess["user_id"]:
        raise HTTPException(403, "Access denied: this project belongs to another user workspace.")
    if not sess and owner:
        raise HTTPException(403, "Authentication required to access this project.")
    meta = get_format_meta(format_id)
    if not meta or meta["status"] != "active":
        format_id = "format_01"
    extracted = extract_diagram_prefill(db, p, store, format_id=format_id)
    starter = extracted["inputs"]
    return {
        "project_id": p.id,
        "format_id": format_id,
        "drawing_name": p.drawing_name,
        "extracted_summary": extracted["extracted_summary"],
        "inputs": starter,
        "result": calculate_for_format(format_id, starter),
    }


# ── Branding Assets (Company Logos & Digital Signatures) ──────────────────────
@router.get("/branding")
def api_list_branding(kind: str | None = Query(None)):
    return {"assets": list_branding_assets(kind=kind)}


@router.post("/branding")
async def api_upload_branding(
    file: UploadFile = File(...),
    kind: str = Form("logo"),
    label: str = Form(""),
    is_default: bool = Form(True),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "Uploaded file is empty")
    try:
        asset = save_branding_asset(
            kind=kind,
            label=label or (file.filename or kind),
            raw_bytes=raw,
            is_default=is_default,
        )
        return asset
    except Exception as exc:
        raise HTTPException(400, f"Invalid image file: {exc}") from exc


@router.get("/branding/{asset_id}/image")
def api_get_branding_image(asset_id: str):
    path = get_branding_asset_path(asset_id)
    if not path:
        raise HTTPException(404, "Asset not found")
    return FileResponse(path, media_type="image/png")


@router.post("/branding/{asset_id}/default")
def api_set_default_branding(asset_id: str):
    item = set_default_branding_asset(asset_id)
    if not item:
        raise HTTPException(404, "Asset not found")
    return item


@router.delete("/branding/{asset_id}")
def api_delete_branding(asset_id: str):
    if not delete_branding_asset(asset_id):
        raise HTTPException(404, "Asset not found")
    return {"deleted": True, "id": asset_id}
