"""FastAPI routes for Step 10 — Measurement Calculation Engine & Traceable Metrology."""
from __future__ import annotations

from typing import Any
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_db, record_activity
from app.modules.drawing_to_3d.routes import _get, optional_authenticated_session, require_step_access
from . import exporters, service

router = APIRouter(prefix="/api/d3/metrology", tags=["metrology-step10"])


class CalculateBody(BaseModel):
    payload: dict[str, Any]


class InstrumentBody(BaseModel):
    instrument_code: str
    instrument_type: str = "vernier_caliper"
    make_model: str = ""
    serial_number: str = ""
    resolution: str = "0.01"
    measure_range: str = ""
    unit: str = "mm"
    calibration_due_date: str = ""
    calibration_status: str = "Calibrated"
    certificate_reference: str = ""
    default_uncertainty: str = "0.002"


class NcrUpdateBody(BaseModel):
    ncr_status: str | None = None
    ncr_disposition: str | None = None
    engineer_notes: str | None = None


def _actor(sess: dict | None) -> str:
    if isinstance(sess, dict):
        return str(sess.get("username") or sess.get("user_id") or "engineer")
    return "engineer"


@router.get("/instruments")
def get_instruments(sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 10)
    return {"instruments": service.list_instruments(db), "engine_version": service.ENGINE_VERSION}


@router.post("/instruments")
def save_instrument(body: InstrumentBody, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 10)
    try:
        inst = service.upsert_instrument(db, body.model_dump(), actor=_actor(sess))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    record_activity(
        db=db,
        sess=sess,
        category="Metrology",
        action="METROLOGY_INSTRUMENT_SAVE",
        status="success",
        summary=f"Saved metrology instrument {inst['instrument_code']} ({inst['calibration_status']})",
        details=inst,
    )
    return {"instrument": inst, "instruments": service.list_instruments(db)}


@router.post("/calculate/measurement")
def calculate_measurement(body: dict[str, Any], sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    """Stateless live preview calculation for any instrument + tolerance + uncertainty + decision rule."""
    require_step_access(sess, 10)
    try:
        return service.evaluate_measurement_payload(db, body)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.post("/calculate/tool")
def calculate_tool(body: dict[str, Any], sess: dict | None = Depends(optional_authenticated_session)):
    """Stateless calculator for CMM, Geometry, GD&T True Position, Unit Conversion, Uncertainty, and SPC."""
    require_step_access(sess, 10)
    try:
        return service.run_cmm_or_geometry_calc(body)
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@router.get("/projects/{pid}/workspace")
def get_project_workspace(pid: str, sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 10)
    proj = _get(db, pid, sess)
    return service.get_project_metrology_workspace(db, proj)


@router.post("/projects/{pid}/records")
def create_project_record(pid: str, body: dict[str, Any], sess: dict | None = Depends(optional_authenticated_session), db: Session = Depends(get_db)):
    require_step_access(sess, 10)
    proj = _get(db, pid, sess)
    try:
        res = service.save_measurement_record(db, proj, body, actor=_actor(sess))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    rec = res["record"]
    record_activity(
        db=db,
        sess=sess,
        category="Metrology",
        action="METROLOGY_RECORD_CREATE",
        project_id=proj.id,
        file_name=proj.drawing_name,
        status="success",
        summary=f"Logged measurement for {rec['feature_name']} (B{rec['balloon_number'] or '-'}): {rec['corrected_value']} {rec['unit']} -> {rec['conformity_status']}",
        details={"record_id": rec["id"], "conformity_status": rec["conformity_status"], "formula_id": rec["formula_id"]},
    )
    return res


@router.put("/projects/{pid}/records/{record_id}/ncr")
def update_record_ncr(
    pid: str,
    record_id: str,
    body: NcrUpdateBody,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, 10)
    proj = _get(db, pid, sess)
    try:
        rec = service.update_record_ncr(
            db,
            proj,
            record_id,
            ncr_status=body.ncr_status,
            ncr_disposition=body.ncr_disposition,
            engineer_notes=body.engineer_notes,
            actor=_actor(sess),
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc))
    return {"record": rec}


@router.delete("/projects/{pid}/records/{record_id}")
def delete_project_record(
    pid: str,
    record_id: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, 10)
    proj = _get(db, pid, sess)
    ok = service.delete_measurement_record(db, proj, record_id, actor=_actor(sess))
    if not ok:
        raise HTTPException(404, "Metrology record not found")
    return {"ok": True, "deleted_id": record_id}


@router.get("/projects/{pid}/export/{fmt}")
def export_project_report(
    pid: str,
    fmt: str,
    sess: dict | None = Depends(optional_authenticated_session),
    db: Session = Depends(get_db),
):
    require_step_access(sess, 10)
    proj = _get(db, pid, sess)
    ws = service.get_project_metrology_workspace(db, proj)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(proj.drawing_name or pid)).strip("_") or "metrology"
    f = (fmt or "xlsx").strip().lower()

    if f == "xlsx":
        data = exporters.export_metrology_excel(ws)
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="Nanvi_Metrology_{safe}.xlsx"'},
        )
    if f == "pdf":
        data = exporters.export_metrology_pdf(ws)
        return Response(
            content=data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="Nanvi_Metrology_{safe}.pdf"'},
        )
    if f == "csv":
        data = exporters.export_metrology_csv(ws)
        return Response(
            content=data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="Nanvi_Metrology_{safe}.csv"'},
        )
    if f == "json":
        import json
        data = json.dumps(ws, indent=2, default=str).encode("utf-8")
        return Response(
            content=data,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="Nanvi_Metrology_{safe}.json"'},
        )
    raise HTTPException(400, "Export format must be xlsx, pdf, csv, or json")
