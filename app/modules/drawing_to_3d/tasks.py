import time
import threading
import uuid
from typing import Dict, Any, List

_LOCK = threading.Lock()
UPLOAD_TASKS: Dict[str, Dict[str, Any]] = {}

CHECKPOINT_DEFS = [
    {
        "id": "1_upload",
        "name": "Drawing Ingestion & File Validation",
        "detail": "Validating file format, rasterizing vector sheets & loading high-res buffer...",
        "icon": "📁",
    },
    {
        "id": "2_preprocess",
        "name": "Clarity Enhancement & Deskew Alignment",
        "detail": "Applying adaptive contrast, sharpening faint lines & correcting drawing skew...",
        "icon": "🔍",
    },
    {
        "id": "3_zones",
        "name": "Zone Classification (Red Views & Yellow Notes)",
        "detail": "Isolating Red Drawing Views for 3D solid geometry & Yellow Notes for specifications...",
        "icon": "🔲",
    },
    {
        "id": "4_ocr",
        "name": "Precision OCR & Decimal Point Value Reading",
        "detail": "Reading all dimensions, tolerances, radii (R), diameters (Ø), and exact decimal point values (0.00)...",
        "icon": "🎯",
    },
    {
        "id": "5_recognition",
        "name": "Geometric Feature & Contour Recognition",
        "detail": "Detecting circular bores, stepped shafts, cylindrical hubs, flanges, and projection standard...",
        "icon": "⚙️",
    },
    {
        "id": "6_autobuild",
        "name": "Parametric 3D Solid CAD Reconstruction",
        "detail": "Solving 3D solid features with CadQuery, computing extrusion depths & validating manifold geometry...",
        "icon": "🧊",
    },
    {
        "id": "7_intelligence",
        "name": "Engineering GD&T & Manufacturing Quality Analysis",
        "detail": "ASME Y14.5 / ISO 1101 tolerances, 6-DOF datum constraints, cycle time & cost quotation...",
        "icon": "📐",
    },
]


def create_upload_task(filename: str, owner_user_id: str = "") -> str:
    task_id = "task_" + uuid.uuid4().hex[:12]
    now = time.time()
    with _LOCK:
        UPLOAD_TASKS[task_id] = {
            "id": task_id,
            "owner_user_id": owner_user_id,
            "filename": filename,
            "status": "pending",  # "pending", "running", "completed", "failed"
            "current_step": "1_upload",
            "progress_pct": 5,
            "start_time": now,
            "elapsed_s": 0.0,
            "error": None,
            "checkpoints": [
                {
                    "id": c["id"],
                    "name": c["name"],
                    "status": "pending",
                    "detail": c["detail"],
                    "icon": c["icon"],
                    "completed_detail": "",
                }
                for c in CHECKPOINT_DEFS
            ],
            "project": None,
        }
    return task_id


def update_task_checkpoint(task_id: str, step_id: str, status: str, detail: str = "", pct: int = 0):
    with _LOCK:
        t = UPLOAD_TASKS.get(task_id)
        if not t:
            return
        t["status"] = "running"
        t["current_step"] = step_id
        if pct > 0:
            t["progress_pct"] = max(t["progress_pct"], pct)
        t["elapsed_s"] = round(time.time() - t["start_time"], 1)
        for cp in t["checkpoints"]:
            if cp["id"] == step_id:
                cp["status"] = status
                if detail:
                    if status == "completed":
                        cp["completed_detail"] = detail
                    else:
                        cp["detail"] = detail
                break


def complete_upload_task(task_id: str, project_dict: dict):
    with _LOCK:
        t = UPLOAD_TASKS.get(task_id)
        if not t:
            return
        t["status"] = "completed"
        t["progress_pct"] = 100
        t["elapsed_s"] = round(time.time() - t["start_time"], 1)
        for cp in t["checkpoints"]:
            cp["status"] = "completed"
            if not cp.get("completed_detail"):
                cp["completed_detail"] = "Verified & completed."
        t["project"] = project_dict


def fail_upload_task(task_id: str, error_msg: str):
    with _LOCK:
        t = UPLOAD_TASKS.get(task_id)
        if not t:
            return
        t["status"] = "failed"
        t["error"] = error_msg
        t["elapsed_s"] = round(time.time() - t["start_time"], 1)
        for cp in t["checkpoints"]:
            if cp["status"] == "running":
                cp["status"] = "failed"
                cp["detail"] = f"Failed: {error_msg}"
                break


def get_upload_task(task_id: str) -> Dict[str, Any] | None:
    with _LOCK:
        t = UPLOAD_TASKS.get(task_id)
        if not t:
            return None
        # Return a copy with updated elapsed_s
        out = dict(t)
        if out["status"] in ("pending", "running"):
            out["elapsed_s"] = round(time.time() - out["start_time"], 1)
        return out
