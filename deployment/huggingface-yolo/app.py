"""Nanvi Manufacturing AI - Hugging Face YOLO GPU/CPU Inference Service.

Standalone FastAPI microservice providing accelerated YOLO inference for engineering
drawings, feature extraction, and bounding-box detection.
"""
import io
import time
import logging
from typing import Optional
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Header, HTTPException, Query, Form, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

try:
    import torch
except ImportError:
    torch = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from config import (
    PORT,
    HOST,
    NANVI_INFERENCE_API_KEY,
    DEFAULT_IMGSZ,
    DEFAULT_CONF,
    DEFAULT_IOU,
    MAX_IMAGE_SIZE_BYTES,
    get_device,
    resolve_model_path,
)

from contextlib import asynccontextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("nanvi-yolo-inference")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    try:
        load_model()
    except Exception as e:
        logger.error(f"Startup model load deferred: {e}")
    yield


app = FastAPI(
    title="Nanvi Manufacturing AI - YOLO GPU Inference Service",
    description="Dedicated GPU-accelerated YOLO inference service for Nanvi drawing analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for cross-origin integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
_model: Optional[YOLO] = None
_model_path: str = ""
_is_custom: bool = False
_device: str = "cpu"
_device_name: str = "CPU"


def _verify_auth(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    authorization: Optional[str] = Header(None, alias="Authorization"),
):
    """Authenticate incoming requests if NANVI_INFERENCE_API_KEY is configured."""
    if not NANVI_INFERENCE_API_KEY:
        return True  # No internal API key set; rely on private Space access control

    token = None
    if x_api_key:
        token = x_api_key.strip()
    elif authorization and authorization.startswith("Bearer "):
        token = authorization[7:].strip()

    if not token or token != NANVI_INFERENCE_API_KEY:
        logger.warning("Unauthorized inference request received.")
        raise HTTPException(status_code=401, detail="Invalid or missing Nanvi inference API key.")
    return True


def load_model(force_reload: bool = False):
    """Load or reload the YOLO model weights on the optimal device."""
    global _model, _model_path, _is_custom, _device, _device_name
    if _model is not None and not force_reload:
        return _model

    if YOLO is None:
        logger.warning("Ultralytics YOLO is not installed in the current environment.")
        return None

    _device, _device_name = get_device()
    resolved_path, _is_custom = resolve_model_path()
    _model_path = resolved_path

    logger.info(f"Loading YOLO weights from '{resolved_path}' on {_device_name} (custom={_is_custom})...")
    if not os.path.exists(resolved_path):
        logger.warning(f"Weights file '{resolved_path}' not found on disk. Deferring model initialization.")
        return None

    try:
        model = YOLO(resolved_path)
        # Move model to detected device
        if _device == "cuda":
            model.to("cuda")
        logger.info(f"Successfully loaded YOLO model with {len(model.names)} classes: {model.names}")
        _model = model
        return _model
    except Exception as e:
        logger.error(f"Failed to load YOLO model from '{resolved_path}': {e}", exc_info=True)
        return None


@app.get("/health")
def health():
    """Health check endpoint reporting GPU/CPU status and model state."""
    device, device_name = get_device()
    cuda_available = torch.cuda.is_available() if torch is not None else False
    cuda_device_count = torch.cuda.device_count() if (torch is not None and cuda_available) else 0

    return {
        "status": "healthy",
        "service": "nanvi-yolo-gpu-inference",
        "version": "1.0.0",
        "device": device,
        "device_name": device_name,
        "cuda_available": cuda_available,
        "cuda_device_count": cuda_device_count,
        "model_loaded": _model is not None,
        "model_path": Path(_model_path).name if _model_path else None,
        "is_custom_weights": _is_custom,
        "timestamp": time.time(),
    }


@app.get("/model-info")
def model_info(_: bool = Depends(_verify_auth)):
    """Retrieve detailed metadata about the active YOLO model and classes."""
    model = load_model()
    if model is None:
        return {
            "model_name": "none",
            "model_path": None,
            "is_custom_weights": False,
            "architecture": "Ultralytics YOLO",
            "classes": {},
            "num_classes": 0,
            "device": _device,
            "device_name": _device_name,
            "defaults": {
                "imgsz": DEFAULT_IMGSZ,
                "conf": DEFAULT_CONF,
                "iou": DEFAULT_IOU,
            },
        }

    names = getattr(model, "names", {})
    if isinstance(names, list):
        classes = {i: name for i, name in enumerate(names)}
    elif isinstance(names, dict):
        classes = {int(k): str(v) for k, v in names.items()}
    else:
        classes = {}

    return {
        "model_name": Path(_model_path).name if _model_path else "unknown",
        "model_path": _model_path,
        "is_custom_weights": _is_custom,
        "architecture": "Ultralytics YOLO",
        "classes": classes,
        "num_classes": len(classes),
        "device": _device,
        "device_name": _device_name,
        "defaults": {
            "imgsz": DEFAULT_IMGSZ,
            "conf": DEFAULT_CONF,
            "iou": DEFAULT_IOU,
        },
    }


@app.post("/reload-model")
def reload_model(_: bool = Depends(_verify_auth)):
    """Reload weights dynamically if a new model file has been placed in the models directory."""
    try:
        load_model(force_reload=True)
        return {
            "ok": True,
            "message": "Model reloaded successfully.",
            "model_path": _model_path,
            "is_custom_weights": _is_custom,
            "device": _device,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {e}")


@app.post("/predict")
def predict(
    file: Optional[UploadFile] = File(None),
    image: Optional[UploadFile] = File(None),
    conf: float = Query(DEFAULT_CONF, ge=0.01, le=1.0),
    iou: float = Query(DEFAULT_IOU, ge=0.01, le=1.0),
    imgsz: int = Query(DEFAULT_IMGSZ, ge=320, le=3840),
    _: bool = Depends(_verify_auth),
):
    """Execute YOLO detection on an uploaded engineering drawing image.
    
    Accepts image via form-data field 'file' or 'image'.
    Returns structured detections compatible with Nanvi drawing recognition pipeline.
    """
    upload = file or image
    if upload is None:
        raise HTTPException(status_code=400, detail="Missing required image file in form field 'file' or 'image'.")

    # Read image bytes and validate size
    try:
        if hasattr(upload, "file") and hasattr(upload.file, "read"):
            data = upload.file.read()
        elif hasattr(upload, "read"):
            data = upload.read()
        else:
            data = bytes(upload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {e}")

    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(data) > MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size ({MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} MB).",
        )

    # Decode image to numpy array
    try:
        img_arr = np.frombuffer(data, dtype=np.uint8)
        cv_img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        if cv_img is None:
            # Fallback to PIL decode for formats like TIFF or webp
            pil_img = Image.open(io.BytesIO(data)).convert("RGB")
            cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image format: {e}")

    h, w = cv_img.shape[:2]
    if h == 0 or w == 0:
        raise HTTPException(status_code=400, detail="Image has invalid dimensions (0 width or height).")

    # Ensure model is ready
    try:
        model = load_model()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference model unavailable: {e}")

    # Run inference
    t0 = time.perf_counter()
    try:
        results = model.predict(
            cv_img,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=_device,
            verbose=False,
        )
    except Exception as e:
        logger.error(f"Inference execution failed on {_device}: {e}", exc_info=True)
        # If CUDA crashed (e.g. out of VRAM), attempt CPU retry once
        if _device == "cuda":
            logger.warning("Retrying inference on CPU fallback...")
            try:
                results = model.predict(
                    cv_img,
                    imgsz=min(imgsz, 1280),
                    conf=conf,
                    iou=iou,
                    device="cpu",
                    verbose=False,
                )
            except Exception as cpu_err:
                raise HTTPException(status_code=500, detail=f"Inference failed on both GPU and CPU: {cpu_err}")
        else:
            raise HTTPException(status_code=500, detail=f"Inference execution error: {e}")

    inference_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Postprocess detections into exact format expected by Nanvi pipeline
    detections = []
    if results and len(results) > 0:
        r = results[0]
        boxes = getattr(r, "boxes", None)
        if boxes is not None:
            def _to_float(v):
                return float(v.item()) if hasattr(v, "item") else float(v)

            def _to_int(v):
                return int(v.item()) if hasattr(v, "item") else int(v)

            def _to_list(v):
                return v.tolist() if hasattr(v, "tolist") else list(v)

            for b in boxes:
                cls_raw = b.cls[0] if hasattr(b.cls, "__len__") else b.cls
                cls_id = _to_int(cls_raw)

                conf_raw = b.conf[0] if hasattr(b.conf, "__len__") else b.conf
                confidence = _to_float(conf_raw)

                box_raw = b.xyxy[0] if hasattr(b.xyxy, "__len__") else b.xyxy
                xyxy = _to_list(box_raw)

                cls_name = model.names.get(cls_id, str(cls_id)) if hasattr(model.names, "get") else model.names[cls_id]

                detections.append({
                    "class": str(cls_name),
                    "class_id": cls_id,
                    "conf": round(confidence, 4),
                    "box": [round(float(v), 2) for v in xyxy],  # [x1, y1, x2, y2]
                })

    return {
        "ok": True,
        "count": len(detections),
        "detections": detections,
        "image_size": [w, h],
        "inference_time_ms": inference_time_ms,
        "device": _device,
        "device_name": _device_name,
        "model": Path(_model_path).name if _model_path else "unknown",
        "is_custom_weights": _is_custom,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host=HOST, port=PORT, reload=False)
