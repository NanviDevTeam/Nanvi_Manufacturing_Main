"""Configuration and runtime environment for Nanvi YOLO GPU/CPU Inference Service on Hugging Face."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Server configuration (Hugging Face Spaces default port is 7860)
PORT = int(os.getenv("PORT", "7860"))
HOST = os.getenv("HOST", "0.0.0.0")

# Security / Authentication
NANVI_INFERENCE_API_KEY = os.getenv("NANVI_INFERENCE_API_KEY", "").strip()

# Model configuration
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "").strip()
DEFAULT_IMGSZ = int(os.getenv("DEFAULT_IMGSZ", "1280"))
DEFAULT_CONF = float(os.getenv("DEFAULT_CONF", "0.25"))
DEFAULT_IOU = float(os.getenv("DEFAULT_IOU", "0.45"))
MAX_IMAGE_SIZE_BYTES = int(os.getenv("MAX_IMAGE_SIZE_BYTES", str(50 * 1024 * 1024)))  # 50 MB


# Device detection (automatic CUDA / MPS / CPU)
def get_device() -> tuple[str, str]:
    """Detect available compute device and return (device_str, human_readable_name)."""
    try:
        import torch
        if torch.cuda.is_available():
            dev_name = torch.cuda.get_device_name(0)
            return "cuda", f"CUDA ({dev_name})"
        # Apple Silicon fallback for local testing
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps", "Apple Silicon MPS"
    except ImportError:
        pass
    return "cpu", "CPU"


def resolve_model_path() -> tuple[str, bool]:
    """Resolve the weights file to load.
    
    Returns (path_str, is_custom_weights).
    Candidate search order:
    1. YOLO_MODEL_PATH environment variable (if file exists)
    2. models/drawing_yolo.pt
    3. models/best.pt
    4. drawing_yolo.pt in root
    5. best.pt in root
    6. yolov8n.pt (fallback pre-trained base)
    """
    if YOLO_MODEL_PATH:
        p = Path(YOLO_MODEL_PATH)
        if p.is_file():
            return str(p), True
        rel_p = BASE_DIR / YOLO_MODEL_PATH
        if rel_p.is_file():
            return str(rel_p), True

    candidates = [
        BASE_DIR / "models" / "drawing_yolo.pt",
        BASE_DIR / "models" / "best.pt",
        BASE_DIR / "drawing_yolo.pt",
        BASE_DIR / "best.pt",
    ]
    for c in candidates:
        if c.is_file():
            return str(c), True

    # Fallback to yolov8n.pt to ensure service starts and passes health checks
    fallback = BASE_DIR / "yolov8n.pt"
    return str(fallback), False
