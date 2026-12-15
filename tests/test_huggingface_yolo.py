"""Comprehensive tests for Hugging Face YOLO GPU Inference Service and Render Backend Integration."""
import sys
import io
import os
import asyncio
from pathlib import Path
import pytest
import numpy as np
import cv2
from fastapi import HTTPException, UploadFile

# Add project root and deployment directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_DEPLOY_DIR = PROJECT_ROOT / "deployment" / "huggingface-yolo"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Load Hugging Face deployment module dynamically to avoid package shadowing
import importlib.util

hf_config_spec = importlib.util.spec_from_file_location("hf_config", str(HF_DEPLOY_DIR / "config.py"))
hf_config = importlib.util.module_from_spec(hf_config_spec)
sys.modules["hf_config"] = hf_config
sys.modules["config"] = hf_config
hf_config_spec.loader.exec_module(hf_config)

hf_app_spec = importlib.util.spec_from_file_location("hf_yolo_app", str(HF_DEPLOY_DIR / "app.py"))
hf_yolo_app = importlib.util.module_from_spec(hf_app_spec)
sys.modules["hf_yolo_app"] = hf_yolo_app
hf_app_spec.loader.exec_module(hf_yolo_app)

# Import Render backend client and pipeline
from app.modules.drawing_to_3d.yolo_client import YoloInferenceClient, YoloInferenceError
from app.modules.drawing_to_3d import recognition
from app.main import health as main_health


@pytest.fixture
def sample_drawing_image():
    """Create a synthetic drawing image with a circle and rectangle."""
    img = np.ones((600, 800, 3), dtype=np.uint8) * 255
    cv2.rectangle(img, (50, 50), (750, 550), (0, 0, 0), 2)
    cv2.circle(img, (400, 300), 80, (0, 0, 0), 2)
    _, encoded = cv2.imencode(".png", img)
    return encoded.tobytes()


# ==============================================================================
# 1. Hugging Face Service Tests (/health, /model-info, device detection)
# ==============================================================================

def test_hf_health_endpoint():
    """Test GET /health returns expected fields and status."""
    data = hf_yolo_app.health()
    assert data["status"] == "healthy"
    assert data["service"] == "nanvi-yolo-gpu-inference"
    assert "device" in data
    assert "cuda_available" in data
    assert "model_loaded" in data


def test_hf_device_detection_and_cpu_fallback():
    """Test automatic device detection and CPU fallback support."""
    device, device_name = hf_config.get_device()
    assert device in ("cuda", "cpu", "mps")
    assert isinstance(device_name, str) and len(device_name) > 0


def test_hf_model_path_resolution():
    """Test that model weights resolve to either custom weights or valid base weights."""
    path_str, is_custom = hf_config.resolve_model_path()
    assert isinstance(path_str, str)
    assert path_str.endswith(".pt")


# ==============================================================================
# 2. Authentication Tests (X-API-Key and Bearer Tokens)
# ==============================================================================

def test_hf_auth_when_key_is_set(monkeypatch):
    """Test that requests are protected when NANVI_INFERENCE_API_KEY is configured."""
    test_key = "test_secret_api_key_12345"
    monkeypatch.setattr(hf_config, "NANVI_INFERENCE_API_KEY", test_key)
    monkeypatch.setattr(hf_yolo_app, "NANVI_INFERENCE_API_KEY", test_key)

    # 1. Request without key should raise HTTPException(401)
    with pytest.raises(HTTPException) as exc_none:
        hf_yolo_app._verify_auth(x_api_key=None, authorization=None)
    assert exc_none.value.status_code == 401

    # 2. Request with incorrect key should raise HTTPException(401)
    with pytest.raises(HTTPException) as exc_bad:
        hf_yolo_app._verify_auth(x_api_key="wrong_key", authorization=None)
    assert exc_bad.value.status_code == 401

    # 3. Request with valid X-API-Key header should succeed
    assert hf_yolo_app._verify_auth(x_api_key=test_key, authorization=None) is True

    # 4. Request with valid Authorization: Bearer should succeed
    assert hf_yolo_app._verify_auth(x_api_key=None, authorization=f"Bearer {test_key}") is True


def test_hf_auth_when_key_is_unset(monkeypatch):
    """When NANVI_INFERENCE_API_KEY is empty (relying on HF Space private access), access is allowed."""
    monkeypatch.setattr(hf_config, "NANVI_INFERENCE_API_KEY", "")
    monkeypatch.setattr(hf_yolo_app, "NANVI_INFERENCE_API_KEY", "")

    assert hf_yolo_app._verify_auth(x_api_key=None, authorization=None) is True
    info = hf_yolo_app.model_info()
    assert "classes" in info
    assert "architecture" in info


# ==============================================================================
# 3. Inference & Prediction Endpoint Tests
# ==============================================================================

class _MockTensor:
    def __init__(self, val):
        self._val = val
    def item(self):
        return self._val[0]
    def tolist(self):
        return self._val
    def __len__(self):
        return len(self._val)
    def __getitem__(self, idx):
        return self._val[idx]


class _MockBox:
    def __init__(self, cls_id, conf, xyxy):
        self.cls = _MockTensor([cls_id])
        self.conf = _MockTensor([conf])
        self.xyxy = _MockTensor([xyxy])


class _MockResult:
    def __init__(self):
        self.boxes = [
            _MockBox(0, 0.9412, [100.0, 50.0, 700.0, 500.0]),
            _MockBox(2, 0.8850, [350.0, 250.0, 450.0, 350.0]),
        ]


class _MockModel:
    names = {0: "view", 1: "dimension", 2: "hole"}
    def predict(self, *args, **kwargs):
        return [_MockResult()]


def test_hf_predict_valid_image(sample_drawing_image, monkeypatch):
    """Test POST /predict with valid drawing image."""
    monkeypatch.setattr(hf_config, "NANVI_INFERENCE_API_KEY", "")
    monkeypatch.setattr(hf_yolo_app, "NANVI_INFERENCE_API_KEY", "")
    monkeypatch.setattr(hf_yolo_app, "_model", _MockModel())
    monkeypatch.setattr(hf_yolo_app, "load_model", lambda *args, **kwargs: _MockModel())

    upload = UploadFile(filename="drawing.png", file=io.BytesIO(sample_drawing_image))
    res = hf_yolo_app.predict(file=upload, conf=0.25, iou=0.45, imgsz=640)

    assert res["ok"] is True
    assert "detections" in res
    assert len(res["detections"]) == 2
    assert res["detections"][0]["class"] == "view"
    assert res["detections"][0]["box"] == [100.0, 50.0, 700.0, 500.0]
    assert res["detections"][1]["class"] == "hole"
    assert res["image_size"] == [800, 600]
    assert "inference_time_ms" in res
    assert res["inference_time_ms"] >= 0


def test_hf_predict_invalid_images(monkeypatch):
    """Test POST /predict safely rejects empty, corrupted, or oversized files."""
    monkeypatch.setattr(hf_config, "NANVI_INFERENCE_API_KEY", "")
    monkeypatch.setattr(hf_yolo_app, "NANVI_INFERENCE_API_KEY", "")
    monkeypatch.setattr(hf_yolo_app, "load_model", lambda *args, **kwargs: _MockModel())

    # 1. Missing file parameter
    with pytest.raises(HTTPException) as exc_missing:
        hf_yolo_app.predict(file=None, image=None)
    assert exc_missing.value.status_code == 400

    # 2. Empty file
    empty_upload = UploadFile(filename="empty.png", file=io.BytesIO(b""))
    with pytest.raises(HTTPException) as exc_empty:
        hf_yolo_app.predict(file=empty_upload)
    assert exc_empty.value.status_code == 400
    assert "empty" in exc_empty.value.detail.lower()

    # 3. Corrupted non-image bytes
    corrupt_upload = UploadFile(filename="corrupt.png", file=io.BytesIO(b"not an image at all"))
    with pytest.raises(HTTPException) as exc_corrupt:
        hf_yolo_app.predict(file=corrupt_upload)
    assert exc_corrupt.value.status_code == 400
    assert "invalid" in exc_corrupt.value.detail.lower()

    # 4. Oversized file (> 50MB)
    monkeypatch.setattr(hf_yolo_app, "MAX_IMAGE_SIZE_BYTES", 100)
    big_upload = UploadFile(filename="big.png", file=io.BytesIO(b"x" * 200))
    with pytest.raises(HTTPException) as exc_big:
        hf_yolo_app.predict(file=big_upload)
    assert exc_big.value.status_code == 413


# ==============================================================================
# 4. Render Backend YoloInferenceClient Tests
# ==============================================================================

def test_yolo_client_unconfigured():
    """Test client behavior when YOLO_INFERENCE_URL is not set."""
    client = YoloInferenceClient(base_url="")
    assert client.is_configured() is False
    status = client.health_check()
    assert status["configured"] is False
    assert status["status"] == "unconfigured"

    # Calling detect when unconfigured raises YoloInferenceError
    with pytest.raises(YoloInferenceError) as exc_info:
        client.detect(np.zeros((100, 100), dtype=np.uint8))
    assert "not configured" in str(exc_info.value).lower()


def test_yolo_client_connection_failure():
    """Test client returns clean unreachable status when host cannot be reached."""
    client = YoloInferenceClient(base_url="http://127.0.0.1:59999", timeout=0.5)
    assert client.is_configured() is True
    status = client.health_check()
    assert status["configured"] is True
    assert status["status"] in ("unreachable", "exception")


def test_yolo_client_headers_generation():
    """Test client generates correct Hugging Face Bearer and Nanvi API key headers."""
    client = YoloInferenceClient(
        base_url="https://fake-space.hf.space",
        hf_token="hf_dummy_token_999",
        api_key="nanvi_secret_key_888",
    )
    headers = client._build_headers()
    assert headers["Authorization"] == "Bearer hf_dummy_token_999"
    assert headers["X-API-Key"] == "nanvi_secret_key_888"


# ==============================================================================
# 5. Render Backend Main App Health Integration Test
# ==============================================================================

def test_main_app_health_yolo_field():
    """Test that the main Render FastAPI app reports YOLO inference status in /api/health."""
    data = main_health()
    assert data["status"] == "ok"
    assert "yolo_inference" in data
    assert "yolo_remote_configured" in data
    assert data["yolo_inference"] in ("huggingface-gpu", "local-opencv")


def test_recognition_pipeline_fallback():
    """Test that recognition.recognise continues to work cleanly with or without YOLO."""
    gray = np.ones((500, 500), dtype=np.uint8) * 255
    cv2.circle(gray, (250, 250), 50, 0, 2)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)

    res = recognition.recognise(gray, binary)
    assert "circles" in res
    assert "rectangles" in res
    assert "views" in res
    assert "ml_detections" in res
    assert "ml_status" in res
    assert isinstance(res["ml_detections"], list)


def test_recognition_reports_hf_error_explicitly(monkeypatch):
    """When YOLO_INFERENCE_URL is set but unreachable, recognition surfaces ml_status='error' & ml_error."""
    monkeypatch.setenv("YOLO_INFERENCE_URL", "http://127.0.0.1:59999")
    monkeypatch.setenv("YOLO_INFERENCE_TIMEOUT", "0.5")

    gray = np.ones((300, 300), dtype=np.uint8) * 255
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)

    res = recognition.recognise(gray, binary)
    assert res["ml_source"] == "huggingface"
    assert res["ml_status"] == "error"
    assert res["ml_error"] is not None
    assert "127.0.0.1:59999" in res["ml_error"] or "connect" in res["ml_error"].lower()


def test_d3_yolo_health_route(monkeypatch):
    """Verify /api/d3/yolo/health never exposes secrets."""
    from app.modules.drawing_to_3d.routes import yolo_remote_health
    monkeypatch.setenv("YOLO_INFERENCE_URL", "")
    monkeypatch.setenv("HF_TOKEN", "hf_should_not_appear")
    monkeypatch.setenv("NANVI_INFERENCE_API_KEY", "secret_should_not_appear")
    status = yolo_remote_health()
    assert status["configured"] is False
    assert "hf_should_not_appear" not in str(status)
    assert "secret_should_not_appear" not in str(status)
