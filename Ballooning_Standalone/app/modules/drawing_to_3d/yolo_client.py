"""Client for communicating with the external Hugging Face YOLO GPU/CPU Inference Service.

Offloads compute-intensive YOLO feature detection from the Render backend to
a dedicated private Hugging Face Docker Space.
"""
import os
import time
import hashlib
import logging
from typing import Optional, Any
from pathlib import Path

import cv2
import numpy as np
import httpx
from dotenv import load_dotenv
from app.drawing_data_policy import DRAWING_DATA_LOCAL_ONLY

# Ensure .env variables are loaded before inspecting YOLO_INFERENCE_URL / HF_TOKEN
_ROOT = Path(__file__).resolve().parent.parent.parent.parent
for _env_file in (_ROOT / ".env", _ROOT.parent / ".env"):
    if _env_file.exists():
        load_dotenv(_env_file, override=False)

logger = logging.getLogger("nanvi.yolo_client")


class YoloInferenceError(Exception):
    """Raised when remote YOLO inference fails or returns an error response."""
    def __init__(self, message: str, status_code: Optional[int] = None, details: Optional[dict] = None):
        super().__init__(message)
        self.status_code = status_code
        self.details = details or {}


class YoloInferenceClient:
    """HTTP client for the Nanvi Hugging Face YOLO Inference Service."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        hf_token: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        self._explicit_base_url = base_url is not None
        raw_url = base_url if base_url is not None else os.getenv("YOLO_INFERENCE_URL", "").strip()
        self.base_url = raw_url.rstrip("/") if raw_url else ""

        self._explicit_hf_token = hf_token is not None
        self.hf_token = hf_token if hf_token is not None else os.getenv("HF_TOKEN", "").strip()

        self._explicit_api_key = api_key is not None
        self.api_key = api_key if api_key is not None else os.getenv("NANVI_INFERENCE_API_KEY", "").strip()

        self._explicit_timeout = timeout is not None
        try:
            self.timeout = float(timeout if timeout is not None else os.getenv("YOLO_INFERENCE_TIMEOUT", "30.0"))
        except (ValueError, TypeError):
            self.timeout = 30.0

        # In-memory cache keyed by (sha256, conf, iou, imgsz) to avoid duplicate remote requests
        self._cache_key: Optional[tuple[str, float, float, int]] = None
        self._cache_detections: Optional[list[dict[str, Any]]] = None

    def _refresh_env(self):
        """Sync non-explicit settings from current environment variables."""
        if not self._explicit_base_url:
            raw_url = os.getenv("YOLO_INFERENCE_URL", "").strip()
            self.base_url = raw_url.rstrip("/") if raw_url else ""
        if not self._explicit_hf_token:
            self.hf_token = os.getenv("HF_TOKEN", "").strip()
        if not self._explicit_api_key:
            self.api_key = os.getenv("NANVI_INFERENCE_API_KEY", "").strip()
        if not self._explicit_timeout:
            try:
                self.timeout = float(os.getenv("YOLO_INFERENCE_TIMEOUT", "30.0"))
            except (ValueError, TypeError):
                self.timeout = 30.0

    def is_configured(self) -> bool:
        """Return True if remote YOLO inference URL is set."""
        self._refresh_env()
        return bool(self.base_url)

    def _build_headers(self) -> dict[str, str]:
        self._refresh_env()
        headers = {}
        # HF Private Space proxy authentication
        if self.hf_token:
            headers["Authorization"] = f"Bearer {self.hf_token}"
        # Nanvi service internal API key
        if self.api_key:
            headers["X-API-Key"] = self.api_key
        return headers

    def health_check(self) -> dict[str, Any]:
        """Query the remote inference service /health endpoint."""
        if not self.is_configured():
            return {
                "configured": False,
                "status": "unconfigured",
                "message": "YOLO_INFERENCE_URL environment variable is not set.",
            }
        if DRAWING_DATA_LOCAL_ONLY:
            return {
                "configured": True,
                "status": "disabled_local_only",
                "message": "Remote drawing inference is disabled by the local-only data policy.",
            }

        url = f"{self.base_url}/health"
        headers = self._build_headers()

        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(url, headers=headers)
                if res.status_code == 200:
                    data = res.json()
                    data["configured"] = True
                    return data
                elif res.status_code in (401, 403):
                    return {
                        "configured": True,
                        "status": "auth_error",
                        "status_code": res.status_code,
                        "message": "Authentication failed. Check HF_TOKEN and NANVI_INFERENCE_API_KEY.",
                    }
                elif res.status_code == 503:
                    return {
                        "configured": True,
                        "status": "starting",
                        "status_code": 503,
                        "message": "Hugging Face Space is currently waking up or starting.",
                    }
                else:
                    return {
                        "configured": True,
                        "status": "error",
                        "status_code": res.status_code,
                        "message": f"Unexpected health check response: HTTP {res.status_code}",
                    }
        except httpx.ConnectError as ce:
            logger.warning(f"Could not connect to YOLO inference service at {url}: {ce}")
            return {
                "configured": True,
                "status": "unreachable",
                "message": f"Connection error: could not reach {self.base_url}.",
            }
        except httpx.TimeoutException:
            logger.warning(f"Health check timed out after {self.timeout}s to {url}")
            return {
                "configured": True,
                "status": "timeout",
                "message": f"Request timed out after {self.timeout} seconds.",
            }
        except Exception as e:
            logger.error(f"Health check exception for {url}: {e}")
            return {
                "configured": True,
                "status": "exception",
                "message": str(e),
            }

    def detect(
        self,
        image: np.ndarray | bytes | str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 1280,
        max_retries: int = 2,
    ) -> list[dict[str, Any]]:
        """Send an image to the remote Hugging Face YOLO inference service.
        
        Args:
            image: Image as numpy array (grayscale or BGR), raw bytes, or filesystem path.
            conf: Confidence threshold (0.01 to 1.0).
            iou: NMS IoU threshold.
            imgsz: Target inference image dimension.
            max_retries: Number of retries on 503 (Space cold-start/waking up).

        Returns:
            List of detection dicts: [{"class": str, "class_id": int, "conf": float, "box": [x1, y1, x2, y2]}]
        """
        if not self.is_configured():
            raise YoloInferenceError("YOLO_INFERENCE_URL is not configured.")
        if DRAWING_DATA_LOCAL_ONLY:
            raise YoloInferenceError(
                "Remote YOLO image submission is disabled by the local-only drawing data policy."
            )

        # Convert image input to PNG bytes
        img_bytes: bytes
        if isinstance(image, (str, Path)):
            with open(image, "rb") as f:
                img_bytes = f.read()
        elif isinstance(image, bytes):
            img_bytes = image
        elif isinstance(image, np.ndarray):
            # Encode numpy array into PNG in-memory
            success, encoded = cv2.imencode(".png", image)
            if not success:
                raise YoloInferenceError("Failed to encode image array into PNG format for transmission.")
            img_bytes = encoded.tobytes()
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")

        # Check cache to prevent duplicate remote calls for identical image + inference params
        img_digest = hashlib.sha256(img_bytes).hexdigest()
        cache_key = (img_digest, float(conf), float(iou), int(imgsz))
        if self._cache_key == cache_key and self._cache_detections is not None:
            logger.info("Reusing cached YOLO detection results for identical image in current session.")
            return self._cache_detections

        url = f"{self.base_url}/predict"
        headers = self._build_headers()
        params = {"conf": conf, "iou": iou, "imgsz": imgsz}

        last_err: Optional[Exception] = None
        for attempt in range(max_retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    files = {"file": ("drawing.png", img_bytes, "image/png")}
                    res = client.post(url, headers=headers, params=params, files=files)

                    if res.status_code == 200:
                        payload = res.json()
                        detections = payload.get("detections") or []
                        logger.info(
                            f"Remote YOLO inference successful: {len(detections)} detection(s) "
                            f"in {payload.get('inference_time_ms', 0)} ms on device '{payload.get('device', 'unknown')}'"
                        )
                        self._cache_key = cache_key
                        self._cache_detections = detections
                        return detections
                    elif res.status_code == 503 and attempt < max_retries:
                        logger.warning(f"Hugging Face Space waking up (HTTP 503). Retrying in 2.5s (attempt {attempt + 1}/{max_retries})...")
                        time.sleep(2.5)
                        continue
                    elif res.status_code in (401, 403):
                        raise YoloInferenceError(
                            "Authentication failed for remote YOLO service. Please verify HF_TOKEN and NANVI_INFERENCE_API_KEY.",
                            status_code=res.status_code,
                        )
                    else:
                        detail = res.text[:200]
                        raise YoloInferenceError(
                            f"Remote YOLO service returned HTTP {res.status_code}: {detail}",
                            status_code=res.status_code,
                        )
            except httpx.TimeoutException as te:
                last_err = YoloInferenceError(f"Remote YOLO inference request timed out after {self.timeout}s: {te}")
            except httpx.ConnectError as ce:
                last_err = YoloInferenceError(f"Failed to connect to remote YOLO service at {self.base_url}: {ce}")
            except YoloInferenceError:
                raise
            except Exception as ex:
                last_err = YoloInferenceError(f"Unexpected error during remote YOLO inference: {ex}")

        if last_err:
            raise last_err
        raise YoloInferenceError("Remote inference failed after retries.")


# Global singleton instance initialized from environment
default_client = YoloInferenceClient()
