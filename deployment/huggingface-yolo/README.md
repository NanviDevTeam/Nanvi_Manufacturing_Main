---
title: Nanvi Manufacturing AI YOLO GPU Inference
emoji: 🏭
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Nanvi Manufacturing AI — YOLO GPU Inference Service

Dedicated microservice for GPU-accelerated YOLO drawing feature detection and measurement zoning. This service runs independently in a private Hugging Face Space (or Docker container) and offloads compute-heavy computer vision inference from the main Nanvi application on Render.

## Features

- **Automated Device Acceleration**: Uses NVIDIA CUDA when GPU hardware is attached; seamlessly falls back to CPU without crashes.
- **Full Nanvi Drawing Pipeline Compatibility**: Outputs bounding boxes, class names, class IDs, and confidence scores matching Nanvi's exact schema.
- **Zero-Cost Deployment Supported**: Runs on Hugging Face's 100% free CPU tier (2 vCPUs, 16 GB RAM) or dynamic ZeroGPU tiers, as well as dedicated GPU hardware (T4 / A10G).
- **Dual Layer Security**: Authenticates via Hugging Face Private Space access tokens and custom Nanvi Inference API keys.
- **Robust Model Management**: Automatically loads custom weights (`models/drawing_yolo.pt` or `models/best.pt`) with fallback to base weights for zero-downtime health monitoring.

## API Endpoints

### 1. Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "service": "nanvi-yolo-gpu-inference",
  "version": "1.0.0",
  "device": "cuda",
  "device_name": "CUDA (NVIDIA A10G)",
  "cuda_available": true,
  "cuda_device_count": 1,
  "model_loaded": true,
  "model_path": "drawing_yolo.pt",
  "is_custom_weights": true,
  "timestamp": 1732014000.12
}
```

### 2. Model Information
```http
GET /model-info
Headers:
  X-API-Key: <NANVI_INFERENCE_API_KEY>
```
**Response:**
```json
{
  "model_name": "drawing_yolo.pt",
  "model_path": "/home/user/app/models/drawing_yolo.pt",
  "is_custom_weights": true,
  "architecture": "Ultralytics YOLO",
  "classes": {
    "0": "view",
    "1": "dimension",
    "2": "hole",
    "3": "title_block"
  },
  "num_classes": 4,
  "device": "cuda",
  "device_name": "CUDA (NVIDIA A10G)",
  "defaults": {
    "imgsz": 1280,
    "conf": 0.25,
    "iou": 0.45
  }
}
```

### 3. Inference Prediction
```http
POST /predict?conf=0.25&iou=0.45&imgsz=1280
Headers:
  X-API-Key: <NANVI_INFERENCE_API_KEY>
Content-Type: multipart/form-data

file: [binary image file]
```
**Response:**
```json
{
  "ok": true,
  "count": 2,
  "detections": [
    {
      "class": "view",
      "class_id": 0,
      "conf": 0.9412,
      "box": [120.5, 45.0, 750.0, 610.2]
    },
    {
      "class": "hole",
      "class_id": 2,
      "conf": 0.8875,
      "box": [340.0, 210.5, 410.0, 280.5]
    }
  ],
  "image_size": [1920, 1080],
  "inference_time_ms": 28.45,
  "device": "cuda",
  "device_name": "CUDA (NVIDIA A10G)",
  "model": "drawing_yolo.pt",
  "is_custom_weights": true
}
```

## Local Development & Docker Testing

Build and run locally with Docker:

```bash
docker build -t nanvi-yolo-gpu .
docker run -p 7860:7860 -e NANVI_INFERENCE_API_KEY=my_secret_key nanvi-yolo-gpu
```

Test with curl:

```bash
curl http://localhost:7860/health
curl -X POST http://localhost:7860/predict \
  -H "X-API-Key: my_secret_key" \
  -F "file=@sample_drawing.png"
```
