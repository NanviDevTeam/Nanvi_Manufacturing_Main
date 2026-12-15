# Deploying Nanvi YOLO GPU Inference on Hugging Face Spaces

> [!CAUTION]
> **Data & Model Weights Policy (`docs/DATA_POLICY.md`)**: Internal trained weights derived from proprietary customer drawings must **stay internal** and must **NEVER** be copied into `deployment/`, baked into container images, referenced in `render.yaml`, or pushed/uploaded to external Hugging Face services. External Spaces may only run public upstream base checkpoints (`yolov8n.pt`) or explicitly sanitized/open synthetic weights.

This guide walks through deploying the dedicated **Nanvi YOLO Inference Microservice** on **Hugging Face Spaces** (Private Docker Space) and connecting it to your existing **Nanvi Manufacturing AI** application running on **Render**.

---

## 1. Zero-Cost ($0) vs. Paid Dedicated GPU Options

You can run this deployment at **$0 cost** or scale up to dedicated GPUs when higher throughput is needed.

| Tier | Cost | Hardware Specs | Use Case | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Free Tier (Recommended for $0)** | **$0 / month** | 2 vCPU, **16 GB RAM** | Production inference for small-to-medium volume | Unlike Render's 512 MB limit, 16 GB RAM runs PyTorch YOLO CPU inference smoothly in ~200–400 ms per drawing without crashing. |
| **ZeroGPU (Community)** | **$0 / month** | Dynamic NVIDIA A100 (40GB/80GB) | Periodic burst workloads | GPU allocated on-demand during inference turns. Requires public or selected Space types. |
| **T4 Small (Dedicated GPU)** | **~$0.60 / hour** (~$0.01/min) | 4 vCPU, 15 GB RAM, 1× NVIDIA T4 (16 GB VRAM) | Continuous low-latency industrial inference | Sub-30ms inference; can be paused or put on auto-sleep when inactive. |
| **A10G Small (Dedicated GPU)** | **~$1.05 / hour** | 4 vCPU, 15 GB RAM, 1× NVIDIA A10G (24 GB VRAM) | High-volume batch processing | Peak throughput for high-resolution 4K drawing sheets. |

> [!TIP]
> **Start at $0 Cost**: Deploy first on Hugging Face's **Free CPU (16 GB RAM)** tier. The code includes automatic device detection: if you decide later to upgrade your Space hardware to an NVIDIA T4 or A10G in the Space settings, the container will instantly switch to CUDA acceleration with **zero code changes or redeployments required**.

---

## 2. Step 1: Create a Hugging Face Account & Access Token

1. Go to [huggingface.co](https://huggingface.co) and sign up or log in.
2. Generate a Hugging Face Access Token:
   - Navigate to **Settings** → **Access Tokens** (`https://huggingface.co/settings/tokens`).
   - Click **Create New Token**.
   - Name: `nanvi-render-integration`.
   - Role: **Read** (allows Render to authenticate with your private Space).
   - Copy and save this token (e.g. `hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx`). This will be your `HF_TOKEN`.

---

## 3. Step 2: Create a Private Docker Space

1. Navigate to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Fill in Space details:
   - **Space name**: `nanvi-yolo-inference` (or your preferred name).
   - **License**: `mit` (or Proprietary).
   - **Space SDK**: Select **Docker** → **Blank**.
   - **Space hardware**:
     - For **$0 cost**: Select **CPU basic (2 vCPU · 16 GB RAM · Free)**.
     - For dedicated GPU: Select **T4 small** or **A10G small**.
   - **Visibility**: Select **Private** (ensures your weights and endpoints are not publicly accessible).
3. Click **Create Space**.

---

## 4. Step 3: Configure Space Secrets & Environment Variables

In your Hugging Face Space:
1. Click **Settings** (tab at the top right of the Space).
2. Scroll to the **Variables and secrets** section.
3. Click **New secret**:
   - **Name**: `NANVI_INFERENCE_API_KEY`
   - **Value**: Generate a secure random string (e.g. using `openssl rand -hex 24` or any password generator, such as `nanvi_sec_7894a81bc920fde`).
   - Click **Save**.
4. (Optional) If your custom weights file has a custom name, click **New variable**:
   - **Name**: `YOLO_MODEL_PATH`
   - **Value**: `models/drawing_yolo.pt` (or `models/best.pt`).

---

## 5. Step 4: Upload Deployment Files to the Space

You can push the deployment files to Hugging Face via Git or using the Web UI.

### Option A: Using Git CLI (Recommended)

Clone your new Hugging Face Space repository to a temporary location:

```bash
git clone https://huggingface.co/spaces/<your-username>/nanvi-yolo-inference
cd nanvi-yolo-inference
```

Copy the files from `deployment/huggingface-yolo/` into this cloned directory:

```bash
# Copy files
cp /path/to/Nanvi_Project/nanvi_drawing_to_3d/deployment/huggingface-yolo/Dockerfile .
cp /path/to/Nanvi_Project/nanvi_drawing_to_3d/deployment/huggingface-yolo/requirements.txt .
cp /path/to/Nanvi_Project/nanvi_drawing_to_3d/deployment/huggingface-yolo/app.py .
cp /path/to/Nanvi_Project/nanvi_drawing_to_3d/deployment/huggingface-yolo/config.py .
cp /path/to/Nanvi_Project/nanvi_drawing_to_3d/deployment/huggingface-yolo/README.md .
mkdir -p models
```

### Option B: Upload Weights Securely

Copy your trained YOLO weights (`best.pt` or `drawing_yolo.pt`) into the `models/` directory:

```bash
cp /path/to/your/trained/weights/best.pt models/drawing_yolo.pt
```

> [!NOTE]
> Hugging Face repositories use **Git LFS** (Large File Storage) automatically for files ending in `.pt`, `.pth`, `.bin`, and `.onnx`.
> Ensure Git LFS is installed (`git lfs install`).

Commit and push to Hugging Face:

```bash
git add .
git commit -m "Deploy Nanvi YOLO inference service with custom weights"
git push origin main
```

---

## 6. Step 5: Monitor the Space Build

1. Open your Space page on Hugging Face (`https://huggingface.co/spaces/<your-username>/nanvi-yolo-inference`).
2. Click the **Logs** tab.
3. You will see Docker building the image:
   - System packages installed
   - PyTorch installed
   - Ultralytics installed
   - Server starting: `INFO: Uvicorn running on http://0.0.0.0:7860`
4. Once the status shows **Running** with a green circle, your inference service is active!

---

## 7. Step 6: Test the Space Independently

Obtain your Space Direct URL:
- Format: `https://<your-username>-nanvi-yolo-inference.hf.space`
- You can find the direct URL by clicking the three dots (`...`) at the top right of your Space → **Embed this Space** → copy the Direct URL.

### Test Health Endpoint:
```bash
curl -X GET "https://<your-username>-nanvi-yolo-inference.hf.space/health" \
  -H "Authorization: Bearer <YOUR_HF_TOKEN>"
```

Expected Response:
```json
{
  "status": "healthy",
  "service": "nanvi-yolo-gpu-inference",
  "version": "1.0.0",
  "device": "cpu",
  "device_name": "CPU",
  "cuda_available": false,
  "model_loaded": true,
  "model_path": "drawing_yolo.pt",
  "is_custom_weights": true
}
```

### Test Model Info:
```bash
curl -X GET "https://<your-username>-nanvi-yolo-inference.hf.space/model-info" \
  -H "Authorization: Bearer <YOUR_HF_TOKEN>" \
  -H "X-API-Key: <YOUR_NANVI_INFERENCE_API_KEY>"
```

### Test Prediction on a Sample Drawing:
```bash
curl -X POST "https://<your-username>-nanvi-yolo-inference.hf.space/predict?conf=0.25" \
  -H "Authorization: Bearer <YOUR_HF_TOKEN>" \
  -H "X-API-Key: <YOUR_NANVI_INFERENCE_API_KEY>" \
  -F "file=@sample_drawing.png"
```

Expected Response:
```json
{
  "ok": true,
  "count": 3,
  "detections": [
    {
      "class": "view",
      "class_id": 0,
      "conf": 0.9325,
      "box": [112.0, 78.5, 620.0, 480.0]
    }
  ],
  "image_size": [1920, 1080],
  "inference_time_ms": 31.2,
  "device": "cpu",
  "model": "drawing_yolo.pt"
}
```

---

## 8. Step 7: Configure Render Backend Environment Variables

Now connect your existing Render application to the new Hugging Face inference service:

1. Open your [Render Dashboard](https://dashboard.render.com).
2. Select your `nanvi-drawing-to-3d` service.
3. Click **Environment** in the left menu.
4. Add the following environment variables:

| Key | Example Value | Description |
| :--- | :--- | :--- |
| `YOLO_INFERENCE_URL` | `https://<your-username>-nanvi-yolo-inference.hf.space` | Direct HTTPS URL of your Hugging Face Space |
| `HF_TOKEN` | `hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx` | Hugging Face Access Token with Read permission |
| `NANVI_INFERENCE_API_KEY` | `nanvi_sec_7894a81bc920fde` | Shared secret key matching Space secret |
| `YOLO_INFERENCE_TIMEOUT` | `30.0` | Timeout in seconds for inference requests |

5. Click **Save Changes**. Render will automatically redeploy with the new variables active.

---

## 9. Step 8: Verify Complete End-to-End Pipeline

1. Open your Nanvi Manufacturing AI application on Render:
   `https://nanvi-manufacturing-ai.onrender.com`
2. Check the system health endpoint:
   `https://nanvi-manufacturing-ai.onrender.com/api/health`
   You should see:
   ```json
   {
     "status": "ok",
     "ok": true,
     "assistant": "Nanvi AI Assistant",
     "yolo_inference": "huggingface-connected",
     "yolo_device": "cpu"
   }
   ```
3. Upload an engineering drawing (e.g. `1910808.pdf`).
4. Watch the pipeline log:
   - Stage 5 ("Recognition & Feature Extraction") will invoke the Hugging Face GPU/CPU service.
   - Bounding boxes and features will be received and mapped into the drawing analysis data.
   - Render's RAM will remain safely low because the heavy ML inference ran on Hugging Face!

---

## 10. Troubleshooting & Common Questions

### 1. `401 Unauthorized` or `403 Forbidden`
- **Cause**: The Space is private, and either `HF_TOKEN` is missing or invalid, or `NANVI_INFERENCE_API_KEY` does not match.
- **Fix**: Verify `HF_TOKEN` has **Read** permission in your Hugging Face token settings, and verify that `NANVI_INFERENCE_API_KEY` on Render matches the secret configured in your Hugging Face Space settings.

### 2. Space Sleeps / Cold Start Delay (`503 Service Unavailable`)
- **Cause**: On the free tier, Hugging Face Spaces go to sleep after 48 hours of inactivity. The first request will wake up the Space (takes 10–20 seconds).
- **Fix**: `yolo_client.py` has automatic retry logic built in. Alternatively, setting a cron health-check ping (e.g. through Render cron or UptimeRobot) keeps the Space awake 24/7 at $0 cost.

### 3. GPU Out of Memory (OOM) on CUDA
- **Cause**: Processing extremely large 8K resolution drawings on small VRAM GPUs.
- **Fix**: The service automatically falls back to CPU if a CUDA OOM occurs. You can also specify `imgsz=1280` or `imgsz=1024` in `predict()` to reduce memory footprint.

### 4. What if Hugging Face is Temporarily Down?
- If Hugging Face is unreachable, `yolo_client.py` logs the connection issue clearly and gracefully falls back to OpenCV rule-based geometry recognition (circles, rectangles, views, lines), so your users can still generate 3D CAD models and inspection reports without interruption.
