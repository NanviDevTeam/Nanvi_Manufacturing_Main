# Nanvi Manufacturing AI - Hugging Face YOLO GPU Inference Dockerfile
FROM python:3.10-slim

# Prevent interactive prompts and Python output buffering
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860 \
    HOST=0.0.0.0

# Install system dependencies for OpenCV and image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces mandates a non-root user with UID 1000
RUN useradd -m -u 1000 user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR /home/user/app

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1 support (falls back to CPU automatically if no GPU is present)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install requirements
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download base YOLOv8n weights into the container image so health checks pass instantly
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# Copy application source files
COPY --chown=user:user . .

# Ensure models directory exists with correct permissions
RUN mkdir -p /home/user/app/models && chown -R user:user /home/user/app

# Switch to non-root user
USER user

# Hugging Face default port
EXPOSE 7860

# Start FastAPI server via Uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
