FROM python:3.11-slim

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    ORT_DISABLE_CPU_ARENA=1 \
    CUDA_VISIBLE_DEVICES="-1" \
    ONNXRUNTIME_DISABLE_GPU=1 \
    ORT_LOG_LEVEL=3 \
    ORT_LOGGING_LEVEL=3 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

# Install system dependencies for OpenCV, Tesseract OCR, and OpenCASCADE/CadQuery/VTK
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    libglu1-mesa \
    libsm6 \
    libice6 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    libxcursor1 \
    libxft2 \
    libfontconfig1 \
    libgomp1 \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Upgrade pip, setuptools, and wheel
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source code
COPY . .

# Ensure data and output directories exist (also recreated at runtime when a disk is mounted)
RUN mkdir -p /app/data /app/data/outputs /app/data/uploads /app/data/quotations /app/data/feedback

# Render passes dynamic PORT env var (e.g. 10000)
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD sh -c 'curl -fsS http://127.0.0.1:${PORT:-8000}/api/health || exit 1'

# Start server using shell form so ${PORT:-8000} expands correctly
# --proxy-headers trusts Render's TLS reverse proxy headers
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 200 --proxy-headers --forwarded-allow-ips='*'"]
