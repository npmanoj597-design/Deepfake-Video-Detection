# ==============================================================================
# Dockerfile — Deepfake Video Detection Using YOLOv8 and Long-Distance Attention
# Configured for Hugging Face Spaces (Docker SDK, port 7860, free CPU tier).
# ==============================================================================
FROM python:3.12-slim

# Environment settings (non-root writable cache paths for PyTorch & Ultralytics)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    MODELS_DIR=/app/models \
    TEMP_UPLOAD_DIR=/tmp/deepfake_uploads \
    TORCH_HOME=/app/.cache/torch \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MAX_UPLOAD_MB=100 \
    UPLOAD_TTL_SECONDS=1800 \
    CLEANUP_AFTER_ANALYSIS=true

# System libraries required by OpenCV and Pillow in slim Debian images
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required by Hugging Face Spaces security policy)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install CPU-only PyTorch first (keeps Docker image ~2 GB smaller & faster on HF Spaces)
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision

# Install remaining application dependencies
RUN pip install \
    "fastapi>=0.115.0,<1.0.0" \
    "uvicorn[standard]>=0.30.0,<1.0.0" \
    "python-multipart>=0.0.9,<1.0.0" \
    "opencv-python-headless>=4.10.0" \
    "numpy>=1.26.0,<3.0.0" \
    "Pillow>=10.4.0" \
    "ultralytics>=8.3.0"

# Pre-cache ImageNet ResNet18 weights so first inference is fast & offline-safe
RUN mkdir -p /app/.cache/torch && \
    python -c "import torchvision.models as m; m.resnet18(weights=m.ResNet18_Weights.DEFAULT)"

# Copy application source, frontend, and model directory
COPY app.py .
COPY frontend/ ./frontend/
COPY src/ ./src/
COPY training/ ./training/
COPY models/ ./models/

# Ensure runtime directories exist and are writable by appuser
RUN mkdir -p /tmp/deepfake_uploads /tmp/ultralytics /app/outputs && \
    chown -R appuser:appuser /app /tmp/deepfake_uploads /tmp/ultralytics

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
