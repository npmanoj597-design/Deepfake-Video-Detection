# ==============================================================================
# Dockerfile — Deepfake Video Detection Using YOLOv8 and Long-Distance Attention
# Configured for Hugging Face Spaces (Docker SDK, port 7860) and cloud hosts.
# ==============================================================================
FROM python:3.12-slim

# Prevent Python from buffering stdout/stderr or writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    MODELS_DIR=/app/models \
    TEMP_UPLOAD_DIR=/tmp/deepfake_uploads \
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

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy application source, frontend, and model instructions
COPY app.py .
COPY frontend/ ./frontend/
COPY src/ ./src/
COPY training/ ./training/
COPY models/ ./models/

# Ensure runtime directories exist and are writable by appuser
RUN mkdir -p /tmp/deepfake_uploads /app/outputs && \
    chown -R appuser:appuser /app /tmp/deepfake_uploads

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
