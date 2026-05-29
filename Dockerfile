# syntax=docker/dockerfile:1
# =============================================================================
# EconTrustMultiAgent — single image used by both the API and the Celery worker
# (the service is selected by the compose `command`). CPU-only by default.
# =============================================================================
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    # Cache HuggingFace models inside the container's mounted volume if enabled.
    HF_HOME=/app/.hf_cache

WORKDIR /app

# System deps: build tools for any source wheels; libgomp for torch/numpy.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy the application code.
COPY . .

# Pre-create writable artifact directories.
RUN mkdir -p outputs generated_charts

EXPOSE 8000

# Default: run the API. The worker service overrides this in docker-compose.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=5 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
