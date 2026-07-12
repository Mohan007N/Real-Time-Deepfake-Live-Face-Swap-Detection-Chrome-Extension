# ── Stage 1: Python base image ────────────────────────────────────────────────
FROM python:3.11-slim AS base

# System dependencies for OpenCV and MediaPipe
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1-mesa-glx \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# ── Stage 2: Builder — install Python deps ────────────────────────────────────
FROM base AS builder

WORKDIR /build

COPY requirements.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 3: Runtime image ────────────────────────────────────────────────────
FROM base AS runtime

LABEL maintainer="AI FaceShield Team"
LABEL description="AI FaceShield — Real-Time Deepfake Detection API"
LABEL version="1.0.0"

WORKDIR /app

# Copy installed packages from builder stage
COPY --from=builder /install /usr/local

# Copy application source
COPY backend/      ./backend/
COPY utils/        ./utils/
COPY models/       ./models/

# Set Python path so imports work
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Expose FastAPI port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD wget -qO- http://localhost:8000/health || exit 1

# Run uvicorn
WORKDIR /app/backend
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
