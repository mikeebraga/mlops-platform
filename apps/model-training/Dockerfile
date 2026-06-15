# syntax=docker/dockerfile:1.7
# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — dependency builder
# Uses full Python image only to compile wheels; nothing carries over to runtime.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build toolchain — removed in final stage
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip --no-cache-dir \
 && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — runtime image
# Minimal, no build toolchain, non-root user.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# Security: create a dedicated non-root user (UID/GID 1000)
RUN groupadd --gid 1000 mlops \
 && useradd  --uid 1000 --gid mlops --shell /bin/bash --create-home mlops

WORKDIR /app

# Install pre-built wheels — no internet access needed at this stage
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels /wheels/* \
 && rm -rf /wheels

# Copy application code
COPY --chown=mlops:mlops config.py data.py train.py ./

# Runtime directories owned by non-root user
RUN mkdir -p /app/data /app/model /app/mlruns \
 && chown -R mlops:mlops /app

# Drop privileges
USER mlops

# MLflow tracking URI (can be overridden via env var at runtime)
ENV MLFLOW_TRACKING_URI=sqlite:////app/mlruns/mlruns.db \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Health-check: verify Python and key imports are available
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import xgboost, mlflow, pandas; print('ok')"

ENTRYPOINT ["python", "train.py"]
CMD ["--run-name", "baseline-xgboost"]
