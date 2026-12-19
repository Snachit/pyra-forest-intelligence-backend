# syntax=docker/dockerfile:1
#
# PYRA backend image — multi-stage, multi-architecture (linux/amd64 + linux/arm64).
#
# Nothing in this file is tied to one CPU architecture: the official Python
# image and every pip wheel exist for both amd64 (Intel/AMD servers) and arm64
# (Apple Silicon, AWS Graviton). Build for both at once with:
#     docker buildx bake          (reads compose.yaml, see x-bake there)
#
# The dataset and trained models are NOT copied into the image: they are
# mounted at run time (compose.yaml). The CSV has an unknown licence, and
# models change without rebuilding the image.

ARG PYTHON_VERSION=3.15

# --------------------------------------------------------------------------- #
# Stage 1 — builder: install dependencies into an isolated virtual environment
# --------------------------------------------------------------------------- #
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy only the requirements first: this layer is cached until they change.
# On Linux, `xgboost` pulls in ~200 MB of NVIDIA GPU libraries that PYRA never
# uses, so the container installs the official CPU-only build `xgboost-cpu`
# (same version, same `import xgboost`). Local development keeps `xgboost`.
COPY requirements.txt .
RUN sed 's/^xgboost==/xgboost-cpu==/' requirements.txt > requirements-container.txt \
    && pip install -r requirements-container.txt

# --------------------------------------------------------------------------- #
# Stage 2 — runtime: small image with the venv and the source code only
# --------------------------------------------------------------------------- #
FROM python:${PYTHON_VERSION}-slim AS runtime

# libgomp1: OpenMP runtime needed by XGBoost on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user, never as root.
RUN useradd --create-home --uid 10001 pyra

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/ /app/src/

# PYTHONPATH=/app/src keeps the package at /app/src/pyra, so config.BACKEND_ROOT
# resolves to /app and the default paths (/app/Data, /app/models) work unchanged.
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN mkdir -p /app/Data /app/models && chown -R pyra:pyra /app
USER pyra

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "pyra.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
