# =============================================================================
# Multi-stage production Dockerfile — Book RAG API
#
# Stages
# ──────
#   builder  — installs all Python packages (includes compilers; discarded after)
#   runtime  — lean final image: packages + pre-downloaded model + app code
#
# Key production decisions
# ─────────────────────────
#   • python:3.12-slim-bookworm  — Debian Bookworm base; security-patch cadence,
#                                   minimal attack surface, no full OS bloat
#   • Multi-stage build          — compiler toolchain never ships to production
#   • Non-root user (uid 1001)   — principle of least privilege
#   • HuggingFace model baked in — no runtime network call to HF Hub; deterministic
#                                   cold starts; TRANSFORMERS_OFFLINE=1 enforced
#   • gunicorn + UvicornWorker   — production-grade process manager + ASGI server;
#                                   handles worker recycling, SIGTERM gracefully
#   • exec form entrypoint       — gunicorn is PID 1; receives SIGTERM directly
#   • vector_store/data mounts   — NOT baked in; injected as Docker volumes at run
#   • Secrets via env vars       — .env is never copied; pass keys with -e / --env-file
#
# Build
# ─────
#   docker build -t book-rag:latest .
#
# Run (minimal)
# ─────────────
#   docker run -p 8000:8000 \
#     -e ANTHROPIC_API_KEY=sk-... \
#     -e COHERE_API_KEY=... \
#     -e LANGSMITH_API_KEY=... \
#     -v $(pwd)/vector_store:/app/vector_store:ro \
#     book-rag:latest
#
# Run (full — with .env file and data volume)
# ────────────────────────────────────────────
#   docker run -p 8000:8000 \
#     --env-file .env \
#     -v $(pwd)/vector_store:/app/vector_store:ro \
#     -v $(pwd)/data:/app/data:ro \
#     book-rag:latest
# =============================================================================


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — builder
# Creates a venv at /venv, installs all packages into it, then pre-downloads
# the embedding model. The venv is copied wholesale to the runtime stage —
# no path resolution issues, no missing transitive deps.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim-bookworm AS builder

ARG DEBIAN_FRONTEND=noninteractive

# System build tools required by some Python packages (chromadb, tokenizers)
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      git \
 && rm -rf /var/lib/apt/lists/*

# Create an isolated virtual environment
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH

# Upgrade pip inside the venv first
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# ── Install all dependencies into the venv ────────────────────────────────────
# Copy only pyproject.toml so this layer is cached unless deps change.
COPY pyproject.toml ./

RUN pip install --no-cache-dir \
    # ── RAG / ingestion pipeline ──────────────────────────────────────────────
    "langchain>=0.3.0" \
    "langchain-community>=0.3.0" \
    "langchain-huggingface>=0.1.0" \
    "sentence-transformers>=3.0.0" \
    "pypdf>=4.0.0" \
    "pydantic>=2.0.0" \
    "python-dotenv>=1.2.2" \
    "chromadb>=1.5.5" \
    "langchain-chroma>=1.1.0" \
    "langchain-anthropic>=0.3.0" \
    "langchain-openai>=0.2.0" \
    "langchain-groq>=0.2.0" \
    "cohere>=5.0.0" \
    "tiktoken>=0.7.0" \
    "langsmith>=0.1.0" \
    # ── API layer ─────────────────────────────────────────────────────────────
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.30.0" \
    "gunicorn>=22.0.0" \
    "httpx>=0.27.0"

# ── Pre-download the embedding model ─────────────────────────────────────────
# All packages are in the active venv — no PYTHONPATH tricks needed.
ENV HF_HOME=/opt/ml-models \
    SENTENCE_TRANSFORMERS_HOME=/opt/ml-models/sentence_transformers \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    TOKENIZERS_PARALLELISM=false

RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — runtime
# Lean image: only what's needed to serve the API.
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.12-slim-bookworm AS runtime

ARG DEBIAN_FRONTEND=noninteractive

# Build args — override with --build-arg at docker build time
ARG APP_USER=appuser
ARG APP_UID=1001
ARG APP_GID=1001
ARG HF_MODEL=all-MiniLM-L6-v2

# ── Runtime system libraries ──────────────────────────────────────────────────
# libgomp1  — OpenMP, required by some ML libs (LightGBM transitive dep)
# curl      — used by the Docker HEALTHCHECK
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      libgomp1 \
      curl \
      procps \
 && rm -rf /var/lib/apt/lists/*

# ── Copy the entire venv from builder (self-contained, no missing deps) ───────
COPY --from=builder /venv /venv

# ── Copy pre-downloaded model from builder ────────────────────────────────────
COPY --from=builder /opt/ml-models /opt/ml-models
RUN chmod -R 755 /opt/ml-models

# ── Non-root user ─────────────────────────────────────────────────────────────
RUN groupadd --gid "${APP_GID}" "${APP_USER}" \
 && useradd \
      --uid "${APP_UID}" \
      --gid "${APP_GID}" \
      --no-create-home \
      --shell /sbin/nologin \
      "${APP_USER}"

# ── Application setup ─────────────────────────────────────────────────────────
WORKDIR /app

# Copy source (ordered least → most frequently changing for cache efficiency)
COPY config.py         ./
COPY src/              ./src/
COPY docker-entrypoint.sh ./docker-entrypoint.sh

RUN chmod +x ./docker-entrypoint.sh

# Create runtime-writable directories (vector store and data are volume mounts,
# but the paths must exist so Docker doesn't create them as root)
RUN mkdir -p /app/vector_store /app/data \
 && chown -R "${APP_USER}:${APP_USER}" /app

# ── Drop privileges ───────────────────────────────────────────────────────────
USER "${APP_USER}"

# ── Runtime environment ───────────────────────────────────────────────────────
ENV PATH=/venv/bin:$PATH \
    PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    # Point to baked-in model cache; prevent any runtime HF Hub downloads
    HF_HOME=/opt/ml-models \
    SENTENCE_TRANSFORMERS_HOME=/opt/ml-models/sentence_transformers \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1 \
    # Gunicorn / API defaults (all overridable at `docker run` time)
    PORT=8000 \
    WORKERS=2 \
    LOG_LEVEL=info

EXPOSE 8000

# ── Health check ──────────────────────────────────────────────────────────────
# --start-period=60s  — give gunicorn + model load time before first check
# --interval=30s      — check every 30 s once healthy
# --timeout=10s       — /health must respond within 10 s
# --retries=3         — 3 consecutive failures → container marked unhealthy
HEALTHCHECK \
    --interval=30s \
    --timeout=10s \
    --start-period=60s \
    --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── OCI image labels ──────────────────────────────────────────────────────────
LABEL org.opencontainers.image.title="Book RAG API" \
      org.opencontainers.image.description="Retrieval-Augmented Generation API — FastAPI + ChromaDB + Cohere" \
      org.opencontainers.image.source="https://github.com/your-org/book-rag" \
      org.opencontainers.image.licenses="MIT"

# ── Entrypoint ────────────────────────────────────────────────────────────────
# exec form ensures gunicorn is PID 1 and receives SIGTERM directly (clean shutdown)
ENTRYPOINT ["./docker-entrypoint.sh"]
