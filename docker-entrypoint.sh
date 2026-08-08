#!/bin/sh
# =============================================================================
# docker-entrypoint.sh — production startup script for the Book RAG API
#
# Responsibilities
# ─────────────────
#   1. Validate that the API key for the CONFIGURED provider is present (fail fast)
#   2. Auto-calculate worker count from available CPUs if WORKERS is not set
#   3. Hand off to gunicorn with exec so it becomes PID 1 and receives SIGTERM
# =============================================================================

set -e

# ── 1. Fail-fast: require the key for the CONFIGURED provider ───────────────
#
# Checking for "any of the three" would let a container start with the wrong
# provider's key: startup succeeds, /health reports pipeline_ready, and every
# /ask returns 500. Ask the app which key it will actually read (single source
# of truth: config.LLM_PROVIDER -> llm_service.PROVIDER_API_KEY_ENV) so the two
# can never drift.

REQUIRED_KEY=$(python -c "from src.app.rag_pipeline.llm_service import LLMConfig; print(LLMConfig().api_key_env)") || {
    echo "[entrypoint] ERROR: Could not determine the required API key." >&2
    echo "[entrypoint] Check LLM_PROVIDER — supported: anthropic, openai, groq." >&2
    exit 1
}

eval REQUIRED_VAL="\$$REQUIRED_KEY"
if [ -z "$REQUIRED_VAL" ]; then
    echo "[entrypoint] ERROR: $REQUIRED_KEY is not set." >&2
    echo "[entrypoint] The configured LLM provider requires it. Either set $REQUIRED_KEY," >&2
    echo "[entrypoint] or set LLM_PROVIDER (anthropic|openai|groq) and LLM_MODEL to match" >&2
    echo "[entrypoint] the key you do have." >&2
    exit 1
fi

echo "[entrypoint] LLM provider key present: $REQUIRED_KEY"

# ── 2. Auto-size workers: (2 × CPU cores) + 1, capped at 8 ─────────────────

if [ -z "$WORKERS" ]; then
    CORES=$(nproc --all 2>/dev/null || echo 2)
    WORKERS=$(( CORES * 2 + 1 ))
    if [ "$WORKERS" -gt 8 ]; then
        WORKERS=8
    fi
fi

PORT="${PORT:-8000}"
LOG_LEVEL="${LOG_LEVEL:-info}"

echo "[entrypoint] workers=${WORKERS}  port=${PORT}  log_level=${LOG_LEVEL}"

# ── 3. Exec gunicorn — replaces the shell so SIGTERM goes directly to gunicorn

exec gunicorn src.api.main:app \
    --worker-class uvicorn.workers.UvicornWorker \
    --workers "${WORKERS}" \
    --bind "0.0.0.0:${PORT}" \
    --timeout 120 \
    --graceful-timeout 30 \
    --keep-alive 5 \
    --log-level "${LOG_LEVEL}" \
    --access-logfile - \
    --error-logfile -
