#!/bin/sh
# =============================================================================
# docker-entrypoint.sh — production startup script for the Book RAG API
#
# Responsibilities
# ─────────────────
#   1. Validate that at least one LLM API key is present (fail fast)
#   2. Auto-calculate worker count from available CPUs if WORKERS is not set
#   3. Hand off to gunicorn with exec so it becomes PID 1 and receives SIGTERM
# =============================================================================

set -e

# ── 1. Fail-fast: require at least one LLM provider key ─────────────────────

HAS_LLM_KEY=0
for key in ANTHROPIC_API_KEY OPENAI_API_KEY GROQ_API_KEY; do
    eval val="\$$key"
    if [ -n "$val" ]; then
        HAS_LLM_KEY=1
        break
    fi
done

if [ "$HAS_LLM_KEY" = "0" ]; then
    echo "[entrypoint] ERROR: No LLM API key found." >&2
    echo "[entrypoint] Set at least one of: ANTHROPIC_API_KEY, OPENAI_API_KEY, GROQ_API_KEY" >&2
    exit 1
fi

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
