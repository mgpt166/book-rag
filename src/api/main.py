"""
FastAPI application — RAG pipeline HTTP API.

Endpoints
─────────
  POST /ask          Submit a question; returns a grounded answer with sources.
  GET  /health       Liveness + readiness probe for load balancers / k8s.

Running
───────
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload   # dev
  uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 2  # prod

Industry standards applied
──────────────────────────
  • Structured JSON logging  — every log line is a JSON object, easy to ingest
                               into Datadog / CloudWatch / ELK
  • Request IDs              — UUID generated per request, attached to all log
                               lines, echoed in X-Request-ID response header
  • Lifespan startup         — orchestrator (embedding model) loaded once on
                               startup, not on the first request
  • Input validation         — Pydantic rejects bad payloads with 422
  • Global exception handler — unexpected crashes return 500 JSON, never HTML
  • CORS                     — permissive by default; lock down in production
  • LangSmith tracing        — each /ask call creates a full trace in LangSmith
                               (enabled via LANGCHAIN_TRACING_V2=true in config.py)
"""

import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Structured JSON logging ────────────────────────────────────────────────────

class _JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record — production-friendly."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts":      self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level":   record.levelname,
            "logger":  record.name,
            "msg":     record.getMessage(),
        }
        for key in ("request_id", "path", "method", "status_code", "duration_ms"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore", "urllib3", "hpack"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


_configure_logging()
logger = logging.getLogger(__name__)

# ── Import API layer (after logging is configured) ─────────────────────────────

from src.api.dependencies import get_orchestrator, init_orchestrator  # noqa: E402
from src.api.models import AskRequest, AskResponse, HealthResponse, MetricsDetail  # noqa: E402
from src.app.rag_pipeline.rag_pipeline_orchestrator import RAGPipelineOrchestrator  # noqa: E402


# ── Application lifespan ───────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: warm up the orchestrator (loads embedding model into memory)."""
    logger.info("Starting up — loading RAG pipeline...")
    try:
        init_orchestrator()
        logger.info("Startup complete. API is ready.")
    except Exception as exc:
        logger.error("Startup FAILED — orchestrator could not be initialised: %s", exc)
    yield
    logger.info("Shutting down.")


# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Book RAG API",
    description="Ask questions against your document store using retrieval-augmented generation.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Lock down to specific origins in production
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


# ── Request ID middleware ──────────────────────────────────────────────────────

@app.middleware("http")
async def request_id_and_logging_middleware(request: Request, call_next):
    """Attach a UUID to every request and log structured access lines."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id

    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000

    logger.info(
        "request handled",
        extra={
            "request_id":   request_id,
            "method":       request.method,
            "path":         request.url.path,
            "status_code":  response.status_code,
            "duration_ms":  round(duration_ms, 1),
        },
    )

    response.headers["X-Request-ID"] = request_id
    return response


# ── Global exception handler ───────────────────────────────────────────────────

@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.error(
        "Unhandled exception",
        exc_info=exc,
        extra={"request_id": request_id, "path": request.url.path},
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An unexpected error occurred.", "request_id": request_id},
    )


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness and readiness probe",
    tags=["ops"],
)
async def health():
    """
    Returns 200 when the API is live.
    `pipeline_ready` is false only if the orchestrator failed to initialise
    at startup (e.g. vector store missing).
    """
    try:
        get_orchestrator()
        ready = True
    except RuntimeError:
        ready = False
    return HealthResponse(status="ok", pipeline_ready=ready)


@app.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question against the document store",
    tags=["rag"],
)
async def ask(
    body: AskRequest,
    request: Request,
    orchestrator: RAGPipelineOrchestrator = Depends(get_orchestrator),
) -> AskResponse:
    """
    Submit a natural-language question.
    The pipeline retrieves relevant document chunks, reranks them, and generates
    a grounded answer using the configured LLM.

    - **query**: the question (1–2000 characters)
    - **top_k**: chunks to retrieve from ChromaDB (default 10)
    - **top_n**: chunks to keep after reranking (default 5)
    - **rerank**: set false to skip Cohere reranking
    """
    request_id: str = request.state.request_id

    logger.info(
        "ask request received",
        extra={
            "request_id":    request_id,
            "query_preview": body.query[:80],
            "top_k":         body.top_k,
            "top_n":         body.top_n,
            "rerank":        body.rerank,
        },
    )

    # The injected orchestrator is the singleton warmed at startup — it holds the
    # embedding model and LLM client. Per-request retrieval settings are passed to
    # run() rather than rebuilding the pipeline (which would reload the model).
    #
    # run() is synchronous and spends seconds in blocking I/O (ChromaDB, Cohere,
    # the LLM). Calling it directly from this coroutine would block the event
    # loop for that whole time, serialising every request on the worker and
    # stalling /health past the Docker healthcheck timeout. Offloading to a
    # worker thread keeps the loop free; the pipeline's lazy caches are lock-
    # guarded for the concurrent access this introduces.
    rag_response = await run_in_threadpool(
        orchestrator.run,
        body.query,
        top_k=body.top_k,
        top_n=body.top_n,
        rerank=body.rerank,
    )

    logger.info(
        "ask request completed",
        extra={
            "request_id":   request_id,
            "tokens_total": rag_response.metrics.get("tokens", {}).get("total", 0),
            "latency_ms":   rag_response.metrics.get("total_latency_ms", 0),
            "has_error":    rag_response.error is not None,
        },
    )

    metrics_raw = rag_response.metrics
    return AskResponse(
        request_id=request_id,
        answer=rag_response.answer,
        sources=rag_response.sources,
        metrics=MetricsDetail(
            total_latency_ms=metrics_raw.get("total_latency_ms", 0),
            stage_latencies_ms=metrics_raw.get("stage_latencies_ms", {}),
            tokens=metrics_raw.get("tokens", {}),
            retrieval=metrics_raw.get("retrieval", {}),
        ),
        error=rag_response.error,
    )
