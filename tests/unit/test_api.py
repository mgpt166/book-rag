"""
Unit tests for the FastAPI API layer (src/api/).

All RAG pipeline calls are mocked — no ChromaDB, embedding model, or LLM required.

Test coverage
─────────────
  GET  /health
    - returns 200 + {"status": "ok", "pipeline_ready": true} when orchestrator is ready
    - returns 200 + {"pipeline_ready": false} when orchestrator raises RuntimeError

  POST /ask
    - happy path: returns answer, sources, metrics, request_id
    - per-request params (top_k, top_n, rerank) forwarded to orchestrator.run()
    - the startup-warmed singleton is reused rather than rebuilt per request
    - pipeline error field is echoed in response
    - retrieval failure (RAGResponse.error set) still returns 200 with error field
    - blank query rejected with 422
    - whitespace-only query rejected with 422
    - query over 2000 chars rejected with 422
    - top_k=0 rejected with 422
    - top_n=0 rejected with 422
    - missing body rejected with 422

  Middleware
    - X-Request-ID header echoed from request if provided
    - X-Request-ID generated when not provided
    - response always contains X-Request-ID header

  Error handling
    - unhandled exception in endpoint returns 500 JSON with detail + request_id
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.app.rag_pipeline.rag_pipeline_orchestrator import RAGResponse


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_rag_response(
    answer: str = "Test answer.",
    sources: list[str] | None = None,
    error: str | None = None,
) -> RAGResponse:
    return RAGResponse(
        answer=answer,
        sources=sources or ["book_a.pdf"],
        metrics={
            "total_latency_ms": 123.4,
            "stage_latencies_ms": {"retrieve": 50.0, "llm_generate": 73.4},
            "tokens": {"input": 300, "output": 80, "total": 380},
            "retrieval": {"chunks_retrieved": 10, "chunks_after_rerank": 5},
        },
        error=error,
    )


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def client():
    """
    TestClient with a mocked orchestrator singleton.

    Sets `src.api.dependencies._orchestrator` directly so that FastAPI's
    Depends(get_orchestrator) — which holds the original function reference —
    returns the mock when called. /ask runs on this singleton, so asserting
    against `mock_orchestrator.run` covers the whole request path.
    """
    import src.api.dependencies as deps

    mock_orchestrator = MagicMock()
    mock_orchestrator.run.return_value = _make_rag_response()

    original = deps._orchestrator
    deps._orchestrator = mock_orchestrator

    with patch("src.api.main.init_orchestrator"):  # don't overwrite the mock on startup
        from src.api.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c, mock_orchestrator

    deps._orchestrator = original


@pytest.fixture()
def client_unready():
    """TestClient where the singleton is not initialised (simulates startup failure)."""
    import src.api.dependencies as deps

    original = deps._orchestrator
    deps._orchestrator = None  # ensure get_orchestrator() raises RuntimeError

    with patch("src.api.main.init_orchestrator"):  # keep _orchestrator=None
        from src.api.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c

    deps._orchestrator = original


# ── GET /health ────────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_returns_200_when_ready(self, client):
        c, _ = client
        resp = c.get("/health")
        assert resp.status_code == 200

    def test_pipeline_ready_true_when_orchestrator_available(self, client):
        c, _ = client
        body = c.get("/health").json()
        assert body["status"] == "ok"
        assert body["pipeline_ready"] is True

    def test_pipeline_ready_false_when_orchestrator_not_initialised(self, client_unready):
        body = client_unready.get("/health").json()
        assert body["status"] == "ok"
        assert body["pipeline_ready"] is False


# ── POST /ask — happy path ─────────────────────────────────────────────────────

class TestAskHappyPath:
    def test_returns_200(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "What is deep learning?"})
        assert resp.status_code == 200

    def test_answer_present(self, client):
        c, mock_orch = client
        mock_orch.run.return_value = _make_rag_response(answer="Deep learning is …")
        body = c.post("/ask", json={"query": "What is deep learning?"}).json()
        assert body["answer"] == "Deep learning is …"

    def test_sources_present(self, client):
        c, mock_orch = client
        mock_orch.run.return_value = _make_rag_response(sources=["ch1.pdf", "ch2.pdf"])
        body = c.post("/ask", json={"query": "What is deep learning?"}).json()
        assert body["sources"] == ["ch1.pdf", "ch2.pdf"]

    def test_request_id_in_body(self, client):
        c, _ = client
        body = c.post("/ask", json={"query": "hello"}).json()
        assert "request_id" in body
        assert len(body["request_id"]) > 0

    def test_metrics_present(self, client):
        c, _ = client
        body = c.post("/ask", json={"query": "hello"}).json()
        assert "metrics" in body
        assert "total_latency_ms" in body["metrics"]

    def test_error_field_none_on_success(self, client):
        c, _ = client
        body = c.post("/ask", json={"query": "hello"}).json()
        assert body["error"] is None

    def test_error_field_set_when_pipeline_reports_error(self, client):
        c, mock_orch = client
        mock_orch.run.return_value = _make_rag_response(error="Reranker timed out.")
        body = c.post("/ask", json={"query": "hello"}).json()
        assert body["error"] == "Reranker timed out."


# ── POST /ask — per-request parameters ────────────────────────────────────────

class TestAskPerRequestParams:
    def test_custom_top_k_top_n_forwarded(self, client):
        c, mock_orch = client
        c.post("/ask", json={"query": "hello", "top_k": 20, "top_n": 8})

        mock_orch.run.assert_called_once()
        call_kwargs = mock_orch.run.call_args[1]
        assert call_kwargs.get("top_k") == 20
        assert call_kwargs.get("top_n") == 8

    def test_rerank_false_forwarded(self, client):
        c, mock_orch = client
        c.post("/ask", json={"query": "hello", "rerank": False})

        mock_orch.run.assert_called_once()
        assert mock_orch.run.call_args[1].get("rerank") is False

    def test_singleton_is_reused_across_requests(self, client):
        """
        /ask must run on the orchestrator warmed at startup rather than building a
        new one per request — rebuilding would reload the embedding model each time.
        """
        c, mock_orch = client
        with patch("src.api.dependencies.build_orchestrator") as mock_build:
            c.post("/ask", json={"query": "first"})
            c.post("/ask", json={"query": "second"})

        mock_build.assert_not_called()
        assert mock_orch.run.call_count == 2


# ── POST /ask — input validation (422) ────────────────────────────────────────

class TestAskInputValidation:
    def test_blank_query_rejected(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": ""})
        assert resp.status_code == 422

    def test_whitespace_only_query_rejected(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "   "})
        assert resp.status_code == 422

    def test_query_over_2000_chars_rejected(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "x" * 2001})
        assert resp.status_code == 422

    def test_top_k_zero_rejected(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "hello", "top_k": 0})
        assert resp.status_code == 422

    def test_top_n_zero_rejected(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "hello", "top_n": 0})
        assert resp.status_code == 422

    def test_top_k_above_max_rejected(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "hello", "top_k": 51})
        assert resp.status_code == 422

    def test_missing_body_rejected(self, client):
        c, _ = client
        resp = c.post("/ask")
        assert resp.status_code == 422

    def test_valid_query_at_max_length_accepted(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "x" * 2000})
        assert resp.status_code == 200


# ── Middleware — X-Request-ID ──────────────────────────────────────────────────

class TestRequestIdMiddleware:
    def test_response_always_has_request_id_header(self, client):
        c, _ = client
        resp = c.post("/ask", json={"query": "hello"})
        assert "x-request-id" in resp.headers

    def test_provided_request_id_echoed_in_header(self, client):
        c, _ = client
        resp = c.post(
            "/ask",
            json={"query": "hello"},
            headers={"X-Request-ID": "my-trace-id"},
        )
        assert resp.headers["x-request-id"] == "my-trace-id"

    def test_provided_request_id_echoed_in_body(self, client):
        c, _ = client
        body = c.post(
            "/ask",
            json={"query": "hello"},
            headers={"X-Request-ID": "my-trace-id"},
        ).json()
        assert body["request_id"] == "my-trace-id"

    def test_generated_request_id_is_uuid_format(self, client):
        import re
        c, _ = client
        resp = c.post("/ask", json={"query": "hello"})
        rid = resp.headers.get("x-request-id", "")
        uuid_pattern = re.compile(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
        )
        assert uuid_pattern.match(rid), f"Not a UUID: {rid!r}"


# ── Error handling — global 500 handler ───────────────────────────────────────

class TestGlobalErrorHandler:
    def test_unhandled_exception_returns_500_json(self, client):
        c, mock_orch = client
        mock_orch.run.side_effect = RuntimeError("Unexpected crash!")
        resp = c.post("/ask", json={"query": "hello"})
        assert resp.status_code == 500

    def test_500_response_is_json(self, client):
        c, mock_orch = client
        mock_orch.run.side_effect = RuntimeError("Boom!")
        resp = c.post("/ask", json={"query": "hello"})
        body = resp.json()
        assert "detail" in body

    def test_500_response_contains_request_id(self, client):
        c, mock_orch = client
        mock_orch.run.side_effect = RuntimeError("Boom!")
        resp = c.post(
            "/ask",
            json={"query": "hello"},
            headers={"X-Request-ID": "err-trace-id"},
        )
        body = resp.json()
        assert body.get("request_id") == "err-trace-id"


# ── POST /ask — event loop is not blocked ─────────────────────────────────────

@pytest.fixture
def anyio_backend():
    return "asyncio"


class TestAskDoesNotBlockEventLoop:
    """
    /ask runs the synchronous pipeline in a worker thread. Regression guard: if
    run() is ever called directly from the coroutine again, the event loop is
    blocked for the length of the pipeline and /health cannot answer — which is
    what trips the Docker healthcheck under load.

    The assertion has to be on wall-clock time. A blocked event loop also freezes
    asyncio's timers, so asyncio.wait_for cannot fire while the block is in
    progress and would not catch this; only elapsed time separates the two cases.
    """

    BLOCK_SECONDS = 3.0      # how long the fake pipeline holds its thread
    HEALTH_DEADLINE = 1.5    # /health must answer well inside the block

    @pytest.mark.anyio
    async def test_health_responds_while_ask_is_in_flight(self):
        import asyncio
        import threading
        import time

        import httpx
        import src.api.dependencies as deps

        release_ask = threading.Event()

        def slow_run(query, **kwargs):
            release_ask.wait(timeout=30)
            return _make_rag_response()

        mock_orchestrator = MagicMock()
        mock_orchestrator.run.side_effect = slow_run

        # Released from a plain thread, so it fires even if the loop is blocked.
        timer = threading.Timer(self.BLOCK_SECONDS, release_ask.set)
        timer.daemon = True

        original = deps._orchestrator
        deps._orchestrator = mock_orchestrator
        try:
            from src.api.main import app

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
                started = time.monotonic()
                timer.start()
                ask = asyncio.create_task(c.post("/ask", json={"query": "slow one"}))
                await asyncio.sleep(0.1)  # let /ask reach the pipeline

                health = await c.get("/health")
                elapsed = time.monotonic() - started

                assert health.status_code == 200
                assert health.json()["pipeline_ready"] is True
                assert elapsed < self.HEALTH_DEADLINE, (
                    f"/health took {elapsed:.2f}s while /ask was in flight — the event "
                    f"loop was blocked by the synchronous pipeline "
                    f"(expected well under {self.HEALTH_DEADLINE}s)"
                )

                ask_response = await ask
                assert ask_response.status_code == 200
                mock_orchestrator.run.assert_called_once()
        finally:
            timer.cancel()
            release_ask.set()
            deps._orchestrator = original
