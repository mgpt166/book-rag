"""
Unit tests for reranker.py

All external dependencies (Cohere client, os.getenv) are mocked.

Test coverage:
  - RerankerConfig defaults
  - rerank() with empty input returns empty list
  - rerank() with enabled=False skips Cohere, returns first top_n
  - rerank() calls Cohere API with correct query, documents, top_n
  - rerank() returns chunks with updated rerank scores
  - rerank() falls back to retriever order on Cohere failure
  - _get_client raises EnvironmentError when API key missing
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.app.rag_pipeline.reranker import RerankerConfig, RerankerService
from src.app.rag_pipeline.retriever import RetrievedChunk


# ── Helpers ────────────────────────────────────────────────────────────────────

def _chunk(text: str, source: str = "doc.txt", score: float = 0.5, rank: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        document=Document(page_content=text, metadata={"source": source}),
        score=score,
        rank=rank,
    )


def _chunks(n: int) -> list[RetrievedChunk]:
    return [_chunk(f"text {i}", score=1.0 - i * 0.1, rank=i + 1) for i in range(n)]


def _cohere_response(index_score_pairs: list[tuple[int, float]]) -> MagicMock:
    """Build a mock Cohere rerank() response."""
    resp = MagicMock()
    results = []
    for idx, score in index_score_pairs:
        r = MagicMock()
        r.index = idx
        r.relevance_score = score
        results.append(r)
    resp.results = results
    return resp


def _service_with_mock_client(top_n: int = 5) -> tuple[RerankerService, MagicMock]:
    svc = RerankerService(RerankerConfig(top_n=top_n))
    mock = MagicMock()
    svc._client = mock
    return svc, mock


# ── RerankerConfig ─────────────────────────────────────────────────────────────

class TestRerankerConfig:

    def test_default_top_n(self):
        assert RerankerConfig().top_n == 5

    def test_default_model(self):
        assert RerankerConfig().model == "rerank-english-v3.0"

    def test_default_api_key_env(self):
        assert RerankerConfig().api_key_env == "COHERE_API_KEY"

    def test_default_enabled(self):
        assert RerankerConfig().enabled is True


# ── Edge cases ─────────────────────────────────────────────────────────────────

class TestRerankEdgeCases:

    def test_empty_chunks_returns_empty_list(self):
        """rerank() with 0 chunks must return [] without calling Cohere."""
        svc, mock_client = _service_with_mock_client()
        result = svc.rerank("q", [])
        assert result == []
        mock_client.rerank.assert_not_called()

    def test_disabled_returns_first_top_n_without_api_call(self):
        """When enabled=False, return first top_n chunks without calling Cohere."""
        svc = RerankerService(RerankerConfig(enabled=False, top_n=3))
        chunks = _chunks(10)
        result = svc.rerank("q", chunks)
        assert result == chunks[:3]

    def test_disabled_fewer_chunks_than_top_n_returns_all(self):
        """When enabled=False and input < top_n, all chunks returned."""
        svc = RerankerService(RerankerConfig(enabled=False, top_n=5))
        chunks = _chunks(2)
        assert svc.rerank("q", chunks) == chunks


# ── Cohere API call ────────────────────────────────────────────────────────────

class TestCohereApiCall:

    def test_cohere_called_with_correct_query(self):
        svc, mock_client = _service_with_mock_client(top_n=2)
        mock_client.rerank.return_value = _cohere_response([(0, 0.9), (1, 0.7)])
        svc.rerank("What is RAG?", _chunks(3))
        kwargs = mock_client.rerank.call_args[1]
        assert kwargs["query"] == "What is RAG?"

    def test_cohere_called_with_all_chunk_texts(self):
        svc, mock_client = _service_with_mock_client(top_n=2)
        mock_client.rerank.return_value = _cohere_response([(0, 0.9), (1, 0.7)])
        chunks = _chunks(3)
        svc.rerank("q", chunks)
        kwargs = mock_client.rerank.call_args[1]
        assert kwargs["documents"] == [c.document.page_content for c in chunks]

    def test_cohere_called_with_configured_top_n(self):
        svc, mock_client = _service_with_mock_client(top_n=3)
        mock_client.rerank.return_value = _cohere_response([(0, 0.9), (1, 0.7), (2, 0.5)])
        svc.rerank("q", _chunks(5))
        assert mock_client.rerank.call_args[1]["top_n"] == 3

    def test_returned_chunks_have_rerank_scores(self):
        """After reranking, chunk scores must be the Cohere relevance scores."""
        svc, mock_client = _service_with_mock_client(top_n=2)
        mock_client.rerank.return_value = _cohere_response([(1, 0.95), (0, 0.60)])
        result = svc.rerank("q", _chunks(3))
        assert result[0].score == pytest.approx(0.95)
        assert result[1].score == pytest.approx(0.60)

    def test_result_ordered_highest_score_first(self):
        """Returned list must be sorted by relevance score descending."""
        svc, mock_client = _service_with_mock_client(top_n=3)
        mock_client.rerank.return_value = _cohere_response([(2, 0.9), (0, 0.7), (1, 0.4)])
        result = svc.rerank("q", _chunks(3))
        scores = [r.score for r in result]
        assert scores == sorted(scores, reverse=True)


# ── Fallback ───────────────────────────────────────────────────────────────────

class TestFallback:

    def test_cohere_failure_falls_back_to_first_top_n(self):
        """On Cohere API exception, return first top_n chunks from retriever."""
        svc, mock_client = _service_with_mock_client(top_n=2)
        mock_client.rerank.side_effect = Exception("503 service unavailable")
        chunks = _chunks(5)
        result = svc.rerank("q", chunks)
        assert len(result) == 2
        assert result[0] is chunks[0]
        assert result[1] is chunks[1]


# ── _get_client ────────────────────────────────────────────────────────────────

class TestGetClient:

    @patch("src.app.rag_pipeline.reranker.os.getenv", return_value=None)
    def test_missing_api_key_raises_environment_error(self, _):
        """Missing COHERE_API_KEY must raise EnvironmentError."""
        svc = RerankerService(RerankerConfig())
        with pytest.raises(EnvironmentError, match="COHERE_API_KEY"):
            svc._get_client()
