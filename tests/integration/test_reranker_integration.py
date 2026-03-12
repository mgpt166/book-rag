"""
Integration tests for the Cohere reranker.

These tests require a real COHERE_API_KEY environment variable.
They are marked @pytest.mark.slow and skipped when the key is absent.

Test coverage:
  - Cohere rerank API call with real chunks returns top_n results
  - Returned scores are between 0 and 1
  - Results are ordered by score descending
  - Reranker with enabled=False skips API and returns first top_n (no API key needed)
"""

import os
import pytest
from langchain_core.documents import Document

from src.app.rag_pipeline.reranker import RerankerConfig, RerankerService
from src.app.rag_pipeline.retriever import RetrievedChunk


# ── Helpers ────────────────────────────────────────────────────────────────────

def _chunk(text: str, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        document=Document(page_content=text, metadata={"source": "test.txt"}),
        score=score,
        rank=1,
    )


SAMPLE_CHUNKS = [
    _chunk("RAG stands for Retrieval-Augmented Generation. It fetches context before answering.", 0.9),
    _chunk("ChromaDB is a vector database that persists embeddings to disk.", 0.7),
    _chunk("Python is a high-level programming language known for readability.", 0.5),
    _chunk("Sentence transformers convert text to dense vectors.", 0.4),
    _chunk("The capital of France is Paris.", 0.2),
]


# ── No-API tests (enabled=False) ──────────────────────────────────────────────

class TestRerankerDisabled:
    """These tests do not require a Cohere API key."""

    def test_disabled_returns_first_top_n(self):
        svc = RerankerService(RerankerConfig(enabled=False, top_n=3))
        result = svc.rerank("What is RAG?", SAMPLE_CHUNKS)
        assert result == SAMPLE_CHUNKS[:3]

    def test_disabled_does_not_raise(self):
        svc = RerankerService(RerankerConfig(enabled=False, top_n=2))
        result = svc.rerank("query", SAMPLE_CHUNKS)
        assert len(result) == 2


# ── Real Cohere API tests ─────────────────────────────────────────────────────

@pytest.mark.slow
class TestRerankerIntegration:
    """Requires COHERE_API_KEY. Marked slow — skipped in normal test runs."""

    @pytest.fixture(autouse=True)
    def skip_if_no_api_key(self):
        if not os.getenv("COHERE_API_KEY"):
            pytest.skip("COHERE_API_KEY not set — skipping Cohere integration tests")

    def test_rerank_returns_top_n_results(self):
        """Real Cohere call must return exactly top_n results."""
        svc = RerankerService(RerankerConfig(top_n=3))
        result = svc.rerank("What is RAG?", SAMPLE_CHUNKS)
        assert len(result) == 3

    def test_rerank_scores_between_zero_and_one(self):
        """All relevance scores returned by Cohere must be in [0, 1]."""
        svc = RerankerService(RerankerConfig(top_n=3))
        result = svc.rerank("What is RAG?", SAMPLE_CHUNKS)
        for chunk in result:
            assert 0.0 <= chunk.score <= 1.0

    def test_rerank_results_ordered_descending(self):
        """Results must be sorted by rerank score highest first."""
        svc = RerankerService(RerankerConfig(top_n=3))
        result = svc.rerank("What is RAG?", SAMPLE_CHUNKS)
        scores = [r.score for r in result]
        assert scores == sorted(scores, reverse=True)

    def test_rag_chunk_scores_higher_than_off_topic(self):
        """The RAG-relevant chunk must score higher than the off-topic Paris chunk."""
        svc = RerankerService(RerankerConfig(top_n=5))
        result = svc.rerank("What is RAG?", SAMPLE_CHUNKS)
        rag_score = next((r.score for r in result if "RAG" in r.document.page_content), None)
        paris_score = next((r.score for r in result if "Paris" in r.document.page_content), None)
        if rag_score is not None and paris_score is not None:
            assert rag_score > paris_score
