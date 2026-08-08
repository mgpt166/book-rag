"""
End-to-end error scenario tests for the RAG pipeline.

Tests graceful degradation when individual pipeline steps fail.
Uses mocked clients so no real API keys are needed.

Test coverage:
  - Retrieval failure → error RAGResponse (not an exception)
  - LLM failure → error RAGResponse (not an exception)
  - Reranker failure → falls back to retriever order, continues pipeline
  - Missing vector store → error RAGResponse
  - Invalid/missing API key → EnvironmentError from _get_client
  - Query understanding failure → raw query used as fallback
"""

import pytest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from src.app.rag_pipeline.rag_pipeline_orchestrator import (
    RAGPipelineConfig,
    RAGPipelineOrchestrator,
    RAGResponse,
)
from src.app.rag_pipeline.retriever import RetrieverConfig, RetrieverService, RetrievedChunk
from src.app.rag_pipeline.reranker import RerankerConfig
from src.app.rag_pipeline.llm_service import LLMConfig, LLMResponse, TokenUsage


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_chunk(text: str, source: str = "test.txt") -> RetrievedChunk:
    return RetrievedChunk(
        document=Document(page_content=text, metadata={"source": source}),
        score=0.8,
        rank=1,
    )


def _good_llm_response(content: str = "Answer based on context.") -> LLMResponse:
    return LLMResponse(
        content=content,
        usage=TokenUsage(input_tokens=30, output_tokens=15),
        model="llama-3.1-8b-instant",
    )


def _make_orchestrator_with_mocks(
    tmp_path,
    retriever_raises=None,
    retriever_returns=None,
    reranker_raises=None,
    llm_raises=None,
    llm_returns=None,
    store_path=None,
):
    """
    Build an orchestrator with controllable failure injection.

    Args:
        retriever_raises: Exception to raise from retrieve(), or None.
        retriever_returns: Chunks to return from retrieve(), or None.
        reranker_raises: Exception to raise from rerank(), or None.
        llm_raises: Exception to raise from generate_with_messages(), or None.
        llm_returns: LLMResponse to return from generate_with_messages(), or None.
        store_path: Override the store path (use a nonexistent path to simulate missing store).
    """
    store_path = store_path or str(tmp_path / "nonexistent")

    config = RAGPipelineConfig(
        retriever_config=RetrieverConfig(store_path=store_path, top_k=5),
        reranker_config=RerankerConfig(enabled=True, top_n=3),
        llm_config=LLMConfig(),
    )
    orc = RAGPipelineOrchestrator(config)

    # Patch the retriever
    if retriever_raises is not None:
        orc._retriever.retrieve = MagicMock(side_effect=retriever_raises)
    elif retriever_returns is not None:
        orc._retriever.retrieve = MagicMock(return_value=retriever_returns)

    # Patch the reranker
    if reranker_raises is not None:
        orc._reranker.rerank = MagicMock(side_effect=reranker_raises)
    elif retriever_returns is not None and reranker_raises is None:
        # Default: return all retrieved chunks unchanged
        orc._reranker.rerank = MagicMock(return_value=retriever_returns[:3])

    # Patch the LLM
    if llm_raises is not None:
        orc._prompt_builder._llm_service = MagicMock()
        orc._prompt_builder._llm_service.generate_with_messages = MagicMock(
            side_effect=llm_raises
        )
    elif llm_returns is not None:
        orc._prompt_builder._llm_service = MagicMock()
        orc._prompt_builder._llm_service.generate_with_messages = MagicMock(
            return_value=llm_returns
        )

    return orc


# ── Retrieval failure ──────────────────────────────────────────────────────────

class TestRetrievalFailure:

    def test_retrieval_exception_returns_error_response(self, tmp_path):
        """When retrieve() raises, run() must return an error RAGResponse."""
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_raises=FileNotFoundError("Store not found"),
        )
        result = orc.run("What is RAG?")
        assert isinstance(result, RAGResponse)
        assert result.error is not None

    def test_retrieval_exception_answer_mentions_failure(self, tmp_path):
        """The error answer must mention retrieval failure."""
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_raises=RuntimeError("Connection refused"),
        )
        result = orc.run("What is RAG?")
        assert "retrieval" in result.answer.lower() or "failed" in result.answer.lower()

    def test_missing_store_path_returns_error_response(self, tmp_path):
        """A completely missing store_path must return an error RAGResponse."""
        config = RAGPipelineConfig(
            retriever_config=RetrieverConfig(store_path=str(tmp_path / "ghost"), top_k=3),
            reranker_config=RerankerConfig(enabled=False),
            llm_config=LLMConfig(),
        )
        orc = RAGPipelineOrchestrator(config)
        result = orc.run("test query")
        assert isinstance(result, RAGResponse)
        # Either error is set, or the answer conveys retrieval failure
        assert result.error is not None or "failed" in result.answer.lower() or "available" in result.answer.lower()

    def test_empty_retrieval_returns_no_documents_response(self, tmp_path):
        """When retrieve() returns an empty list, the answer must say no docs found."""
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=[],
        )
        result = orc.run("obscure query")
        assert isinstance(result, RAGResponse)
        assert "no relevant" in result.answer.lower() or "not found" in result.answer.lower() or result.error is not None


# ── Reranker failure ───────────────────────────────────────────────────────────

class TestRerankerFailure:

    def test_reranker_exception_falls_back_and_returns_answer(self, tmp_path):
        """When rerank() raises, the pipeline must fall back and still return an answer."""
        chunks = [_make_chunk("RAG info", "rag.txt"), _make_chunk("More RAG info", "rag2.txt")]
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=chunks,
            reranker_raises=RuntimeError("Cohere API down"),
        )
        # Patch LLM to avoid API call
        orc._prompt_builder._llm_service = MagicMock()
        orc._prompt_builder._llm_service.generate_with_messages.return_value = _good_llm_response()
        result = orc.run("What is RAG?")
        assert isinstance(result, RAGResponse)
        assert len(result.answer.strip()) > 0
        assert result.error is None  # fallback worked; no fatal error

    def test_reranker_failure_does_not_lose_sources(self, tmp_path):
        """Even after reranker fallback, sources must be populated."""
        chunks = [
            _make_chunk("RAG is cool", "rag.txt"),
            _make_chunk("Embeddings too", "embed.txt"),
        ]
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=chunks,
            reranker_raises=ConnectionError("timeout"),
        )
        orc._prompt_builder._llm_service = MagicMock()
        orc._prompt_builder._llm_service.generate_with_messages.return_value = _good_llm_response()
        result = orc.run("What is RAG?")
        assert len(result.sources) > 0


# ── LLM failure ────────────────────────────────────────────────────────────────

class TestLLMFailure:

    def test_llm_exception_returns_error_response(self, tmp_path):
        """When LLM raises RuntimeError, run() must return an error RAGResponse."""
        chunks = [_make_chunk("RAG info")]
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=chunks,
            llm_raises=RuntimeError("Groq is down"),
        )
        result = orc.run("What is RAG?")
        assert isinstance(result, RAGResponse)
        assert result.error is not None

    def test_llm_exception_answer_mentions_generation_failure(self, tmp_path):
        """The error answer must mention generation failure."""
        chunks = [_make_chunk("RAG info")]
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=chunks,
            llm_raises=RuntimeError("503 Service Unavailable"),
        )
        result = orc.run("What is RAG?")
        assert "generation failed" in result.answer.lower() or "failed" in result.answer.lower()

    def test_llm_failure_metrics_still_populated(self, tmp_path):
        """Even on LLM failure, metrics dict must exist and contain latency."""
        chunks = [_make_chunk("RAG info")]
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=chunks,
            llm_raises=RuntimeError("network error"),
        )
        result = orc.run("What is RAG?")
        assert "total_latency_ms" in result.metrics


# ── API key errors ─────────────────────────────────────────────────────────────

class TestAPIKeyErrors:

    @patch("src.app.rag_pipeline.llm_service.os.getenv", return_value=None)
    def test_missing_llm_api_key_raises_environment_error(self, mock_getenv):
        """_get_client() must raise EnvironmentError when the provider's key is absent."""
        from src.app.rag_pipeline.llm_service import LLMService, LLMConfig
        config = LLMConfig()
        service = LLMService(config)
        with pytest.raises(EnvironmentError, match=config.api_key_env):
            service._get_client()

    def test_missing_cohere_api_key_falls_back_gracefully(self):
        """RerankerService with enabled=True falls back to retriever order when COHERE_API_KEY absent.

        rerank() is designed for graceful degradation — it catches EnvironmentError
        internally, logs a warning, and returns chunks[:top_n] rather than raising.
        _get_client() raises EnvironmentError directly, which is tested in unit tests.
        """
        import os
        from src.app.rag_pipeline.reranker import RerankerConfig, RerankerService

        original = os.environ.pop("COHERE_API_KEY", None)
        try:
            svc = RerankerService(RerankerConfig(enabled=True, top_n=2))
            chunks = [_make_chunk("some text"), _make_chunk("more text")]
            # Must NOT raise — falls back to first top_n chunks
            result = svc.rerank("test", chunks)
            assert len(result) == 2
            assert result == chunks[:2]
        finally:
            if original is not None:
                os.environ["COHERE_API_KEY"] = original


# ── Query understanding failure ────────────────────────────────────────────────

class TestQueryUnderstandingFailure:

    def test_query_understanding_failure_uses_raw_query(self, tmp_path):
        """When query processor raises, the pipeline must fall back to the raw query."""
        chunks = [_make_chunk("RAG info")]
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=chunks,
        )
        # Make the query processor raise
        orc._query_processor.process = MagicMock(side_effect=RuntimeError("LLM rewrite failed"))
        orc._prompt_builder._llm_service = MagicMock()
        orc._prompt_builder._llm_service.generate_with_messages.return_value = _good_llm_response()

        # Should not raise — should fall back to raw query and complete
        result = orc.run("What is RAG?")
        assert isinstance(result, RAGResponse)
        assert result.answer  # pipeline completed with raw query

    def test_query_understanding_failure_still_retrieves(self, tmp_path):
        """After query understanding failure, retrieve() must still be called."""
        chunks = [_make_chunk("RAG info")]
        orc = _make_orchestrator_with_mocks(
            tmp_path,
            retriever_returns=chunks,
        )
        orc._query_processor.process = MagicMock(side_effect=RuntimeError("fail"))
        orc._prompt_builder._llm_service = MagicMock()
        orc._prompt_builder._llm_service.generate_with_messages.return_value = _good_llm_response()

        result = orc.run("What is RAG?")
        # retrieve was called (via the mock)
        orc._retriever.retrieve.assert_called_once()
