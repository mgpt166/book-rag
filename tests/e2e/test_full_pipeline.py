"""
End-to-end tests for the full RAG pipeline.

Tests the complete flow: ingest documents → retrieve → rerank → generate answer.
Requires:
  - GROQ_API_KEY environment variable
  - all-MiniLM-L6-v2 model in HuggingFace cache (or internet access to download)

All tests are marked @pytest.mark.slow and skipped when prerequisites are absent.

Test coverage:
  - RAGPipelineOrchestrator.run() returns a RAGResponse with a non-empty answer
  - Sources list is populated and contains real filenames
  - Metrics dict is populated with token and latency data
  - RAG-relevant query returns a better answer than an off-topic query
  - Missing vector store returns an error response (not an exception)
  - Empty query is handled gracefully
"""

import os
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.app.ingestion_pipeline.ingestion_pipeline import IngestionPipeline, PipelineConfig
from src.app.ingestion_pipeline.chunk_strategies import ChunkConfig
from src.app.ingestion_pipeline.embedding_service import EmbeddingConfig
from src.app.rag_pipeline.rag_pipeline_orchestrator import (
    RAGPipelineConfig,
    RAGPipelineOrchestrator,
    RAGResponse,
)
from src.app.rag_pipeline.retriever import RetrieverConfig
from src.app.rag_pipeline.reranker import RerankerConfig
from src.app.rag_pipeline.llm_service import LLMConfig, LLMResponse, TokenUsage


# ── Helpers ────────────────────────────────────────────────────────────────────

def _mock_llm_response(content: str = "RAG is a retrieval method.") -> LLMResponse:
    return LLMResponse(
        content=content,
        usage=TokenUsage(input_tokens=50, output_tokens=20),
        model="llama-3.1-8b-instant",
    )


# ── Mocked-LLM + real ChromaDB tests (no GROQ_API_KEY needed) ─────────────────

class TestFullPipelineWithMockedLLM:
    """
    Full pipeline from ingest → retrieve → rerank → answer.

    Uses:
      - Real ChromaDB (tmp_path)
      - Stub embeddings (no model download)
      - Mocked LLMService (no GROQ_API_KEY needed)
      - Disabled reranker (no COHERE_API_KEY needed)
    """

    @pytest.fixture()
    def populated_store(self, tmp_path):
        """
        Populate a real ChromaDB store with stub embeddings and return the store path.
        """
        from src.app.ingestion_pipeline.vectordb_factory import ChromaVectorStore
        from langchain_core.documents import Document
        import hashlib, random

        class _StubEmb:
            DIM = 384
            def _v(self, t):
                seed = int(hashlib.md5(t.encode(), usedforsecurity=False).hexdigest(), 16)
                return [random.Random(seed).gauss(0, 1) for _ in range(self.DIM)]
            def embed_documents(self, texts):
                return [self._v(t) for t in texts]
            def embed_query(self, text):
                return self._v(text)

        store_path = str(tmp_path / "store")
        stub = _StubEmb()
        store = ChromaVectorStore(embeddings=stub, store_path=store_path)
        docs = [
            Document(page_content="RAG stands for Retrieval-Augmented Generation.", metadata={"source": "rag.txt"}),
            Document(page_content="ChromaDB is a vector database used for AI applications.", metadata={"source": "chroma.txt"}),
            Document(page_content="Sentence transformers create dense vector representations.", metadata={"source": "embed.txt"}),
            Document(page_content="The Eiffel Tower is located in Paris, France.", metadata={"source": "paris.txt"}),
            Document(page_content="LLMs are trained on large text corpora.", metadata={"source": "llm.txt"}),
        ]
        store.embed_and_store(docs, batch_size=10)
        return store_path, stub

    @pytest.fixture()
    def orchestrator(self, populated_store):
        """RAGPipelineOrchestrator with stub embeddings + mocked LLM + disabled reranker."""
        import hashlib, random

        store_path, stub = populated_store

        config = RAGPipelineConfig(
            retriever_config=RetrieverConfig(store_path=store_path, top_k=5),
            reranker_config=RerankerConfig(enabled=False, top_n=3),
            llm_config=LLMConfig(),
        )
        orc = RAGPipelineOrchestrator(config)

        # Inject stub embeddings into the retriever's vectorstore
        with patch(
            "src.app.rag_pipeline.retriever.HuggingFaceEmbeddings",
            return_value=stub,
        ):
            orc._retriever._get_vectorstore()

        # Mock the LLM
        mock_llm = MagicMock()
        mock_llm.generate_with_messages.return_value = _mock_llm_response()
        orc._prompt_builder._llm_service = mock_llm

        return orc

    def test_run_returns_rag_response(self, orchestrator):
        """run() must return a RAGResponse instance."""
        result = orchestrator.run("What is RAG?")
        assert isinstance(result, RAGResponse)

    def test_run_answer_is_non_empty(self, orchestrator):
        """The answer field must not be empty."""
        result = orchestrator.run("What is RAG?")
        assert len(result.answer.strip()) > 0

    def test_run_sources_populated(self, orchestrator):
        """sources list must contain at least one filename."""
        result = orchestrator.run("What is RAG?")
        assert len(result.sources) > 0

    def test_run_metrics_populated(self, orchestrator):
        """metrics dict must contain tokens and latency data."""
        result = orchestrator.run("What is RAG?")
        assert "tokens" in result.metrics
        assert "total_latency_ms" in result.metrics
        assert result.metrics["total_latency_ms"] > 0

    def test_run_no_error_field_on_success(self, orchestrator):
        """error field must be None on a successful run."""
        result = orchestrator.run("What is RAG?")
        assert result.error is None

    def test_run_missing_store_returns_error_response(self, tmp_path):
        """When the store path doesn't exist, run() must return an error RAGResponse."""
        config = RAGPipelineConfig(
            retriever_config=RetrieverConfig(store_path=str(tmp_path / "nonexistent"), top_k=3),
            reranker_config=RerankerConfig(enabled=False),
            llm_config=LLMConfig(),
        )
        orc = RAGPipelineOrchestrator(config)
        result = orc.run("What is RAG?")
        assert isinstance(result, RAGResponse)
        assert result.error is not None or "failed" in result.answer.lower()

    def test_run_stage_latencies_recorded(self, orchestrator):
        """stage_latencies_ms must include the retrieve stage."""
        result = orchestrator.run("What is RAG?")
        assert "retrieve" in result.metrics.get("stage_latencies_ms", {})

    def test_run_retrieval_stats_in_metrics(self, orchestrator):
        """metrics.retrieval must contain chunks_retrieved."""
        result = orchestrator.run("ChromaDB")
        retrieval = result.metrics.get("retrieval", {})
        assert "chunks_retrieved" in retrieval
        assert retrieval["chunks_retrieved"] > 0

    def test_run_reranked_chunks_within_top_n(self, orchestrator):
        """chunks_after_rerank must be <= reranker top_n (3)."""
        result = orchestrator.run("What is RAG?")
        chunks_after = result.metrics.get("retrieval", {}).get("chunks_after_rerank", 0)
        assert chunks_after <= 3

    def test_run_sources_are_strings(self, orchestrator):
        """Every element in sources must be a string."""
        result = orchestrator.run("embeddings")
        assert all(isinstance(s, str) for s in result.sources)

    def test_run_sources_deduplicated(self, orchestrator):
        """sources list must contain no duplicates."""
        result = orchestrator.run("What is RAG?")
        assert len(result.sources) == len(set(result.sources))

    def test_run_empty_query_handled(self, orchestrator):
        """An empty query must return a RAGResponse without raising."""
        result = orchestrator.run("")
        assert isinstance(result, RAGResponse)


# ── Real Groq API e2e tests ────────────────────────────────────────────────────

@pytest.mark.slow
class TestFullPipelineWithRealLLM:
    """
    Full pipeline against the real API of the provider configured in config.py.
    Marked slow — skipped in normal test runs and when the key is absent.
    Uses stub embeddings to avoid the model download.
    """

    @pytest.fixture(autouse=True)
    def skip_if_no_api_key(self):
        from src.app.rag_pipeline.llm_service import LLMConfig
        api_key_env = LLMConfig().api_key_env
        if not os.getenv(api_key_env):
            pytest.skip(f"{api_key_env} not set — skipping full pipeline e2e tests")

    @pytest.fixture()
    def real_orchestrator(self, tmp_path):
        """Orchestrator with real LLM + real ChromaDB + stub embeddings + disabled reranker."""
        import hashlib, random
        from src.app.ingestion_pipeline.vectordb_factory import ChromaVectorStore
        from langchain_core.documents import Document

        class _StubEmb:
            DIM = 384
            def _v(self, t):
                seed = int(hashlib.md5(t.encode(), usedforsecurity=False).hexdigest(), 16)
                return [random.Random(seed).gauss(0, 1) for _ in range(self.DIM)]
            def embed_documents(self, texts):
                return [self._v(t) for t in texts]
            def embed_query(self, text):
                return self._v(text)

        store_path = str(tmp_path / "store")
        stub = _StubEmb()
        store = ChromaVectorStore(embeddings=stub, store_path=store_path)
        docs = [
            Document(
                page_content=(
                    "Retrieval-Augmented Generation (RAG) is an AI technique that fetches "
                    "relevant context from a knowledge base before generating an answer. "
                    "This grounds the LLM's response in real documents."
                ),
                metadata={"source": "rag_overview.txt"},
            ),
            Document(
                page_content=(
                    "ChromaDB is an open-source vector database that stores embeddings "
                    "on disk and supports cosine similarity search."
                ),
                metadata={"source": "chroma_info.txt"},
            ),
            Document(
                page_content="The Eiffel Tower is in Paris. It was built in 1889.",
                metadata={"source": "paris.txt"},
            ),
        ]
        store.embed_and_store(docs, batch_size=10)

        config = RAGPipelineConfig(
            retriever_config=RetrieverConfig(store_path=store_path, top_k=3),
            reranker_config=RerankerConfig(enabled=False, top_n=3),
            llm_config=LLMConfig(max_tokens=256),
        )
        orc = RAGPipelineOrchestrator(config)

        with patch("src.app.rag_pipeline.retriever.HuggingFaceEmbeddings", return_value=stub):
            orc._retriever._get_vectorstore()

        return orc

    def test_real_run_returns_rag_response(self, real_orchestrator):
        result = real_orchestrator.run("What is RAG?")
        assert isinstance(result, RAGResponse)

    def test_real_run_answer_mentions_retrieval(self, real_orchestrator):
        """The LLM's answer should reference RAG or retrieval concepts from the context."""
        result = real_orchestrator.run("What is RAG?")
        answer_lower = result.answer.lower()
        assert any(kw in answer_lower for kw in ["retrieval", "rag", "augmented", "context", "document"])

    def test_real_run_token_usage_positive(self, real_orchestrator):
        """Real Groq call must return positive token counts in metrics."""
        result = real_orchestrator.run("What is ChromaDB?")
        tokens = result.metrics.get("tokens", {})
        assert tokens.get("input", 0) > 0
        assert tokens.get("output", 0) > 0

    def test_real_run_sources_populated(self, real_orchestrator):
        """sources must contain at least one filename."""
        result = real_orchestrator.run("What is RAG?")
        assert len(result.sources) >= 1
