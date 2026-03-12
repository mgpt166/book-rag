"""
Integration tests for the RAG retrieval pipeline.

Uses REAL ChromaDB on disk + stub embeddings from conftest.py (no model download).
Verifies RetrieverService can store and retrieve documents end-to-end.

Test coverage:
  - RetrieverService retrieves chunks from a real populated ChromaDB
  - top_k is respected
  - retrieve() raises FileNotFoundError when store_path does not exist
  - collection_count() returns correct vector count
"""

import pytest
from langchain_core.documents import Document
from unittest.mock import patch

from src.app.ingestion_pipeline.vectordb_factory import ChromaVectorStore
from src.app.rag_pipeline.retriever import RetrieverConfig, RetrieverService


# ── Helpers ────────────────────────────────────────────────────────────────────

def _populate(store_path: str, embeddings) -> None:
    """Write 3 documents into a real ChromaDB store using stub embeddings."""
    store = ChromaVectorStore(embeddings=embeddings, store_path=store_path)
    store.embed_and_store([
        Document(page_content="RAG combines retrieval with language models.", metadata={"source": "rag.txt"}),
        Document(page_content="ChromaDB is an open-source vector database for AI.", metadata={"source": "chroma.txt"}),
        Document(page_content="Sentence transformers produce dense 384-dim embeddings.", metadata={"source": "embed.txt"}),
    ], batch_size=10)


def _make_retriever(store_path: str, stub_embeddings, top_k: int = 3) -> RetrieverService:
    """Create a RetrieverService with stub embeddings injected via patch."""
    config = RetrieverConfig(store_path=store_path, top_k=top_k)
    service = RetrieverService(config)
    # Pre-load with the stub so the lazy _get_vectorstore uses it directly
    with patch("src.app.rag_pipeline.retriever.HuggingFaceEmbeddings", return_value=stub_embeddings):
        service._get_vectorstore()
    return service


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestRetrieverServiceIntegration:

    def test_retrieve_returns_results_from_real_chroma(self, tmp_path, stub_embeddings):
        """RetrieverService must return non-empty results from a populated ChromaDB."""
        _populate(str(tmp_path), stub_embeddings)
        service = _make_retriever(str(tmp_path), stub_embeddings, top_k=3)
        results = service.retrieve("what is RAG?")
        assert len(results) > 0
        assert all(r.document.page_content for r in results)

    def test_retrieve_respects_top_k(self, tmp_path, stub_embeddings):
        """retrieve() must return at most top_k results."""
        _populate(str(tmp_path), stub_embeddings)
        service = _make_retriever(str(tmp_path), stub_embeddings, top_k=2)
        results = service.retrieve("vector database")
        assert len(results) <= 2

    def test_retrieve_results_have_scores(self, tmp_path, stub_embeddings):
        """Each RetrievedChunk must carry a numeric score."""
        _populate(str(tmp_path), stub_embeddings)
        service = _make_retriever(str(tmp_path), stub_embeddings, top_k=3)
        results = service.retrieve("embeddings")
        assert all(isinstance(r.score, float) for r in results)

    def test_retrieve_results_have_sequential_ranks(self, tmp_path, stub_embeddings):
        """Ranks must start at 1 and be sequential."""
        _populate(str(tmp_path), stub_embeddings)
        service = _make_retriever(str(tmp_path), stub_embeddings, top_k=3)
        results = service.retrieve("language model")
        ranks = [r.rank for r in results]
        assert ranks == list(range(1, len(ranks) + 1))

    def test_retrieve_raises_when_store_path_missing(self, tmp_path):
        """retrieve() must raise FileNotFoundError if store_path doesn't exist."""
        config = RetrieverConfig(store_path=str(tmp_path / "nonexistent"))
        service = RetrieverService(config)
        with pytest.raises(FileNotFoundError):
            service.retrieve("test query")

    def test_retrieve_raises_on_empty_query(self, tmp_path, stub_embeddings):
        """retrieve() must raise ValueError for an empty query string."""
        _populate(str(tmp_path), stub_embeddings)
        service = _make_retriever(str(tmp_path), stub_embeddings)
        with pytest.raises(ValueError):
            service.retrieve("")

    def test_collection_count_matches_stored_docs(self, tmp_path, stub_embeddings):
        """collection_count() must return the exact number of ingested vectors."""
        _populate(str(tmp_path), stub_embeddings)
        service = _make_retriever(str(tmp_path), stub_embeddings)
        assert service.collection_count() == 3
