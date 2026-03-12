"""
Unit tests for src/app/rag_pipeline/retriever.py

Coverage:
  - RetrieverConfig:        default field values
  - RetrieverService.retrieve:
      raises ValueError on empty query
      raises FileNotFoundError when store_path does not exist
      returns a list of RetrievedChunk with correct rank assignment
      returns empty list when vectorstore returns no results
      raises RuntimeError when ChromaDB throws during search
  - RetrieverService.collection_count: delegates to vectorstore._collection.count()

ChromaDB (langchain_chroma.Chroma) and HuggingFaceEmbeddings are fully mocked.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.app.rag_pipeline.retriever import (
    CHROMA_COLLECTION_NAME,
    RetrieverConfig,
    RetrieverService,
    RetrievedChunk,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_doc(content: str = "chunk text", source: str = "book.pdf") -> Document:
    """Build a minimal LangChain Document for use in tests."""
    return Document(page_content=content, metadata={"source": source})


def make_config(tmp_path: Path) -> RetrieverConfig:
    """Return a RetrieverConfig whose store_path points to a real temp directory."""
    store = tmp_path / "vector_store"
    store.mkdir()
    return RetrieverConfig(store_path=str(store))


# ── RetrieverConfig ────────────────────────────────────────────────────────────

class TestRetrieverConfig:

    def test_default_store_path(self):
        """Default store_path should be 'vector_store'."""
        assert RetrieverConfig().store_path == "vector_store"

    def test_default_embedding_model(self):
        """Default embedding model should be all-MiniLM-L6-v2."""
        assert RetrieverConfig().embedding_model == "all-MiniLM-L6-v2"

    def test_default_embedding_device(self):
        """Default device should be 'cpu'."""
        assert RetrieverConfig().embedding_device == "cpu"

    def test_default_top_k(self):
        """Default top_k should be 10."""
        assert RetrieverConfig().top_k == 10


# ── RetrieverService.retrieve ──────────────────────────────────────────────────

class TestRetrieverServiceRetrieve:

    def _make_service_with_mock_vectorstore(self, tmp_path: Path, search_results=None):
        """
        Build a RetrieverService with a mock Chroma vectorstore already injected.
        search_results: list of (Document, float) tuples returned by similarity search.
        """
        config = make_config(tmp_path)
        service = RetrieverService(config)

        mock_collection = MagicMock()
        mock_collection.count.return_value = len(search_results or [])

        mock_vs = MagicMock()
        mock_vs._collection = mock_collection
        mock_vs.similarity_search_with_relevance_scores.return_value = search_results or []
        service._vectorstore = mock_vs

        return service, mock_vs

    def test_raises_value_error_on_empty_query(self, tmp_path):
        """An empty query string must raise ValueError before touching the store."""
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, [])
        with pytest.raises(ValueError, match="empty"):
            service.retrieve("")

    def test_raises_value_error_on_whitespace_only_query(self, tmp_path):
        """A whitespace-only query must be treated as empty and raise ValueError."""
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, [])
        with pytest.raises(ValueError):
            service.retrieve("   ")

    def test_raises_file_not_found_when_store_path_missing(self, tmp_path):
        """FileNotFoundError must be raised when the store_path directory is absent."""
        config = RetrieverConfig(store_path=str(tmp_path / "does_not_exist"))
        service = RetrieverService(config)
        with pytest.raises(FileNotFoundError, match="(?i)vector store not found"):
            service.retrieve("some query")

    def test_returns_retrieved_chunk_list(self, tmp_path):
        """A successful search should return a list of RetrievedChunk objects."""
        doc = make_doc("passage text")
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, [(doc, 0.9)])
        results = service.retrieve("what is RAG?")
        assert isinstance(results, list)
        assert all(isinstance(c, RetrievedChunk) for c in results)

    def test_rank_starts_at_one(self, tmp_path):
        """The first returned chunk must have rank=1."""
        doc = make_doc("first chunk")
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, [(doc, 0.8)])
        results = service.retrieve("query")
        assert results[0].rank == 1

    def test_rank_increments_for_each_chunk(self, tmp_path):
        """Chunks should be assigned consecutive ranks starting from 1."""
        docs = [(make_doc(f"chunk {i}"), 0.9 - i * 0.1) for i in range(3)]
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, docs)
        results = service.retrieve("query")
        assert [c.rank for c in results] == [1, 2, 3]

    def test_score_is_transferred_from_search_results(self, tmp_path):
        """The score on each RetrievedChunk must match the vectorstore score."""
        doc = make_doc("text")
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, [(doc, 0.77)])
        results = service.retrieve("query")
        assert results[0].score == pytest.approx(0.77)

    def test_document_is_transferred_from_search_results(self, tmp_path):
        """The document on each RetrievedChunk must be the same object from the store."""
        doc = make_doc("important passage")
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, [(doc, 0.5)])
        results = service.retrieve("query")
        assert results[0].document is doc

    def test_returns_empty_list_when_no_results(self, tmp_path):
        """When the vectorstore returns no results, retrieve() must return []."""
        service, _ = self._make_service_with_mock_vectorstore(tmp_path, [])
        results = service.retrieve("obscure query")
        assert results == []

    def test_raises_runtime_error_on_chroma_failure(self, tmp_path):
        """When ChromaDB raises during similarity_search, RuntimeError must propagate."""
        config = make_config(tmp_path)
        service = RetrieverService(config)

        mock_vs = MagicMock()
        mock_vs._collection.count.return_value = 5
        mock_vs.similarity_search_with_relevance_scores.side_effect = Exception("Chroma crashed")
        service._vectorstore = mock_vs

        with pytest.raises(RuntimeError, match="ChromaDB similarity search failed"):
            service.retrieve("query")


# ── RetrieverService.collection_count ─────────────────────────────────────────

class TestCollectionCount:

    def test_delegates_to_vectorstore_collection_count(self, tmp_path):
        """collection_count() must return the value from vectorstore._collection.count()."""
        config = make_config(tmp_path)
        service = RetrieverService(config)

        mock_collection = MagicMock()
        mock_collection.count.return_value = 42
        mock_vs = MagicMock()
        mock_vs._collection = mock_collection
        service._vectorstore = mock_vs

        assert service.collection_count() == 42


# ── RetrieverService lazy initialisation ──────────────────────────────────────

class TestLazyInitialisation:

    @patch("src.app.rag_pipeline.retriever.HuggingFaceEmbeddings")
    @patch("src.app.rag_pipeline.retriever.Chroma")
    def test_vectorstore_loaded_with_correct_collection_name(
        self, mock_chroma_cls, mock_embeddings_cls, tmp_path
    ):
        """Chroma must be initialised with the expected collection name."""
        config = make_config(tmp_path)
        service = RetrieverService(config)

        mock_vs = MagicMock()
        mock_vs._collection.count.return_value = 0
        mock_chroma_cls.return_value = mock_vs

        service._get_vectorstore()

        _, kwargs = mock_chroma_cls.call_args
        assert kwargs["collection_name"] == CHROMA_COLLECTION_NAME

    @patch("src.app.rag_pipeline.retriever.HuggingFaceEmbeddings")
    @patch("src.app.rag_pipeline.retriever.Chroma")
    def test_vectorstore_loaded_with_correct_persist_directory(
        self, mock_chroma_cls, mock_embeddings_cls, tmp_path
    ):
        """Chroma must be initialised with the store_path from config."""
        config = make_config(tmp_path)
        service = RetrieverService(config)

        mock_vs = MagicMock()
        mock_vs._collection.count.return_value = 0
        mock_chroma_cls.return_value = mock_vs

        service._get_vectorstore()

        _, kwargs = mock_chroma_cls.call_args
        assert kwargs["persist_directory"] == config.store_path
