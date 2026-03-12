"""
Unit tests for vectordb_factory.py

Chroma and EmbeddingService are mocked so tests run without any ML inference
or disk I/O beyond the tmp_path fixture.

Test coverage:
  - ChromaVectorStore.embed_and_store: delegates to Chroma.add_documents in batches,
      handles empty chunk list
  - ChromaVectorStore.save: no-op (Chroma auto-persists)
  - ChromaVectorStore.delete_by_source: fetches IDs by source, then deletes;
      skips when no IDs found; no-op on empty list
  - VectorDBFactory.create: returns ChromaVectorStore, passes rebuild flag through
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.app.ingestion_pipeline.vectordb_factory import ChromaVectorStore, VectorDBFactory


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_chunks(n: int) -> list[Document]:
    return [Document(page_content=f"chunk {i}", metadata={}) for i in range(n)]


def make_mock_embedding_service():
    service = MagicMock()
    service.get_embeddings.return_value = MagicMock()
    return service


# ── ChromaVectorStore ──────────────────────────────────────────────────────────

class TestChromaVectorStore:
    """
    Chroma and langchain_chroma are mocked so no DB is started during tests.
    The mock is applied at the import site inside ChromaVectorStore.__init__.
    """

    def _make_store(self, tmp_path):
        """Helper: create a ChromaVectorStore with Chroma fully mocked."""
        mock_chroma_instance = MagicMock()
        mock_chroma_instance._collection.count.return_value = 0
        with patch.dict("sys.modules", {"langchain_chroma": MagicMock(Chroma=MagicMock(return_value=mock_chroma_instance))}):
            store = ChromaVectorStore(embeddings=MagicMock(), store_path=str(tmp_path))
        store._vectorstore = mock_chroma_instance
        return store

    def test_embed_and_store_calls_add_documents_in_batches(self, tmp_path):
        """add_documents must be called once per batch."""
        store = self._make_store(tmp_path)
        store._vectorstore._collection.count.return_value = 6

        store.embed_and_store(make_chunks(6), batch_size=3)

        assert store._vectorstore.add_documents.call_count == 2

    def test_embed_and_store_empty_list_does_nothing(self, tmp_path):
        """No add_documents call when chunk list is empty."""
        store = self._make_store(tmp_path)

        store.embed_and_store([], batch_size=32)

        store._vectorstore.add_documents.assert_not_called()

    def test_save_is_a_noop(self, tmp_path):
        """Chroma auto-persists — save() must not raise."""
        store = self._make_store(tmp_path)
        store.save(str(tmp_path))  # Must not raise

    def test_delete_by_source_fetches_and_deletes_ids(self, tmp_path):
        """delete_by_source must call get() to find IDs, then delete() with those IDs."""
        store = self._make_store(tmp_path)
        store._vectorstore.get.return_value = {"ids": ["id1", "id2"]}

        store.delete_by_source(["/data/book.pdf"])

        store._vectorstore.get.assert_called_once_with(
            where={"source": "/data/book.pdf"}, include=[]
        )
        store._vectorstore.delete.assert_called_once_with(ids=["id1", "id2"])

    def test_delete_by_source_skips_when_no_ids_found(self, tmp_path):
        """If no vectors match the source, delete() must NOT be called."""
        store = self._make_store(tmp_path)
        store._vectorstore.get.return_value = {"ids": []}

        store.delete_by_source(["/data/missing.pdf"])

        store._vectorstore.delete.assert_not_called()

    def test_delete_by_source_empty_list_is_noop(self, tmp_path):
        """Calling delete_by_source([]) must not touch the store at all."""
        store = self._make_store(tmp_path)

        store.delete_by_source([])

        store._vectorstore.get.assert_not_called()


# ── ChromaVectorStore logging ──────────────────────────────────────────────────

class TestChromaVectorStoreLogging:
    """Verify that step-level INPUT/OUTPUT log lines are emitted."""

    def _make_store(self, tmp_path):
        mock_chroma_instance = MagicMock()
        mock_chroma_instance._collection.count.return_value = 0
        with patch.dict("sys.modules", {"langchain_chroma": MagicMock(Chroma=MagicMock(return_value=mock_chroma_instance))}):
            store = ChromaVectorStore(embeddings=MagicMock(), store_path=str(tmp_path))
        store._vectorstore = mock_chroma_instance
        return store

    def test_input_summary_logged(self, tmp_path, caplog):
        """embed_and_store must log an Input line with chunk count and batch info."""
        store = self._make_store(tmp_path)
        store._vectorstore._collection.count.return_value = 10

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.vectordb_factory"):
            store.embed_and_store(make_chunks(10), batch_size=5)

        assert any("Input" in r.message for r in caplog.records)

    def test_per_batch_progress_logged(self, tmp_path, caplog):
        """Each batch must emit a Batch N/M log line at INFO level."""
        store = self._make_store(tmp_path)
        store._vectorstore._collection.count.return_value = 6

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.vectordb_factory"):
            store.embed_and_store(make_chunks(6), batch_size=3)

        batch_logs = [r.message for r in caplog.records if "Batch" in r.message]
        # 6 chunks / batch_size 3 = 2 batches → each batch logs twice (start + done)
        assert len(batch_logs) == 4

    def test_output_summary_logged(self, tmp_path, caplog):
        """embed_and_store must log an Output line with vector count."""
        store = self._make_store(tmp_path)
        store._vectorstore._collection.count.return_value = 5

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.vectordb_factory"):
            store.embed_and_store(make_chunks(5), batch_size=10)

        assert any("Output" in r.message for r in caplog.records)


# ── VectorDBFactory ────────────────────────────────────────────────────────────

class TestVectorDBFactory:

    def test_create_returns_chroma_vector_store(self, tmp_path):
        """create() must return a ChromaVectorStore."""
        mock_chroma_instance = MagicMock()
        mock_chroma_instance._collection.count.return_value = 0
        mock_chroma_cls = MagicMock(return_value=mock_chroma_instance)

        with patch.dict("sys.modules", {"langchain_chroma": MagicMock(Chroma=mock_chroma_cls)}):
            store = VectorDBFactory.create(
                embedding_service=make_mock_embedding_service(),
                store_path=str(tmp_path),
                rebuild=False,
            )

        assert isinstance(store, ChromaVectorStore)

    def test_rebuild_flag_passed_to_chroma(self, tmp_path):
        """When rebuild=True, the existing Chroma collection must be deleted first."""
        mock_chroma_instance = MagicMock()
        mock_chroma_instance._collection.count.return_value = 0
        mock_chroma_cls = MagicMock(return_value=mock_chroma_instance)

        with patch.dict("sys.modules", {"langchain_chroma": MagicMock(Chroma=mock_chroma_cls)}):
            with patch("src.app.ingestion_pipeline.vectordb_factory.ChromaVectorStore._delete_collection") as mock_delete:
                VectorDBFactory.create(
                    embedding_service=make_mock_embedding_service(),
                    store_path=str(tmp_path),
                    rebuild=True,
                )
                mock_delete.assert_called_once_with(str(tmp_path))
