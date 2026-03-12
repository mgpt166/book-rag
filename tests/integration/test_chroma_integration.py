"""
Integration tests for ChromaVectorStore (vectordb_factory.py).

These tests use a REAL ChromaDB instance writing to a tmp_path directory.
The embedding model is replaced with _StubEmbeddings from conftest.py so
no model download occurs.

Test coverage:
  - Vectors are persisted to disk after embed_and_store
  - Vectors survive a simulated "process restart" (new store instance, same path)
  - delete_by_source removes only the targeted source's vectors
  - delete_by_source leaves other sources untouched
  - rebuild=True wipes the existing collection
  - batch_size=1 edge case stores correct number of vectors
  - Empty chunk list is a no-op
"""

import pytest
from langchain_core.documents import Document

from src.app.ingestion_pipeline.vectordb_factory import ChromaVectorStore


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_chunks(texts: list[str], source: str) -> list[Document]:
    return [Document(page_content=t, metadata={"source": source}) for t in texts]


def _make_store(store_path: str, embeddings, rebuild: bool = False) -> ChromaVectorStore:
    return ChromaVectorStore(embeddings=embeddings, store_path=store_path, rebuild=rebuild)


def _count(store: ChromaVectorStore) -> int:
    return store._vectorstore._collection.count()


# ── Persistence ────────────────────────────────────────────────────────────────

class TestPersistence:

    def test_vectors_stored_to_disk(self, tmp_path, stub_embeddings):
        """After embed_and_store, collection count must equal the number of chunks."""
        store = _make_store(str(tmp_path), stub_embeddings)
        chunks = _make_chunks(["chunk one", "chunk two", "chunk three"], "file_a.txt")

        store.embed_and_store(chunks, batch_size=10)

        assert _count(store) == 3

    def test_vectors_survive_store_reopen(self, tmp_path, stub_embeddings):
        """
        Vectors must still be present when a new ChromaVectorStore is opened
        against the same directory (simulates a process restart).
        """
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["a", "b", "c", "d"], "doc.txt"), batch_size=10)

        # Open a second instance pointing at the same directory
        store2 = _make_store(str(tmp_path), stub_embeddings)

        assert _count(store2) == 4

    def test_second_run_appends_vectors(self, tmp_path, stub_embeddings):
        """Calling embed_and_store twice without rebuild must accumulate vectors."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["x", "y"], "first.txt"), batch_size=10)
        store.embed_and_store(_make_chunks(["z"], "second.txt"), batch_size=10)

        assert _count(store) == 3


# ── delete_by_source ───────────────────────────────────────────────────────────

class TestDeleteBySource:

    def test_delete_removes_correct_vectors(self, tmp_path, stub_embeddings):
        """delete_by_source must remove all vectors for the targeted source."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["p1", "p2", "p3"], "file_a.txt"), batch_size=10)
        store.embed_and_store(_make_chunks(["q1", "q2"], "file_b.txt"), batch_size=10)
        assert _count(store) == 5

        store.delete_by_source(["file_a.txt"])

        assert _count(store) == 2

    def test_delete_leaves_other_source_intact(self, tmp_path, stub_embeddings):
        """After deleting file_a, file_b vectors must still be queryable."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["p1", "p2"], "file_a.txt"), batch_size=10)
        store.embed_and_store(_make_chunks(["q1", "q2", "q3"], "file_b.txt"), batch_size=10)

        store.delete_by_source(["file_a.txt"])

        remaining = store._vectorstore.get(where={"source": "file_b.txt"}, include=["documents"])
        assert len(remaining["ids"]) == 3

    def test_delete_nonexistent_source_is_noop(self, tmp_path, stub_embeddings):
        """Deleting a source with no vectors must not raise and must not change count."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["a", "b"], "real.txt"), batch_size=10)

        store.delete_by_source(["ghost.txt"])  # not in store

        assert _count(store) == 2

    def test_delete_empty_list_is_noop(self, tmp_path, stub_embeddings):
        """Calling delete_by_source([]) must not touch the collection."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["a", "b", "c"], "doc.txt"), batch_size=10)

        store.delete_by_source([])

        assert _count(store) == 3

    def test_delete_multiple_sources_at_once(self, tmp_path, stub_embeddings):
        """Passing multiple paths must delete all of them."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["a1", "a2"], "a.txt"), batch_size=10)
        store.embed_and_store(_make_chunks(["b1"], "b.txt"), batch_size=10)
        store.embed_and_store(_make_chunks(["c1", "c2", "c3"], "c.txt"), batch_size=10)
        assert _count(store) == 6

        store.delete_by_source(["a.txt", "c.txt"])

        assert _count(store) == 1


# ── Rebuild ────────────────────────────────────────────────────────────────────

class TestRebuild:

    def test_rebuild_wipes_existing_collection(self, tmp_path, stub_embeddings):
        """Opening a store with rebuild=True must start with 0 vectors."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["x", "y", "z"], "old.txt"), batch_size=10)
        assert _count(store) == 3

        store2 = _make_store(str(tmp_path), stub_embeddings, rebuild=True)

        assert _count(store2) == 0

    def test_rebuild_then_store_works_normally(self, tmp_path, stub_embeddings):
        """After a rebuild, embed_and_store must still work."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.embed_and_store(_make_chunks(["old"], "old.txt"), batch_size=10)

        store2 = _make_store(str(tmp_path), stub_embeddings, rebuild=True)
        store2.embed_and_store(_make_chunks(["new1", "new2"], "new.txt"), batch_size=10)

        assert _count(store2) == 2


# ── Edge cases ─────────────────────────────────────────────────────────────────

class TestEdgeCases:

    def test_batch_size_one_stores_all_chunks(self, tmp_path, stub_embeddings):
        """batch_size=1 must store every chunk even when it matches chunk count."""
        store = _make_store(str(tmp_path), stub_embeddings)
        chunks = _make_chunks(["a", "b", "c", "d", "e"], "doc.txt")

        store.embed_and_store(chunks, batch_size=1)

        assert _count(store) == 5

    def test_empty_chunk_list_is_noop(self, tmp_path, stub_embeddings):
        """embed_and_store([]) must not raise and must not add any vectors."""
        store = _make_store(str(tmp_path), stub_embeddings)

        store.embed_and_store([], batch_size=10)

        assert _count(store) == 0

    def test_save_does_not_raise(self, tmp_path, stub_embeddings):
        """save() is a no-op on Chroma — it must not raise."""
        store = _make_store(str(tmp_path), stub_embeddings)
        store.save(str(tmp_path))  # must not raise
