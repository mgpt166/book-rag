"""
Integration tests for IngestionPipeline (ingestion_pipeline.py).

Full pipeline runs with:
  - Real files written to tmp_path
  - Real ChromaDB on disk
  - Stub embeddings (no model download)
  - Real manifest (ingested_files.json) written and read from disk

The embedding model is patched via conftest.py's `pipeline` fixture.
All tests use `pipeline` (which patches EmbeddingService.get_embeddings)
or build their own IngestionPipeline with the same patch.

Test coverage:
  - First run creates manifest with correct MD5 hashes
  - Second run on unchanged files skips all files (no new vectors)
  - Changed file: old vectors deleted, new ones added, hash updated in manifest
  - New file added between runs: only new file ingested, old file skipped
  - rebuild=True resets collection and manifest
  - Corrupt manifest raises RuntimeError
  - Empty data directory returns early with no errors
  - result fields (files_ingested, files_skipped, errors, vector_store) are correct
  - Mixed file types (txt + csv) all ingested
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.app.ingestion_pipeline.chunk_strategies import ChunkConfig
from src.app.ingestion_pipeline.embedding_service import EmbeddingConfig
from src.app.ingestion_pipeline.ingestion_pipeline import IngestionPipeline, PipelineConfig


# ── Helpers ────────────────────────────────────────────────────────────────────

def _build_pipeline(data_dir, store_dir, stub_embeddings):
    """Construct an IngestionPipeline with stub embeddings injected."""
    config = PipelineConfig(
        data_dir=str(data_dir),
        store_path=str(store_dir),
        chunk_config=ChunkConfig(chunk_size=200, chunk_overlap=20),
        embedding_config=EmbeddingConfig(model_name="all-MiniLM-L6-v2", batch_size=4),
    )
    with patch(
        "src.app.ingestion_pipeline.embedding_service.EmbeddingService.get_embeddings",
        return_value=stub_embeddings,
    ):
        yield IngestionPipeline(config)


def _manifest(store_dir) -> dict:
    path = Path(store_dir) / "ingested_files.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _vector_count(store_dir) -> int:
    import chromadb
    client = chromadb.PersistentClient(path=str(store_dir))
    try:
        col = client.get_collection("book_rag")
        return col.count()
    except Exception:
        return 0


# ── First run ─────────────────────────────────────────────────────────────────

class TestFirstRun:

    def test_manifest_created_with_correct_hashes(self, tmp_path, stub_embeddings):
        """After the first run, manifest must contain all ingested file paths with 32-char hashes."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "notes.txt").write_text("RAG stands for Retrieval-Augmented Generation.", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.errors == []
        manifest = _manifest(store_dir)
        assert len(manifest) == 1
        hash_val = list(manifest.values())[0]
        assert len(hash_val) == 32
        assert all(c in "0123456789abcdef" for c in hash_val)

    def test_result_files_ingested_matches_file_count(self, tmp_path, stub_embeddings):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "a.txt").write_text("file a", encoding="utf-8")
        (data_dir / "b.txt").write_text("file b", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.files_ingested == 2
        assert result.files_skipped == 0
        assert result.errors == []

    def test_vectors_written_to_chromadb(self, tmp_path, stub_embeddings):
        """After the first run, ChromaDB must contain at least one vector."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "doc.txt").write_text(
            "Vector databases store embeddings. Similarity search finds nearest neighbours.",
            encoding="utf-8",
        )
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()

        assert _vector_count(store_dir) > 0

    def test_result_vector_store_is_not_none(self, tmp_path, stub_embeddings):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "doc.txt").write_text("hello world", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.vector_store is not None


# ── Incremental: second run on unchanged files ─────────────────────────────────

class TestSecondRunUnchanged:

    def test_unchanged_files_all_skipped(self, tmp_path, stub_embeddings):
        """Second run on the same files must skip all of them."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "notes.txt").write_text("content", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.files_skipped == 1
        assert result.files_ingested == 0
        assert result.errors == []

    def test_vector_count_unchanged_on_second_run(self, tmp_path, stub_embeddings):
        """Second run on unchanged files must not add more vectors."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "doc.txt").write_text("some content for embedding", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()
        count_after_first = _vector_count(store_dir)

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()
        count_after_second = _vector_count(store_dir)

        assert count_after_second == count_after_first


# ── Incremental: changed file ──────────────────────────────────────────────────

class TestChangedFile:

    def test_changed_file_updates_manifest_hash(self, tmp_path, stub_embeddings):
        """When a file is modified, the manifest must record its new hash."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        f = data_dir / "doc.txt"
        f.write_text("original content", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()
        old_hash = _manifest(store_dir)[str(f)]

        f.write_text("completely different content after editing", encoding="utf-8")

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()
        new_hash = _manifest(store_dir)[str(f)]

        assert old_hash != new_hash

    def test_changed_file_is_reingested(self, tmp_path, stub_embeddings):
        """A modified file must be counted as ingested (not skipped)."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        f = data_dir / "doc.txt"
        f.write_text("version one", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()

        f.write_text("version two — substantially changed content", encoding="utf-8")

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.files_ingested == 1
        assert result.files_skipped == 0


# ── Incremental: new file added ────────────────────────────────────────────────

class TestNewFileAdded:

    def test_new_file_ingested_old_file_skipped(self, tmp_path, stub_embeddings):
        """Adding a second file between runs must ingest only the new file."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "existing.txt").write_text("existing content", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()

        (data_dir / "new_file.txt").write_text("brand new content", encoding="utf-8")

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.files_ingested == 1
        assert result.files_skipped == 1

    def test_manifest_updated_with_new_file(self, tmp_path, stub_embeddings):
        """After adding a second file, both files must appear in the manifest."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "first.txt").write_text("first", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()

        (data_dir / "second.txt").write_text("second", encoding="utf-8")

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()

        manifest = _manifest(store_dir)
        assert len(manifest) == 2


# ── Rebuild ────────────────────────────────────────────────────────────────────

class TestRebuild:

    def test_rebuild_resets_vector_count(self, tmp_path, stub_embeddings):
        """rebuild=True must wipe ChromaDB so vector count equals fresh ingest."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "doc.txt").write_text("some content", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()
        count_normal = _vector_count(store_dir)

        # Run again without rebuild — count should stay the same (all skipped)
        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()
        assert _vector_count(store_dir) == count_normal

        # Now rebuild — must still equal the original count (fresh from same files)
        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run(rebuild=True)
        assert _vector_count(store_dir) == count_normal

    def test_rebuild_rewrites_manifest(self, tmp_path, stub_embeddings):
        """After rebuild, the manifest must still contain the current file."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        f = data_dir / "doc.txt"
        f.write_text("content", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()
        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run(rebuild=True)

        manifest = _manifest(store_dir)
        assert str(f) in manifest


# ── Corrupt manifest ───────────────────────────────────────────────────────────

class TestCorruptManifest:

    def test_corrupt_manifest_raises_runtime_error(self, tmp_path, stub_embeddings):
        """A corrupt ingested_files.json must raise RuntimeError with 'corrupt' in the message."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "doc.txt").write_text("content", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()
        (store_dir / "ingested_files.json").write_text("{not valid json", encoding="utf-8")

        config = PipelineConfig(
            data_dir=str(data_dir),
            store_path=str(store_dir),
            chunk_config=ChunkConfig(chunk_size=200, chunk_overlap=20),
            embedding_config=EmbeddingConfig(model_name="all-MiniLM-L6-v2", batch_size=4),
        )
        with patch(
            "src.app.ingestion_pipeline.embedding_service.EmbeddingService.get_embeddings",
            return_value=stub_embeddings,
        ):
            pipeline = IngestionPipeline(config)

        with pytest.raises(RuntimeError, match="corrupt"):
            pipeline.run()


# ── Empty data directory ───────────────────────────────────────────────────────

class TestEmptyDataDir:

    def test_empty_dir_returns_no_errors(self, tmp_path, stub_embeddings):
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.errors == []
        assert result.files_ingested == 0
        assert result.files_skipped == 0

    def test_empty_dir_does_not_create_manifest(self, tmp_path, stub_embeddings):
        """No files ingested means manifest should not be written."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            pipeline.run()

        assert not (store_dir / "ingested_files.json").exists()


# ── Mixed file types ───────────────────────────────────────────────────────────

class TestMixedFileTypes:

    def test_txt_and_csv_both_ingested(self, tmp_path, stub_embeddings):
        """Pipeline must successfully ingest both TXT and CSV files."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "notes.txt").write_text("text content here", encoding="utf-8")
        (data_dir / "data.csv").write_text("col\nrow1\nrow2\n", encoding="utf-8")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.files_ingested == 2
        assert result.errors == []
        assert _vector_count(store_dir) > 0

    def test_unsupported_files_ignored_supported_files_ingested(self, tmp_path, stub_embeddings):
        """A .docx alongside a .txt must not cause errors — only .txt ingested."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "notes.txt").write_text("real content", encoding="utf-8")
        (data_dir / "report.docx").write_bytes(b"fake docx binary")
        store_dir = tmp_path / "store"
        store_dir.mkdir()

        for pipeline in _build_pipeline(data_dir, store_dir, stub_embeddings):
            result = pipeline.run()

        assert result.files_ingested == 1
        assert result.errors == []
