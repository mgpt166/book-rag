"""
Unit tests for ingestion_pipeline.py

All service classes (DirectoryLoader, DocumentChunker, VectorDBFactory) are
mocked so the orchestrator logic is tested in complete isolation — no files,
no models, no FAISS or Chroma.

Test coverage:
  - PipelineConfig:    default values
  - PipelineResult:    default field values
  - IngestionPipeline.run:
      happy path (files found → chunked → stored → manifest updated),
      early exit when no new files,
      load error captured in result.errors,
      chunk error captured in result.errors,
      embed+store error captured in result.errors,
      rebuild=True is forwarded to VectorDBFactory,
      delete_by_source called for changed files (incremental update),
      delete_by_source NOT called when rebuild=True
  - _load_manifest:    returns {} when file is missing, reads existing file
  - _update_manifest:  merges and writes combined manifest to disk
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.app.ingestion_pipeline.chunk_strategies import ChunkConfig
from src.app.ingestion_pipeline.embedding_service import EmbeddingConfig
from src.app.ingestion_pipeline.ingestion_pipeline import (
    IngestionPipeline,
    PipelineConfig,
    PipelineResult,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_config(tmp_path: Path) -> PipelineConfig:
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "store").mkdir(exist_ok=True)
    return PipelineConfig(
        data_dir=str(tmp_path / "data"),
        store_path=str(tmp_path / "store"),
    )


def make_docs(n: int, file_type: str = "txt") -> list[Document]:
    return [Document(page_content=f"doc {i}", metadata={"file_type": file_type}) for i in range(n)]


# ── PipelineConfig ─────────────────────────────────────────────────────────────

class TestPipelineConfig:

    def test_default_chunk_config_is_created(self, tmp_path):
        config = make_config(tmp_path)
        assert isinstance(config.chunk_config, ChunkConfig)

    def test_default_embedding_config_is_created(self, tmp_path):
        config = make_config(tmp_path)
        assert isinstance(config.embedding_config, EmbeddingConfig)


# ── PipelineResult ─────────────────────────────────────────────────────────────

class TestPipelineResult:

    def test_all_list_fields_default_to_empty(self):
        result = PipelineResult(data_dir="data/")
        assert result.documents == []
        assert result.chunks == []
        assert result.errors == []

    def test_counters_default_to_zero(self):
        result = PipelineResult(data_dir="data/")
        assert result.files_ingested == 0
        assert result.files_skipped == 0

    def test_vector_store_defaults_to_none(self):
        result = PipelineResult(data_dir="data/")
        assert result.vector_store is None


# ── IngestionPipeline.run — happy path ────────────────────────────────────────

class TestIngestionPipelineRun:

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.VectorDBFactory")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_full_pipeline_succeeds(
        self, mock_loader_cls, mock_chunker_cls, mock_factory_cls, tmp_path
    ):
        """Happy path: load → chunk → embed+store should complete with no errors."""
        config = make_config(tmp_path)
        docs = make_docs(2)
        chunks = make_docs(4)

        mock_loader_cls.return_value.load.return_value = (docs, {"/file.txt": "abc"}, 0)
        mock_chunker_cls.return_value.chunk.return_value = chunks
        mock_store = MagicMock()
        mock_factory_cls.create.return_value = mock_store

        result = IngestionPipeline(config).run()

        # result.documents is cleared after chunking to free memory (by design)
        assert result.documents == []
        assert result.chunks == chunks
        assert result.errors == []
        mock_store.embed_and_store.assert_called_once()
        mock_store.save.assert_called_once()

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.VectorDBFactory")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_manifest_is_updated_after_successful_run(
        self, mock_loader_cls, mock_chunker_cls, mock_factory_cls, tmp_path
    ):
        """After a successful run, ingested_files.json must exist on disk."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.return_value = (make_docs(1), {"/f.txt": "hash1"}, 0)
        mock_chunker_cls.return_value.chunk.return_value = make_docs(1)
        mock_factory_cls.create.return_value = MagicMock()

        IngestionPipeline(config).run()

        manifest_path = Path(config.store_path) / "ingested_files.json"
        assert manifest_path.exists()


# ── Early exit ─────────────────────────────────────────────────────────────────

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_early_exit_when_no_new_files(self, mock_loader_cls, tmp_path):
        """When all files are already ingested, the pipeline must exit after Step 1."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.return_value = ([], {}, 0)

        result = IngestionPipeline(config).run()

        assert result.documents == []
        assert result.chunks == []
        assert result.errors == []


# ── Error handling ─────────────────────────────────────────────────────────────

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_load_error_is_captured_in_errors(self, mock_loader_cls, tmp_path):
        """A FileNotFoundError in the load step must appear in result.errors."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.side_effect = FileNotFoundError("data dir missing")

        result = IngestionPipeline(config).run()

        assert len(result.errors) == 1
        assert "Load step failed" in result.errors[0]

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_chunk_error_is_captured_in_errors(
        self, mock_loader_cls, mock_chunker_cls, tmp_path
    ):
        """An error in the chunk step must appear in result.errors."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.return_value = (make_docs(1), {"/f.txt": "h"}, 0)
        mock_chunker_cls.return_value.chunk.side_effect = RuntimeError("splitter failure")

        result = IngestionPipeline(config).run()

        assert any("Chunk step failed" in e for e in result.errors)

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.VectorDBFactory")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_embed_store_error_is_captured_in_errors(
        self, mock_loader_cls, mock_chunker_cls, mock_factory_cls, tmp_path
    ):
        """An error in the embed+store step must appear in result.errors."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.return_value = (make_docs(1), {"/f.txt": "h"}, 0)
        mock_chunker_cls.return_value.chunk.return_value = make_docs(1)
        mock_factory_cls.create.side_effect = RuntimeError("FAISS failed")

        result = IngestionPipeline(config).run()

        assert any("Embed+store step failed" in e for e in result.errors)

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.VectorDBFactory")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_manifest_not_updated_when_errors_occur(
        self, mock_loader_cls, mock_chunker_cls, mock_factory_cls, tmp_path
    ):
        """Manifest must NOT be written if the pipeline encountered errors."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.return_value = (make_docs(1), {"/f.txt": "h"}, 0)
        mock_chunker_cls.return_value.chunk.return_value = make_docs(1)
        mock_factory_cls.create.side_effect = RuntimeError("FAISS failed")

        IngestionPipeline(config).run()

        manifest_path = Path(config.store_path) / "ingested_files.json"
        assert not manifest_path.exists()


# ── rebuild flag ───────────────────────────────────────────────────────────────

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.VectorDBFactory")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_rebuild_flag_is_forwarded_to_factory(
        self, mock_loader_cls, mock_chunker_cls, mock_factory_cls, tmp_path
    ):
        """rebuild=True must be passed through to VectorDBFactory.create()."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.return_value = (make_docs(1), {"/f.txt": "h"}, 0)
        mock_chunker_cls.return_value.chunk.return_value = make_docs(1)
        mock_factory_cls.create.return_value = MagicMock()

        IngestionPipeline(config).run(rebuild=True)

        _, kwargs = mock_factory_cls.create.call_args
        assert kwargs["rebuild"] is True

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.VectorDBFactory")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_delete_by_source_called_for_changed_files(
        self, mock_loader_cls, mock_chunker_cls, mock_factory_cls, tmp_path
    ):
        """When a file was already in the manifest (changed), delete_by_source must be called."""
        config = make_config(tmp_path)
        # Write an existing manifest so the pipeline treats /f.txt as a *changed* file
        manifest_path = Path(config.store_path) / "ingested_files.json"
        manifest_path.write_text(json.dumps({"/f.txt": "old_hash"}), encoding="utf-8")

        mock_loader_cls.return_value.load.return_value = (make_docs(1), {"/f.txt": "new_hash"}, 0)
        mock_chunker_cls.return_value.chunk.return_value = make_docs(1)
        mock_store = MagicMock()
        mock_factory_cls.create.return_value = mock_store

        IngestionPipeline(config).run(rebuild=False)

        mock_store.delete_by_source.assert_called_once_with(["/f.txt"])

    @patch("src.app.ingestion_pipeline.ingestion_pipeline.VectorDBFactory")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DocumentChunker")
    @patch("src.app.ingestion_pipeline.ingestion_pipeline.DirectoryLoader")
    def test_delete_by_source_not_called_on_rebuild(
        self, mock_loader_cls, mock_chunker_cls, mock_factory_cls, tmp_path
    ):
        """When rebuild=True, delete_by_source must NOT be called (full rebuild skips deletion)."""
        config = make_config(tmp_path)
        mock_loader_cls.return_value.load.return_value = (make_docs(1), {"/f.txt": "h"}, 0)
        mock_chunker_cls.return_value.chunk.return_value = make_docs(1)
        mock_store = MagicMock()
        mock_factory_cls.create.return_value = mock_store

        IngestionPipeline(config).run(rebuild=True)

        mock_store.delete_by_source.assert_not_called()


# ── Manifest helpers ───────────────────────────────────────────────────────────

class TestManifestHelpers:

    def test_load_manifest_returns_empty_dict_when_file_missing(self, tmp_path):
        config = make_config(tmp_path)
        pipeline = IngestionPipeline(config)
        assert pipeline._load_manifest() == {}

    def test_load_manifest_reads_existing_json(self, tmp_path):
        config = make_config(tmp_path)
        manifest_data = {"/data/book.pdf": "abc123"}
        (Path(config.store_path) / "ingested_files.json").write_text(
            json.dumps(manifest_data), encoding="utf-8"
        )
        pipeline = IngestionPipeline(config)
        assert pipeline._load_manifest() == manifest_data

    def test_update_manifest_merges_and_writes_to_disk(self, tmp_path):
        config = make_config(tmp_path)
        pipeline = IngestionPipeline(config)

        existing = {"/old.txt": "oldhash"}
        new = {"/new.txt": "newhash"}
        pipeline._update_manifest(existing, new)

        written = json.loads(
            (Path(config.store_path) / "ingested_files.json").read_text(encoding="utf-8")
        )
        assert written == {"/old.txt": "oldhash", "/new.txt": "newhash"}

    def test_update_manifest_overwrites_changed_file_hash(self, tmp_path):
        """If a file hash changed, the new hash must replace the old one."""
        config = make_config(tmp_path)
        pipeline = IngestionPipeline(config)

        existing = {"/file.txt": "old_hash"}
        new = {"/file.txt": "new_hash"}
        pipeline._update_manifest(existing, new)

        written = json.loads(
            (Path(config.store_path) / "ingested_files.json").read_text(encoding="utf-8")
        )
        assert written["/file.txt"] == "new_hash"

    def test_load_manifest_raises_on_corrupt_json(self, tmp_path):
        """A corrupt manifest must raise RuntimeError rather than silently returning {}."""
        config = make_config(tmp_path)
        (Path(config.store_path) / "ingested_files.json").write_text(
            "not valid json {{{{", encoding="utf-8"
        )
        pipeline = IngestionPipeline(config)
        with pytest.raises(RuntimeError, match="corrupt"):
            pipeline._load_manifest()
