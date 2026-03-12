"""
Unit tests for base_loader.py

Each test class covers one unit in isolation. LangChain loaders are mocked
so tests run without any real files or installed packages being called.

Test coverage:
  - compute_md5:      hash correctness, consistency, sensitivity to content changes
  - LoaderFactory:    correct class returned per extension, error on unsupported type,
                      register() adds new extensions with state restored after test
  - PDFDocumentLoader: file_type metadata added, delegates to PyPDFLoader
  - TextDocumentLoader: file_type metadata added, delegates to TextLoader
  - CSVDocumentLoader:  file_type metadata added, delegates to CSVLoader
  - DirectoryLoader:  new file loaded, unchanged file skipped, changed file re-processed,
                      missing directory raises, load error is non-fatal
"""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

from src.app.ingestion_pipeline.base_loader import (
    CSVDocumentLoader,
    DirectoryLoader,
    DocumentLoader,
    LoaderFactory,
    PDFDocumentLoader,
    TextDocumentLoader,
    compute_md5,
)


# ── compute_md5 ────────────────────────────────────────────────────────────────

class TestComputeMD5:

    def test_returns_32_char_hex_string(self, tmp_path):
        """MD5 digest is always a 32-character hex string."""
        f = tmp_path / "test.txt"
        f.write_bytes(b"hello world")
        result = compute_md5(f)
        assert isinstance(result, str)
        assert len(result) == 32

    def test_identical_content_produces_identical_hash(self, tmp_path):
        """Two files with the same bytes must hash identically."""
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_bytes(b"same content")
        f2.write_bytes(b"same content")
        assert compute_md5(f1) == compute_md5(f2)

    def test_different_content_produces_different_hash(self, tmp_path):
        """Any change in content must produce a different hash."""
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_bytes(b"content A")
        f2.write_bytes(b"content B")
        assert compute_md5(f1) != compute_md5(f2)

    def test_empty_file_has_deterministic_hash(self, tmp_path):
        """Empty file must produce a stable, known MD5."""
        f = tmp_path / "empty.txt"
        f.write_bytes(b"")
        # MD5 of empty string is always this value
        assert compute_md5(f) == "d41d8cd98f00b204e9800998ecf8427e"


# ── LoaderFactory ──────────────────────────────────────────────────────────────

class TestLoaderFactory:

    def test_pdf_extension_returns_pdf_loader(self, tmp_path):
        f = (tmp_path / "book.pdf")
        f.touch()
        assert isinstance(LoaderFactory.get_loader(f), PDFDocumentLoader)

    def test_txt_extension_returns_text_loader(self, tmp_path):
        f = (tmp_path / "notes.txt")
        f.touch()
        assert isinstance(LoaderFactory.get_loader(f), TextDocumentLoader)

    def test_csv_extension_returns_csv_loader(self, tmp_path):
        f = (tmp_path / "data.csv")
        f.touch()
        assert isinstance(LoaderFactory.get_loader(f), CSVDocumentLoader)

    def test_uppercase_extension_is_handled(self, tmp_path):
        """Extension matching must be case-insensitive (.PDF == .pdf)."""
        f = (tmp_path / "book.PDF")
        f.touch()
        assert isinstance(LoaderFactory.get_loader(f), PDFDocumentLoader)

    def test_unsupported_extension_raises_value_error(self, tmp_path):
        f = (tmp_path / "file.docx")
        f.touch()
        with pytest.raises(ValueError, match="Unsupported file type"):
            LoaderFactory.get_loader(f)

    def test_register_adds_new_extension(self, tmp_path):
        """LoaderFactory.register() must make a new extension usable via get_loader()."""
        class DummyLoader(DocumentLoader):
            def load(self):
                return []

        original = dict(LoaderFactory._registry)
        try:
            LoaderFactory.register(".xyz", DummyLoader)
            f = tmp_path / "file.xyz"
            f.touch()
            assert isinstance(LoaderFactory.get_loader(f), DummyLoader)
        finally:
            # Restore registry so this test cannot pollute other tests
            LoaderFactory._registry.clear()
            LoaderFactory._registry.update(original)


# ── PDFDocumentLoader ──────────────────────────────────────────────────────────

class TestPDFDocumentLoader:

    @patch("src.app.ingestion_pipeline.base_loader.PyPDFLoader")
    def test_adds_pdf_file_type_to_metadata(self, mock_loader_cls, tmp_path):
        """Each page Document must have file_type='pdf' in its metadata."""
        f = tmp_path / "book.pdf"
        f.touch()
        mock_doc = Document(page_content="page text", metadata={"source": str(f)})
        mock_loader_cls.return_value.load.return_value = [mock_doc]

        docs = PDFDocumentLoader(f).load()

        assert len(docs) == 1
        assert docs[0].metadata["file_type"] == "pdf"

    @patch("src.app.ingestion_pipeline.base_loader.PyPDFLoader")
    def test_delegates_to_pypdfloader(self, mock_loader_cls, tmp_path):
        """PDFDocumentLoader must call PyPDFLoader with the correct file path."""
        f = tmp_path / "book.pdf"
        f.touch()
        mock_loader_cls.return_value.load.return_value = []

        PDFDocumentLoader(f).load()

        mock_loader_cls.assert_called_once_with(str(f))


# ── TextDocumentLoader ─────────────────────────────────────────────────────────

class TestTextDocumentLoader:

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_adds_txt_file_type_to_metadata(self, mock_loader_cls, tmp_path):
        f = tmp_path / "notes.txt"
        f.touch()
        mock_doc = Document(page_content="some text", metadata={})
        mock_loader_cls.return_value.load.return_value = [mock_doc]

        docs = TextDocumentLoader(f).load()

        assert docs[0].metadata["file_type"] == "txt"

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_delegates_to_textloader(self, mock_loader_cls, tmp_path):
        f = tmp_path / "notes.txt"
        f.touch()
        mock_loader_cls.return_value.load.return_value = []

        TextDocumentLoader(f).load()

        mock_loader_cls.assert_called_once_with(str(f), encoding="utf-8")


# ── CSVDocumentLoader ──────────────────────────────────────────────────────────

class TestCSVDocumentLoader:

    @patch("src.app.ingestion_pipeline.base_loader.CSVLoader")
    def test_adds_csv_file_type_to_all_rows(self, mock_loader_cls, tmp_path):
        """Every row Document must have file_type='csv'."""
        f = tmp_path / "data.csv"
        f.touch()
        mock_docs = [Document(page_content=f"row{i}", metadata={}) for i in range(3)]
        mock_loader_cls.return_value.load.return_value = mock_docs

        docs = CSVDocumentLoader(f).load()

        assert len(docs) == 3
        assert all(d.metadata["file_type"] == "csv" for d in docs)


# ── DirectoryLoader ────────────────────────────────────────────────────────────

class TestDirectoryLoader:

    # Helper: write a real txt file so compute_md5 can hash it
    def _write_txt(self, directory: Path, name: str, content: str) -> Path:
        f = directory / name
        f.write_text(content, encoding="utf-8")
        return f

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_new_file_is_loaded_and_hash_recorded(self, mock_loader_cls, tmp_path):
        """A file absent from the manifest must be loaded and added to new_file_hashes."""
        self._write_txt(tmp_path, "new.txt", "new content")
        mock_loader_cls.return_value.load.return_value = [
            Document(page_content="new content", metadata={})
        ]

        docs, new_hashes, _ = DirectoryLoader().load(str(tmp_path), manifest={})

        assert len(docs) == 1
        assert len(new_hashes) == 1

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_unchanged_file_is_skipped(self, mock_loader_cls, tmp_path):
        """A file whose path AND hash already appear in the manifest must be skipped."""
        f = self._write_txt(tmp_path, "existing.txt", "same content")
        from src.app.ingestion_pipeline.base_loader import compute_md5
        manifest = {str(f): compute_md5(f)}

        docs, new_hashes, _ = DirectoryLoader().load(str(tmp_path), manifest=manifest)

        assert docs == []
        assert new_hashes == {}
        mock_loader_cls.assert_not_called()

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_changed_file_is_reprocessed(self, mock_loader_cls, tmp_path):
        """A file whose path is in the manifest but hash differs must be re-loaded."""
        f = self._write_txt(tmp_path, "changed.txt", "updated content")
        manifest = {str(f): "old_hash_that_will_not_match"}
        mock_loader_cls.return_value.load.return_value = [
            Document(page_content="updated content", metadata={})
        ]

        docs, new_hashes, _ = DirectoryLoader().load(str(tmp_path), manifest=manifest)

        assert len(docs) == 1
        assert str(f) in new_hashes

    def test_missing_directory_raises_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            DirectoryLoader().load("/nonexistent/path/xyz", manifest={})

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_load_error_is_non_fatal(self, mock_loader_cls, tmp_path):
        """A corrupt or unreadable file must not crash the pipeline — just log and skip."""
        self._write_txt(tmp_path, "bad.txt", "content")
        mock_loader_cls.return_value.load.side_effect = RuntimeError("corrupt")

        docs, new_hashes, _ = DirectoryLoader().load(str(tmp_path), manifest={})

        assert docs == []
        assert new_hashes == {}

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_only_supported_extensions_are_scanned(self, mock_loader_cls, tmp_path):
        """Unsupported files (e.g. .docx) in the directory must be silently ignored."""
        self._write_txt(tmp_path, "valid.txt", "valid")
        (tmp_path / "ignored.docx").write_text("ignored")
        mock_loader_cls.return_value.load.return_value = [
            Document(page_content="valid", metadata={})
        ]

        _, new_hashes, __ = DirectoryLoader().load(str(tmp_path), manifest={})

        # Only the .txt file should appear — not the .docx
        assert len(new_hashes) == 1


# ── DirectoryLoader logging ────────────────────────────────────────────────────

class TestDirectoryLoaderLogging:
    """Verify that the step-level INPUT/OUTPUT log lines are emitted."""

    def _write_txt(self, directory: Path, name: str, content: str) -> Path:
        f = directory / name
        f.write_text(content, encoding="utf-8")
        return f

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_load_line_logged_for_new_file(self, mock_loader_cls, tmp_path, caplog):
        """A newly loaded file must emit a LOAD line at INFO level."""
        self._write_txt(tmp_path, "notes.txt", "hello world")
        mock_loader_cls.return_value.load.return_value = [
            Document(page_content="hello world", metadata={})
        ]

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.base_loader"):
            DirectoryLoader().load(str(tmp_path), manifest={})

        assert any("LOAD" in r.message for r in caplog.records)

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_skip_line_logged_for_unchanged_file(self, mock_loader_cls, tmp_path, caplog):
        """An unchanged file must emit a SKIP line at INFO level."""
        f = self._write_txt(tmp_path, "notes.txt", "same content")
        manifest = {str(f): compute_md5(f)}

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.base_loader"):
            DirectoryLoader().load(str(tmp_path), manifest=manifest)

        assert any("SKIP" in r.message for r in caplog.records)

    @patch("src.app.ingestion_pipeline.base_loader.TextLoader")
    def test_output_summary_logged(self, mock_loader_cls, tmp_path, caplog):
        """Load must emit an Output summary line showing doc count and char count."""
        self._write_txt(tmp_path, "notes.txt", "some content here")
        mock_loader_cls.return_value.load.return_value = [
            Document(page_content="some content here", metadata={})
        ]

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.base_loader"):
            DirectoryLoader().load(str(tmp_path), manifest={})

        assert any("Output" in r.message for r in caplog.records)
