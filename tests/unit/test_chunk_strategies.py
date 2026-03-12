"""
Unit tests for chunk_strategies.py

Test coverage:
  - ChunkConfig:                   default values
  - RecursiveCharacterChunkStrategy: splits long docs, keeps short docs whole,
                                     adds chunk_index, handles empty input
  - RowChunkStrategy:              pass-through behaviour, adds chunk_index,
                                   handles empty input
  - ChunkStrategySelector:         csv → RowChunkStrategy, others → Recursive
  - DocumentChunker:               routes by file_type, handles mixed types,
                                   handles empty input
"""

import logging

import pytest
from langchain_core.documents import Document

from src.app.ingestion_pipeline.chunk_strategies import (
    ChunkConfig,
    ChunkStrategySelector,
    DocumentChunker,
    RecursiveCharacterChunkStrategy,
    RowChunkStrategy,
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def make_doc(content: str, file_type: str = "txt") -> Document:
    """Create a Document with the given content and file_type metadata."""
    return Document(page_content=content, metadata={"file_type": file_type, "source": "test"})


# ── ChunkConfig ────────────────────────────────────────────────────────────────

class TestChunkConfig:

    def test_default_chunk_size(self):
        assert ChunkConfig().chunk_size == 1000

    def test_default_chunk_overlap(self):
        assert ChunkConfig().chunk_overlap == 200

    def test_custom_values_are_accepted(self):
        config = ChunkConfig(chunk_size=500, chunk_overlap=50)
        assert config.chunk_size == 500
        assert config.chunk_overlap == 50


# ── RecursiveCharacterChunkStrategy ───────────────────────────────────────────

class TestRecursiveCharacterChunkStrategy:

    def test_long_document_is_split_into_multiple_chunks(self):
        """Content exceeding chunk_size must produce more than one chunk."""
        strategy = RecursiveCharacterChunkStrategy(ChunkConfig(chunk_size=50, chunk_overlap=10))
        doc = make_doc("word " * 100)   # 500 characters
        chunks = strategy.split([doc])
        assert len(chunks) > 1

    def test_short_document_stays_as_one_chunk(self):
        """Content well below chunk_size must not be split."""
        strategy = RecursiveCharacterChunkStrategy(ChunkConfig(chunk_size=1000, chunk_overlap=200))
        doc = make_doc("short text")
        chunks = strategy.split([doc])
        assert len(chunks) == 1

    def test_chunk_index_is_sequential(self):
        """chunk_index is assigned by DocumentChunker (the orchestrator), not by the strategy.
        Verify via the orchestrator to test the real public contract."""
        chunker = DocumentChunker(ChunkConfig(chunk_size=50, chunk_overlap=5))
        doc = make_doc("word " * 60)
        chunks = chunker.chunk([doc])
        for i, chunk in enumerate(chunks):
            assert chunk.metadata["chunk_index"] == i

    def test_empty_input_returns_empty_list(self):
        strategy = RecursiveCharacterChunkStrategy(ChunkConfig())
        assert strategy.split([]) == []

    def test_multiple_documents_are_all_chunked(self):
        """All documents in the list must contribute chunks."""
        strategy = RecursiveCharacterChunkStrategy(ChunkConfig(chunk_size=50, chunk_overlap=5))
        docs = [make_doc("word " * 30), make_doc("word " * 30)]
        chunks = strategy.split(docs)
        assert len(chunks) > 2  # Each doc produces at least one chunk


# ── RowChunkStrategy ───────────────────────────────────────────────────────────

class TestRowChunkStrategy:

    def test_all_rows_pass_through_unchanged(self):
        """CSV rows must not be split further — count in == count out."""
        strategy = RowChunkStrategy()
        docs = [make_doc(f"row {i}", "csv") for i in range(5)]
        chunks = strategy.split(docs)
        assert len(chunks) == 5

    def test_chunk_index_is_added_to_each_row(self):
        """chunk_index is assigned by DocumentChunker (the orchestrator), not by the strategy.
        Verify via the orchestrator to test the real public contract."""
        chunker = DocumentChunker(ChunkConfig())
        docs = [make_doc("row", "csv") for _ in range(3)]
        chunks = chunker.chunk(docs)
        assert [c.metadata["chunk_index"] for c in chunks] == [0, 1, 2]

    def test_page_content_is_preserved(self):
        """Row content must not be modified."""
        strategy = RowChunkStrategy()
        docs = [make_doc("original content", "csv")]
        chunks = strategy.split(docs)
        assert chunks[0].page_content == "original content"

    def test_empty_input_returns_empty_list(self):
        assert RowChunkStrategy().split([]) == []


# ── ChunkStrategySelector ──────────────────────────────────────────────────────

class TestChunkStrategySelector:

    def test_csv_file_type_returns_row_strategy(self):
        selector = ChunkStrategySelector(ChunkConfig())
        assert isinstance(selector.get_strategy("csv"), RowChunkStrategy)

    def test_pdf_file_type_returns_recursive_strategy(self):
        selector = ChunkStrategySelector(ChunkConfig())
        assert isinstance(selector.get_strategy("pdf"), RecursiveCharacterChunkStrategy)

    def test_txt_file_type_returns_recursive_strategy(self):
        selector = ChunkStrategySelector(ChunkConfig())
        assert isinstance(selector.get_strategy("txt"), RecursiveCharacterChunkStrategy)

    def test_unknown_file_type_falls_back_to_recursive_strategy(self):
        """Unrecognised types default to the general-purpose recursive strategy."""
        selector = ChunkStrategySelector(ChunkConfig())
        assert isinstance(selector.get_strategy("unknown"), RecursiveCharacterChunkStrategy)

    def test_same_strategy_instance_reused_for_same_type(self):
        """Selector must not create a new instance on every call."""
        selector = ChunkStrategySelector(ChunkConfig())
        s1 = selector.get_strategy("pdf")
        s2 = selector.get_strategy("pdf")
        assert s1 is s2


# ── DocumentChunker ────────────────────────────────────────────────────────────

class TestDocumentChunker:

    def test_csv_documents_are_routed_to_row_strategy(self):
        """CSV docs must use RowChunkStrategy — row count in == chunk count out."""
        chunker = DocumentChunker(ChunkConfig())
        docs = [make_doc(f"row {i}", "csv") for i in range(4)]
        chunks = chunker.chunk(docs)
        assert len(chunks) == 4

    def test_txt_documents_are_routed_to_recursive_strategy(self):
        """Text docs long enough to split must produce more chunks than input docs."""
        chunker = DocumentChunker(ChunkConfig(chunk_size=50, chunk_overlap=5))
        docs = [make_doc("word " * 100, "txt")]
        chunks = chunker.chunk(docs)
        assert len(chunks) > 1

    def test_mixed_file_types_are_handled_correctly(self):
        """CSV rows and text docs in the same call must both be processed."""
        chunker = DocumentChunker(ChunkConfig(chunk_size=50, chunk_overlap=5))
        docs = [
            make_doc("csv row", "csv"),
            make_doc("word " * 50, "txt"),
        ]
        chunks = chunker.chunk(docs)
        # At minimum: 1 CSV row + at least 1 text chunk
        assert len(chunks) >= 2

    def test_document_without_file_type_defaults_to_recursive(self):
        """A doc missing file_type metadata must be processed, not crash."""
        chunker = DocumentChunker(ChunkConfig())
        doc = Document(page_content="some text", metadata={})   # no file_type key
        chunks = chunker.chunk([doc])
        assert len(chunks) >= 1

    def test_empty_input_returns_empty_list(self):
        chunker = DocumentChunker(ChunkConfig())
        assert chunker.chunk([]) == []


# ── DocumentChunker logging ────────────────────────────────────────────────────

class TestDocumentChunkerLogging:
    """Verify that the step-level INPUT/OUTPUT log lines are emitted."""

    def test_input_summary_logged(self, caplog):
        """chunk() must log an Input line showing doc count and type breakdown."""
        chunker = DocumentChunker(ChunkConfig())
        docs = [make_doc("some text", "txt")]

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.chunk_strategies"):
            chunker.chunk(docs)

        assert any("Input" in r.message for r in caplog.records)

    def test_output_summary_logged(self, caplog):
        """chunk() must log an Output line showing chunk count and avg size."""
        chunker = DocumentChunker(ChunkConfig())
        docs = [make_doc("some text", "txt")]

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.chunk_strategies"):
            chunker.chunk(docs)

        assert any("Output" in r.message for r in caplog.records)

    def test_strategy_name_logged_per_type(self, caplog):
        """Each file type group must log the strategy name used."""
        chunker = DocumentChunker(ChunkConfig())
        docs = [make_doc("row data", "csv")]

        with caplog.at_level(logging.INFO, logger="src.app.ingestion_pipeline.chunk_strategies"):
            chunker.chunk(docs)

        # CSV should use RowChunk strategy
        assert any("Row" in r.message for r in caplog.records)
