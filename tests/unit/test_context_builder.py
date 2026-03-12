"""
Unit tests for context_builder.py

No external dependencies — all logic is pure Python.

Test coverage:
  - ContextConfig defaults
  - build() returns empty string for empty chunks
  - _clean_chunks collapses multiple newlines and spaces
  - _deduplicate removes near-identical chunks (same first 200 chars)
  - _deduplicate keeps distinct chunks
  - _trim_to_budget keeps chunks within char budget
  - _trim_to_budget always keeps at least one chunk even over budget
  - _format numbers chunks starting from [1]
  - _format includes source filename when include_source=True
  - _format excludes source when include_source=False
  - build() full pipeline: clean → dedup → sort → trim → format
"""

import pytest
from langchain_core.documents import Document

from src.app.rag_pipeline.context_builder import ContextBuilder, ContextConfig
from src.app.rag_pipeline.retriever import RetrievedChunk


# ── Helpers ────────────────────────────────────────────────────────────────────

def _chunk(text: str, source: str = "doc.txt", score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        document=Document(page_content=text, metadata={"source": source}),
        score=score,
        rank=1,
    )


def _builder(token_budget: int = 3000, include_source: bool = True) -> ContextBuilder:
    return ContextBuilder(ContextConfig(token_budget=token_budget, include_source=include_source))


# ── ContextConfig ──────────────────────────────────────────────────────────────

class TestContextConfig:

    def test_default_token_budget(self):
        assert ContextConfig().token_budget == 3000

    def test_default_chars_per_token(self):
        assert ContextConfig().chars_per_token == 4.0

    def test_default_include_source(self):
        assert ContextConfig().include_source is True


# ── build() edge cases ─────────────────────────────────────────────────────────

class TestBuildEdgeCases:

    def test_empty_input_returns_empty_string(self):
        """build() with no chunks must return an empty string."""
        assert _builder().build([]) == ""

    def test_single_chunk_produces_output(self):
        """A single chunk must produce a non-empty context string."""
        result = _builder().build([_chunk("Some content here.")])
        assert "Some content here." in result


# ── _clean_chunks ──────────────────────────────────────────────────────────────

class TestCleanChunks:

    def test_multiple_newlines_collapsed(self):
        """Three or more consecutive newlines must be collapsed to two."""
        builder = _builder()
        chunk = _chunk("line1\n\n\n\nline2")
        cleaned = builder._clean_chunks([chunk])
        assert "\n\n\n" not in cleaned[0].document.page_content

    def test_multiple_spaces_collapsed(self):
        """Multiple consecutive spaces must be reduced to a single space."""
        builder = _builder()
        chunk = _chunk("word1    word2")
        cleaned = builder._clean_chunks([chunk])
        assert "    " not in cleaned[0].document.page_content
        assert "word1 word2" in cleaned[0].document.page_content

    def test_empty_text_chunks_removed(self):
        """Chunks that are empty after cleaning must be dropped."""
        builder = _builder()
        chunks = [_chunk("   \n\n  "), _chunk("real content")]
        cleaned = builder._clean_chunks(chunks)
        assert len(cleaned) == 1
        assert cleaned[0].document.page_content == "real content"


# ── _deduplicate ───────────────────────────────────────────────────────────────

class TestDeduplicate:

    def test_identical_chunks_deduplicated(self):
        """Two chunks with the same text must be reduced to one."""
        builder = _builder()
        chunks = [_chunk("same content"), _chunk("same content")]
        result = builder._deduplicate(chunks)
        assert len(result) == 1

    def test_near_identical_first_200_chars_deduplicated(self):
        """Chunks whose first 200 normalised chars match must be deduplicated."""
        builder = _builder()
        base = "a" * 200
        chunk1 = _chunk(base + " extra stuff A")
        chunk2 = _chunk(base + " extra stuff B")
        result = builder._deduplicate([chunk1, chunk2])
        assert len(result) == 1

    def test_distinct_chunks_all_kept(self):
        """Chunks with different content must all be kept."""
        builder = _builder()
        chunks = [_chunk("content alpha"), _chunk("content beta"), _chunk("content gamma")]
        result = builder._deduplicate(chunks)
        assert len(result) == 3

    def test_first_of_duplicates_is_kept(self):
        """When duplicates exist, the first occurrence must be kept."""
        builder = _builder()
        c1 = _chunk("same", score=0.9)
        c2 = _chunk("same", score=0.5)
        result = builder._deduplicate([c1, c2])
        assert result[0] is c1


# ── _trim_to_budget ────────────────────────────────────────────────────────────

class TestTrimToBudget:

    def test_chunks_within_budget_all_kept(self):
        """Chunks that fit within the token budget must all be returned."""
        builder = ContextBuilder(ContextConfig(token_budget=1000, chars_per_token=4.0))
        # 3 chunks × 10 chars = 30 chars, budget = 4000 chars
        chunks = [_chunk("short text") for _ in range(3)]
        result = builder._trim_to_budget(chunks)
        assert len(result) == 3

    def test_chunks_exceeding_budget_trimmed(self):
        """Chunks that push over the budget must be dropped."""
        # Budget = 50 tokens × 4 chars = 200 chars total
        builder = ContextBuilder(ContextConfig(token_budget=50, chars_per_token=4.0))
        # Each chunk is 100 chars — only 2 fit (200 char budget)
        chunks = [_chunk("x" * 100) for _ in range(5)]
        result = builder._trim_to_budget(chunks)
        assert len(result) == 2

    def test_always_keeps_at_least_one_chunk(self):
        """Even when a single chunk exceeds the budget, it must still be returned."""
        builder = ContextBuilder(ContextConfig(token_budget=1, chars_per_token=1.0))
        chunk = _chunk("this is a very long chunk that exceeds the budget")
        result = builder._trim_to_budget([chunk])
        assert len(result) == 1


# ── _format ────────────────────────────────────────────────────────────────────

class TestFormat:

    def test_chunks_numbered_from_one(self):
        """First chunk must be labelled [1], second [2], etc."""
        builder = _builder()
        chunks = [_chunk("first"), _chunk("second")]
        output = builder._format(chunks)
        assert "[1]" in output
        assert "[2]" in output

    def test_chunk_content_included(self):
        """Each chunk's page_content must appear in the formatted output."""
        builder = _builder()
        chunks = [_chunk("unique content abc")]
        output = builder._format(chunks)
        assert "unique content abc" in output

    def test_source_filename_included_when_enabled(self):
        """When include_source=True, the source filename must appear in headers."""
        builder = _builder(include_source=True)
        chunks = [_chunk("text", source="/data/books/rag_guide.pdf")]
        output = builder._format(chunks)
        assert "rag_guide.pdf" in output

    def test_source_omitted_when_disabled(self):
        """When include_source=False, no source reference must appear."""
        builder = _builder(include_source=False)
        chunks = [_chunk("text", source="/data/books/rag_guide.pdf")]
        output = builder._format(chunks)
        assert "rag_guide.pdf" not in output

    def test_chunks_separated_by_divider(self):
        """Multiple chunks must be separated by a divider line."""
        builder = _builder()
        chunks = [_chunk("alpha"), _chunk("beta")]
        output = builder._format(chunks)
        assert "---" in output


# ── build() full pipeline ─────────────────────────────────────────────────────

class TestBuildPipeline:

    def test_pipeline_produces_numbered_context(self):
        """Full build() must produce numbered, formatted context."""
        builder = _builder()
        chunks = [
            _chunk("RAG stands for Retrieval-Augmented Generation.", score=0.9),
            _chunk("ChromaDB is a vector database.", score=0.7),
        ]
        result = builder.build(chunks)
        assert "[1]" in result
        assert "[2]" in result
        assert "RAG stands" in result

    def test_higher_score_chunk_appears_first(self):
        """The chunk with the highest score must appear first in the output."""
        builder = _builder()
        low = _chunk("low score content", score=0.3)
        high = _chunk("high score content", score=0.9)
        result = builder.build([low, high])
        assert result.index("high score content") < result.index("low score content")
