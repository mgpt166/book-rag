"""
Unit tests for src/app/rag_pipeline/query_understanding.py

Coverage:
  - clean_query:          whitespace normalisation, empty input, truncation
  - rewrite_query:        LLM success, LLM failure fallback, empty-string fallback
  - QueryConfig:          default field values
  - QueryResult:          field names
  - QueryProcessor.process: full result with rewrite, skip-rewrite path,
                            max_query_length truncation

All LLM calls are mocked — no network access.
"""

from unittest.mock import MagicMock

import pytest

from src.app.rag_pipeline.query_understanding import (
    QueryConfig,
    QueryProcessor,
    QueryResult,
    clean_query,
    rewrite_query,
)
from src.app.rag_pipeline.llm_service import LLMResponse, TokenUsage


# ── QueryConfig ────────────────────────────────────────────────────────────────

class TestQueryConfig:

    def test_enable_rewrite_defaults_to_true(self):
        """enable_rewrite should be True so the LLM rewrite is on by default."""
        assert QueryConfig().enable_rewrite is True

    def test_max_query_length_default(self):
        """Default max_query_length should be 500 characters."""
        assert QueryConfig().max_query_length == 500


# ── clean_query ────────────────────────────────────────────────────────────────

class TestCleanQuery:

    def test_strips_leading_whitespace(self):
        """Leading spaces/tabs should be removed."""
        assert clean_query("   hello") == "hello"

    def test_strips_trailing_whitespace(self):
        """Trailing spaces/tabs should be removed."""
        assert clean_query("hello   ") == "hello"

    def test_collapses_internal_spaces(self):
        """Multiple internal spaces should collapse to one space."""
        assert clean_query("hello   world") == "hello world"

    def test_collapses_tabs(self):
        """Tabs within the string should be collapsed to a single space."""
        assert clean_query("hello\tworld") == "hello world"

    def test_collapses_newlines(self):
        """Newlines within the string should be collapsed to a single space."""
        assert clean_query("hello\nworld") == "hello world"

    def test_collapses_mixed_whitespace(self):
        """A mix of spaces, tabs, and newlines should all collapse to one space."""
        assert clean_query("hello \t\n world") == "hello world"

    def test_returns_empty_string_for_empty_input(self):
        """An empty string should return an empty string without error."""
        assert clean_query("") == ""

    def test_returns_empty_string_for_whitespace_only(self):
        """A whitespace-only string should be treated as empty after stripping."""
        assert clean_query("   ") == ""

    def test_single_word_unchanged(self):
        """A single word with no extra whitespace should be returned as-is."""
        assert clean_query("python") == "python"


# ── rewrite_query ──────────────────────────────────────────────────────────────

class TestRewriteQuery:

    def _make_llm(self, content: str = "rewritten query"):
        """Build a mock LLMService that returns the given content string."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content=content,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
        )
        return mock_llm

    def test_returns_llm_output_on_success(self):
        """When LLM succeeds, the rewritten query should be the LLM's response."""
        mock_llm = self._make_llm("expanded search query about RAG")
        result = rewrite_query("what is RAG?", mock_llm)
        assert result == "expanded search query about RAG"

    def test_llm_output_is_stripped(self):
        """Surrounding whitespace in the LLM response must be stripped."""
        mock_llm = self._make_llm("  trimmed output  ")
        result = rewrite_query("query", mock_llm)
        assert result == "trimmed output"

    def test_falls_back_to_original_on_llm_exception(self):
        """When LLM raises an exception, the original query should be returned."""
        mock_llm = MagicMock()
        mock_llm.generate.side_effect = RuntimeError("API down")
        result = rewrite_query("original query", mock_llm)
        assert result == "original query"

    def test_falls_back_when_llm_returns_empty_string(self):
        """When LLM returns an empty string, the original query should be returned."""
        mock_llm = self._make_llm("")
        result = rewrite_query("original query", mock_llm)
        assert result == "original query"

    def test_falls_back_when_llm_returns_whitespace_only(self):
        """A whitespace-only LLM response should be treated as empty and fall back."""
        mock_llm = self._make_llm("   ")
        result = rewrite_query("original query", mock_llm)
        assert result == "original query"

    def test_falls_back_when_rewrite_exceeds_1000_chars(self):
        """A rewritten query longer than 1000 chars is considered unusable."""
        mock_llm = self._make_llm("x" * 1001)
        result = rewrite_query("short query", mock_llm)
        assert result == "short query"

    def test_long_rewrite_exactly_at_limit_is_accepted(self):
        """A rewritten query of exactly 1000 chars should be accepted."""
        mock_llm = self._make_llm("x" * 1000)
        result = rewrite_query("short query", mock_llm)
        assert result == "x" * 1000


# ── QueryProcessor ─────────────────────────────────────────────────────────────

class TestQueryProcessor:

    def _make_processor(self, enable_rewrite=True, max_query_length=500, llm_content="rewritten"):
        """Build a QueryProcessor with a mocked LLM service."""
        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            content=llm_content,
            usage=TokenUsage(input_tokens=8, output_tokens=4),
        )
        config = QueryConfig(enable_rewrite=enable_rewrite, max_query_length=max_query_length)
        return QueryProcessor(config=config, llm_service=mock_llm), mock_llm

    def test_process_returns_query_result_instance(self):
        """process() must return a QueryResult dataclass."""
        processor, _ = self._make_processor()
        result = processor.process("what is RAG?")
        assert isinstance(result, QueryResult)

    def test_process_preserves_original_query(self):
        """The 'original' field must hold the raw, unmodified input."""
        processor, _ = self._make_processor()
        raw = "  what   is RAG?  "
        result = processor.process(raw)
        assert result.original == raw

    def test_process_cleaned_field_is_normalised(self):
        """The 'cleaned' field must hold the whitespace-normalised query."""
        processor, _ = self._make_processor()
        result = processor.process("  what   is RAG?  ")
        assert result.cleaned == "what is RAG?"

    def test_process_rewritten_field_comes_from_llm(self):
        """The 'rewritten' field must be the LLM's output when rewrite is enabled."""
        processor, _ = self._make_processor(llm_content="retrieval augmented generation overview")
        result = processor.process("what is RAG?")
        assert result.rewritten == "retrieval augmented generation overview"

    def test_process_with_enable_rewrite_false_skips_llm(self):
        """When enable_rewrite=False, the LLM must not be called."""
        processor, mock_llm = self._make_processor(enable_rewrite=False)
        processor.process("what is RAG?")
        mock_llm.generate.assert_not_called()

    def test_process_with_enable_rewrite_false_rewritten_equals_cleaned(self):
        """When rewriting is disabled, 'rewritten' must equal 'cleaned'."""
        processor, _ = self._make_processor(enable_rewrite=False)
        result = processor.process("  what   is RAG?  ")
        assert result.rewritten == result.cleaned

    def test_process_truncates_cleaned_query_to_max_length(self):
        """A query exceeding max_query_length must be truncated after cleaning."""
        processor, _ = self._make_processor(enable_rewrite=False, max_query_length=10)
        result = processor.process("a" * 20)
        assert len(result.cleaned) == 10

    def test_process_all_three_result_fields_are_set(self):
        """QueryResult must always have non-None original, cleaned, and rewritten."""
        processor, _ = self._make_processor()
        result = processor.process("some query")
        assert result.original is not None
        assert result.cleaned is not None
        assert result.rewritten is not None
