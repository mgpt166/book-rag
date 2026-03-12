"""
Unit tests for prompt_builder.py

LLMService is mocked — no real API calls made.

Test coverage:
  - PromptConfig defaults
  - PromptResult.total_tokens property
  - build_messages() includes system and user roles
  - build_messages() embeds context in user message
  - build_messages() embeds query in user message
  - build_and_generate() delegates to llm_service.generate_with_messages()
  - build_and_generate() returns PromptResult with answer and token counts
  - Custom system prompt used when PromptConfig overrides it
"""

from unittest.mock import MagicMock

import pytest

from src.app.rag_pipeline.llm_service import LLMResponse, TokenUsage
from src.app.rag_pipeline.prompt_builder import PromptBuilder, PromptConfig, PromptResult


# ── Helpers ────────────────────────────────────────────────────────────────────

def _mock_llm(answer: str = "The answer.", input_tokens: int = 20, output_tokens: int = 10):
    """Return a mock LLMService that returns a fixed LLMResponse."""
    svc = MagicMock()
    svc.generate_with_messages.return_value = LLMResponse(
        content=answer,
        usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
        model="test-model",
    )
    return svc


def _builder(system_prompt: str = None, llm=None) -> PromptBuilder:
    config = PromptConfig(system_prompt=system_prompt) if system_prompt else PromptConfig()
    return PromptBuilder(config=config, llm_service=llm or _mock_llm())


# ── PromptConfig ───────────────────────────────────────────────────────────────

class TestPromptConfig:

    def test_default_system_prompt_is_non_empty(self):
        """Default system prompt must be a non-empty string."""
        assert len(PromptConfig().system_prompt) > 0

    def test_default_system_prompt_mentions_context(self):
        """Default system prompt must mention 'context' to guide the LLM."""
        assert "context" in PromptConfig().system_prompt.lower()

    def test_default_system_prompt_mentions_citations(self):
        """Default system prompt must instruct the LLM to cite sources."""
        prompt = PromptConfig().system_prompt.lower()
        assert "cite" in prompt or "[1]" in prompt or "reference" in prompt


# ── PromptResult ───────────────────────────────────────────────────────────────

class TestPromptResult:

    def test_total_tokens_is_sum(self):
        """total_tokens must equal input_tokens + output_tokens."""
        result = PromptResult(answer="hi", input_tokens=30, output_tokens=15)
        assert result.total_tokens == 45

    def test_default_token_counts_are_zero(self):
        result = PromptResult(answer="hi")
        assert result.total_tokens == 0


# ── build_messages() ──────────────────────────────────────────────────────────

class TestBuildMessages:

    def test_returns_two_messages(self):
        """build_messages() must return exactly [system, user]."""
        builder = _builder()
        msgs = builder.build_messages("question", "context text")
        assert len(msgs) == 2

    def test_first_message_is_system_role(self):
        """First message must have role='system'."""
        msgs = _builder().build_messages("q", "ctx")
        assert msgs[0]["role"] == "system"

    def test_second_message_is_user_role(self):
        """Second message must have role='user'."""
        msgs = _builder().build_messages("q", "ctx")
        assert msgs[1]["role"] == "user"

    def test_context_in_user_message(self):
        """The formatted context must appear in the user message content."""
        msgs = _builder().build_messages("q", "my context block")
        assert "my context block" in msgs[1]["content"]

    def test_query_in_user_message(self):
        """The user question must appear in the user message content."""
        msgs = _builder().build_messages("What is RAG?", "ctx")
        assert "What is RAG?" in msgs[1]["content"]

    def test_custom_system_prompt_used(self):
        """When PromptConfig overrides the system prompt, it must be used."""
        custom = "You are a pirate assistant."
        builder = _builder(system_prompt=custom)
        msgs = builder.build_messages("q", "ctx")
        assert msgs[0]["content"] == custom

    def test_default_system_prompt_used_when_no_override(self):
        """Default system prompt must appear when no custom prompt is set."""
        builder = _builder()
        msgs = builder.build_messages("q", "ctx")
        assert msgs[0]["content"] == PromptConfig().system_prompt


# ── build_and_generate() ──────────────────────────────────────────────────────

class TestBuildAndGenerate:

    def test_calls_llm_generate_with_messages(self):
        """build_and_generate() must call llm_service.generate_with_messages()."""
        mock_llm = _mock_llm()
        builder = PromptBuilder(llm_service=mock_llm)
        builder.build_and_generate("q", "ctx")
        mock_llm.generate_with_messages.assert_called_once()

    def test_returns_prompt_result(self):
        """Return type must be PromptResult."""
        result = _builder().build_and_generate("q", "ctx")
        assert isinstance(result, PromptResult)

    def test_answer_content_matches_llm_response(self):
        """PromptResult.answer must contain the LLM response content."""
        builder = _builder(llm=_mock_llm(answer="RAG is amazing."))
        result = builder.build_and_generate("q", "ctx")
        assert result.answer == "RAG is amazing."

    def test_input_tokens_propagated(self):
        """PromptResult.input_tokens must match the LLM response usage."""
        builder = _builder(llm=_mock_llm(input_tokens=42))
        result = builder.build_and_generate("q", "ctx")
        assert result.input_tokens == 42

    def test_output_tokens_propagated(self):
        """PromptResult.output_tokens must match the LLM response usage."""
        builder = _builder(llm=_mock_llm(output_tokens=17))
        result = builder.build_and_generate("q", "ctx")
        assert result.output_tokens == 17

    def test_model_name_propagated(self):
        """PromptResult.model must match the LLM response model field."""
        result = _builder().build_and_generate("q", "ctx")
        assert result.model == "test-model"
