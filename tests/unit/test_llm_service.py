"""
Unit tests for src/app/rag_pipeline/llm_service.py

Coverage:
  - LLMConfig:                 default field values
  - TokenUsage:                total_tokens property
  - LLMResponse:               default field values
  - LLMService.generate:       delegates to generate_with_messages
  - LLMService.generate_with_messages: calls client.invoke, returns LLMResponse
  - LLMService._get_client:    raises EnvironmentError when API key is missing
  - LLMService._extract_usage: reads usage_metadata from result object
  - LLMService._classify_error: maps HTTP-style error strings to categories
  - LLMService._to_langchain_messages: converts role dicts to LangChain objects

All external dependencies (ChatGroq, os.getenv) are mocked.
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from src.app.rag_pipeline.llm_service import (
    LLMConfig,
    LLMResponse,
    LLMService,
    TokenUsage,
)


# ── LLMConfig ──────────────────────────────────────────────────────────────────

class TestLLMConfig:

    def test_default_model_name(self):
        """Default model should be the fast Groq-hosted llama model."""
        assert LLMConfig().model_name == "llama-3.1-8b-instant"

    def test_default_temperature(self):
        """Default temperature should favour factual, low-creativity output."""
        assert LLMConfig().temperature == 0.1

    def test_default_max_tokens(self):
        """Default max_tokens should be 1024."""
        assert LLMConfig().max_tokens == 1024

    def test_default_timeout(self):
        """Default timeout should be 30 seconds."""
        assert LLMConfig().timeout == 30

    def test_default_api_key_env(self):
        """Default API key env var name should be GROQ_API_KEY."""
        assert LLMConfig().api_key_env == "GROQ_API_KEY"


# ── TokenUsage ─────────────────────────────────────────────────────────────────

class TestTokenUsage:

    def test_total_tokens_sums_input_and_output(self):
        """total_tokens property should return input + output."""
        usage = TokenUsage(input_tokens=100, output_tokens=50)
        assert usage.total_tokens == 150

    def test_defaults_are_zero(self):
        """Both token counts should default to 0."""
        usage = TokenUsage()
        assert usage.input_tokens == 0
        assert usage.output_tokens == 0
        assert usage.total_tokens == 0


# ── LLMResponse ────────────────────────────────────────────────────────────────

class TestLLMResponse:

    def test_default_usage_is_empty_token_usage(self):
        """Default usage field should be a zero TokenUsage instance."""
        response = LLMResponse(content="hello")
        assert isinstance(response.usage, TokenUsage)
        assert response.usage.total_tokens == 0

    def test_default_model_is_empty_string(self):
        """Default model field should be an empty string."""
        response = LLMResponse(content="hello")
        assert response.model == ""


# ── LLMService._to_langchain_messages ─────────────────────────────────────────

class TestToLangchainMessages:

    def test_system_role_becomes_system_message(self):
        """A message with role='system' must become a SystemMessage object."""
        msgs = LLMService._to_langchain_messages([{"role": "system", "content": "be helpful"}])
        assert isinstance(msgs[0], SystemMessage)

    def test_user_role_becomes_human_message(self):
        """A message with role='user' must become a HumanMessage object."""
        msgs = LLMService._to_langchain_messages([{"role": "user", "content": "hello"}])
        assert isinstance(msgs[0], HumanMessage)

    def test_unknown_role_defaults_to_human_message(self):
        """An unknown role should fall back to HumanMessage."""
        msgs = LLMService._to_langchain_messages([{"role": "assistant", "content": "ok"}])
        assert isinstance(msgs[0], HumanMessage)

    def test_content_is_preserved(self):
        """The content string must be transferred to the LangChain message."""
        msgs = LLMService._to_langchain_messages([{"role": "user", "content": "my query"}])
        assert msgs[0].content == "my query"

    def test_multiple_messages_converted_in_order(self):
        """All messages in the list should be converted and order preserved."""
        raw = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
        ]
        msgs = LLMService._to_langchain_messages(raw)
        assert len(msgs) == 2
        assert isinstance(msgs[0], SystemMessage)
        assert isinstance(msgs[1], HumanMessage)


# ── LLMService._extract_usage ──────────────────────────────────────────────────

class TestExtractUsage:

    def test_reads_input_and_output_tokens_from_metadata(self):
        """Token counts should be extracted from usage_metadata on the result."""
        fake_result = MagicMock()
        fake_result.usage_metadata = {"input_tokens": 42, "output_tokens": 17}
        usage = LLMService._extract_usage(fake_result)
        assert usage.input_tokens == 42
        assert usage.output_tokens == 17

    def test_missing_usage_metadata_returns_zeros(self):
        """When usage_metadata is absent, both counts should default to 0."""
        fake_result = MagicMock(spec=[])  # no usage_metadata attribute
        usage = LLMService._extract_usage(fake_result)
        assert usage.input_tokens == 0
        assert usage.output_tokens == 0

    def test_none_usage_metadata_returns_zeros(self):
        """When usage_metadata is explicitly None, both counts should be 0."""
        fake_result = MagicMock()
        fake_result.usage_metadata = None
        usage = LLMService._extract_usage(fake_result)
        assert usage.input_tokens == 0
        assert usage.output_tokens == 0


# ── LLMService._classify_error ─────────────────────────────────────────────────

class TestClassifyError:

    def test_401_string_classified_as_auth_error(self):
        """An exception message containing '401' should mention API key."""
        msg = LLMService._classify_error(Exception("401 unauthorized"))
        assert "API key" in msg or "api key" in msg.lower()

    def test_authentication_string_classified_as_auth_error(self):
        """An exception message containing 'authentication' should mention API key."""
        msg = LLMService._classify_error(Exception("authentication failed"))
        assert "API key" in msg or "api key" in msg.lower()

    def test_429_string_classified_as_rate_limit(self):
        """An exception message containing '429' should mention rate limit."""
        msg = LLMService._classify_error(Exception("429 too many requests"))
        assert "rate limit" in msg.lower()

    def test_rate_limit_string_classified_as_rate_limit(self):
        """An exception message containing 'rate limit' should mention rate limit."""
        msg = LLMService._classify_error(Exception("rate limit exceeded"))
        assert "rate limit" in msg.lower()

    def test_timeout_string_classified_as_timeout(self):
        """An exception message containing 'timeout' should mention timed out."""
        msg = LLMService._classify_error(Exception("request timeout"))
        assert "timed out" in msg.lower() or "timeout" in msg.lower()

    def test_timed_out_string_classified_as_timeout(self):
        """An exception message containing 'timed out' should mention timeout."""
        msg = LLMService._classify_error(Exception("connection timed out"))
        assert "timed out" in msg.lower() or "timeout" in msg.lower()

    def test_generic_error_returns_fallback_message(self):
        """An unrecognised error should return a generic 'call failed' message."""
        msg = LLMService._classify_error(Exception("something exploded"))
        assert "failed" in msg.lower()


# ── LLMService._get_client ─────────────────────────────────────────────────────

class TestGetClient:

    @patch("src.app.rag_pipeline.llm_service.os.getenv", return_value=None)
    def test_missing_api_key_raises_environment_error(self, mock_getenv):
        """When the API key env var is not set, _get_client must raise EnvironmentError."""
        service = LLMService(LLMConfig())
        with pytest.raises(EnvironmentError, match="GROQ_API_KEY"):
            service._get_client()

    @patch("src.app.rag_pipeline.llm_service.os.getenv", return_value="fake-key")
    def test_client_is_created_and_cached(self, mock_getenv):
        """After the first call, _client must be set and reused on subsequent calls."""
        mock_chat_groq = MagicMock()
        with patch.dict("sys.modules", {"langchain_groq": MagicMock(ChatGroq=mock_chat_groq)}):
            service = LLMService(LLMConfig())
            client1 = service._get_client()
            client2 = service._get_client()
        assert client1 is client2


# ── LLMService.generate ────────────────────────────────────────────────────────

class TestGenerate:

    def test_generate_delegates_to_generate_with_messages(self):
        """generate() must call generate_with_messages() with a single user message."""
        service = LLMService(LLMConfig())
        service.generate_with_messages = MagicMock(
            return_value=LLMResponse(content="answer")
        )
        service.generate("hello")
        service.generate_with_messages.assert_called_once()
        call_args = service.generate_with_messages.call_args[0][0]
        assert call_args[0]["role"] == "user"
        assert call_args[0]["content"] == "hello"

    def test_generate_returns_llm_response(self):
        """generate() must return whatever generate_with_messages() returns."""
        service = LLMService(LLMConfig())
        expected = LLMResponse(content="the answer")
        service.generate_with_messages = MagicMock(return_value=expected)
        result = service.generate("any prompt")
        assert result is expected


# ── LLMService.generate_with_messages ─────────────────────────────────────────

class TestGenerateWithMessages:

    def _make_service_with_mock_client(self, response_content="hello", input_tokens=10, output_tokens=5):
        """Helper: return an LLMService whose internal client is a MagicMock."""
        service = LLMService(LLMConfig())
        mock_result = MagicMock()
        mock_result.content = response_content
        mock_result.usage_metadata = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        mock_client = MagicMock()
        mock_client.invoke.return_value = mock_result
        service._client = mock_client
        return service, mock_client

    def test_calls_client_invoke(self):
        """generate_with_messages() must call client.invoke() exactly once."""
        service, mock_client = self._make_service_with_mock_client()
        service.generate_with_messages([{"role": "user", "content": "hi"}])
        mock_client.invoke.assert_called_once()

    def test_returns_llm_response_with_correct_content(self):
        """The returned LLMResponse.content must match the client's response."""
        service, _ = self._make_service_with_mock_client(response_content="my answer")
        result = service.generate_with_messages([{"role": "user", "content": "q"}])
        assert isinstance(result, LLMResponse)
        assert result.content == "my answer"

    def test_token_usage_extracted_correctly(self):
        """Input and output token counts must be read from usage_metadata."""
        service, _ = self._make_service_with_mock_client(input_tokens=30, output_tokens=15)
        result = service.generate_with_messages([{"role": "user", "content": "q"}])
        assert result.usage.input_tokens == 30
        assert result.usage.output_tokens == 15

    def test_model_name_included_in_response(self):
        """The response model field must match the config model_name."""
        config = LLMConfig(model_name="test-model")
        service = LLMService(config)
        mock_result = MagicMock()
        mock_result.content = "ok"
        mock_result.usage_metadata = {"input_tokens": 1, "output_tokens": 1}
        mock_client = MagicMock()
        mock_client.invoke.return_value = mock_result
        service._client = mock_client
        result = service.generate_with_messages([{"role": "user", "content": "q"}])
        assert result.model == "test-model"

    def test_invoke_exception_raises_runtime_error(self):
        """When client.invoke() raises, generate_with_messages() must raise RuntimeError."""
        service = LLMService(LLMConfig())
        mock_client = MagicMock()
        mock_client.invoke.side_effect = ConnectionError("network down")
        service._client = mock_client
        with pytest.raises(RuntimeError):
            service.generate_with_messages([{"role": "user", "content": "q"}])
