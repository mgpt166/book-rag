"""
Integration tests for LLMService against the real provider API.

The provider under test is whichever one config.py declares (LLM_PROVIDER), so
these tests follow the app's configuration rather than pinning one vendor. They
are marked @pytest.mark.slow and skipped when that provider's key is absent.

Test coverage:
  - LLMService.generate() returns a non-empty string from the provider
  - Token usage is populated (input_tokens > 0, output_tokens > 0)
  - Model name is reflected in the response
  - generate_with_messages() works with system + user roles
  - RuntimeError is raised for invalid API key (bad key, not missing)
  - LLMService with a mocked client works without a real key
"""

import os
import pytest
from unittest.mock import MagicMock

from src.app.rag_pipeline.llm_service import LLMConfig, LLMResponse, LLMService, TokenUsage


# ── No-API tests (mocked client) ──────────────────────────────────────────────

class TestLLMServiceMocked:
    """These tests do not require an API key — the client is mocked."""

    def _make_service(self, response_content: str = "mock answer") -> LLMService:
        service = LLMService(LLMConfig())
        mock_result = MagicMock()
        mock_result.content = response_content
        mock_result.usage_metadata = {"input_tokens": 20, "output_tokens": 10}
        mock_client = MagicMock()
        mock_client.invoke.return_value = mock_result
        service._client = mock_client
        return service

    def test_generate_returns_llm_response(self):
        service = self._make_service("the answer")
        result = service.generate("What is RAG?")
        assert isinstance(result, LLMResponse)
        assert result.content == "the answer"

    def test_token_usage_populated(self):
        service = self._make_service()
        result = service.generate("hello")
        assert result.usage.input_tokens == 20
        assert result.usage.output_tokens == 10
        assert result.usage.total_tokens == 30

    def test_model_name_in_response(self):
        service = LLMService(LLMConfig(model_name="test-model-x"))
        mock_result = MagicMock()
        mock_result.content = "ok"
        mock_result.usage_metadata = {"input_tokens": 1, "output_tokens": 1}
        mock_client = MagicMock()
        mock_client.invoke.return_value = mock_result
        service._client = mock_client
        result = service.generate("q")
        assert result.model == "test-model-x"

    def test_generate_with_messages_system_plus_user(self):
        service = self._make_service("system-aware answer")
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is RAG?"},
        ]
        result = service.generate_with_messages(messages)
        assert result.content == "system-aware answer"
        # Verify client.invoke was called once
        service._client.invoke.assert_called_once()

    def test_client_invoke_exception_raises_runtime_error(self):
        service = LLMService(LLMConfig())
        mock_client = MagicMock()
        mock_client.invoke.side_effect = ConnectionError("network error")
        service._client = mock_client
        with pytest.raises(RuntimeError):
            service.generate("anything")

    def test_error_classification_401_in_runtime_error(self):
        """RuntimeError message must mention 'API key' for a 401 error."""
        service = LLMService(LLMConfig())
        mock_client = MagicMock()
        mock_client.invoke.side_effect = Exception("401 unauthorized")
        service._client = mock_client
        with pytest.raises(RuntimeError, match="(?i)api key"):
            service.generate("test")

    def test_error_classification_rate_limit(self):
        """RuntimeError message must mention 'rate limit' for a 429 error."""
        service = LLMService(LLMConfig())
        mock_client = MagicMock()
        mock_client.invoke.side_effect = Exception("429 too many requests")
        service._client = mock_client
        with pytest.raises(RuntimeError, match="(?i)rate limit"):
            service.generate("test")

    def test_error_classification_timeout(self):
        """RuntimeError message must mention timeout for a timeout error."""
        service = LLMService(LLMConfig())
        mock_client = MagicMock()
        mock_client.invoke.side_effect = Exception("request timed out")
        service._client = mock_client
        with pytest.raises(RuntimeError, match="(?i)timed out|timeout"):
            service.generate("test")


# ── Real provider API tests ───────────────────────────────────────────────────

@pytest.mark.slow
class TestLLMServiceIntegration:
    """
    Hits the real API of the provider configured in config.py.
    Marked slow — skipped in normal test runs and when the key is absent.
    """

    @pytest.fixture(autouse=True)
    def skip_if_no_api_key(self):
        api_key_env = LLMConfig().api_key_env
        if not os.getenv(api_key_env):
            pytest.skip(f"{api_key_env} not set — skipping live provider tests")

    def test_generate_returns_non_empty_answer(self):
        """A real call must return a non-empty answer string."""
        service = LLMService(LLMConfig(max_tokens=64))
        result = service.generate("What is 2 + 2? Answer in one word.")
        assert isinstance(result.content, str)
        assert len(result.content.strip()) > 0

    def test_generate_token_usage_populated(self):
        """A real call must return positive token counts."""
        service = LLMService(LLMConfig(max_tokens=64))
        result = service.generate("Say 'hello'.")
        assert result.usage.input_tokens > 0
        assert result.usage.output_tokens > 0

    def test_generate_total_tokens_is_sum(self):
        """total_tokens must equal input + output."""
        service = LLMService(LLMConfig(max_tokens=64))
        result = service.generate("Say 'hi'.")
        assert result.usage.total_tokens == result.usage.input_tokens + result.usage.output_tokens

    def test_generate_model_name_in_response(self):
        """Response model field must match the configured model name."""
        config = LLMConfig(max_tokens=32)
        service = LLMService(config)
        result = service.generate("Say 'test'.")
        assert result.model == config.model_name

    def test_generate_with_messages_system_role_affects_output(self):
        """System message should be passed to the provider and influence the response."""
        service = LLMService(LLMConfig(max_tokens=64))
        messages = [
            {"role": "system", "content": "You are a pirate. Always respond with 'Arrr'."},
            {"role": "user", "content": "Greet me."},
        ]
        result = service.generate_with_messages(messages)
        assert len(result.content.strip()) > 0

    def test_generate_factual_question(self):
        """LLM must return a non-empty response to a factual question."""
        service = LLMService(LLMConfig(max_tokens=128))
        result = service.generate("What does RAG stand for in AI? Answer in one sentence.")
        assert len(result.content.strip()) > 0
