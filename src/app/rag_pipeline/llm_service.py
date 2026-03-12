"""
LLM service module — Step 6 of the RAG pipeline.

Responsibilities:
  - Wrap ChatGroq (LangChain) for API-based access to open-source LLMs
  - Provide a clean interface: generate(prompt) and generate_with_messages(messages)
  - Track and return token usage (input + output tokens)
  - Handle API errors gracefully: timeouts, rate limits, invalid keys

Model used: llama-3.1-8b-instant (fast, capable, free tier available on Groq)
API key:    GROQ_API_KEY environment variable (never hardcoded)
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class LLMConfig:
    """Configuration for the LLM service."""
    model_name: str = "llama-3.1-8b-instant"   # Groq-hosted open-source model
    temperature: float = 0.1                     # Low = factual; 0.0 = deterministic
    max_tokens: int = 1024                        # Max tokens in the response
    timeout: int = 30                             # Request timeout in seconds
    api_key_env: str = "GROQ_API_KEY"            # Environment variable holding the key


# ── Token usage dataclass ──────────────────────────────────────────────────────

@dataclass
class TokenUsage:
    """Tracks token consumption for a single LLM call."""
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


# ── LLM response dataclass ─────────────────────────────────────────────────────

@dataclass
class LLMResponse:
    """Structured return value from every LLM call."""
    content: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""


# ── Service ────────────────────────────────────────────────────────────────────

class LLMService:
    """
    Wraps LangChain's ChatGroq with a clean, testable interface.

    Usage:
        service = LLMService(LLMConfig())
        response = service.generate("What is RAG?")
        print(response.content, response.usage.total_tokens)
    """

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self._config = config or LLMConfig()
        self._client = None   # Lazy initialisation — loaded on first call

    # ── Lazy client initialisation ─────────────────────────────────────────────

    def _get_client(self):
        """Lazily initialise the ChatGroq client on first use."""
        if self._client is None:
            from langchain_groq import ChatGroq

            api_key = os.getenv(self._config.api_key_env)
            if not api_key:
                raise EnvironmentError(
                    f"Environment variable '{self._config.api_key_env}' is not set. "
                    f"Set it to your Groq API key before running the RAG pipeline."
                )
            self._client = ChatGroq(
                model=self._config.model_name,
                api_key=api_key,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                timeout=self._config.timeout,
            )
            logger.info(f"LLM client initialised: model={self._config.model_name}")
        return self._client

    # ── Public interface ───────────────────────────────────────────────────────

    def generate(self, prompt: str) -> LLMResponse:
        """
        Send a plain-text prompt and return the response.

        Args:
            prompt: The full prompt string (no roles).

        Returns:
            LLMResponse with content and token usage.
        """
        return self.generate_with_messages([{"role": "user", "content": prompt}])

    def generate_with_messages(self, messages: list[dict]) -> LLMResponse:
        """
        Send a structured messages list and return the response.

        Args:
            messages: List of dicts with "role" ("system"/"user"/"assistant")
                      and "content" keys — the standard chat format.

        Returns:
            LLMResponse with content and token usage.
        """
        client = self._get_client()
        lc_messages = self._to_langchain_messages(messages)

        logger.info(
            f"LLM call: model={self._config.model_name}  "
            f"messages={len(messages)}  max_tokens={self._config.max_tokens}"
        )

        try:
            result = client.invoke(lc_messages)
        except Exception as exc:
            error_msg = self._classify_error(exc)
            logger.error(f"LLM call failed: {error_msg}")
            raise RuntimeError(error_msg) from exc

        usage = self._extract_usage(result)
        logger.info(
            f"LLM response: input_tokens={usage.input_tokens}  "
            f"output_tokens={usage.output_tokens}  total={usage.total_tokens}"
        )

        return LLMResponse(
            content=result.content,
            usage=usage,
            model=self._config.model_name,
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _to_langchain_messages(messages: list[dict]):
        """Convert role/content dicts to LangChain message objects."""
        lc_messages = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            else:
                lc_messages.append(HumanMessage(content=content))
        return lc_messages

    @staticmethod
    def _extract_usage(result) -> TokenUsage:
        """Extract token counts from the LangChain response metadata."""
        usage_meta = getattr(result, "usage_metadata", None) or {}
        return TokenUsage(
            input_tokens=usage_meta.get("input_tokens", 0),
            output_tokens=usage_meta.get("output_tokens", 0),
        )

    @staticmethod
    def _classify_error(exc: Exception) -> str:
        """Return a human-readable error message for common API failures."""
        msg = str(exc).lower()
        if "401" in msg or "authentication" in msg or "api key" in msg:
            return f"Invalid or missing Groq API key. Check GROQ_API_KEY. Detail: {exc}"
        if "429" in msg or "rate limit" in msg:
            return f"Groq API rate limit exceeded. Retry after a short delay. Detail: {exc}"
        if "timeout" in msg or "timed out" in msg:
            return f"Groq API request timed out. Detail: {exc}"
        return f"Groq API call failed: {exc}"
