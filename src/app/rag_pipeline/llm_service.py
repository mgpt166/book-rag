"""
LLM service module — Step 6 of the RAG pipeline.

Responsibilities:
  - Wrap a LangChain chat model for API-based access to a hosted LLM
  - Provide a clean interface: generate(prompt) and generate_with_messages(messages)
  - Track and return token usage (input + output tokens)
  - Handle API errors gracefully: timeouts, rate limits, invalid keys

Provider and model come from config.py (LLM_PROVIDER / LLM_MODEL) so there is a
single place to change them. Supported providers: anthropic, openai, groq.
API keys are read from the environment — never hardcoded, never in config.py.
"""

import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

import config as project_config

logger = logging.getLogger(__name__)

# Environment variable holding the API key for each supported provider.
# Adding a provider means adding one entry here and one branch in _build_client().
PROVIDER_API_KEY_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai":    "OPENAI_API_KEY",
    "groq":      "GROQ_API_KEY",
}

# Model-ID prefixes that unambiguously identify a provider, used to catch a
# provider/model mismatch at construction instead of at the first API call.
#
# Deliberately not an exhaustive model list — that would reject every new model
# on release. A model is rejected only when it clearly belongs to a *different*
# provider; anything unrecognised is allowed through.
PROVIDER_MODEL_PREFIXES: dict[str, tuple[str, ...]] = {
    "anthropic": ("claude-",),
    "openai":    ("gpt-", "o1-", "o3-", "o4-", "chatgpt-"),
    "groq":      ("llama", "mixtral", "gemma", "qwen", "deepseek", "moonshot"),
}


def _provider_owning_model(model_name: str) -> Optional[str]:
    """Return the provider a model ID clearly belongs to, or None if unrecognised."""
    name = model_name.lower()
    for provider, prefixes in PROVIDER_MODEL_PREFIXES.items():
        if name.startswith(prefixes):
            return provider
    return None


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class LLMConfig:
    """
    Configuration for the LLM service.

    Defaults come from config.py — change LLM_PROVIDER / LLM_MODEL there and it
    takes effect everywhere. Override individual fields for tests or one-offs.
    """
    provider: str = project_config.LLM_PROVIDER          # anthropic | openai | groq
    model_name: str = project_config.LLM_MODEL           # Provider-specific model ID
    temperature: float = project_config.LLM_TEMPERATURE  # 0.0 = deterministic and factual
    max_tokens: int = project_config.LLM_MAX_TOKENS      # Max tokens in the response
    timeout: int = 30                                    # Request timeout in seconds
    api_key_env: Optional[str] = None                    # Defaults to the provider's env var

    def __post_init__(self) -> None:
        """Validate the provider, check it against the model, and derive the key env var."""
        if self.provider not in PROVIDER_API_KEY_ENV:
            raise ValueError(
                f"Unsupported LLM provider '{self.provider}'. "
                f"Supported providers: {', '.join(sorted(PROVIDER_API_KEY_ENV))}."
            )

        # Catch the half-changed configuration: switching provider without also
        # switching model (or vice versa) would otherwise pass every startup
        # check and fail on each individual request with a model-not-found error.
        owner = _provider_owning_model(self.model_name)
        if owner is not None and owner != self.provider:
            raise ValueError(
                f"Model '{self.model_name}' belongs to provider '{owner}', but the "
                f"configured provider is '{self.provider}'. Set both to match — "
                f"e.g. LLM_PROVIDER={owner} to keep this model, or change LLM_MODEL "
                f"to a '{self.provider}' model."
            )

        if self.api_key_env is None:
            self.api_key_env = PROVIDER_API_KEY_ENV[self.provider]


# ── Client construction ────────────────────────────────────────────────────────

def _build_client(config: LLMConfig, api_key: str):
    """
    Build the LangChain chat client for the configured provider.

    Imports are deferred so that only the provider actually in use needs its
    integration package installed.
    """
    if config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=config.model_name,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
        )

    if config.provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.model_name,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
        )

    if config.provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=config.model_name,
            api_key=api_key,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            timeout=config.timeout,
        )

    # Unreachable via LLMConfig, which validates the provider. Explicit so that a
    # provider added to PROVIDER_API_KEY_ENV without a branch here fails loudly
    # instead of silently receiving a Groq client.
    raise ValueError(
        f"No client builder for LLM provider '{config.provider}'. "
        f"Add a branch to _build_client()."
    )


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
    Wraps a LangChain chat model with a clean, testable interface.

    The provider is chosen by config (anthropic / openai / groq); callers only
    ever see generate() and generate_with_messages().

    Usage:
        service = LLMService(LLMConfig())
        response = service.generate("What is RAG?")
        print(response.content, response.usage.total_tokens)
    """

    def __init__(self, config: Optional[LLMConfig] = None) -> None:
        self._config = config or LLMConfig()
        self._client = None   # Lazy initialisation — loaded on first call
        self._client_lock = threading.Lock()

    # ── Lazy client initialisation ─────────────────────────────────────────────

    def _get_client(self):
        """
        Lazily initialise the provider's chat client on first use.

        The service is shared across requests, and /ask now runs in a worker
        thread, so several threads can reach this at once on a cold start.
        Double-checked locking keeps construction to exactly one client without
        paying for a lock on the hot path.
        """
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    api_key = os.getenv(self._config.api_key_env)
                    if not api_key:
                        raise EnvironmentError(
                            f"Environment variable '{self._config.api_key_env}' is not set. "
                            f"Set it to your {self._config.provider} API key before running "
                            f"the RAG pipeline."
                        )
                    self._client = _build_client(self._config, api_key)
                    logger.info(
                        f"LLM client initialised: provider={self._config.provider}  "
                        f"model={self._config.model_name}"
                    )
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
            error_msg = self._classify_error(
                exc, provider=self._config.provider, api_key_env=self._config.api_key_env
            )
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
    def _classify_error(
        exc: Exception,
        provider: str = "LLM",
        api_key_env: str = "the API key environment variable",
    ) -> str:
        """Return a human-readable error message for common API failures."""
        msg = str(exc).lower()
        if "401" in msg or "authentication" in msg or "api key" in msg:
            return (
                f"Invalid or missing {provider} API key. "
                f"Check {api_key_env}. Detail: {exc}"
            )
        if "429" in msg or "rate limit" in msg:
            return f"{provider} API rate limit exceeded. Retry after a short delay. Detail: {exc}"
        if "timeout" in msg or "timed out" in msg:
            return f"{provider} API request timed out. Detail: {exc}"
        return f"{provider} API call failed: {exc}"
