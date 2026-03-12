"""
Unit tests for config.py.

Verifies:
  - All expected constants are present and have the correct types
  - Default values match documented intent
  - HuggingFace / tokenizer env vars are set by importing config
  - LangSmith env vars are set by importing config
  - setdefault semantics: pre-existing env vars are NOT overwritten
"""

import importlib
import os
import sys

import pytest


# ── Helpers ────────────────────────────────────────────────────────────────────

def _reload_config(env_overrides: dict) -> object:
    """
    Reload config with a modified environment.

    Temporarily sets env_overrides, force-reloads the config module so the
    os.environ.setdefault() calls run again, then restores the environment.
    """
    original = {k: os.environ.get(k) for k in env_overrides}
    try:
        for k, v in env_overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

        # Remove cached module so setdefault() calls re-execute
        sys.modules.pop("config", None)
        return importlib.import_module("config")
    finally:
        # Restore original env
        for k, orig_v in original.items():
            if orig_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = orig_v
        # Put the original module back
        sys.modules.pop("config", None)
        importlib.import_module("config")


# ── Data paths ─────────────────────────────────────────────────────────────────

class TestDataPaths:

    def test_data_dir_is_string(self):
        import config
        assert isinstance(config.DATA_DIR, str)

    def test_data_dir_default(self):
        import config
        assert config.DATA_DIR == "data"

    def test_store_path_is_string(self):
        import config
        assert isinstance(config.STORE_PATH, str)

    def test_store_path_default(self):
        import config
        assert config.STORE_PATH == "vector_store"


# ── Chunking ───────────────────────────────────────────────────────────────────

class TestChunking:

    def test_chunk_size_is_int(self):
        import config
        assert isinstance(config.CHUNK_SIZE, int)

    def test_chunk_size_positive(self):
        import config
        assert config.CHUNK_SIZE > 0

    def test_chunk_overlap_is_int(self):
        import config
        assert isinstance(config.CHUNK_OVERLAP, int)

    def test_chunk_overlap_less_than_chunk_size(self):
        import config
        assert config.CHUNK_OVERLAP < config.CHUNK_SIZE

    def test_chunk_overlap_non_negative(self):
        import config
        assert config.CHUNK_OVERLAP >= 0


# ── Embedding ──────────────────────────────────────────────────────────────────

class TestEmbedding:

    def test_embedding_model_is_string(self):
        import config
        assert isinstance(config.EMBEDDING_MODEL, str)

    def test_embedding_model_non_empty(self):
        import config
        assert config.EMBEDDING_MODEL

    def test_embedding_device_is_string(self):
        import config
        assert isinstance(config.EMBEDDING_DEVICE, str)

    def test_embedding_device_valid(self):
        import config
        assert config.EMBEDDING_DEVICE in ("cpu", "cuda")

    def test_embedding_batch_size_is_int(self):
        import config
        assert isinstance(config.EMBEDDING_BATCH_SIZE, int)

    def test_embedding_batch_size_positive(self):
        import config
        assert config.EMBEDDING_BATCH_SIZE > 0


# ── LLM ────────────────────────────────────────────────────────────────────────

class TestLLM:

    def test_llm_provider_is_string(self):
        import config
        assert isinstance(config.LLM_PROVIDER, str)

    def test_llm_provider_valid(self):
        import config
        assert config.LLM_PROVIDER in ("anthropic", "openai", "groq")

    def test_llm_model_is_string(self):
        import config
        assert isinstance(config.LLM_MODEL, str)

    def test_llm_model_non_empty(self):
        import config
        assert config.LLM_MODEL

    def test_llm_max_tokens_is_int(self):
        import config
        assert isinstance(config.LLM_MAX_TOKENS, int)

    def test_llm_max_tokens_positive(self):
        import config
        assert config.LLM_MAX_TOKENS > 0

    def test_llm_temperature_is_float(self):
        import config
        assert isinstance(config.LLM_TEMPERATURE, float)

    def test_llm_temperature_in_valid_range(self):
        import config
        assert 0.0 <= config.LLM_TEMPERATURE <= 1.0


# ── RAG retrieval ──────────────────────────────────────────────────────────────

class TestRAGRetrieval:

    def test_rag_top_k_is_int(self):
        import config
        assert isinstance(config.RAG_TOP_K, int)

    def test_rag_top_k_positive(self):
        import config
        assert config.RAG_TOP_K > 0


# ── Environment variables set by config ────────────────────────────────────────

class TestEnvVarsSetByConfig:

    def test_hf_progress_bars_disabled(self):
        import config  # noqa: F401 — importing sets the env var
        assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"

    def test_tokenizers_parallelism_disabled(self):
        import config  # noqa: F401
        assert os.environ.get("TOKENIZERS_PARALLELISM") == "false"

    def test_langchain_tracing_enabled(self):
        import config  # noqa: F401
        assert os.environ.get("LANGCHAIN_TRACING_V2") == "true"

    def test_langchain_project_set(self):
        import config  # noqa: F401
        assert os.environ.get("LANGCHAIN_PROJECT") == "book_rag"

    def test_setdefault_does_not_overwrite_existing_hf_flag(self, monkeypatch):
        monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "0")
        sys.modules.pop("config", None)
        importlib.import_module("config")
        assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "0"

    def test_setdefault_does_not_overwrite_existing_tracing_flag(self, monkeypatch):
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
        sys.modules.pop("config", None)
        importlib.import_module("config")
        assert os.environ.get("LANGCHAIN_TRACING_V2") == "false"

    def test_setdefault_does_not_overwrite_existing_project_name(self, monkeypatch):
        monkeypatch.setenv("LANGCHAIN_PROJECT", "my_custom_project")
        sys.modules.pop("config", None)
        importlib.import_module("config")
        assert os.environ.get("LANGCHAIN_PROJECT") == "my_custom_project"
