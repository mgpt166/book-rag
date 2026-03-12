"""
Unit tests for embedding_service.py

HuggingFaceEmbeddings is mocked throughout so tests run without downloading
any model or requiring GPU/CPU inference.

Test coverage:
  - EmbeddingConfig:    default values, custom values accepted
  - EmbeddingService:   lazy loading (model loaded only on first call),
                        same instance returned on subsequent calls,
                        batch_size property returns configured value
"""

from unittest.mock import MagicMock, patch

import pytest

from src.app.ingestion_pipeline.embedding_service import EmbeddingConfig, EmbeddingService


# ── EmbeddingConfig ────────────────────────────────────────────────────────────

class TestEmbeddingConfig:

    def test_default_model_name(self):
        assert EmbeddingConfig().model_name == "all-MiniLM-L6-v2"

    def test_default_device(self):
        assert EmbeddingConfig().device == "cpu"

    def test_default_batch_size(self):
        assert EmbeddingConfig().batch_size == 32

    def test_custom_values_are_stored(self):
        config = EmbeddingConfig(model_name="all-mpnet-base-v2", device="cuda", batch_size=64)
        assert config.model_name == "all-mpnet-base-v2"
        assert config.device == "cuda"
        assert config.batch_size == 64


# ── EmbeddingService ───────────────────────────────────────────────────────────

class TestEmbeddingService:

    @patch("src.app.ingestion_pipeline.embedding_service.HuggingFaceEmbeddings")
    def test_get_embeddings_returns_model(self, mock_hf_cls):
        """get_embeddings() must return a non-None embeddings object."""
        mock_hf_cls.return_value = MagicMock()
        service = EmbeddingService(EmbeddingConfig())

        result = service.get_embeddings()

        assert result is not None
        mock_hf_cls.assert_called_once()

    @patch("src.app.ingestion_pipeline.embedding_service.HuggingFaceEmbeddings")
    def test_model_is_loaded_only_once(self, mock_hf_cls):
        """
        The model must be instantiated exactly once regardless of how many times
        get_embeddings() is called (lazy singleton behaviour).
        """
        mock_hf_cls.return_value = MagicMock()
        service = EmbeddingService(EmbeddingConfig())

        first = service.get_embeddings()
        second = service.get_embeddings()
        third = service.get_embeddings()

        assert first is second is third
        mock_hf_cls.assert_called_once()

    @patch("src.app.ingestion_pipeline.embedding_service.HuggingFaceEmbeddings")
    def test_model_is_created_with_correct_config(self, mock_hf_cls):
        """HuggingFaceEmbeddings must be called with the configured model_name and device."""
        mock_hf_cls.return_value = MagicMock()
        config = EmbeddingConfig(model_name="all-mpnet-base-v2", device="cuda", batch_size=16)
        service = EmbeddingService(config)

        service.get_embeddings()

        mock_hf_cls.assert_called_once_with(
            model_name="all-mpnet-base-v2",
            model_kwargs={"device": "cuda"},
            encode_kwargs={"batch_size": 16},
        )

    def test_batch_size_property_returns_configured_value(self):
        """batch_size property must reflect the value in EmbeddingConfig."""
        service = EmbeddingService(EmbeddingConfig(batch_size=64))
        assert service.batch_size == 64
