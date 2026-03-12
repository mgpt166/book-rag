"""
Embedding service module — provides the embedding model for the pipeline.

Because embed and store are merged into a single batched step (vectordb_factory),
this module's sole responsibility is to configure and vend the HuggingFace
embeddings object. No raw embedding vectors are ever materialised outside of
vectordb_factory — this keeps memory usage bounded regardless of dataset size.

Model used: all-MiniLM-L6-v2 (fast, lightweight, proven quality for RAG)
"""

import logging
from dataclasses import dataclass
from typing import Optional

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class EmbeddingConfig:
    """Configuration for the HuggingFace embedding model."""
    model_name: str = "all-MiniLM-L6-v2"   # Sentence transformer model
    device: str = "cpu"                      # "cpu" or "cuda"
    batch_size: int = 32                     # Chunks embedded per forward pass


# ── Service ────────────────────────────────────────────────────────────────────

class EmbeddingService:
    """
    Wraps LangChain's HuggingFaceEmbeddings with lazy initialisation.

    The model is downloaded and loaded into memory only on the first call to
    get_embeddings(), and then reused for all subsequent calls. This avoids
    loading the model during configuration and unit tests.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._embeddings: Optional[HuggingFaceEmbeddings] = None

    def get_embeddings(self) -> HuggingFaceEmbeddings:
        """
        Lazily load and return the HuggingFace embeddings model.

        Note: this class is designed for single-threaded use. The lazy-init
        check is NOT thread-safe. If you call get_embeddings() from multiple
        threads simultaneously, two model instances may be created. For the
        current pipeline (single process, sequential steps) this is fine.
        """
        if self._embeddings is None:
            logger.info(f"Loading embedding model '{self._config.model_name}' on device '{self._config.device}'")
            self._embeddings = HuggingFaceEmbeddings(
                model_name=self._config.model_name,
                model_kwargs={"device": self._config.device},
                encode_kwargs={"batch_size": self._config.batch_size},
            )
            logger.info("Embedding model loaded successfully")
        return self._embeddings

    @property
    def batch_size(self) -> int:
        """Batch size to pass to vectordb_factory when embedding chunks."""
        return self._config.batch_size
