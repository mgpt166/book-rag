"""
Reranker module — Step 3 of the RAG pipeline.

Responsibilities:
  - Accept the top-k chunks from the retriever
  - Re-rank them using the Cohere Rerank API for higher relevance precision
  - Return the top-n chunks sorted by rerank score (highest first)
  - Fall back to original retriever order (first n chunks) if Cohere API fails

Why rerank?
  Vector similarity search retrieves semantically close chunks but is not
  always precise about relevance to the specific question. Cohere's reranker
  is a cross-encoder model that scores (query, chunk) pairs directly, giving
  higher precision than cosine similarity alone.

API key: COHERE_API_KEY environment variable
"""

import logging
import os
import threading
from dataclasses import dataclass
from typing import Optional

from .retriever import RetrievedChunk

logger = logging.getLogger(__name__)


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class RerankerConfig:
    """Configuration for the reranking step."""
    top_n: int = 5                             # Chunks to keep after reranking
    model: str = "rerank-english-v3.0"         # Cohere rerank model
    api_key_env: str = "COHERE_API_KEY"        # Environment variable for API key
    enabled: bool = True                       # Set False to skip reranking entirely


# ── Reranked chunk dataclass ───────────────────────────────────────────────────

@dataclass
class RankedChunk:
    """A single chunk after reranking, with its new relevance score."""
    document_index: int    # Original index in the retriever result list
    rerank_score: float    # Cohere relevance score (higher = more relevant)
    chunk: RetrievedChunk  # The underlying retrieved chunk


# ── Service ────────────────────────────────────────────────────────────────────

class RerankerService:
    """
    Re-ranks retrieved chunks using the Cohere Rerank API.

    On API failure, falls back to returning the first top_n chunks from the
    original retriever ordering so the pipeline never hard-fails at this step.

    Usage:
        service = RerankerService(RerankerConfig())
        top_chunks = service.rerank(query="what is RAG?", chunks=retrieved_chunks)
    """

    def __init__(self, config: Optional[RerankerConfig] = None) -> None:
        self._config = config or RerankerConfig()
        self._client = None   # Lazy initialisation
        self._client_lock = threading.Lock()

    @property
    def top_n(self) -> int:
        """Configured number of chunks to keep — the default when no override is given."""
        return self._config.top_n

    # ── Lazy client initialisation ─────────────────────────────────────────────

    def _get_client(self):
        """
        Lazily initialise the Cohere client on first use.

        Double-checked locking: the service is shared across requests and /ask
        runs in a worker thread, so concurrent cold-start requests must not each
        build a client.
        """
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    import cohere

                    api_key = os.getenv(self._config.api_key_env)
                    if not api_key:
                        raise EnvironmentError(
                            f"Environment variable '{self._config.api_key_env}' is not set. "
                            f"Set it to your Cohere API key, or set RerankerConfig(enabled=False) "
                            f"to skip reranking."
                        )
                    self._client = cohere.Client(api_key=api_key)
                    logger.info(f"Cohere reranker initialised: model={self._config.model}")
        return self._client

    # ── Public interface ───────────────────────────────────────────────────────

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: Optional[int] = None,
        enabled: Optional[bool] = None,
    ) -> list[RetrievedChunk]:
        """
        Rerank the retrieved chunks and return the top_n most relevant.

        Args:
            query:   The processed user query.
            chunks:  List of RetrievedChunk objects from the retriever.
            top_n:   Overrides the configured top_n for this call only.
            enabled: Overrides the configured enabled flag for this call only.
                     Together these let a single shared service instance serve
                     per-request values without rebuilding the Cohere client.

        Returns:
            Top-n RetrievedChunk objects sorted by rerank score descending.
            Falls back to the first top_n chunks on API failure.
        """
        effective_top_n = top_n if top_n is not None else self._config.top_n
        effective_enabled = enabled if enabled is not None else self._config.enabled

        logger.info("─" * 60)
        logger.info("STEP 3/7  RERANK")
        logger.info(
            f"  Input : {len(chunks)} chunk(s)  ->  top_n={effective_top_n}"
        )

        if not chunks:
            logger.warning("Reranker received 0 chunks — nothing to rerank")
            return []

        if not effective_enabled:
            logger.info("Reranking disabled — returning first top_n chunks")
            return chunks[:effective_top_n]

        # Fall back to first top_n if reranking fails
        try:
            reranked = self._call_cohere(query, chunks, effective_top_n)
        except Exception as exc:
            logger.warning(
                f"Cohere rerank failed ({exc}) — falling back to retriever order"
            )
            reranked = chunks[:effective_top_n]

        logger.info(
            f"STEP 3 DONE  {len(reranked)} chunk(s) after reranking  |  "
            f"sources: {sorted({c.document.metadata.get('source', '?') for c in reranked})}"
        )
        return reranked

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _call_cohere(
        self, query: str, chunks: list[RetrievedChunk], top_n: Optional[int] = None
    ) -> list[RetrievedChunk]:
        """Call the Cohere Rerank API and return top_n chunks."""
        client = self._get_client()
        documents = [chunk.document.page_content for chunk in chunks]

        response = client.rerank(
            query=query,
            documents=documents,
            model=self._config.model,
            top_n=top_n if top_n is not None else self._config.top_n,
        )

        reranked: list[RetrievedChunk] = []
        for result in response.results:
            original_chunk = chunks[result.index]
            # Update the score to the rerank score for downstream use
            reranked_chunk = RetrievedChunk(
                document=original_chunk.document,
                score=result.relevance_score,
                rank=len(reranked) + 1,
            )
            reranked.append(reranked_chunk)
            logger.debug(
                f"  Rank {reranked_chunk.rank}: score={result.relevance_score:.4f}  "
                f"original_rank={result.index + 1}  "
                f"source={original_chunk.document.metadata.get('source', '?')}"
            )

        return reranked
