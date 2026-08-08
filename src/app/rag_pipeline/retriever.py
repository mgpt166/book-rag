"""
Retriever module — Step 2 of the RAG pipeline.

Responsibilities:
  - Load the existing ChromaDB vector store built by the ingestion pipeline
  - Embed the processed query using the same model used during ingestion
  - Perform similarity search and return the top-k most relevant chunks
  - Return chunks with their scores and metadata

Note: ChromaDB is used as the vector store (not FAISS). The ingestion pipeline
persists all vectors in ChromaDB, so retrieval reads from the same collection.

Design patterns used:
  - Service: RetrieverService encapsulates the ChromaDB + embedding model interaction
  - Config: RetrieverConfig externalises all tunable parameters
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)

# ChromaDB collection name must match the one used during ingestion
CHROMA_COLLECTION_NAME = "book_rag"


# ── Configuration ──────────────────────────────────────────────────────────────

@dataclass
class RetrieverConfig:
    """Configuration for the retrieval step."""
    store_path: str = "vector_store"          # Path to ChromaDB persist directory
    embedding_model: str = "all-MiniLM-L6-v2" # Must match the ingestion model
    embedding_device: str = "cpu"
    top_k: int = 10                            # Number of chunks to retrieve


# ── Retrieved chunk dataclass ──────────────────────────────────────────────────

@dataclass
class RetrievedChunk:
    """A single chunk returned by the retriever, with its relevance score."""
    document: Document
    score: float       # Cosine similarity score (higher = more relevant)
    rank: int          # 1-based rank in the retrieval result


# ── Service ────────────────────────────────────────────────────────────────────

class RetrieverService:
    """
    Retrieves the top-k most semantically similar chunks from ChromaDB.

    The same embedding model used during ingestion must be used here — if
    you change the model, rebuild the ingestion vector store first.

    Usage:
        service = RetrieverService(RetrieverConfig(store_path="vector_store"))
        chunks = service.retrieve("how does RAG work?")
    """

    def __init__(self, config: Optional[RetrieverConfig] = None) -> None:
        self._config = config or RetrieverConfig()
        self._vectorstore = None   # Lazy — loaded on first retrieve() call
        self._vectorstore_lock = threading.Lock()

    # ── Lazy store initialisation ──────────────────────────────────────────────

    def _get_vectorstore(self):
        """
        Load the ChromaDB collection lazily on first use.

        Guarded by a lock: the service is shared across requests and /ask runs in
        a worker thread, so concurrent cold-start requests would otherwise each
        load the embedding model — the expensive thing the shared singleton
        exists to avoid.
        """
        if self._vectorstore is None:
            with self._vectorstore_lock:
                if self._vectorstore is None:
                    store_path = Path(self._config.store_path)
                    if not store_path.exists():
                        raise FileNotFoundError(
                            f"Vector store not found at '{self._config.store_path}'. "
                            f"Run the ingestion pipeline first."
                        )

                    logger.info(
                        f"Loading ChromaDB from '{self._config.store_path}'  "
                        f"(model={self._config.embedding_model})"
                    )
                    embeddings = HuggingFaceEmbeddings(
                        model_name=self._config.embedding_model,
                        model_kwargs={"device": self._config.embedding_device},
                    )
                    vectorstore = Chroma(
                        collection_name=CHROMA_COLLECTION_NAME,
                        embedding_function=embeddings,
                        persist_directory=self._config.store_path,
                    )
                    count = vectorstore._collection.count()
                    logger.info(
                        f"ChromaDB loaded: {count} vectors in collection "
                        f"'{CHROMA_COLLECTION_NAME}'"
                    )
                    # Publish only once fully built, so no thread can observe a
                    # half-initialised store through the unlocked fast path.
                    self._vectorstore = vectorstore

        return self._vectorstore

    # ── Public interface ───────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[RetrievedChunk]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Args:
            query: The processed (cleaned/rewritten) user query.
            top_k: Overrides the configured top_k for this call only. Lets a single
                   shared service instance serve per-request values without
                   rebuilding the embedding model.

        Returns:
            List of RetrievedChunk objects sorted by score descending.

        Raises:
            ValueError:      If query is empty.
            FileNotFoundError: If the vector store does not exist.
            RuntimeError:    If the ChromaDB query fails.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        effective_top_k = top_k if top_k is not None else self._config.top_k

        logger.info("─" * 60)
        logger.info("STEP 2/7  RETRIEVE")
        logger.info(f"  Query : '{query[:100]}{'...' if len(query) > 100 else ''}'")
        logger.info(f"  top_k : {effective_top_k}")

        vectorstore = self._get_vectorstore()

        try:
            results = vectorstore.similarity_search_with_relevance_scores(
                query, k=effective_top_k
            )
        except Exception as exc:
            raise RuntimeError(f"ChromaDB similarity search failed: {exc}") from exc

        if not results:
            logger.warning("Retrieval returned 0 results — vector store may be empty")
            return []

        chunks = [
            RetrievedChunk(document=doc, score=score, rank=i + 1)
            for i, (doc, score) in enumerate(results)
        ]

        logger.info(
            f"STEP 2 DONE  {len(chunks)} chunk(s) retrieved  |  "
            f"top score={chunks[0].score:.4f}  |  "
            f"sources: {sorted({c.document.metadata.get('source', '?') for c in chunks})}"
        )

        return chunks

    def collection_count(self) -> int:
        """Return the total number of vectors currently in the collection."""
        return self._get_vectorstore()._collection.count()
