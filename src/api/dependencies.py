"""
Dependency injection — singleton RAGPipelineOrchestrator.

The orchestrator is expensive to build (loads the embedding model on first
use).  We create a single instance at startup and reuse it for every request
via FastAPI's dependency system.
"""

import logging
from typing import Optional

import config  # sets env vars (HF flags, LangSmith) before anything else
from src.app.rag_pipeline.context_builder import ContextConfig
from src.app.rag_pipeline.llm_service import LLMConfig
from src.app.rag_pipeline.query_understanding import QueryConfig
from src.app.rag_pipeline.rag_pipeline_orchestrator import (
    RAGPipelineConfig,
    RAGPipelineOrchestrator,
)
from src.app.rag_pipeline.reranker import RerankerConfig
from src.app.rag_pipeline.retriever import RetrieverConfig

logger = logging.getLogger(__name__)

# Module-level singleton — set during application lifespan startup
_orchestrator: Optional[RAGPipelineOrchestrator] = None


def build_orchestrator(
    store_path: str = config.STORE_PATH,
    top_k: int = 10,
    top_n: int = 5,
    rerank: bool = True,
) -> RAGPipelineOrchestrator:
    """Construct a fresh orchestrator from config defaults."""
    pipeline_config = RAGPipelineConfig(
        query_config=QueryConfig(enable_rewrite=False),
        retriever_config=RetrieverConfig(store_path=store_path, top_k=top_k),
        reranker_config=RerankerConfig(enabled=rerank, top_n=top_n),
        context_config=ContextConfig(token_budget=3000, include_source=True),
        llm_config=LLMConfig(),
    )
    return RAGPipelineOrchestrator(pipeline_config)


def init_orchestrator() -> None:
    """Called once at application startup to warm up the singleton."""
    global _orchestrator
    logger.info("Initialising RAG pipeline orchestrator...")
    _orchestrator = build_orchestrator()
    logger.info("RAG pipeline orchestrator ready.")


def get_orchestrator() -> RAGPipelineOrchestrator:
    """FastAPI dependency — returns the singleton orchestrator."""
    if _orchestrator is None:
        raise RuntimeError("Orchestrator not initialised. Application startup failed.")
    return _orchestrator
