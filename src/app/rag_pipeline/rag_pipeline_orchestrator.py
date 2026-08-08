"""
RAG pipeline orchestrator — main entry point for query answering.

Responsibilities:
  - Accept a user query and run it through the full RAG pipeline
  - Steps in order:
      1. Query understanding  — clean + rewrite the query
      2. Retrieve             — top-k chunks from ChromaDB
      3. Rerank               — top-n chunks via Cohere
      4. Build context        — dedup, trim, format
      5. Build prompt + LLM   — generate the answer
      6. Record observability — log latency and token metrics
  - Wrap each step in try/except for graceful degradation
  - Return a structured response: {"answer", "sources", "metrics"}

Design patterns used:
  - Orchestrator: RAGPipelineOrchestrator composes all service classes
  - Config:       RAGPipelineConfig aggregates per-step configs
  - Fail-soft:    Each step degrades gracefully where possible
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from .context_builder import ContextBuilder, ContextConfig
from .llm_service import LLMConfig, LLMService
from .observability import PipelineTracer
from .prompt_builder import PromptBuilder, PromptConfig
from .query_understanding import QueryConfig, QueryProcessor
from .reranker import RerankerConfig, RerankerService
from .retriever import RetrieverConfig, RetrieverService

logger = logging.getLogger(__name__)


# ── Top-level configuration ────────────────────────────────────────────────────

@dataclass
class RAGPipelineConfig:
    """
    Aggregates all per-step configs into a single injectable config object.
    Override any sub-config to tune the pipeline without changing code.
    """
    query_config: QueryConfig = field(default_factory=QueryConfig)
    retriever_config: RetrieverConfig = field(default_factory=RetrieverConfig)
    reranker_config: RerankerConfig = field(default_factory=RerankerConfig)
    context_config: ContextConfig = field(default_factory=ContextConfig)
    prompt_config: PromptConfig = field(default_factory=PromptConfig)
    llm_config: LLMConfig = field(default_factory=LLMConfig)


# ── Pipeline response ──────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """Structured response returned to the caller."""
    answer: str
    sources: list[str] = field(default_factory=list)   # Unique source file names
    metrics: dict = field(default_factory=dict)         # Latency + token stats
    error: Optional[str] = None                         # Set if pipeline failed


# ── Orchestrator ───────────────────────────────────────────────────────────────

class RAGPipelineOrchestrator:
    """
    Orchestrates the full RAG pipeline from raw query to grounded answer.

    Usage:
        config = RAGPipelineConfig(
            retriever_config=RetrieverConfig(store_path="vector_store"),
        )
        orchestrator = RAGPipelineOrchestrator(config)
        response = orchestrator.run("What is retrieval-augmented generation?")
        print(response.answer)
        print(response.sources)
    """

    def __init__(self, config: Optional[RAGPipelineConfig] = None) -> None:
        cfg = config or RAGPipelineConfig()

        # Shared LLM service — reused by query_understanding and prompt_builder
        llm_service = LLMService(cfg.llm_config)

        self._query_processor = QueryProcessor(cfg.query_config, llm_service=llm_service)
        self._retriever = RetrieverService(cfg.retriever_config)
        self._reranker = RerankerService(cfg.reranker_config)
        self._context_builder = ContextBuilder(cfg.context_config)
        self._prompt_builder = PromptBuilder(cfg.prompt_config, llm_service=llm_service)

    # ── Public entry point ─────────────────────────────────────────────────────

    def run(
        self,
        query: str,
        top_k: Optional[int] = None,
        top_n: Optional[int] = None,
        rerank: Optional[bool] = None,
    ) -> RAGResponse:
        """
        Run the full RAG pipeline for a user query.

        Args:
            query:  Raw user question (any length, any whitespace).
            top_k:  Overrides the configured retrieval depth for this call only.
            top_n:  Overrides the configured rerank depth for this call only.
            rerank: Overrides the configured rerank toggle for this call only.

        The three overrides let one orchestrator — holding the expensive
        embedding model and LLM client — serve requests with different
        retrieval settings, instead of rebuilding the pipeline per request.

        Returns:
            RAGResponse with answer, sources, and metrics.
        """
        logger.info("=" * 60)
        logger.info("RAG PIPELINE — starting")
        logger.info(f"  query: '{query[:120]}{'...' if len(query) > 120 else ''}'")
        logger.info("=" * 60)

        tracer = PipelineTracer(query=query)

        # ── Step 1: Query understanding ────────────────────────────────────────
        try:
            tracer.start("query_understanding")
            query_result = self._query_processor.process(query)
            tracer.stop("query_understanding")
            processed_query = query_result.rewritten
        except Exception as exc:
            logger.error(f"Query understanding failed: {exc} — using raw query")
            tracer.stop("query_understanding")
            processed_query = query

        # ── Step 2: Retrieve ───────────────────────────────────────────────────
        try:
            tracer.start("retrieve")
            retrieved_chunks = self._retriever.retrieve(processed_query, top_k=top_k)
            tracer.stop("retrieve")
        except Exception as exc:
            logger.error(f"Retrieval failed: {exc}")
            tracer.stop("retrieve")
            return RAGResponse(
                answer="Retrieval failed — the vector store may not be available.",
                error=str(exc),
                metrics=tracer.get_metrics().to_dict(),
            )

        if not retrieved_chunks:
            return RAGResponse(
                answer="No relevant documents were found for your query.",
                metrics=tracer.get_metrics().to_dict(),
            )

        # ── Step 3: Rerank ─────────────────────────────────────────────────────
        effective_top_n = top_n if top_n is not None else self._reranker.top_n
        try:
            tracer.start("rerank")
            reranked_chunks = self._reranker.rerank(
                processed_query, retrieved_chunks, top_n=top_n, enabled=rerank
            )
            tracer.stop("rerank")
        except Exception as exc:
            logger.error(f"Reranking failed: {exc} — using retriever order")
            tracer.stop("rerank")
            reranked_chunks = retrieved_chunks[:effective_top_n]

        # ── Step 4: Build context ──────────────────────────────────────────────
        tracer.start("context_build")
        context = self._context_builder.build(reranked_chunks)
        tracer.stop("context_build")

        tracer.record_retrieval(
            chunks_retrieved=len(retrieved_chunks),
            chunks_after_rerank=len(reranked_chunks),
            context_chars=len(context),
        )

        # ── Step 5: Build prompt + generate ───────────────────────────────────
        try:
            tracer.start("llm_generate")
            prompt_result = self._prompt_builder.build_and_generate(processed_query, context)
            tracer.stop("llm_generate")
            tracer.record_tokens(
                input_tokens=prompt_result.input_tokens,
                output_tokens=prompt_result.output_tokens,
            )
        except Exception as exc:
            logger.error(f"LLM generation failed: {exc}")
            tracer.stop("llm_generate")
            return RAGResponse(
                answer="Answer generation failed — check the LLM service configuration.",
                error=str(exc),
                metrics=tracer.get_metrics().to_dict(),
            )

        # ── Step 6: Collect sources ────────────────────────────────────────────
        sources = sorted({
            chunk.document.metadata.get("source", "unknown")
            for chunk in reranked_chunks
        })

        # ── Step 7: Log metrics ────────────────────────────────────────────────
        tracer.log_metrics()
        metrics = tracer.get_metrics().to_dict()

        logger.info("=" * 60)
        logger.info(
            f"RAG PIPELINE COMPLETE  |  "
            f"tokens={metrics['tokens']['total']}  |  "
            f"latency={metrics['total_latency_ms']:.0f}ms"
        )
        logger.info("=" * 60)

        return RAGResponse(
            answer=prompt_result.answer,
            sources=sources,
            metrics=metrics,
        )
