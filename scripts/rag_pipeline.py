"""
Entry point for the RAG query pipeline.

Parses CLI arguments, builds RAGPipelineConfig, and runs a single query.
All real logic lives in src/app/rag_pipeline/ — this file is purely
the command-line interface and startup code.

Prerequisites:
  1. Run scripts/ingestion_pipeline.py first to build the vector store.
  2. Set the API key for the configured LLM provider (see config.LLM_PROVIDER),
     e.g. ANTHROPIC_API_KEY — required for answer generation.
  3. Optionally set COHERE_API_KEY for reranking (or pass --no-rerank).

Usage examples:
  python scripts/rag_pipeline.py "What is RAG?"
  python scripts/rag_pipeline.py "How does ChromaDB work?" --top-k 5
  python scripts/rag_pipeline.py "Explain embeddings" --no-rerank -v
  python scripts/rag_pipeline.py "Summarise the document" --store-path ./vector_store
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root (config.py, src/) when running from scripts/
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# Auto-load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass  # python-dotenv not installed; keys must be set manually

# Suppress noisy third-party warnings
import warnings
import os
warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import config
from src.app.rag_pipeline.context_builder import ContextConfig
from src.app.rag_pipeline.llm_service import PROVIDER_API_KEY_ENV, LLMConfig
from src.app.rag_pipeline.query_understanding import QueryConfig
from src.app.rag_pipeline.rag_pipeline_orchestrator import RAGPipelineConfig, RAGPipelineOrchestrator
from src.app.rag_pipeline.reranker import RerankerConfig
from src.app.rag_pipeline.retriever import RetrieverConfig


def setup_logging(verbose: bool) -> None:
    """Configure stdout logging with timestamps and severity level."""
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def parse_args() -> argparse.Namespace:
    """Define and parse all CLI arguments."""
    parser = argparse.ArgumentParser(
        description="RAG Query Pipeline — answer questions from your document store",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "query",
        help="The question to answer",
    )
    parser.add_argument(
        "--store-path",
        default=config.STORE_PATH,
        help="Path to the ChromaDB vector store built by the ingestion pipeline",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of chunks to retrieve from ChromaDB",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="Number of chunks to keep after reranking",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Skip Cohere reranking (no COHERE_API_KEY needed)",
    )
    parser.add_argument(
        "--model",
        default=config.LLM_MODEL,
        help="Model name for the configured provider (default: config.LLM_MODEL)",
    )
    parser.add_argument(
        "--provider",
        default=config.LLM_PROVIDER,
        choices=sorted(PROVIDER_API_KEY_ENV),
        help="LLM provider (default: config.LLM_PROVIDER)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Maximum tokens in the LLM response",
    )
    parser.add_argument(
        "--token-budget",
        type=int,
        default=3000,
        help="Token budget for the context window",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging",
    )
    return parser.parse_args()


def main() -> None:
    """Parse arguments, run the RAG pipeline, and print the answer."""
    args = parse_args()
    setup_logging(args.verbose)

    pipeline_config = RAGPipelineConfig(
        query_config=QueryConfig(enable_rewrite=False),
        retriever_config=RetrieverConfig(
            store_path=args.store_path,
            top_k=args.top_k,
        ),
        reranker_config=RerankerConfig(
            enabled=not args.no_rerank,
            top_n=args.top_n,
        ),
        context_config=ContextConfig(
            token_budget=args.token_budget,
            include_source=True,
        ),
        llm_config=LLMConfig(
            provider=args.provider,
            model_name=args.model,
            max_tokens=args.max_tokens,
        ),
    )

    orchestrator = RAGPipelineOrchestrator(pipeline_config)
    response = orchestrator.run(args.query)

    # ── Print results ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(response.answer)

    if response.sources:
        print("\nSOURCES")
        print("-" * 40)
        for source in response.sources:
            print(f"  • {source}")

    tokens = response.metrics.get("tokens", {})
    latency = response.metrics.get("total_latency_ms", 0)
    print(f"\n[tokens: {tokens.get('total', 0)}  |  latency: {latency:.0f}ms]")
    print("=" * 60)

    if response.error:
        sys.exit(1)


if __name__ == "__main__":
    main()
