"""
Entry point for the RAG ingestion pipeline.

Parses CLI arguments, builds PipelineConfig, and runs the pipeline.
All real logic lives in src/app/ingestion_pipeline/ — this file is purely
the command-line interface and startup code.

Default values for all parameters are defined in config.py.
Any default can be overridden at runtime via CLI flags.

Usage examples:
  python scripts/ingestion_pipeline.py                          # Run with defaults
  python scripts/ingestion_pipeline.py --rebuild                # Ignore existing index, reprocess all
  python scripts/ingestion_pipeline.py --data-dir docs/         # Use a custom data directory
  python scripts/ingestion_pipeline.py --device cuda -v         # GPU + verbose logging
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root (config.py, src/) when running from scripts/
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.app.ingestion_pipeline.chunk_strategies import ChunkConfig
from src.app.ingestion_pipeline.embedding_service import EmbeddingConfig
from src.app.ingestion_pipeline.ingestion_pipeline import IngestionPipeline, PipelineConfig


def setup_logging(verbose: bool) -> None:
    """Configure stdout logging with timestamps and severity level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )


def parse_args() -> argparse.Namespace:
    """Define and parse all CLI arguments. Defaults come from config.py."""
    parser = argparse.ArgumentParser(
        description="RAG Ingestion Pipeline — load, chunk, embed, and store documents",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        default=config.DATA_DIR,
        help="Directory containing raw source documents",
    )
    parser.add_argument(
        "--store-path",
        default=config.STORE_PATH,
        help="Directory where the vector index and manifest are saved",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore existing index and manifest; reprocess all files from scratch",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=config.CHUNK_SIZE,
        help="Maximum characters per chunk",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=config.CHUNK_OVERLAP,
        help="Character overlap between consecutive chunks",
    )
    parser.add_argument(
        "--model",
        default=config.EMBEDDING_MODEL,
        help="HuggingFace sentence-transformer model name",
    )
    parser.add_argument(
        "--device",
        default=config.EMBEDDING_DEVICE,
        choices=["cpu", "cuda"],
        help="Device for embedding inference",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.EMBEDDING_BATCH_SIZE,
        help="Number of chunks embedded per batch",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging",
    )
    return parser.parse_args()


def main() -> None:
    """Parse arguments, configure the pipeline, run it, and exit with the right code."""
    args = parse_args()
    setup_logging(args.verbose)

    # Validate relationship between chunk parameters before building pipeline config
    if args.chunk_overlap >= args.chunk_size:
        print(
            f"Error: --chunk-overlap ({args.chunk_overlap}) must be less than "
            f"--chunk-size ({args.chunk_size})",
            file=sys.stderr,
        )
        sys.exit(1)

    pipeline_config = PipelineConfig(
        data_dir=args.data_dir,
        store_path=args.store_path,
        chunk_config=ChunkConfig(
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        ),
        embedding_config=EmbeddingConfig(
            model_name=args.model,
            device=args.device,
            batch_size=args.batch_size,
        ),
    )

    pipeline = IngestionPipeline(pipeline_config)
    result = pipeline.run(rebuild=args.rebuild)

    # Exit non-zero if any errors occurred so CI/scripts can detect failure
    if result.errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
