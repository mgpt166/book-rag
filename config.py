"""
Project-wide default configuration.

All tunable parameters live here. Change a value in this file and it
takes effect everywhere — no need to hunt through multiple source files.

These are the DEFAULTS. Every value can still be overridden at runtime
via CLI flags (e.g. --chunk-size 500).

API keys are NOT stored here. They live in a .env file (never committed
to git). See .env.example for the required variable names.
"""

# ── Load secrets from .env (API keys — never committed to git) ────────────────
import os

from dotenv import load_dotenv
load_dotenv()  # reads .env in the project root; no-op if file is absent

# ── Third-party library behaviour ─────────────────────────────────────────────

# Suppress HuggingFace Hub download progress bars (cleaner logs in production).
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
# Avoid a fork-safety deadlock warning from the HuggingFace tokenizers library.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# ── Observability (LangSmith) ──────────────────────────────────────────────────
# Enable LangSmith tracing. Set to "false" to disable (e.g. in CI or offline mode).
# LANGCHAIN_API_KEY must be set in .env — it is a secret and never stored here.
os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
# Project name shown in the LangSmith UI under smith.langchain.com → Projects.
os.environ.setdefault("LANGCHAIN_PROJECT", "book_rag")

# ── Data paths ─────────────────────────────────────────────────────────────────
# Where the pipeline reads source documents from
DATA_DIR: str = "data"

# Where the vector store index and manifest are written to
STORE_PATH: str = "vector_store"

# ── Chunking ───────────────────────────────────────────────────────────────────
# Maximum number of characters in a single chunk
CHUNK_SIZE: int = 1000

# Number of characters shared between consecutive chunks (preserves context
# across chunk boundaries). Must be less than CHUNK_SIZE.
CHUNK_OVERLAP: int = 200

# ── Embedding model ────────────────────────────────────────────────────────────
# HuggingFace sentence-transformer model used to convert chunks to vectors.
# all-MiniLM-L6-v2: fast, lightweight, ~90 MB, strong general-purpose quality.
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# Compute device for the embedding model: "cpu" or "cuda" (GPU).
# Switch to "cuda" if you have an NVIDIA GPU — typically 5-10x faster.
EMBEDDING_DEVICE: str = "cpu"

# Number of chunks sent to the embedding model in one forward pass.
# Larger = faster but uses more RAM/VRAM. 32 is safe for most machines.
EMBEDDING_BATCH_SIZE: int = 32

# ── LLM (query / answer generation) ───────────────────────────────────────────
# These settings are used by the query pipeline (run_query.py) when answering
# questions against the vector index built by the ingestion pipeline.

# LLM provider: "anthropic", "openai", or "groq".
# Overridable at deploy time so a container can switch providers without a rebuild.
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic")

# Model ID to use for answer generation. Must belong to LLM_PROVIDER — a mismatched
# pair fails at generation time, not at startup.
# Anthropic options: "claude-opus-4-6", "claude-sonnet-4-6", "claude-haiku-4-5-20251001"
# OpenAI options:    "gpt-4o", "gpt-4o-mini"
# Groq options:      "llama-3.1-8b-instant"
LLM_MODEL: str = os.getenv("LLM_MODEL", "claude-sonnet-4-6")

# Maximum number of tokens the LLM is allowed to generate in its answer.
LLM_MAX_TOKENS: int = 1024

# Temperature controls creativity vs. factual accuracy.
# 0.0 = fully deterministic and factual (recommended for RAG).
# 1.0 = more creative but may hallucinate.
LLM_TEMPERATURE: float = 0.0

# ── RAG retrieval ──────────────────────────────────────────────────────────────
# Number of document chunks retrieved from the vector store per query.
# Higher = more context for the LLM but slower and uses more tokens.
RAG_TOP_K: int = 5
