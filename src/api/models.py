"""
API request / response models.

All models use Pydantic v2 for automatic validation and OpenAPI schema generation.
"""

from typing import Optional
from pydantic import BaseModel, Field, field_validator


# ── Request ────────────────────────────────────────────────────────────────────

class AskRequest(BaseModel):
    """Body for POST /ask."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to answer against the document store.",
        examples=["What is deep learning?"],
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of chunks to retrieve from the vector store.",
    )
    top_n: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of chunks to keep after reranking.",
    )
    rerank: bool = Field(
        default=True,
        description="Whether to run Cohere reranking. Set false to skip.",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped


# ── Response ───────────────────────────────────────────────────────────────────

class MetricsDetail(BaseModel):
    """Nested latency and token metrics returned with every answer."""
    total_latency_ms: float
    stage_latencies_ms: dict[str, float] = {}
    tokens: dict[str, int] = {}
    retrieval: dict[str, int] = {}


class AskResponse(BaseModel):
    """Body returned by POST /ask."""

    request_id: str = Field(description="UUID echoed from the X-Request-ID header.")
    answer: str
    sources: list[str] = Field(default_factory=list)
    metrics: MetricsDetail
    error: Optional[str] = Field(
        default=None,
        description="Set if the pipeline encountered a non-fatal error.",
    )


# ── Health ─────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    pipeline_ready: bool
