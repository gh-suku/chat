"""Strict Pydantic request/response schemas for PIXIR API (Phase 7 · Day 33)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Service readiness metadata returned by ``GET /health``."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    ready: bool
    model_name: str
    repo_id: str | None = None
    version: str
    context_length: int
    vocab_size: int | None = None
    total_params: int | None = None
    device: str | None = None
    dtype: str | None = None
    kv_cache_bytes: int | None = None
    config_hash: str | None = None
    rag_available: bool = False


class SourceItem(BaseModel):
    """Verified citation attached to web-assisted responses."""

    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=1)
    title: str
    url: str
    snippet: str
    score: float | None = None


class ChatRequest(BaseModel):
    """Validated user request for ``POST /chat`` and ``POST /chat/stream``."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=2000)
    user_input: str = Field(default="", max_length=2000)
    web_search: bool = False
    format_chat: bool = True
    max_new_tokens: int = Field(default=96, ge=1, le=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_k: int = Field(default=0, ge=0, le=100)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.0)
    penalize_prompt: bool = False

    @field_validator("prompt")
    @classmethod
    def _prompt_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("prompt must not be blank.")
        return cleaned


class ChatResponse(BaseModel):
    """Non-streaming reply returned by ``POST /chat``."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    reply: str
    sources: list[SourceItem] = Field(default_factory=list)
    used_rag: bool = False
    model_version: str
    prompt_tokens: int
    generated_tokens: int
    stopped_reason: str
    elapsed_ms: float
    ttft_ms: float | None = None


class SearchRequest(BaseModel):
    """Standalone retrieval debug request for ``POST /search``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=400)
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank.")
        return cleaned


class SearchResponse(BaseModel):
    """Retrieved ranked passages returned by ``POST /search``."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    query: str
    sources: list[SourceItem] = Field(default_factory=list)


class MetricsResponse(BaseModel):
    """Safe aggregate telemetry returned by ``GET /metrics`` (zero prompt text or PII)."""

    model_config = ConfigDict(extra="forbid")

    requests_total: int
    chat_requests_total: int
    stream_requests_total: int
    search_requests_total: int
    rag_hits_total: int
    errors_total: int
    active_streams: int
    avg_ttft_ms: float
    avg_latency_ms: float


def format_sse_event(event: str, payload: Any) -> str:
    """Serialize one typed Server-Sent Event frame with JSON data."""
    import json

    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
