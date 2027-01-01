"""Unit tests for Phase 7 Day 33 Pydantic API schemas and SSE formatting."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from pixir.api.schemas import (
    ChatRequest,
    HealthResponse,
    SearchRequest,
    format_sse_event,
)


def test_chat_request_validation_bounds_and_extra_forbid() -> None:
    req = ChatRequest(prompt="  Fix the grammar.  ", user_input="i has apple", web_search=True)
    assert req.prompt == "Fix the grammar."
    assert req.web_search is True
    assert req.penalize_prompt is False

    for bad_kwargs in (
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "x" * 2001},
        {"prompt": "hi", "max_new_tokens": 0},
        {"prompt": "hi", "max_new_tokens": 500},
        {"prompt": "hi", "temperature": 3.0},
        {"prompt": "hi", "top_p": 0.0},
        {"prompt": "hi", "repetition_penalty": 0.5},
        {"prompt": "hi", "unexpected_field": 123},
    ):
        with pytest.raises(ValidationError):
            ChatRequest(**bad_kwargs)  # type: ignore[arg-type]


def test_search_request_health_and_sse_formatting() -> None:
    s = SearchRequest(query="  solar energy ", top_k=3)
    assert s.query == "solar energy"
    with pytest.raises(ValidationError):
        SearchRequest(query="   ")
    with pytest.raises(ValidationError):
        SearchRequest(query="x" * 401)

    h = HealthResponse(ready=True, model_name="pixir-4180k", version="v0.2-instruct", context_length=512)
    assert h.status == "ok" and h.rag_available is False

    frame = format_sse_event("token", {"text": "Hello"})
    assert frame.startswith("event: token\ndata: ")
    assert frame.endswith("\n\n")
    data_line = frame.splitlines()[1].removeprefix("data: ")
    assert json.loads(data_line) == {"text": "Hello"}
