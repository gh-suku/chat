"""Integration tests for Phase 7 Day 33 FastAPI server (/health, /chat, /chat/stream, auth)."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from pixir.api.app import APIConfig, create_app
from pixir.inference.generator import GenerationResult


class _FakeEngine:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.last_stats = {"ttft_ms": 12.5}

    def health_info(self) -> dict[str, object]:
        return {
            "ready": True,
            "model_name": "pixir-4180k",
            "repo_id": "Sudhanshuu/pixir-4180k",
            "version": "v0.2-instruct",
            "context_length": 512,
            "total_params": 4186992,
            "device": "cpu",
            "dtype": "float32",
            "kv_cache_bytes": 4718592,
        }

    def generate(self, prompt: str, cfg: object, **_kwargs: object) -> GenerationResult:
        if self.fail:
            raise RuntimeError("secret internal boom C:\\keys\\hf.pem")
        return GenerationResult(
            text="Hello from fake PIXIR!",
            token_ids=(1, 2, 3),
            prompt_token_count=4,
            generated_token_count=3,
            stopped_reason="eos",
            elapsed_ms=25.0,
        )

    def stream_generate(self, prompt: str, cfg: object, **_kwargs: object):
        if self.fail:
            raise RuntimeError("secret internal traceback")
        yield "Hello "
        yield "from "
        yield "stream!"


def _parse_sse(raw: str) -> list[tuple[str, object]]:
    events: list[tuple[str, object]] = []
    for block in raw.strip().split("\n\n"):
        lines = block.splitlines()
        if len(lines) >= 2 and lines[0].startswith("event: ") and lines[1].startswith("data: "):
            events.append((lines[0][7:], json.loads(lines[1][6:])))
    return events


def test_health_chat_sse_ordering_and_validation() -> None:
    app = create_app(engine=_FakeEngine(), cfg=APIConfig(cors_origins=("https://chat.pixir.in",)))
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["ready"] is True
    assert h.json()["version"] == "v0.2-instruct"
    assert h.headers["X-Content-Type-Options"] == "nosniff"
    assert "X-Request-ID" in h.headers

    # Empty/oversized prompt rejected 422
    assert client.post("/chat", json={"prompt": "   "}).status_code == 422
    assert client.post("/chat", json={"prompt": "x" * 2001}).status_code == 422

    # Valid non-streaming chat
    c = client.post("/chat", json={"prompt": "Hi there!"})
    assert c.status_code == 200
    body = c.json()
    assert body["reply"] == "Hello from fake PIXIR!"
    assert body["used_rag"] is False
    assert body["generated_tokens"] == 3

    # Valid SSE stream ordering: sources -> token* -> done
    s = client.post("/chat/stream", json={"prompt": "Hi there!"})
    assert s.status_code == 200
    assert "text/event-stream" in s.headers["content-type"]
    events = _parse_sse(s.text)
    assert events[0][0] == "sources" and events[0][1] == []
    assert [e[1]["text"] for e in events if e[0] == "token"] == ["Hello ", "from ", "stream!"]
    assert events[-1][0] == "done" and events[-1][1]["chunks"] == 3


def test_backend_offline_secret_auth_cors_and_no_traceback_leak() -> None:
    # Offline engine -> 503 graceful message
    offline = TestClient(create_app(engine=None))
    assert offline.get("/health").json()["ready"] is False
    assert offline.post("/chat", json={"prompt": "Hi"}).status_code == 503

    # Backend secret required on non-/health routes
    authed = TestClient(
        create_app(
            engine=_FakeEngine(),
            cfg=APIConfig(backend_shared_secret="top-secret-test"),
        )
    )
    assert authed.get("/health").status_code == 200
    assert authed.post("/chat", json={"prompt": "Hi"}).status_code == 401
    assert (
        authed.post(
            "/chat",
            json={"prompt": "Hi"},
            headers={"X-PIXIR-Backend-Secret": "top-secret-test"},
        ).status_code
        == 200
    )

    # Unexpected error hides stack trace and secret paths
    broken = TestClient(create_app(engine=_FakeEngine(fail=True)), raise_server_exceptions=False)
    err_resp = broken.post("/chat", json={"prompt": "Hi"})
    assert err_resp.status_code == 503
    assert "hf.pem" not in err_resp.text and "Traceback" not in err_resp.text

    sse_err = _parse_sse(broken.post("/chat/stream", json={"prompt": "Hi"}).text)
    assert sse_err[-1][0] == "error"
    assert "secret internal" not in json.dumps(sse_err)

    # Oversized raw body -> 413
    tiny_cap = TestClient(create_app(engine=_FakeEngine(), cfg=APIConfig(max_body_bytes=64)))
    assert tiny_cap.post("/chat", json={"prompt": "a" * 200}).status_code == 413
