"""Integration tests for the single-origin local chat dev runner (scripts/run_local_chat.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_local_chat.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_local_chat", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeEngine:
    def __init__(self) -> None:
        self.last_stats = {"ttft_ms": 12.5}

    def health_info(self) -> dict[str, object]:
        return {
            "ready": True,
            "model_name": "pixir-4180k",
            "repo_id": "Sudhanshuu/pixir-4180k",
            "version": "v0.2-instruct",
            "context_length": 512,
            "vocab_size": 8192,
            "total_params": 4186992,
            "device": "cpu",
            "dtype": "float32",
            "kv_cache_bytes": 4718592,
            "config_hash": "4c68278a1604",
        }

    def generate(self, prompt: str, cfg: object, *, format_chat: bool = True, user_input: str = "") -> SimpleNamespace:
        return SimpleNamespace(
            text="Hello from local mock.",
            prompt_token_count=4,
            generated_token_count=4,
            stopped_reason="eos",
        )

    def stream_generate(
        self, prompt: str, cfg: object, *, format_chat: bool = True, user_input: str = ""
    ) -> Iterator[str]:
        yield "Hello "
        yield "world."


def test_local_chat_serves_ui_health_and_sse_same_origin() -> None:
    mod = _load_module()
    app = mod.build_local_app(_FakeEngine(), web_dir=REPO_ROOT / "web" / "public")
    client = TestClient(app)

    page = client.get("/")
    assert page.status_code == 200
    assert "PIXIR-4180K" in page.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True
    assert health.json()["version"] == "v0.2-instruct"

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"prompt": "Hi", "web_search": False, "max_new_tokens": 16},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        body = "".join(resp.iter_text())
    assert "event: sources" in body
    assert 'event: token\ndata: {"text": "Hello "}' in body
    assert "event: done" in body
