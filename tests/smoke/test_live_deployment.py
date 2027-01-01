"""Live deployment smoke tests for chat.pixir.in (Phase 10 · Day 46 Hour 4).

Opt-in only: skipped automatically during ``pytest -m "not live"``.
Run against production (or a preview URL) with:

    PIXIR_LIVE_BASE_URL=https://chat.pixir.in pytest -m live -q

Set ``PIXIR_CHECK_RATE_LIMIT=1`` only when intentionally exercising the ``429`` guard.
"""

from __future__ import annotations

import os
from urllib.parse import urlparse

import httpx
import pytest

BASE_URL = os.environ.get("PIXIR_LIVE_BASE_URL", "https://chat.pixir.in").rstrip("/")
TIMEOUT_S = float(os.environ.get("PIXIR_LIVE_TIMEOUT_S", "25"))


@pytest.mark.live
def test_live_page_and_security_headers() -> None:
    with httpx.Client(timeout=TIMEOUT_S, follow_redirects=True) as client:
        resp = client.get(f"{BASE_URL}/")
    assert resp.status_code == 200
    assert "PIXIR" in resp.text
    assert resp.headers.get("x-content-type-options", "").lower() == "nosniff"
    assert "referrer-policy" in {k.lower() for k in resp.headers}
    assert "content-security-policy" in {k.lower() for k in resp.headers}


@pytest.mark.live
def test_live_health_endpoint() -> None:
    with httpx.Client(timeout=TIMEOUT_S) as client:
        resp = client.get(f"{BASE_URL}/api/health")
    assert resp.status_code in (200, 503)
    assert "x-pixir-backend-secret" not in {k.lower() for k in resp.headers}
    payload = resp.json()
    assert isinstance(payload, dict)
    assert "traceback" not in resp.text.lower()
    if resp.status_code == 200:
        assert payload.get("ready") is True
    else:
        assert payload.get("error") in ("backend_unconfigured", "service_unavailable")


@pytest.mark.live
def test_live_chat_stream_sse() -> None:
    with httpx.Client(timeout=TIMEOUT_S) as client:
        with client.stream(
            "POST",
            f"{BASE_URL}/api/chat/stream",
            json={"prompt": "Say hello in one short sentence.", "web_search": False, "max_new_tokens": 24},
            headers={"Accept": "text/event-stream"},
        ) as resp:
            assert resp.status_code in (200, 429, 503)
            body = "".join(resp.iter_text())
    assert "traceback" not in body.lower()
    if resp.status_code == 200:
        assert "event: done" in body or "event: token" in body or "event: error" in body


@pytest.mark.live
def test_live_web_assisted_query() -> None:
    with httpx.Client(timeout=TIMEOUT_S) as client:
        resp = client.post(
            f"{BASE_URL}/api/chat",
            json={"prompt": "What is a Transformer model?", "web_search": True, "max_new_tokens": 32},
        )
    assert resp.status_code in (200, 429, 503)
    data = resp.json()
    assert isinstance(data, dict)
    assert "traceback" not in resp.text.lower()
    if resp.status_code == 200:
        for src in data.get("sources", []):
            scheme = urlparse(str(src.get("url", ""))).scheme
            assert scheme in ("http", "https")


@pytest.mark.live
def test_live_rate_limit_check() -> None:
    if os.environ.get("PIXIR_CHECK_RATE_LIMIT") != "1":
        pytest.skip("Set PIXIR_CHECK_RATE_LIMIT=1 to actively probe the 429 rate-limit window.")
    statuses: list[int] = []
    retry_after_seen = False
    with httpx.Client(timeout=TIMEOUT_S) as client:
        for _ in range(25):
            resp = client.post(f"{BASE_URL}/api/chat", json={"prompt": "ping", "max_new_tokens": 4})
            statuses.append(resp.status_code)
            if resp.status_code == 429:
                retry_after_seen = bool(resp.headers.get("retry-after"))
                break
    assert 429 in statuses, f"Expected 429 within 25 requests, saw: {statuses}"
    assert retry_after_seen
