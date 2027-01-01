"""Unit tests for Phase 6 Day 28 polite HTTP crawler (mocked transport, zero network)."""

from __future__ import annotations

import pytest

from pixir.search.crawler import CrawlConfig, HttpResponse, PoliteCrawler
from pixir.search.discovery import PIXIR_USER_AGENT
from pixir.search.robots import RobotsEnforcer


def _public_dns(_host: str) -> list[str]:
    return ["93.184.216.34"]


def _make_enforcer(robots_txt: str = "User-agent: *\nAllow: /\nCrawl-delay: 2\n") -> RobotsEnforcer:
    return RobotsEnforcer(
        default_delay_s=1.0,
        fetch_fn=lambda _u, _ua, _t: (200, robots_txt),
        resolver=_public_dns,
    )


def test_crawler_honors_delay_user_agent_and_content_hash_dedup() -> None:
    now = 0.0
    slept: list[float] = []
    seen_ua: list[str] = []

    def fake_sleep(dt: float) -> None:
        nonlocal now
        slept.append(dt)
        now += dt

    def fake_transport(url: str, headers: dict[str, str], _timeout: float, _max_bytes: int) -> HttpResponse:
        seen_ua.append(headers["User-Agent"])
        return HttpResponse(
            200,
            {"content-type": "text/html; charset=utf-8"},
            b"<html><body><p>Clean article content.</p></body></html>",
        )

    crawler = PoliteCrawler(
        CrawlConfig(min_domain_delay_s=1.0, page_budget=5),
        robots=_make_enforcer("User-agent: *\nAllow: /\nCrawl-delay: 2.0\n"),
        transport=fake_transport,
        clock=lambda: now,
        sleep_fn=fake_sleep,
        resolver=_public_dns,
    )

    r1 = crawler.fetch_url("https://example.com/a")
    r2 = crawler.fetch_url("https://example.com/a")
    assert r1.skipped_reason is None and r1.unchanged is False
    assert r2.skipped_reason is None and r2.unchanged is True
    assert r1.content_hash == r2.content_hash
    assert seen_ua == [PIXIR_USER_AGENT, PIXIR_USER_AGENT]
    # 2nd request to same domain MUST wait Crawl-delay (2.0s)!
    assert slept and slept[0] == pytest.approx(2.0)


def test_crawler_skips_robots_non_html_oversized_and_unsafe_redirects() -> None:
    def fake_transport(url: str, _h: dict[str, str], _t: float, _mb: int) -> HttpResponse:
        if "pdf" in url:
            return HttpResponse(200, {"content-type": "application/pdf"}, b"%PDF")
        if "huge" in url:
            return HttpResponse(200, {"content-type": "text/html"}, b"x" * 200)
        if "evil-redir" in url:
            return HttpResponse(302, {"location": "http://169.254.169.254/latest/meta-data/"}, b"")
        return HttpResponse(200, {"content-type": "text/html"}, b"<html>ok</html>")

    crawler = PoliteCrawler(
        CrawlConfig(min_domain_delay_s=1.0, max_bytes=100, page_budget=5),
        robots=_make_enforcer("User-agent: *\nDisallow: /blocked\n"),
        transport=fake_transport,
        sleep_fn=lambda _dt: None,
        resolver=_public_dns,
    )

    assert crawler.fetch_url("https://example.com/blocked").skipped_reason == "robots_disallowed"
    assert (crawler.fetch_url("https://example.com/doc.pdf").skipped_reason or "").startswith("non_html")
    assert crawler.fetch_url("https://example.com/huge").skipped_reason == "response_too_large"
    assert (crawler.fetch_url("https://example.com/evil-redir").skipped_reason or "").startswith("unsafe_redirect")


def test_crawler_retries_5xx_respects_429_and_stops_at_page_budget() -> None:
    attempts: dict[str, int] = {}

    def fake_transport(url: str, _h: dict[str, str], _t: float, _mb: int) -> HttpResponse:
        attempts[url] = attempts.get(url, 0) + 1
        if "flaky" in url and attempts[url] == 1:
            return HttpResponse(503, {}, b"")
        if "limited" in url:
            return HttpResponse(429, {"retry-after": "5"}, b"")
        return HttpResponse(200, {"content-type": "text/html"}, b"<html>ok</html>")

    crawler = PoliteCrawler(
        CrawlConfig(min_domain_delay_s=1.0, max_retries=2, retry_backoff_s=0.0, page_budget=2),
        robots=_make_enforcer("User-agent: *\nAllow: /\n"),
        transport=fake_transport,
        sleep_fn=lambda _dt: None,
        resolver=_public_dns,
    )

    results = crawler.crawl(
        [
            "https://example.com/flaky",
            "https://example.com/limited",
            "https://example.com/page2",
            "https://example.com/page3",  # must NOT be fetched (budget=2 reached!)
        ]
    )
    assert attempts["https://example.com/flaky"] == 2
    assert results[0].skipped_reason is None
    assert results[1].status_code == 429
    assert results[2].skipped_reason is None
    assert "https://example.com/page3" not in attempts
    assert len(results) == 3

    with pytest.raises(ValueError, match="min_domain_delay_s"):
        CrawlConfig(min_domain_delay_s=0.2)
