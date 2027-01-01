"""Unit tests for Phase 6 Day 27 URL discovery, SSRF guard, and robots.txt enforcer."""

from __future__ import annotations

import pytest

from pixir.search.discovery import (
    PIXIR_USER_AGENT,
    URLValidationError,
    dedup_safe_urls,
    is_ip_public,
    normalize_url,
    parse_sitemap_xml,
    validate_safe_url,
)
from pixir.search.robots import RobotsEnforcer


def _public_dns(_host: str) -> list[str]:
    return ["93.184.216.34"]


def test_url_canonicalization_and_dedup() -> None:
    assert (
        normalize_url("HTTPS://Example.COM:443/docs?b=2&utm_source=x&a=1#frag")
        == "https://example.com/docs?a=1&b=2"
    )
    assert normalize_url("http://example.com:80") == "http://example.com/"

    with pytest.raises(URLValidationError, match="scheme"):
        normalize_url("ftp://example.com/file")
    with pytest.raises(URLValidationError, match="scheme"):
        normalize_url("file:///etc/passwd")
    with pytest.raises(URLValidationError, match="credentials"):
        normalize_url("https://user:pass@example.com/secret")

    accepted, rejected = dedup_safe_urls(
        [
            "https://example.com/a?utm_campaign=1#top",
            "https://EXAMPLE.COM/a",
            "http://127.0.0.1/admin",
        ],
        resolver=_public_dns,
    )
    assert accepted == ["https://example.com/a"]
    assert len(rejected) == 1


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://localhost/health",
        "http://sub.localhost/test",
        "http://127.0.0.1/admin",
        "http://10.0.0.5/internal",
        "http://172.16.0.1/internal",
        "http://192.168.1.10/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://metadata.google.internal/computeMetadata/v1/",
    ],
)
def test_ssrf_blocks_private_loopback_and_metadata_targets(bad_url: str) -> None:
    with pytest.raises(URLValidationError):
        validate_safe_url(bad_url, resolver=_public_dns)


def test_ssrf_blocks_domain_resolving_to_private_ip_and_allowlist() -> None:
    assert is_ip_public("93.184.216.34") is True
    assert is_ip_public("169.254.169.254") is False
    assert is_ip_public("10.1.2.3") is False

    with pytest.raises(URLValidationError, match="SSRF"):
        validate_safe_url("https://evil.example.com/", resolver=lambda _h: ["127.0.0.1"])

    assert (
        validate_safe_url(
            "https://docs.python.org/3/",
            allow_hosts=["python.org"],
            resolver=_public_dns,
        )
        == "https://docs.python.org/3/"
    )
    with pytest.raises(URLValidationError, match="allow_hosts"):
        validate_safe_url("https://other.org/", allow_hosts=["python.org"], resolver=_public_dns)


def test_sitemap_xml_parser_and_entity_guard() -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
      <url><loc>https://example.com/page1#section</loc></url>
      <url><loc>https://example.com/page1</loc></url>
      <url><loc>https://example.com/page2?utm_source=news</loc></url>
      <url><loc>javascript:alert(1)</loc></url>
    </urlset>"""
    urls = parse_sitemap_xml(xml)
    assert urls == ["https://example.com/page1", "https://example.com/page2"]

    with pytest.raises(URLValidationError, match="DOCTYPE"):
        parse_sitemap_xml("<!DOCTYPE foo [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]><urlset/>")


def test_robots_allow_disallow_crawl_delay_ttl_and_fail_safe() -> None:
    now = 0.0
    fetch_calls: list[str] = []
    robots_body = (
        "User-agent: *\n"
        "Disallow: /private/\n"
        "Allow: /private/public.html\n"
        "Crawl-delay: 2.5\n"
    )
    responses = [(200, robots_body), (503, "")]

    def fake_fetch(url: str, ua: str, _timeout: float) -> tuple[int, str]:
        assert ua == PIXIR_USER_AGENT
        fetch_calls.append(url)
        return responses.pop(0)

    enforcer = RobotsEnforcer(
        default_delay_s=1.0,
        ttl_seconds=60.0,
        fetch_fn=fake_fetch,
        clock=lambda: now,
        resolver=_public_dns,
    )

    assert enforcer.can_fetch("https://example.com/article") is True
    assert enforcer.can_fetch("https://example.com/private/secret") is False
    assert enforcer.can_fetch("https://example.com/private/public.html") is True
    assert enforcer.get_crawl_delay("https://example.com/article") == pytest.approx(2.5)
    # Cached within TTL -> only 1 fetch!
    assert len(fetch_calls) == 1

    # Advance past TTL -> re-fetches and gets 503 -> MUST fail safe (deny all)!
    now = 65.0
    assert enforcer.can_fetch("https://example.com/article") is False
    assert len(fetch_calls) == 2

    # 404 robots.txt permits polite crawling.
    enforcer_404 = RobotsEnforcer(
        default_delay_s=1.5,
        fetch_fn=lambda _u, _ua, _t: (404, ""),
        resolver=_public_dns,
    )
    assert enforcer_404.can_fetch("https://example.com/open") is True
    assert enforcer_404.get_crawl_delay("https://example.com/open") == pytest.approx(1.5)
