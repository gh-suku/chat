"""Polite, rate-limited, robots.txt-compliant HTTP crawler for PIXIR Search."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pixir.search.discovery import (
    PIXIR_USER_AGENT,
    HostResolver,
    URLValidationError,
    url_origin,
    validate_safe_url,
)
from pixir.search.robots import RobotsEnforcer

_TRANSIENT_5XX = frozenset({500, 502, 503, 504})


@dataclass(frozen=True)
class HttpResponse:
    """Minimal transport-agnostic HTTP response structure."""

    status_code: int
    headers: dict[str, str]
    body: bytes


TransportFn = Callable[[str, dict[str, str], float, int], HttpResponse]


@dataclass(frozen=True)
class CrawlConfig:
    """Operational safety limits for ``PoliteCrawler`` (Rule 6)."""

    user_agent: str = PIXIR_USER_AGENT
    min_domain_delay_s: float = 1.0
    timeout_s: float = 10.0
    max_redirects: int = 3
    max_bytes: int = 2 * 1024 * 1024
    page_budget: int = 20
    max_retries: int = 2
    retry_backoff_s: float = 0.5
    allowed_content_types: tuple[str, ...] = ("text/html", "application/xhtml+xml")

    def __post_init__(self) -> None:
        if not self.user_agent.strip():
            raise ValueError("user_agent must be non-empty.")
        if self.min_domain_delay_s < 1.0:
            raise ValueError(
                f"min_domain_delay_s must be >= 1.0 per policy, got {self.min_domain_delay_s}."
            )
        if self.timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.0.")
        if self.max_redirects < 0:
            raise ValueError("max_redirects must be >= 0.")
        if self.max_bytes < 1:
            raise ValueError("max_bytes must be >= 1.")
        if self.page_budget < 1:
            raise ValueError("page_budget must be >= 1.")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        if self.retry_backoff_s < 0.0:
            raise ValueError("retry_backoff_s must be >= 0.0.")


@dataclass(frozen=True)
class CrawlResult:
    """Outcome of attempting to crawl one URL."""

    url: str
    final_url: str | None
    status_code: int
    content_type: str
    html: str
    content_hash: str
    fetched_at_utc: str
    skipped_reason: str | None = None
    unchanged: bool = False


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def default_http_transport(
    url: str,
    headers: dict[str, str],
    timeout_s: float,
    max_bytes: int,
) -> HttpResponse:
    """Perform a single non-redirecting HTTP GET bounded to ``max_bytes + 1`` bytes."""
    opener = build_opener(_NoRedirectHandler())
    req = Request(url, headers=headers)
    try:
        with opener.open(req, timeout=timeout_s) as resp:  # noqa: S310
            raw_headers = {k.lower(): v for k, v in resp.headers.items()}
            body = resp.read(max_bytes + 1)
            return HttpResponse(status_code=int(resp.status), headers=raw_headers, body=body)
    except HTTPError as exc:
        raw_headers = {k.lower(): v for k, v in (exc.headers.items() if exc.headers else [])}
        return HttpResponse(status_code=int(exc.code), headers=raw_headers, body=b"")
    except (URLError, TimeoutError, OSError):
        return HttpResponse(status_code=0, headers={}, body=b"")


class PoliteCrawler:
    """Single-host-concurrency, ``robots.txt``-aware crawler with content-hash dedup."""

    def __init__(
        self,
        cfg: CrawlConfig | None = None,
        *,
        robots: RobotsEnforcer | None = None,
        transport: TransportFn | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        resolver: HostResolver | None = None,
        resolve_dns: bool = True,
        allow_hosts: Sequence[str] | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else CrawlConfig()
        self.robots = (
            robots
            if robots is not None
            else RobotsEnforcer(
                user_agent=self.cfg.user_agent,
                default_delay_s=self.cfg.min_domain_delay_s,
                resolver=resolver,
                resolve_dns=resolve_dns,
            )
        )
        self._transport = transport if transport is not None else default_http_transport
        self._clock = clock
        self._sleep = sleep_fn
        self._resolver = resolver
        self._resolve_dns = resolve_dns
        self._allow_hosts = allow_hosts

        self._host_locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._last_request_at: dict[str, float] = {}
        self._retry_after_until: dict[str, float] = {}
        self._content_hashes: dict[str, str] = {}

    def _get_host_lock(self, origin: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._host_locks.get(origin)
            if lock is None:
                lock = threading.Lock()
                self._host_locks[origin] = lock
            return lock

    def _wait_for_domain(self, origin: str, required_delay_s: float) -> None:
        now = self._clock()
        wait_until = self._retry_after_until.get(origin, 0.0)
        last = self._last_request_at.get(origin)
        if last is not None:
            wait_until = max(wait_until, last + required_delay_s)
        sleep_for = wait_until - now
        if sleep_for > 0.0:
            self._sleep(sleep_for)
        self._last_request_at[origin] = self._clock()

    def _parse_retry_after(self, value: str | None) -> float:
        if not value:
            return self.cfg.min_domain_delay_s
        try:
            return max(0.0, min(60.0, float(value.strip())))
        except ValueError:
            return self.cfg.min_domain_delay_s

    def _is_html(self, content_type: str) -> bool:
        media = content_type.split(";", 1)[0].strip().lower()
        return media in self.cfg.allowed_content_types

    def fetch_url(self, raw_url: str) -> CrawlResult:
        """Politely fetch a single URL enforcing SSRF, ``robots.txt``, rate limits, and caps."""
        now_utc = datetime.now(timezone.utc).isoformat()
        try:
            current_url = validate_safe_url(
                raw_url,
                allow_hosts=self._allow_hosts,
                resolver=self._resolver,
                resolve_dns=self._resolve_dns,
            )
        except URLValidationError as exc:
            return CrawlResult(raw_url, None, 0, "", "", "", now_utc, skipped_reason=f"unsafe_url: {exc}")

        headers = {"User-Agent": self.cfg.user_agent, "Accept": "text/html,application/xhtml+xml"}
        redirects = 0

        while True:
            if not self.robots.can_fetch(current_url):
                return CrawlResult(
                    raw_url,
                    current_url,
                    0,
                    "",
                    "",
                    "",
                    now_utc,
                    skipped_reason="robots_disallowed",
                )

            origin = url_origin(current_url)
            delay_s = max(self.cfg.min_domain_delay_s, self.robots.get_crawl_delay(current_url))
            host_lock = self._get_host_lock(origin)

            resp: HttpResponse | None = None
            with host_lock:
                for attempt in range(self.cfg.max_retries + 1):
                    self._wait_for_domain(origin, delay_s)
                    resp = self._transport(current_url, headers, self.cfg.timeout_s, self.cfg.max_bytes)

                    if resp.status_code == 429:
                        wait_s = self._parse_retry_after(resp.headers.get("retry-after"))
                        self._retry_after_until[origin] = self._clock() + wait_s
                        return CrawlResult(
                            raw_url,
                            current_url,
                            429,
                            "",
                            "",
                            "",
                            now_utc,
                            skipped_reason=f"rate_limited_retry_after_{wait_s:.1f}s",
                        )

                    if resp.status_code in _TRANSIENT_5XX and attempt < self.cfg.max_retries:
                        backoff = self.cfg.retry_backoff_s * (2**attempt)
                        if backoff > 0.0:
                            self._sleep(backoff)
                        continue
                    break

            assert resp is not None
            if resp.status_code in {301, 302, 303, 307, 308}:
                if redirects >= self.cfg.max_redirects:
                    return CrawlResult(
                        raw_url,
                        current_url,
                        resp.status_code,
                        "",
                        "",
                        "",
                        now_utc,
                        skipped_reason="too_many_redirects",
                    )
                location = resp.headers.get("location", "").strip()
                if not location:
                    return CrawlResult(
                        raw_url,
                        current_url,
                        resp.status_code,
                        "",
                        "",
                        "",
                        now_utc,
                        skipped_reason="redirect_missing_location",
                    )
                next_url = urljoin(current_url, location)
                try:
                    current_url = validate_safe_url(
                        next_url,
                        allow_hosts=self._allow_hosts,
                        resolver=self._resolver,
                        resolve_dns=self._resolve_dns,
                    )
                except URLValidationError as exc:
                    return CrawlResult(
                        raw_url,
                        next_url,
                        resp.status_code,
                        "",
                        "",
                        "",
                        now_utc,
                        skipped_reason=f"unsafe_redirect: {exc}",
                    )
                redirects += 1
                continue

            if not (200 <= resp.status_code < 300):
                return CrawlResult(
                    raw_url,
                    current_url,
                    resp.status_code,
                    resp.headers.get("content-type", ""),
                    "",
                    "",
                    now_utc,
                    skipped_reason=f"http_status_{resp.status_code}",
                )

            ctype = resp.headers.get("content-type", "")
            if not self._is_html(ctype):
                return CrawlResult(
                    raw_url,
                    current_url,
                    resp.status_code,
                    ctype,
                    "",
                    "",
                    now_utc,
                    skipped_reason=f"non_html_content_type: {ctype}",
                )

            if len(resp.body) > self.cfg.max_bytes:
                return CrawlResult(
                    raw_url,
                    current_url,
                    resp.status_code,
                    ctype,
                    "",
                    "",
                    now_utc,
                    skipped_reason="response_too_large",
                )

            html_text = resp.body.decode("utf-8", errors="replace")
            content_hash = hashlib.sha256(html_text.encode("utf-8")).hexdigest()
            unchanged = self._content_hashes.get(current_url) == content_hash
            self._content_hashes[current_url] = content_hash

            return CrawlResult(
                url=raw_url,
                final_url=current_url,
                status_code=resp.status_code,
                content_type=ctype,
                html=html_text,
                content_hash=content_hash,
                fetched_at_utc=now_utc,
                skipped_reason=None,
                unchanged=unchanged,
            )

    def crawl(self, urls: Iterable[str]) -> list[CrawlResult]:
        """Crawl candidate URLs stopping strictly at ``cfg.page_budget`` fetched pages."""
        results: list[CrawlResult] = []
        fetched_ok = 0
        seen: set[str] = set()
        for raw_url in urls:
            if fetched_ok >= self.cfg.page_budget:
                break
            try:
                norm = validate_safe_url(
                    raw_url,
                    allow_hosts=self._allow_hosts,
                    resolver=self._resolver,
                    resolve_dns=self._resolve_dns,
                )
            except URLValidationError as exc:
                results.append(
                    CrawlResult(
                        raw_url,
                        None,
                        0,
                        "",
                        "",
                        "",
                        datetime.now(timezone.utc).isoformat(),
                        skipped_reason=f"unsafe_url: {exc}",
                    )
                )
                continue
            if norm in seen:
                continue
            seen.add(norm)
            result = self.fetch_url(norm)
            results.append(result)
            if result.skipped_reason is None:
                fetched_ok += 1
        return results
