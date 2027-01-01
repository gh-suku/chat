"""RFC 9309-aware ``robots.txt`` fetcher, parser, TTL cache, and fail-safe enforcer."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from pixir.search.discovery import (
    PIXIR_USER_AGENT,
    HostResolver,
    URLValidationError,
    url_origin,
    validate_safe_url,
)

RobotsFetcher = Callable[[str, str, float], tuple[int, str]]


@dataclass(frozen=True)
class _Rule:
    allow: bool
    pattern: str
    regex: re.Pattern[str]
    match_len: int


def _compile_rule_pattern(pattern: str) -> tuple[re.Pattern[str], int]:
    """Compile a robots.txt path pattern supporting ``*`` and trailing ``$``."""
    anchored_end = pattern.endswith("$")
    core = pattern[:-1] if anchored_end else pattern
    parts = [re.escape(part) for part in core.split("*")]
    regex_str = "^" + ".*".join(parts) + ("$" if anchored_end else "")
    return re.compile(regex_str), len(pattern)


class ParsedRobots:
    """Minimal longest-match ``robots.txt`` parser supporting float ``Crawl-delay``.

    Fixes two known stdlib ``urllib.robotparser`` pitfalls:
    1. Evaluates longest matching rule (RFC 9309), breaking ties in favor of ``Allow``.
    2. Accepts float ``Crawl-delay`` values (e.g. ``2.5`` or ``2.0``), not just integers.
    """

    def __init__(self, body: str) -> None:
        self._groups: dict[str, tuple[list[_Rule], float | None]] = {}
        self._parse(body)

    def _parse(self, body: str) -> None:
        current_agents: list[str] = []
        current_rules: list[_Rule] = []
        current_delay: float | None = None
        seen_directive = False

        def _flush() -> None:
            nonlocal current_agents, current_rules, current_delay, seen_directive
            if current_agents:
                for agent in current_agents:
                    existing_rules, existing_delay = self._groups.get(agent, ([], None))
                    merged_rules = [*existing_rules, *current_rules]
                    merged_delay = current_delay if current_delay is not None else existing_delay
                    self._groups[agent] = (merged_rules, merged_delay)
            current_agents = []
            current_rules = []
            current_delay = None
            seen_directive = False

        for raw_line in body.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            field, value = line.split(":", 1)
            key = field.strip().lower()
            val = value.strip()

            if key == "user-agent":
                if seen_directive:
                    _flush()
                agent = val.lower()
                if agent:
                    current_agents.append(agent)
            elif key in {"allow", "disallow"}:
                seen_directive = True
                if not val:
                    # Empty Disallow means allow all.
                    continue
                if not val.startswith("/"):
                    val = "/" + val
                regex, m_len = _compile_rule_pattern(val)
                current_rules.append(_Rule(allow=(key == "allow"), pattern=val, regex=regex, match_len=m_len))
            elif key == "crawl-delay":
                seen_directive = True
                try:
                    parsed = float(val)
                    if parsed >= 0.0:
                        current_delay = parsed
                except ValueError:
                    pass
        _flush()

    def _select_group(self, bot_token: str) -> tuple[list[_Rule], float | None]:
        needle = bot_token.lower().strip()
        best_agent: str | None = None
        best_len = -1
        for agent in self._groups:
            if agent == "*":
                continue
            if agent == needle or (agent and agent in needle):
                if len(agent) > best_len:
                    best_agent = agent
                    best_len = len(agent)
        if best_agent is not None:
            return self._groups[best_agent]
        return self._groups.get("*", ([], None))

    def can_fetch(self, bot_token: str, url: str) -> bool:
        rules, _ = self._select_group(bot_token)
        if not rules:
            return True
        parts = urlsplit(url)
        target = parts.path or "/"
        if parts.query:
            target = f"{target}?{parts.query}"

        best_rule: _Rule | None = None
        for rule in rules:
            if rule.regex.match(target):
                if best_rule is None or rule.match_len > best_rule.match_len or (
                    rule.match_len == best_rule.match_len and rule.allow and not best_rule.allow
                ):
                    best_rule = rule
        return True if best_rule is None else best_rule.allow

    def crawl_delay(self, bot_token: str) -> float | None:
        _, delay = self._select_group(bot_token)
        return delay


@dataclass(frozen=True)
class RobotsPolicy:
    """Cached parsed ``robots.txt`` state for a single origin."""

    origin: str
    parser: ParsedRobots | None
    crawl_delay: float | None
    allow_all: bool
    deny_all: bool
    fetched_at: float
    ttl_seconds: float
    failed_safe: bool = False


def default_robots_fetch(url: str, user_agent: str, timeout_s: float) -> tuple[int, str]:
    """Fetch ``robots.txt`` using stdlib ``urllib`` with an honest PIXIR ``User-Agent``."""
    req = Request(url, headers={"User-Agent": user_agent})
    try:
        with urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            body = resp.read(256 * 1024).decode("utf-8", errors="replace")
            return int(resp.status), body
    except HTTPError as exc:
        return int(exc.code), ""
    except (URLError, TimeoutError, OSError):
        return 0, ""


class RobotsEnforcer:
    """TTL-cached, fail-safe ``robots.txt`` compliance gate per origin."""

    def __init__(
        self,
        *,
        user_agent: str = PIXIR_USER_AGENT,
        default_delay_s: float = 1.0,
        ttl_seconds: float = 3600.0,
        timeout_s: float = 5.0,
        fetch_fn: RobotsFetcher | None = None,
        clock: Callable[[], float] = time.monotonic,
        resolver: HostResolver | None = None,
        resolve_dns: bool = True,
    ) -> None:
        if default_delay_s < 0.0:
            raise ValueError("default_delay_s must be >= 0.0.")
        if ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be > 0.0.")
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.0.")

        self.user_agent = user_agent
        self.bot_token = user_agent.split("/", 1)[0].strip()
        self.default_delay_s = float(default_delay_s)
        self.ttl_seconds = float(ttl_seconds)
        self.timeout_s = float(timeout_s)
        self._fetch_fn = fetch_fn if fetch_fn is not None else default_robots_fetch
        self._clock = clock
        self._resolver = resolver
        self._resolve_dns = resolve_dns
        self._cache: dict[str, RobotsPolicy] = {}

    def _is_expired(self, policy: RobotsPolicy) -> bool:
        return (self._clock() - policy.fetched_at) >= policy.ttl_seconds

    def get_policy(self, url: str) -> RobotsPolicy:
        """Return fresh cached ``RobotsPolicy`` for ``url``'s origin (fetching if needed)."""
        safe_url = validate_safe_url(
            url,
            resolver=self._resolver,
            resolve_dns=self._resolve_dns,
        )
        origin = url_origin(safe_url)
        existing = self._cache.get(origin)
        if existing is not None and not self._is_expired(existing):
            return existing

        robots_url = f"{origin}/robots.txt"
        now = self._clock()
        try:
            status, body = self._fetch_fn(robots_url, self.user_agent, self.timeout_s)
        except Exception:
            status, body = 0, ""

        if 200 <= status < 300:
            parser = ParsedRobots(body)
            delay = parser.crawl_delay(self.bot_token)
            policy = RobotsPolicy(
                origin=origin,
                parser=parser,
                crawl_delay=delay,
                allow_all=False,
                deny_all=False,
                fetched_at=now,
                ttl_seconds=self.ttl_seconds,
                failed_safe=False,
            )
        elif status in {404, 410}:
            # Standard RFC 9309: missing robots.txt allows crawling politely.
            policy = RobotsPolicy(
                origin=origin,
                parser=None,
                crawl_delay=None,
                allow_all=True,
                deny_all=False,
                fetched_at=now,
                ttl_seconds=self.ttl_seconds,
                failed_safe=False,
            )
        else:
            # Fail safe on transient errors, timeouts, 401/403/429/5xx: deny until TTL expires.
            policy = RobotsPolicy(
                origin=origin,
                parser=None,
                crawl_delay=None,
                allow_all=False,
                deny_all=True,
                fetched_at=now,
                ttl_seconds=self.ttl_seconds,
                failed_safe=True,
            )

        self._cache[origin] = policy
        return policy

    def can_fetch(self, url: str) -> bool:
        """Return True iff ``url`` passes SSRF checks and is permitted by ``robots.txt``."""
        try:
            safe_url = validate_safe_url(
                url,
                resolver=self._resolver,
                resolve_dns=self._resolve_dns,
            )
            policy = self.get_policy(safe_url)
        except URLValidationError:
            return False

        if policy.deny_all:
            return False
        if policy.allow_all or policy.parser is None:
            return True
        return bool(policy.parser.can_fetch(self.bot_token, safe_url))

    def get_crawl_delay(self, url: str) -> float:
        """Return effective per-domain delay (``max(default_delay_s, robots Crawl-delay)``)."""
        try:
            policy = self.get_policy(url)
        except URLValidationError:
            return self.default_delay_s
        if policy.crawl_delay is None:
            return self.default_delay_s
        return max(self.default_delay_s, policy.crawl_delay)
