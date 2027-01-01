"""URL discovery, canonicalization, sitemap parsing, and SSRF guard for PIXIR Search."""

from __future__ import annotations

import ipaddress
import socket
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

PIXIR_USER_AGENT = "PIXIRSearchBot/0.1 (+https://chat.pixir.in/bot-info)"

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata.google.internal",
        "metadata",
    }
)
_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal")
_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid"})

HostResolver = Callable[[str], Sequence[str]]


class URLValidationError(ValueError):
    """Raised when a URL is malformed, uses a disallowed scheme, or fails SSRF checks."""


def normalize_url(raw_url: str) -> str:
    """Canonicalize an ``http``/``https`` URL (strip fragment, default port, tracking params)."""
    if not isinstance(raw_url, str):
        raise URLValidationError(f"URL must be a str, got {type(raw_url).__name__}.")
    cleaned = raw_url.strip()
    if not cleaned:
        raise URLValidationError("URL must be non-empty.")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise URLValidationError(f"Disallowed URL scheme {scheme!r}; only http/https allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise URLValidationError("URLs containing embedded credentials are not allowed.")
    if not parsed.hostname:
        raise URLValidationError(f"Missing hostname in URL {raw_url!r}.")

    host = parsed.hostname.lower().rstrip(".")
    if not host:
        raise URLValidationError(f"Invalid hostname in URL {raw_url!r}.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise URLValidationError(f"Invalid port in URL {raw_url!r}.") from exc

    # Reconstruct netloc preserving IPv6 brackets and dropping default ports.
    host_display = f"[{host}]" if ":" in host else host
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc = host_display
    else:
        netloc = f"{host_display}:{port}"

    path = parsed.path or "/"
    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS
        and not any(k.lower().startswith(pref) for pref in _TRACKING_PARAM_PREFIXES)
    ]
    filtered_params.sort()
    query = urlencode(filtered_params, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def url_origin(url: str) -> str:
    """Return ``scheme://netloc`` origin for a canonicalized URL."""
    norm = normalize_url(url)
    parts = urlsplit(norm)
    return f"{parts.scheme}://{parts.netloc}"


def is_ip_public(ip_str: str) -> bool:
    """Return True iff ``ip_str`` is a globally routable public IPv4/IPv6 address."""
    try:
        addr = ipaddress.ip_address(ip_str.strip("[]"))
    except ValueError:
        return False
    # Explicitly reject non-global ranges (loopback, RFC1918, link-local/169.254.169.254, multicast, reserved).
    return bool(addr.is_global) and not (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def default_resolve_host_ips(hostname: str) -> list[str]:
    """Resolve ``hostname`` via OS DNS into unique IP address strings."""
    infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    ips: list[str] = []
    seen: set[str] = set()
    for info in infos:
        ip = str(info[4][0])
        if ip not in seen:
            seen.add(ip)
            ips.append(ip)
    return ips


def _host_allowed(host: str, allow_hosts: Sequence[str] | None) -> bool:
    if not allow_hosts:
        return True
    norm_host = host.lower().rstrip(".")
    for entry in allow_hosts:
        target = entry.lower().strip().rstrip(".")
        if not target:
            continue
        if norm_host == target or norm_host.endswith("." + target):
            return True
    return False


def validate_safe_url(
    raw_url: str,
    *,
    allow_hosts: Sequence[str] | None = None,
    resolver: HostResolver | None = None,
    resolve_dns: bool = True,
) -> str:
    """Normalize and validate a URL against scheme, hostname, allowlist, and SSRF checks."""
    norm = normalize_url(raw_url)
    host = (urlsplit(norm).hostname or "").lower().rstrip(".")

    if host in _BLOCKED_HOSTNAMES or any(host.endswith(suf) for suf in _BLOCKED_SUFFIXES):
        raise URLValidationError(f"Blocked local/internal hostname: {host!r}.")
    if not _host_allowed(host, allow_hosts):
        raise URLValidationError(f"Hostname {host!r} is not in allow_hosts.")

    # Direct IP literal check.
    try:
        ipaddress.ip_address(host.strip("[]"))
        is_literal = True
    except ValueError:
        is_literal = False

    if is_literal:
        if not is_ip_public(host):
            raise URLValidationError(f"Blocked non-public IP literal: {host!r}.")
        return norm

    if resolve_dns:
        lookup = resolver if resolver is not None else default_resolve_host_ips
        try:
            ips = list(lookup(host))
        except OSError as exc:
            raise URLValidationError(f"DNS resolution failed for {host!r}: {exc}") from exc
        if not ips:
            raise URLValidationError(f"DNS resolution returned no addresses for {host!r}.")
        for ip in ips:
            if not is_ip_public(ip):
                raise URLValidationError(
                    f"Blocked SSRF target: {host!r} resolved to non-public IP {ip!r}."
                )
    return norm


def parse_sitemap_xml(xml_text: str, *, max_urls: int = 500) -> list[str]:
    """Extract normalized unique URLs from sitemap XML (``urlset`` or ``sitemapindex``)."""
    if not isinstance(xml_text, str) or not xml_text.strip():
        return []
    if max_urls < 1:
        raise ValueError(f"max_urls must be >= 1, got {max_urls!r}.")
    upper = xml_text.upper()
    if "<!ENTITY" in upper or "<!DOCTYPE" in upper:
        raise URLValidationError("Refusing sitemap XML containing DOCTYPE/ENTITY declarations.")

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise URLValidationError(f"Malformed sitemap XML: {exc}") from exc

    found: list[str] = []
    seen: set[str] = set()
    for elem in root.iter():
        tag = elem.tag.split("}", 1)[-1].lower()
        if tag != "loc" or not elem.text:
            continue
        try:
            norm = normalize_url(elem.text)
        except URLValidationError:
            continue
        if norm not in seen:
            seen.add(norm)
            found.append(norm)
            if len(found) >= max_urls:
                break
    return found


def dedup_safe_urls(
    urls: Iterable[str],
    *,
    allow_hosts: Sequence[str] | None = None,
    resolver: HostResolver | None = None,
    resolve_dns: bool = True,
) -> tuple[list[str], list[tuple[str, str]]]:
    """Validate, canonicalize, and deduplicate candidate URLs.

    Returns ``(accepted_urls, rejected_pairs)`` where each rejected pair is ``(raw_url, reason)``.
    """
    accepted: list[str] = []
    rejected: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in urls:
        try:
            norm = validate_safe_url(
                raw,
                allow_hosts=allow_hosts,
                resolver=resolver,
                resolve_dns=resolve_dns,
            )
        except URLValidationError as exc:
            rejected.append((str(raw), str(exc)))
            continue
        if norm not in seen:
            seen.add(norm)
            accepted.append(norm)
    return accepted, rejected
