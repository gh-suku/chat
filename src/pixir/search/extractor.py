"""Stdlib HTML content extractor stripping scripts, styles, nav, footer, aside, and forms."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser

_STRIP_TAGS = frozenset(
    {"script", "style", "nav", "footer", "aside", "form", "noscript", "svg", "iframe", "button", "select"}
)
_BLOCK_TAGS = frozenset(
    {"p", "div", "section", "article", "main", "li", "br", "tr", "td", "th", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6"}
)
_HEADING_TAGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})
_NOISE_ATTR_RE = re.compile(
    r"(?:^|[\s_-])(?:advert|advertisement|ad-slot|adsense|cookie-banner|cookie-consent|newsletter-popup|social-share|breadcrumb|nav-menu)(?:$|[\s_-])",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"[ \t\r\f\v]+")


@dataclass(frozen=True)
class ExtractedPage:
    """Readable structured content extracted from an HTML document."""

    url: str
    title: str
    headings: tuple[str, ...]
    text: str
    used_main_region: bool


class _ReadableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.headings: list[str] = []
        self.body_chunks: list[str] = []
        self.main_chunks: list[str] = []

        self._in_title = False
        self._heading_tag: str | None = None
        self._heading_parts: list[str] = []
        self._strip_stack: list[str] = []
        self._main_depth = 0

    def _should_skip(self) -> bool:
        return len(self._strip_stack) > 0

    def _is_noisy_element(self, attrs: list[tuple[str, str | None]]) -> bool:
        for name, val in attrs:
            if not val:
                continue
            key = name.lower()
            if key == "role" and val.lower().strip() in {"navigation", "banner", "contentinfo", "complementary", "search"}:
                return True
            if key in {"class", "id"} and _NOISE_ATTR_RE.search(val):
                return True
            if key == "hidden":
                return True
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _VOID_TAGS:
            if t == "br" and not self._should_skip():
                self.body_chunks.append("\n")
                if self._main_depth > 0:
                    self.main_chunks.append("\n")
            return

        if t == "title" and not self._should_skip():
            self._in_title = True

        if self._should_skip():
            if t in _STRIP_TAGS or self._is_noisy_element(attrs):
                self._strip_stack.append(t)
            return

        if t in _STRIP_TAGS or self._is_noisy_element(attrs):
            self._strip_stack.append(t)
            return

        if t in {"article", "main"}:
            self._main_depth += 1

        if t in _HEADING_TAGS:
            self._heading_tag = t
            self._heading_parts = []

        if t in _BLOCK_TAGS:
            self.body_chunks.append("\n")
            if self._main_depth > 0:
                self.main_chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False

        if self._strip_stack:
            if self._strip_stack[-1] == t:
                self._strip_stack.pop()
            elif t in self._strip_stack:
                while self._strip_stack and self._strip_stack.pop() != t:
                    pass
            return

        if self._heading_tag == t:
            heading = _WS_RE.sub(" ", "".join(self._heading_parts)).strip()
            if heading:
                self.headings.append(heading)
            self._heading_tag = None
            self._heading_parts = []

        if t in {"article", "main"} and self._main_depth > 0:
            self._main_depth -= 1

        if t in _BLOCK_TAGS:
            self.body_chunks.append("\n")
            if self._main_depth > 0:
                self.main_chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not data:
            return
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._should_skip():
            return
        text = html.unescape(data)
        if self._heading_tag is not None:
            self._heading_parts.append(text)
        self.body_chunks.append(text)
        if self._main_depth > 0:
            self.main_chunks.append(text)


def _collapse_lines(parts: list[str]) -> str:
    raw = "".join(parts)
    lines = [_WS_RE.sub(" ", line).strip() for line in raw.splitlines()]
    return "\n".join(line for line in lines if line)


def extract_html(raw_html: str, *, url: str = "") -> ExtractedPage:
    """Extract clean readable title, headings, and body prose from HTML."""
    if not isinstance(raw_html, str) or not raw_html.strip():
        return ExtractedPage(url=url, title="", headings=(), text="", used_main_region=False)

    parser = _ReadableHTMLParser()
    parser.feed(raw_html)
    parser.close()

    title = _WS_RE.sub(" ", html.unescape("".join(parser.title_parts))).strip()
    main_text = _collapse_lines(parser.main_chunks)
    body_text = _collapse_lines(parser.body_chunks)

    if len(main_text) >= 40:
        return ExtractedPage(
            url=url,
            title=title,
            headings=tuple(parser.headings),
            text=main_text,
            used_main_region=True,
        )
    return ExtractedPage(
        url=url,
        title=title,
        headings=tuple(parser.headings),
        text=body_text,
        used_main_region=False,
    )
