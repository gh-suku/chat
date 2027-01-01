"""Content cleaning, boilerplate stripping, line dedup, and quality scoring for PIXIR Search."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pixir.tokenizer.normalize import normalize_text

_BOILERPLATE_PATTERNS = (
    "accept all cookies",
    "we use cookies",
    "cookie preferences",
    "cookie policy",
    "privacy policy",
    "terms of service",
    "all rights reserved",
    "subscribe to our newsletter",
    "sign up for our newsletter",
    "follow us on",
    "share this article",
    "back to top",
    "copyright ©",
)
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


@dataclass(frozen=True)
class CleanPageConfig:
    """Quality thresholds for extracted web pages."""

    min_words: int = 10
    min_alpha_ratio: float = 0.50
    min_line_chars: int = 3


@dataclass(frozen=True)
class CleanedDocument:
    """Quality-checked, deduplicated clean prose ready for chunking."""

    text: str
    word_count: int
    alpha_ratio: float
    dropped_boilerplate_lines: int
    dropped_duplicate_lines: int
    passed_quality: bool
    reject_reason: str | None = None


def _line_fingerprint(line: str) -> str:
    canon = " ".join(line.lower().split())
    return hashlib.blake2b(canon.encode("utf-8"), digest_size=8).hexdigest()


def _is_boilerplate(line: str) -> bool:
    lower = line.lower()
    if any(pat in lower for pat in _BOILERPLATE_PATTERNS):
        return True
    # Pure punctuation/symbols line
    if not any(ch.isalnum() for ch in line):
        return True
    return False


def _alpha_ratio(text: str) -> float:
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    return sum(1 for ch in non_ws if ch.isalpha()) / float(len(non_ws))


def clean_extracted_text(
    raw_text: str,
    cfg: CleanPageConfig | None = None,
) -> CleanedDocument:
    """Normalize, strip boilerplate lines, deduplicate repeated lines, and score quality."""
    c_cfg = cfg if cfg is not None else CleanPageConfig()
    if not isinstance(raw_text, str) or not raw_text.strip():
        return CleanedDocument("", 0, 0.0, 0, 0, False, reject_reason="empty")

    normalized = normalize_text(raw_text)
    seen_lines: set[str] = set()
    kept_lines: list[str] = []
    dropped_bp = 0
    dropped_dup = 0

    for line in normalized.splitlines():
        s = line.strip()
        if len(s) < c_cfg.min_line_chars:
            continue
        if _is_boilerplate(s):
            dropped_bp += 1
            continue
        fp = _line_fingerprint(s)
        if fp in seen_lines:
            dropped_dup += 1
            continue
        seen_lines.add(fp)
        kept_lines.append(s)

    cleaned = "\n".join(kept_lines)
    words = _WORD_RE.findall(cleaned)
    word_count = len(words)
    ratio = _alpha_ratio(cleaned)

    if word_count < c_cfg.min_words:
        return CleanedDocument(
            cleaned,
            word_count,
            ratio,
            dropped_bp,
            dropped_dup,
            False,
            reject_reason=f"too_few_words ({word_count} < {c_cfg.min_words})",
        )
    if ratio < c_cfg.min_alpha_ratio:
        return CleanedDocument(
            cleaned,
            word_count,
            ratio,
            dropped_bp,
            dropped_dup,
            False,
            reject_reason=f"low_alpha_ratio ({ratio:.2f} < {c_cfg.min_alpha_ratio:.2f})",
        )

    return CleanedDocument(
        text=cleaned,
        word_count=word_count,
        alpha_ratio=ratio,
        dropped_boilerplate_lines=dropped_bp,
        dropped_duplicate_lines=dropped_dup,
        passed_quality=True,
        reject_reason=None,
    )
