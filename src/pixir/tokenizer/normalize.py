"""UTF-8 text normalization for PIXIR Byte-level BPE tokenization."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator
from typing import Literal

NormForm = Literal["NFC", "NFKC"]

DEFAULT_NORM_FORM: NormForm = "NFC"
_VALID_NORM_FORMS = {"NFC", "NFKC"}

# Typographic / non-breaking spaces normalized to ASCII space.
_ALT_SPACES_RE = re.compile(r"[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
# Byte-order mark and zero-width non-joiner/joiner junk (keep U+200D ZWJ for compound emojis).
_INVISIBLE_JUNK_RE = re.compile(r"[\ufeff\u200b\u200c\u2060]")
_HORIZONTAL_WS_RE = re.compile(r"[ \t]+")


def normalize_text(
    text: str,
    form: NormForm = DEFAULT_NORM_FORM,
    collapse_spaces: bool = True,
    max_consecutive_newlines: int = 2,
) -> str:
    """Normalize UTF-8 text idempotently while preserving case, punctuation, and emojis.

    Designed for Byte-level BPE and grammar/chat tasks:
    - Applies Unicode ``NFC`` (default) so accents are canonically composed without
      altering semantic forms like superscripts or ligatures (unlike ``NFKC``).
    - Normalizes line endings (``\\r\\n`` / ``\\r`` -> ``\\n``).
    - Strips C0/C1 control characters (category ``Cc``) except ``\\n`` and ``\\t``,
      plus BOM and zero-width junk while keeping ``U+200D`` ZWJ for compound emojis.
    - Optionally collapses horizontal whitespace per line and caps consecutive newlines.
    - Strictly preserves letter casing and punctuation.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}.")
    if form not in _VALID_NORM_FORMS:
        raise ValueError(f"Unsupported normalization form {form!r}; expected 'NFC' or 'NFKC'.")
    if isinstance(max_consecutive_newlines, bool) or max_consecutive_newlines < 1:
        raise ValueError(
            f"max_consecutive_newlines must be >= 1, got {max_consecutive_newlines!r}."
        )

    if not text:
        return ""

    out = unicodedata.normalize(form, text)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    out = _INVISIBLE_JUNK_RE.sub("", out)
    out = "".join(
        ch for ch in out if ch in ("\n", "\t") or unicodedata.category(ch) != "Cc"
    )

    if collapse_spaces:
        out = _ALT_SPACES_RE.sub(" ", out)
        lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in out.split("\n")]
        out = "\n".join(lines)
        newline_cap_re = re.compile(rf"\n{{{max_consecutive_newlines + 1},}}")
        out = newline_cap_re.sub("\n" * max_consecutive_newlines, out)
        out = out.strip("\n")

    return out


def iter_normalized_texts(
    texts: Iterable[str],
    *,
    form: NormForm = DEFAULT_NORM_FORM,
    collapse_spaces: bool = True,
    max_consecutive_newlines: int = 2,
    min_chars: int = 1,
) -> Iterator[str]:
    """Yield normalized non-empty documents meeting ``min_chars`` length."""
    if isinstance(min_chars, bool) or min_chars < 1:
        raise ValueError(f"min_chars must be >= 1, got {min_chars!r}.")
    for raw in texts:
        cleaned = normalize_text(
            raw,
            form=form,
            collapse_spaces=collapse_spaces,
            max_consecutive_newlines=max_consecutive_newlines,
        )
        if len(cleaned) >= min_chars:
            yield cleaned
