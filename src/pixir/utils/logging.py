"""Structured console/file logging with automatic secret redaction."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

REDACTED = "[REDACTED]"

_DEFAULT_SECRET_ENV_VARS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "PIXIR_API_SHARED_SECRET",
    "CLOUDFLARE_API_TOKEN",
    "SUPABASE_SERVICE_ROLE_KEY",
    "SUPABASE_ANON_KEY",
    "PIXIR_SUPABASE_ANON_KEY",
)

_MIN_ENV_SECRET_LEN = 6

# Compiled regex rules applied in order. Key/value patterns keep the key name
# visible for debugging while stripping the sensitive value.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Hugging Face access tokens (e.g. hf_xxxxxxxxxxxxxxxx)
    (re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"), REDACTED),
    # GitHub personal/OAuth/fine-grained tokens
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), REDACTED),
    # Common sk- style API keys
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), REDACTED),
    # HTTP Authorization Bearer tokens
    (re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9._~+/=-]{8,}"), rf"\1{REDACTED}"),
    # JSON / dict quoted secrets: "api_key": "value"
    (
        re.compile(
            r"(?i)(['\"]?(?:hf_token|access_token|api[_-]?key|secret|password|authorization|shared_secret)['\"]?\s*[:=]\s*)(['\"])([^'\"]+)\2"
        ),
        rf"\1\2{REDACTED}\2",
    ),
    # Unquoted key=value or key: value secrets
    (
        re.compile(
            r"(?i)(\b(?:hf_token|access_token|api[_-]?key|secret|password|shared_secret)\s*[:=]\s*)([^\s,;'\"]+)"
        ),
        rf"\1{REDACTED}",
    ),
)

_VALID_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
}


def _collect_env_secrets() -> tuple[str, ...]:
    values: list[str] = []
    for var in _DEFAULT_SECRET_ENV_VARS:
        val = os.environ.get(var, "")
        if len(val) >= _MIN_ENV_SECRET_LEN:
            values.append(val)
    return tuple(values)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Mask token-like substrings and known secret literals in ``text``."""
    sanitized = text
    literals = sorted(
        {s for s in extra_secrets if isinstance(s, str) and s},
        key=len,
        reverse=True,
    )
    for literal in literals:
        if literal in sanitized:
            sanitized = sanitized.replace(literal, REDACTED)
    for pattern, replacement in _SECRET_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


class SecretRedactingFilter(logging.Filter):
    """Logging filter that redacts secrets from formatted log messages."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        super().__init__()
        self._secrets: tuple[str, ...] = tuple(
            sorted(
                {s for s in (*_collect_env_secrets(), *extra_secrets) if s},
                key=len,
                reverse=True,
            )
        )

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_secrets(rendered, self._secrets)
        record.args = ()
        return True


class _RedactingMixin:
    def __init__(self, *args: object, extra_secrets: Iterable[str] = (), **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        self._secrets: tuple[str, ...] = tuple(
            sorted(
                {s for s in (*_collect_env_secrets(), *extra_secrets) if s},
                key=len,
                reverse=True,
            )
        )

    def _redact_exc(self, record: logging.LogRecord) -> str | None:
        if not record.exc_info:
            return None
        formatted = self.formatException(record.exc_info)  # type: ignore[attr-defined]
        return redact_secrets(formatted, self._secrets)


class TextLogFormatter(_RedactingMixin, logging.Formatter):
    """Human-readable UTC timestamped formatter with redacted tracebacks."""

    def __init__(self, extra_secrets: Iterable[str] = ()) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%SZ",
            extra_secrets=extra_secrets,
        )
        self.converter = lambda timestamp: datetime.fromtimestamp(
            timestamp, tz=timezone.utc
        ).timetuple()

    def format(self, record: logging.LogRecord) -> str:
        message = redact_secrets(record.getMessage(), self._secrets)
        ts = self.formatTime(record, self.datefmt)
        base = f"{ts} | {record.levelname:<8} | {record.name} | {message}"
        exc = self._redact_exc(record)
        if exc:
            return f"{base}\n{exc}"
        return base


class JsonLogFormatter(_RedactingMixin, logging.Formatter):
    """Single-line JSON formatter with redacted message and exception text."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage(), self._secrets),
        }
        exc = self._redact_exc(record)
        if exc:
            payload["exception"] = exc
        return json.dumps(payload, ensure_ascii=False)


def _resolve_level(level: str | int | None) -> int:
    if level is None:
        level = os.environ.get("PIXIR_LOG_LEVEL", "INFO")
    if isinstance(level, bool):
        raise ValueError("Log level cannot be a bool.")
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        normalized = level.strip().upper()
        if normalized in _VALID_LEVELS:
            return _VALID_LEVELS[normalized]
    raise ValueError(f"Unsupported log level: {level!r}.")


def get_logger(
    name: str = "pixir",
    level: str | int | None = None,
    log_file: str | Path | None = None,
    json_format: bool = False,
    extra_secrets: Iterable[str] = (),
) -> logging.Logger:
    """Create or reconfigure a secret-redacting PIXIR logger.

    Args:
        name: Logger name.
        level: Log level name or integer; falls back to ``PIXIR_LOG_LEVEL`` env
            var or ``INFO``.
        log_file: Optional file path for persistent UTF-8 logs.
        json_format: Emit single-line JSON logs when True, structured text otherwise.
        extra_secrets: Optional additional secret literals to redact.

    Returns:
        Configured ``logging.Logger`` with ``propagate = False``.
    """
    resolved_level = _resolve_level(level)
    secrets = tuple(extra_secrets)

    logger = logging.getLogger(name)
    logger.setLevel(resolved_level)
    logger.propagate = False

    # Replace previously attached handlers so repeated calls never duplicate lines.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        existing.close()

    formatter: logging.Formatter = (
        JsonLogFormatter(extra_secrets=secrets)
        if json_format
        else TextLogFormatter(extra_secrets=secrets)
    )
    redactor = SecretRedactingFilter(extra_secrets=secrets)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redactor)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        logger.addHandler(file_handler)

    return logger
