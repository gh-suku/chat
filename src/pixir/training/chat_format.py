"""Compact chat and instruction formatting tailored to PIXIR-4180K (512-token context).

Template (single-turn SFT):
    ``<BOS>User: {instruction}[\\n{input}]\\nAssistant: {output}<EOS>``

Boundary note for Byte-level BPE (``PIXIRTokenizer``):
    ``ByteLevel`` pre-tokenization attaches the leading space ``" "`` to the first
    assistant word token (e.g. ``"ĠHello"``). Therefore tokenization splits cleanly at
    ``"User: ...\\nAssistant:"`` (prompt) and ``" " + output`` (assistant target) so
    concatenated token IDs match encoding the full string without boundary drift.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

USER_PREFIX = "User: "
ASSISTANT_MARKER = "\nAssistant:"
ASSISTANT_PREFIX = "\nAssistant: "


def format_user_turn(instruction: str, user_input: str = "") -> str:
    """Combine non-empty ``instruction`` and optional ``user_input`` into user turn text."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string.")
    if not isinstance(user_input, str):
        raise ValueError(f"user_input must be a str, got {type(user_input).__name__}.")
    inst = instruction.strip()
    inp = user_input.strip()
    return f"{inst}\n{inp}" if inp else inst


def format_prompt_prefix(instruction: str, user_input: str = "") -> str:
    """Return prompt text ending at ``\\nAssistant:`` (no trailing space, for BPE boundary)."""
    return f"{USER_PREFIX}{format_user_turn(instruction, user_input)}{ASSISTANT_MARKER}"


def format_prompt(instruction: str, user_input: str = "") -> str:
    """Return generation-ready prompt ending with ``\\nAssistant: ``."""
    return f"{format_prompt_prefix(instruction, user_input)} "


def format_assistant_segment(assistant_output: str) -> str:
    """Return assistant target segment starting with a single leading space."""
    if not isinstance(assistant_output, str) or not assistant_output.strip():
        raise ValueError("assistant_output must be a non-empty string.")
    return f" {assistant_output.strip()}"


def format_conversation(
    instruction: str,
    user_input: str = "",
    assistant_output: str = "",
    *,
    include_specials: bool = False,
    bos_token: str = "<BOS>",
    eos_token: str = "<EOS>",
) -> str:
    """Format a complete single-turn instruction conversation."""
    body = f"{format_prompt_prefix(instruction, user_input)}{format_assistant_segment(assistant_output)}"
    if include_specials:
        return f"{bos_token}{body}{eos_token}"
    return body


def format_chat_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = False,
) -> str:
    """Render a multi-turn ``[{role, content}, ...]`` chat history compactly."""
    if not messages:
        raise ValueError("messages must be a non-empty sequence.")
    lines: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "") or "").strip()
        if not content:
            raise ValueError(f"Empty message content for role {role!r}.")
        if role == "system":
            lines.append(f"System: {content}")
        elif role == "user":
            lines.append(f"User: {content}")
        elif role == "assistant":
            lines.append(f"Assistant: {content}")
        else:
            raise ValueError(f"Unsupported chat role {role!r}; expected system/user/assistant.")
    rendered = "\n".join(lines)
    if add_generation_prompt:
        rendered = f"{rendered}{ASSISTANT_PREFIX}"
    return rendered


def parse_assistant_reply(
    text: str,
    *,
    bos_token: str = "<BOS>",
    eos_token: str = "<EOS>",
    strict: bool = False,
) -> str:
    """Extract the clean assistant reply from formatted or decoded model output."""
    if not isinstance(text, str):
        raise ValueError(f"Expected str, got {type(text).__name__}.")
    cleaned = text
    if bos_token and cleaned.startswith(bos_token):
        cleaned = cleaned[len(bos_token) :]

    marker_idx = cleaned.find(ASSISTANT_MARKER)
    if marker_idx != -1:
        reply = cleaned[marker_idx + len(ASSISTANT_MARKER) :]
    elif cleaned.startswith("Assistant:"):
        reply = cleaned[len("Assistant:") :]
    elif strict:
        raise ValueError(f"Missing assistant marker {ASSISTANT_MARKER!r} in formatted text.")
    else:
        reply = cleaned

    if eos_token:
        eos_idx = reply.find(eos_token)
        if eos_idx != -1:
            reply = reply[:eos_idx]
    return reply.strip()
