"""Strict 512-token-budgeted RAG context builder and citation formatter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pixir.search.retriever import RetrievedPassage
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.chat_format import format_prompt_prefix


@dataclass(frozen=True)
class ContextBudgetConfig:
    """Token budget keeping ``prompt + reply_headroom <= max_context_tokens``."""

    max_context_tokens: int = 512
    reply_headroom_tokens: int = 96
    max_snippet_chars: int = 320

    def __post_init__(self) -> None:
        if self.max_context_tokens < 32:
            raise ValueError("max_context_tokens must be >= 32.")
        if self.reply_headroom_tokens < 0 or self.reply_headroom_tokens >= self.max_context_tokens:
            raise ValueError(
                f"reply_headroom_tokens ({self.reply_headroom_tokens}) must be in "
                f"[0, {self.max_context_tokens - 1}]."
            )
        if self.max_snippet_chars < 20:
            raise ValueError("max_snippet_chars must be >= 20.")


@dataclass(frozen=True)
class BuiltContext:
    """Token-bounded prompt string plus matching citation metadata."""

    prompt: str
    sources: tuple[dict[str, Any], ...]
    prompt_tokens: int
    used_rag: bool


def _prompt_tok_len(text: str, tokenizer: PIXIRTokenizer) -> int:
    # Add 1 token for <BOS> prepended during PIXIREngine generation.
    return 1 + len(tokenizer.encode(text, truncate=False))


def build_rag_context(
    question: str,
    passages: Sequence[RetrievedPassage],
    tokenizer: PIXIRTokenizer,
    cfg: ContextBudgetConfig | None = None,
) -> BuiltContext:
    """Pack top-ranked passages cleanly inside ``max_context_tokens - reply_headroom_tokens``.

    - Drops lower-ranked passages when the token budget is tight.
    - Guarantees cited ``sources`` correspond 1-to-1 with passages actually injected.
    - Falls back gracefully to a non-RAG prompt (``used_rag=False, sources=()``) when
      no passages are supplied or none fit in the remaining token budget.
    """
    b_cfg = cfg if cfg is not None else ContextBudgetConfig()
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    max_prompt_tokens = b_cfg.max_context_tokens - b_cfg.reply_headroom_tokens
    clean_q = question.strip()
    plain_prompt = format_prompt_prefix(clean_q)
    plain_toks = _prompt_tok_len(plain_prompt, tokenizer)

    if not passages or plain_toks >= max_prompt_tokens:
        return BuiltContext(
            prompt=plain_prompt,
            sources=(),
            prompt_tokens=plain_toks,
            used_rag=False,
        )

    rag_instruction = "Answer concisely using the context below."
    accepted_lines: list[str] = []
    sources: list[dict[str, Any]] = []
    best_prompt = plain_prompt
    best_toks = plain_toks

    for passage in passages:
        chk = passage.chunk
        next_id = len(sources) + 1
        title_part = f"{chk.title}: " if chk.title else ""
        raw_snippet = " ".join(chk.text.split())
        snippet = (
            raw_snippet[: b_cfg.max_snippet_chars].rstrip() + "..."
            if len(raw_snippet) > b_cfg.max_snippet_chars
            else raw_snippet
        )
        candidate_lines = [*accepted_lines, f"[{next_id}] {title_part}{raw_snippet}"]
        context_block = "Context:\n" + "\n".join(candidate_lines) + f"\n\nQuestion: {clean_q}"
        candidate_prompt = format_prompt_prefix(rag_instruction, context_block)
        cand_toks = _prompt_tok_len(candidate_prompt, tokenizer)

        if cand_toks <= max_prompt_tokens:
            accepted_lines = candidate_lines
            sources.append(
                {
                    "id": next_id,
                    "title": chk.title or chk.url,
                    "url": chk.url,
                    "snippet": snippet,
                    "score": round(float(passage.score), 4),
                }
            )
            best_prompt = candidate_prompt
            best_toks = cand_toks

    if not sources:
        return BuiltContext(
            prompt=plain_prompt,
            sources=(),
            prompt_tokens=plain_toks,
            used_rag=False,
        )

    return BuiltContext(
        prompt=best_prompt,
        sources=tuple(sources),
        prompt_tokens=best_toks,
        used_rag=True,
    )
