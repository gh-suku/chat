"""Baseline (non-cached) autoregressive generator with UTF-8-safe token streaming."""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from pixir.inference.kv_cache import KVCache
from pixir.inference.sampling import SamplingConfig, sample_next_token
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer

StopReason = Literal["eos", "max_new_tokens", "context_limit"]
OverflowPolicy = Literal["stop", "sliding_window"]
_REPLACEMENT_CHAR = "\ufffd"
_MAX_UTF8_HOLD_TOKENS = 4


@dataclass(frozen=True)
class GenerationResult:
    """Structured output returned by ``generate()``."""

    text: str
    token_ids: tuple[int, ...]
    prompt_token_count: int
    generated_token_count: int
    stopped_reason: StopReason
    elapsed_ms: float


class UTF8StreamDecoder:
    """Incremental Byte-level BPE decoder preventing garbled partial UTF-8 chunks.

    Byte-level BPE can split a multi-byte UTF-8 character (e.g. ``😀`` or ``é``)
    across 2–4 tokens. Decoding each token independently emits ``\\ufffd`` (````).
    This buffer decodes the accumulated token list and holds back any incomplete
    trailing ``\\ufffd`` until the remaining bytes arrive (or ``flush()`` is called).
    """

    def __init__(self, tokenizer: PIXIRTokenizer) -> None:
        self._tokenizer = tokenizer
        self._token_ids: list[int] = []
        self._emitted_len: int = 0
        self._hold_steps: int = 0

    def push(self, token_id: int) -> str:
        """Append one generated token ID and return the newly completed UTF-8 chunk."""
        self._token_ids.append(int(token_id))
        decoded = self._tokenizer.decode(self._token_ids, skip_special_tokens=True)
        pending = decoded[self._emitted_len :]
        if not pending:
            return ""

        rep_idx = pending.find(_REPLACEMENT_CHAR)
        if rep_idx == -1:
            self._emitted_len = len(decoded)
            self._hold_steps = 0
            return pending

        # Emit any clean prefix before the incomplete UTF-8 byte sequence.
        if rep_idx > 0:
            clean = pending[:rep_idx]
            self._emitted_len += rep_idx
            self._hold_steps = 1
            return clean

        self._hold_steps += 1
        # Guard against infinite stall if genuinely invalid lone bytes occur mid-stream.
        if self._hold_steps >= _MAX_UTF8_HOLD_TOKENS:
            self._emitted_len = len(decoded)
            self._hold_steps = 0
            return pending
        return ""

    def flush(self) -> str:
        """Flush any remaining buffered characters at end-of-stream."""
        if not self._token_ids:
            return ""
        decoded = self._tokenizer.decode(self._token_ids, skip_special_tokens=True)
        remaining = decoded[self._emitted_len :]
        self._emitted_len = len(decoded)
        self._hold_steps = 0
        return remaining


def resolve_prompt_ids(
    prompt: str | Sequence[int],
    tokenizer: PIXIRTokenizer,
    *,
    max_seq_len: int,
    add_bos: bool = True,
) -> list[int]:
    """Encode a string (or validate token IDs) and cap strictly to ``max_seq_len``."""
    if isinstance(max_seq_len, bool) or max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len!r}.")

    if isinstance(prompt, str):
        ids = tokenizer.encode(prompt, add_bos=add_bos, truncate=False) if prompt else (
            [tokenizer.bos_token_id] if add_bos else []
        )
    elif isinstance(prompt, Sequence) and not isinstance(prompt, (bytes, bytearray)):
        ids = []
        v_size = tokenizer.vocab_size
        for raw_id in prompt:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError(f"Prompt token ID must be an int, got {type(raw_id).__name__}.")
            if not (0 <= raw_id < v_size):
                raise ValueError(f"Prompt token ID {raw_id} out of range [0, {v_size - 1}].")
            ids.append(raw_id)
    else:
        raise TypeError(f"prompt must be str or sequence of int, got {type(prompt).__name__}.")

    if not ids:
        ids = [tokenizer.bos_token_id]
    if len(ids) > max_seq_len:
        # Preserve most recent tail tokens (keeps <EOS>/Assistant: boundary at end).
        ids = ids[-max_seq_len:]
    return ids


def _make_generator(seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return gen


def stream_generate_tokens(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str | Sequence[int],
    cfg: SamplingConfig | None = None,
    *,
    device: str | torch.device = "cpu",
    add_bos: bool = True,
    stop_on_eos: bool = True,
) -> Iterator[int]:
    """Non-cached autoregressive baseline yielding raw generated token IDs."""
    s_cfg = cfg if cfg is not None else SamplingConfig()
    if s_cfg.max_new_tokens == 0:
        return

    dev = torch.device(device)
    max_ctx = model.config.max_seq_len
    seq = resolve_prompt_ids(prompt, tokenizer, max_seq_len=max_ctx, add_bos=add_bos)
    generated: list[int] = []
    generator = _make_generator(s_cfg.seed)
    was_training = model.training

    try:
        model.eval()
        with torch.no_grad():
            for _ in range(s_cfg.max_new_tokens):
                ctx = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=dev)
                logits, _ = model(ctx)
                next_logits = logits[0, -1, :]
                seen = seq if s_cfg.penalize_prompt else generated
                next_id = sample_next_token(
                    next_logits,
                    s_cfg,
                    seen_token_ids=seen,
                    generator=generator,
                )
                if stop_on_eos and next_id == tokenizer.eos_token_id:
                    break
                seq.append(next_id)
                generated.append(next_id)
                yield next_id
    finally:
        model.train(was_training)


def stream_generate(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str | Sequence[int],
    cfg: SamplingConfig | None = None,
    *,
    device: str | torch.device = "cpu",
    add_bos: bool = True,
    stop_on_eos: bool = True,
) -> Iterator[str]:
    """Yield UTF-8-safe decoded text chunks from non-cached baseline generation."""
    decoder = UTF8StreamDecoder(tokenizer)
    for token_id in stream_generate_tokens(
        model,
        tokenizer,
        prompt,
        cfg,
        device=device,
        add_bos=add_bos,
        stop_on_eos=stop_on_eos,
    ):
        chunk = decoder.push(token_id)
        if chunk:
            yield chunk
    tail = decoder.flush()
    if tail:
        yield tail


def generate(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str | Sequence[int],
    cfg: SamplingConfig | None = None,
    *,
    device: str | torch.device = "cpu",
    add_bos: bool = True,
    stop_on_eos: bool = True,
) -> GenerationResult:
    """Run non-cached baseline autoregressive generation and return structured metadata."""
    s_cfg = cfg if cfg is not None else SamplingConfig()
    max_ctx = model.config.max_seq_len
    prompt_ids = resolve_prompt_ids(prompt, tokenizer, max_seq_len=max_ctx, add_bos=add_bos)

    t0 = time.perf_counter()
    generated_ids: list[int] = []
    stopped_reason: StopReason = "max_new_tokens"

    if s_cfg.max_new_tokens > 0:
        dev = torch.device(device)
        seq = list(prompt_ids)
        generator = _make_generator(s_cfg.seed)
        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                for _ in range(s_cfg.max_new_tokens):
                    ctx = torch.tensor([seq[-max_ctx:]], dtype=torch.long, device=dev)
                    logits, _ = model(ctx)
                    seen = seq if s_cfg.penalize_prompt else generated_ids
                    next_id = sample_next_token(
                        logits[0, -1, :],
                        s_cfg,
                        seen_token_ids=seen,
                        generator=generator,
                    )
                    if stop_on_eos and next_id == tokenizer.eos_token_id:
                        stopped_reason = "eos"
                        break
                    seq.append(next_id)
                    generated_ids.append(next_id)
        finally:
            model.train(was_training)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(generated_ids, skip_special_tokens=True) if generated_ids else ""
    return GenerationResult(
        text=text,
        token_ids=tuple(generated_ids),
        prompt_token_count=len(prompt_ids),
        generated_token_count=len(generated_ids),
        stopped_reason=stopped_reason,
        elapsed_ms=elapsed_ms,
    )


def _validate_overflow_policy(
    overflow_policy: OverflowPolicy,
    max_seq_len: int,
    sliding_window_keep: int | None,
) -> int:
    if overflow_policy not in {"stop", "sliding_window"}:
        raise ValueError(
            f"overflow_policy must be 'stop' or 'sliding_window', got {overflow_policy!r}."
        )
    if overflow_policy == "stop":
        return max_seq_len
    keep = max(1, max_seq_len // 2) if sliding_window_keep is None else sliding_window_keep
    if isinstance(keep, bool) or not isinstance(keep, int) or not (1 <= keep < max_seq_len):
        raise ValueError(
            f"sliding_window_keep must be in [1, {max_seq_len - 1}], got {keep!r}."
        )
    return keep


def stream_generate_cached_tokens(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str | Sequence[int],
    cfg: SamplingConfig | None = None,
    *,
    kv_cache: KVCache | None = None,
    device: str | torch.device = "cpu",
    cache_dtype: torch.dtype | None = None,
    add_bos: bool = True,
    stop_on_eos: bool = True,
    overflow_policy: OverflowPolicy = "stop",
    sliding_window_keep: int | None = None,
) -> Iterator[int]:
    """KV-cached autoregressive generator (prefill once, then ``T=1`` decode steps).

    Context-window overflow handling (KV caching never extends ``max_seq_len``):
        - ``"stop"`` (default): stops cleanly when ``cache.remaining == 0``.
        - ``"sliding_window"``: keeps the most recent ``sliding_window_keep`` token IDs
          (default ``max_seq_len // 2``), resets cache, and re-prefills them so RoPE
          positions stay exact in ``[0, max_seq_len - 1]``.
    """
    s_cfg = cfg if cfg is not None else SamplingConfig()
    if s_cfg.max_new_tokens == 0:
        return

    dev = torch.device(device)
    max_ctx = model.config.max_seq_len
    keep_len = _validate_overflow_policy(overflow_policy, max_ctx, sliding_window_keep)
    prompt_ids = resolve_prompt_ids(prompt, tokenizer, max_seq_len=max_ctx, add_bos=add_bos)
    generated: list[int] = []
    seen_all = list(prompt_ids)
    generator = _make_generator(s_cfg.seed)

    model_dtype = next(model.parameters()).dtype
    if kv_cache is None:
        cache = KVCache.from_config(
            model.config,
            batch_size=1,
            dtype=cache_dtype if cache_dtype is not None else model_dtype,
            device=dev,
        )
    else:
        cache = kv_cache
        if cache.batch_size != 1:
            raise ValueError(f"Single-prompt generation requires batch_size=1 cache, got {cache.batch_size}.")
        cache.reset()

    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            # Prefill entire prompt in one forward pass.
            x_prefill = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
            logits, _ = model(x_prefill, kv_cache=cache)
            next_logits = logits[0, -1, :]

            for step in range(s_cfg.max_new_tokens):
                seen = seen_all if s_cfg.penalize_prompt else generated
                next_id = sample_next_token(
                    next_logits,
                    s_cfg,
                    seen_token_ids=seen,
                    generator=generator,
                )
                if stop_on_eos and next_id == tokenizer.eos_token_id:
                    break
                generated.append(next_id)
                seen_all.append(next_id)
                yield next_id

                if step + 1 >= s_cfg.max_new_tokens:
                    break
                if cache.remaining == 0:
                    if overflow_policy == "stop":
                        break
                    # Reset & re-prefill trailing window tokens to preserve valid RoPE angles.
                    tail_ids = seen_all[-keep_len:]
                    cache.reset()
                    x_window = torch.tensor([tail_ids], dtype=torch.long, device=dev)
                    logits, _ = model(x_window, kv_cache=cache)
                    next_logits = logits[0, -1, :]
                else:
                    x_step = torch.tensor([[next_id]], dtype=torch.long, device=dev)
                    logits, _ = model(x_step, kv_cache=cache)
                    next_logits = logits[0, -1, :]
    finally:
        model.train(was_training)


def stream_generate_cached(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str | Sequence[int],
    cfg: SamplingConfig | None = None,
    *,
    kv_cache: KVCache | None = None,
    device: str | torch.device = "cpu",
    cache_dtype: torch.dtype | None = None,
    add_bos: bool = True,
    stop_on_eos: bool = True,
    overflow_policy: OverflowPolicy = "stop",
    sliding_window_keep: int | None = None,
) -> Iterator[str]:
    """Yield UTF-8-safe decoded text chunks using the pre-allocated KV cache."""
    decoder = UTF8StreamDecoder(tokenizer)
    for token_id in stream_generate_cached_tokens(
        model,
        tokenizer,
        prompt,
        cfg,
        kv_cache=kv_cache,
        device=device,
        cache_dtype=cache_dtype,
        add_bos=add_bos,
        stop_on_eos=stop_on_eos,
        overflow_policy=overflow_policy,
        sliding_window_keep=sliding_window_keep,
    ):
        chunk = decoder.push(token_id)
        if chunk:
            yield chunk
    tail = decoder.flush()
    if tail:
        yield tail


def generate_cached(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str | Sequence[int],
    cfg: SamplingConfig | None = None,
    *,
    kv_cache: KVCache | None = None,
    device: str | torch.device = "cpu",
    cache_dtype: torch.dtype | None = None,
    add_bos: bool = True,
    stop_on_eos: bool = True,
    overflow_policy: OverflowPolicy = "stop",
    sliding_window_keep: int | None = None,
) -> GenerationResult:
    """Run KV-cached autoregressive generation and return structured metadata."""
    s_cfg = cfg if cfg is not None else SamplingConfig()
    max_ctx = model.config.max_seq_len
    keep_len = _validate_overflow_policy(overflow_policy, max_ctx, sliding_window_keep)
    prompt_ids = resolve_prompt_ids(prompt, tokenizer, max_seq_len=max_ctx, add_bos=add_bos)

    t0 = time.perf_counter()
    generated_ids: list[int] = []
    stopped_reason: StopReason = "max_new_tokens"

    if s_cfg.max_new_tokens > 0:
        dev = torch.device(device)
        seen_all = list(prompt_ids)
        generator = _make_generator(s_cfg.seed)
        model_dtype = next(model.parameters()).dtype
        if kv_cache is None:
            cache = KVCache.from_config(
                model.config,
                batch_size=1,
                dtype=cache_dtype if cache_dtype is not None else model_dtype,
                device=dev,
            )
        else:
            cache = kv_cache
            if cache.batch_size != 1:
                raise ValueError(
                    f"Single-prompt generation requires batch_size=1 cache, got {cache.batch_size}."
                )
            cache.reset()

        was_training = model.training
        try:
            model.eval()
            with torch.no_grad():
                x_prefill = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
                logits, _ = model(x_prefill, kv_cache=cache)
                next_logits = logits[0, -1, :]

                for step in range(s_cfg.max_new_tokens):
                    seen = seen_all if s_cfg.penalize_prompt else generated_ids
                    next_id = sample_next_token(
                        next_logits,
                        s_cfg,
                        seen_token_ids=seen,
                        generator=generator,
                    )
                    if stop_on_eos and next_id == tokenizer.eos_token_id:
                        stopped_reason = "eos"
                        break
                    generated_ids.append(next_id)
                    seen_all.append(next_id)

                    if step + 1 >= s_cfg.max_new_tokens:
                        break
                    if cache.remaining == 0:
                        if overflow_policy == "stop":
                            stopped_reason = "context_limit"
                            break
                        tail_ids = seen_all[-keep_len:]
                        cache.reset()
                        x_window = torch.tensor([tail_ids], dtype=torch.long, device=dev)
                        logits, _ = model(x_window, kv_cache=cache)
                        next_logits = logits[0, -1, :]
                    else:
                        x_step = torch.tensor([[next_id]], dtype=torch.long, device=dev)
                        logits, _ = model(x_step, kv_cache=cache)
                        next_logits = logits[0, -1, :]
        finally:
            model.train(was_training)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = tokenizer.decode(generated_ids, skip_special_tokens=True) if generated_ids else ""
    return GenerationResult(
        text=text,
        token_ids=tuple(generated_ids),
        prompt_token_count=len(prompt_ids),
        generated_token_count=len(generated_ids),
        stopped_reason=stopped_reason,
        elapsed_ms=elapsed_ms,
    )
