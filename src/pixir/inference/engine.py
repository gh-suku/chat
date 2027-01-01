"""High-level thread-safe inference engine wrapping PIXIRModel, tokenizer, and KVCache."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import torch

from pixir.inference.generator import (
    GenerationResult,
    OverflowPolicy,
    UTF8StreamDecoder,
    resolve_prompt_ids,
    stream_generate_cached_tokens,
)
from pixir.inference.kv_cache import KVCache
from pixir.inference.sampling import SamplingConfig, sample_next_token
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.chat_format import format_prompt_prefix


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class PIXIREngine:
    """Thread-safe single-model inference engine with reusable pre-allocated KV cache.

    Serializes requests with an internal lock and resets KV-cache cursors before
    every request so concurrent callers never observe another user's cached state.
    """

    def __init__(
        self,
        model: PIXIRModel,
        tokenizer: PIXIRTokenizer,
        *,
        device: str | torch.device = "cpu",
        cache_dtype: torch.dtype | None = None,
        version_tag: str = "local",
        repo_id: str | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.version_tag = version_tag
        self.repo_id = repo_id
        self.model_dtype = next(self.model.parameters()).dtype
        self.cache_dtype = cache_dtype if cache_dtype is not None else self.model_dtype
        self._kv_cache = KVCache.from_config(
            self.model.config,
            batch_size=1,
            dtype=self.cache_dtype,
            device=self.device,
        )
        self._lock = threading.Lock()
        self.last_stats: dict[str, Any] = {}

    @classmethod
    def from_local(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
        cache_dtype: torch.dtype | None = None,
        version_tag: str = "local",
        repo_id: str | None = None,
    ) -> PIXIREngine:
        """Load model + tokenizer from a local Hugging Face-style directory."""
        dev = _resolve_device(device)
        model = PIXIRModel.load_pretrained_like(model_dir, device=dev, dtype=dtype).eval()
        tokenizer = PIXIRTokenizer.load(model_dir)
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError(
                f"Vocab mismatch in {model_dir}: tokenizer={tokenizer.vocab_size}, "
                f"model={model.config.vocab_size}."
            )
        return cls(
            model,
            tokenizer,
            device=dev,
            cache_dtype=cache_dtype,
            version_tag=version_tag,
            repo_id=repo_id,
        )

    @classmethod
    def from_hf(
        cls,
        repo_id: str = "Sudhanshuu/pixir-4180k",
        *,
        revision: str = "v0.2-instruct",
        local_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        dtype: torch.dtype | None = None,
        cache_dtype: torch.dtype | None = None,
        downloader: Callable[..., str | Path] | None = None,
    ) -> PIXIREngine:
        """Download (or reuse) a public Hugging Face Hub revision and build an engine."""
        if downloader is None:
            from huggingface_hub import snapshot_download

            fetch_fn: Callable[..., str | Path] = snapshot_download
        else:
            fetch_fn = downloader

        dl_kwargs: dict[str, Any] = {"revision": revision}
        if local_dir is not None:
            dl_kwargs["local_dir"] = str(local_dir)
        model_path = fetch_fn(repo_id, **dl_kwargs)
        return cls.from_local(
            model_path,
            device=device,
            dtype=dtype,
            cache_dtype=cache_dtype,
            version_tag=revision,
            repo_id=repo_id,
        )

    @property
    def kv_cache_bytes(self) -> int:
        return self._kv_cache.byte_size()

    def reset(self, *, zero_memory: bool = True) -> None:
        """Reset KV cache cleanly (zeroing underlying buffers by default)."""
        with self._lock:
            self._kv_cache.reset(zero_memory=zero_memory)

    def health_info(self) -> dict[str, Any]:
        """Return safe model readiness metadata suitable for ``GET /health``."""
        return {
            "ready": True,
            "model_name": self.model.config.name,
            "repo_id": self.repo_id,
            "version": self.version_tag,
            "context_length": self.model.config.max_seq_len,
            "vocab_size": self.model.config.vocab_size,
            "total_params": self.model.config.expected_param_breakdown()["total_trainable"],
            "device": self.device.type,
            "dtype": str(self.model_dtype).replace("torch.", ""),
            "kv_cache_bytes": self.kv_cache_bytes,
            "config_hash": self.model.config.config_hash()[:12],
        }

    def _prepare_prompt(self, prompt: str, user_input: str, format_chat: bool) -> str:
        if format_chat:
            return format_prompt_prefix(prompt, user_input)
        return prompt

    def generate(
        self,
        prompt: str,
        cfg: SamplingConfig | None = None,
        *,
        format_chat: bool = False,
        user_input: str = "",
        stop_on_eos: bool = True,
        overflow_policy: OverflowPolicy = "stop",
        sliding_window_keep: int | None = None,
    ) -> GenerationResult:
        """Thread-safely run one isolated KV-cached generation (zero cross-request bleed)."""
        s_cfg = cfg if cfg is not None else SamplingConfig()
        formatted = self._prepare_prompt(prompt, user_input, format_chat)
        max_ctx = self.model.config.max_seq_len
        prompt_ids = resolve_prompt_ids(formatted, self.tokenizer, max_seq_len=max_ctx, add_bos=True)

        with self._lock:
            self._kv_cache.reset(zero_memory=False)
            t0 = time.perf_counter()
            t_prefill = t0
            t_first = t0
            generated_ids: list[int] = []
            stopped_reason = "max_new_tokens"

            if s_cfg.max_new_tokens > 0:
                from pixir.inference.generator import _make_generator, _validate_overflow_policy

                keep_len = _validate_overflow_policy(overflow_policy, max_ctx, sliding_window_keep)
                seen_all = list(prompt_ids)
                generator = _make_generator(s_cfg.seed)
                with torch.no_grad():
                    x_prefill = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
                    logits, _ = self.model(x_prefill, kv_cache=self._kv_cache)
                    t_prefill = time.perf_counter()
                    next_logits = logits[0, -1, :]

                    for step in range(s_cfg.max_new_tokens):
                        seen = seen_all if s_cfg.penalize_prompt else generated_ids
                        next_id = sample_next_token(
                            next_logits,
                            s_cfg,
                            seen_token_ids=seen,
                            generator=generator,
                        )
                        if step == 0:
                            t_first = time.perf_counter()
                        if stop_on_eos and next_id == self.tokenizer.eos_token_id:
                            stopped_reason = "eos"
                            break
                        generated_ids.append(next_id)
                        seen_all.append(next_id)

                        if step + 1 >= s_cfg.max_new_tokens:
                            break
                        if self._kv_cache.remaining == 0:
                            if overflow_policy == "stop":
                                stopped_reason = "context_limit"
                                break
                            tail_ids = seen_all[-keep_len:]
                            self._kv_cache.reset(zero_memory=False)
                            x_win = torch.tensor([tail_ids], dtype=torch.long, device=self.device)
                            logits, _ = self.model(x_win, kv_cache=self._kv_cache)
                            next_logits = logits[0, -1, :]
                        else:
                            x_step = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
                            logits, _ = self.model(x_step, kv_cache=self._kv_cache)
                            next_logits = logits[0, -1, :]

            t_end = time.perf_counter()
            elapsed_ms = (t_end - t0) * 1000.0
            prefill_ms = (t_prefill - t0) * 1000.0
            ttft_ms = (t_first - t0) * 1000.0
            gen_count = len(generated_ids)
            tok_per_s = (gen_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 and gen_count > 0 else 0.0
            self.last_stats = {
                "prompt_tokens": len(prompt_ids),
                "generated_tokens": gen_count,
                "prefill_ms": round(prefill_ms, 2),
                "ttft_ms": round(ttft_ms, 2),
                "elapsed_ms": round(elapsed_ms, 2),
                "tokens_per_sec": round(tok_per_s, 1),
                "kv_cache_bytes": self.kv_cache_bytes,
                "stopped_reason": stopped_reason,
            }
            # Clear cursors after request finishes so no stale state lingers.
            self._kv_cache.reset(zero_memory=False)

        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True) if generated_ids else ""
        return GenerationResult(
            text=text,
            token_ids=tuple(generated_ids),
            prompt_token_count=len(prompt_ids),
            generated_token_count=gen_count,
            stopped_reason=stopped_reason,  # type: ignore[arg-type]
            elapsed_ms=elapsed_ms,
        )

    def stream_generate(
        self,
        prompt: str,
        cfg: SamplingConfig | None = None,
        *,
        format_chat: bool = False,
        user_input: str = "",
        stop_on_eos: bool = True,
        overflow_policy: OverflowPolicy = "stop",
        sliding_window_keep: int | None = None,
    ) -> Iterator[str]:
        """Thread-safely stream UTF-8-safe text chunks while holding the cache lock.

        Releases lock and resets cache cursor cleanly even if the consumer closes
        the iterator early (e.g., user presses Stop).
        """
        s_cfg = cfg if cfg is not None else SamplingConfig()
        formatted = self._prepare_prompt(prompt, user_input, format_chat)
        decoder = UTF8StreamDecoder(self.tokenizer)

        with self._lock:
            t0 = time.perf_counter()
            t_first: float | None = None
            gen_count = 0
            self._kv_cache.reset(zero_memory=False)
            try:
                for token_id in stream_generate_cached_tokens(
                    self.model,
                    self.tokenizer,
                    formatted,
                    s_cfg,
                    kv_cache=self._kv_cache,
                    device=self.device,
                    add_bos=True,
                    stop_on_eos=stop_on_eos,
                    overflow_policy=overflow_policy,
                    sliding_window_keep=sliding_window_keep,
                ):
                    if t_first is None:
                        t_first = time.perf_counter()
                    gen_count += 1
                    chunk = decoder.push(token_id)
                    if chunk:
                        yield chunk
                tail = decoder.flush()
                if tail:
                    yield tail
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else elapsed_ms
                self.last_stats = {
                    "generated_tokens": gen_count,
                    "ttft_ms": round(ttft_ms, 2),
                    "elapsed_ms": round(elapsed_ms, 2),
                    "tokens_per_sec": round((gen_count / (elapsed_ms / 1000.0)) if elapsed_ms > 0 and gen_count > 0 else 0.0, 1),
                    "kv_cache_bytes": self.kv_cache_bytes,
                }
                self._kv_cache.reset(zero_memory=False)
