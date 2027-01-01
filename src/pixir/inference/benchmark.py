"""Reproducible inference latency & memory benchmark harness (No-Cache vs KV-Cache)."""

from __future__ import annotations

import platform
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Sequence
from typing import Any, Literal

import torch

from pixir.inference.kv_cache import KVCache
from pixir.model.transformer import PIXIRModel

BenchMode = Literal["no_cache", "kv_cache"]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _hardware_label(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine() or "cpu"


def _run_once(
    model: PIXIRModel,
    prompt_ids: torch.Tensor,
    gen_len: int,
    *,
    mode: BenchMode,
    device: torch.device,
    cache: KVCache | None = None,
) -> dict[str, float]:
    max_ctx = model.config.max_seq_len
    use_kv = mode == "kv_cache"
    if use_kv:
        assert cache is not None
        cache.reset()

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    else:
        tracemalloc.start()

    try:
        with torch.no_grad():
            _sync(device)
            t_start = time.perf_counter()

            if use_kv:
                logits, _ = model(prompt_ids, kv_cache=cache)
                _sync(device)
                t_prefill = time.perf_counter()
                next_tok = torch.argmax(logits[0, -1, :], keepdim=True).unsqueeze(0)
                t_first = time.perf_counter()

                for _ in range(max(0, gen_len - 1)):
                    assert cache is not None
                    if cache.remaining == 0:
                        break
                    logits, _ = model(next_tok, kv_cache=cache)
                    next_tok = torch.argmax(logits[0, -1, :], keepdim=True).unsqueeze(0)
                _sync(device)
                t_end = time.perf_counter()
            else:
                seq = prompt_ids
                logits, _ = model(seq[:, -max_ctx:])
                _sync(device)
                t_prefill = time.perf_counter()
                next_tok = torch.argmax(logits[0, -1, :], keepdim=True).unsqueeze(0)
                t_first = time.perf_counter()
                seq = torch.cat((seq, next_tok), dim=1)

                for _ in range(max(0, gen_len - 1)):
                    logits, _ = model(seq[:, -max_ctx:])
                    next_tok = torch.argmax(logits[0, -1, :], keepdim=True).unsqueeze(0)
                    seq = torch.cat((seq, next_tok), dim=1)
                _sync(device)
                t_end = time.perf_counter()

        if is_cuda:
            peak_mem = float(torch.cuda.max_memory_allocated(device))
        else:
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_mem = float(peak_bytes)
    finally:
        if not is_cuda and tracemalloc.is_tracing():
            tracemalloc.stop()

    prefill_ms = (t_prefill - t_start) * 1000.0
    ttft_ms = (t_first - t_start) * 1000.0
    total_ms = (t_end - t_start) * 1000.0
    decode_ms_total = max(0.0, (t_end - t_first) * 1000.0)
    decode_steps = max(0, gen_len - 1)
    decode_ms_per_tok = (decode_ms_total / float(decode_steps)) if decode_steps > 0 else 0.0
    tokens_per_sec = (float(gen_len) / (total_ms / 1000.0)) if total_ms > 0 else 0.0

    return {
        "prefill_ms": prefill_ms,
        "ttft_ms": ttft_ms,
        "decode_ms_total": decode_ms_total,
        "decode_ms_per_tok": decode_ms_per_tok,
        "total_ms": total_ms,
        "tokens_per_sec": tokens_per_sec,
        "peak_mem_bytes": peak_mem,
    }


def benchmark_single_config(
    model: PIXIRModel,
    *,
    prompt_len: int,
    gen_len: int,
    mode: BenchMode,
    device: str | torch.device = "cpu",
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    seed: int = 42,
    attention_backend: str = "manual",
) -> dict[str, Any]:
    """Benchmark one ``(mode, prompt_len, gen_len)`` point excluding ``warmup_runs``."""
    if mode not in {"no_cache", "kv_cache"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'no_cache' or 'kv_cache'.")
    if isinstance(prompt_len, bool) or prompt_len < 1 or prompt_len > model.config.max_seq_len:
        raise ValueError(f"prompt_len must be in [1, {model.config.max_seq_len}], got {prompt_len!r}.")
    if isinstance(gen_len, bool) or gen_len < 1:
        raise ValueError(f"gen_len must be >= 1, got {gen_len!r}.")
    if mode == "kv_cache" and prompt_len + gen_len > model.config.max_seq_len:
        raise ValueError(
            f"KV-cache benchmark point prompt_len={prompt_len} + gen_len={gen_len} "
            f"exceeds max_seq_len={model.config.max_seq_len}."
        )
    if isinstance(warmup_runs, bool) or warmup_runs < 0:
        raise ValueError(f"warmup_runs must be >= 0, got {warmup_runs!r}.")
    if isinstance(repeat_runs, bool) or repeat_runs < 1:
        raise ValueError(f"repeat_runs must be >= 1, got {repeat_runs!r}.")

    dev = torch.device(device)
    model_dtype = next(model.parameters()).dtype
    gen = torch.Generator(device="cpu").manual_seed(seed)
    prompt_ids = torch.randint(0, model.config.vocab_size, (1, prompt_len), generator=gen, dtype=torch.long).to(dev)
    cache = (
        KVCache.from_config(model.config, batch_size=1, dtype=model_dtype, device=dev)
        if mode == "kv_cache"
        else None
    )

    was_training = model.training
    samples: list[dict[str, float]] = []
    try:
        model.eval()
        for _ in range(warmup_runs):
            _run_once(model, prompt_ids, gen_len, mode=mode, device=dev, cache=cache)
        for _ in range(repeat_runs):
            samples.append(_run_once(model, prompt_ids, gen_len, mode=mode, device=dev, cache=cache))
    finally:
        model.train(was_training)

    def _med(key: str) -> float:
        return float(statistics.median(s[key] for s in samples))

    return {
        "mode": mode,
        "attention_backend": attention_backend,
        "precision": str(model_dtype).replace("torch.", ""),
        "device": dev.type,
        "hardware": _hardware_label(dev),
        "prompt_len": prompt_len,
        "gen_len": gen_len,
        "warmup_runs": warmup_runs,
        "repeat_runs": repeat_runs,
        "ttft_ms": _med("ttft_ms"),
        "prefill_ms": _med("prefill_ms"),
        "decode_ms_total": _med("decode_ms_total"),
        "decode_ms_per_tok": _med("decode_ms_per_tok"),
        "total_ms": _med("total_ms"),
        "tokens_per_sec": _med("tokens_per_sec"),
        "kv_cache_bytes": cache.byte_size() if cache is not None else 0,
        "peak_mem_bytes": _med("peak_mem_bytes"),
        "seed": seed,
        "commit_sha": _git_sha(),
    }


def run_benchmark_suite(
    model: PIXIRModel,
    *,
    prompt_lens: Sequence[int] = (16, 64, 128, 256),
    gen_lens: Sequence[int] = (32, 64, 128),
    modes: Sequence[BenchMode] = ("no_cache", "kv_cache"),
    device: str | torch.device = "cpu",
    warmup_runs: int = 1,
    repeat_runs: int = 3,
    seed: int = 42,
    attention_backend: str = "manual",
) -> dict[str, Any]:
    """Run reproducible benchmark grid and return environment metadata + records."""
    dev = torch.device(device)
    rows: list[dict[str, Any]] = []
    for p_len in prompt_lens:
        for g_len in gen_lens:
            if p_len + g_len > model.config.max_seq_len:
                continue
            for mode in modes:
                rows.append(
                    benchmark_single_config(
                        model,
                        prompt_len=int(p_len),
                        gen_len=int(g_len),
                        mode=mode,
                        device=dev,
                        warmup_runs=warmup_runs,
                        repeat_runs=repeat_runs,
                        seed=seed,
                        attention_backend=attention_backend,
                    )
                )

    return {
        "metadata": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": dev.type,
            "hardware": _hardware_label(dev),
            "config_hash": model.config.config_hash(),
            "total_params": model.config.expected_param_breakdown()["total_trainable"],
            "commit_sha": _git_sha(),
            "seed": seed,
        },
        "results": rows,
    }


def format_markdown_table(suite_report: dict[str, Any]) -> str:
    """Format benchmark JSON results as Markdown rows matching ``docs/BENCHMARKS_LOG.md``."""
    lines = [
        "| Mode | Precision | Hardware | Prompt | Gen | TTFT (ms) | Prefill (ms) | Decode (ms/tok) | Tokens/sec | KV Cache | Peak Mem |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in suite_report["results"]:
        kv_str = f"{r['kv_cache_bytes'] / (1024 * 1024):.2f} MiB" if r["kv_cache_bytes"] > 0 else "0 B"
        peak_str = f"{r['peak_mem_bytes'] / (1024 * 1024):.2f} MiB"
        lines.append(
            f"| `{r['mode']}` | `{r['precision']}` | {r['hardware']} | {r['prompt_len']} | {r['gen_len']} | "
            f"{r['ttft_ms']:.2f} | {r['prefill_ms']:.2f} | {r['decode_ms_per_tok']:.2f} | "
            f"{r['tokens_per_sec']:.1f} | {kv_str} | {peak_str} |"
        )
    return "\n".join(lines)
