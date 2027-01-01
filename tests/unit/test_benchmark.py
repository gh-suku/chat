"""Unit tests for Phase 5 Day 25 context overflow/eviction policies and benchmark harness."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pixir.inference.benchmark import (
    benchmark_single_config,
    format_markdown_table,
    run_benchmark_suite,
)
from pixir.inference.generator import generate_cached, stream_generate_cached_tokens
from pixir.inference.kv_cache import KVCache
from pixir.inference.sampling import SamplingConfig
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)

_REQUIRED_BENCH_KEYS = {
    "mode",
    "attention_backend",
    "precision",
    "device",
    "hardware",
    "prompt_len",
    "gen_len",
    "warmup_runs",
    "repeat_runs",
    "ttft_ms",
    "prefill_ms",
    "decode_ms_total",
    "decode_ms_per_tok",
    "total_ms",
    "tokens_per_sec",
    "kv_cache_bytes",
    "peak_mem_bytes",
    "seed",
    "commit_sha",
}


def _tiny_tok_and_model(tmp_path: Path, max_seq_len: int = 12) -> tuple[PIXIRTokenizer, PIXIRModel]:
    corpus = ["Hello world! Testing overflow eviction and benchmarks."] * 10
    bpe_cfg = BPETrainConfig(vocab_size=280, min_frequency=1, show_progress=False)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    tok = PIXIRTokenizer.load(tok_dir)

    cfg = PIXIRConfig(
        vocab_size=tok.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    torch.manual_seed(42)
    return tok, PIXIRModel.from_config(cfg).eval()


def test_kv_cache_evict_front_shifts_and_bounds() -> None:
    cache = KVCache(n_layers=2, batch_size=1, n_heads=2, max_seq_len=6, d_head=4)
    k = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(1, 2, 6, 4)
    v = k + 100.0
    cache.update(0, k, v)
    cache.update(1, k, v)
    assert cache.seq_len == 6

    new_len = cache.evict_front(2)
    assert new_len == 4
    assert cache.seq_len == 4
    rk, rv = cache.get(0)
    assert torch.equal(rk, k[:, :, 2:6, :])
    assert torch.equal(rv, v[:, :, 2:6, :])

    assert cache.evict_front(4) == 0
    assert cache.seq_len == 0
    with pytest.raises(ValueError, match="drop_count"):
        cache.evict_front(1)


def test_overflow_stop_and_sliding_window_never_exceed_max_seq_len(tmp_path: Path) -> None:
    tok, model = _tiny_tok_and_model(tmp_path, max_seq_len=12)
    prompt = [tok.bos_token_id, 10, 11, 12, 13, 14, 15, 16, 17, 18]  # 10 tokens -> only 2 slots left!
    cfg = SamplingConfig(max_new_tokens=10, temperature=0.0)

    # 1. stop policy halts cleanly at max_seq_len boundary without crashing.
    stop_res = generate_cached(
        model,
        tok,
        prompt,
        cfg,
        stop_on_eos=False,
        overflow_policy="stop",
    )
    assert stop_res.stopped_reason == "context_limit"
    assert stop_res.generated_token_count == 3  # 10 prompt + 2 cached + 1 final logits step before stop

    # 2. sliding_window policy completes ALL 10 requested tokens cleanly via reset+re-prefill!
    cache = KVCache.from_config(model.config, batch_size=1)
    sw_res = generate_cached(
        model,
        tok,
        prompt,
        cfg,
        kv_cache=cache,
        stop_on_eos=False,
        overflow_policy="sliding_window",
        sliding_window_keep=6,
    )
    assert sw_res.stopped_reason == "max_new_tokens"
    assert sw_res.generated_token_count == 10
    assert cache.seq_len <= model.config.max_seq_len

    # Streaming sliding_window matches non-streaming exactly.
    stream_ids = list(
        stream_generate_cached_tokens(
            model,
            tok,
            prompt,
            cfg,
            stop_on_eos=False,
            overflow_policy="sliding_window",
            sliding_window_keep=6,
        )
    )
    assert tuple(stream_ids) == sw_res.token_ids

    with pytest.raises(ValueError, match="overflow_policy"):
        generate_cached(model, tok, prompt, cfg, overflow_policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sliding_window_keep"):
        generate_cached(model, tok, prompt, cfg, overflow_policy="sliding_window", sliding_window_keep=12)


def test_benchmark_schema_warmup_exclusion_and_markdown(tmp_path: Path) -> None:
    _, model = _tiny_tok_and_model(tmp_path, max_seq_len=32)

    # Verify warmup_runs are excluded from repeat_runs measurement cleanly.
    call_count = 0
    orig_forward = model.forward

    def counting_forward(*args: object, **kwargs: object) -> object:
        nonlocal call_count
        call_count += 1
        return orig_forward(*args, **kwargs)  # type: ignore[arg-type]

    model.forward = counting_forward  # type: ignore[method-assign]
    rec = benchmark_single_config(
        model,
        prompt_len=4,
        gen_len=3,
        mode="kv_cache",
        warmup_runs=1,
        repeat_runs=2,
        seed=42,
    )
    # 1 warmup + 2 repeats = 3 runs × 3 forward passes/run (prefill + 2 decode) = 9
    assert call_count == 9
    assert set(rec.keys()) == _REQUIRED_BENCH_KEYS
    assert rec["warmup_runs"] == 1
    assert rec["repeat_runs"] == 2
    assert rec["kv_cache_bytes"] > 0
    assert rec["tokens_per_sec"] > 0.0
    assert rec["ttft_ms"] >= rec["prefill_ms"] >= 0.0

    model.forward = orig_forward  # type: ignore[method-assign]
    suite = run_benchmark_suite(
        model,
        prompt_lens=(4, 8),
        gen_lens=(4,),
        warmup_runs=0,
        repeat_runs=1,
    )
    assert len(suite["results"]) == 4  # 2 prompt_lens × 2 modes
    assert suite["metadata"]["total_params"] == model.config.expected_param_breakdown()["total_trainable"]
    md = format_markdown_table(suite)
    assert "`no_cache`" in md and "`kv_cache`" in md
