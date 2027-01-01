"""Unit tests for Phase 5 Day 23 pre-allocated KVCache."""

from __future__ import annotations

import pytest
import torch

from pixir.inference.kv_cache import KVCache
from pixir.model.config import PIXIRConfig


def test_kv_cache_byte_size_matches_architecture_budget() -> None:
    cfg = PIXIRConfig(
        vocab_size=8192,
        d_model=192,
        n_layers=6,
        n_heads=6,
        d_ff=744,
        max_seq_len=512,
    )
    cache_fp32 = KVCache.from_config(cfg, batch_size=1, dtype=torch.float32)
    cache_fp16 = KVCache.from_config(cfg, batch_size=1, dtype=torch.float16)
    cache_fp16_b8 = KVCache.from_config(cfg, batch_size=8, dtype=torch.float16)

    assert cache_fp32.byte_size() == cache_fp32.expected_byte_size() == 4_718_592  # 4.50 MiB
    assert cache_fp16.byte_size() == cache_fp16.expected_byte_size() == 2_359_296  # 2.25 MiB
    assert cache_fp16_b8.byte_size() == 8 * 2_359_296  # 18.0 MiB


def test_kv_cache_incremental_updates_match_concat_and_reset() -> None:
    torch.manual_seed(42)
    cache = KVCache(n_layers=2, batch_size=2, n_heads=3, max_seq_len=10, d_head=4)
    assert cache.seq_len == 0
    assert cache.remaining == 10

    k1 = torch.randn(2, 3, 4, 4)
    v1 = torch.randn(2, 3, 4, 4)
    k2 = torch.randn(2, 3, 1, 4)
    v2 = torch.randn(2, 3, 1, 4)

    # Layer 0 prefill
    out_k, out_v = cache.update(0, k1, v1)
    assert out_k.shape == (2, 3, 4, 4)
    assert torch.equal(out_k, k1)
    assert torch.equal(out_v, v1)

    # Out-of-sync layer check before layer 1 updates
    with pytest.raises(RuntimeError, match="out of sync"):
        _ = cache.seq_len

    # Layer 1 prefill -> synced!
    cache.update(1, k1, v1)
    assert cache.seq_len == 4
    assert cache.remaining == 6

    # Decode step (T=1) matches full concat
    k_all, v_all = cache.update(0, k2, v2)
    assert k_all.shape == (2, 3, 5, 4)
    assert torch.equal(k_all, torch.cat([k1, k2], dim=2))
    assert torch.equal(v_all, torch.cat([v1, v2], dim=2))
    cache.update(1, k2, v2)
    assert cache.seq_len == 5

    # Read view matches update output
    rk, rv = cache.get(0)
    assert torch.equal(rk, k_all)
    assert torch.equal(rv, v_all)

    # Reset zeros cursor cleanly
    cache.reset(zero_memory=True)
    assert cache.seq_len == 0
    assert cache.remaining == 10
    ek, ev = cache.get(0)
    assert ek.shape == (2, 3, 0, 4) and ev.shape == (2, 3, 0, 4)


def test_kv_cache_overflow_and_validation_errors() -> None:
    cache = KVCache(n_layers=1, batch_size=1, n_heads=2, max_seq_len=4, d_head=4)
    k = torch.randn(1, 2, 3, 4)
    v = torch.randn(1, 2, 3, 4)
    cache.update(0, k, v)

    with pytest.raises(ValueError, match="overflow"):
        cache.update(0, torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
    # Cursor unchanged after rejected overflow!
    assert cache.seq_len == 3

    with pytest.raises(IndexError):
        cache.get(1)
    with pytest.raises(ValueError, match=r"Expected \[1, 2, T, 4\]"):
        cache.update(0, torch.randn(2, 2, 1, 4), torch.randn(2, 2, 1, 4))
    with pytest.raises(ValueError, match="at least 1"):
        cache.update(0, torch.randn(1, 2, 0, 4), torch.randn(1, 2, 0, 4))
    with pytest.raises(ValueError):
        KVCache(n_layers=0, batch_size=1, n_heads=2, max_seq_len=4, d_head=4)
