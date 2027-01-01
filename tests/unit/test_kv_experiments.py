"""Unit tests for Phase 9 Day 43 FP16 & INT8 KV-cache experiments."""

from __future__ import annotations

import torch

from pixir.inference.kv_cache import KVCache
from pixir.inference.kv_quant import Int8KVCache
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel


def test_kv_cache_fp16_and_int8_memory_budgets_and_logit_drift() -> None:
    cfg_full = PIXIRConfig(
        vocab_size=8192, d_model=192, n_layers=6, n_heads=6, d_ff=744, max_seq_len=512
    )
    fp32_c = KVCache.from_config(cfg_full, batch_size=1, dtype=torch.float32)
    fp16_c = KVCache.from_config(cfg_full, batch_size=1, dtype=torch.float16)
    int8_c = Int8KVCache.from_config(cfg_full, batch_size=1)

    assert fp32_c.byte_size() == 4_718_592  # 4.50 MiB
    assert fp16_c.byte_size() == 2_359_296  # 2.25 MiB
    assert int8_c.data_byte_size() == 1_179_648  # 1.125 MiB raw INT8 data
    assert int8_c.byte_size() == 1_327_104  # 1.266 MiB incl. FP32 scales

    # Small model logit drift verification
    torch.manual_seed(42)
    cfg = PIXIRConfig(vocab_size=128, d_model=48, n_layers=3, n_heads=6, d_ff=96, max_seq_len=32, dropout=0.0)
    model = PIXIRModel.from_config(cfg).eval()
    seq = torch.randint(0, 128, (1, 16), dtype=torch.long)

    c32 = KVCache.from_config(cfg, batch_size=1, dtype=torch.float32)
    c16 = KVCache.from_config(cfg, batch_size=1, dtype=torch.float16)
    c8 = Int8KVCache.from_config(cfg, batch_size=1, compute_dtype=torch.float32)

    with torch.no_grad():
        ref_pre, _ = model(seq[:, :10], kv_cache=c32)
        f16_pre, _ = model(seq[:, :10], kv_cache=c16)
        i8_pre, _ = model(seq[:, :10], kv_cache=c8)
        ref_step, _ = model(seq[:, 10:11], kv_cache=c32)
        f16_step, _ = model(seq[:, 10:11], kv_cache=c16)
        i8_step, _ = model(seq[:, 10:11], kv_cache=c8)

    assert f16_pre.shape == i8_pre.shape == ref_pre.shape
    assert float((f16_step - ref_step).abs().max().item()) < 5e-3
    assert float((i8_step - ref_step).abs().max().item()) < 5e-2
    assert torch.isfinite(i8_step).all()
    c8.reset()
    assert c8.seq_len == 0
