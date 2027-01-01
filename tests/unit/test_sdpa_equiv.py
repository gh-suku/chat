"""Unit tests for Phase 9 Day 42 SDPA vs manual attention equivalence."""

from __future__ import annotations

import pytest
import torch

from pixir.inference.kv_cache import KVCache
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel


def _tiny_model(max_seq_len: int = 32) -> PIXIRModel:
    torch.manual_seed(42)
    cfg = PIXIRConfig(
        vocab_size=128,
        d_model=48,
        n_layers=3,
        n_heads=6,
        d_ff=96,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    return PIXIRModel.from_config(cfg).eval()


@pytest.mark.parametrize("batch_size,seq_len", [(1, 1), (1, 16), (2, 24)])
def test_sdpa_prefill_matches_manual_fp32_and_preserves_causal_mask(
    batch_size: int,
    seq_len: int,
) -> None:
    model = _tiny_model(max_seq_len=32)
    torch.manual_seed(99 + seq_len)
    x = torch.randint(0, 128, (batch_size, seq_len), dtype=torch.long)

    with torch.no_grad():
        model.set_attn_backend("manual")
        ref, _ = model(x)
        model.set_attn_backend("sdpa")
        out, _ = model(x)

    max_diff = float((out - ref).abs().max().item())
    assert max_diff < 1e-5, f"SDPA prefill max_abs_diff={max_diff}"

    # Strict causal future-leak test on SDPA backend!
    if seq_len >= 4:
        x_mod = x.clone()
        x_mod[:, -1] = (x_mod[:, -1] + 7) % 128
        with torch.no_grad():
            out_mod, _ = model(x_mod)
        assert float((out[:, :-1, :] - out_mod[:, :-1, :]).abs().max().item()) == 0.0


def test_sdpa_kv_cache_matches_manual_and_rejects_invalid_options() -> None:
    model = _tiny_model(max_seq_len=32)
    seq = torch.randint(0, 128, (1, 12), dtype=torch.long)

    c_manual = KVCache.from_config(model.config, batch_size=1)
    c_sdpa = KVCache.from_config(model.config, batch_size=1)

    with torch.no_grad():
        model.set_attn_backend("manual")
        ref_pre, _ = model(seq[:, :6], kv_cache=c_manual)
        ref_steps = [model(seq[:, p : p + 1], kv_cache=c_manual)[0] for p in range(6, 12)]

        model.set_attn_backend("sdpa")
        sdpa_pre, _ = model(seq[:, :6], kv_cache=c_sdpa)
        sdpa_steps = [model(seq[:, p : p + 1], kv_cache=c_sdpa)[0] for p in range(6, 12)]

    assert float((sdpa_pre - ref_pre).abs().max().item()) < 1e-5
    for s_out, r_out in zip(sdpa_steps, ref_steps):
        assert float((s_out - r_out).abs().max().item()) < 1e-5

    with pytest.raises(ValueError, match="Unsupported attn_backend"):
        model.set_attn_backend("flash_invalid")
    with pytest.raises(ValueError, match="only supported with attn_backend='manual'"):
        model.blocks[0].attn(torch.randn(1, 4, 48), return_attn_weights=True)
