"""Unit tests for FeedForward (ffn.py) and Pre-LN DecoderBlock (block.py)."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from pixir.model.block import DecoderBlock
from pixir.model.config import PIXIRConfig
from pixir.model.ffn import FeedForward


def test_ffn_and_block_exact_param_counts() -> None:
    cfg_locked = PIXIRConfig(d_ff=744)
    assert sum(p.numel() for p in FeedForward(cfg_locked).parameters()) == 286_632
    assert sum(p.numel() for p in DecoderBlock(cfg_locked).parameters()) == 435_624

    cfg_736 = PIXIRConfig(d_ff=736)
    assert sum(p.numel() for p in FeedForward(cfg_736).parameters()) == 283_552

    cfg_no_ln_bias = PIXIRConfig(d_ff=744, ln_bias=False)
    assert sum(p.numel() for p in DecoderBlock(cfg_no_ln_bias).parameters()) == 435_240


def test_ffn_matches_exact_gelu_formula_and_shape() -> None:
    torch.manual_seed(42)
    ffn = FeedForward(PIXIRConfig(d_ff=744, dropout=0.0)).eval()
    x = torch.randn(2, 10, 192)
    out = ffn(x)
    assert out.shape == (2, 10, 192)
    assert torch.isfinite(out).all()

    z = ffn.fc1(x)
    gelu_ref = 0.5 * z * (1.0 + torch.erf(z / math.sqrt(2.0)))
    expected = ffn.fc2(gelu_ref)
    assert torch.allclose(out, expected, atol=1e-6)

    with pytest.raises(ValueError, match="Expected x of shape"):
        ffn(torch.randn(10, 192))
    with pytest.raises(ValueError, match="Expected x of shape"):
        ffn(torch.randn(2, 10, 64))


def test_pre_layernorm_stats_and_residual_identity() -> None:
    torch.manual_seed(42)
    block = DecoderBlock(PIXIRConfig(d_ff=744, dropout=0.0)).eval()
    # Non-zero mean and large variance input to verify Pre-LN normalization.
    x = torch.randn(2, 12, 192) * 5.0 + 3.0

    normed = block.ln1(x)
    assert torch.allclose(normed.mean(dim=-1), torch.zeros(2, 12), atol=1e-5)
    assert torch.allclose(normed.var(dim=-1, unbiased=False), torch.ones(2, 12), atol=1e-3)

    # Residual identity: zeroing sublayer output projections leaves x untouched.
    with torch.no_grad():
        block.attn.w_o.weight.zero_()
        block.attn.w_o.bias.zero_()
        block.ffn.fc2.weight.zero_()
        block.ffn.fc2.bias.zero_()
    out = block(x)
    assert isinstance(out, torch.Tensor)
    assert torch.equal(out, x)


@pytest.mark.parametrize(("batch", "seq_len"), [(1, 1), (2, 16), (1, 512)])
def test_block_shapes_and_cache_hook_equivalence(batch: int, seq_len: int) -> None:
    torch.manual_seed(42)
    block = DecoderBlock(PIXIRConfig(d_ff=744, dropout=0.0)).eval()
    x = torch.randn(batch, seq_len, 192)
    out = block(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (batch, seq_len, 192)
    assert torch.isfinite(out).all()

    if seq_len >= 4:
        full_out, full_kv = block(x, use_cache=True)
        out_a, kv_a = block(x[:, :2, :], use_cache=True)
        out_b, kv_b = block(x[:, 2:, :], past_kv=kv_a, use_cache=True)
        assert torch.allclose(torch.cat((out_a, out_b), dim=1), full_out, atol=1e-5)
        assert torch.allclose(kv_b[0], full_kv[0], atol=1e-5)
        assert torch.allclose(kv_b[1], full_kv[1], atol=1e-5)

    with pytest.raises(ValueError, match="Expected x of shape"):
        block(torch.randn(1, 4, 64))


def test_block_gradients_reach_all_sublayers_and_6_block_highway() -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig(d_ff=744, dropout=0.0)
    block = DecoderBlock(cfg)
    x = torch.randn(2, 8, 192, requires_grad=True)
    y = block(x)
    y.pow(2).mean().backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in block.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"

    # Verify residual gradient highway across 6 stacked blocks (Hour 3 check).
    blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(6)])
    h0 = torch.randn(2, 16, 192, requires_grad=True)
    h = h0
    norms_fwd: list[float] = []
    for blk in blocks:
        h = blk(h)
        norms_fwd.append(float(h.detach().norm(dim=-1).mean().item()))
    h.pow(2).mean().backward()
    assert h0.grad is not None and torch.isfinite(h0.grad).all()
    grad_norms = [
        float(blk.attn.w_o.weight.grad.norm().item())  # type: ignore[union-attr]
        for blk in blocks
    ]
    assert all(math.isfinite(v) and 1e-6 < v < 1e3 for v in norms_fwd)
    assert all(math.isfinite(g) and 1e-6 < g < 1e3 for g in grad_norms)
