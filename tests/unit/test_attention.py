"""Unit tests for manual CausalSelfAttention (src/pixir/model/attention.py)."""

from __future__ import annotations

import math

import pytest
import torch

from pixir.model.attention import CausalSelfAttention
from pixir.model.config import PIXIRConfig


def test_attention_param_count_and_no_persistent_buffers() -> None:
    cfg_bias = PIXIRConfig()
    attn_bias = CausalSelfAttention(cfg_bias)
    assert sum(p.numel() for p in attn_bias.parameters()) == 148_224
    assert all(k.startswith("w_") for k in attn_bias.state_dict().keys())
    assert attn_bias.scale == pytest.approx(1.0 / math.sqrt(32))

    cfg_no_bias = PIXIRConfig(use_bias=False)
    attn_no_bias = CausalSelfAttention(cfg_no_bias)
    assert sum(p.numel() for p in attn_no_bias.parameters()) == 147_456


@pytest.mark.parametrize(("batch", "seq_len"), [(1, 1), (2, 17), (1, 512)])
def test_attention_output_shape_dtype_and_finite(batch: int, seq_len: int) -> None:
    torch.manual_seed(42)
    attn = CausalSelfAttention(PIXIRConfig()).eval()
    x = torch.randn(batch, seq_len, 192, dtype=torch.float32)
    out = attn(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (batch, seq_len, 192)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_attention_strict_causal_no_future_leak() -> None:
    torch.manual_seed(42)
    attn = CausalSelfAttention(PIXIRConfig(dropout=0.0)).eval()
    x = torch.randn(2, 16, 192, dtype=torch.float32)
    base_out = attn(x)
    assert isinstance(base_out, torch.Tensor)

    for cutoff in (0, 3, 7, 14):
        x_future_perturbed = x.clone()
        x_future_perturbed[:, cutoff + 1 :, :] = torch.randn_like(
            x_future_perturbed[:, cutoff + 1 :, :]
        ) * 100.0
        mod_out = attn(x_future_perturbed)
        assert isinstance(mod_out, torch.Tensor)
        max_diff = (base_out[:, : cutoff + 1, :] - mod_out[:, : cutoff + 1, :]).abs().max().item()
        assert max_diff == 0.0, f"Future leak detected at cutoff={cutoff}: max_diff={max_diff}"
        # Sanity: later tokens actually changed!
        later_diff = (base_out[:, cutoff + 1 :, :] - mod_out[:, cutoff + 1 :, :]).abs().max().item()
        assert later_diff > 1e-3


def test_attention_weights_sum_to_one_and_future_weights_are_zero() -> None:
    torch.manual_seed(42)
    attn = CausalSelfAttention(PIXIRConfig(dropout=0.0)).eval()
    x = torch.randn(2, 12, 192, dtype=torch.float32)
    out, weights = attn(x, return_attn_weights=True)
    assert out.shape == (2, 12, 192)
    assert weights.shape == (2, 6, 12, 12)
    assert torch.isfinite(weights).all()
    assert (weights >= 0.0).all()

    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-6)

    # Strictly upper-triangular (j > i) weights must be exact 0.0.
    upper_mask = torch.triu(torch.ones(12, 12, dtype=torch.bool), diagonal=1)
    assert (weights[:, :, upper_mask] == 0.0).all()


def test_attention_value_vectors_are_not_rotated_by_rope() -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig(d_model=16, n_heads=2, d_ff=32, max_seq_len=32, use_bias=False)
    attn = CausalSelfAttention(cfg).eval()
    with torch.no_grad():
        attn.w_q.weight.zero_()
        attn.w_k.weight.zero_()
        attn.w_v.weight.copy_(torch.eye(16))
        attn.w_o.weight.copy_(torch.eye(16))

    x = torch.randn(1, 5, 16)
    out, weights = attn(x, return_attn_weights=True)
    # With Q=K=0, causal softmax yields exact uniform average over 0..t.
    for t in range(5):
        expected = x[0, : t + 1, :].mean(dim=0)
        assert torch.allclose(out[0, t, :], expected, atol=1e-6)
        assert torch.allclose(
            weights[0, :, t, : t + 1],
            torch.full((2, t + 1), 1.0 / (t + 1)),
            atol=1e-6,
        )


def test_attention_past_kv_hook_matches_full_forward() -> None:
    torch.manual_seed(42)
    attn = CausalSelfAttention(PIXIRConfig(dropout=0.0)).eval()
    x = torch.randn(2, 16, 192, dtype=torch.float32)

    full_out, full_kv = attn(x, use_cache=True)

    # Prefill first 8 tokens, then decode next 8 (chunk + single token).
    out_pre, kv = attn(x[:, :8, :], use_cache=True)
    out_mid, kv = attn(x[:, 8:15, :], past_kv=kv, use_cache=True)
    out_last, kv_final, w_last = attn(
        x[:, 15:16, :],
        past_kv=kv,
        use_cache=True,
        return_attn_weights=True,
    )
    reconstructed = torch.cat((out_pre, out_mid, out_last), dim=1)
    assert torch.allclose(reconstructed, full_out, atol=1e-5)
    assert torch.allclose(kv_final[0], full_kv[0], atol=1e-5)
    assert torch.allclose(kv_final[1], full_kv[1], atol=1e-5)
    assert w_last.shape == (2, 6, 1, 16)
    assert torch.allclose(w_last.sum(dim=-1), torch.ones(2, 6, 1), atol=1e-6)


def test_attention_gradients_flow_to_all_projections() -> None:
    torch.manual_seed(42)
    attn = CausalSelfAttention(PIXIRConfig(dropout=0.0))
    x = torch.randn(2, 8, 192, requires_grad=True)
    out = attn(x)
    out.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, param in attn.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_attention_validation_and_overflow_guards() -> None:
    attn = CausalSelfAttention(PIXIRConfig()).eval()
    with pytest.raises(ValueError, match="shape"):
        attn(torch.randn(8, 192))
    with pytest.raises(ValueError, match="d_model=192"):
        attn(torch.randn(1, 8, 64))
    with pytest.raises(ValueError, match="T must be >= 1"):
        attn(torch.empty(1, 0, 192))
    with pytest.raises(ValueError, match="overflow"):
        attn(torch.randn(1, 513, 192))

    # Overflow via past_kv
    _, kv = attn(torch.randn(1, 510, 192), use_cache=True)
    with pytest.raises(ValueError, match="overflow"):
        attn(torch.randn(1, 3, 192), past_kv=kv)
    with pytest.raises(ValueError, match="2-tuple"):
        attn(torch.randn(1, 2, 192), past_kv=(kv[0],))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected shape"):
        attn(torch.randn(2, 2, 192), past_kv=kv)
