"""Unit tests for Rotary Positional Embeddings (src/pixir/model/rope.py)."""

from __future__ import annotations

import pytest
import torch

from pixir.model.rope import RotaryEmbedding, apply_rope, build_rope_cache


def test_build_rope_cache_shapes_identity_at_zero_and_zero_trainable() -> None:
    cos, sin = build_rope_cache(max_seq_len=512, d_head=32, base=10000.0)
    assert cos.shape == (512, 16)
    assert sin.shape == (512, 16)
    assert cos.dtype == torch.float32
    assert sin.dtype == torch.float32
    assert cos.requires_grad is False
    assert sin.requires_grad is False

    # Position 0 has angle 0 => cos=1, sin=0
    assert torch.allclose(cos[0], torch.ones(16), atol=1e-7)
    assert torch.allclose(sin[0], torch.zeros(16), atol=1e-7)
    # Unit circle identity cos^2 + sin^2 == 1 everywhere
    assert torch.allclose(cos**2 + sin**2, torch.ones_like(cos), atol=1e-6)

    module = RotaryEmbedding(max_seq_len=512, d_head=32, base=10000.0)
    assert list(module.parameters()) == []
    assert sum(p.numel() for p in module.parameters()) == 0
    assert len(module.state_dict()) == 0  # non-persistent buffers keep checkpoints lean


@pytest.mark.parametrize(
    ("max_seq_len", "d_head", "base"),
    [
        (0, 32, 10000.0),
        (True, 32, 10000.0),
        (16, 31, 10000.0),
        (16, 0, 10000.0),
        (16, 32, 0.0),
        (16, 32, -10.0),
    ],
)
def test_build_rope_cache_rejects_invalid_args(
    max_seq_len: int,
    d_head: int,
    base: float,
) -> None:
    with pytest.raises(ValueError):
        build_rope_cache(max_seq_len, d_head, base)


def test_apply_rope_preserves_shape_dtype_and_l2_norm() -> None:
    torch.manual_seed(42)
    cos, sin = build_rope_cache(512, 32, 10000.0)
    x = torch.randn(2, 6, 128, 32, dtype=torch.float32)

    out = apply_rope(x, cos, sin, position_offset=0)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()

    orig_norms = torch.linalg.norm(x, dim=-1)
    rot_norms = torch.linalg.norm(out, dim=-1)
    assert torch.allclose(rot_norms, orig_norms, atol=1e-6)

    # Position 0 is an exact identity transform
    assert torch.allclose(out[:, :, 0, :], x[:, :, 0, :], atol=1e-7)

    # FP16 / BF16 preserve input dtype cleanly
    x_f16 = x[:, :, :16, :].to(torch.float16)
    out_f16 = apply_rope(x_f16, cos, sin, position_offset=5)
    assert out_f16.dtype == torch.float16
    assert torch.isfinite(out_f16).all()


def test_apply_rope_relative_distance_dot_product_invariance() -> None:
    torch.manual_seed(42)
    cos, sin = build_rope_cache(512, 32, 10000.0)
    q = torch.randn(1, 6, 1, 32, dtype=torch.float64)
    k = torch.randn(1, 6, 1, 32, dtype=torch.float64)
    cos64, sin64 = build_rope_cache(512, 32, 10000.0, dtype=torch.float64)

    m, n, shift = 7, 23, 101
    q_m = apply_rope(q, cos64, sin64, position_offset=m)
    k_n = apply_rope(k, cos64, sin64, position_offset=n)
    dot_base = (q_m * k_n).sum(dim=-1)

    q_ms = apply_rope(q, cos64, sin64, position_offset=m + shift)
    k_ns = apply_rope(k, cos64, sin64, position_offset=n + shift)
    dot_shifted = (q_ms * k_ns).sum(dim=-1)

    assert torch.allclose(dot_base, dot_shifted, atol=1e-12)

    # Also verify FP32 tolerance explicitly
    qf = q.float()
    kf = k.float()
    d1 = (apply_rope(qf, cos, sin, m) * apply_rope(kf, cos, sin, n)).sum(dim=-1)
    d2 = (apply_rope(qf, cos, sin, m + shift) * apply_rope(kf, cos, sin, n + shift)).sum(dim=-1)
    assert torch.allclose(d1, d2, atol=1e-5)


def test_apply_rope_offset_matches_full_prefill_slice() -> None:
    torch.manual_seed(42)
    rope = RotaryEmbedding(max_seq_len=512, d_head=32)
    x = torch.randn(2, 6, 40, 32, dtype=torch.float32)

    full = rope(x, position_offset=0)
    # Single-token decode step equivalence at every past position
    for pos in (0, 1, 15, 39):
        step = rope(x[:, :, pos : pos + 1, :], position_offset=pos)
        assert torch.allclose(step, full[:, :, pos : pos + 1, :], atol=1e-7)

    # Chunked decode equivalence
    chunk = rope(x[:, :, 12:25, :], position_offset=12)
    assert torch.allclose(chunk, full[:, :, 12:25, :], atol=1e-7)


def test_apply_rope_gradients_flow_to_input_only() -> None:
    torch.manual_seed(42)
    rope = RotaryEmbedding(max_seq_len=64, d_head=32)
    x = torch.randn(2, 6, 8, 32, requires_grad=True)
    y = rope(x, position_offset=3)
    y.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum().item() > 0.0
    assert rope.cos.grad is None
    assert rope.sin.grad is None


def test_apply_rope_overflow_and_shape_guards() -> None:
    cos, sin = build_rope_cache(512, 32)

    # Exact max context boundary succeeds
    exact = torch.randn(1, 6, 1, 32)
    assert apply_rope(exact, cos, sin, position_offset=511).shape == (1, 6, 1, 32)

    # Overflow by 1 raises clear ValueError
    with pytest.raises(ValueError, match="overflow"):
        apply_rope(exact, cos, sin, position_offset=512)
    with pytest.raises(ValueError, match="overflow"):
        apply_rope(torch.randn(1, 6, 513, 32), cos, sin, position_offset=0)

    # Bad shape / mismatch / negative offset / zero T
    with pytest.raises(ValueError, match="4D shape"):
        apply_rope(torch.randn(6, 8, 32), cos, sin)
    with pytest.raises(ValueError, match="d_head mismatch"):
        apply_rope(torch.randn(1, 6, 8, 16), cos, sin)
    with pytest.raises(ValueError, match="matching 2D"):
        apply_rope(exact, cos, sin[:100])
    with pytest.raises(ValueError, match="non-negative int"):
        apply_rope(exact, cos, sin, position_offset=-1)
    with pytest.raises(ValueError, match="non-negative int"):
        apply_rope(exact, cos, sin, position_offset=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="T must be >= 1"):
        apply_rope(torch.empty(1, 6, 0, 32), cos, sin)
