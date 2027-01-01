"""Unit tests for Phase 9 Day 44 experimental INT8 weight-only quantization."""

from __future__ import annotations

import torch

from pixir.inference.quantize import model_storage_bytes, quantize_linear_layers_int8
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel


def test_int8_weight_only_quantization_shrinks_model_and_preserves_sanity() -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig(
        vocab_size=8192,
        d_model=192,
        n_layers=6,
        n_heads=6,
        d_ff=744,
        max_seq_len=512,
        dropout=0.0,
    )
    fp32_model = PIXIRModel.from_config(cfg).eval()
    int8_model = quantize_linear_layers_int8(fp32_model)

    fp32_bytes = model_storage_bytes(fp32_model)
    int8_bytes = model_storage_bytes(int8_model)
    assert int8_bytes < fp32_bytes
    assert int8_model.tok_emb.weight is int8_model.lm_head.weight

    x = torch.randint(0, 8192, (1, 16), dtype=torch.long)
    with torch.no_grad():
        ref_logits, _ = fp32_model(x)
        q_logits, _ = int8_model(x)

    assert q_logits.shape == ref_logits.shape
    assert torch.isfinite(q_logits).all()
    max_diff = float((q_logits - ref_logits).abs().max().item())
    assert max_diff < 5e-2
    cos_sim = float(torch.nn.functional.cosine_similarity(ref_logits.flatten(), q_logits.flatten(), dim=0).item())
    assert cos_sim > 0.999
    # On random-init logits clustered near 0, 15/16 (93.75%) argmax match is realistic;
    # near-tied positions can flip under symmetric INT8 rounding.
    match_rate = float((torch.argmax(q_logits, dim=-1) == torch.argmax(ref_logits, dim=-1)).float().mean().item())
    assert match_rate >= 0.85
