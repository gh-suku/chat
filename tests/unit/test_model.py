"""Unit tests for the full PIXIRModel (src/pixir/model/transformer.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import count_params  # noqa: E402
from pixir.model.config import PIXIRConfig  # noqa: E402
from pixir.model.transformer import PIXIRModel  # noqa: E402

BASELINE_CONFIG = REPO_ROOT / "configs" / "model_4180k.yaml"


def test_model_tied_weights_and_exact_locked_param_count() -> None:
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel(cfg)

    # Exact storage identity (no copy!)
    assert model.tok_emb.weight is model.lm_head.weight
    assert model.lm_head.bias is None

    audit = count_params.count_module_params(model)
    assert audit["total_trainable"] == 4_186_992
    assert audit["total_trainable"] == cfg.expected_param_breakdown()["total_trainable"]
    assert audit["total_non_trainable"] == 0
    assert audit["tied_duplicates_skipped"] == 1

    # Untied variant adds exactly vocab_size * d_model params
    untied_cfg = PIXIRConfig(d_ff=736, tie_embeddings=False)
    untied = PIXIRModel(untied_cfg)
    assert untied.tok_emb.weight is not untied.lm_head.weight
    assert count_params.count_module_params(untied)["total_trainable"] == 5_741_376


def test_model_weight_init_stats_and_residual_scaling() -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel(cfg)

    # LayerNorm initialized to gamma=1, beta=0
    assert torch.equal(model.ln_f.weight, torch.ones_like(model.ln_f.weight))
    assert torch.equal(model.ln_f.bias, torch.zeros_like(model.ln_f.bias))
    assert torch.equal(model.blocks[0].attn.w_q.bias, torch.zeros_like(model.blocks[0].attn.w_q.bias))

    # Residual projection std ≈ 0.02 / sqrt(2 * 6) ≈ 0.00577 vs standard std ≈ 0.02
    expected_resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
    wq_std = float(model.blocks[0].attn.w_q.weight.std().item())
    wo_std = float(model.blocks[0].attn.w_o.weight.std().item())
    fc2_std = float(model.blocks[0].ffn.fc2.weight.std().item())
    assert 0.017 < wq_std < 0.023
    assert expected_resid_std * 0.7 < wo_std < expected_resid_std * 1.3
    assert expected_resid_std * 0.7 < fc2_std < expected_resid_std * 1.3


def test_model_forward_logits_shape_loss_and_ignore_index() -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel(cfg).eval()

    x = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 16), dtype=torch.long)

    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, 8192)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    assert loss is not None and torch.isfinite(loss)

    ref_loss = F.cross_entropy(logits.view(-1, cfg.vocab_size), y.view(-1))
    assert torch.allclose(loss, ref_loss, atol=1e-6)

    # At initialization, uniform-ish logits over 8,192 vocab give loss near ln(8192) ≈ 9.01
    assert 8.0 < float(loss.item()) < 10.5

    # ignore_index = -100 masks prompt positions cleanly
    y_masked = y.clone()
    y_masked[:, :8] = -100
    _, masked_loss = model(x, targets=y_masked, ignore_index=-100)
    ref_masked = F.cross_entropy(
        logits[:, 8:, :].reshape(-1, cfg.vocab_size),
        y[:, 8:].reshape(-1),
    )
    assert masked_loss is not None
    assert torch.allclose(masked_loss, ref_masked, atol=1e-6)

    # Loss is None when targets omitted
    logits_only, no_loss = model(x)
    assert no_loss is None
    assert torch.equal(logits_only, logits)


def test_model_strict_causal_no_future_leak_end_to_end() -> None:
    torch.manual_seed(42)
    model = PIXIRModel(PIXIRConfig.from_yaml(BASELINE_CONFIG)).eval()
    ids = torch.randint(0, 8192, (1, 16), dtype=torch.long)
    ids_mod = ids.clone()
    ids_mod[:, 9:] = (ids_mod[:, 9:] + 1234) % 8192

    base_logits, _ = model(ids)
    mod_logits, _ = model(ids_mod)
    assert (base_logits[:, :9, :] - mod_logits[:, :9, :]).abs().max().item() == 0.0
    assert (base_logits[:, 9:, :] - mod_logits[:, 9:, :]).abs().max().item() > 1e-3


def test_model_gradients_flow_to_every_trainable_param() -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (2, 12), dtype=torch.long)

    _, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()

    for name, param in model.named_parameters(remove_duplicate=False):
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
            assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"


def test_model_overfit_single_batch_drops_loss_below_0_2() -> None:
    torch.manual_seed(42)
    # Use a compact model so CI/unit test stays very fast while exercising full PIXIRModel math.
    tiny_cfg = PIXIRConfig(
        name="pixir-tiny-test",
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        max_seq_len=32,
        dropout=0.0,
    )
    model = PIXIRModel(tiny_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)
    seq = torch.randint(0, tiny_cfg.vocab_size, (2, 17), dtype=torch.long)
    x, y = seq[:, :-1], seq[:, 1:]

    losses: list[float] = []
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None and torch.isfinite(loss)
        losses.append(float(loss.item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    assert losses[0] > 4.0
    assert losses[-1] < 0.2, f"Expected loss < 0.2, got {losses[-1]:.4f} (start={losses[0]:.4f})"


def test_model_validation_guards_and_kv_hook() -> None:
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    model = PIXIRModel(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, 10), dtype=torch.long)

    with pytest.raises(ValueError, match="must match token_ids"):
        model(x, targets=x[:, :5])
    with pytest.raises(ValueError, match="torch.long"):
        model(x, targets=x.to(torch.int32))
    with pytest.raises(ValueError, match="past_kvs must have length"):
        model(x, past_kvs=[])

    full_logits, _, _ = model(x, use_cache=True)
    l1, _, kvs = model(x[:, :6], use_cache=True)
    l2, _, _ = model(x[:, 6:], past_kvs=kvs, use_cache=True)
    assert torch.allclose(torch.cat((l1, l2), dim=1), full_logits, atol=1e-5)
