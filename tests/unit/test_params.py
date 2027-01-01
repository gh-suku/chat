"""Unit tests for PIXIRConfig, TokenEmbedding, and scripts/count_params.py."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import count_params  # noqa: E402
from pixir.model.config import PIXIRConfig  # noqa: E402
from pixir.model.embeddings import TokenEmbedding  # noqa: E402

BASELINE_CONFIG = REPO_ROOT / "configs" / "model_4180k.yaml"


def test_pixir_config_from_yaml_and_roundtrip() -> None:
    cfg = PIXIRConfig.from_yaml(BASELINE_CONFIG)
    assert cfg.name == "pixir-4180k"
    assert cfg.vocab_size == 8192
    assert cfg.d_model == 192
    assert cfg.n_layers == 6
    assert cfg.n_heads == 6
    assert cfg.d_head == 32
    assert cfg.d_ff == 744
    assert cfg.max_seq_len == 512
    assert PIXIRConfig.from_dict(cfg.to_dict()) == cfg
    assert len(cfg.config_hash()) == 64


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "   "},
        {"vocab_size": 0},
        {"d_model": -16},
        {"d_model": True},
        {"n_layers": 0},
        {"n_heads": 5},  # 192 % 5 != 0
        {"d_model": 6, "n_heads": 2},  # odd d_head=3 invalid for RoPE
        {"d_ff": 0},
        {"max_seq_len": 0},
        {"dropout": -0.01},
        {"dropout": 1.0},
        {"rope_theta": 0.0},
        {"layer_norm_eps": 0.0},
        {"use_bias": 1},
        {"ln_bias": "true"},
        {"tie_embeddings": 0},
    ],
)
def test_pixir_config_rejects_invalid_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        PIXIRConfig(**kwargs)


@pytest.mark.parametrize(
    ("d_ff", "use_bias", "ln_bias", "tie_embeddings", "expected_total"),
    [
        (736, True, True, True, 4_168_512),
        (736, False, True, True, 4_158_336),
        (736, False, False, True, 4_155_840),
        (741, True, True, True, 4_180_062),
        (744, True, True, True, 4_186_992),
        (745, False, True, True, 4_179_072),
        (752, False, True, True, 4_195_200),
        (736, True, True, False, 5_741_376),
    ],
)
def test_exact_parameter_formula_matches_architecture_audit(
    d_ff: int,
    use_bias: bool,
    ln_bias: bool,
    tie_embeddings: bool,
    expected_total: int,
) -> None:
    cfg = PIXIRConfig(
        d_ff=d_ff,
        use_bias=use_bias,
        ln_bias=ln_bias,
        tie_embeddings=tie_embeddings,
    )
    breakdown = cfg.expected_param_breakdown()
    assert breakdown["total_trainable"] == expected_total


def test_kv_cache_memory_formula() -> None:
    cfg = PIXIRConfig()
    assert cfg.kv_cache_bytes_per_token(4) == 9216
    assert cfg.kv_cache_bytes_per_token(2) == 4608
    assert cfg.kv_cache_bytes_per_token(1) == 2304
    assert cfg.kv_cache_bytes_per_token(4) * 512 == 4 * 1024 * 1024 + 512 * 1024  # 4.50 MiB
    assert cfg.kv_cache_bytes_per_token(2) * 512 == 2 * 1024 * 1024 + 256 * 1024  # 2.25 MiB
    with pytest.raises(ValueError):
        cfg.kv_cache_bytes_per_token(0)


def test_count_module_params_deduplicates_tied_weights_and_excludes_buffers() -> None:
    class DummyTied(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(100, 16)
            self.lm_head = nn.Linear(16, 100, bias=False)
            self.lm_head.weight = self.tok_emb.weight  # exact tied storage
            self.frozen = nn.Parameter(torch.zeros(4, 4), requires_grad=False)
            self.register_buffer("rope_cos", torch.ones(8, 8))

    model = DummyTied()
    assert model.tok_emb.weight is model.lm_head.weight
    audit = count_params.count_module_params(model)
    assert audit["total_trainable"] == 100 * 16  # NO double counting
    assert audit["total_non_trainable"] == 16
    assert audit["total_buffers"] == 64
    assert audit["tied_duplicates_skipped"] == 1


def test_token_embedding_shapes_tied_projection_and_guards() -> None:
    torch.manual_seed(42)
    cfg = PIXIRConfig()
    emb = TokenEmbedding(cfg)
    assert emb.weight.shape == (8192, 192)
    assert count_params.count_module_params(emb)["total_trainable"] == 8192 * 192

    ids = torch.randint(0, cfg.vocab_size, (2, 10), dtype=torch.long)
    hidden = emb(ids)
    assert hidden.shape == (2, 10, 192)
    assert hidden.dtype == torch.float32

    logits = emb.project_tied(hidden)
    assert logits.shape == (2, 10, 8192)
    assert torch.allclose(logits, F.linear(hidden, emb.weight))

    # Gradients flow back to the single shared weight matrix
    loss = logits.mean()
    loss.backward()
    assert emb.weight.grad is not None
    assert torch.isfinite(emb.weight.grad).all()
    assert emb.weight.grad.abs().sum().item() > 0.0

    # Validation guards
    with pytest.raises(ValueError, match="2D"):
        emb(torch.tensor([1, 2, 3], dtype=torch.long))
    with pytest.raises(ValueError, match="torch.long"):
        emb(torch.ones((1, 4), dtype=torch.int32))
    with pytest.raises(ValueError, match="out of valid range"):
        emb(torch.ones((1, 513), dtype=torch.long))
    with pytest.raises(ValueError, match="out of valid range"):
        emb(torch.empty((1, 0), dtype=torch.long))
    with pytest.raises(ValueError, match="hidden must have shape"):
        emb.project_tied(torch.randn(2, 10, 64))


def test_count_params_cli_runs_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    rc = count_params.main(["--config", str(BASELINE_CONFIG)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "4,168,512" in out
    assert "4,180,062" in out
    assert "4,186,992" in out
    assert "5,741,376" in out
    assert "Tying embeddings saves 1,572,864 parameters" in out
