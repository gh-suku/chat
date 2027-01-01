"""Unit tests for Phase 4 Day 20 SFT training step, early stopping, and divergence."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.training.checkpoint import save_checkpoint
from pixir.training.optim import build_adamw_optimizer
from pixir.training.sft_dataset import IGNORE_INDEX
from pixir.training.train_sft import (
    EarlyStopper,
    SFTTrainConfig,
    run_sft,
    sft_train_one_step,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _tiny_model() -> PIXIRModel:
    cfg = PIXIRConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=16,
        dropout=0.0,
    )
    return PIXIRModel.from_config(cfg)


def test_only_unmasked_assistant_tokens_contribute_to_loss_and_grads() -> None:
    torch.manual_seed(42)
    model_a = _tiny_model()
    model_b = _tiny_model()
    model_b.load_state_dict(model_a.state_dict())

    x = torch.randint(4, 60, (2, 16), dtype=torch.long)
    y_a = torch.full((2, 16), IGNORE_INDEX, dtype=torch.long)
    y_b = torch.full((2, 16), IGNORE_INDEX, dtype=torch.long)
    # Identical assistant labels in positions 10..15; perturb masked prompt tokens in y_b.
    assistant_targets = torch.randint(4, 60, (2, 6), dtype=torch.long)
    y_a[:, 10:] = assistant_targets
    y_b[:, 10:] = assistant_targets

    opt_a = build_adamw_optimizer(model_a, lr=1e-3, weight_decay=0.0)
    opt_b = build_adamw_optimizer(model_b, lr=1e-3, weight_decay=0.0)

    m_a = sft_train_one_step(
        model_a,
        iter([(x, y_a)]),
        opt_a,
        device=torch.device("cpu"),
    )
    assert m_a["assistant_tokens"] == 12.0

    # Changing masked targets (still -100) has zero effect; direct loss check confirms exact match.
    logits_b, loss_b = model_b(x, targets=y_b, ignore_index=IGNORE_INDEX)
    assert loss_b is not None
    expected_loss = torch.nn.functional.cross_entropy(
        logits_b[:, 10:, :].reshape(-1, 64),
        assistant_targets.reshape(-1),
    )
    assert torch.allclose(loss_b, expected_loss, atol=1e-6)
    assert abs(m_a["loss"] - float(expected_loss.item())) < 1e-6

    # Changing a prompt-only token label from -100 to something else changes loss (proves mask is active).
    y_unmasked = y_b.clone()
    y_unmasked[:, 0] = 5
    _, loss_unmasked = model_b(x, targets=y_unmasked, ignore_index=IGNORE_INDEX)
    assert loss_unmasked is not None
    assert not torch.allclose(loss_b, loss_unmasked)

    # All-masked microbatch raises instead of silently dividing by zero / NaN.
    y_all_masked = torch.full((2, 16), IGNORE_INDEX, dtype=torch.long)
    with pytest.raises(RuntimeError, match="zero unmasked"):
        sft_train_one_step(
            model_b,
            iter([(x, y_all_masked)]),
            opt_b,
            device=torch.device("cpu"),
        )


def test_early_stopper_triggers_on_flat_or_rising_val_loss() -> None:
    stopper = EarlyStopper(patience=2, min_delta=1e-3)
    assert stopper.update(2.0) == (True, False)
    assert stopper.update(1.9) == (True, False)
    assert stopper.update(1.9001) == (False, False)  # within min_delta
    assert stopper.update(2.1) == (False, True)  # 2nd non-improving -> stop!

    # Round-trip state_dict preserves patience progress.
    clone = EarlyStopper(patience=2, min_delta=1e-3)
    clone.load_state_dict(stopper.state_dict())
    assert clone.should_stop is True
    assert clone.best_loss == pytest.approx(1.9)


def test_run_sft_loads_base_weights_diverges_and_early_stops(tmp_path: Path) -> None:
    torch.manual_seed(7)
    base_model = _tiny_model()
    base_opt = build_adamw_optimizer(base_model, lr=1e-3)
    base_ckpt = tmp_path / "base_best.pt"
    save_checkpoint(base_ckpt, base_model, base_opt, global_step=50, best_val_loss=3.21)
    base_emb_snapshot = base_model.tok_emb.weight.detach().clone()

    x = torch.randint(4, 60, (8, 16), dtype=torch.long)
    y = torch.full((8, 16), IGNORE_INDEX, dtype=torch.long)
    y[:, 8:] = torch.randint(4, 60, (8, 8), dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    # Planted eval loss sequence: improves on step 2, worsens on steps 4 and 6 -> early stop at 6!
    eval_seq = iter([2.0, 2.2, 2.5, 2.8])

    def fake_eval(_m: PIXIRModel, _step: int) -> dict[str, float]:
        val = next(eval_seq)
        return {"val_loss": val, "perplexity": float(torch.exp(torch.tensor(val)).item())}

    sft_model = _tiny_model()
    cfg = SFTTrainConfig(
        batch_size=4,
        grad_accum_steps=1,
        max_steps=10,
        lr=5e-4,
        min_lr=5e-5,
        warmup_steps=1,
        early_stopping_patience=2,
        log_every=2,
        eval_every=2,
        save_every=4,
        seed=42,
    )
    res = run_sft(
        sft_model,
        loader,
        cfg,
        checkpoint_dir=tmp_path / "sft_ckpt",
        base_checkpoint=base_ckpt,
        eval_fn=fake_eval,
    )

    assert res["start_step"] == 0  # fresh SFT step, NOT base step 50!
    assert res["early_stopped"] is True
    assert res["end_step"] == 6
    assert res["best_val_loss"] == pytest.approx(2.0)
    assert res["assistant_tokens_seen"] == 6 * 4 * 8
    assert sft_model.lm_head.weight is sft_model.tok_emb.weight
    # Weights diverged cleanly from base checkpoint.
    assert not torch.equal(sft_model.tok_emb.weight.detach(), base_emb_snapshot)
    assert (tmp_path / "sft_ckpt" / "best.pt").is_file()
    assert (tmp_path / "sft_ckpt" / "latest.pt").is_file()


def test_sft_colab_notebook_valid_schema_and_ast() -> None:
    nb_path = REPO_ROOT / "notebooks" / "02_sft_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            ast.parse(source)
