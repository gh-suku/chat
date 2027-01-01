"""Unit tests for atomic checkpointing, exact resume, and train_pretrain loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.training.checkpoint import load_checkpoint, rotate_checkpoints, save_checkpoint
from pixir.training.dataset import PackedTokenDataset, create_dataloader
from pixir.training.optim import CosineWarmupScheduler, build_adamw_optimizer
from pixir.training.train_pretrain import TrainConfig, run_pretrain, train_one_step
from pixir.utils.seed import set_seed


def _tiny_cfg() -> PIXIRConfig:
    return PIXIRConfig(
        name="pixir-ckpt-test",
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
    )


def test_checkpoint_save_reload_resumes_exact_step_and_next_batch_loss(
    tmp_path: Path,
) -> None:
    cfg = _tiny_cfg()
    set_seed(42)
    model_a = PIXIRModel(cfg)
    opt_a = build_adamw_optimizer(model_a, lr=1e-3, weight_decay=0.05)
    sched_a = CosineWarmupScheduler(opt_a, max_lr=1e-3, min_lr=1e-4, warmup_steps=2, max_steps=10)

    b1 = torch.randint(0, 64, (2, 16), dtype=torch.long)
    b2 = torch.randint(0, 64, (2, 16), dtype=torch.long)
    b3 = torch.randint(0, 64, (2, 16), dtype=torch.long)

    train_one_step(model_a, iter([(b1, b2)]), opt_a, scheduler=sched_a, device=torch.device("cpu"))
    ckpt_file = save_checkpoint(
        tmp_path / "step_000001.pt",
        model_a,
        opt_a,
        scheduler=sched_a,
        global_step=1,
        best_val_loss=3.21,
        extra={"tokens_seen": 32},
    )
    assert ckpt_file.is_file()
    assert not ckpt_file.with_suffix(".pt.tmp").exists()

    # Continue unbroken model A on step 2 (also draws random tensor to check RNG match!)
    rand_a = torch.rand(4).tolist()
    m_a = train_one_step(model_a, iter([(b2, b3)]), opt_a, scheduler=sched_a, device=torch.device("cpu"))

    # Reload fresh model B from checkpoint and run step 2 — must match identically!
    model_b = PIXIRModel(cfg)
    opt_b = build_adamw_optimizer(model_b, lr=9e-9, weight_decay=0.05)
    sched_b = CosineWarmupScheduler(opt_b, max_lr=9e-9, min_lr=1e-9, warmup_steps=1, max_steps=5)
    restored = load_checkpoint(ckpt_file, model_b, optimizer=opt_b, scheduler=sched_b, restore_rng=True)

    assert restored["global_step"] == 1
    assert restored["best_val_loss"] == pytest.approx(3.21)
    assert restored["extra"]["tokens_seen"] == 32
    assert model_b.tok_emb.weight is model_b.lm_head.weight  # tied storage preserved!

    rand_b = torch.rand(4).tolist()
    assert rand_b == rand_a

    m_b = train_one_step(model_b, iter([(b2, b3)]), opt_b, scheduler=sched_b, device=torch.device("cpu"))
    assert m_b["loss"] == pytest.approx(m_a["loss"], abs=1e-7)
    assert m_b["lr"] == pytest.approx(m_a["lr"], abs=1e-12)
    assert m_b["grad_norm"] == pytest.approx(m_a["grad_norm"], abs=1e-6)


def test_checkpoint_config_mismatch_and_rotation(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    model = PIXIRModel(cfg)
    opt = build_adamw_optimizer(model)
    ckpt = save_checkpoint(tmp_path / "step_000001.pt", model, opt, global_step=1)

    wrong_model = PIXIRModel(PIXIRConfig(d_model=16, n_layers=1, n_heads=2, d_ff=32, vocab_size=64, max_seq_len=32))
    with pytest.raises(ValueError, match="model_config mismatch"):
        load_checkpoint(ckpt, wrong_model)

    for step in (2, 3, 4, 5):
        save_checkpoint(tmp_path / f"step_{step:06d}.pt", model, opt, global_step=step)
    save_checkpoint(tmp_path / "best.pt", model, opt, global_step=3)
    save_checkpoint(tmp_path / "latest.pt", model, opt, global_step=5)

    removed = rotate_checkpoints(tmp_path, keep_last=2)
    assert len(removed) == 3
    remaining = sorted(p.name for p in tmp_path.iterdir())
    assert remaining == ["best.pt", "latest.pt", "step_000004.pt", "step_000005.pt"]


def test_train_one_step_grad_accum_and_clipping() -> None:
    cfg = _tiny_cfg()
    set_seed(42)
    model = PIXIRModel(cfg)
    opt = build_adamw_optimizer(model, lr=1e-3, weight_decay=0.0)
    x1 = torch.randint(0, 64, (2, 16), dtype=torch.long)
    y1 = torch.randint(0, 64, (2, 16), dtype=torch.long)
    x2 = torch.randint(0, 64, (2, 16), dtype=torch.long)
    y2 = torch.randint(0, 64, (2, 16), dtype=torch.long)

    metrics = train_one_step(
        model,
        iter([(x1, y1), (x2, y2)]),
        opt,
        device=torch.device("cpu"),
        grad_accum_steps=2,
        grad_clip=0.5,
    )
    assert metrics["tokens"] == 64.0
    assert np.isfinite(metrics["loss"])
    assert metrics["grad_norm"] > 0.0


def test_run_pretrain_saves_and_resumes_cleanly(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    bin_path = tmp_path / "tiny.bin"
    np.random.default_rng(42).integers(0, 64, size=500, dtype=np.uint16).tofile(bin_path)
    ds = PackedTokenDataset(bin_path, seq_len=16, vocab_size=64)
    loader = create_dataloader(ds, batch_size=2, shuffle=False, pin_memory=False)

    train_cfg = TrainConfig(
        batch_size=2,
        grad_accum_steps=1,
        max_steps=6,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=2,
        log_every=2,
        eval_every=2,
        save_every=2,
        keep_last_checkpoints=2,
        seed=42,
    )
    ckpt_dir = tmp_path / "ckpts"
    model = PIXIRModel(cfg)
    run1 = run_pretrain(
        model,
        loader,
        train_cfg,
        checkpoint_dir=ckpt_dir,
        stop_after_steps=3,
        eval_fn=lambda m, step: {"val_loss": 5.0 - step * 0.2},
    )
    assert run1["end_step"] == 3
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()

    model2 = PIXIRModel(cfg)
    run2 = run_pretrain(
        model2,
        loader,
        train_cfg,
        checkpoint_dir=ckpt_dir,
        resume_from=ckpt_dir / "latest.pt",
        eval_fn=lambda m, step: {"val_loss": 5.0 - step * 0.2},
    )
    assert run2["start_step"] == 3
    assert run2["end_step"] == 6
    assert run2["tokens_seen"] == run1["tokens_seen"] * 2
    assert run2["best_val_loss"] == pytest.approx(3.8)
