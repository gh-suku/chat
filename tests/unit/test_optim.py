"""Unit tests for AdamW parameter groups and CosineWarmupScheduler (optim.py)."""

from __future__ import annotations

import pytest
import torch

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.training.optim import CosineWarmupScheduler, build_adamw_optimizer, get_cosine_lr


def test_adamw_param_groups_separate_decay_and_no_decay_without_duplicates() -> None:
    cfg = PIXIRConfig.from_yaml("configs/model_4180k.yaml")
    model = PIXIRModel(cfg)
    opt = build_adamw_optimizer(model, lr=6e-4, weight_decay=0.1)
    assert len(opt.param_groups) == 2

    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in no_decay_group["params"])

    decay_ids = {id(p) for p in decay_group["params"]}
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    assert decay_ids.isdisjoint(no_decay_ids)

    total_params = sum(p.numel() for p in decay_group["params"]) + sum(
        p.numel() for p in no_decay_group["params"]
    )
    assert total_params == 4_186_992  # tied embedding counted once!


def test_cosine_lr_curve_key_points_and_validation() -> None:
    max_lr, min_lr, warmup, max_steps = 1e-3, 1e-4, 10, 110
    assert get_cosine_lr(0, max_lr=max_lr, min_lr=min_lr, warmup_steps=warmup, max_steps=max_steps) == pytest.approx(1e-4)
    assert get_cosine_lr(9, max_lr=max_lr, min_lr=min_lr, warmup_steps=warmup, max_steps=max_steps) == pytest.approx(max_lr)
    assert get_cosine_lr(10, max_lr=max_lr, min_lr=min_lr, warmup_steps=warmup, max_steps=max_steps) == pytest.approx(max_lr)
    assert get_cosine_lr(60, max_lr=max_lr, min_lr=min_lr, warmup_steps=warmup, max_steps=max_steps) == pytest.approx(
        0.5 * (max_lr + min_lr)
    )
    assert get_cosine_lr(110, max_lr=max_lr, min_lr=min_lr, warmup_steps=warmup, max_steps=max_steps) == pytest.approx(min_lr)
    assert get_cosine_lr(500, max_lr=max_lr, min_lr=min_lr, warmup_steps=warmup, max_steps=max_steps) == pytest.approx(min_lr)

    with pytest.raises(ValueError):
        get_cosine_lr(-1, max_lr=1e-3, min_lr=1e-4, warmup_steps=5, max_steps=10)
    with pytest.raises(ValueError):
        get_cosine_lr(0, max_lr=0.0, min_lr=0.0, warmup_steps=0, max_steps=10)
    with pytest.raises(ValueError):
        get_cosine_lr(0, max_lr=1e-4, min_lr=1e-3, warmup_steps=0, max_steps=10)
    with pytest.raises(ValueError):
        get_cosine_lr(0, max_lr=1e-3, min_lr=1e-4, warmup_steps=20, max_steps=10)


def test_cosine_warmup_scheduler_state_dict_resume() -> None:
    model = torch.nn.Linear(4, 2)
    opt = build_adamw_optimizer(model, lr=1e-3, weight_decay=0.05)
    sched = CosineWarmupScheduler(opt, max_lr=1e-3, min_lr=1e-4, warmup_steps=4, max_steps=20)
    for _ in range(7):
        sched.step()
    snap = sched.state_dict()
    expected_next = sched.step()

    sched2 = CosineWarmupScheduler(opt, max_lr=1e-3, min_lr=1e-4, warmup_steps=4, max_steps=20)
    sched2.load_state_dict(snap)
    assert sched2.current_step == 7
    assert sched2.step() == pytest.approx(expected_next)
    assert opt.param_groups[0]["lr"] == pytest.approx(expected_next)
