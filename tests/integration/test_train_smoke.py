"""Offline integration smoke test: clean -> pack -> train -> eval -> checkpoint -> resume."""

from __future__ import annotations

from pathlib import Path

import torch

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)
from pixir.training.data_clean import (
    CleanConfig,
    clean_and_dedup_docs,
    split_train_val,
)
from pixir.training.dataset import PackedTokenDataset, create_dataloader
from pixir.training.eval import evaluate_model, generate_greedy_sample
from pixir.training.packer import encode_docs_to_bin
from pixir.training.train_pretrain import TrainConfig, run_pretrain


def test_end_to_end_clean_pack_train_eval_checkpoint_resume(tmp_path: Path) -> None:
    raw_docs = [
        f"Document number {i}: The sun rises in the east and brings warm light across the valley."
        for i in range(40)
    ] + ["Document number 0: The sun rises in the east and brings warm light across the valley."]

    clean_cfg = CleanConfig(min_chars=20, max_chars=500, val_ratio=0.2, seed=42)
    cleaned, stats = clean_and_dedup_docs(raw_docs, clean_cfg)
    assert stats["dropped_dup"] == 1
    train_docs, val_docs = split_train_val(cleaned, val_ratio=clean_cfg.val_ratio, seed=clean_cfg.seed)

    bpe_cfg = BPETrainConfig(vocab_size=320, min_frequency=2, show_progress=False)
    tok_backend = train_bpe_from_iterator(train_docs, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(tok_backend, bpe_cfg, tok_dir)
    tokenizer = PIXIRTokenizer.load(tok_dir)

    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    encode_docs_to_bin(train_docs, tokenizer, train_bin, add_eos=True)
    encode_docs_to_bin(val_docs, tokenizer, val_bin, add_eos=True)

    seq_len = 16
    train_ds = PackedTokenDataset(train_bin, seq_len=seq_len, vocab_size=tokenizer.vocab_size)
    val_ds = PackedTokenDataset(val_bin, seq_len=seq_len, vocab_size=tokenizer.vocab_size)
    train_loader = create_dataloader(train_ds, batch_size=2, shuffle=True, seed=42, pin_memory=False)
    val_loader = create_dataloader(val_ds, batch_size=2, shuffle=False, seed=42, pin_memory=False)

    model_cfg = PIXIRConfig(
        name="pixir-smoke",
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_seq_len=seq_len,
        dropout=0.0,
    )
    train_cfg = TrainConfig(
        batch_size=2,
        grad_accum_steps=1,
        max_steps=5,
        lr=3e-3,
        min_lr=3e-4,
        warmup_steps=1,
        log_every=1,
        eval_every=3,
        save_every=3,
        keep_last_checkpoints=2,
        seed=42,
    )
    ckpt_dir = tmp_path / "ckpts"

    def _eval(m: PIXIRModel, step: int) -> dict[str, float]:
        del step
        return evaluate_model(m, val_loader, max_batches=4)

    # First leg: steps 0 -> 3
    m1 = PIXIRModel(model_cfg)
    r1 = run_pretrain(m1, train_loader, train_cfg, checkpoint_dir=ckpt_dir, stop_after_steps=3, eval_fn=_eval)
    assert r1["end_step"] == 3
    assert (ckpt_dir / "latest.pt").is_file()
    assert (ckpt_dir / "best.pt").is_file()

    # Second leg: resume 3 -> 5
    m2 = PIXIRModel(model_cfg)
    r2 = run_pretrain(
        m2,
        train_loader,
        train_cfg,
        checkpoint_dir=ckpt_dir,
        resume_from=ckpt_dir / "latest.pt",
        eval_fn=_eval,
    )
    assert r2["start_step"] == 3
    assert r2["end_step"] == 5
    assert r2["tokens_seen"] == 5 * 2 * seq_len
    assert r2["best_val_loss"] < 10.0

    # Sample continuation runs cleanly on resumed model.
    sample = generate_greedy_sample(m2, tokenizer, "The sun", max_new_tokens=6)
    assert isinstance(sample, str) and len(sample) > 0
    assert torch.isfinite(torch.tensor(r2["best_val_loss"]))
