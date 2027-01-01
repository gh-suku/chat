"""CLI entrypoint for Stage 1 pretraining of PIXIR-4180K (Colab or local)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.dataset import PackedTokenDataset, create_dataloader
from pixir.training.eval import evaluate_model, generate_greedy_sample
from pixir.training.train_pretrain import TrainConfig, _resolve_amp, run_pretrain
from pixir.utils.logging import get_logger
from pixir.utils.paths import detect_device


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrain PIXIR-4180K from scratch.")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--data-dir", required=True, help="Dir containing train.bin and val.bin.")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--amp-dtype", default="none", choices=("none", "fp16", "bf16"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=4575)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--keep-last", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to checkpoint, or 'auto' to resume from checkpoint_dir/latest.pt if present.",
    )
    parser.add_argument("--stop-after-steps", type=int, default=None)
    parser.add_argument("--sample-prompt", default="The sun rises in the")
    parser.add_argument("--sample-max-tokens", type=int, default=32)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logger = get_logger("pixir.pretrain.cli", log_file=args.log_file)

    dev_info = detect_device(args.device)
    device = torch.device(dev_info.device)
    model_cfg = PIXIRConfig.from_yaml(args.config)
    tokenizer = PIXIRTokenizer.load(args.tokenizer_dir)
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(
            f"Vocab mismatch: tokenizer={tokenizer.vocab_size}, model_cfg={model_cfg.vocab_size}."
        )

    data_dir = Path(args.data_dir)
    train_ds = PackedTokenDataset(data_dir / "train.bin", seq_len=model_cfg.max_seq_len, vocab_size=model_cfg.vocab_size)
    val_ds = PackedTokenDataset(data_dir / "val.bin", seq_len=model_cfg.max_seq_len, vocab_size=model_cfg.vocab_size)

    train_loader = create_dataloader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    val_loader = create_dataloader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
        num_workers=0,
    )

    resume_path: Path | None = None
    if args.resume == "auto":
        candidate = Path(args.checkpoint_dir) / "latest.pt"
        if candidate.is_file():
            resume_path = candidate
            logger.info("Auto-resume found checkpoint: %s", resume_path)
    elif args.resume:
        resume_path = Path(args.resume)

    autocast_dtype, _ = _resolve_amp(args.amp_dtype, device)
    last_sample = ""

    def _eval_and_sample(mdl: PIXIRModel, step: int) -> dict[str, float]:
        nonlocal last_sample
        metrics = evaluate_model(
            mdl,
            val_loader,
            device=device,
            max_batches=args.eval_batches,
            autocast_dtype=autocast_dtype,
        )
        if args.sample_prompt is not None and args.sample_max_tokens > 0:
            last_sample = generate_greedy_sample(
                mdl,
                tokenizer,
                args.sample_prompt,
                max_new_tokens=args.sample_max_tokens,
                device=device,
            )
            logger.info("sample step=%d text=%r", step, last_sample)
        return metrics

    train_cfg = TrainConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        amp_dtype=args.amp_dtype,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        keep_last_checkpoints=args.keep_last,
        seed=args.seed,
    )

    model = PIXIRModel.from_config(model_cfg)
    logger.info(
        "Starting Stage 1 pretrain | device=%s (%s) | amp=%s | config_hash=%s | train_tokens=%d | val_tokens=%d",
        dev_info.device,
        dev_info.device_name,
        args.amp_dtype,
        model_cfg.config_hash()[:12],
        train_ds.total_tokens,
        val_ds.total_tokens,
    )

    result = run_pretrain(
        model,
        train_loader,
        train_cfg,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
        resume_from=resume_path,
        eval_fn=_eval_and_sample,
        log_file=args.log_file,
        stop_after_steps=args.stop_after_steps,
    )

    best_loss = result["best_val_loss"]
    summary = {
        "device": dev_info.device,
        "device_name": dev_info.device_name,
        "amp_dtype": args.amp_dtype,
        "config_hash": model_cfg.config_hash()[:12],
        "start_step": result["start_step"],
        "end_step": result["end_step"],
        "tokens_seen": result["tokens_seen"],
        "first_train_loss": result["history"][0]["loss"] if result["history"] else None,
        "last_train_loss": result["history"][-1]["loss"] if result["history"] else None,
        "best_val_loss": best_loss if math.isfinite(best_loss) else None,
        "best_perplexity": math.exp(best_loss) if math.isfinite(best_loss) and best_loss <= 80.0 else None,
        "last_sample": last_sample,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
