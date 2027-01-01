"""CLI for Stage 2 instruction fine-tuning (SFT) and side-by-side base vs instruct comparison."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.chat_format import format_prompt_prefix, parse_assistant_reply
from pixir.training.checkpoint import load_checkpoint
from pixir.training.eval import evaluate_model
from pixir.training.sft_dataset import SFTDataset
from pixir.training.train_sft import SFTTrainConfig, run_sft
from pixir.utils.seed import seed_worker, set_seed

DEFAULT_COMPARE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Fix the grammar and spelling in this text.", "i has a apple yesterday"),
    ("Simplify this sentence so it is easier to read.", "The implementation of the policy facilitated a significant enhancement in operational efficiency."),
    ("Rewrite this text to sound more polite.", "Send me the report right now."),
    ("Write a short thank-you note to a colleague for helping with a presentation.", ""),
    ("What is photosynthesis?", ""),
)


def _sample_chat_reply(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    instruction: str,
    user_input: str,
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    seed: int = 42,
    device: torch.device,
) -> str:
    set_seed(seed)
    max_ctx = model.config.max_seq_len
    prompt_str = format_prompt_prefix(instruction, user_input)
    ids = [tokenizer.bos_token_id, *tokenizer.encode(prompt_str, max_length=max_ctx - 1, truncate=True)]
    generated_ids: list[int] = []
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                ctx = torch.tensor([ids[-max_ctx:]], dtype=torch.long, device=device)
                logits, _ = model(ctx)
                next_logits = logits[0, -1, :].float()
                if repetition_penalty > 1.0 and generated_ids:
                    # Penalize ONLY already-generated assistant tokens so grammar/rewrite
                    # tasks remain free to copy valid words from the user prompt.
                    for seen_id in set(generated_ids):
                        if next_logits[seen_id] > 0:
                            next_logits[seen_id] /= repetition_penalty
                        else:
                            next_logits[seen_id] *= repetition_penalty
                if temperature <= 0.0:
                    next_id = int(torch.argmax(next_logits).item())
                else:
                    probs = F.softmax(next_logits / temperature, dim=-1)
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative - sorted_probs > top_p
                    sorted_probs[remove] = 0.0
                    sorted_probs = sorted_probs / sorted_probs.sum()
                    choice = int(torch.multinomial(sorted_probs, num_samples=1).item())
                    next_id = int(sorted_indices[choice].item())
                if next_id == tokenizer.eos_token_id:
                    break
                ids.append(next_id)
                generated_ids.append(next_id)
    finally:
        model.train(was_training)

    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    return parse_assistant_reply(decoded, bos_token=tokenizer.bos_token, eos_token=tokenizer.eos_token)


def compare_base_and_sft(
    cfg: PIXIRConfig,
    tokenizer: PIXIRTokenizer,
    base_ckpt: str | Path,
    sft_ckpt: str | Path,
    *,
    device: str | torch.device = "cpu",
    prompts: tuple[tuple[str, str], ...] = DEFAULT_COMPARE_PROMPTS,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Generate side-by-side base vs SFT replies on identical prompts and seeds."""
    dev = torch.device(device)
    base_model = PIXIRModel.from_config(cfg).to(dev)
    load_checkpoint(base_ckpt, base_model, device=dev, restore_rng=False)

    sft_model = PIXIRModel.from_config(cfg).to(dev)
    load_checkpoint(sft_ckpt, sft_model, device=dev, restore_rng=False)

    results: list[dict[str, str]] = []
    for idx, (inst, inp) in enumerate(prompts):
        base_out = _sample_chat_reply(base_model, tokenizer, inst, inp, seed=seed + idx, device=dev)
        sft_out = _sample_chat_reply(sft_model, tokenizer, inst, inp, seed=seed + idx, device=dev)
        results.append(
            {
                "instruction": inst,
                "input": inp,
                "v0_1_base": base_out,
                "v0_2_instruct": sft_out,
            }
        )
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune PIXIR-4180K (Stage 2 SFT).")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--sft-train", required=True)
    parser.add_argument("--sft-val", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--amp-dtype", default="none", choices=("none", "fp16", "bf16"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--keep-last", type=int, default=2)
    parser.add_argument("--resume", default="none", help="'none', 'auto', or explicit checkpoint path.")
    parser.add_argument("--compare", action="store_true", help="Print base vs SFT side-by-side probes after training.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dev = torch.device(dev_str)

    cfg = PIXIRConfig.from_yaml(args.config)
    tokenizer = PIXIRTokenizer.load(args.tokenizer_dir)
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError(f"Vocab mismatch: tokenizer={tokenizer.vocab_size}, config={cfg.vocab_size}.")

    train_ds = SFTDataset.from_jsonl(args.sft_train, tokenizer, max_seq_len=cfg.max_seq_len, overflow_policy="drop")
    val_ds = SFTDataset.from_jsonl(args.sft_val, tokenizer, max_seq_len=cfg.max_seq_len, overflow_policy="drop")

    eff_batch = args.batch_size * args.grad_accum_steps
    steps_per_epoch = max(1, math.ceil(len(train_ds) / eff_batch))
    max_steps = args.max_steps if args.max_steps is not None else args.epochs * steps_per_epoch
    warmup_steps = min(max_steps, max(1, int(round(max_steps * args.warmup_ratio))))

    train_cfg = SFTTrainConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        max_steps=max_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        amp_dtype=args.amp_dtype,
        early_stopping_patience=args.patience,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        keep_last_checkpoints=args.keep_last,
        seed=args.seed,
    )

    gen = torch.Generator()
    gen.manual_seed(args.seed)
    pin = dev.type == "cuda"
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=pin,
        worker_init_fn=seed_worker,
        generator=gen,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        pin_memory=pin,
    )

    amp_dtype = None
    if args.amp_dtype == "fp16" and dev.type == "cuda":
        amp_dtype = torch.float16
    elif args.amp_dtype == "bf16" and dev.type == "cuda":
        amp_dtype = torch.bfloat16

    ckpt_dir = Path(args.checkpoint_dir)
    resume_path: Path | None = None
    base_path: str | None = args.base_checkpoint
    if args.resume == "auto":
        latest = ckpt_dir / "latest.pt"
        if latest.is_file():
            resume_path = latest
            base_path = None
    elif args.resume != "none":
        resume_path = Path(args.resume)
        base_path = None

    model = PIXIRModel.from_config(cfg)

    def _eval_fn(cur_model: PIXIRModel, _step: int) -> dict[str, float]:
        return evaluate_model(
            cur_model,
            val_loader,
            device=dev,
            autocast_dtype=amp_dtype,
            ignore_index=train_cfg.ignore_index,
        )

    result = run_sft(
        model,
        train_loader,
        train_cfg,
        checkpoint_dir=ckpt_dir,
        base_checkpoint=base_path,
        resume_from=resume_path,
        device=dev,
        eval_fn=_eval_fn,
        log_file=args.log_file,
    )

    summary: dict[str, Any] = {
        "train_records": len(train_ds),
        "val_records": len(val_ds),
        "steps_per_epoch": steps_per_epoch,
        "max_steps": max_steps,
        "end_step": result["end_step"],
        "best_val_loss": result["best_val_loss"],
        "best_perplexity": math.exp(result["best_val_loss"]) if math.isfinite(result["best_val_loss"]) and result["best_val_loss"] <= 80.0 else None,
        "early_stopped": result["early_stopped"],
        "assistant_tokens_seen": result["assistant_tokens_seen"],
        "total_tokens_seen": result["total_tokens_seen"],
        "train_dataset_stats": train_ds.stats,
        "val_dataset_stats": val_ds.stats,
        "eval_history": result["eval_history"],
    }

    best_ckpt = ckpt_dir / "best.pt"
    if args.compare and best_ckpt.is_file():
        summary["comparison"] = compare_base_and_sft(
            cfg,
            tokenizer,
            args.base_checkpoint,
            best_ckpt,
            device=dev,
            seed=args.seed,
        )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
