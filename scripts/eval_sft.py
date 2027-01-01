"""Run Stage 3 evaluation on held-out SFT test set, grammar fixtures, and unseen probes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.checkpoint import load_checkpoint
from pixir.training.sft_dataset import load_sft_jsonl
from pixir.training.task_eval import (
    DEFAULT_GRAMMAR_FIXTURES,
    DEFAULT_UNSEEN_PROBES,
    evaluate_sft_test_loss,
    evaluate_task_predictions,
    generate_reply,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate instruction-tuned PIXIR-4180K (Stage 3).")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to SFT best.pt checkpoint.")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--sft-test", required=True, help="Held-out sft_test.jsonl path.")
    parser.add_argument("--max-gen-samples", type=int, default=120, help="Stratified subset size for generation eval.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0, help="0.0 = deterministic greedy.")
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--amp-dtype", default="none", choices=("none", "fp16", "bf16"))
    parser.add_argument("--out-json", default=None, help="Optional path to save full evaluation JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dev = torch.device(dev_str)

    amp_dtype = None
    if args.amp_dtype == "fp16" and dev.type == "cuda":
        amp_dtype = torch.float16
    elif args.amp_dtype == "bf16" and dev.type == "cuda":
        amp_dtype = torch.bfloat16

    cfg = PIXIRConfig.from_yaml(args.config)
    tokenizer = PIXIRTokenizer.load(args.tokenizer_dir)
    model = PIXIRModel.from_config(cfg).to(dev)
    meta = load_checkpoint(args.checkpoint, model, device=dev, restore_rng=False)

    test_records = load_sft_jsonl(args.sft_test)

    # 1. Exact held-out test loss & perplexity (overall + per-task).
    loss_report = evaluate_sft_test_loss(
        model,
        test_records,
        tokenizer,
        max_seq_len=cfg.max_seq_len,
        batch_size=16,
        device=dev,
        autocast_dtype=amp_dtype,
    )

    # 2. Held-out generation evaluation (first N rows covering shuffled test split).
    gen_records = test_records[: max(1, min(args.max_gen_samples, len(test_records)))]
    gen_preds = [
        generate_reply(
            model,
            tokenizer,
            str(r["instruction"]),
            str(r.get("input", "")),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            penalize_prompt=False,
            device=dev,
        )
        for r in gen_records
    ]
    gen_report = evaluate_task_predictions(gen_records, gen_preds, ngram_n=4)

    # 3. Standardized grammar fixtures (greedy, no prompt penalty).
    gram_preds = [
        generate_reply(
            model,
            tokenizer,
            r["instruction"],
            r["input"],
            max_new_tokens=48,
            temperature=0.0,
            repetition_penalty=1.0,
            penalize_prompt=False,
            device=dev,
        )
        for r in DEFAULT_GRAMMAR_FIXTURES
    ]
    gram_report = evaluate_task_predictions(DEFAULT_GRAMMAR_FIXTURES, gram_preds, ngram_n=4)
    gram_samples = [
        {"input": r["input"], "expected": r["output"], "predicted": p}
        for r, p in zip(DEFAULT_GRAMMAR_FIXTURES, gram_preds)
    ]

    # 4. Unseen probes (greedy vs mild assistant-only rep penalty).
    probe_outputs: list[dict[str, str]] = []
    for r in DEFAULT_UNSEEN_PROBES:
        greedy_out = generate_reply(
            model,
            tokenizer,
            r["instruction"],
            r["input"],
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            repetition_penalty=1.0,
            penalize_prompt=False,
            device=dev,
        )
        rep_out = generate_reply(
            model,
            tokenizer,
            r["instruction"],
            r["input"],
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            repetition_penalty=1.15,
            penalize_prompt=False,
            device=dev,
        )
        probe_outputs.append(
            {
                "task_type": r["task_type"],
                "instruction": r["instruction"],
                "input": r["input"],
                "greedy": greedy_out,
                "greedy_rep115": rep_out,
            }
        )

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": meta["global_step"],
        "checkpoint_best_val_loss": meta["best_val_loss"],
        "decode_config": {
            "temperature": args.temperature,
            "repetition_penalty": args.repetition_penalty,
            "penalize_prompt": False,
            "max_new_tokens": args.max_new_tokens,
        },
        "test_loss": loss_report,
        "test_generation_eval": gen_report,
        "grammar_fixtures_eval": {
            "metrics": gram_report["overall"],
            "samples": gram_samples,
        },
        "unseen_probes": probe_outputs,
    }

    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
