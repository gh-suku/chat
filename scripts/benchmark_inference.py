"""CLI runner for reproducible No-Cache vs KV-Cache benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.inference.benchmark import format_markdown_table, run_benchmark_suite
from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel


def _parse_int_list(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark PIXIR-4180K No-Cache vs KV-Cache inference.")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    parser.add_argument("--model-dir", default=None, help="Optional HF-format model directory (else random init).")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--prompt-lens", default="16,64,128,256")
    parser.add_argument("--gen-lens", default="32,64,128")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args(argv)

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dev = torch.device(dev_str)
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    if args.model_dir:
        model = PIXIRModel.load_pretrained_like(args.model_dir, device=dev, dtype=dtype).eval()
    else:
        torch.manual_seed(args.seed)
        cfg = PIXIRConfig.from_yaml(args.config)
        model = PIXIRModel.from_config(cfg).to(device=dev, dtype=dtype).eval()

    report = run_benchmark_suite(
        model,
        prompt_lens=_parse_int_list(args.prompt_lens),
        gen_lens=_parse_int_list(args.gen_lens),
        device=dev,
        warmup_runs=args.warmup,
        repeat_runs=args.repeats,
        seed=args.seed,
    )
    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.markdown:
        print(format_markdown_table(report))
    else:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
