"""Interactive terminal chat CLI for PIXIR-4180K (KV-cached streaming)."""

from __future__ import annotations

import argparse
import json
import sys

import torch

from pixir.inference.engine import PIXIREngine
from pixir.inference.sampling import SamplingConfig


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive PIXIR-4180K streaming chat CLI.")
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--model-dir", default=None, help="Local HF-format model directory.")
    src.add_argument("--hf-repo", default="Sudhanshuu/pixir-4180k", help="Hugging Face repo ID.")
    parser.add_argument("--revision", default="v0.2-instruct")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--penalize-prompt", action="store_true")
    parser.add_argument("--overflow-policy", default="stop", choices=("stop", "sliding_window"))
    parser.add_argument("--raw", action="store_true", help="Send raw prompt without chat template.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    dtype_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    if args.model_dir:
        engine = PIXIREngine.from_local(args.model_dir, device=args.device, dtype=dtype, version_tag="local")
    else:
        engine = PIXIREngine.from_hf(args.hf_repo, revision=args.revision, device=args.device, dtype=dtype)

    sampling = SamplingConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        penalize_prompt=args.penalize_prompt,
    )
    info = engine.health_info()
    print(f"PIXIR CLI ready | {info['model_name']} @ {info['version']} ({info['device']}, {info['dtype']})")
    print("Commands: /help  /stats  /reset  /exit")

    while True:
        try:
            prompt = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not prompt:
            continue
        if prompt in {"/exit", "/quit"}:
            break
        if prompt == "/help":
            print("Commands: /help (this text), /stats (last decode metrics), /reset (clear KV cache), /exit")
            continue
        if prompt == "/stats":
            print(json.dumps(engine.last_stats, indent=2))
            continue
        if prompt == "/reset":
            engine.reset(zero_memory=True)
            print("KV cache cleared.")
            continue

        print("PIXIR> ", end="", flush=True)
        try:
            for chunk in engine.stream_generate(
                prompt,
                sampling,
                format_chat=not args.raw,
                overflow_policy=args.overflow_policy,
            ):
                print(chunk, end="", flush=True)
        except KeyboardInterrupt:
            print(" [stopped]", end="", flush=True)
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
