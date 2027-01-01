"""Export PIXIR-4180K checkpoints to a clean, secret-free Hugging Face Hub bundle."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.checkpoint import load_checkpoint
from pixir.utils.logging import get_logger
from pixir.utils.seed import set_seed

REQUIRED_EXPORT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "training_config.json",
    "README.md",
    "LICENSE",
)

_SECRET_LEAK_RE = re.compile(r"\b(?:hf_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})\b")

DEFAULT_PROBE_PROMPTS = (
    "The sun rises in the",
    "History of science shows that",
    "Water is important because",
)


def _render_model_card(
    config: PIXIRConfig,
    *,
    version_tag: str,
    steps: int,
    tokens_seen: int,
    val_loss: float,
    dataset_note: str,
    probes: list[dict[str, str]] | None = None,
) -> str:
    n_params = config.expected_param_breakdown()["total_trainable"]
    ppl_str = f"{math.exp(val_loss):.2f}" if math.isfinite(val_loss) and val_loss <= 80.0 else "N/A"
    val_str = f"{val_loss:.4f}" if math.isfinite(val_loss) else "N/A"

    probe_section = ""
    if probes:
        probe_lines = ["", "## Sample Continuations (Base Model — Temperature 0.8, Top-p 0.9, Rep. Penalty 1.15)", ""]
        for item in probes:
            probe_lines.append(f"- **Prompt:** `{item['prompt']}`")
            probe_lines.append(f"  - **Output:** {item['output']}")
        probe_section = "\n".join(probe_lines) + "\n"

    return f"""---
license: mit
language:
  - en
pipeline_tag: text-generation
tags:
  - pixir
  - slm
  - transformer
  - from-scratch
  - pytorch
---

# PIXIR-4180K (`{version_tag}`)

An independently developed ~4.18M-parameter decoder-only Transformer trained from scratch in PyTorch as the core model behind [chat.pixir.in](https://chat.pixir.in).

## Model Summary
- **Architecture:** Decoder-only Transformer (Pre-LayerNorm, RoPE, GELU, tied input/output embeddings)
- **Parameters:** `{n_params:,}` (config hash `{config.config_hash()[:12]}`; verified via `scripts/count_params.py`)
- **Layers / Heads / d_model / d_head / d_ff:** {config.n_layers} / {config.n_heads} / {config.d_model} / {config.d_head} / {config.d_ff}
- **Context Length:** {config.max_seq_len} tokens
- **Tokenizer:** Custom Byte-level BPE ({config.vocab_size:,} vocab; `<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<UNK>=3`; `NFC`, case preserved)
- **Pretrained Base:** None (trained from random initialization)

## Training Methodology
- **Stage 1 (Pretraining):** Causal LM next-token prediction, `{steps:,}` optimizer steps (`{tokens_seen:,}` tokens seen), AdamW + cosine LR schedule, cross-entropy loss, AMP `fp16` on Colab Tesla T4.
- **Stage 2 (Instruction SFT):** Planned in Phase 4 (`v0.2-instruct`) using a strictly separate dataset.
- **Datasets & Licenses:** {dataset_note}

## Intended Use
- Educational exploration of Transformer internals, RoPE, training loops, and KV-cache inference.
- Foundation checkpoint (`{version_tag}`) prior to instruction fine-tuning (`v0.2-instruct`).

## Known Limitations
- Small capacity (`{n_params:,}` params): limited world knowledge, multi-step reasoning, and long-horizon conversational consistency.
- Pure base checkpoint (`v0.1-base`) is **not** instruction-tuned yet and may repeat under greedy decoding without temperature/top-p/repetition penalty.
- Can hallucinate facts without external retrieval (`PIXIR Search`).
- Fixed {config.max_seq_len}-token context window.
- Not suitable for high-stakes medical, legal, financial, or safety-critical decisions.

## Evaluation Results
- **Validation Loss / Perplexity:** `{val_str}` / `{ppl_str}`
- **Task Accuracy (grammar / rewrite / QA):** Planned in Phase 4 (`v0.2-instruct`)
- **Inference Throughput (KV-cached):** Planned in Phase 5
{probe_section}
## Version History
- `v0.1-base`: Stage 1 pretraining checkpoint (Milestone 1 — `{tokens_seen:,}` tokens, val loss `{val_str}`, PPL `{ppl_str}`).
- `v0.2-instruct`: Planned Stage 2 instruction fine-tuned release (Milestone 2).
- `v1.0`: Planned public launch release matching `chat.pixir.in`.
"""


def sample_continuation(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 40,
    temperature: float = 0.8,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> str:
    """Generate a readable sampled probe continuation (full engine lands in Phase 5)."""
    set_seed(seed)
    dev = torch.device(device)
    max_ctx = model.config.max_seq_len
    ids = tokenizer.encode(prompt, max_length=max_ctx, truncate=True) if prompt else [tokenizer.bos_token_id]
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                ctx = torch.tensor([ids[-max_ctx:]], dtype=torch.long, device=dev)
                logits, _ = model(ctx)
                next_logits = logits[0, -1, :].float()
                if repetition_penalty > 1.0:
                    for seen_id in set(ids):
                        if next_logits[seen_id] > 0:
                            next_logits[seen_id] /= repetition_penalty
                        else:
                            next_logits[seen_id] *= repetition_penalty
                if temperature <= 0.0:
                    next_id = int(torch.argmax(next_logits).item())
                else:
                    scaled = next_logits / temperature
                    probs = F.softmax(scaled, dim=-1)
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
    finally:
        model.train(was_training)
    return tokenizer.decode(ids, skip_special_tokens=True)


def _scan_export_for_secrets(output_dir: Path) -> None:
    for path in output_dir.iterdir():
        if not path.is_file():
            continue
        if path.name.startswith(".env") or path.suffix in {".pt", ".pth", ".ckpt", ".key", ".pem"}:
            raise RuntimeError(f"Refusing to export disallowed file: {path.name}")
        if path.suffix in {".json", ".md", ".txt"} or path.name == "LICENSE":
            text = path.read_text(encoding="utf-8", errors="replace")
            if _SECRET_LEAK_RE.search(text):
                raise RuntimeError(f"Potential secret token detected inside {path.name}!")


def export_hf_bundle(
    *,
    config_path: str | Path,
    checkpoint_path: str | Path,
    tokenizer_dir: str | Path,
    output_dir: str | Path,
    license_path: str | Path = REPO_ROOT / "LICENSE",
    version_tag: str = "v0.1-base",
    dataset_note: str = "`HuggingFaceFW/fineweb-edu` (`sample-10BT`, license `ODC-By v1.0`). Tokenizer trained on a separate 50 MiB slice (11,070 docs excluded from pretraining).",
    run_probes: bool = True,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Export a checkpoint + tokenizer into a validated Hugging Face Hub directory."""
    cfg = PIXIRConfig.from_yaml(config_path)
    model = PIXIRModel.from_config(cfg)
    ckpt_meta = load_checkpoint(checkpoint_path, model, device="cpu", restore_rng=False)
    tokenizer = PIXIRTokenizer.load(tokenizer_dir)
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError(
            f"Vocab mismatch: tokenizer={tokenizer.vocab_size}, model config={cfg.vocab_size}."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. model.safetensors + config.json (non-duplicated tied weights!)
    model.save_pretrained_like(out_dir, dtype=dtype)

    # 2. tokenizer.json + tokenizer_config.json
    tokenizer.save(out_dir)

    # 3. generation_config.json
    gen_cfg = {
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token_id": tokenizer.unk_token_id,
        "max_seq_len": cfg.max_seq_len,
        "max_new_tokens": 128,
        "do_sample": True,
        "temperature": 0.8,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
    }
    (out_dir / "generation_config.json").write_text(
        json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8"
    )

    # 4. training_config.json (public provenance only — no secrets/local usernames)
    steps = int(ckpt_meta["global_step"])
    tokens_seen = int(ckpt_meta["extra"].get("tokens_seen", 0))
    val_loss = float(ckpt_meta["best_val_loss"])
    train_meta = {
        "version_tag": version_tag,
        "stage": "stage1_pretrain",
        "config_hash": cfg.config_hash(),
        "total_trainable_params": cfg.expected_param_breakdown()["total_trainable"],
        "global_step": steps,
        "tokens_seen": tokens_seen,
        "best_val_loss": val_loss if math.isfinite(val_loss) else None,
        "best_perplexity": math.exp(val_loss) if math.isfinite(val_loss) and val_loss <= 80.0 else None,
        "dataset": dataset_note,
    }
    (out_dir / "training_config.json").write_text(
        json.dumps(train_meta, indent=2) + "\n", encoding="utf-8"
    )

    # 5. Optional continuation probes for model card
    probes: list[dict[str, str]] = []
    if run_probes:
        dev = torch.device(device)
        probe_model = model.to(dev)
        for idx, prompt in enumerate(DEFAULT_PROBE_PROMPTS):
            out = sample_continuation(
                probe_model,
                tokenizer,
                prompt,
                max_new_tokens=40,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.15,
                seed=42 + idx,
                device=dev,
            )
            probes.append({"prompt": prompt, "output": out})

    # 6. README.md model card
    readme_text = _render_model_card(
        cfg,
        version_tag=version_tag,
        steps=steps,
        tokens_seen=tokens_seen,
        val_loss=val_loss,
        dataset_note=dataset_note,
        probes=probes or None,
    )
    (out_dir / "README.md").write_text(readme_text, encoding="utf-8")

    # 7. LICENSE
    shutil.copy2(Path(license_path), out_dir / "LICENSE")

    # 8. Integrity + secret scan
    missing = [name for name in REQUIRED_EXPORT_FILES if not (out_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Export missing required file(s): {missing}")
    _scan_export_for_secrets(out_dir)

    return {
        "output_dir": str(out_dir),
        "files": list(REQUIRED_EXPORT_FILES),
        "version_tag": version_tag,
        "global_step": steps,
        "tokens_seen": tokens_seen,
        "best_val_loss": val_loss if math.isfinite(val_loss) else None,
        "probes": probes,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export PIXIR-4180K to Hugging Face Hub format.")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pt checkpoint.")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--version-tag", default="v0.1-base")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--no-probes", action="store_true")
    parser.add_argument("--upload", action="store_true", help="Upload bundle to HF Hub using HF_TOKEN env var.")
    parser.add_argument("--repo-id", default="Sudhanshuu/pixir-4180k")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logger = get_logger("pixir.export_hf")
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    summary = export_hf_bundle(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        output_dir=args.output_dir,
        version_tag=args.version_tag,
        run_probes=not args.no_probes,
        device=dev,
    )
    logger.info("Exported HF bundle to %s (%d files)", summary["output_dir"], len(summary["files"]))

    if args.upload:
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError("HF_TOKEN environment variable is required when --upload is passed.")
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=summary["output_dir"],
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Release PIXIR-4180K {args.version_tag}",
        )
        api.create_tag(repo_id=args.repo_id, tag=args.version_tag, repo_type="model", exist_ok=True)
        logger.info("Uploaded and tagged %s @ %s", args.repo_id, args.version_tag)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
