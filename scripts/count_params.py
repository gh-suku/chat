"""Exact parameter audit & candidate comparison for PIXIR-4180K (Rule 4)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel


def count_module_params(module: nn.Module) -> dict[str, Any]:
    """Audit live PyTorch parameters and buffers without double-counting tied weights.

    Deduplicates shared parameter storage using ``param.data_ptr()`` (plus
    tensor storage size and shape as metadata) so tied embeddings are counted
    once. Buffers (e.g. RoPE ``cos``/``sin`` tables) are reported separately and
    never counted as trainable parameters.
    """
    seen_trainable_ptrs: set[int] = set()
    seen_frozen_ptrs: set[int] = set()
    trainable = 0
    non_trainable = 0
    tied_duplicates_skipped = 0
    rows: list[dict[str, Any]] = []

    for name, param in module.named_parameters(remove_duplicate=False):
        ptr = param.data_ptr()
        numel = int(param.numel())
        is_dup = ptr in seen_trainable_ptrs or ptr in seen_frozen_ptrs
        if is_dup:
            tied_duplicates_skipped += 1
        elif param.requires_grad:
            seen_trainable_ptrs.add(ptr)
            trainable += numel
        else:
            seen_frozen_ptrs.add(ptr)
            non_trainable += numel
        rows.append(
            {
                "name": name,
                "shape": list(param.shape),
                "numel": numel,
                "requires_grad": bool(param.requires_grad),
                "tied_duplicate": is_dup,
            }
        )

    buffer_elems = sum(int(buf.numel()) for _, buf in module.named_buffers())
    return {
        "total_trainable": trainable,
        "total_non_trainable": non_trainable,
        "total_buffers": buffer_elems,
        "tied_duplicates_skipped": tied_duplicates_skipped,
        "parameters": rows,
    }


DEFAULT_VARIANTS: tuple[tuple[str, int, bool, bool, bool], ...] = (
    ("d_ff=736 (provisional, bias=T, tied)", 736, True, True, True),
    ("d_ff=736 (use_bias=F, ln_bias=T, tied)", 736, False, True, True),
    ("d_ff=736 (no bias anywhere, tied)", 736, False, False, True),
    ("d_ff=741 (exact ~4.18M, bias=T, tied)", 741, True, True, True),
    ("d_ff=744 (mult of 8, bias=T, tied)", 744, True, True, True),
    ("d_ff=745 (use_bias=F, ln_bias=T, tied)", 745, False, True, True),
    ("d_ff=752 (mult of 16, use_bias=F, tied)", 752, False, True, True),
    ("d_ff=736 (UNTIED comparison)", 736, True, True, False),
)


def build_variant_table(
    base_cfg: PIXIRConfig,
    variants: Sequence[tuple[str, int, bool, bool, bool]] = DEFAULT_VARIANTS,
) -> list[dict[str, Any]]:
    """Compute analytical parameter breakdowns across candidate ``d_ff``/bias variants."""
    results: list[dict[str, Any]] = []
    for label, d_ff, use_bias, ln_bias, tie_emb in variants:
        cfg = replace(
            base_cfg,
            d_ff=d_ff,
            use_bias=use_bias,
            ln_bias=ln_bias,
            tie_embeddings=tie_emb,
        )
        breakdown = cfg.expected_param_breakdown()
        results.append(
            {
                "label": label,
                "config_hash": cfg.config_hash()[:12],
                "d_ff": d_ff,
                "use_bias": use_bias,
                "ln_bias": ln_bias,
                "tie_embeddings": tie_emb,
                **breakdown,
                "kv_512_fp16_mib": (cfg.kv_cache_bytes_per_token(2) * cfg.max_seq_len) / (1024**2),
            }
        )
    return results


def format_variant_table(base_cfg: PIXIRConfig, rows: Sequence[dict[str, Any]]) -> str:
    """Render candidate parameter counts as a Markdown table."""
    lines = [
        f"PIXIR Parameter Audit — Active Config: `{base_cfg.name}` "
        f"(V={base_cfg.vocab_size}, d_model={base_cfg.d_model}, L={base_cfg.n_layers}, "
        f"H={base_cfg.n_heads}, d_head={base_cfg.d_head}, d_ff={base_cfg.d_ff}, "
        f"hash={base_cfg.config_hash()[:12]})",
        "",
        "| Variant | Hash | Tied Emb | Attn/blk | FFN/blk | 2xLN/blk | All Blocks | Final LN | **Total Trainable** | KV@512 FP16 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['label']} | `{r['config_hash']}` | {r['tok_emb']:,} | {r['attn_per_block']:,} | "
            f"{r['ffn_per_block']:,} | {r['ln_per_block']:,} | {r['all_blocks']:,} | "
            f"{r['final_ln']:,} | **{r['total_trainable']:,}** | {r['kv_512_fp16_mib']:.2f} MiB |"
        )
    model = PIXIRModel(base_cfg)
    live = count_module_params(model)
    expected = base_cfg.expected_param_breakdown()["total_trainable"]
    assert live["total_trainable"] == expected, (
        f"Live model param mismatch: {live['total_trainable']} != {expected}"
    )
    lines.append("")
    lines.append(
        f"Live PIXIRModel audit: trainable={live['total_trainable']:,} (matches formula!), "
        f"non_trainable={live['total_non_trainable']:,}, "
        f"buffers={live['total_buffers']:,} (non-persistent RoPE + causal mask), "
        f"tied_skipped={live['tied_duplicates_skipped']}"
    )
    lines.append(
        f"Tying embeddings saves {base_cfg.vocab_size * base_cfg.d_model:,} parameters "
        f"(~{(base_cfg.vocab_size * base_cfg.d_model) / (expected + (base_cfg.vocab_size * base_cfg.d_model if base_cfg.tie_embeddings else 0)) * 100:.1f}% vs untied)."
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count exact PIXIR-4180K parameters.")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    args = parser.parse_args(argv)

    cfg = PIXIRConfig.from_yaml(args.config)
    rows = build_variant_table(cfg)
    print(format_variant_table(cfg, rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
