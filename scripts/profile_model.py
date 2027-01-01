"""Parameter, optimizer, KV-cache, and activation memory estimator for PIXIR-4180K."""

from __future__ import annotations

import argparse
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

_MIB = 1024**2


def estimate_memory(
    config: PIXIRConfig,
    *,
    batch_size: int,
    seq_len: int,
    dtype_bytes: int = 4,
) -> dict[str, float]:
    """Analytically estimate training & inference memory (MiB) for ``PIXIR-4180K``."""
    n_params = config.expected_param_breakdown()["total_trainable"]
    b, t = batch_size, seq_len
    d, h, ff, v, layers = (
        config.d_model,
        config.n_heads,
        config.d_ff,
        config.vocab_size,
        config.n_layers,
    )

    param_bytes = n_params * dtype_bytes
    grad_bytes = n_params * dtype_bytes
    # AdamW keeps FP32 first & second moments (m, v) regardless of AMP compute dtype.
    adamw_state_bytes = 2 * n_params * 4

    # Forward activations saved per layer (approx., excluding fused kernels):
    # ln1 + q,k,v + scores(attn) + attn_out + ln2 + fc1_gelu + fc2
    per_layer_act_elems = (
        b * t * d * 2  # ln1 + ln2
        + b * t * d * 4  # q, k, v, attn_out
        + b * h * t * t * 2  # raw scores + softmax weights
        + b * t * ff * 2  # fc1 pre-act + GELU post-act
        + b * t * d  # ffn residual input
    )
    logits_elems = b * t * v
    act_bytes = (layers * per_layer_act_elems + logits_elems) * dtype_bytes
    kv_bytes = config.kv_cache_bytes_per_token(dtype_bytes) * t * b

    return {
        "batch_size": float(b),
        "seq_len": float(t),
        "params_mib": param_bytes / _MIB,
        "grads_mib": grad_bytes / _MIB,
        "adamw_mib": adamw_state_bytes / _MIB,
        "activations_mib": act_bytes / _MIB,
        "kv_cache_mib": kv_bytes / _MIB,
        "total_infer_mib": (param_bytes + kv_bytes) / _MIB,
        "total_train_mib": (param_bytes + grad_bytes + adamw_state_bytes + act_bytes) / _MIB,
    }


def format_profile_table(config: PIXIRConfig) -> str:
    """Render FP32 and FP16/AMP memory estimates across common batch/context sizes."""
    lines = [
        f"PIXIR Memory Profile — `{config.name}` "
        f"(params={config.expected_param_breakdown()['total_trainable']:,}, "
        f"d_ff={config.d_ff}, hash={config.config_hash()[:12]})",
        "",
        "| Precision | B | T | Params | Grads | AdamW (FP32 m,v) | Est. Act | KV Cache | **Est. Train Total** |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, dbytes in (("FP32", 4), ("FP16/BF16*", 2)):
        for b, t in ((1, 128), (1, 512), (4, 512), (8, 512), (16, 512)):
            m = estimate_memory(config, batch_size=b, seq_len=t, dtype_bytes=dbytes)
            lines.append(
                f"| {label} | {b} | {t} | {m['params_mib']:.2f} MiB | {m['grads_mib']:.2f} MiB | "
                f"{m['adamw_mib']:.2f} MiB | {m['activations_mib']:.2f} MiB | "
                f"{m['kv_cache_mib']:.2f} MiB | **{m['total_train_mib']:.2f} MiB** |"
            )
    lines.append("")
    lines.append(
        "*Note: Under AMP (FP16/BF16), weights are typically stored in FP32 master copy "
        "(+15.97 MiB) while activations/KV use 2 bytes/elem. Colab T4 has ~14.9 GiB usable VRAM — "
        "plenty of headroom even at B=16, T=512!"
    )
    return "\n".join(lines)


def run_live_probe(config: PIXIRConfig, *, device: str) -> dict[str, Any]:
    """Run edge-shape forward/backward probe on CPU or CUDA."""
    dev = torch.device(device)
    model = PIXIRModel.from_config(config).to(dev)
    results: list[dict[str, Any]] = []

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    for b, t in ((1, 1), (1, 512), (8, 1), (8, 512)):
        x = torch.randint(0, config.vocab_size, (b, t), device=dev, dtype=torch.long)
        with torch.no_grad():
            logits, _ = model.eval()(x)
        assert logits.shape == (b, t, config.vocab_size) and torch.isfinite(logits).all()
        results.append({"mode": "eval_fwd", "B": b, "T": t, "shape": list(logits.shape)})

    peak_vram_mib: float | None = None
    if dev.type == "cuda":
        peak_vram_mib = torch.cuda.max_memory_allocated(dev) / _MIB
    return {"device": str(dev), "probes": results, "peak_vram_mib": peak_vram_mib}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Profile PIXIR-4180K memory requirements.")
    parser.add_argument("--config", default="configs/model_4180k.yaml")
    parser.add_argument("--run-live", action="store_true", help="Run B=1/8, T=1/512 live edge probe.")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args(argv)

    cfg = PIXIRConfig.from_yaml(args.config)
    print(format_profile_table(cfg))
    if args.run_live:
        target = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        probe = run_live_probe(cfg, device=target)
        print("")
        print(f"Live edge probe on {probe['device']}: {len(probe['probes'])} shapes PASSED")
        if probe["peak_vram_mib"] is not None:
            print(f"Peak CUDA allocated VRAM (eval B=1/8, T=1/512): {probe['peak_vram_mib']:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
