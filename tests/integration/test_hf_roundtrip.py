"""Integration test for Hugging Face export bundle and exact safetensors reload (Day 17)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import export_hf  # noqa: E402
from pixir.model.config import PIXIRConfig  # noqa: E402
from pixir.model.transformer import PIXIRModel  # noqa: E402
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer  # noqa: E402
from pixir.tokenizer.train_bpe import (  # noqa: E402
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)
from pixir.training.checkpoint import save_checkpoint  # noqa: E402
from pixir.training.optim import build_adamw_optimizer  # noqa: E402


def test_hf_export_bundle_reloads_with_matching_logits_and_tied_weights(tmp_path: Path) -> None:
    torch.manual_seed(42)
    corpus = ["The sun rises in the east.", "History of science shows that inquiry matters."] * 12
    bpe_cfg = BPETrainConfig(vocab_size=320, min_frequency=2, show_progress=False)
    tok_backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(tok_backend, bpe_cfg, tok_dir)

    actual_vocab = tok_backend.get_vocab_size()
    model_cfg = PIXIRConfig(
        name="pixir-hf-test",
        vocab_size=actual_vocab,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
    )
    cfg_yaml = tmp_path / "model.yaml"
    cfg_yaml.write_text(
        f"""
model:
  name: {model_cfg.name}
  vocab_size: {model_cfg.vocab_size}
  d_model: {model_cfg.d_model}
  n_layers: {model_cfg.n_layers}
  n_heads: {model_cfg.n_heads}
  d_ff: {model_cfg.d_ff}
  max_seq_len: {model_cfg.max_seq_len}
  dropout: {model_cfg.dropout}
  rope_theta: 10000.0
  layer_norm_eps: 1.0e-5
  use_bias: true
  ln_bias: true
  tie_embeddings: true
tokenizer:
  vocab_size: {model_cfg.vocab_size}
  bos_token: "<BOS>"
  eos_token: "<EOS>"
  pad_token: "<PAD>"
  unk_token: "<UNK>"
project:
  hf_repo_id: Sudhanshuu/pixir-4180k
  seed: 42
""",
        encoding="utf-8",
    )

    orig_model = PIXIRModel(model_cfg).eval()
    opt = build_adamw_optimizer(orig_model)
    ckpt_path = save_checkpoint(
        tmp_path / "best.pt",
        orig_model,
        opt,
        global_step=42,
        best_val_loss=4.0759,
        extra={"tokens_seen": 1024},
    )

    export_dir = tmp_path / "hf_bundle"
    summary = export_hf.export_hf_bundle(
        config_path=cfg_yaml,
        checkpoint_path=ckpt_path,
        tokenizer_dir=tok_dir,
        output_dir=export_dir,
        version_tag="v0.1-base",
        run_probes=True,
        device="cpu",
    )

    # All 8 required files exist and zero placeholders remain
    for name in export_hf.REQUIRED_EXPORT_FILES:
        assert (export_dir / name).is_file(), f"Missing {name}"

    readme = (export_dir / "README.md").read_text(encoding="utf-8")
    assert "license: mit" in readme
    assert "4.0759" in readme
    assert "58.90" in readme
    assert "<EXACT_COUNT>" not in readme
    assert "<VAL_LOSS>" not in readme
    assert len(summary["probes"]) == 3

    train_meta = json.loads((export_dir / "training_config.json").read_text(encoding="utf-8"))
    assert train_meta["global_step"] == 42
    assert train_meta["tokens_seen"] == 1024

    # Reload model & tokenizer cleanly and confirm tied weights + exact logits (atol=1e-5)
    reloaded = PIXIRModel.load_pretrained_like(export_dir).eval()
    reloaded_tok = PIXIRTokenizer.load(export_dir)
    assert reloaded.tok_emb.weight is reloaded.lm_head.weight

    prompt_ids = reloaded_tok.encode("The sun rises in the")
    x = torch.tensor([prompt_ids], dtype=torch.long)
    with torch.no_grad():
        orig_logits, _ = orig_model(x)
        new_logits, _ = reloaded(x)
    assert torch.allclose(orig_logits, new_logits, atol=1e-5)

    # Generate from reloaded HF bundle
    text = export_hf.sample_continuation(reloaded, reloaded_tok, "The sun rises", max_new_tokens=8, seed=42)
    assert isinstance(text, str) and len(text) > 0


def test_secret_scanner_blocks_mock_hf_token(tmp_path: Path) -> None:
    bad_file = tmp_path / "README.md"
    bad_file.write_text("oops hf_1234567890abcdefghijklmnop", encoding="utf-8")
    with pytest.raises(RuntimeError, match="secret token"):
        export_hf._scan_export_for_secrets(tmp_path)


def test_hf_export_sft_stage_renders_eval_metrics_and_attribution(tmp_path: Path) -> None:
    corpus = ["User: Fix grammar.\nAssistant: I had an apple yesterday."] * 10
    bpe_cfg = BPETrainConfig(vocab_size=320, min_frequency=2, show_progress=False)
    tok_backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(tok_backend, bpe_cfg, tok_dir)
    actual_vocab = tok_backend.get_vocab_size()
    model_cfg = PIXIRConfig(
        name="pixir-sft-export-test",
        vocab_size=actual_vocab,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
    )
    cfg_yaml = tmp_path / "model.yaml"
    cfg_yaml.write_text(
        f"""
model:
  name: {model_cfg.name}
  vocab_size: {model_cfg.vocab_size}
  d_model: {model_cfg.d_model}
  n_layers: {model_cfg.n_layers}
  n_heads: {model_cfg.n_heads}
  d_ff: {model_cfg.d_ff}
  max_seq_len: {model_cfg.max_seq_len}
  dropout: 0.0
  rope_theta: 10000.0
  layer_norm_eps: 1.0e-5
  use_bias: true
  ln_bias: true
  tie_embeddings: true
tokenizer:
  vocab_size: {model_cfg.vocab_size}
  bos_token: "<BOS>"
  eos_token: "<EOS>"
  pad_token: "<PAD>"
  unk_token: "<UNK>"
project:
  hf_repo_id: Sudhanshuu/pixir-4180k
  seed: 42
""",
        encoding="utf-8",
    )
    model = PIXIRModel(model_cfg).eval()
    opt = build_adamw_optimizer(model)
    ckpt_path = save_checkpoint(
        tmp_path / "sft_best.pt",
        model,
        opt,
        global_step=1410,
        best_val_loss=2.7769,
        extra={"tokens_seen": 23084544, "assistant_tokens_seen": 3424490},
    )
    eval_json = tmp_path / "eval_sft.json"
    eval_json.write_text(
        json.dumps(
            {
                "test_loss": {
                    "overall": {"val_loss": 2.7880, "perplexity": 16.25, "tokens": 61739},
                    "by_task_type": {
                        "grammar_correction": {"val_loss": 0.9527, "perplexity": 2.59}
                    },
                },
                "test_generation_eval": {
                    "overall": {
                        "count": 120,
                        "exact_match": 0.0,
                        "normalized_accuracy": 0.0083,
                        "mean_token_f1": 0.5151,
                        "mean_repetition_rate": 0.128,
                        "empty_rate": 0.0,
                    },
                    "by_task_type": {
                        "grammar_correction": {
                            "mean_token_f1": 0.837,
                            "mean_repetition_rate": 0.055,
                        }
                    },
                },
                "grammar_fixtures_eval": {
                    "metrics": {
                        "count": 5,
                        "normalized_accuracy": 0.0,
                        "mean_token_f1": 0.588,
                        "mean_repetition_rate": 0.138,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "hf_sft"
    export_hf.export_hf_bundle(
        config_path=cfg_yaml,
        checkpoint_path=ckpt_path,
        tokenizer_dir=tok_dir,
        output_dir=out_dir,
        version_tag="v0.2-instruct",
        stage="stage2_sft",
        eval_json_path=eval_json,
        run_probes=True,
    )
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "v0.2-instruct" in readme
    assert "2.7880" in readme
    assert "16.25" in readme
    assert "Built with Llama" in readme
    assert "Qwen2.5-72B-Instruct" in readme
    assert "Copy-bias" in readme
    gen_cfg = json.loads((out_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert gen_cfg["penalize_prompt"] is False
    train_meta = json.loads((out_dir / "training_config.json").read_text(encoding="utf-8"))
    assert train_meta["stage"] == "stage2_sft"
    assert train_meta["assistant_tokens_seen"] == 3424490
