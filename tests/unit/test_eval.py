"""Unit tests for validation loss, perplexity, greedy sample logger, and pretrain notebook."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)
from pixir.training.eval import evaluate_model, generate_greedy_sample

REPO_ROOT = Path(__file__).resolve().parents[2]
PRETRAIN_NOTEBOOK = REPO_ROOT / "notebooks" / "01_pretrain_colab.ipynb"


def _tiny_model(vocab_size: int = 300) -> PIXIRModel:
    cfg = PIXIRConfig(
        name="pixir-eval-test",
        vocab_size=vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
    )
    return PIXIRModel(cfg)


@pytest.fixture()
def mini_tokenizer(tmp_path: Path) -> PIXIRTokenizer:
    corpus = ["The sun rises in the east every morning.", "Hello world!"] * 12
    cfg = BPETrainConfig(vocab_size=300, min_frequency=2, show_progress=False)
    tok = train_bpe_from_iterator(corpus, cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(tok, cfg, tok_dir)
    return PIXIRTokenizer.load(tok_dir)


def test_evaluate_model_exact_weighted_loss_perplexity_and_no_mutation() -> None:
    torch.manual_seed(42)
    model = _tiny_model(vocab_size=64)
    model.train()  # start in train mode — must be restored!
    before_params = {k: v.detach().clone() for k, v in model.named_parameters()}

    x1 = torch.randint(0, 64, (2, 8), dtype=torch.long)
    y1 = torch.randint(0, 64, (2, 8), dtype=torch.long)
    x2 = torch.randint(0, 64, (1, 8), dtype=torch.long)
    y2 = torch.randint(0, 64, (1, 8), dtype=torch.long)
    y2[:, :4] = -100  # mask 4 tokens to verify token-weighted average!

    # Reference loss using eval mode explicitly
    model.eval()
    with torch.no_grad():
        l1, _ = model(x1)
        l2, _ = model(x2)
        sum1 = F.cross_entropy(l1.reshape(-1, 64), y1.reshape(-1), reduction="sum").item()
        sum2 = F.cross_entropy(l2.reshape(-1, 64), y2.reshape(-1), ignore_index=-100, reduction="sum").item()
    expected_loss = (sum1 + sum2) / (16 + 4)

    model.train()
    metrics = evaluate_model(model, [(x1, y1), (x2, y2)])
    assert model.training is True  # restored!
    assert metrics["val_loss"] == pytest.approx(expected_loss, abs=1e-6)
    assert metrics["perplexity"] == pytest.approx(math.exp(expected_loss), abs=1e-5)
    assert metrics["tokens"] == 20.0
    assert metrics["batches"] == 2.0

    # Verify zero weight mutation & zero gradients created
    for name, param in model.named_parameters():
        assert torch.equal(param, before_params[name])
        assert param.grad is None

    # Starting in eval mode stays in eval mode
    model.eval()
    limited = evaluate_model(model, [(x1, y1), (x2, y2)], max_batches=1)
    assert model.training is False
    assert limited["batches"] == 1.0


def test_evaluate_model_empty_and_restores_mode_on_error() -> None:
    model = _tiny_model(vocab_size=64)
    model.train()
    with pytest.raises(ValueError, match="zero valid target tokens"):
        evaluate_model(model, [])
    assert model.training is True

    with pytest.raises(ValueError, match="max_batches"):
        evaluate_model(model, [], max_batches=0)


def test_generate_greedy_sample_empty_prompt_eos_and_deterministic(
    mini_tokenizer: PIXIRTokenizer,
) -> None:
    torch.manual_seed(42)
    model = _tiny_model(vocab_size=mini_tokenizer.vocab_size)
    model.train()

    # Empty prompt works cleanly (seeds with <BOS>) and restores train mode.
    s1 = generate_greedy_sample(model, mini_tokenizer, "", max_new_tokens=6)
    s2 = generate_greedy_sample(model, mini_tokenizer, "", max_new_tokens=6)
    assert model.training is True
    assert isinstance(s1, str)
    assert s1 == s2

    # Long prompt exceeding max_seq_len=32 stays safe via sliding tail.
    long_prompt = "The sun rises in the east. " * 20
    s_long = generate_greedy_sample(model, mini_tokenizer, long_prompt, max_new_tokens=4)
    assert isinstance(s_long, str)

    # Zero new tokens returns decoded prompt only.
    assert generate_greedy_sample(model, mini_tokenizer, "Hello world!", max_new_tokens=0) == "Hello world!"

    with pytest.raises(ValueError, match="max_new_tokens"):
        generate_greedy_sample(model, mini_tokenizer, "Hi", max_new_tokens=-1)


def test_pretrain_colab_notebook_valid_json_and_ast() -> None:
    nb = json.loads(PRETRAIN_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        ast.parse("".join(cell["source"]), filename=cell["id"])
    full_src = "\n".join("".join(c["source"]) for c in code_cells)
    assert "pretrain_fineweb_v1" in full_src
    assert "--resume" in full_src and "--stop-after-steps" in full_src
