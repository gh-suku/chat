"""Unit tests for Phase 4 Day 21 Stage 3 task evaluation metrics and probes."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pixir.model.config import PIXIRConfig
from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.tokenizer.train_bpe import (
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)
from pixir.training.task_eval import (
    compute_exact_match_accuracy,
    compute_mean_repetition_rate,
    compute_repetition_rate,
    compute_token_f1,
    evaluate_sft_test_loss,
    evaluate_task_predictions,
    generate_reply,
)


def _tiny_tok(tmp_path: Path) -> PIXIRTokenizer:
    corpus = ["User: Fix grammar.\nAssistant: I had an apple yesterday."] * 10
    bpe_cfg = BPETrainConfig(vocab_size=280, min_frequency=1)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    return PIXIRTokenizer.load(tok_dir)


def test_perfect_wrong_and_normalized_accuracy_scores() -> None:
    refs = ["I had an apple yesterday.", "She doesn't like rain."]
    perfect = ["I had an apple yesterday.", "She doesn't like rain."]
    norm_match = ["i had an apple yesterday", "she doesn't like rain"]
    wrong = ["completely different text", "another wrong reply"]

    assert compute_exact_match_accuracy(perfect, refs, normalize=False) == pytest.approx(1.0)
    assert compute_exact_match_accuracy(norm_match, refs, normalize=False) == pytest.approx(0.0)
    assert compute_exact_match_accuracy(norm_match, refs, normalize=True) == pytest.approx(1.0)
    assert compute_exact_match_accuracy(wrong, refs, normalize=True) == pytest.approx(0.0)

    assert compute_token_f1("I had an apple", "I had an apple.") == pytest.approx(1.0)
    assert compute_token_f1("apple orange", "apple banana") == pytest.approx(0.5)
    assert compute_token_f1("", "nonempty") == pytest.approx(0.0)
    assert compute_token_f1("", "") == pytest.approx(1.0)

    with pytest.raises(ValueError, match="equal length"):
        compute_exact_match_accuracy(["only one"], refs)


def test_repetition_rate_exact_formula() -> None:
    # 8 words -> 5 4-grams: (a b c d), (b c d a), (c d a b), (d a b c), (a b c d) -> 1 dup / 5 = 0.2
    assert compute_repetition_rate("a b c d a b c d", n=4) == pytest.approx(0.2)
    # No repeated 4-grams -> 0.0
    assert compute_repetition_rate("one two three four five six", n=4) == pytest.approx(0.0)
    # Shorter than n -> 0.0
    assert compute_repetition_rate("hi there", n=4) == pytest.approx(0.0)
    # Heavy loop: 6 identical words -> 3 4-grams, 1 unique -> 2/3
    assert compute_repetition_rate("go go go go go go", n=4) == pytest.approx(2.0 / 3.0)
    assert compute_mean_repetition_rate(["a b c d a b c d", "one two three four five"], n=4) == pytest.approx(0.1)


def test_evaluate_task_predictions_overall_and_per_task() -> None:
    records = [
        {"task_type": "grammar_correction", "output": "I had an apple."},
        {"task_type": "grammar_correction", "output": "He goes home."},
        {"task_type": "rewriting", "output": "Could you please share the file?"},
    ]
    preds = [
        "i had an apple",                  # normalized hit, raw miss
        "the the the the the the",         # wrong + repetitive
        "",                                # empty
    ]
    report = evaluate_task_predictions(records, preds, ngram_n=4)
    assert report["overall"]["count"] == pytest.approx(3.0)
    assert report["overall"]["exact_match"] == pytest.approx(0.0)
    assert report["overall"]["normalized_accuracy"] == pytest.approx(1.0 / 3.0)
    assert report["overall"]["empty_rate"] == pytest.approx(1.0 / 3.0)
    assert report["by_task_type"]["grammar_correction"]["normalized_accuracy"] == pytest.approx(0.5)
    assert report["by_task_type"]["rewriting"]["empty_rate"] == pytest.approx(1.0)
    assert report["by_task_type"]["grammar_correction"]["mean_repetition_rate"] == pytest.approx((0.0 + 2.0 / 3.0) / 2.0)


def test_generate_reply_and_test_loss_restore_train_mode(tmp_path: Path) -> None:
    tok = _tiny_tok(tmp_path)
    cfg = PIXIRConfig(
        vocab_size=tok.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
    )
    model = PIXIRModel.from_config(cfg)
    model.train()

    out = generate_reply(
        model,
        tok,
        "Fix grammar.",
        "i has apple",
        max_new_tokens=6,
        temperature=0.0,
        repetition_penalty=1.15,
        penalize_prompt=False,
    )
    assert isinstance(out, str)
    assert model.training is True

    # Verify greedy determinism
    out2 = generate_reply(
        model,
        tok,
        "Fix grammar.",
        "i has apple",
        max_new_tokens=6,
        temperature=0.0,
        repetition_penalty=1.15,
        penalize_prompt=False,
    )
    assert out == out2

    loss_report = evaluate_sft_test_loss(
        model,
        [
            {"task_type": "grammar_correction", "instruction": "Fix.", "input": "he go", "output": "He goes."},
            {"task_type": "basic_qa", "instruction": "Hi?", "input": "", "output": "Hello!"},
        ],
        tok,
        max_seq_len=32,
        batch_size=2,
    )
    assert loss_report["overall"]["val_loss"] > 0.0
    assert set(loss_report["by_task_type"].keys()) == {"basic_qa", "grammar_correction"}
    assert model.training is True
