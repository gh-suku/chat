"""Unit tests for scripts/analyze_tokens.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_tokens  # noqa: E402
from pixir.tokenizer.corpus import write_corpus_jsonl  # noqa: E402
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer  # noqa: E402
from pixir.tokenizer.train_bpe import (  # noqa: E402
    BPETrainConfig,
    save_tokenizer_artifacts,
    train_bpe_from_iterator,
)


@pytest.fixture()
def tokenizer_dir(tmp_path: Path) -> Path:
    corpus = [
        "Hello world! Fix the grammar: i has a apple.",
        "Explain gravity simply in two sentences.",
        "Café résumé naïve — smart quotes “ok” and emojis 👩‍💻.",
        "Caching reduces redundant compute during decode.",
    ] * 10
    cfg = BPETrainConfig(vocab_size=320, min_frequency=2, show_progress=False)
    tok = train_bpe_from_iterator(corpus, cfg)
    out = tmp_path / "tok"
    save_tokenizer_artifacts(tok, cfg, out)
    return out


def test_compute_text_metrics_normal_and_empty(tokenizer_dir: Path) -> None:
    tok = PIXIRTokenizer.load(tokenizer_dir)

    empty = analyze_tokens.compute_text_metrics(tok, "")
    assert empty["chars"] == 0
    assert empty["words"] == 0
    assert empty["tokens"] == 0
    assert empty["unk_count"] == 0
    assert empty["chars_per_token"] == 0.0
    assert empty["tokens_per_word"] == 0.0
    assert empty["unk_rate"] == 0.0
    assert empty["roundtrip_ok"] is True
    assert empty["pieces"] == []

    sample = "Hello world! 👩‍💻"
    m = analyze_tokens.compute_text_metrics(tok, sample)
    assert m["chars"] == len(sample)
    assert m["words"] == 3
    assert m["tokens"] == len(m["pieces"]) > 0
    assert m["unk_count"] == 0
    assert m["unk_rate"] == 0.0
    assert m["chars_per_token"] == pytest.approx(m["chars"] / m["tokens"])
    assert m["tokens_per_word"] == pytest.approx(m["tokens"] / m["words"])
    assert m["roundtrip_ok"] is True

    with pytest.raises(TypeError):
        analyze_tokens.compute_text_metrics(tok, 123)  # type: ignore[arg-type]


def test_analyze_corpus_ratio_of_sums_and_format_report(tokenizer_dir: Path) -> None:
    tok = PIXIRTokenizer.load(tokenizer_dir)
    suites = {
        "short": ["Hi!"],
        "longer": ["Explain gravity simply in two sentences."],
    }
    report = analyze_tokens.analyze_corpus(tok, suites)
    ov = report["overall"]
    assert ov["samples"] == 2
    assert ov["all_roundtrip_ok"] is True
    assert ov["unk_rate"] == 0.0
    assert ov["chars_per_token"] == pytest.approx(ov["total_chars"] / ov["total_tokens"])
    assert ov["tokens_per_word"] == pytest.approx(ov["total_tokens"] / ov["total_words"])

    formatted = analyze_tokens.format_report(report)
    assert "| short |" in formatted
    assert "| **overall** |" in formatted
    assert "Sample Subword Splits:" in formatted

    with pytest.raises(ValueError, match="must not be empty"):
        analyze_tokens.analyze_corpus(tok, {})


def test_cli_with_jsonl_and_json_out(tokenizer_dir: Path, tmp_path: Path) -> None:
    jsonl_path = tmp_path / "extra.jsonl"
    write_corpus_jsonl(
        [
            "This is the first real document for testing offset skipping.",
            "This is the second real document with enough characters.",
            "This is the third real document with enough characters.",
        ],
        jsonl_path,
    )
    json_out = tmp_path / "report.json"
    rc = analyze_tokens.main(
        [
            "--tokenizer-dir", str(tokenizer_dir),
            "--jsonl-path", str(jsonl_path),
            "--tail-offset", "1",
            "--max-docs", "2",
            "--json-out", str(json_out),
        ]
    )
    assert rc == 0
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert "corpus_sample" in saved["categories"]
    assert saved["categories"]["corpus_sample"]["summary"]["samples"] == 2
    assert saved["overall"]["all_roundtrip_ok"] is True

    with pytest.raises(ValueError, match="--max-docs"):
        analyze_tokens.main(["--tokenizer-dir", str(tokenizer_dir), "--max-docs", "0"])
    with pytest.raises(ValueError, match="--tail-offset"):
        analyze_tokens.main(["--tokenizer-dir", str(tokenizer_dir), "--tail-offset", "-1"])
