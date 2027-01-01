"""Unit tests for Phase 4 Day 19 chat template and assistant-only loss masking."""

from __future__ import annotations

import json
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
from pixir.training.chat_format import (
    ASSISTANT_MARKER,
    format_assistant_segment,
    format_chat_messages,
    format_conversation,
    format_prompt,
    format_prompt_prefix,
    parse_assistant_reply,
)
from pixir.training.sft_dataset import (
    IGNORE_INDEX,
    SFTDataset,
    encode_sft_example,
)


def _build_tiny_tokenizer(tmp_path: Path) -> PIXIRTokenizer:
    corpus = [
        "User: Fix the grammar: i has a apple yesterday.\nAssistant: I had an apple yesterday.",
        "User: Explain why the sky is blue.\nAssistant: Air molecules scatter blue sunlight more.",
        "User: Rewrite politely: send the file now.\nAssistant: Could you please share the file?",
        "Hello world, this is a compact byte level BPE tokenizer fixture for testing.",
    ] * 12
    bpe_cfg = BPETrainConfig(vocab_size=320, min_frequency=1)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    tok_dir = tmp_path / "tok"
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    return PIXIRTokenizer.load(tok_dir)


def test_chat_template_round_trip_and_parsing() -> None:
    inst = "Fix the grammar."
    inp = "i has a apple"
    out = "I have an apple."

    prompt = format_prompt(inst, inp)
    assert prompt == "User: Fix the grammar.\ni has a apple\nAssistant: "
    assert format_prompt_prefix(inst, "") == "User: Fix the grammar.\nAssistant:"

    full = format_conversation(inst, inp, out, include_specials=True)
    assert full == "<BOS>User: Fix the grammar.\ni has a apple\nAssistant: I have an apple.<EOS>"
    assert parse_assistant_reply(full) == out
    assert parse_assistant_reply("<BOS>User: Hi\nAssistant: Hello!<EOS> extra trailing") == "Hello!"
    assert parse_assistant_reply("Assistant: Short reply") == "Short reply"

    with pytest.raises(ValueError, match="Missing assistant marker"):
        parse_assistant_reply("No marker here", strict=True)
    with pytest.raises(ValueError, match="non-empty"):
        format_prompt("   ")
    with pytest.raises(ValueError, match="non-empty"):
        format_assistant_segment("")

    multi = format_chat_messages(
        [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}],
        add_generation_prompt=True,
    )
    assert multi == "System: Be brief.\nUser: Hi\nAssistant: "


def test_assistant_only_loss_mask_exact_boundaries_and_eos_unmasked(tmp_path: Path) -> None:
    tok = _build_tiny_tokenizer(tmp_path)
    inst = "Fix the grammar."
    inp = "i has a apple"
    out = "I have an apple."

    max_seq_len = 64
    enc = encode_sft_example(inst, inp, out, tok, max_seq_len=max_seq_len)
    x = enc["input_ids"]
    y = enc["labels"]
    prompt_len = enc["prompt_len"]
    assistant_len = enc["assistant_len"]
    eos_idx = enc["eos_label_idx"]

    assert len(x) == max_seq_len
    assert len(y) == max_seq_len
    assert enc["truncated_prompt"] is False

    # Verify BPE boundary concatenation matches encoding full string.
    expected_prompt = [tok.bos_token_id, *tok.encode(format_prompt_prefix(inst, inp))]
    expected_assistant = [*tok.encode(format_assistant_segment(out)), tok.eos_token_id]
    assert prompt_len == len(expected_prompt)
    assert assistant_len == len(expected_assistant)
    assert x[:prompt_len] == expected_prompt
    assert x[prompt_len : prompt_len + assistant_len - 1] == expected_assistant[:-1]

    # Exact token-by-token mask audit:
    # 1. All prompt-prediction slots (0 .. prompt_len - 2) are -100.
    assert all(tok_y == IGNORE_INDEX for tok_y in y[: prompt_len - 1])
    # 2. First unmasked label is assistant token 0 (predicted from last prompt token).
    assert y[prompt_len - 1] == expected_assistant[0]
    # 3. Every assistant token up to and including <EOS> is NOT masked.
    active = y[prompt_len - 1 : eos_idx + 1]
    assert active == expected_assistant
    assert all(tok_y != IGNORE_INDEX for tok_y in active)
    assert y[eos_idx] == tok.eos_token_id
    # 4. Every position after <EOS> is masked to -100 (padding).
    assert all(tok_y == IGNORE_INDEX for tok_y in y[eos_idx + 1 :])
    # 5. Unmasked token count equals assistant_len (content + <EOS>).
    assert sum(1 for tok_y in y if tok_y != IGNORE_INDEX) == assistant_len

    # Verify loss strictly averages over unmasked assistant + <EOS> tokens only.
    cfg = PIXIRConfig(
        vocab_size=tok.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=max_seq_len,
        dropout=0.0,
    )
    model = PIXIRModel.from_config(cfg)
    bx = torch.tensor([x], dtype=torch.long)
    by = torch.tensor([y], dtype=torch.long)
    logits, model_loss = model(bx, targets=by, ignore_index=IGNORE_INDEX)
    assert model_loss is not None
    manual_loss = F.cross_entropy(
        logits[0, prompt_len - 1 : eos_idx + 1, :],
        by[0, prompt_len - 1 : eos_idx + 1],
    )
    assert torch.allclose(model_loss, manual_loss, atol=1e-6)


def test_long_prompt_truncation_preserves_assistant_target_and_marker(tmp_path: Path) -> None:
    tok = _build_tiny_tokenizer(tmp_path)
    long_input = " ".join(["apple"] * 120)
    out = "Fixed sentence."

    max_seq_len = 40
    enc = encode_sft_example("Fix grammar.", long_input, out, tok, max_seq_len=max_seq_len)
    assert enc["truncated_prompt"] is True
    assert len(enc["input_ids"]) == max_seq_len
    assert len(enc["labels"]) == max_seq_len
    assert enc["input_ids"][0] == tok.bos_token_id

    # Assistant delimiter immediately precedes assistant target.
    marker_ids = tok.encode(ASSISTANT_MARKER)
    prompt_len = enc["prompt_len"]
    assert enc["input_ids"][prompt_len - len(marker_ids) : prompt_len] == marker_ids

    # Full assistant target + <EOS> preserved intact and unmasked!
    expected_assistant = [*tok.encode(format_assistant_segment(out)), tok.eos_token_id]
    active = [t for t in enc["labels"] if t != IGNORE_INDEX]
    assert active == expected_assistant
    assert enc["labels"][enc["eos_label_idx"]] == tok.eos_token_id

    # Assistant target alone longer than max_seq_len MUST raise (never silently drop).
    too_long_out = " ".join(["sentence"] * 100)
    with pytest.raises(ValueError, match="refusing to silently truncate target"):
        encode_sft_example("Explain.", "", too_long_out, tok, max_seq_len=24)


def test_sft_dataset_jsonl_and_drop_policy(tmp_path: Path) -> None:
    tok = _build_tiny_tokenizer(tmp_path)
    rows = [
        {"instruction": "Hi", "input": "", "output": "Hello!"},
        {"instruction": "Explain.", "input": "", "output": " ".join(["long"] * 100)},
    ]
    jsonl_path = tmp_path / "sft.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds = SFTDataset.from_jsonl(jsonl_path, tok, max_seq_len=32, overflow_policy="drop")
    assert len(ds) == 1
    assert ds.stats["dropped_overflow"] == 1
    assert ds.stats["kept_records"] == 1
    x, y = ds[0]
    assert x.shape == (32,) and y.shape == (32,)
    assert x.dtype == torch.long and y.dtype == torch.long
    assert (y != IGNORE_INDEX).sum().item() == ds.stats["assistant_tokens"]

    with pytest.raises(ValueError, match="refusing to silently truncate target"):
        SFTDataset.from_jsonl(jsonl_path, tok, max_seq_len=32, overflow_policy="truncate_prompt")
