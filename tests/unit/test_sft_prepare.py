"""Unit tests for Phase 4 Day 18 SFT curation and split-overlap checker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pixir.training.sft_prepare import (
    ALLOWED_TASK_TYPES,
    REQUIRED_RECORD_KEYS,
    SFTPrepareConfig,
    balance_and_split_sft,
    classify_prompt_task,
    clean_and_dedup_sft_records,
    load_blocked_text_hashes,
    load_option_a_records,
    parse_coedit_rows,
    parse_everyday_conversations_rows,
    parse_oasst2_rows,
    parse_smol_rewrite_rows,
    split_coedit_src,
    validate_sft_record,
    write_sft_splits,
)
from scripts.check_split_overlap import (
    _load_bin_docs,
    check_split_overlaps,
    load_doc_fingerprints,
    main as overlap_main,
)


def _make_record(
    rec_id: str,
    task_type: str = "grammar_correction",
    instruction: str = "Fix the grammar in this sentence.",
    user_input: str = "i has a apple yesterday",
    output: str = "I had an apple yesterday.",
) -> dict[str, str]:
    return {
        "id": rec_id,
        "source": "unit-test",
        "source_license": "apache-2.0",
        "task_type": task_type,
        "instruction": instruction,
        "input": user_input,
        "output": output,
    }


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def test_schema_validation_accepts_valid_and_rejects_bad_records() -> None:
    good = _make_record("ok-1")
    validate_sft_record(good)

    # Empty input is allowed for self-contained prompts.
    good_no_input = _make_record("ok-2", task_type="basic_qa", instruction="What is water?", user_input="", output="Water is H2O.")
    validate_sft_record(good_no_input)

    with pytest.raises(ValueError, match="missing"):
        bad = dict(good)
        del bad["output"]
        validate_sft_record(bad)

    with pytest.raises(ValueError, match="unexpected"):
        bad = dict(good)
        bad["extra"] = "nope"
        validate_sft_record(bad)

    with pytest.raises(ValueError, match="non-empty"):
        validate_sft_record(_make_record("bad-empty", output="   "))

    with pytest.raises(ValueError, match="non-empty"):
        validate_sft_record(_make_record("bad-inst", instruction=""))

    with pytest.raises(ValueError, match="task_type"):
        validate_sft_record(_make_record("bad-task", task_type="code_execution"))


def test_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        SFTPrepareConfig(max_tokens=513)
    with pytest.raises(ValueError, match="val_ratio"):
        SFTPrepareConfig(val_ratio=0.3, test_ratio=0.3)
    with pytest.raises(ValueError, match="Unknown task_type"):
        SFTPrepareConfig(per_task_caps={"unknown": 10})
    with pytest.raises(ValueError, match="seed"):
        SFTPrepareConfig(seed=-1)


def test_coedit_split_and_task_mapping() -> None:
    inst, inp = split_coedit_src(
        "Remove all grammatical errors from this text: She go to school every day.",
        "grammar_correction",
    )
    assert inst == "Remove all grammatical errors from this text."
    assert inp == "She go to school every day."

    from collections import Counter

    c = Counter()
    rows = [
        {"_id": "1", "task": "gec", "src": "Fix grammar: i has a apple.", "tgt": "I have an apple."},
        {"_id": "2", "task": "simplification", "src": "Simplify: The feline consumed nourishment.", "tgt": "The cat ate food."},
        {"_id": "2b", "task": "clarity", "src": "Make clearer: He went store.", "tgt": "He went to the store."},
        {"_id": "3", "task": "paraphrase", "src": "Paraphrase: Nice weather today.", "tgt": "The weather is pleasant today."},
        {"_id": "4", "task": "novel_task", "src": "Plain text without colon", "tgt": "Edited text."},
    ]
    recs = parse_coedit_rows(rows, unmapped_counter=c)
    assert [r["task_type"] for r in recs] == [
        "grammar_correction",
        "sentence_restructuring",
        "sentence_restructuring",
        "rewriting",
        "rewriting",
    ]
    assert dict(c) == {"novel_task": 1}
    assert all(set(r.keys()) == set(REQUIRED_RECORD_KEYS) for r in recs)


def test_oasst2_parser_filters_lang_rank_review_deleted_and_root_only() -> None:
    rows = [
        {
            "message_id": "p1",
            "parent_id": None,
            "role": "prompter",
            "lang": "en",
            "deleted": False,
            "review_result": True,
            "rank": None,
            "text": "Explain why the sky looks blue in simple words.",
        },
        {
            "message_id": "a1-best",
            "parent_id": "p1",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "review_result": True,
            "rank": 0,
            "text": "Sunlight scatters off air molecules, and blue light scatters more.",
        },
        {
            "message_id": "a1-second",
            "parent_id": "p1",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "review_result": True,
            "rank": 1,
            "text": "Worse reply should be skipped.",
        },
        {
            "message_id": "p2-followup",
            "parent_id": "a1-best",
            "role": "prompter",
            "lang": "en",
            "deleted": False,
            "review_result": True,
            "rank": None,
            "text": "Tell me more about that!",
        },
        {
            "message_id": "a2-followup",
            "parent_id": "p2-followup",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "review_result": True,
            "rank": 0,
            "text": "Rayleigh scattering favors shorter wavelengths.",
        },
        {
            "message_id": "p3-es",
            "parent_id": None,
            "role": "prompter",
            "lang": "es",
            "deleted": False,
            "review_result": True,
            "rank": None,
            "text": "Hola mundo",
        },
        {
            "message_id": "a3-es",
            "parent_id": "p3-es",
            "role": "assistant",
            "lang": "es",
            "deleted": False,
            "review_result": True,
            "rank": 0,
            "text": "Hola!",
        },
        {
            "message_id": "p4-draft",
            "parent_id": None,
            "role": "prompter",
            "lang": "en",
            "deleted": False,
            "review_result": True,
            "rank": None,
            "text": "Write an email thanking my mentor for feedback.",
        },
        {
            "message_id": "a4-unreviewed",
            "parent_id": "p4-draft",
            "role": "assistant",
            "lang": "en",
            "deleted": False,
            "review_result": False,
            "rank": 0,
            "text": "Should be skipped.",
        },
    ]
    recs = parse_oasst2_rows(rows, root_only=True)
    assert len(recs) == 1
    assert recs[0]["id"] == "oasst2-a1-best"
    assert recs[0]["task_type"] == "simple_explanation"
    assert classify_prompt_task("Write an email thanking my mentor.") == "message_drafting"


def test_smol_rewrite_and_everyday_parsers_and_loader_split_names() -> None:
    seen_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def fake_loader(*args: object, **kwargs: object) -> list[dict[str, object]]:
        seen_calls.append((args, kwargs))
        name = args[0]
        if name == "grammarly/coedit":
            return [{"_id": "1", "task": "gec", "src": "Fix: he go home", "tgt": "He goes home."}]
        if name == "OpenAssistant/oasst2":
            return []
        if name == "HuggingFaceTB/smoltalk":
            return [
                {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You're an AI assistant for text re-writing. Make it concise.",
                        },
                        {"role": "user", "content": "Hello, I just wanted to say hi to you."},
                        {"role": "assistant", "content": "Hi there!"},
                    ]
                }
            ]
        if name == "HuggingFaceTB/everyday-conversations-llama3.1-2k":
            assert kwargs.get("split") == "train_sft"
            return [
                {
                    "messages": [
                        {"role": "user", "content": "Hi, how are you?"},
                        {"role": "assistant", "content": "I'm doing well, thanks! How can I help?"},
                    ]
                }
            ]
        raise AssertionError(f"Unexpected dataset: {name}")

    cfg = SFTPrepareConfig(include_everyday=True, smol_rewrite_max_scan=5)
    recs, unmapped = load_option_a_records(cfg, dataset_loader=fake_loader)
    assert unmapped == {}
    assert len(recs) == 3
    rw = next(r for r in recs if r["source"] == "HuggingFaceTB/smoltalk:smol-rewrite")
    assert rw["instruction"] == "Make it concise."
    assert rw["task_type"] == "rewriting"
    assert len(parse_smol_rewrite_rows([], max_scan=0)) == 0
    assert len(parse_everyday_conversations_rows([{"messages": [{"role": "user", "content": "only user"}]}])) == 0
    assert any(c[0][0] == "HuggingFaceTB/everyday-conversations-llama3.1-2k" and c[1]["split"] == "train_sft" for c in seen_calls)


def test_clean_dedup_blocked_overlap_and_stratified_split(tmp_path: Path) -> None:
    pretrain_val = _write_jsonl(
        tmp_path / "val.jsonl",
        [{"text": "The planet Mars has two small moons named Phobos and Deimos."}],
    )
    blocked = load_blocked_text_hashes(pretrain_val)

    raw: list[dict[str, object]] = [
        _make_record("dup-a", user_input="he go to work", output="He goes to work."),
        _make_record("dup-b", user_input="HE GO TO WORK", output="He goes to work."),  # exact dup
        _make_record("dup-prompt", user_input="he go to work", output="He went to work."),  # prompt dup
        _make_record(
            "blocked-val",
            task_type="basic_qa",
            instruction="What moons orbit Mars?",
            user_input="",
            output="The planet Mars has two small moons named Phobos and Deimos.",
        ),
        _make_record("empty-out", output="   "),
        _make_record("too-long", output="a" * 3000),
    ]
    # Add 20 distinct records across 2 tasks to test deterministic stratified split.
    for i in range(10):
        raw.append(
            _make_record(
                f"g-{i}",
                task_type="grammar_correction",
                user_input=f"grammar sample number {i} is broken",
                output=f"Grammar sample number {i} is fixed.",
            )
        )
        raw.append(
            _make_record(
                f"q-{i}",
                task_type="basic_qa",
                instruction=f"What is unique science fact number {i}?",
                user_input="",
                output=f"Fact number {i} describes a distinct simple concept.",
            )
        )

    cfg = SFTPrepareConfig(val_ratio=0.1, test_ratio=0.1, seed=42, max_chars_fallback=500)
    cleaned, stats = clean_and_dedup_sft_records(raw, cfg, blocked_hashes=blocked)
    assert stats["dropped_dup_record"] == 1
    assert stats["dropped_dup_prompt"] == 1
    assert stats["dropped_blocked_overlap"] == 1
    assert stats["dropped_invalid"] == 1
    assert stats["dropped_too_long"] == 1
    assert stats["kept_records"] == 21

    tr1, va1, te1 = balance_and_split_sft(cleaned, cfg)
    tr2, va2, te2 = balance_and_split_sft(cleaned, cfg)
    assert tr1 == tr2 and va1 == va2 and te1 == te2
    assert len(va1) >= 2 and len(te1) >= 2

    manifest = write_sft_splits(tr1, va1, te1, tmp_path / "sft_out", cfg=cfg, clean_stats=stats)
    assert manifest["zero_prompt_overlap_verified"] is True
    assert manifest["splits"]["train"]["records"] == len(tr1)
    assert set(manifest["allowed_task_types"]) == set(ALLOWED_TASK_TYPES)


def test_overlap_checker_passes_clean_and_catches_exact_and_ngram_leak(tmp_path: Path) -> None:
    clean_pre_val = _write_jsonl(
        tmp_path / "pre_val.jsonl",
        [{"text": "Photosynthesis converts sunlight into chemical energy inside green plant leaves."}],
    )
    clean_sft_tr = _write_jsonl(
        tmp_path / "sft_train.jsonl",
        [
            _make_record(
                "1",
                instruction="Remove all grammatical errors from this text.",
                user_input="Yesterday she walk to the big library near park.",
                output="Yesterday she walked to the big library near the park.",
            )
        ],
    )
    # Shared boilerplate instruction ("Remove all grammatical errors from this text.") must NOT false-positive.
    clean_sft_te = _write_jsonl(
        tmp_path / "sft_test.jsonl",
        [
            _make_record(
                "2",
                instruction="Remove all grammatical errors from this text.",
                user_input="Tomorrow we goes sailing across the calm blue bay.",
                output="Tomorrow we will go sailing across the calm blue bay.",
            )
        ],
    )

    ok_report = check_split_overlaps(
        {"pre_val": clean_pre_val, "sft_train": clean_sft_tr, "sft_test": clean_sft_te},
        ngram_size=7,
    )
    assert ok_report["passed"] is True
    assert overlap_main(
        [
            "--split",
            f"pre_val={clean_pre_val}",
            "--split",
            f"sft_train={clean_sft_tr}",
            "--split",
            f"sft_test={clean_sft_te}",
            "--ngram-size",
            "7",
        ]
    ) == 0

    # Planted exact duplicate across pre_val and sft_test.
    leaky_exact = _write_jsonl(
        tmp_path / "sft_test_exact.jsonl",
        [
            _make_record(
                "3",
                task_type="basic_qa",
                instruction="Explain plant energy.",
                user_input="",
                output="Photosynthesis converts sunlight into chemical energy inside green plant leaves.",
            )
        ],
    )
    bad_exact = check_split_overlaps(
        {"pre_val": clean_pre_val, "sft_test": leaky_exact},
        ngram_size=8,
    )
    assert bad_exact["passed"] is False
    assert bad_exact["pairs"]["pre_val__vs__sft_test"]["exact_overlaps"] == 1

    # Planted 8-gram substring leak (different full text, shared 8-word sequence).
    leaky_ngram = _write_jsonl(
        tmp_path / "sft_test_ngram.jsonl",
        [
            _make_record(
                "4",
                task_type="simple_explanation",
                instruction="Briefly explain biology.",
                user_input="",
                output="In science class we learned that photosynthesis converts sunlight into chemical energy inside classrooms.",
            )
        ],
    )
    assert overlap_main(
        [
            "--split",
            f"pre_val={clean_pre_val}",
            "--split",
            f"sft_test={leaky_ngram}",
            "--ngram-size",
            "6",
        ]
    ) == 1


def test_tokenizer_length_filter_branch_enforces_max_tokens() -> None:
    class _WhitespaceTok:
        def encode(self, text: str, truncate: bool = False) -> list[int]:
            assert truncate is False
            return list(range(len(text.split())))

    short_rec = _make_record("short", user_input="hi there", output="hello there")
    long_rec = _make_record("long", user_input=" ".join(["word"] * 20), output="ok")
    cfg = SFTPrepareConfig(max_tokens=16)
    kept, stats = clean_and_dedup_sft_records(
        [short_rec, long_rec],
        cfg,
        tokenizer=_WhitespaceTok(),  # type: ignore[arg-type]
    )
    assert [r["id"] for r in kept] == ["short"]
    assert stats["dropped_too_long"] == 1


def test_component_grouped_split_prevents_coedit_cross_split_exact_leaks(tmp_path: Path) -> None:
    """Regression test: rows sharing input, output, or A.output == B.input stay in one split."""
    shared_inp = "i see that myself and still don't believe it!"
    shared_mid = "I'm seeing it with my own eyes and I still don't believe it!"
    rows: list[dict[str, str]] = [
        # Same input with two different instructions (grammar vs paraphrase)
        _make_record("fam-1", "grammar_correction", "Fix grammar.", shared_inp, "I see that myself and still do not believe it!"),
        _make_record("fam-2", "rewriting", "Paraphrase this.", shared_inp, shared_mid),
        # Cross-field chain: fam-2.output == fam-3.input
        _make_record("fam-3", "sentence_restructuring", "Simplify this.", shared_mid, "I saw it myself and do not believe it."),
    ]
    # Add 25 unrelated records with generic "Yes." output -> oversized component goes to train.
    for i in range(25):
        rows.append(
            _make_record(
                f"yes-{i}",
                "basic_qa",
                f"Is unique statement number {i} true in this fixture?",
                "",
                "Yes.",
            )
        )
    # Add 30 distinct normal rows so val/test both populate cleanly.
    for i in range(30):
        rows.append(
            _make_record(
                f"norm-{i}",
                "grammar_correction",
                "Fix the grammar.",
                f"unique broken sentence identifier alpha {i} goes here",
                f"Unique fixed sentence identifier alpha {i} goes here.",
            )
        )

    cfg = SFTPrepareConfig(val_ratio=0.1, test_ratio=0.1, seed=7)
    cleaned, _ = clean_and_dedup_sft_records(rows, cfg)
    tr, va, te = balance_and_split_sft(cleaned, cfg)
    assert tr and va and te

    # All three family records must land in the exact same split.
    locs = {
        name: {r["id"] for r in split if r["id"].startswith("fam-")}
        for name, split in (("train", tr), ("val", va), ("test", te))
    }
    assert any(ids == {"fam-1", "fam-2", "fam-3"} for ids in locs.values())

    # Oversized "Yes." cluster stays entirely inside train.
    assert sum(1 for r in tr if r["output"] == "Yes.") == 25
    assert sum(1 for r in va if r["output"] == "Yes.") == 0
    assert sum(1 for r in te if r["output"] == "Yes.") == 0

    # End-to-end check_split_overlap reports zero exact overlaps on every pair.
    p_tr = _write_jsonl(tmp_path / "tr.jsonl", tr)
    p_va = _write_jsonl(tmp_path / "va.jsonl", va)
    p_te = _write_jsonl(tmp_path / "te.jsonl", te)
    report = check_split_overlaps({"train": p_tr, "val": p_va, "test": p_te}, ngram_size=8)
    for pair in report["pairs"].values():
        assert pair["exact_overlaps"] == 0


def test_overlap_checker_ngram_samples_and_bin_loader(tmp_path: Path) -> None:
    import numpy as np

    from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
    from pixir.tokenizer.train_bpe import BPETrainConfig, save_tokenizer_artifacts, train_bpe_from_iterator

    tok_dir = tmp_path / "tok"
    corpus = ["Photosynthesis converts sunlight into chemical energy inside plant leaves."] * 5
    bpe_cfg = BPETrainConfig(vocab_size=264, min_frequency=1)
    backend = train_bpe_from_iterator(corpus, bpe_cfg)
    save_tokenizer_artifacts(backend, bpe_cfg, tok_dir)
    tok = PIXIRTokenizer.load(tok_dir)

    doc1 = "Photosynthesis converts sunlight into chemical energy inside plant leaves."
    doc2 = "Ocean currents distribute thermal energy around the entire planet."
    ids = tok.encode(doc1, add_eos=True) + tok.encode(doc2, add_eos=True)
    bin_path = tmp_path / "val.bin"
    np.asarray(ids, dtype=np.uint16).tofile(bin_path)

    decoded = _load_bin_docs(bin_path, tok_dir)
    assert len(decoded) == 2
    assert "Photosynthesis" in decoded[0]

    extra = {"pre_val_bin": load_doc_fingerprints(decoded, label=str(bin_path), ngram_size=6)}
    sft_path = _write_jsonl(
        tmp_path / "sft.jsonl",
        [
            _make_record(
                "n1",
                "simple_explanation",
                "Explain biology.",
                "",
                "In school we learn photosynthesis converts sunlight into chemical energy quickly.",
            )
        ],
    )
    report = check_split_overlaps({"sft": sft_path}, ngram_size=6, extra_fingerprints=extra)
    pair = report["pairs"]["sft__vs__pre_val_bin"]
    assert pair["passed"] is False
    assert pair["ngram_overlaps"] >= 1
    assert any("photosynthesis converts sunlight into chemical energy" in s for s in pair["sample_ngram_matches"])


def test_everyday_conversations_reserved_in_basic_qa_cap() -> None:
    rows: list[dict[str, str]] = []
    for i in range(10):
        rows.append(
            {
                "id": f"oasst-{i}",
                "source": "OpenAssistant/oasst2",
                "source_license": "apache-2.0",
                "task_type": "basic_qa",
                "instruction": f"General QA prompt number {i}?",
                "input": "",
                "output": f"Answer to prompt number {i} is clear.",
            }
        )
    for i in range(4):
        rows.append(
            {
                "id": f"ev-{i}",
                "source": "HuggingFaceTB/everyday-conversations-llama3.1-2k",
                "source_license": "apache-2.0",
                "task_type": "basic_qa",
                "instruction": f"Hi there, casual greeting number {i}!",
                "input": "",
                "output": f"Hello back, happy to help with number {i}!",
            }
        )
    cfg = SFTPrepareConfig(val_ratio=0.1, test_ratio=0.1, seed=42, per_task_caps={**SFTPrepareConfig().per_task_caps, "basic_qa": 6})
    tr, va, te = balance_and_split_sft(rows, cfg)
    kept = tr + va + te
    assert len(kept) == 6
    assert sum(1 for r in kept if r["source"] == "HuggingFaceTB/everyday-conversations-llama3.1-2k") == 4
