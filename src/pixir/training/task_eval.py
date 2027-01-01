"""Stage 3 evaluation metrics and task probes for instruction-tuned PIXIR models."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pixir.model.transformer import PIXIRModel
from pixir.tokenizer.pixir_tokenizer import PIXIRTokenizer
from pixir.training.chat_format import format_prompt_prefix, parse_assistant_reply
from pixir.training.eval import evaluate_model
from pixir.training.sft_dataset import IGNORE_INDEX, SFTDataset
from pixir.utils.seed import set_seed

_WORD_RE = re.compile(r"[a-z0-9']+")

DEFAULT_GRAMMAR_FIXTURES: tuple[dict[str, str], ...] = (
    {
        "task_type": "grammar_correction",
        "instruction": "Fix the grammar and spelling in this text.",
        "input": "i has a apple yesterday",
        "output": "I had an apple yesterday.",
    },
    {
        "task_type": "grammar_correction",
        "instruction": "Fix the grammar and spelling in this text.",
        "input": "She don't likes to walks in the rain.",
        "output": "She doesn't like to walk in the rain.",
    },
    {
        "task_type": "grammar_correction",
        "instruction": "Fix the grammar and spelling in this text.",
        "input": "He go to school every days by bus.",
        "output": "He goes to school every day by bus.",
    },
    {
        "task_type": "grammar_correction",
        "instruction": "Fix the grammar and spelling in this text.",
        "input": "Their going too there house later.",
        "output": "They're going to their house later.",
    },
    {
        "task_type": "grammar_correction",
        "instruction": "Fix the grammar and spelling in this text.",
        "input": "We was happy because the movie were good.",
        "output": "We were happy because the movie was good.",
    },
)

DEFAULT_UNSEEN_PROBES: tuple[dict[str, str], ...] = (
    {
        "task_type": "grammar_correction",
        "instruction": "Fix the grammar and spelling in this text.",
        "input": "Yesterday my brother buyed three new book at the shop.",
    },
    {
        "task_type": "sentence_restructuring",
        "instruction": "Simplify this sentence so it is easier to read.",
        "input": "The implementation of the policy facilitated a significant enhancement in operational efficiency.",
    },
    {
        "task_type": "rewriting",
        "instruction": "Rewrite this text to sound more polite.",
        "input": "Send me the report right now.",
    },
    {
        "task_type": "message_drafting",
        "instruction": "Write a short thank-you note to a colleague for helping with a presentation.",
        "input": "",
    },
    {
        "task_type": "simple_explanation",
        "instruction": "Explain in simple words why the sky looks blue.",
        "input": "",
    },
    {
        "task_type": "basic_qa",
        "instruction": "What is photosynthesis?",
        "input": "",
    },
)


def normalize_for_match(text: str) -> str:
    """Normalize text for case/punctuation/whitespace-insensitive task comparison."""
    norm = unicodedata.normalize("NFC", text).lower()
    return " ".join(_WORD_RE.findall(norm))


def compute_exact_match_accuracy(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    normalize: bool = True,
) -> float:
    """Compute exact-match fraction in ``[0.0, 1.0]`` across paired sequences."""
    if not predictions or len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references ({len(references)}) "
            "must be non-empty and equal length."
        )
    hits = 0
    for pred, ref in zip(predictions, references):
        if normalize:
            hits += int(normalize_for_match(pred) == normalize_for_match(ref))
        else:
            hits += int(pred.strip() == ref.strip())
    return hits / float(len(predictions))


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-words F1 over normalized word tokens in ``[0.0, 1.0]``."""
    pred_toks = _WORD_RE.findall(unicodedata.normalize("NFC", prediction).lower())
    ref_toks = _WORD_RE.findall(unicodedata.normalize("NFC", reference).lower())
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / float(len(pred_toks))
    recall = num_same / float(len(ref_toks))
    return (2.0 * precision * recall) / (precision + recall)


def compute_repetition_rate(text: str, *, n: int = 4) -> float:
    """Compute duplicate word n-gram ratio: ``(total - unique) / total``."""
    if isinstance(n, bool) or n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}.")
    tokens = _WORD_RE.findall(unicodedata.normalize("NFC", text).lower())
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    total = len(ngrams)
    unique = len(set(ngrams))
    return (total - unique) / float(total)


def compute_mean_repetition_rate(texts: Sequence[str], *, n: int = 4) -> float:
    """Average duplicate word n-gram ratio across a sequence of generated texts."""
    if not texts:
        raise ValueError("texts must be non-empty.")
    return sum(compute_repetition_rate(t, n=n) for t in texts) / float(len(texts))


def generate_reply(
    model: PIXIRModel,
    tokenizer: PIXIRTokenizer,
    instruction: str,
    user_input: str = "",
    *,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    penalize_prompt: bool = False,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> str:
    """Generate a single-turn instruction reply using greedy (default) or sampled decode.

    By default ``penalize_prompt=False`` so repetition penalty applies only to
    already-generated assistant tokens and never discourages copying valid words
    from the input during grammar correction, simplification, or rewriting.
    """
    if isinstance(max_new_tokens, bool) or max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens!r}.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature!r}.")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p!r}.")
    if repetition_penalty < 1.0:
        raise ValueError(f"repetition_penalty must be >= 1.0, got {repetition_penalty!r}.")
    if max_new_tokens == 0:
        return ""

    if temperature > 0.0:
        set_seed(seed)
    dev = torch.device(device)
    max_ctx = model.config.max_seq_len
    prompt_str = format_prompt_prefix(instruction, user_input)
    ids = [tokenizer.bos_token_id, *tokenizer.encode(prompt_str, max_length=max_ctx - 1, truncate=True)]
    generated: list[int] = []
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                ctx = torch.tensor([ids[-max_ctx:]], dtype=torch.long, device=dev)
                logits, _ = model(ctx)
                next_logits = logits[0, -1, :].float()
                if repetition_penalty > 1.0:
                    seen_pool = ids if penalize_prompt else generated
                    for seen_id in set(seen_pool):
                        if next_logits[seen_id] > 0:
                            next_logits[seen_id] /= repetition_penalty
                        else:
                            next_logits[seen_id] *= repetition_penalty
                if temperature == 0.0:
                    next_id = int(torch.argmax(next_logits).item())
                else:
                    probs = F.softmax(next_logits / temperature, dim=-1)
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
                generated.append(next_id)
    finally:
        model.train(was_training)

    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    return parse_assistant_reply(decoded, bos_token=tokenizer.bos_token, eos_token=tokenizer.eos_token)


def evaluate_task_predictions(
    records: Sequence[Mapping[str, Any]],
    predictions: Sequence[str],
    *,
    ngram_n: int = 4,
) -> dict[str, Any]:
    """Compute overall and per-``task_type`` accuracy, token F1, repetition, and empty rates."""
    if not records or len(records) != len(predictions):
        raise ValueError(
            f"records ({len(records)}) and predictions ({len(predictions)}) "
            "must be non-empty and equal length."
        )

    def _summarize(recs: Sequence[Mapping[str, Any]], preds: Sequence[str]) -> dict[str, float]:
        refs = [str(r["output"]) for r in recs]
        n = float(len(recs))
        exact_raw = compute_exact_match_accuracy(preds, refs, normalize=False)
        exact_norm = compute_exact_match_accuracy(preds, refs, normalize=True)
        mean_f1 = sum(compute_token_f1(p, r) for p, r in zip(preds, refs)) / n
        mean_rep = compute_mean_repetition_rate(preds, n=ngram_n)
        empty_rate = sum(1 for p in preds if not p.strip()) / n
        return {
            "count": float(len(recs)),
            "exact_match": exact_raw,
            "normalized_accuracy": exact_norm,
            "mean_token_f1": mean_f1,
            "mean_repetition_rate": mean_rep,
            "empty_rate": empty_rate,
        }

    grouped_recs: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    grouped_preds: dict[str, list[str]] = defaultdict(list)
    for rec, pred in zip(records, predictions):
        task = str(rec.get("task_type", "unknown"))
        grouped_recs[task].append(rec)
        grouped_preds[task].append(pred)

    return {
        "overall": _summarize(records, predictions),
        "by_task_type": {
            task: _summarize(grouped_recs[task], grouped_preds[task])
            for task in sorted(grouped_recs.keys())
        },
        "ngram_n": ngram_n,
    }


def evaluate_sft_test_loss(
    model: PIXIRModel,
    records: Sequence[Mapping[str, Any]],
    tokenizer: PIXIRTokenizer,
    *,
    max_seq_len: int = 512,
    batch_size: int = 16,
    device: str | torch.device = "cpu",
    autocast_dtype: torch.dtype | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, Any]:
    """Compute overall and per-``task_type`` held-out test loss & perplexity."""
    if not records:
        raise ValueError("records must be non-empty.")

    overall_ds = SFTDataset(records, tokenizer, max_seq_len=max_seq_len, overflow_policy="drop")
    overall_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        overall_ds, batch_size=batch_size, shuffle=False
    )
    overall = evaluate_model(
        model,
        overall_loader,
        device=device,
        autocast_dtype=autocast_dtype,
        ignore_index=ignore_index,
    )

    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[str(rec.get("task_type", "unknown"))].append(rec)

    per_task: dict[str, dict[str, float]] = {}
    for task in sorted(by_task.keys()):
        try:
            task_ds = SFTDataset(by_task[task], tokenizer, max_seq_len=max_seq_len, overflow_policy="drop")
        except ValueError:
            continue
        loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
            task_ds, batch_size=min(batch_size, len(task_ds)), shuffle=False
        )
        per_task[task] = evaluate_model(
            model,
            loader,
            device=device,
            autocast_dtype=autocast_dtype,
            ignore_index=ignore_index,
        )

    return {"overall": overall, "by_task_type": per_task}
