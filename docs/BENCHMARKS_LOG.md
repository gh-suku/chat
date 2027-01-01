# PIXIR — Append-Only Benchmarks & Evaluation Log

> **MANDATORY RULE ([RULES.md](../RULES.md) — Rule 8):**
> Record a reproducible **baseline** before every optimization. **Never overwrite prior rows** — append new rows chronologically with commit SHA, config, seed, and hardware details.

---

## 1. Model Parameter & Memory Baseline Audit (Theoretical — Verified Pre-Code)

*To be confirmed against live PyTorch `scripts/count_params.py` in Phase 2 · Day 6.*

| Date | Variant | Vocab | `d_model` | Layers | Heads | `d_ff` | Biases | Tied Emb | Total Params | KV Cache / 512 ctx (`FP16`) | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | :--- |
| 2027-01-01 | Provisional Spec (`Context.txt`) | 8,192 | 192 | 6 | 6 | 736 | Linear+LN | Yes | `4,168,512` | `2.25 MiB` | Theoretical |
| 2027-01-01 | Option A (exact 4.18M) | 8,192 | 192 | 6 | 6 | 741 | Linear+LN | Yes | `4,180,062` | `2.25 MiB` | Candidate |
| 2027-01-01 | Option B (mult of 8) | 8,192 | 192 | 6 | 6 | 744 | Linear+LN | Yes | `4,186,992` | `2.25 MiB` | Candidate |
| 2027-01-01 | Option C (no linear bias) | 8,192 | 192 | 6 | 6 | 745 | LN only | Yes | `4,179,072` | `2.25 MiB` | Candidate |

---

## 2. Training & Evaluation Runs (Append Only)

| Run ID | Date | Stage | Commit SHA | Hardware | Dataset / Split | Steps / Tokens | Train Loss | Val Loss | Perplexity | Task Acc | Repetition Rate | Notes / Doc Entry |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| *(Phase 3)* | — | Pretrain | — | Colab GPU | — | — | — | — | — | — | — | First entry expected Day 15–17 |

---

## 3. Inference & KV-Cache Benchmarks (Append Only)

| Bench ID | Date | Commit SHA | Mode | Attention Backend | Precision | Hardware | Prompt Len | Gen Len | TTFT (ms) | Prefill (ms) | Decode (ms/tok) | Tokens/sec | KV Cache Mem | Peak RAM/VRAM | Doc Entry |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| *(Phase 5)* | — | — | No Cache (baseline) | Manual | FP32 | — | — | — | — | — | — | — | `0 B` | — | First baseline expected Day 25 |
| *(Phase 5)* | — | — | KV Cache | Manual | FP32 | — | — | — | — | — | — | — | — | — | Expected Day 25 |

---

## 4. Optimization Experiments (Phase 9+ — Append Only)

| Exp ID | Date | Hypothesis | Change vs Baseline | Speed Delta | Memory Delta | Quality / PPL Delta | Keep? | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| *(Phase 9)* | — | SDPA vs Manual | — | — | — | — | — | Expected Day 42 |
