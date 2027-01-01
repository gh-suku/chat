# Hugging Face Model Card Template — `pixir-4180k`

> Fill in measured values from [BENCHMARKS_LOG.md](BENCHMARKS_LOG.md) and [DATA_AND_CRAWLER_POLICY.md](DATA_AND_CRAWLER_POLICY.md) before uploading to `Sudhanshuu/pixir-4180k`. Do **not** publish private data, credentials, or restricted datasets.

## Planned Repository Structure

```text
pixir-4180k/
├── config.json
├── model.safetensors
├── tokenizer.json
├── tokenizer_config.json
├── generation_config.json
├── training_config.json
├── README.md          # Populated from template below
└── LICENSE
```

---

## Model Card (`README.md`) Draft

```markdown
---
license: TBD
language:
  - en
pipeline_tag: text-generation
tags:
  - pixir
  - slm
  - transformer
  - from-scratch
  - pytorch
---

# PIXIR-4180K

An independently developed ~4.18M-parameter decoder-only Transformer trained from scratch in PyTorch as the core model behind [chat.pixir.in](https://chat.pixir.in).

## Model Summary
- **Architecture:** Decoder-only Transformer (Pre-LayerNorm, RoPE, GELU, tied input/output embeddings)
- **Parameters:** `<EXACT_COUNT>` (target ~4.18M; verified via `scripts/count_params.py`)
- **Layers / Heads / d_model / d_head / d_ff:** 6 / 6 / 192 / 32 / `<LOCKED_D_FF>`
- **Context Length:** 512 tokens
- **Tokenizer:** Custom BPE (8,192 vocab; `BOS`, `EOS`, `PAD`, `UNK`)
- **Pretrained Base:** None (trained from random initialization)

## Training Methodology
- **Stage 1 (Pretraining):** Causal LM next-token prediction, `<TOKENS_COUNT>` tokens, cross-entropy loss.
- **Stage 2 (Instruction SFT):** Separate curated dataset (grammar correction, rewriting, drafting, simple QA), assistant-only loss masking.
- **Datasets & Licenses:** `<LIST_PUBLIC_DATASETS_AND_LICENSES>`

## Intended Use
- Educational exploration of Transformer internals and KV-cache inference.
- Narrow everyday tasks: grammar fixes, rewriting, short drafting, simple explanations, RAG-assisted answers with external passages.

## Known Limitations
- Small capacity (~4.18M params): limited world knowledge, multi-step reasoning, and long-horizon conversational consistency.
- Can hallucinate facts without external retrieval (`PIXIR Search`).
- Fixed 512-token context window.
- Not suitable for high-stakes medical, legal, financial, or safety-critical decisions.

## Evaluation Results
- **Validation Loss / Perplexity:** `<VAL_LOSS>` / `<PPL>`
- **Task Accuracy (grammar / rewrite / QA):** `<SCORES>`
- **Repetition Rate:** `<RATE>`
- **Inference Throughput (KV-cached):** `<TOK_PER_SEC>` (`<TTFT_MS>` ms TTFT on `<HARDWARE>`)

## Version History
- `v0.1-base`: Stage 1 pretraining checkpoint (Milestone 1).
- `v0.2-instruct`: Stage 2 instruction fine-tuned release (Milestone 2).
- `v1.0`: Public launch release matching `chat.pixir.in`.
```
