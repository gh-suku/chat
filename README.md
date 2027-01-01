# PIXIR (`chat.pixir.in`)

> **Independently developed Small Language Model (SLM) and conversational AI platform — built from scratch to learn, own, optimize, and deploy the internals of modern Transformers.**

![PIXIR Overall Platform Architecture](docs/images/pixir-system-architecture.jpg)

---

## Project Snapshot

| Attribute | Value |
| :--- | :--- |
| **Project Name** | PIXIR |
| **Initial Model** | `PIXIR-4180K` (locked `d_ff=744` = **`4,186,992`** params w/ bias, tied embeddings, hash `4c68278a1604`) |
| **Public Domain** | `chat.pixir.in` (root: `pixir.in`) |
| **Architecture** | Decoder-only Transformer (Pre-LayerNorm, RoPE, GELU, Tied Input/Output Embeddings) |
| **Tokenizer** | Custom Byte Pair Encoding (BPE), 8,192 vocab (`BOS`, `EOS`, `PAD`, `UNK`) |
| **Context Window** | 512 tokens |
| **Core Stack** | Python · PyTorch · FastAPI · Hugging Face Tokenizers/Datasets/Hub · Google Colab · Cloudflare Pages & Workers |
| **Search / RAG** | Independent custom stdlib web crawler + Okapi BM25 SQLite index + 512-tok RAG (`PIXIR Search`) |
| **Initial Budget** | \$0 / Free-tier first (no Cloudflare R2) |
| **Schedule** | **48 Days × 5 Hours/Day = 240 Hours** (Phases 0–10) |
| **Hugging Face Repo** | [`Sudhanshuu/pixir-4180k`](https://huggingface.co/Sudhanshuu/pixir-4180k) (`v0.1-base`, `v0.2-instruct`) |
| **Release Status** | **Phases 0–7 & 9 complete · Phase 8 & 10 live cloud deploy pending** (`223 / 240h` + Phase 10 prep) |

---

## Vision & Initial Scope

PIXIR is not a wrapper around an existing pretrained LLM. Every core piece — tokenizer, token embeddings, RoPE, causal multi-head self-attention, feed-forward network, LayerNorm, training loop, KV cache, sampling engine, web crawler, and retrieval pipeline — is designed, implemented, tested, and documented from scratch.

**Initial target tasks for `PIXIR-4180K`:**
- Basic everyday text conversations
- Grammar correction & sentence restructuring
- Message drafting & text rewriting
- Simple explanations & basic question answering
- Search-assisted answers grounded in retrieved passages with source URLs

**First Major Milestone (M1 — End of Phase 3 / Day 17):**
> Train `PIXIR-4180K`, generate its first meaningful text, save its weights (`model.safetensors`), publish to a public Hugging Face repository, and successfully reload it from Hugging Face Hub.

---

## Two Non-Negotiable Engineering Rules

Before writing or changing a single line of code, read [RULES.md](RULES.md). The two highest-priority rules enforced on every task are:

1. **Append-Only Living Documentation** — Every time anything is added or changed (function, class, module, config, endpoint, UI component, schema, test), append a structured entry to [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) explaining **what** changed, **why**, **how it works**, and **which tests verify it**. Never delete or overwrite prior history; always append.
2. **Mandatory Test Cases for Every Code Change** — No code is considered complete without necessary, runnable test cases verifying normal behavior, tensor shapes/types, edge cases, and failure modes (see [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md)).

---

## Architecture Visuals

All generated diagrams live in `docs/images/` (modeled on the original reference diagram [sml archi.jpg](sml%20archi.jpg)):

| Diagram | Focus |
| :--- | :--- |
| [pixir-system-architecture.jpg](docs/images/pixir-system-architecture.jpg) | End-to-end platform: Chat UI, API Router, PIXIR Core, PIXIR Search |
| [pixir-4180k-transformer-architecture.jpg](docs/images/pixir-4180k-transformer-architecture.jpg) | `PIXIR-4180K` 6-block Decoder-Only Transformer & Pre-Norm Decoder Block |
| [pixir-rope-causal-attention.jpg](docs/images/pixir-rope-causal-attention.jpg) | Zoomed-in RoPE, Q/K/V projections, tensor shapes, and causal mask |
| [pixir-training-pipeline.jpg](docs/images/pixir-training-pipeline.jpg) | Tokenizer + Stage 1 Pretraining + Stage 2 Instruction SFT + Stage 3 Eval |
| [pixir-kv-cache-inference.jpg](docs/images/pixir-kv-cache-inference.jpg) | Standard autoregressive vs KV-cached prefill/decode + exact cache memory |
| [pixir-search-rag-pipeline.jpg](docs/images/pixir-search-rag-pipeline.jpg) | 9-step `PIXIR Search` crawler, extraction, indexing, and RAG pipeline |
| [pixir-infrastructure-deployment.jpg](docs/images/pixir-infrastructure-deployment.jpg) | Free-tier infra & deployment topology (no R2 initially) |
| [pixir-roadmap-timeline.jpg](docs/images/pixir-roadmap-timeline.jpg) | 11-phase, 48-day, 240-hour roadmap with Milestones M1–M4 |

![PIXIR Roadmap Timeline](docs/images/pixir-roadmap-timeline.jpg)

---

## Documentation Map

| File | Purpose |
| :--- | :--- |
| [PLAN.md](PLAN.md) | Master 11-phase engineering plan, deliverables, repo structure, API draft, risks, and future research |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Full technical blueprint, verified parameter math, tensor trace, KV cache math, RAG, and infra specs |
| [RULES.md](RULES.md) | Mandatory project rules (append-only docs, required tests, scratch-only, free-tier, crawler ethics, security) |
| [TRACKER.md](TRACKER.md) | **48-day, hour-by-hour execution tracker** (5 hours/day, every single hour planned with checkboxes) |
| [AGENTS.md](AGENTS.md) | Persistent instructions for AI coding assistants working in this repository |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Git workflow, commit conventions, and definition-of-done checklist |
| [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) | **Append-only engineering log** — every function/change added, why, how it works, tests |
| [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) | Required test matrix for every phase & component, pytest conventions, and regression policy |
| [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md) | Append-only training loss, perplexity, accuracy, and KV-cache inference benchmarks |
| [docs/DATA_AND_CRAWLER_POLICY.md](docs/DATA_AND_CRAWLER_POLICY.md) | Dataset licensing, train/instruction separation, `robots.txt` & crawl ethics, privacy |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Architecture Decision Records (ADRs) explaining key design choices |
| [docs/HF_MODEL_CARD_TEMPLATE.md](docs/HF_MODEL_CARD_TEMPLATE.md) | Template for the public `pixir-4180k` Hugging Face model card |
| [docs/HF_MODEL_CARD_V1.md](docs/HF_MODEL_CARD_V1.md) | Finalized `v1.0` model card draft for `Sudhanshuu/pixir-4180k` |
| [docs/INFERENCE_RUNNER.md](docs/INFERENCE_RUNNER.md) | Local/free-tier FastAPI inference runner & Worker setup guide |
| [docs/DEPLOYMENT_CHECKLIST.md](docs/DEPLOYMENT_CHECKLIST.md) | Production Cloudflare DNS/TLS/Pages/Worker launch, monitoring & walkthrough checklist |
| [docs/RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md) | Phase 9 CPU/T4 `SDPA`, KV precision, `INT8` weight quant & RoPE study |
| [Context.txt](Context.txt) | Original project master specification (v0.1 source of truth) |

---

## Five Core Principles

1. **Build from scratch** — Implement Transformer math directly instead of wrapping pretrained weights.
2. **Own the architecture** — Full control over tokenizer, embeddings, RoPE, attention, training, and inference.
3. **Use external knowledge intelligently** — Pair a small conversational SLM with a dedicated crawler and RAG engine.
4. **Optimize independently** — Benchmark baselines first, then optimize attention, KV cache, memory, and quantization.
5. **Develop economically** — Start on free tiers (Cloudflare, Colab, Drive, GitHub, Hugging Face) before spending money.

---

## Getting Started (Phase 0 — Day 1)

Follow [TRACKER.md](TRACKER.md) starting at **Day 1, Hour 1**:
1. Create/verify accounts: GitHub, Hugging Face, Google Colab + Drive, Cloudflare (`pixir.in` / `chat.pixir.in`).
2. Read [RULES.md](RULES.md) and [ARCHITECTURE.md](ARCHITECTURE.md).
3. Initialize the Python virtual environment, directory skeleton, and test runner (`pytest`).
4. Log every completed change in [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) and verify tests pass before moving to the next hour block.

> **Status note:** Phases 0–7 and Phase 9 are **complete**, and `Sudhanshuu/pixir-4180k` (`v0.1-base` and `v0.2-instruct`) is published on Hugging Face Hub. Phase 8 frontend (`web/public`) and Phase 10 launch artifacts (`web/public/_headers`, production `worker/wrangler.toml`, `tests/smoke/test_live_deployment.py`, [docs/DEPLOYMENT_CHECKLIST.md](docs/DEPLOYMENT_CHECKLIST.md)) are built and offline-tested; live Cloudflare deployment and walkthrough sign-off remain pending.

---

## Repository Structure

```text
chat/
├── Context.txt                   # Original v0.1 specification (preserved)
├── sml archi.jpg                 # Original reference diagram (preserved)
├── README.md                     # Project overview (this file)
├── PLAN.md                       # 11-phase master engineering plan
├── ARCHITECTURE.md               # Full technical architecture & math
├── RULES.md                      # Non-negotiable project rules
├── TRACKER.md                    # 48-day × 5h/day hourly tracker
├── AGENTS.md                     # AI assistant guardrail rules
├── CONTRIBUTING.md               # Git & PR workflow
├── configs/                      # YAML model & training configs
├── db/                           # Optional D1/SQLite schema (`schema.sql`)
├── docs/                         # Append-only logs, ADRs, policies, research & deploy docs
├── src/pixir/                    # tokenizer, model, training, inference, search, api, utils
├── worker/                       # Cloudflare Worker API router (`wrangler.toml`, `src/`, `test/`)
├── web/                          # Zero-build static `chat.pixir.in` UI (`public/`, `__tests__/`)
├── notebooks/                    # Google Colab env-check, pretrain & SFT notebooks
├── scripts/                      # CLI utilities, param counter, benchmarks, HF export
└── tests/                        # pytest unit, integration & `@pytest.mark.live` smoke suites
```

---

## License & Constraints

- License: [MIT License](LICENSE).
- Free-tier deployments are experimental: expect rate limits and temporary inference availability, not guaranteed uptime.
- Never commit API keys, tokens, credentials, private user data, checkpoints, or restricted datasets to GitHub or Hugging Face.
