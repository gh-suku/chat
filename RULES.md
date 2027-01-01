# PIXIR — Project Rules & Engineering Standards

> **Mandatory for every contributor and AI coding session.**
> Violating these rules blocks a task from being marked complete in [TRACKER.md](TRACKER.md).

---

## Rule 1 (HIGHEST PRIORITY): Append-Only Living Documentation

Every single time we add, modify, refactor, rename, optimize, configure, or delete **anything** in this repository — a function, class, method, script, config, API endpoint, UI component, database schema, crawler rule, test helper, or hyperparameter — we **MUST append a new entry** to [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md).

### What every appended entry MUST include
1. **Entry ID** (sequential, never reused: `#0001`, `#0002`, ...)
2. **Date / Timestamp** and **Phase / Day / Hour** (e.g., `Phase 2 · Day 7 · Hour 2`)
3. **Change Type**: `ADDED` | `CHANGED` | `FIXED` | `OPTIMIZED` | `DEPRECATED` | `REMOVED`
4. **Files & Symbols Touched** (exact file paths and function/class names)
5. **What Was Added or Changed** (concise summary of behavior/contract)
6. **Why It Was Added or Changed** (problem solved, design reason, or bug root cause)
7. **How It Works** (inputs, outputs, tensor shapes if applicable, algorithm/flow, key invariants & edge cases)
8. **Tests Written & Result** (exact test file/names + pass/fail status & command used)
9. **Previous Entry Reference** (if modifying something already logged, link the earlier Entry ID — e.g., `Supersedes / Updates #0012`)

### Append-Only Integrity Rules
- **NEVER delete, rewrite, or silently edit historical entries** in [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) or [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md).
- If a previously documented function changes behavior, fixes a bug, or gets optimized, **append a brand-new entry** explaining the change and referencing the earlier entry ID.
- If a typo or factual error is found in an older entry, append a short `CORRECTION` entry pointing to the old ID rather than erasing history.
- Inline docstrings in code are good practice, **but they do NOT replace appending to `docs/DOCUMENTATION_LOG.md`**.

---

## Rule 2 (HIGHEST PRIORITY): Mandatory Test Cases for Every Code Change

**No code is considered done until its required test cases are written and passing.**

Whenever any code is written or modified:
1. Write targeted, automated test cases inside `tests/` (or `web/__tests__/` / `worker/test/` for JS/TS) covering:
   - **Happy path:** expected output on valid inputs.
   - **Shape / dtype / contract checks:** exact tensor shapes, dtypes, devices, JSON schemas, HTTP statuses.
   - **Mathematical / invariant checks:** e.g., RoPE norm preservation, causal mask prevents future leakage, tied weights share exact storage, KV-cached logits match non-cached logits, softmax sums to 1, gradients flow to all trainable params.
   - **Edge cases & error handling:** empty input, max context length (`512`), overflow (`> 512`), `UNK`/emoji/UTF-8 text, invalid URLs, disallowed `robots.txt`, timeout/error responses.
   - **Regression tests:** every bug fix MUST include a test that fails before the fix and passes after it.
2. **Actually run the tests** and record the command + pass/fail count in your [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) entry.
3. Never delete or weaken an existing passing test just to make a change pass. If requirements legitimately change, update the test AND append the reason in the documentation log.
4. Keep unit tests fast, deterministic (fixed random seed), and runnable offline (mock network/external APIs in unit tests; mark live checks separately as integration/smoke tests).

See [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) for the exact test checklist required in each phase.

---

## Rule 3: Build From Scratch (Model Integrity)

- Do **NOT** download or fine-tune an existing pretrained LLM (GPT-2, Llama, Qwen, SmolLM, etc.) as `PIXIR-4180K`'s foundation.
- Implement core Transformer internals ourselves in PyTorch first (embeddings, RoPE, causal attention, multi-head projection, FFN, residuals, LayerNorm, output head, sampling, KV cache).
- **Permitted libraries:** PyTorch, Hugging Face `tokenizers` (for building/training our own BPE tokenizer), Hugging Face `datasets` & `huggingface_hub` (loading raw datasets / hosting our own weights), standard web/testing/utility libraries.
- Manual PyTorch attention comes **first** (Phase 2) for understanding; `F.scaled_dot_product_attention` is only introduced in Phase 9 as a benchmarked comparison against our manual baseline.

---

## Rule 4: Verify Parameter Counts & Tensor Math

- Hyperparameters in [Context.txt](Context.txt) are **provisional** until verified by our parameter-counting script (`scripts/count_params.py`).
- Before starting Stage 1 pretraining, confirm:
  - Total trainable parameters vs the ~4.18M target.
  - Tied input/output embeddings are **not** double-counted.
  - RoPE buffers have `requires_grad=False` (0 trainable parameters).
- Log the exact parameter breakdown and config hash in [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md).

---

## Rule 5: Strict Data Separation & Dataset Governance

- **Pretraining corpus** and **instruction fine-tuning dataset** MUST remain strictly separate (no leakage of eval/instruction items into pretraining).
- Track dataset source, version, license, and cleaning steps in [docs/DATA_AND_CRAWLER_POLICY.md](docs/DATA_AND_CRAWLER_POLICY.md) before training.
- Maintain a held-out validation/test set that is never trained on.
- Never upload private user data, copyrighted restricted corpora, or credentials to GitHub or Hugging Face Hub.

---

## Rule 6: Polite & Lawful Web Crawling (`PIXIR Search`)

- Always fetch, parse, and honor `robots.txt` before crawling any URL.
- Respect website terms of service, per-domain rate limits, crawl budgets, timeouts, and a clear honest `User-Agent` string identifying PIXIR.
- Never implement CAPTCHA bypass, paywall bypass, anti-bot evasion, or credentialed scraping of private pages.
- Keep retrieval logic in `PIXIR Search`, separate from the 4.18M Transformer model. Always attach source URLs for retrieved claims.

---

## Rule 7: Zero-Cost / Free-Tier First

- Default to free tiers: GitHub, Hugging Face Hub (public), Google Colab + Google Drive, Cloudflare Pages & Workers (free tier), optional D1 or Supabase free tier.
- **Do NOT add Cloudflare R2** or any paid/card-gated dependency to the initial architecture.
- Be honest in UI and docs: free-tier inference has rate limits and possible cold/sleep downtime — never claim unlimited or SLA uptime.

---

## Rule 8: Baseline Before Optimization & Reproducibility

- Always record a clean, reproducible **baseline** in [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md) before claiming an optimization helps.
- Fix random seeds, record PyTorch/Python/CUDA versions, commit SHA, config file, and hardware type with every benchmark.
- Important conceptual distinction: **KV caching speeds up decode compute; it does NOT extend context length beyond 512 tokens.**
- Keep experiments clearly labeled as experiments, not promised v1 features.

---

## Rule 9: Security, Secrets & Hygiene

- Never commit `.env` files, Hugging Face write tokens, Cloudflare API tokens, Supabase service keys, or raw private logs.
- Use `.env.example` with placeholder names only; verify `.gitignore` before every commit.
- Validate & sanitize all API inputs and all rendered Markdown/HTML in `chat.pixir.in` (prevent XSS and prompt/payload abuse).
- Do not expose unfinished or untested features on `chat.pixir.in`.

---

## Rule 10: Daily 5-Hour Discipline & Tracker Hygiene

Every 5-hour day in [TRACKER.md](TRACKER.md) follows a consistent rhythm:
- **Hours 1–3:** Learn, design, and implement the day's core module.
- **Hour 4:** Write and run all required test cases; fix bugs found (with regression tests).
- **Hour 5:** Append complete entries to [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) (and [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md) when applicable), update checkboxes in [TRACKER.md](TRACKER.md), and commit clean working code.

> **Stop condition:** If Hour 4 tests fail, do NOT jump ahead to tomorrow's feature. Fix or clearly log the blocker in `TRACKER.md` and `DOCUMENTATION_LOG.md` first.
