# PIXIR — Data Governance & Web Crawler Policy

> Enforces [RULES.md](../RULES.md) — Rules 5 & 6. Every dataset used for training and every crawl source used by `PIXIR Search` must comply with this policy.

---

## 1. Dataset Registry (Update Before Training Starts)

| Dataset Name | Usage (`Pretrain` / `SFT` / `Eval`) | Source & Version | License | Cleaning Applied | PII / Toxicity Check | Approved Date |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `fineweb-edu` (streamed ~50 MB slice) | Tokenizer (Phase 1 BPE) | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train`, streaming) | `ODC-By v1.0` (attribution; commercial & public weights OK) | NFC Unicode norm, control-char strip, whitespace/newline cleanup, min 20 chars | Public educational web corpus; no raw data committed | 2027-01-01 |
| `fineweb-edu` (Stage 1 pretrain, ~325 MiB / ~84M toks) | Pretrain (Phase 3 Stage 1) | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train`, streaming, `skip_docs=11070`) | `ODC-By v1.0` (attribution; commercial & public weights OK) | NFC norm, control-char strip, min 100 / max 50,000 chars, alpha ratio >= 0.55, exact canonical SHA-256 dedup, deterministic 95/5 train/val split | Public educational web corpus; zero overlap w/ val & SFT; no raw data in Git | 2027-01-01 |
| Option A SFT Mix (`coedit` + `oasst2` + `smol-rewrite` + `everyday-conversations-llama3.1-2k`) | SFT (Phase 4 Stage 2) | `grammarly/coedit` (`train`), `OpenAssistant/oasst2` (`train`), `HuggingFaceTB/smoltalk` `smol-rewrite` (`train`, streamed), `HuggingFaceTB/everyday-conversations-llama3.1-2k` (`train_sft`) | `apache-2.0` (all 4; note `Qwen2.5-72B-Instruct` & `Llama-3.1-70B-Instruct` synthetic lineage attribution) | NFC norm, single-turn root-only `oasst2` (`lang=en`, `review_result=True`, `rank=0`), CoEdIT colon split, `smol-rewrite` boilerplate strip, <= 480-tok formatted cap, exact+prompt dedup, balanced per-task caps, stratified 90/5/5 split | Public datasets; pretrain `val.jsonl` scrub + `scripts/check_split_overlap.py` exact & n-gram gate; no raw data in Git | 2027-01-01 |
| *(Phase 4, Day 18)* | Eval | Disjoint stratified `sft_test.jsonl` + held-out internal benchmark prompts | Internal / Option A held-out split | Never trained on; overlap-checked against `sft_train` & `pretrain_val` | Verified | 2027-01-01 |

### 1b. Phase 4 SFT Task Schema & Candidate Datasets (Locked: Option A — 2027-01-01)

**Canonical JSONL Record Schema (`src/pixir/training/sft_prepare.py`, implemented Day 18 · Hour 2):**
Every normalized instruction example uses one flat UTF-8 JSON object per line:

```json
{
  "id": "coedit-train-000123",
  "source": "grammarly/coedit",
  "source_license": "apache-2.0",
  "task_type": "grammar_correction",
  "instruction": "Fix the grammar and spelling in the following text.",
  "input": "i has a apple yesterday",
  "output": "I had an apple yesterday."
}
```

- **Allowed `task_type` values (6 core narrow tasks for 4.18M capacity):**
  1. `grammar_correction` — fix grammar, spelling, punctuation, subject-verb agreement
  2. `sentence_restructuring` — simplify, split/merge, improve clarity or coherence
  3. `rewriting` — paraphrase, adjust tone/formality, neutralize, tighten phrasing
  4. `message_drafting` — draft short polite emails, notes, replies, announcements
  5. `simple_explanation` — brief plain-English definitions and "explain simply" answers
  6. `basic_qa` — concise factual/everyday single-turn questions (paired later with `PIXIR Search` RAG for grounded facts)
- **Key invariants:**
  - `id`, `source`, `source_license`, `task_type`, `instruction`, `output` must be non-empty strings (`input` may be `""` for self-contained prompts such as `message_drafting`, `simple_explanation`, or `basic_qa`).
  - Every `output` must fit comfortably inside the `512`-token context window together with `<BOS>User: ...\nAssistant: ...<EOS>` (Day 19 `chat_format.py`).
  - Pretraining `val.jsonl` / `train` sample hashes, SFT train, SFT val, and SFT held-out test splits must pass `scripts/check_split_overlap.py` (exact + normalized n-gram overlap check, Day 18 · Hour 3) before training starts.
  - Raw downloaded datasets and processed JSONL live in ignored `data/` or Google Drive (`/content/drive/MyDrive/chatPixir/data/sft/`) — never committed to Git.

**Verified Open Candidate Datasets (2027-01-01 HF Card Check + Live Colab Probe — Option A Locked):**

- **Live Colab probe findings (2027-01-01, `tokenizer_v1`):**
  - `grammarly/coedit` (`train`): columns `['_id', 'task', 'src', 'tgt']`; sorted by `task` (first 5,000 rows were all `'gec'`), `tok_len p50/p90/max = 60/89/124` (sample 500) → `sft_prepare.py` scans the **full** `train` split.
  - `OpenAssistant/oasst2` (`train`): `128,575` rows (`validation`: `6,599` unused for train); `57,416` valid `en` msgs, `12,310` `rank==0` assistant msgs.
  - `HuggingFaceTB/smoltalk` (`smol-rewrite`, `train`): `messages` list (`system`/`user`/`assistant`), `tok_len p50/p90/max = 359/627/999` → strict `<= 480`-token filter required.
  - `HuggingFaceTB/everyday-conversations-llama3.1-2k`: split names are `train_sft` (`2,260` rows) and `test_sft` (`119` rows) — **not** `train`. `sft_prepare.py` reads `train_sft` only.

| Candidate Dataset | HF License Tag | Origin / Provenance | Best-Fit `task_type`(s) | Key Notes & Caveats |
| :--- | :--- | :--- | :--- | :--- |
| `grammarly/coedit` | `apache-2.0` | Curated public text-editing datasets (~70,783 total rows; public release explicitly omits ~13k train / ~1.5k val restricted instances) | `grammar_correction`, `sentence_restructuring`, `rewriting` | Columns: `_id`, `task`, `src`, `tgt`. Strongest direct match for grammar/clarity/paraphrase/coherence. Verify exact `task` labels on Colab before mapping. |
| `OpenAssistant/oasst2` | `apache-2.0` | Human-written & human-ranked conversations (135,174 msgs total; 85,115 `en`) | `message_drafting`, `simple_explanation`, `basic_qa`, `rewriting` | Zero synthetic-LLM ToS ambiguity. Filter `lang == "en"`, `deleted == False`, `review_result == True`, top-ranked (`rank == 0`) single-turn pairs fitting <= 512 tokens. |
| `OpenAssistant/oasst1` | `apache-2.0` | Human-written & human-ranked conversations | `message_drafting`, `simple_explanation`, `basic_qa` | Same clean schema as `oasst2` (`message_id`, `parent_id`, `lang`, `role`, `rank`, `review_result`); overlaps conceptually, so prefer `oasst2` or dedup carefully. |
| `HuggingFaceTB/smoltalk` (`smol-rewrite`, `smol-summarize`) | `apache-2.0` | Synthetic (`Qwen2.5-72B-Instruct` via `distilabel`, ~50k–56k `smol-rewrite`, ~100k–101k `smol-summarize`) | `rewriting`, `message_drafting` (rewrite emails/notes), `sentence_restructuring` | Explicitly Apache-2.0 for HuggingFaceTB's newly created subsets; note generator provenance (`Qwen2.5-72B-Instruct`) in model card. Keep only short examples (<= 512 toks). |
| `HuggingFaceTB/everyday-conversations-llama3.1-2k` | `apache-2.0` | Synthetic (~2.2k multi-turn casual chats generated by `Llama-3.1-70B-Instruct`) | `message_drafting`, `basic_qa` | Compact and tailored to small models (used for SmolLM). Check/note `"Built with Llama"` attribution lineage if selected. |
| `HuggingFaceTB/smol-smoltalk` | `apache-2.0` *(new subsets only)* | Small-model mix (~485k rows; e.g. `smol-rewrite`, `everyday-conversations`, `smol-magpie-ultra-short`) | `rewriting`, `message_drafting`, `simple_explanation`, `basic_qa` | External mixture subsets retain their own upstream licenses — **never ingest blindly**; select only approved subsets. |
| `HuggingFaceH4/ultrachat_200k` | `mit` | Synthetic multi-turn chat | `simple_explanation`, `basic_qa` | Permissive MIT tag; responses are often long, so heavy <= 512-token filtering required. |
| `nvidia/HelpSteer2` | `cc-by-4.0` | Human-annotated prompts + scored responses | `simple_explanation`, `basic_qa`, `message_drafting` | Attribution only (no ShareAlike). |
| `allenai/qasc` | `cc-by-4.0` | Grade-school science QA | `basic_qa` | Optional small factual QA booster; attribution only. |
| `databricks/databricks-dolly-15k` | `cc-by-sa-3.0` | Human-written by Databricks employees (~15k rows) | `simple_explanation`, `basic_qa`, `rewriting`, `message_drafting` | Commercial OK, **but ShareAlike (`SA`)** — flag legal/attribution friction with `MIT`-licensed model weights vs pure `Apache-2.0`/`CC-BY-4.0` options. |

**Reviewed & Excluded / Flagged Datasets (Do Not Use Without Explicit Legal Override):**
- `tatsu-lab/alpaca` — `cc-by-nc-4.0` (non-commercial + OpenAI `text-davinci-003` lineage).
- `yahma/alpaca-cleaned` — HF tag says `cc-by-4.0`, **but** derives from `tatsu-lab/alpaca` (`text-davinci-003` / `cc-by-nc-4.0`); excluded for provenance ambiguity.
- `HuggingFaceH4/no_robots` — `cc-by-nc-4.0` (non-commercial).
- `allenai/sciq` — `cc-by-nc-3.0` (non-commercial).
- `allenai/tulu-3-sft-mixture` — overall `odc-by`, **but** bundles `no_robots` (`cc-by-nc-4.0`) and mixed-license components.
- `mandarjoshi/trivia_qa` — license tagged `unknown` on HF Hub.
- `rajpurkar/squad` / `allenai/ai2_arc` / `google-research-datasets/nq_open` — `cc-by-sa-4.0` / `cc-by-sa-3.0` (ShareAlike; avoid unless SA is explicitly accepted).

### Non-Negotiable Dataset Rules
1. **Strict Split Separation:** Pretraining corpora, SFT instruction datasets, and held-out evaluation sets live in separate folders/manifests and MUST pass an automated exact/near-duplicate leakage check before training.
2. **License Clarity:** Only datasets with explicit licenses permitting model training & public weight publication (for `pixir-4180k` on Hugging Face) may be used.
3. **No Restricted / Private Data:** Never ingest private chats, copyrighted paywalled books, scraped personal emails, or user credentials.
4. **No Raw Datasets in Git:** Store datasets on Google Drive / local ignored `data/` directories; commit only lightweight manifests/checksums/scripts.

---

## 2. `PIXIR Search` Web Crawler Ethics & Operational Rules

1. **Always Check `robots.txt` First:**
   - Parse `robots.txt` per origin before fetching any page.
   - Cache parsed directives with TTL; obey `Disallow`, `Allow`, and `Crawl-delay`.
   - If `robots.txt` cannot be fetched cleanly due to transient error, fail safe (do not aggressively crawl).
2. **Transparent Identity:**
   - Send an honest `User-Agent`, e.g., `PIXIRSearchBot/0.1 (+https://chat.pixir.in/bot-info)`.
3. **Strict Rate Limits & Budgets:**
   - Default minimum delay: `>= 1–2 seconds` per domain (or higher if `Crawl-delay` demands it).
   - Per-domain concurrency: `1`.
   - Hard request timeout, max response size (e.g., 2 MB HTML), max redirects, and per-run page budget.
4. **Content Scope:**
   - Permitted sources only: sitemaps, allowlisted public informational domains, and explicit user-provided URLs (after `robots.txt` + SSRF checks blocking localhost/private IP ranges!).
   - **Never** bypass CAPTCHAs, paywalls, login walls, or anti-bot protections.
5. **Attribution & Freshness:**
   - Store source URL, page title, crawl timestamp, and content hash alongside every chunk.
   - Surface clickable source URLs in every web-assisted response on `chat.pixir.in`.
6. **SSRF & Safety Guard:**
   - Block `localhost`, `127.0.0.0/8`, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, link-local/metadata IPs (`169.254.169.254`), and non-`http(s)` schemes on any user-provided URL.
