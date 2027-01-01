# PIXIR — Data Governance & Web Crawler Policy

> Enforces [RULES.md](../RULES.md) — Rules 5 & 6. Every dataset used for training and every crawl source used by `PIXIR Search` must comply with this policy.

---

## 1. Dataset Registry (Update Before Training Starts)

| Dataset Name | Usage (`Pretrain` / `SFT` / `Eval`) | Source & Version | License | Cleaning Applied | PII / Toxicity Check | Approved Date |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `fineweb-edu` (streamed ~50 MB slice) | Tokenizer (Phase 1 BPE) | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train`, streaming) | `ODC-By v1.0` (attribution; commercial & public weights OK) | NFC Unicode norm, control-char strip, whitespace/newline cleanup, min 20 chars | Public educational web corpus; no raw data committed | 2027-01-01 |
| `fineweb-edu` (Stage 1 pretrain, ~325 MiB / ~84M toks) | Pretrain (Phase 3 Stage 1) | `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train`, streaming, `skip_docs=11070`) | `ODC-By v1.0` (attribution; commercial & public weights OK) | NFC norm, control-char strip, min 100 / max 50,000 chars, alpha ratio >= 0.55, exact canonical SHA-256 dedup, deterministic 95/5 train/val split | Public educational web corpus; zero overlap w/ val & SFT; no raw data in Git | 2027-01-01 |
| *(Phase 4, Day 18)* | SFT | TBD (curated grammar/rewrite/QA examples) | TBD | Format, dedup, zero overlap check | Planned | — |
| *(Phase 4, Day 18)* | Eval | Held-out internal benchmark prompts | Internal | Never used in training | Verified | — |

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
