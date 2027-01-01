# PIXIR — Append-Only Living Documentation Log

> **MANDATORY RULE ([RULES.md](../RULES.md) — Rule 1):**
> **Every single time** any function, class, module, script, config, endpoint, UI component, schema, test, or document is added or changed, **APPEND a new sequential entry at the bottom of this file.**
>
> - **NEVER delete, rewrite, or silently edit previous entries.**
> - When modifying something already documented, **append a new entry** citing the earlier Entry ID (e.g., `Updates #0012`).
> - If an error is spotted in an older entry, append a `CORRECTION` entry pointing to it.

---

## Entry Template (Copy & Paste at Bottom for Every Change)

```markdown
---

### Entry #XXXX — [Short Descriptive Title]
- **Date / Time:** YYYY-MM-DD HH:MM (+TZ)
- **Schedule Slot:** Phase X · Day XX · Hour X
- **Change Type:** `ADDED` | `CHANGED` | `FIXED` | `OPTIMIZED` | `DEPRECATED` | `REMOVED` | `CORRECTION`
- **Previous Entry Ref:** `None` (or `Updates #XXXX` / `Fixes #XXXX`)
- **Files & Symbols Touched:**
  - `path/to/file.py` — `function_name`, `ClassName.method`
- **What Was Added / Changed:**
  - Concise description of exact behavior, API, signature, or artifact.
- **Why It Was Added / Changed:**
  - Problem solved, design rationale, or root cause of bug.
- **How It Works:**
  - Inputs, outputs, tensor shapes (if ML), step-by-step logic, invariants, and edge cases.
- **Tests Written & Verification:**
  - Test files / test names added or updated
  - Command run: `pytest tests/... -q`
  - Result: `X passed, 0 failed` (or `N/A — docs only` with reason)
- **Follow-ups / Known Limitations:**
  - Any deferred edge cases or next step.
```

---

## Entries (Append Only Below This Line)

---

### Entry #0001 — Initialize Project Blueprint, Rules, Architecture, Visuals & 48-Day Tracker
- **Date / Time:** 2027-01-01 10:45 (+05:30)
- **Schedule Slot:** Pre-Phase 0 · Planning Baseline
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `None` (Initial repository engineering baseline derived from [Context.txt](../Context.txt) and reference image [sml archi.jpg](../sml%20archi.jpg))
- **Files & Symbols Touched:**
  - `README.md` — replaced placeholder with full project overview, specs, doc links, rules summary, and repo map
  - `PLAN.md` — created 11-phase master engineering plan (Phases 0–10), Milestones M1–M4, API draft, risk register, future research roadmap
  - `ARCHITECTURE.md` — created full system & `PIXIR-4180K` architecture blueprint with Python-verified parameter audit, tensor shape trace, RoPE formula, exact KV-cache memory math, RAG pipeline, and infra topology
  - `RULES.md` — created 10 mandatory project rules (highlighting Rule 1 Append-Only Docs and Rule 2 Mandatory Test Cases)
  - `TRACKER.md` — created complete 48-day × 5-hours/day (240 hours) day-by-day and hour-by-hour execution tracker
  - `AGENTS.md` — created AI assistant guardrail instructions enforcing `RULES.md`
  - `CONTRIBUTING.md` — created Git workflow, commit conventions, and Definition of Done checklist
  - `.gitignore` — created ignore rules for Python, PyTorch checkpoints/weights, datasets, secrets, Node, Cloudflare
  - `docs/DOCUMENTATION_LOG.md` — initialized this append-only documentation ledger with template and Entry #0001
  - `docs/TESTING_STRATEGY.md` — created phase-by-phase mandatory test matrix and pytest conventions
  - `docs/BENCHMARKS_LOG.md` — created append-only model quality & KV-cache benchmark log
  - `docs/DATA_AND_CRAWLER_POLICY.md` — created dataset governance, split separation, and `robots.txt` crawler policy
  - `docs/DECISIONS.md` — recorded ADRs 001–006 from the initial specification
  - `docs/HF_MODEL_CARD_TEMPLATE.md` — created Hugging Face `pixir-4180k` model card template
  - `docs/images/pixir-*.jpg` — generated 8 branded technical architecture & roadmap diagrams matching the clean educational style of `sml archi.jpg`
- **What Was Added / Changed:**
  - Converted the raw v0.1 specification (`Context.txt`) into an executable, version-controlled documentation, visual architecture, governance, testing, and hourly scheduling system.
  - Preserved `Context.txt` and `sml archi.jpg` untouched as original reference files.
- **Why It Was Added / Changed:**
  - Establish clear architectural truth, strict documentation/testing discipline, verified parameter & KV-cache math, and an actionable 5h/day schedule before writing Phase 0 application code.
- **How It Works:**
  - Every hour of work follows `TRACKER.md` (Hours 1–3 build, Hour 4 test, Hour 5 append to this log + commit).
  - Verified math via Python script:
    - Provisional `d_ff=736` (tied embeddings, bias=True, LN bias=True) = **4,168,512** trainable params (vs `d_ff=741` = **4,180,062**, `d_ff=744` = **4,186,992**, untied `d_ff=736` = **5,741,376**).
    - KV cache per token = `2 * 6 * 6 * 32 * sizeof(dtype)` → `4,608 B/tok` at `FP16` (**2.25 MiB** for full 512 context, `B=1`), `9,216 B/tok` at `FP32` (**4.50 MiB**), `2,304 B/tok` at `INT8` (**1.125 MiB**).
- **Tests Written & Verification:**
  - Math verification script executed via Python (`python -`) confirming all parameter counts and KV-cache byte counts.
  - Documentation & diagram links verified after generation (`N/A — no application code yet`; pytest test suite begins in Phase 0, Day 1, Hour 4).
- **Follow-ups / Known Limitations:**
  - Begin Phase 0 · Day 1 · Hour 1 in `TRACKER.md`.
  - Exact `d_ff` choice (`736` vs `741` vs `744`) and bias policy to be confirmed by `scripts/count_params.py` in Phase 2 · Day 6.


---

### Entry #0002 — Complete Phase 0 · Day 1 · Hour 1 (Accounts, Rules & DNS Verification)
- **Date / Time:** 2027-01-01 11:22 (+05:30)
- **Schedule Slot:** Phase 0 · Day 01 · Hour 1
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0001`
- **Files & Symbols Touched:**
  - `TRACKER.md` — Progress Dashboard (`Phase 0` status & `TOTAL` hours), Day 1 Hour 1 checkbox
- **What Was Added / Changed:**
  - Marked Phase 0 · Day 1 · Hour 1 complete in `TRACKER.md` and updated progress from `0 / 240h` to `1 / 240h` (`Phase 0`: `In Progress`, `1 / 10h`).
  - Recorded that `pixir.in` is owned and managed in Cloudflare DNS; creating the `chat.pixir.in` subdomain record is intentionally deferred until Phase 8/10 frontend deployment (avoiding dangling DNS records and complying with Rule 9).
- **Why It Was Added / Changed:**
  - Track completion of Day 1 Hour 1 prerequisites (rules review, GitHub `gh-suku/chat`, Hugging Face account, Google Colab + Drive access, Cloudflare DNS check with no R2).
- **How It Works:**
  - No application code changed; manual prerequisite verification confirmed by project owner.
  - When Cloudflare Pages/Workers are deployed (Phases 8 & 10), attaching `chat.pixir.in` as a custom domain will bind the subdomain cleanly to the live Pages deployment and API Worker route.
- **Tests Written & Verification:**
  - `N/A — docs/tracker update only` (no code added yet; `pytest` suite begins in Phase 0 · Day 1 · Hour 4).
- **Follow-ups / Known Limitations:**
  - Hugging Face username not yet recorded in repo configs (replace `your-username/pixir-4180k` when ready).
  - Begin Phase 0 · Day 1 · Hour 2: folder skeleton, `LICENSE` selection, and `.env.example`.
  - Note: Day 1 Hour 5 entry should use the next sequential ID (`#0003+`) rather than reusing `#0002`.


---

### Entry #0003 — Scaffold Repository Skeleton, MIT License, `.env.example` & HF Username
- **Date / Time:** 2027-01-01 11:25 (+05:30)
- **Schedule Slot:** Phase 0 · Day 01 · Hour 2
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0001, #0002`
- **Files & Symbols Touched:**
  - `LICENSE` — MIT License (`Copyright (c) 2027 Sudhanshu`)
  - `.env.example` — placeholder-only environment variable template (no secrets, no Cloudflare R2)
  - `configs/.gitkeep`, `scripts/.gitkeep`, `notebooks/.gitkeep`, `tests/unit/.gitkeep`, `tests/integration/.gitkeep`, `tests/smoke/.gitkeep`
  - `src/pixir/__init__.py` — `__version__ = "0.1.0"`
  - `src/pixir/{tokenizer,model,training,inference,search,api,utils}/__init__.py` — package docstrings
  - `README.md`, `PLAN.md`, `ARCHITECTURE.md`, `TRACKER.md`, `docs/HF_MODEL_CARD_TEMPLATE.md` — replaced `your-username/pixir-4180k` with `Sudhanshuu/pixir-4180k`; updated `README.md` license link to MIT; ticked Day 1 Hour 2 (`2 / 10h` Phase 0, `2 / 240h` total)
- **What Was Added / Changed:**
  - Created the planned Python package and directory skeleton (`configs/`, `src/pixir/*`, `scripts/`, `notebooks/`, `tests/{unit,integration,smoke}/`).
  - Added the `MIT` `LICENSE` chosen by the project owner.
  - Added `.env.example` documenting future configuration env var names (`PIXIR_*`, `HF_TOKEN`) with empty secret placeholders and an explicit note excluding Cloudflare R2 (`ADR-004`).
  - Updated active project docs to reference the verified Hugging Face repo ID `Sudhanshuu/pixir-4180k`.
- **Why It Was Added / Changed:**
  - Complete Phase 0 · Day 1 · Hour 2 foundation layout and lock licensing and Hugging Face coordinates before setting up the Python environment and config loader in Hour 3.
- **How It Works:**
  - `src/pixir/` is structured as a standard Python package with isolated subpackages mirroring the decoupled platform design (`tokenizer`, `model`, `training`, `inference`, `search`, `api`, `utils`).
  - Empty directories (`configs/`, `scripts/`, `notebooks/`, `tests/*`) use `.gitkeep` so Git tracks them cleanly.
  - `.gitignore` keeps real `.env` files ignored while tracking `.env.example`.
- **Tests Written & Verification:**
  - `N/A — scaffold/config template only` (no functional logic added yet; automated `pytest` suite starts in Phase 0 · Day 1 · Hour 4).
  - Structural verification: directory tree, `python -m py_compile` on all `src/pixir/**/__init__.py`, and `git check-ignore .env` / `git check-ignore .env.example` checks run below.
- **Follow-ups / Known Limitations:**
  - Begin Phase 0 · Day 1 · Hour 3: choose Python version for venv (note: local machine has Python 3.9.5 and Python 3.14; check PyTorch wheel compatibility), create `pyproject.toml`, `requirements.txt`, `configs/model_4180k.yaml`, and `src/pixir/utils/config.py`.
  - Write and run `tests/unit/test_config.py` in Hour 4.


---

### Entry #0004 — Set Up Python 3.14 `.venv`, Packaging, Provisional Config & Strict Config Loader
- **Date / Time:** 2027-01-01 11:32 (+05:30)
- **Schedule Slot:** Phase 0 · Day 01 · Hour 3
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0003`
- **Files & Symbols Touched:**
  - `pyproject.toml` — PEP 621 package metadata (`pixir 0.1.0`), `setuptools>=77.0`, SPDX `license = "MIT"` + `license-files = ["LICENSE"]`, `src/` layout, pytest config (`testpaths`, `pythonpath`, `slow`/`live` markers)
  - `requirements.txt` — core Phase 0 dependency list (`torch`, `tokenizers`, `datasets`, `huggingface_hub`, `safetensors`, `pyyaml`, `pytest>=8.0`)
  - `configs/model_4180k.yaml` — provisional `PIXIR-4180K` baseline configuration (`d_model=192`, `n_layers=6`, `n_heads=6`, `d_ff=736`, `vocab_size=8192`, `max_seq_len=512`, `rope_theta=10000.0`, `hf_repo_id=Sudhanshuu/pixir-4180k`, `seed=42`)
  - `src/pixir/utils/config.py` — `ConfigError`, `ModelConfig`, `TokenizerConfig`, `ProjectConfig`, `ExperimentConfig`, `config_from_dict`, `load_config`, plus strict private validators (`_require_mapping`, `_check_keys`, `_require_str`, `_require_bool`, `_require_int`, `_require_float`)
  - `TRACKER.md` — ticked Day 1 Hour 3 (`Phase 0`: `3 / 10h`, `TOTAL`: `3 / 240h`)
- **What Was Added / Changed:**
  - Created local `.venv` using **Python 3.14.0 AMD64** (CPU-only host, no NVIDIA GPU detected).
  - Installed all required packages with native Python 3.14 wheels (`torch 2.16.0+cpu`, `tokenizers 1.0.1`, `datasets 5.2.0`, `huggingface_hub 2.9.0`, `safetensors 0.8.0`, `pyyaml 6.0.5`, `pytest 9.2.0`) and editable package `pixir 0.1.0`.
  - Fixed setuptools deprecation warning caught during initial editable install by migrating `project.license` from a TOML table to SPDX `license = "MIT"` + `license-files = ["LICENSE"]` with `setuptools>=77.0`.
  - Implemented immutable, strictly validated YAML config loading matching `ARCHITECTURE.md` §2.1.
- **Why It Was Added / Changed:**
  - Establish a reproducible local dev/test environment and prevent silent config typos, type errors (e.g., `bool` passing `isinstance(..., int)`), mismatched vocab sizes, or odd `d_head` values before model code is written.
- **How It Works:**
  - `load_config(path: str | Path) -> ExperimentConfig` checks file existence, parses YAML via `yaml.safe_load` (blocking arbitrary object construction), and passes the parsed root object to `config_from_dict`.
  - `config_from_dict(raw)` validates exact required key sets at `root`, `model`, `tokenizer`, and `project` levels (rejecting both missing and unknown keys) and enforces strict primitive types (`bool` rejected for `int`/`float`).
  - Dataclasses are `@dataclass(frozen=True)` so mutating any attribute raises `FrozenInstanceError`.
  - `__post_init__` invariants: positive dimensions, `d_model % n_heads == 0`, even `d_head` (for RoPE pair rotation), `dropout in [0.0, 1.0)`, `rope_theta > 0`, `layer_norm_eps > 0`, distinct non-empty special tokens, `seed >= 0`, and `model.vocab_size == tokenizer.vocab_size`.
  - `ModelConfig.d_head` returns `d_model // n_heads` (`32` for baseline); `ExperimentConfig.to_dict()` returns a plain dictionary snapshot via `dataclasses.asdict`.
- **Tests Written & Verification:**
  - Import & smoke check in `.venv`: confirmed `torch 2.16.0+cpu` (`cuda: False`), `tokenizers 1.0.1`, `datasets 5.2.0`, `huggingface_hub 2.9.0`, `safetensors 0.8.0`, `yaml 6.0.5`, `pytest 9.2.0`, `pixir 0.1.0`, and `load_config("configs/model_4180k.yaml")` returned `pixir-4180k`, `d_head=32`, `hf=Sudhanshuu/pixir-4180k`.
  - Re-ran `.\.venv\Scripts\python.exe -m pip install -e . --no-deps` after SPDX fix → `EXIT=0`, zero warnings.
  - **Unit tests pending (Rule 2):** `tests/unit/test_config.py` is scheduled next in **Phase 0 · Day 1 · Hour 4**; `config.py` is not considered fully verified/ready to commit until Hour 4 tests pass.
- **Follow-ups / Known Limitations:**
  - Local machine is CPU-only; GPU training runs on Google Colab (Phase 0 · Day 2 · Hour 3 notebook check).
  - Note: Google Colab may run an older Python (3.11/3.12); `requires-python = ">=3.10"` preserves compatibility.
  - Proceed to **Phase 0 · Day 1 · Hour 4**: write and run `tests/unit/test_config.py`.


---

### Entry #0005 — Add and Pass Unit Tests for Strict Config Loader (`test_config.py`)
- **Date / Time:** 2027-01-01 11:36 (+05:30)
- **Schedule Slot:** Phase 0 · Day 01 · Hour 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0004`
- **Files & Symbols Touched:**
  - `tests/unit/test_config.py` — 12 test functions (45 parametrized cases total) covering `load_config`, `config_from_dict`, `ConfigError`, `ExperimentConfig.to_dict()`, and immutability
  - `TRACKER.md` — ticked Day 1 Hour 4 (`Phase 0`: `4 / 10h`, `TOTAL`: `4 / 240h`)
- **What Was Added / Changed:**
  - Added complete unit test suite verifying `configs/model_4180k.yaml` and `src/pixir/utils/config.py` per Rule 2 and `docs/TESTING_STRATEGY.md`.
- **Why It Was Added / Changed:**
  - Enforce Rule 2 (no code complete without passing tests) before finalizing Day 1 and committing to GitHub.
- **How It Works:**
  - Tests cover: baseline YAML exact values (`d_head == 32`, `hf_repo_id == "Sudhanshuu/pixir-4180k"`), `to_dict()` / YAML round-trip, missing file, malformed YAML, unsafe `!!python/object/apply` tag rejection via `yaml.safe_load`, non-mapping roots (`""`, list, scalar), missing & unknown keys across all sections, invalid types (including `bool` rejected for `int`/`float`, empty strings, float-as-int), `int` accepted for `float`, non-mapping section, all architectural invariants (positive dims, divisibility, even `d_head` for RoPE, dropout bounds, positive `rope_theta`/`layer_norm_eps`, distinct special tokens, vocab match, non-negative seed), and `FrozenInstanceError` immutability on every dataclass.
  - All tests are deterministic, offline, and use `tmp_path` fixtures with no external side effects.
- **Tests Written & Verification:**
  - File: `tests/unit/test_config.py`
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_config.py -q`
  - Result: **`45 passed in 0.17s`** (exit code `0`)
- **Follow-ups / Known Limitations:**
  - `src/pixir/utils/config.py` is now verified green under Rule 2.
  - Proceed to **Phase 0 · Day 1 · Hour 5**: owner review of uncommitted changes, secret check, update Hour 5 checkbox + Day 1 sign-off note, commit & push to `origin/main`.


---

### Entry #0006 — Close Phase 0 · Day 1 · Hour 5 (Sign-Off & Git Hygiene Check)
- **Date / Time:** 2027-01-01 11:41 (+05:30)
- **Schedule Slot:** Phase 0 · Day 01 · Hour 5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0002, #0003, #0004, #0005`
- **Files & Symbols Touched:**
  - `TRACKER.md` — Progress Dashboard (`Phase 0`: `5 / 10h`, `TOTAL`: `5 / 240h`), Day 1 Hour 5 checkbox, Day 1 End-of-Day Sign-Off Note
- **What Was Added / Changed:**
  - Marked Phase 0 · Day 1 complete (`5 / 5h`).
  - Verified project owner pushed Day 1 baseline + implementation commit `9a7b766` (`Pushing for day 1 with Basic config and the setups with rules and all`) to `origin/main` cleanly.
- **Why It Was Added / Changed:**
  - Complete Rule 10 daily Hour 5 closeout and confirm no secrets, virtual environments, or cache files entered version control (Rule 9).
- **How It Works:**
  - Verified `git status -s` was clean immediately after user push `9a7b766` and `git ls-files` matched zero `.env`, `.venv/`, `__pycache__`, or `.egg-info` entries.
  - Because `TRACKER.md` originally referenced Entry `#0002` before per-hour logging began, IDs `#0002`–`#0005` remain intact and this closeout is recorded sequentially as `#0006`.
- **Tests Written & Verification:**
  - `N/A — docs/sign-off only` (Day 1 code verified by `tests/unit/test_config.py` → `45 passed in 0.17s` in Entry `#0005`; git hygiene check passed with 0 disallowed tracked files).
- **Follow-ups / Known Limitations:**
  - Commit & push this Hour 5 sign-off update (`TRACKER.md` + `docs/DOCUMENTATION_LOG.md`) before or with Day 2.
  - Next block: **Phase 0 · Day 2 · Hour 1** (`src/pixir/utils/seed.py` & `src/pixir/utils/logging.py`).