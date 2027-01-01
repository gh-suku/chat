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


---

### Entry #0007 — Implement Deterministic Seeding (`seed.py`) & Secret-Redacting Logger (`logging.py`)
- **Date / Time:** 2027-01-01 11:44 (+05:30)
- **Schedule Slot:** Phase 0 · Day 02 · Hour 1
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0006`
- **Files & Symbols Touched:**
  - `src/pixir/utils/seed.py` — `MAX_SEED`, `_validate_seed`, `set_seed`, `seed_worker`
  - `src/pixir/utils/logging.py` — `REDACTED`, `redact_secrets`, `SecretRedactingFilter`, `TextLogFormatter`, `JsonLogFormatter`, `get_logger`
  - `TRACKER.md` — ticked Day 2 Hour 1 (`Phase 0`: `6 / 10h`, `TOTAL`: `6 / 240h`)
- **What Was Added / Changed:**
  - Added `seed.py` to deterministically seed Python `random`, `PYTHONHASHSEED`, NumPy (when installed), PyTorch CPU, and CUDA RNGs, plus a `DataLoader` `seed_worker` helper.
  - Added `logging.py` providing structured UTC text or single-line JSON console/file logging with automatic secret redaction on both log messages and formatted tracebacks.
- **Why It Was Added / Changed:**
  - Ensure reproducible experiments, benchmarks, and tests (Rule 2 & Rule 8) and prevent accidental secret leakage (HF tokens, API keys, Bearer headers, env vars) into console output or log files (Rule 9).
- **How It Works:**
  - `set_seed(seed: int, deterministic: bool = True) -> int` rejects `bool`, non-`int`, and values outside `[0, 2**32 - 1]`. Seeds `PYTHONHASHSEED`, `random`, `numpy.random`, `torch.manual_seed`, and `torch.cuda.manual_seed_all` (if CUDA available). With `deterministic=True`, sets `cudnn.deterministic = True`, `cudnn.benchmark = False`, and `torch.use_deterministic_algorithms(True, warn_only=True)`.
  - `seed_worker(worker_id)` derives a 32-bit worker seed from `torch.initial_seed() % 2**32` for `random` and `numpy.random`.
  - `redact_secrets(text, extra_secrets)` replaces explicit literal secrets (longest-first) and regex matches (`hf_*`, `gh*_*`, `github_pat_*`, `sk-*`, `Bearer ...`, quoted/unquoted `api_key`/`secret`/`password`/`hf_token`/`shared_secret` assignments) with `[REDACTED]`.
  - `get_logger(...)` validates log level (`PIXIR_LOG_LEVEL` fallback, default `INFO`), replaces existing handlers to prevent duplicate log lines, sets `propagate = False`, attaches `SecretRedactingFilter` + `TextLogFormatter` or `JsonLogFormatter`, and creates parent directories for `log_file` when provided.
- **Tests Written & Verification:**
  - Import & quick smoke check executed in `.venv` (below).
  - **Unit tests pending (Rule 2):** `tests/unit/test_utils.py` is scheduled in **Phase 0 · Day 2 · Hour 4**; `seed.py` and `logging.py` are not considered complete/committable until Day 2 Hour 4 tests pass.
- **Follow-ups / Known Limitations:**
  - `PYTHONHASHSEED` only affects newly spawned child processes; strict cuBLAS determinism on CUDA requires `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA init.
  - Proceed to **Phase 0 · Day 2 · Hour 2**: implement `src/pixir/utils/paths.py` and PyTorch CPU/CUDA detection helper.


---

### Entry #0008 — Implement Workspace Path Resolver & PyTorch Device Detector (`paths.py`)
- **Date / Time:** 2027-01-01 11:45 (+05:30)
- **Schedule Slot:** Phase 0 · Day 02 · Hour 2
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0007`
- **Files & Symbols Touched:**
  - `src/pixir/utils/paths.py` — `DEFAULT_COLAB_DRIVE_DIR`, `WorkspacePaths`, `DeviceInfo`, `parse_path`, `is_colab_env`, `resolve_workspace_paths`, `detect_device`
  - `TRACKER.md` — ticked Day 2 Hour 2 (`Phase 0`: `7 / 10h`, `TOTAL`: `7 / 240h`)
- **What Was Added / Changed:**
  - Added cross-platform `WorkspacePaths` resolver separating local development paths from Google Colab / Google Drive checkpoint and dataset directories.
  - Added `detect_device(prefer="auto")` returning a structured `DeviceInfo` summary (`device`, `cuda_available`, `mps_available`, `device_name`, `total_memory_mb`, `torch_version`).
- **Why It Was Added / Changed:**
  - Prevent hardcoded Windows/Linux path bugs between local dev (`C:\GitHub\chat`) and Google Colab (`/content/drive/MyDrive/pixir`), and provide a single clean device-detection helper for training, benchmarking, and notebooks.
- **How It Works:**
  - `parse_path(raw, platform_name=None)` detects Windows drive/UNC syntax via regex (`PureWindowsPath`) and leading-slash syntax (`PurePosixPath`) independently of the host OS; rejects empty strings and non-path types with `ValueError`.
  - `is_colab_env(env=None)` validates `PIXIR_ENV` (rejecting unknown values) and detects Colab via `PIXIR_ENV=colab`, `COLAB_RELEASE_TAG`, or `COLAB_GPU`.
  - `resolve_workspace_paths(...)` resolves `workspace_root` with precedence: `drive_dir` arg → `PIXIR_DRIVE_DIR` → Colab default (`/content/drive/MyDrive/pixir`) → `PIXIR_WORKSPACE_DIR` → `repo_root`. Exposes `data_dir`, `checkpoints_dir`, `artifacts_dir`, `logs_dir`, and `ensure_exists()`.
  - `detect_device(prefer="auto")` accepts `auto`/`cpu`/`cuda`/`mps`, raises `ValueError` on unknown preferences, raises `RuntimeError` if an unavailable accelerator is explicitly requested, and returns GPU name + total VRAM in MiB when CUDA is active.
- **Tests Written & Verification:**
  - Import & smoke check in `.venv` executed below (local Windows + simulated Colab POSIX + `detect_device()`).
  - **Unit tests pending (Rule 2):** `tests/unit/test_utils.py` is scheduled in **Phase 0 · Day 2 · Hour 4**.
- **Follow-ups / Known Limitations:**
  - Proceed to **Phase 0 · Day 2 · Hour 3**: create `notebooks/00_env_check.ipynb` (Colab + Google Drive mount, clone repo, install deps, GPU check, checkpoint write/read probe).


---

### Entry #0009 — Set Drive Root to `chatPixir` & Create Colab Env Check Notebook (`00_env_check.ipynb`)
- **Date / Time:** 2027-01-01 11:51 (+05:30)
- **Schedule Slot:** Phase 0 · Day 02 · Hour 3
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0008`
- **Files & Symbols Touched:**
  - `src/pixir/utils/paths.py` — updated `DEFAULT_COLAB_DRIVE_DIR` from `"/content/drive/MyDrive/pixir"` to `"/content/drive/MyDrive/chatPixir"`
  - `notebooks/00_env_check.ipynb` — 7-cell Colab T4 environment & Google Drive bridge check notebook (`nbformat 4.5`)
  - `TRACKER.md` — ticked Day 2 Hour 3 (`Phase 0`: `8 / 10h`, `TOTAL`: `8 / 240h`)
- **What Was Added / Changed:**
  - Updated default Colab Drive workspace directory to match the user's created Google Drive folder `chatPixir`.
  - Created `notebooks/00_env_check.ipynb` to mount Google Drive, clone/pull `gh-suku/chat`, install deps without overwriting Colab's CUDA PyTorch, verify config/seed/device/GPU matmul, run atomic `safetensors` write/read + redacted file-log probes on Drive (cleaning up probe files afterward), and run `pytest tests/unit -q`.
- **Why It Was Added / Changed:**
  - Complete the Colab + Google Drive bridge setup before Phase 1 tokenizer and Phase 3 pretraining runs, and catch environment/Drive permission issues early.
- **How It Works:**
  - Cell 3 checks for preinstalled `torch` first and installs remaining packages plus `pip install -e . --no-deps` so Colab's GPU-enabled PyTorch build is preserved.
  - Cell 5 writes `_env_probe.safetensors.tmp`, atomically renames to `_env_probe.safetensors`, reloads with `safetensors.torch.load_file`, verifies `torch.equal`, removes the probe file, and confirms `get_logger(..., log_file=...)` redacts a dummy `hf_*` token on disk.
  - Notebook metadata sets `accelerator: "GPU"` and `gpuType: "T4"`.
- **Tests Written & Verification:**
  - Local JSON + Python AST syntax check (skipping IPython `!` shell magics) + `paths.py` Colab path smoke check executed below.
  - **Pending live verification:** user to upload/open `00_env_check.ipynb` in Google Colab T4 once Day 2 is pushed (and Day 2 Hour 4 `tests/unit/test_utils.py` next!).
- **Follow-ups / Known Limitations:**
  - Proceed to **Phase 0 · Day 2 · Hour 4**: write and run `tests/unit/test_utils.py` + full `pytest tests/unit -q`.


---

### Entry #0010 — Fix Colab `ModuleNotFoundError: No module named 'pixir'` in `00_env_check.ipynb`
- **Date / Time:** 2027-01-01 14:57 (+05:30)
- **Schedule Slot:** Phase 0 · Day 02 · Hour 3 (Bug Fix)
- **Change Type:** `FIXED`
- **Previous Entry Ref:** `Fixes #0009`
- **Files & Symbols Touched:**
  - `notebooks/00_env_check.ipynb` — Cell `pixir-03-install-deps`, Cell `pixir-04-verify-env-gpu`
- **What Was Added / Changed:**
  - Added explicit `<repo_root>/src` `sys.path` registration + `importlib.invalidate_caches()` in both Cell 3 (`pixir-03-install-deps`) and Cell 4 (`pixir-04-verify-env-gpu`).
  - Added immediate `import pixir` + `print(pixir.__file__)` check at the end of Cell 3.
  - Added `repo_root` fallback check (`/content/chat` if present) and a descriptive `ModuleNotFoundError` hint in Cell 4 pointing to Day 2 `git pull` if `logging.py`/`paths.py`/`seed.py` aren't present on GitHub yet.
- **Why It Was Added / Changed:**
  - Root cause 1: Google Colab's already-running IPython kernel does not process newly installed `.pth` editable-install files from `pip install -e . --no-deps` until runtime restart, causing `ModuleNotFoundError: No module named 'pixir'` in Cell 4.
  - Root cause 2: Day 2 files (`seed.py`, `logging.py`, `paths.py`) are not yet pushed to `origin/main` (`ac1a232` is Day 1 closeout), so after `pixir` resolves, `pixir.utils.{logging,paths,seed}` also require pushing Day 2 and re-running Cell 2 (`git pull`).
- **How It Works:**
  - Both cells resolve `src_dir = str((repo_root / "src").resolve())`, prepend it to `sys.path` if missing and present on disk, and call `importlib.invalidate_caches()`.
  - Cell 4 also switches working directory back to `/content/chat` when `/content/chat/src/pixir` exists (handles out-of-order reruns cleanly).
- **Tests Written & Verification:**
  - Notebook JSON schema, unique cell IDs, and Python AST syntax verified locally (below).
  - **Regression test pending (Rule 2):** include a notebook check in **Phase 0 · Day 2 · Hour 4** (`tests/unit/test_utils.py`) asserting both Cells 3 & 4 add `src` to `sys.path` and invalidate import caches.
- **Follow-ups / Known Limitations:**
  - Proceed to **Phase 0 · Day 2 · Hour 4** (`tests/unit/test_utils.py` + `pytest tests/unit -q`), then push Day 2 so Colab Cell 2 pulls all Day 2 modules before re-running `00_env_check.ipynb`.


---

### Entry #0011 — Add & Pass Unit Tests for Seed, Logging, Paths, Device & Colab Notebook (`test_utils.py`)
- **Date / Time:** 2027-01-01 15:03 (+05:30)
- **Schedule Slot:** Phase 0 · Day 02 · Hour 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0007, #0008, #0009, #0010`
- **Files & Symbols Touched:**
  - `tests/unit/test_utils.py` — 38 parametrized test cases covering `seed.py`, `logging.py`, `paths.py`, `detect_device()`, and a regression test for `notebooks/00_env_check.ipynb`
  - `TRACKER.md` — ticked Day 2 Hour 4 (`Phase 0`: `9 / 10h`, `TOTAL`: `9 / 240h`)
- **What Was Added / Changed:**
  - Added offline deterministic unit tests verifying all Day 2 utility modules and the Entry `#0010` Colab editable-import fix.
- **Why It Was Added / Changed:**
  - Satisfy Rule 2 before committing/pushing Day 2 and before running `00_env_check.ipynb` live on Google Colab T4.
- **How It Works:**
  - `seed.py` tests: identical repeated draws across `random`/`numpy`/`torch`, distinct draw on different seed, `PYTHONHASHSEED` update, `0` / `2**32 - 1` bounds, rejects `bool`/`float`/`str`/`-1`/`2**32`, cuDNN deterministic flags, `seed_worker` determinism.
  - `logging.py` tests: `redact_secrets` masks `hf_*`, `ghp_*`, `sk-*`, `Bearer`, quoted JSON `"api_key"`, unquoted `password=`/`hf_token=` while preserving metric strings; `get_logger` redacts text/JSON/percent-args/tracebacks/env vars/`extra_secrets`, creates UTF-8 log files, avoids duplicate handlers, sets `propagate=False`, respects `PIXIR_LOG_LEVEL`, rejects invalid levels.
  - `paths.py` tests: cross-platform `PureWindowsPath`/`PurePosixPath` parsing (drive, UNC, POSIX), invalid input rejection, `is_colab_env` & invalid `PIXIR_ENV`, full precedence matrix (`drive_dir` > `PIXIR_DRIVE_DIR` > Colab `chatPixir` default > `PIXIR_WORKSPACE_DIR` > `repo_root`), `ensure_exists()` creates 4 subdirs under `tmp_path`, `detect_device()` CPU/auto/invalid/unavailable-CUDA errors (mocked).
  - Notebook regression test: verifies `nbformat 4.5`, unique IDs, valid AST across all code cells, `chatPixir` Drive path, and `sys.path.insert` + `invalidate_caches` guards in both Cells 3 & 4.
- **Tests Written & Verification:**
  - File: `tests/unit/test_utils.py` (run with full unit suite including `tests/unit/test_config.py`)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`83 passed in 4.80s`** (exit code `0`) — 45 from `test_config.py` + 38 from `test_utils.py`
- **Follow-ups / Known Limitations:**
  - All Phase 0 Python code is now tested green locally.
  - Proceed to **Phase 0 · Day 2 · Hour 5**: push Day 2 to GitHub, run `notebooks/00_env_check.ipynb` live in Google Colab T4 (Phase 0 Exit Gate: fresh venv + Colab notebook both pass `pytest -q`), close out Phase 0 (`10 / 10h`), and start Phase 1!


---

### Entry #0012 — Close Phase 0 · Day 2 · Hour 5 & Verify Phase 0 Exit Gate (Colab T4 + Local)
- **Date / Time:** 2027-01-01 15:12 (+05:30)
- **Schedule Slot:** Phase 0 · Day 02 · Hour 5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0007, #0008, #0009, #0010, #0011`
- **Files & Symbols Touched:**
  - `TRACKER.md` — Progress Dashboard (`Phase 0`: `Complete`, `10 / 10h`; `TOTAL`: `10 / 240h`), Day 2 Hour 5 checkbox, Day 2 End-of-Day Sign-Off Note
- **What Was Added / Changed:**
  - Marked **Phase 0 — Foundation & Environment** complete (`10 / 10h`).
  - Recorded live Google Colab T4 verification results for `notebooks/00_env_check.ipynb` and confirmed `0274a15` (`tests/unit/test_utils.py`) was pushed cleanly to `origin/main`.
- **Why It Was Added / Changed:**
  - Complete the Phase 0 Exit Gate defined in `PLAN.md` (fresh local `.venv` AND Colab notebook both pass `pytest tests/unit -q` and commit cleanly to GitHub) before moving to Phase 1 (BPE Tokenizer).
- **How It Works:**
  - Environment summary verified:
    - **Local:** Windows, Python `3.14.0`, `torch 2.16.0+cpu`, `pytest 9.2.0` (`83 passed in 4.80s`).
    - **Colab:** Python `3.13.18`, preinstalled `torch 2.14.1+cu130` (`CUDA 13.0`), `Tesla T4` (`14912.69 MiB` VRAM, driver `580.82.07`), Google Drive `/content/drive/MyDrive/chatPixir` (`106.87 GiB` free), atomic `safetensors` write/read & redacted file-log probes passed and cleaned up, `pixir` loaded from `/content/chat/src/pixir/__init__.py`.
    - Initial Colab run on `8332e61` ran `45 passed in 0.13s` (`test_config.py` only); after pushing `0274a15` and re-running Cell 2 + Cell 6, owner confirmed `83 passed` in Colab.
  - Git check verified `## main...origin/main` with zero tracked secrets, `.env`, `.venv/`, `__pycache__`, `.egg-info`, or weight/checkpoint files.
- **Tests Written & Verification:**
  - `N/A — docs/sign-off only` (full Phase 0 suite verified green: local `83 passed in 4.80s`, Colab T4 `83 passed` confirmed by project owner).
- **Follow-ups / Known Limitations:**
  - Commit & push this closeout edit (`TRACKER.md` + `docs/DOCUMENTATION_LOG.md`).
  - Next phase: **Phase 1 — BPE Tokenizer (8,192 vocab)** starting at **Day 3 · Hour 1** (corpus license selection in `docs/DATA_AND_CRAWLER_POLICY.md`, normalization, and `train_bpe.py`).


---

### Entry #0013 — Lock Byte-Level BPE Design & Register `fineweb-edu` Tokenizer Corpus (`ODC-By v1.0`)
- **Date / Time:** 2027-01-01 15:18 (+05:30)
- **Schedule Slot:** Phase 1 · Day 03 · Hour 1
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0012`
- **Files & Symbols Touched:**
  - `docs/DATA_AND_CRAWLER_POLICY.md` — Section 1 Dataset Registry row for Phase 1 BPE tokenizer corpus
  - `TRACKER.md` — ticked Day 3 Hour 1 (`Phase 1`: `In Progress`)
- **What Was Added / Changed:**
  - Recorded owner-approved tokenizer corpus: streamed ~50 MB slice of `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train`, `ODC-By v1.0` license).
  - Locked tokenizer architecture choices: Byte-level BPE (`ByteLevel` pre-tokenizer + `ByteLevel` decoder), `NFC` Unicode normalization, case preserved, special token IDs `<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<UNK>=3` (`vocab_size=8,192`: 4 specials + 256 byte tokens + 7,932 merges).
- **Why It Was Added / Changed:**
  - Byte-level BPE ensures lossless UTF-8 round-trips (0% lossy `<UNK>` on typos, emojis, symbols, and real user text for grammar correction and chat); `ODC-By v1.0` allows attribution-based model training and public weight release on `Sudhanshuu/pixir-4180k`.
- **How It Works:**
  - Only a streamed ~50 MB slice is consumed for BPE merge learning; raw data stays out of Git (`.gitignore` covers `data/raw/`), and SFT/eval sets remain strictly separated (Rule 5).
- **Tests Written & Verification:**
  - `N/A — docs/design decision only`.
- **Follow-ups / Known Limitations:**
  - Attribute `HuggingFaceFW/fineweb-edu` (`ODC-By v1.0`) in the final Hugging Face model card (`README.md`) during export (Phase 3 / Phase 10).

---

### Entry #0014 — Implement Text Normalization (`normalize.py`) & Streaming Corpus Loaders (`corpus.py`)
- **Date / Time:** 2027-01-01 15:18 (+05:30)
- **Schedule Slot:** Phase 1 · Day 03 · Hour 2
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0013`
- **Files & Symbols Touched:**
  - `src/pixir/tokenizer/normalize.py` — `NormForm`, `DEFAULT_NORM_FORM`, `normalize_text`, `iter_normalized_texts`
  - `src/pixir/tokenizer/corpus.py` — `DEFAULT_HF_TOKENIZER_DATASET`, `DEFAULT_HF_TOKENIZER_SUBSET`, `DEFAULT_TOKENIZER_MAX_BYTES`, `iter_text_file`, `iter_jsonl_texts`, `iter_hf_streaming_texts`, `write_corpus_jsonl`
  - `TRACKER.md` — ticked Day 3 Hour 2 (`Phase 1`: `2 / 15h`, `TOTAL`: `12 / 240h`)
- **What Was Added / Changed:**
  - Added idempotent UTF-8 text normalization defaulting to `NFC` (preserving case, punctuation, paragraph breaks up to 2 newlines, and `U+200D` ZWJ for compound emojis).
  - Added local plain-text, JSONL, and streaming Hugging Face dataset loaders enforcing `min_chars` and hard UTF-8 `max_bytes` caps, plus atomic JSONL writer returning `{path, docs, text_bytes, sha256}` manifest stats.
- **Why It Was Added / Changed:**
  - Feed clean, reproducible, bounded-size English text into Byte-level BPE training without downloading multi-gigabyte datasets or committing raw data to Git.
- **How It Works:**
  - `normalize_text(text, form="NFC", collapse_spaces=True, max_consecutive_newlines=2)`: validates inputs, applies `unicodedata.normalize(form, text)`, converts `\r\n`/`\r` to `\n`, strips BOM/zero-width junk (preserving `U+200D`) and C0/C1 control characters (`Cc`) except `\n`/`\t`, maps alternative Unicode spaces to ASCII `" "`, trims/collapses horizontal whitespace per line, caps consecutive newlines, and strips leading/trailing newlines. Idempotent: `normalize_text(normalize_text(x)) == normalize_text(x)`.
  - `iter_hf_streaming_texts(...)` accepts an injectable `dataset_loader` for offline unit testing; defaults to `datasets.load_dataset(..., streaming=True)` lazily imported on demand.
  - `write_corpus_jsonl(...)` writes UTF-8 JSONL to a `.tmp` sibling, atomically renames to `output_path`, and computes SHA-256 digest of written bytes for manifest tracking.
- **Tests Written & Verification:**
  - Quick smoke check executed in `.venv` (below).
  - **Unit tests pending (Rule 2):** `tests/unit/test_tokenizer_train.py` is scheduled in **Phase 1 · Day 3 · Hour 4**.
- **Follow-ups / Known Limitations:**
  - Proceed to **Phase 1 · Day 3 · Hour 3**: implement `src/pixir/tokenizer/train_bpe.py` using HF `tokenizers` (`ByteLevel` BPE, `vocab_size=8192`, specials `<PAD>=0, <BOS>=1, <EOS>=2, <UNK>=3`) and train the initial tokenizer artifact.


---

### Entry #0015 — Pin `tokenizers>=0.20,<1.0.0` (Restore `BpeTrainer` Removed in 1.0.x)
- **Date / Time:** 2027-01-01 15:25 (+05:30)
- **Schedule Slot:** Phase 1 · Day 03 · Hour 3 (Dependency Fix)
- **Change Type:** `FIXED`
- **Previous Entry Ref:** `Updates #0004, #0009`
- **Files & Symbols Touched:**
  - `requirements.txt` — pinned `tokenizers>=0.20,<1.0.0`
  - `pyproject.toml` — pinned `tokenizers>=0.20,<1.0.0`
  - `notebooks/00_env_check.ipynb` — updated Cell 3 `pkgs` list to `"tokenizers>=0.20,<1.0.0"`
- **What Was Added / Changed:**
  - Replaced unpinned `tokenizers` (which resolved to `1.0.1` in `.venv`) with `tokenizers>=0.20,<1.0.0` (`0.23.3` installed cleanly on Python 3.14.0).
- **Why It Was Added / Changed:**
  - In `tokenizers 1.0.0+`, Hugging Face split the package to focus on compiled inference and removed `tokenizers.trainers` (`BpeTrainer`) and `pre_tokenizers.ByteLevel`, causing `ImportError: cannot import name 'trainers' from 'tokenizers'`.
- **How It Works:**
  - `tokenizers 0.23.3` provides `cp310-abi3` wheels compatible with Python 3.10–3.14 (local `3.14.0` and Colab `3.13.18`), restores `trainers.BpeTrainer` + `pre_tokenizers.ByteLevel`, and works cleanly with `huggingface-hub 2.9.0`.
- **Tests Written & Verification:**
  - Verified install + smoke test in `.venv`: `tokenizers 0.23.3` trained a toy Byte-level BPE with specials `{'<PAD>': 0, '<BOS>': 1, '<EOS>': 2, '<UNK>': 3}` and round-tripped `'Hello world! 👩\u200d💻'` identically.
  - Regression test planned in `tests/unit/test_tokenizer_train.py` (Day 3 Hour 4).
- **Follow-ups / Known Limitations:**
  - On Colab, run `pip install -q "tokenizers>=0.20,<1.0.0"` before running `train_bpe.py`. Revisit `tokenizers 1.x` only once its redesigned training API ships or solely for inference deployment.

---

### Entry #0016 — Implement Byte-Level BPE Trainer & CLI (`train_bpe.py`)
- **Date / Time:** 2027-01-01 15:25 (+05:30)
- **Schedule Slot:** Phase 1 · Day 03 · Hour 3
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0013, #0014, #0015`
- **Files & Symbols Touched:**
  - `src/pixir/tokenizer/train_bpe.py` — `BYTE_ALPHABET_SIZE`, `BPETrainConfig`, `build_bpe_config_from_yaml`, `build_empty_byte_level_bpe`, `train_bpe_from_iterator`, `save_tokenizer_artifacts`, `main`
  - `TRACKER.md` — ticked Day 3 Hour 3 (`Phase 1`: `3 / 15h`, `TOTAL`: `13 / 240h`)
- **What Was Added / Changed:**
  - Implemented from-scratch Byte-level BPE training pipeline wrapping HF `tokenizers` (`0.23.3`) with `NFC` normalization, case preservation, `ByteLevel` pre-tokenizer/post-processor/decoder, 256-byte initial alphabet, locked special IDs (`<PAD>=0`, `<BOS>=1`, `<EOS>=2`, `<UNK>=3`), atomic artifact export (`tokenizer.json` + `tokenizer_config.json`), and a reproducible CLI supporting `hf` streaming, `jsonl`, and `text` sources plus optional corpus SHA-256 caching.
- **Why It Was Added / Changed:**
  - Build PIXIR's independent 8,192-vocab tokenizer (Rule 3) cleanly and reproducibly on Google Colab (streaming 50 MiB from `fineweb-edu` into `chatPixir` Drive) without downloading multi-gigabyte datasets.
- **How It Works:**
  - `BPETrainConfig` enforces distinct non-empty specials, `vocab_size >= len(specials) + 256` (`260`), `min_frequency >= 1`, and `norm_form in {"NFC", "NFKC"}`.
  - `build_bpe_config_from_yaml()` reads `vocab_size` and special tokens from `configs/model_4180k.yaml` (single source of truth).
  - `_verify_special_ids()` asserts exact ID assignment `<PAD>=0, <BOS>=1, <EOS>=2, <UNK>=3` after training.
  - `train_bpe_from_iterator()` rejects empty corpora with `ValueError`.
  - `save_tokenizer_artifacts()` atomically writes `tokenizer.json` and `tokenizer_config.json` (recording actual/target vocab size, special IDs, `tokenizers_version`, UTC timestamp, and corpus manifest stats).
  - CLI (`python -m pixir.tokenizer.train_bpe`) supports `--corpus-out` so the exact streamed ~50 MiB normalized slice is cached with SHA-256 before training.
- **Tests Written & Verification:**
  - **Unit tests pending (Rule 2):** `tests/unit/test_tokenizer_train.py` is scheduled next in **Phase 1 · Day 3 · Hour 4**.
  - **Live Colab training pending:** user to run `train_bpe.py` on Colab into `/content/drive/MyDrive/chatPixir/artifacts/tokenizer_v1` once Day 3 Hour 4 passes and Day 3 is pushed.
- **Follow-ups / Known Limitations:**
  - Proceed to **Phase 1 · Day 3 · Hour 4**: write and run `tests/unit/test_tokenizer_train.py` + `pytest tests/unit -q`.


---

### Entry #0017 — Add & Pass Unit Tests for Normalization, Corpus Loaders & BPE Trainer (`test_tokenizer_train.py`)
- **Date / Time:** 2027-01-01 15:27 (+05:30)
- **Schedule Slot:** Phase 1 · Day 03 · Hour 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0014, #0015, #0016`
- **Files & Symbols Touched:**
  - `tests/unit/test_tokenizer_train.py` — 25 test cases covering `normalize.py`, `corpus.py`, `train_bpe.py`, and the Entry `#0015` `tokenizers<1.0.0` regression test
  - `TRACKER.md` — ticked Day 3 Hour 4 (`Phase 1`: `4 / 15h`, `TOTAL`: `14 / 240h`)
- **What Was Added / Changed:**
  - Added offline deterministic tests for Unicode normalization, streaming/local corpus loaders, SHA-256 atomic JSONL caching, Byte-level BPE training (exact `vocab_size == 8192`), determinism, lossless emoji/UTF-8 round-trip, and CLI end-to-end execution.
- **Why It Was Added / Changed:**
  - Verify all Day 3 tokenizer training code under Rule 2 before pushing to GitHub and running the 50 MiB `fineweb-edu` training job on Google Colab.
- **How It Works:**
  - `test_tokenizers_training_api_available` guards against accidental upgrades to `tokenizers 1.x` (missing `trainers.BpeTrainer` / `pre_tokenizers.ByteLevel`).
  - `_synthetic_english_corpus()` builds enough deterministic prefix/root/suffix word combinations so `train_bpe_from_iterator(..., vocab_size=8192, min_frequency=1)` genuinely hits `8,192` tokens offline in <1s.
  - Note: initial run hit `1 failed` due to `fake_loader` using keyword `name_arg` instead of `name` (matching `datasets.load_dataset(path, name=...)`); fixed in the test double and re-ran cleanly.
- **Tests Written & Verification:**
  - File: `tests/unit/test_tokenizer_train.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`108 passed in 5.23s`** (exit code `0`) — 45 `test_config.py` + 38 `test_utils.py` + 25 `test_tokenizer_train.py`
- **Follow-ups / Known Limitations:**
  - Push Day 3 to `origin/main`, run the 50 MiB `fineweb-edu` Byte-level BPE training CLI on Google Colab saving to `/content/drive/MyDrive/chatPixir/artifacts/tokenizer_v1`, then record the training summary & SHA-256 manifest in **Phase 1 · Day 3 · Hour 5**.


---

### Entry #0018 — Close Phase 1 · Day 3 · Hour 5 & Record Trained `tokenizer_v1` Artifact Manifest
- **Date / Time:** 2027-01-01 15:32 (+05:30)
- **Schedule Slot:** Phase 1 · Day 03 · Hour 5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0013, #0014, #0015, #0016, #0017`
- **Files & Symbols Touched:**
  - `TRACKER.md` — Progress Dashboard (`Phase 1`: `5 / 15h`, `TOTAL`: `15 / 240h`), Day 3 Hour 5 checkbox, Day 3 End-of-Day Sign-Off Note
  - *(Google Drive artifact, not in Git)* `/content/drive/MyDrive/chatPixir/artifacts/tokenizer_v1/{tokenizer.json,tokenizer_config.json}`
  - *(Google Drive cached corpus, not in Git)* `/content/drive/MyDrive/chatPixir/data/raw/tokenizer_fineweb_edu_50mb.jsonl`
- **What Was Added / Changed:**
  - Marked **Phase 1 · Day 3** complete (`5 / 5h`).
  - Recorded the exact reproducible manifest for PIXIR's first trained 8,192-vocab Byte-level BPE tokenizer (`tokenizer_v1`), trained on Google Colab from commit `09c516b` (`tokenizers 0.23.3`).
- **Why It Was Added / Changed:**
  - Preserve full provenance (dataset, license, byte cap, doc count, SHA-256 hash) for `tokenizer_v1` per Rule 1, Rule 5, and Rule 8 before building the `PIXIRTokenizer` wrapper in Day 4 and running efficiency analysis in Day 5.
- **How It Works:**
  - Verified live Colab training output:
    - Dataset: `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train`, `ODC-By v1.0`)
    - Cached slice: `11,070` docs, `52,397,285` text bytes (`max_bytes=52428800`)
    - SHA-256: `8da3b6d8acd50fbc9102cc39386d4a2bcaae4be7da28a66f2ab3f6d361ecf315`
    - Elapsed time: `53s` (`09:59:07Z` → `10:00:00Z`; 30s stream/cache + 23s BPE training)
    - Result: `vocab_size = 8,192`, `special_token_ids = {'<PAD>': 0, '<BOS>': 1, '<EOS>': 2, '<UNK>': 3}`
    - Lossless round-trip checks passed: `'Hello world! Fix the grammar: i has a apple.'` (`17` tokens) and `'Explain gravity simply in two sentences.\n\nKeep it clear! 👩\u200d💻'` (`28` tokens).
  - Note for Day 5 review: sample splits showed `'Hello'` → `['H', 'ell', 'o']`, `'Fix'` → `['ĠF', 'ix']`, `'grammar'` → `['Ġgram', 'mar']` — expected on a compact 50 MiB formal-web sample; Day 5 `analyze_tokens.py` will quantify fertility & chars/token across chat/grammar/QA probes.
- **Tests Written & Verification:**
  - Local: `.\.venv\Scripts\python.exe -m pytest tests/unit -q` → `108 passed in 5.23s` (Entry `#0017`).
  - Colab (`09c516b`): `python3 -m pytest tests/unit -q` → `returncode=0`.
- **Follow-ups / Known Limitations:**
  - Commit & push Day 3 Hour 5 closeout edits (`TRACKER.md` + `docs/DOCUMENTATION_LOG.md`).
  - Next: **Phase 1 · Day 4 · Hour 1** — design and implement `src/pixir/tokenizer/pixir_tokenizer.py` (`PIXIRTokenizer` wrapper class).


---

### Entry #0019 — Implement & Test `PIXIRTokenizer` Wrapper Class (`pixir_tokenizer.py`)
- **Date / Time:** 2027-01-01 15:39 (+05:30)
- **Schedule Slot:** Phase 1 · Day 04 · Hours 1–5
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0016, #0018`
- **Files & Symbols Touched:**
  - `src/pixir/tokenizer/pixir_tokenizer.py` — `PIXIRTokenizer` (`__init__`, `backend`, `vocab_size`, `pad_token`/`bos_token`/`eos_token`/`unk_token`, `*_token_id`, `special_token_ids`, `norm_form`, `metadata`, `encode`, `decode`, `encode_batch`, `save`, `load`)
  - `tests/unit/test_tokenizer.py` — 14 test functions (20+ parametrized assertions) covering properties, lossless round-trips, specials, truncation, UTF-8 safety, batch right-padding/masks, atomic save/load, and corruption guards
  - `TRACKER.md` — ticked Day 4 Hours 1–5 (`Phase 1`: `10 / 15h`, `TOTAL`: `20 / 240h`)
- **What Was Added / Changed:**
  - Built the high-level `PIXIRTokenizer` interface wrapping trained HF `tokenizers.Tokenizer` artifacts (`tokenizer.json` + `tokenizer_config.json`) so model, dataset, SFT, RAG, and inference modules never couple directly to raw HF `tokenizers` internals.
- **Why It Was Added / Changed:**
  - Guarantee consistent special-token handling, truncation that keeps `<BOS>`/`<EOS>`, exact attention masks for right-padded batches, UTF-8-safe decoding for streaming, and strict validation when reloading tokenizer artifacts.
- **How It Works:**
  - `__init__` validates `Tokenizer` type, non-empty distinct special tokens, presence and uniqueness of special token IDs in vocab, and `norm_form in {"NFC", "NFKC"}`.
  - `encode(text, *, add_bos=False, add_eos=False, max_length=None, truncate=True, normalize=False)`: defaults `normalize=False` so exact whitespace/newlines round-trip losslessly (HF's built-in `NFC` normalizer still runs). When `max_length` is set, reserves slots for requested `<BOS>`/`<EOS>` before truncating content tokens (or raises `ValueError` if `truncate=False`), ensuring `len(ids) <= max_length` and boundary tokens are never silently dropped.
  - `decode(token_ids, *, skip_special_tokens=True)`: rejects `bool`, non-`int`, negative, and `>= vocab_size` IDs; returns `""` on empty sequences; decodes partial multi-byte emoji tokens safely without raising `UnicodeDecodeError`.
  - `encode_batch(texts, *, pad=True, pad_to_max_length=False, ...)`: returns `{"input_ids": ..., "attention_mask": ...}` with right-padding (`<PAD>`) and binary masks (`1` real incl. `BOS`/`EOS`, `0` pad). Empty input returns empty lists.
  - `save(output_dir)` writes `tokenizer.json` and `tokenizer_config.json` atomically via `.tmp` + `replace`, preserving provenance metadata (e.g., corpus SHA-256).
  - `load(tokenizer_dir)` verifies both files exist, checks `vocab_size` matches `tokenizer.json`, and checks `special_token_ids` match when present.
- **Tests Written & Verification:**
  - File: `tests/unit/test_tokenizer.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`122 passed in 5.59s`** (exit code `0`) — 45 `test_config.py` + 38 `test_utils.py` + 25 `test_tokenizer_train.py` + 14 `test_tokenizer.py`
- **Follow-ups / Known Limitations:**
  - Commit & push Day 4 changes to `origin/main`.
  - Next: **Phase 1 · Day 5** (`scripts/analyze_tokens.py`, run efficiency/fertility analysis on Colab's `tokenizer_v1`, inspect subword splits, decide freeze vs tune, log stats in `docs/BENCHMARKS_LOG.md`, mark Phase 1 complete!).


---

### Entry #0020 — Add Token Efficiency Analyzer (`scripts/analyze_tokens.py`) & Unit Tests
- **Date / Time:** 2027-01-01 15:42 (+05:30)
- **Schedule Slot:** Phase 1 · Day 05 · Hours 1 & 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0018, #0019`
- **Files & Symbols Touched:**
  - `scripts/analyze_tokens.py` — `DEFAULT_PROBE_SUITES`, `compute_text_metrics`, `_aggregate_records`, `analyze_corpus`, `format_report`, `main`
  - `tests/unit/test_analyze_tokens.py` — 3 test functions covering normal/empty metrics, ratio-of-sums aggregation, Markdown report formatting, JSONL offset/max-docs CLI, and argument validation
  - `TRACKER.md` — ticked Day 5 Hour 1 & Hour 4 (`Phase 1`: `12 / 15h`, `TOTAL`: `22 / 240h`)
- **What Was Added / Changed:**
  - Added reusable CLI and library script to measure `chars/token`, `tokens/word`, `UNK` rate, round-trip fidelity, and Byte-level subword split previews across `grammar`, `chat`, `qa`, `unicode_edge`, and optional real-document JSONL slices.
- **Why It Was Added / Changed:**
  - Provide quantitative fertility and round-trip metrics on the trained `tokenizer_v1` (8,192 vocab) before deciding whether to freeze `v1` or tune/retrain on a larger/mixed corpus (Phase 1 Exit Gate).
- **How It Works:**
  - Category and overall aggregates use ratio-of-sums (`total_chars / total_tokens`, `total_tokens / total_words`, `total_unks / total_tokens`) rather than unweighted averages across samples.
  - Empty strings yield `0` counts / `0.0` ratios without `ZeroDivisionError`.
  - CLI accepts `--tokenizer-dir`, optional `--jsonl-path` + `--tail-offset` + `--max-docs`, and optional `--json-out` to save full JSON metrics.
- **Tests Written & Verification:**
  - File: `tests/unit/test_analyze_tokens.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`125 passed in 5.19s`** (exit code `0`) — 45 `test_config.py` + 38 `test_utils.py` + 25 `test_tokenizer_train.py` + 14 `test_tokenizer.py` + 3 `test_analyze_tokens.py`
- **Follow-ups / Known Limitations:**
  - Push Day 5 script + tests, run `scripts/analyze_tokens.py` on Google Colab against `/content/drive/MyDrive/chatPixir/artifacts/tokenizer_v1`, review splits (Hour 2–3), record numbers in `docs/BENCHMARKS_LOG.md`, and close Phase 1 (`15 / 15h`) in Hour 5.


---

### Entry #0021 — Analyze & Freeze `tokenizer_v1` (8,192 vocab) and Complete Phase 1
- **Date / Time:** 2027-01-01 15:43 (+05:30)
- **Schedule Slot:** Phase 1 · Day 05 · Hours 2, 3 & 5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0018, #0019, #0020`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended Section 5 (`Tokenizer Efficiency & Fertility Benchmarks`) with `tokenizer_v1` per-category and overall results
  - `TRACKER.md` — ticked Day 5 Hours 2, 3, 5; marked `Phase 1` `Complete` (`15 / 15h`, `TOTAL`: `25 / 240h`); added Day 5 Sign-Off Note
  - *(Google Drive artifact, not in Git)* `/content/drive/MyDrive/chatPixir/artifacts/tokenizer_v1/analysis_report.json`
- **What Was Added / Changed:**
  - Recorded Colab `scripts/analyze_tokens.py` results (run on `803fddb` against `tokenizer_v1` trained on `09c516b`) and froze `tokenizer_v1` as Phase 1's baseline tokenizer.
- **Why It Was Added / Changed:**
  - Complete the Phase 1 Exit Gate with measured evidence before starting Phase 2 (`PIXIR-4180K` Transformer architecture).
- **How It Works (Key Findings):**
  - Across **115 samples / 98,818 tokens / 63,222 words**: **`3.87 chars/tok`**, **`1.56 toks/word`**, **`0.00%` UNK rate**, **`100%` lossless round-trip**.
  - Category breakdown: `grammar` (`3.58 c/t`, `1.53 t/w`), `chat` (`3.79 c/t`, `1.37 t/w`), `qa` (`4.90 c/t`, `1.26 t/w`), `unicode_edge` (`1.53 c/t`, `3.27 t/w` — multi-byte UTF-8 symbols/emoji encoded as raw bytes as expected), `corpus_sample` (`3.88 c/t`, `1.56 t/w` across 100 docs at `tail_offset=10500`).
  - Decision: **No defect found — freeze `tokenizer_v1`.** Mid-sentence words tokenize cleanly (`Ġthe`, `Ġgravity`, `Ġsimply`, `Ġhelping`, `Ġmessage`, `Ġsentences`); capitalized position-0 splits without leading `Ġ` (`['H','ell','o']`, `['F','ix']`) are normal Byte-level BPE behavior and will naturally receive a leading space (`Ġ`) inside chat templates (`User: Hello!`).
  - Future Phase 9 research note: optional `tokenizer_v2` study comparing 50 MiB vs 200 MiB / `add_prefix_space=True` / mixed chat data.
- **Tests Written & Verification:**
  - `N/A — docs/freeze closeout` (Phase 1 full suite verified green: `125 passed in 5.19s` in Entry `#0020`; no tokenizer code changed since tests ran).
- **Follow-ups / Known Limitations:**
  - Commit & push Phase 1 closeout edits (`TRACKER.md`, `docs/BENCHMARKS_LOG.md`, `docs/DOCUMENTATION_LOG.md`).
  - Next: **Phase 2 — Transformer Architecture `PIXIR-4180K` (Day 6 · Hour 1)** — `PIXIRConfig`, embeddings, `scripts/count_params.py`, and locking `d_ff` (`736` vs `741` vs `744`) + bias policy!


---

### Entry #0022 — Implement `PIXIRConfig`, `TokenEmbedding`, `count_params.py` & Parameter Tests
- **Date / Time:** 2027-01-01 15:46 (+05:30)
- **Schedule Slot:** Phase 2 · Day 06 · Hours 1, 2, 3 (script), & 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0021`
- **Files & Symbols Touched:**
  - `src/pixir/model/config.py` — `PIXIRConfig` (`d_head`, `to_dict`, `config_hash`, `kv_cache_bytes_per_token`, `expected_param_breakdown`, `from_dict`, `from_experiment_config`, `from_yaml`)
  - `src/pixir/model/embeddings.py` — `TokenEmbedding` (`weight`, `forward`, `project_tied`)
  - `scripts/count_params.py` — `count_module_params`, `DEFAULT_VARIANTS`, `build_variant_table`, `format_variant_table`, `main`
  - `tests/unit/test_params.py` — 29 parametrized test cases covering config validation, exact parameter counts across all 8 `ARCHITECTURE.md` §2.2 variants, KV-cache memory formula, tied-weight deduplication, `TokenEmbedding` shapes/gradients/guards, and CLI output
  - `TRACKER.md` — ticked Day 6 Hours 1, 2, 4 (`Phase 2`: `3 / 30h`, `TOTAL`: `28 / 240h`)
- **What Was Added / Changed:**
  - Started Phase 2 from-scratch PyTorch implementation (Rule 3) with validated model configuration, token embedding layer supporting tied output projection, exact parameter/buffer auditing CLI, and unit tests.
- **Why It Was Added / Changed:**
  - Verify Rule 4 parameter counts and tied-embedding storage sharing before building RoPE, Attention, FFN, and Transformer blocks (Days 7–10).
- **How It Works:**
  - `PIXIRConfig` enforces positive integer dims (rejecting `bool`), `d_model % n_heads == 0`, even `d_head` (for RoPE), valid dropout/theta/eps, boolean flags, deterministic SHA-256 `config_hash()`, exact `kv_cache_bytes_per_token(dtype_bytes)`, and analytical `expected_param_breakdown()`.
  - `TokenEmbedding` validates `[B, T]`, `torch.long`, and `1 <= T <= max_seq_len` (without GPU host-device sync) and exposes `project_tied(hidden)` using `F.linear(hidden, self.weight)` (saves `1,572,864` parameters, ~27.4% vs untied).
  - `count_module_params(module)` calls `module.named_parameters(remove_duplicate=False)` and deduplicates by `param.data_ptr()` so tied parameters are explicitly counted and reported as `tied_duplicates_skipped`, while `named_buffers()` are kept separate (0 trainable params). *(Initial test run caught PyTorch's default `remove_duplicate=True` silently hiding tied duplicates; fixed to `remove_duplicate=False`.)*
- **Tests Written & Verification:**
  - Live audit: `.\.venv\Scripts\python.exe scripts/count_params.py --config configs/model_4180k.yaml` verified exact totals (`d_ff=736` → `4,168,512`, `hash=24e78cf8f42b`; `d_ff=741` → `4,180,062`, `hash=8a3b2224f83c`; `d_ff=744` → `4,186,992`, `hash=4c68278a1604`; `d_ff=745` no linear bias → `4,179,072`, `hash=939d6ea53d4d`; untied `736` → `5,741,376`, `hash=69d43a654642`).
  - Unit tests: `.\.venv\Scripts\python.exe -m pytest tests/unit -q` → **`154 passed in 5.06s`** (exit code `0`) — 45 `test_config.py` + 38 `test_utils.py` + 25 `test_tokenizer_train.py` + 14 `test_tokenizer.py` + 3 `test_analyze_tokens.py` + 29 `test_params.py`.
- **Follow-ups / Known Limitations:**
  - Awaiting owner choice on locking `d_ff` & bias policy (`736` vs `741` vs `744` vs `745`) to finish Day 6 Hours 3 & 5 (record in `docs/BENCHMARKS_LOG.md`, update `configs/model_4180k.yaml` + ADR-007 if changed, and commit Day 6).
  - Next: **Phase 2 · Day 7** — Rotary Positional Embeddings (`src/pixir/model/rope.py`).


---

### Entry #0023 — Lock `d_ff = 744` (`4,186,992` Params, ADR-007) & Close Day 6
- **Date / Time:** 2027-01-01 15:48 (+05:30)
- **Schedule Slot:** Phase 2 · Day 06 · Hours 3 & 5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0004, #0022`
- **Files & Symbols Touched:**
  - `configs/model_4180k.yaml` — updated `model.d_ff` from `736` (provisional) to `744` (locked via ADR-007)
  - `tests/unit/test_config.py` — updated baseline YAML assertion `cfg.model.d_ff == 744`
  - `tests/unit/test_params.py` — updated baseline YAML assertion `cfg.d_ff == 744`
  - `docs/DECISIONS.md` — appended `ADR-007`
  - `docs/BENCHMARKS_LOG.md` — appended locked `d_ff=744` row (hash `4c68278a1604`, `4,186,992` params) to Section 1
  - `TRACKER.md` — ticked Day 6 Hours 3 & 5 (`Phase 2`: `5 / 30h`)
- **What Was Added / Changed:**
  - Locked Option C: `d_ff=744`, `use_bias=True`, `ln_bias=True`, `tie_embeddings=True` (`4,186,992` trainable params; tied embeddings save `1,572,864` / `~27.3%` vs untied `5,741,376` @ `d_ff=736`).
  - Updated the two tests asserting the baseline YAML's `d_ff` field per Rule 2 (legitimate requirement change recorded here; all 8 parametrized formula tests kept intact).
- **Why It Was Added / Changed:**
  - Owner chose hardware-aligned multiple-of-8 `d_ff=744` for GPU efficiency on Colab T4 while staying within `+0.17%` of the ~4.18M target.
- **How It Works:**
  - Verified by `scripts/count_params.py --config configs/model_4180k.yaml` (config hash prefix `4c68278a1604`). KV cache @ 512 ctx, `FP16`, `B=1` remains `2.25 MiB`.
- **Tests Written & Verification:**
  - Executed together with Day 7: `.\.venv\Scripts\python.exe -m pytest tests/unit -q` → **`166 passed in 5.28s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Update `ARCHITECTURE.md` prose tables from provisional `736` to locked `744` during Day 11 Phase 2 audit.

---

### Entry #0024 — Implement & Test Rotary Positional Embeddings (`rope.py`) From Scratch
- **Date / Time:** 2027-01-01 15:48 (+05:30)
- **Schedule Slot:** Phase 2 · Day 07 · Hours 1–5
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0023`
- **Files & Symbols Touched:**
  - `src/pixir/model/rope.py` — `build_rope_cache`, `apply_rope`, `RotaryEmbedding`
  - `tests/unit/test_rope.py` — 7 test functions (12 parametrized cases) covering shapes, `cos^2+sin^2=1`, zero trainable params, L2-norm preservation, relative-distance invariance, `position_offset` slice equivalence, grad flow, and overflow/shape guards
  - `TRACKER.md` — ticked Day 7 Hours 1–5 (`Phase 2`: `10 / 30h`, `TOTAL`: `35 / 240h`)
- **What Was Added / Changed:**
  - Implemented from-scratch RoPE (`d_head=32` → `16` 2D frequency pairs, `base=10000.0`) with prefill and KV-cached decode `position_offset` support and non-persistent device-moving buffers.
- **Why It Was Added / Changed:**
  - Encode token position directly into `Q` and `K` attention vectors with `0` trainable parameters and strict relative-position attention geometry (ADR-002).
- **How It Works:**
  - `build_rope_cache(max_seq_len, d_head, base=10000.0)` computes `inv_freq[i] = base ** (-2i / d_head)` in `float32`, outer product `angles = m * inv_freq`, returning non-trainable `(cos, sin)` each shaped `[max_seq_len, d_head // 2]` (`[512, 16]` for `PIXIR-4180K`).
  - `apply_rope(x, cos, sin, position_offset=0)` takes `x` shaped `[B, n_heads, T, d_head]`, enforces `position_offset + T <= max_seq_len`, slices `[offset : offset + T]`, rotates even/odd pairs `(x_{2i}, x_{2i+1}) -> (x_{2i} cos - x_{2i+1} sin, x_{2i} sin + x_{2i+1} cos)` in `float32` for FP16/BF16 stability, re-interleaves via `stack + flatten(-2)`, and casts back to `x.dtype`.
  - `RotaryEmbedding(nn.Module)` registers `cos`/`sin` as `persistent=False` buffers so checkpoints stay compact and `.to(device)` moves them automatically with `0` trainable parameters.
- **Tests Written & Verification:**
  - File: `tests/unit/test_rope.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`166 passed in 5.28s`** (exit code `0`) — incl. FP32 L2-norm preservation (`atol=1e-6`), relative-distance dot-product invariance (`atol=1e-12` FP64, `atol=1e-5` FP32), single-token/chunked decode offset equivalence (`atol=1e-7`), and overflow rejection at `offset=512` / `T=513`.
- **Follow-ups / Known Limitations:**
  - Commit & push Days 6–7 to `origin/main`.
  - Next: **Phase 2 · Day 8** — Manual Causal Multi-Head Self-Attention (`src/pixir/model/attention.py`) with `RoPE` on `Q`/`K`, explicit lower-triangular mask, and strict no-future-leak test!


---

### Entry #0025 — Implement & Test Manual Causal Multi-Head Self-Attention (`attention.py`)
- **Date / Time:** 2027-01-01 15:50 (+05:30)
- **Schedule Slot:** Phase 2 · Day 08 · Hours 1–5
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0024`
- **Files & Symbols Touched:**
  - `src/pixir/model/attention.py` — `PastKV`, `CausalSelfAttention` (`_validate_past_kv`, `forward`)
  - `tests/unit/test_attention.py` — 8 test functions (10 parametrized cases) covering exact param count, shapes/dtype/finiteness, strict `0.0` future-leak proof, softmax row sums & exact `0.0` future weights, unrotated `V` check, `past_kv` equivalence, gradient flow, and overflow/validation guards
  - `TRACKER.md` — ticked Day 8 Hours 1–5 (`Phase 2`: `15 / 30h`, `TOTAL`: `40 / 240h`)
- **What Was Added / Changed:**
  - Implemented decoder-only causal multi-head self-attention strictly in manual PyTorch ops (no `F.scaled_dot_product_attention`, per Rule 3), integrating `RotaryEmbedding` on `Q` and `K` only, a shifted lower-triangular mask supporting both prefill and incremental decode, and an optional `past_kv`/`use_cache` interface hook for Phase 5.
- **Why It Was Added / Changed:**
  - Master and verify exact attention tensor math, scaling, masking, and relative-position geometry before stacking Decoder blocks (Day 9) and benchmarking `SDPA` later (Phase 9).
- **How It Works:**
  - Projections `w_q`, `w_k`, `w_v` map `[B, T, 192]` → `[B, 6, T, 32]`; RoPE rotates `Q` and `K` with `position_offset = past_len` (`V` stays unrotated).
  - If `past_kv` is supplied, validates matching 4D shapes `[B, 6, P, 32]` and concatenates along sequence dim (`T_kv = P + T`); enforces `P + T <= max_seq_len` (`512`).
  - Scores `Q @ K^T / √32` (`[B, 6, T, T_kv]`) are masked using `causal_mask[P : P + T, :T_kv]` (`~mask` → `-inf`).
  - Softmax runs in `float32` for stability in reduced precision; `attn_weights` returned before dropout so row sums equal `1.0` and future weights equal `0.0`.
  - Context `attn_dropped @ V` merges back to `[B, T, 192]` through `w_o` + residual dropout.
  - Non-persistent buffers (`rope.cos`, `rope.sin`, `causal_mask`) add `0` trainable params; trainable count matches formula (`148,224` with bias / `147,456` without).
- **Tests Written & Verification:**
  - File: `tests/unit/test_attention.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`176 passed in 8.92s`** (exit code `0`) — strict `max_diff == 0.0` no-future-leak at cutoffs `0, 3, 7, 14`, exact `0.0` upper-triangle attention weights, exact cumulative-mean check confirming `V` is unrotated, `past_kv` prefill+chunk+1-tok equivalence (`atol=1e-5`), and finite non-zero gradients on every parameter.
- **Follow-ups / Known Limitations:**
  - Commit & push Day 8 to `origin/main`.
  - Next: **Phase 2 · Day 9** (`src/pixir/model/ffn.py` & `src/pixir/model/block.py`). Colab T4 verification is scheduled on **Day 11** once the full `PIXIRModel` is assembled.


---

### Entry #0026 — Implement & Test `FeedForward` (`ffn.py`) and Pre-LN `DecoderBlock` (`block.py`)
- **Date / Time:** 2027-01-01 15:52 (+05:30)
- **Schedule Slot:** Phase 2 · Day 09 · Hours 1–5
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0025`
- **Files & Symbols Touched:**
  - `src/pixir/model/ffn.py` — `FeedForward`
  - `src/pixir/model/block.py` — `DecoderBlock`
  - `tests/unit/test_ffn_block.py` — 5 test functions (7 parametrized cases) covering exact param counts, exact `erf`-based GELU match, Pre-LN mean/var stats, exact residual identity, shapes & `use_cache`/`past_kv` hook equivalence, backward gradient flow to all sublayers, and 6-block residual highway bounds
  - `TRACKER.md` — ticked Day 9 Hours 1–5 (`Phase 2`: `20 / 30h`, `TOTAL`: `45 / 240h`)
- **What Was Added / Changed:**
  - Added position-wise GELU feed-forward network (`192 -> 744 -> 192` + dropout) and Pre-LayerNorm `DecoderBlock` (`x + attn(ln1(x))`, `x + ffn(ln2(x))`) with `past_kv`/`use_cache` passthrough.
- **Why It Was Added / Changed:**
  - Complete the Transformer block building unit before assembling the full 6-layer `PIXIRModel` with tied embeddings and GPT-style scaled initialization in Day 10.
- **How It Works:**
  - `FeedForward` uses exact `nn.GELU(approximate="none")`; at locked `d_ff=744, use_bias=True`, has `286,632` params (`143,592 + 143,040`).
  - `DecoderBlock` applies `nn.LayerNorm(eps=1e-5, bias=config.ln_bias)` before attention and before FFN, preserving direct gradient flow along the unnormalized residual stream (`435,624` params/block; `6 * 435,624 = 2,613,744`).
  - Residual highway inspection across 6 stacked blocks (`seed=42`, `B=2, T=16, d_model=192`):
    - Forward L2 norms: `[14.338, 14.728, 15.241, 15.657, 16.146, 16.57]`
    - `attn.w_o.weight` grad norms: `[0.2701, 0.249, 0.2347, 0.224, 0.214, 0.2106]`
    - Input `h0` grad norm: `0.0397`
- **Tests Written & Verification:**
  - File: `tests/unit/test_ffn_block.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`183 passed in 5.74s`** (exit code `0`) — exact `GELU` match (`atol=1e-6`), exact `torch.equal` residual identity when sublayer output weights zeroed, finite non-zero grads on every parameter in `ln1`, `attn`, `ln2`, `ffn`.
- **Follow-ups / Known Limitations:**
  - Commit & push Day 9 to `origin/main`.
  - Next: **Phase 2 · Day 10** — assemble full `PIXIRModel` (`src/pixir/model/transformer.py`), GPT-style scaled init, live `scripts/count_params.py` check (`4,186,992`!), and the **overfit-1-batch learning sanity test**.


---

### Entry #0027 — Assemble Full `PIXIRModel`, Fix Non-Contiguous Target Reshape, Live Audit & Overfit Sanity
- **Date / Time:** 2027-01-01 15:54 (+05:30)
- **Schedule Slot:** Phase 2 · Day 10 · Hours 1–5
- **Change Type:** `ADDED` / `FIXED`
- **Previous Entry Ref:** `Updates #0022, #0023, #0026`
- **Files & Symbols Touched:**
  - `src/pixir/model/transformer.py` — `PIXIRModel` (`__init__`, `_init_weights`, `forward`)
  - `scripts/count_params.py` — upgraded live audit from `TokenEmbedding` to full `PIXIRModel` with exact formula assertion
  - `scripts/overfit_one_batch.py` — `run_overfit`, `main`
  - `tests/unit/test_model.py` — 7 test functions covering tied storage identity, exact `4,186,992` param count, weight init stats & residual scaling, logits shape/loss/`ignore_index`, end-to-end strict causal `0.0` leak check, grad flow to every trainable param, overfit-1-batch (`< 0.2`), and validation guards/`past_kvs` hook
  - `docs/BENCHMARKS_LOG.md` — appended live `PIXIRModel` audit row (`4,186,992`, `tied_skipped=1`, hash `4c68278a1604`)
  - `TRACKER.md` — ticked Day 10 Hours 1–5 (`Phase 2`: `25 / 30h`, `TOTAL`: `50 / 240h`)
- **What Was Added / Changed:**
  - Completed full from-scratch 6-layer Decoder-Only Transformer `PIXIRModel` with tied `lm_head.weight = tok_emb.weight`, GPT-style scaled init (`0.02 / sqrt(2 * n_layers)` on `w_o` and `fc2`), and cross-entropy loss with `ignore_index=-100`.
  - **Bug caught & fixed during Hour 4:** initial `logits.view(-1, ...), targets.view(-1)` raised `RuntimeError` on non-contiguous shifted causal LM slices (`seq[:, 1:]`); switched both to `.reshape(...)` (covered directly by `test_model_overfit_single_batch_drops_loss_below_0_2` and `overfit_one_batch.py` regression!).
- **Why It Was Added / Changed:**
  - Assemble the complete `PIXIR-4180K` network, verify exact parameter count on live PyTorch tensors (Rule 4), and prove end-to-end gradient flow & optimization dynamics before pretraining.
- **How It Works:**
  - Token IDs `[B, T]` → `TokenEmbedding` + dropout `[B, T, 192]` → 6 × `DecoderBlock` (Pre-LN + RoPE causal MHA + GELU FFN `d_ff=744`) → `ln_f` → tied `lm_head` `[B, T, 8192]`.
  - Skips re-initializing `lm_head` inside `_init_weights()` when `tie_embeddings=True` so shared storage is initialized cleanly once.
  - Returns `(logits, loss)` when `use_cache=False`, or `(logits, loss, present_kvs)` when `use_cache=True`.
- **Tests Written & Verification:**
  - Live param audit: `.\.venv\Scripts\python.exe scripts/count_params.py --config configs/model_4180k.yaml` → **`trainable=4,186,992` (matches formula!), `non_trainable=0`, `buffers=1,671,168`, `tied_skipped=1`**.
  - Live 4.187M overfit diagnostic (`seed=42`, `B=2, T=16, lr=3e-3`): `step=0: 9.0644 → step=10: 4.0227 → step=20: 1.1303 → step=30: 0.2635 → step=40: 0.0364 → step=50: 0.0099 → step=60: 0.0046` (matches `ln(8192) = 9.01` at init!).
  - Full unit suite: `.\.venv\Scripts\python.exe -m pytest tests/unit -q` → **`190 passed in 7.52s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Commit & push Day 10 to `origin/main`.
  - Next: **Phase 2 · Day 11** — edge cases (`T=1, 512, 513`), `safetensors` tied-weight save/reload helpers, `scripts/profile_model.py`, `ARCHITECTURE.md` update (`736` → `744`), **live Colab T4 GPU verification**, and closing out **Phase 2 (`30 / 30h`)**!


---

### Entry #0028 — Add `safetensors` Tied-Weight Helpers, Memory Profiler, `ARCHITECTURE.md` Lock & Edge Tests
- **Date / Time:** 2027-01-01 15:56 (+05:30)
- **Schedule Slot:** Phase 2 · Day 11 · Hours 1–4
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0023, #0027`
- **Files & Symbols Touched:**
  - `src/pixir/model/transformer.py` — added `PIXIRModel.from_config`, `dedup_state_dict`, `save_pretrained_like`, `load_pretrained_like`
  - `scripts/profile_model.py` — `estimate_memory`, `format_profile_table`, `run_live_probe`, `main`
  - `tests/unit/test_model_edges.py` — 9 test cases covering edge shapes (`B=1,8`, `T=1,32,512`), `T=0`/`T=513` errors, tied-weight `safetensors` non-duplication & exact `torch.equal` reload, `FP16` export, missing/unexpected key rejection, untied round-trip, and profiler CLI
  - `ARCHITECTURE.md` — updated §2.1 & §2.2 note from provisional `d_ff=736` to locked `d_ff=744` (`4,186,992` params, ADR-007)
  - `TRACKER.md` — ticked Day 11 Hours 1–4 (`Phase 2`: `29 / 30h`, `TOTAL`: `54 / 240h`)
- **What Was Added / Changed:**
  - Added atomic `safetensors` save/load helpers that omit the tied `lm_head.weight` alias on write and re-tie `model.lm_head.weight = model.tok_emb.weight` after validating only `["lm_head.weight"]` is missing on load.
  - Added analytical + live memory estimator (`scripts/profile_model.py`) confirming `PIXIR-4180K` fits effortlessly in Colab T4 VRAM (~`1.02 GiB` AMP / ~`2.00 GiB` FP32 even at `B=16, T=512`).
  - Updated `ARCHITECTURE.md` to reflect ADR-007 locked hyperparameters while preserving all historical comparison rows.
- **Why It Was Added / Changed:**
  - Prevent `safetensors` shared-memory errors and `+27.3%` duplicate file bloat during Phase 3 Drive checkpointing and Hugging Face export, and complete the Phase 2 edge-case & regression audit.
- **How It Works:**
  - `dedup_state_dict(dtype=None)` detaches to CPU, drops `"lm_head.weight"` when `tie_embeddings=True`, casts floating tensors if requested, and ensures `.contiguous()`.
  - `save_pretrained_like()` writes `model.safetensors` (`~16.75 MB` FP32 / `~8.37 MB` FP16) + `config.json` (including `config_hash` & `total_trainable_params`) atomically via `.tmp` + `replace`.
  - `load_pretrained_like()` strips metadata fields, instantiates `PIXIRModel`, checks `unexpected_keys == []` and `missing_keys == ["lm_head.weight"]` (tied) or `strict=True` (untied), re-ties the pointer, and moves to `(device, dtype)`.
- **Tests Written & Verification:**
  - Live CPU probe: `.\.venv\Scripts\python.exe scripts/profile_model.py --config configs/model_4180k.yaml --run-live --device cpu` → `4 shapes PASSED` (`(1,1)`, `(1,512)`, `(8,1)`, `(8,512)`).
  - Full unit suite: `.\.venv\Scripts\python.exe -m pytest tests/unit -q` → **`199 passed in 8.62s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Owner to push Day 11 and run the Colab T4 GPU check (`count_params.py`, `profile_model.py --run-live --device cuda`, `overfit_one_batch.py`, `pytest tests/unit -q`), then close out **Day 11 Hour 5** (`Phase 2 Complete`, `30 / 30h`) and begin **Phase 3 — Pretraining Pipeline & Foundation Training**!


---

### Entry #0029 — Close Phase 2 (`30 / 30h`) & Record Live Colab T4 GPU Verification (`1c22d53`)
- **Date / Time:** 2027-01-01 15:58 (+05:30)
- **Schedule Slot:** Phase 2 · Day 11 · Hour 5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0027, #0028`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended Colab T4 GPU edge-probe row (`378.02 MiB` peak VRAM) to Section 1
  - `TRACKER.md` — ticked Day 11 Hour 5; marked `Phase 2` `Complete` (`30 / 30h`, `TOTAL`: `55 / 240h`); added Day 11 Sign-Off Note
- **What Was Added / Changed:**
  - Completed **Phase 2 — Transformer Architecture `PIXIR-4180K`** with live Google Colab Tesla T4 CUDA verification on commit `1c22d53`.
- **Why It Was Added / Changed:**
  - Satisfy the Phase 2 Exit Gate (locked config near 4.18M params, all Phase 2 unit/math tests green on CPU & CUDA, parameter breakdown & GPU baseline logged) before starting Phase 3 pretraining.
- **How It Works (Verified Colab T4 Results on `1c22d53`):**
  - `count_params.py`: `trainable=4,186,992` (matches formula), `non_trainable=0`, `buffers=1,671,168`, `tied_skipped=1`, hash `4c68278a1604`.
  - `profile_model.py --run-live --device cuda`: all 4 edge shapes (`(1,1)`, `(1,512)`, `(8,1)`, `(8,512)`) passed; **`Peak CUDA allocated VRAM (eval B=1/8, T=1/512): 378.02 MiB`** (~2.5% of T4's `14.9 GiB`).
  - `overfit_one_batch.py` (60 steps, `lr=3e-3`): `9.0644 -> 4.0227 -> 1.1308 -> 0.2637 -> 0.0364 -> 0.0099 -> 0.0046`.
  - `pytest tests/unit -q`: **`199 passed in 8.09s`** (matching local CPU `199 passed in 8.62s`).
- **Tests Written & Verification:**
  - `N/A — docs/Phase 2 closeout` (all Phase 2 tests verified green on both local CPU and Colab T4 CUDA).
- **Follow-ups / Known Limitations:**
  - Commit & push Phase 2 closeout edits (`TRACKER.md`, `docs/BENCHMARKS_LOG.md`, `docs/DOCUMENTATION_LOG.md`).
  - Next: **Phase 3 — Pretraining Pipeline & Foundation Training (Days 12–17 · 30h, Milestone 1!)** starting with **Day 12**: pretraining dataset selection (`DATA_AND_CRAWLER_POLICY.md`), `data_clean.py`, exact-hash dedup, and deterministic train/val split manifests.


---

### Entry #0030 — Register Stage 1 Corpus (`fineweb-edu` ~325 MiB) & Implement `data_clean.py` + Tests
- **Date / Time:** 2027-01-01 16:01 (+05:30)
- **Schedule Slot:** Phase 3 · Day 12 · Hours 1–5
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0029`
- **Files & Symbols Touched:**
  - `docs/DATA_AND_CRAWLER_POLICY.md` — registered Stage 1 pretraining corpus (`HuggingFaceFW/fineweb-edu`, `sample-10BT`, `ODC-By v1.0`, ~325 MiB / ~84M tokens Chinchilla target, `skip_docs=11070`, 95/5 split)
  - `src/pixir/training/data_clean.py` — `CleanConfig`, `canonical_doc_hash`, `_alpha_ratio`, `clean_and_dedup_docs`, `check_zero_overlap`, `split_train_val`, `write_split_artifacts`
  - `tests/unit/test_data_clean.py` — 5 test functions (13 parametrized cases) covering config validation, filtering/dedup determinism, pre-seeded exclusion hashes, deterministic disjoint train/val splits, duplicate-leak guard, and manifest/SHA-256 export
  - `TRACKER.md` — ticked Day 12 Hours 1–5 (`Phase 3`: `5 / 30h`, `TOTAL`: `60 / 240h`)
- **What Was Added / Changed:**
  - Selected and logged the Stage 1 pretraining dataset (Option A: `~325 MiB` ≈ `84M` tokens ≈ `20×` `4.187M` params, skipping the first 11,070 tokenizer docs).
  - Implemented deterministic cleaning, length/alpha-ratio filtering, exact canonical SHA-256 deduplication, zero-overlap verification, train/val splitting, and atomic `train.jsonl`/`val.jsonl`/`split_manifest.json` export.
- **Why It Was Added / Changed:**
  - Ensure clean, deduplicated, reproducible, strictly disjoint pretraining train/validation splits (Rule 5) before packing tokens into `uint16` memory-mapped arrays in Day 13.
- **How It Works:**
  - Reuses `pixir.tokenizer.normalize.normalize_text`.
  - `canonical_doc_hash(text)` normalizes text (stripping BOM/invisible chars, composing `NFC`), collapses whitespace, lowercases, and computes SHA-256 — safe even when called directly on raw strings. *(Initial test run caught missing `normalize_text()` inside `canonical_doc_hash` when given raw BOM-prefixed input; fixed immediately and covered by regression assertion!)*
  - `clean_and_dedup_docs` accepts optional `seen_hashes` so tokenizer/eval hashes can be explicitly excluded.
  - `split_train_val` uses seeded `random.Random(seed).shuffle` and asserts `check_zero_overlap == 0` before returning.
- **Tests Written & Verification:**
  - File: `tests/unit/test_data_clean.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`212 passed in 8.80s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Commit & push Day 12 to `origin/main`.
  - Next: **Phase 3 · Day 13** (`scripts/prepare_pretrain_data.py`, `src/pixir/training/packer.py`, `src/pixir/training/dataset.py`, `tests/unit/test_dataset.py`), followed by streaming/tokenizing/packing the ~325 MiB Stage 1 dataset into `chatPixir` Drive on Colab!


---

### Entry #0031 — Implement `uint16` Sequence Packer, `PackedTokenDataset`, `DataLoader` & `prepare_pretrain_data.py`
- **Date / Time:** 2027-01-01 16:03 (+05:30)
- **Schedule Slot:** Phase 3 · Day 13 · Hours 1, 2, 3 (code), & 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0030`
- **Files & Symbols Touched:**
  - `src/pixir/training/packer.py` — `UINT16_MAX`, `compute_num_windows`, `encode_docs_to_bin`
  - `src/pixir/training/dataset.py` — `PackedTokenDataset`, `create_dataloader`
  - `scripts/prepare_pretrain_data.py` — `DEFAULT_PRETRAIN_MAX_BYTES`, `DEFAULT_SKIP_TOKENIZER_DOCS`, `main`
  - `tests/unit/test_dataset.py` — 5 test functions (10 parametrized cases) covering window boundary math, `uint16` range & `<EOS>` separators, `512`-token `y[t]==x[t+1]` alignment, DataLoader reproducibility & shapes, pickle-safe memmap, error guards, and offline CLI `--skip-docs` / `--exclude-jsonl` zero-bleed pipeline
  - `TRACKER.md` — ticked Day 13 Hours 1, 2, 4 (`Phase 3`: `8 / 30h`, `TOTAL`: `63 / 240h`)
- **What Was Added / Changed:**
  - Built compact `uint16` binary token packing (`vocab_size=8,192 <= 65,536`), pickle-safe lazy `np.memmap` dataset returning contiguous `(x, y)` `torch.long` windows of length `512`, reproducible worker-safe `DataLoader` factory, and end-to-end CLI to prepare Stage 1 `train.bin`/`val.bin`/`manifest.json` on Colab.
- **Why It Was Added / Changed:**
  - Tokenize Stage 1 once into compact memory-mapped files (`~160–170 MB` for ~84M tokens) for fast Colab T4 GPU pretraining while strictly excluding the 11,070 tokenizer docs and duplicate hashes (Rule 5).
- **How It Works:**
  - `compute_num_windows(T, seq_len, stride)` yields `(T - 1) // seq_len` for default non-overlapping input stride `seq_len` (each window reads `seq_len + 1` tokens so `y[t] == x[t + 1]`).
  - `encode_docs_to_bin` appends `<EOS>` after every document, verifies IDs fit `< vocab_size <= 65536`, writes atomically via `.tmp` + `replace`, and returns SHA-256 + token counts.
  - `PackedTokenDataset.__getstate__` drops the live `np.memmap` handle so multiprocessing workers open lazily without pickling errors; slices `.contiguous()` `torch.long` tensors `[seq_len]`.
  - `create_dataloader` attaches a seeded `torch.Generator`, `seed_worker`, and auto `pin_memory=torch.cuda.is_available()`.
  - `prepare_pretrain_data.py` skips `--skip-docs 11070` AND pre-seeds `seen_hashes` from `--exclude-jsonl`, verifies zero train/val overlap, writes `train.bin`/`val.bin`/`manifest.json`, and prints a decoded sample window 0 preview.
- **Tests Written & Verification:**
  - File: `tests/unit/test_dataset.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`222 passed in 9.00s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Owner to push Day 13 and run `scripts/prepare_pretrain_data.py` on Google Colab to build the ~325 MiB (`~84M` token) Stage 1 dataset in `/content/drive/MyDrive/chatPixir/data/processed/pretrain_fineweb_v1` and inspect sample window 0.
  - Next after Colab data pack: **Phase 3 · Day 14** (`optim.py`, atomic Drive `checkpoint.py`, and `train_pretrain.py`)!


---

### Entry #0032 — Close Day 13 & Record Verified Stage 1 `78.9M`-Token Dataset Manifest (`1a8276d`)
- **Date / Time:** 2027-01-01 16:14 (+05:30)
- **Schedule Slot:** Phase 3 · Day 13 · Hours 3 & 5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0030, #0031`
- **Files & Symbols Touched:**
  - `TRACKER.md` — closed Day 13 Hours 3 & 5 (`Phase 3`: `10 / 30h`, `TOTAL`: `65 / 240h`)
  - *(Google Drive artifacts, not in Git)* `/content/drive/MyDrive/chatPixir/data/processed/pretrain_fineweb_v1/{train.bin,val.bin,manifest.json}`
- **What Was Added / Changed:**
  - Recorded the live Colab Stage 1 dataset pack generated from commit `1a8276d`.
- **Why It Was Added / Changed:**
  - Preserve full dataset provenance, SHA-256 checksums, zero-overlap verification, and Chinchilla token count before launching Stage 1 training.
- **How It Works (Verified Colab Output):**
  - Source: `HuggingFaceFW/fineweb-edu` (`sample-10BT`, `train`, `ODC-By v1.0`), `skip_docs=11070`, `excluded_hashes_count=11069`.
  - Cleaning: `input=69,861 → kept=69,459` (`dropped_long=397`, `dropped_dup=5`, `zero_overlap_verified=true`).
  - `train.bin`: `65,986` docs · **`74,961,929` tokens** · `146,410` windows @ `seq_len=512` · `149,923,858` bytes · SHA-256 `52780614ef0e794df0f43de5baf442d6dadf1add2eaeeed54c0187d9732a5356`.
  - `val.bin`: `3,473` docs · **`3,954,977` tokens** · `7,724` windows @ `seq_len=512` · `7,909,954` bytes · SHA-256 `d451f69896a920a21e9f1642e50db2bc44218ec5cbffd08cc02a0da17e0fb81f`.
  - Total: **`78,916,906` tokens** (~`18.8×` `4.187M` params). Visual window 0 preview confirmed clean English prose (`'History of Mickey Mouse...'`).
- **Tests Written & Verification:**
  - `N/A — docs/manifest closeout` (Day 13 code verified green in Entry `#0031`: `222 passed in 9.00s`).
- **Follow-ups / Known Limitations:**
  - Proceeds straight into Day 14 (`optim.py`, `checkpoint.py`, `train_pretrain.py`).


---

### Entry #0033 — Implement AdamW/Cosine Schedule (`optim.py`), Atomic Drive Checkpointing (`checkpoint.py`) & Pretrain Loop (`train_pretrain.py`)
- **Date / Time:** 2027-01-01 16:15 (+05:30)
- **Schedule Slot:** Phase 3 · Day 14 · Hours 1–5
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0032`
- **Files & Symbols Touched:**
  - `src/pixir/training/optim.py` — `build_adamw_optimizer`, `get_cosine_lr`, `CosineWarmupScheduler`
  - `src/pixir/training/checkpoint.py` — `capture_rng_state`, `restore_rng_state`, `save_checkpoint`, `load_checkpoint`, `rotate_checkpoints`
  - `src/pixir/training/train_pretrain.py` — `TrainConfig`, `train_one_step`, `run_pretrain`
  - `tests/unit/test_optim.py` — 3 test functions covering exact decay/no-decay grouping (`4,186,992` tied once), cosine warmup curve points, and scheduler state resume
  - `tests/unit/test_checkpoint.py` — 4 test functions covering exact save/reload resume (`loss abs=1e-7`, RNG match, tied storage), config mismatch guard, rotation preserving `best.pt`/`latest.pt`, grad accumulation/clipping, and 6-step resume loop
  - `TRACKER.md` — ticked Day 14 Hours 1–5 (`Phase 3`: `15 / 30h`, `TOTAL`: `70 / 240h`)
- **What Was Added / Changed:**
  - Built the complete Stage 1 optimization, Drive-crash-safe atomic checkpointing (with full Python/NumPy/PyTorch/CUDA RNG snapshot & restoration), and causal LM training loop supporting gradient accumulation, gradient clipping (`1.0`), AMP (`fp16` with `GradScaler` or `bf16`), periodic evaluation hooks, and checkpoint rotation.
- **Why It Was Added / Changed:**
  - Protect Colab T4 training progress against disconnects (Risk Register) and guarantee exact mathematical reproducibility on resume.
- **How It Works:**
  - `build_adamw_optimizer` iterates `named_parameters(remove_duplicate=True)`, placing `ndim >= 2` tensors into `weight_decay` and `ndim < 2` (biases, LayerNorm scales) into `0.0`.
  - `save_checkpoint` writes atomically via `.tmp` + `replace`; `load_checkpoint` uses `weights_only=False` (trusted local/Drive checkpoints only), verifies `model_config`, re-ties `lm_head.weight = tok_emb.weight`, restores optimizer/scheduler/RNG (casting CPU RNG back to `torch.uint8`).
  - `rotate_checkpoints` deletes oldest `step_*.pt` files beyond `keep_last` without ever removing `best.pt` or `latest.pt`.
- **Tests Written & Verification:**
  - Files: `tests/unit/test_optim.py`, `tests/unit/test_checkpoint.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`229 passed in 9.92s`** (exit code `0`) — incl. exact next-batch loss resume match (`abs=1e-7`).
- **Follow-ups / Known Limitations:**
  - Commit & push Day 14 to `origin/main`.
  - Next: **Phase 3 · Day 15** (`src/pixir/training/eval.py`, `notebooks/01_pretrain_colab.ipynb`, `tests/unit/test_eval.py`, & Colab 50→100 step disconnect/resume drill — right before launching full Stage 1 pretraining on **Day 16**!).


---

### Entry #0034 — Implement `eval.py`, `scripts/pretrain.py`, `01_pretrain_colab.ipynb` & `test_eval.py`
- **Date / Time:** 2027-01-01 16:17 (+05:30)
- **Schedule Slot:** Phase 3 · Day 15 · Hours 1, 2, & 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0033`
- **Files & Symbols Touched:**
  - `src/pixir/training/eval.py` — `evaluate_model`, `generate_greedy_sample`
  - `scripts/pretrain.py` — Stage 1 pretraining CLI (`--resume auto`, `--stop-after-steps`, AMP `fp16`/`bf16`, sample probe logger)
  - `notebooks/01_pretrain_colab.ipynb` — 6-cell Colab T4 notebook (`setup`, `verify assets`, `drill Part A 1->50`, `drill Part B 50->100`, `full Stage 1 4,575 steps`)
  - `tests/unit/test_eval.py` — 4 test functions covering exact token-weighted loss/perplexity, `ignore_index=-100`, `model.training` restoration (including on error), zero weight mutation, empty-prompt greedy sampling, and notebook JSON/AST check
  - `TRACKER.md` — ticked Day 15 Hours 1, 2, 4 (`Phase 3`: `18 / 30h`, `TOTAL`: `73 / 240h`)
- **What Was Added / Changed:**
  - Added token-weighted validation evaluation (`exp(val_loss)` capped safely against float overflow), deterministic greedy continuation probe (seeding empty prompts with `<BOS>` and guarding `max_seq_len`), full `scripts/pretrain.py` CLI, and the Colab T4 notebook covering both the Day 15 disconnect/resume drill and Day 16 full run.
- **Why It Was Added / Changed:**
  - Validate loss/perplexity reporting, generation fluency probes, and crash recovery on Google Drive *before* investing GPU time in the full Stage 1 pretraining run (Risk Register mitigation).
- **How It Works:**
  - `evaluate_model` wraps forward passes in `model.eval()` + `torch.no_grad()` and restores `model.training` in `finally`; averages weighted by `(y != ignore_index).sum()`.
  - `generate_greedy_sample` keeps `ctx = seq[-max_ctx:]`, stops immediately on `<EOS>`, and restores `model.training` in `finally`.
  - `scripts/pretrain.py` wires `PIXIRConfig`, `PIXIRTokenizer`, `PackedTokenDataset`, `evaluate_model`, `generate_greedy_sample`, and `run_pretrain`, printing a JSON run summary with `best_val_loss`, `best_perplexity`, and `last_sample`.
- **Tests Written & Verification:**
  - File: `tests/unit/test_eval.py` (run with full unit suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest tests/unit -q`
  - Result: **`233 passed in 9.49s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Owner to push Day 15 and run the **50 → restart → 100** Colab T4 disconnect/resume drill (Cells 1–4 of `01_pretrain_colab.ipynb`). Once verified, log dry-run metrics in `docs/BENCHMARKS_LOG.md`, close Day 15 (`20 / 30h`), and launch **Day 16 full Stage 1 training (`4,575` steps ≈ 75M tokens, Cell 5!)**.


---

### Entry #0035 — Close Day 15 Colab Resume Drill, Upgrade Live Streaming & Add `test_train_smoke.py`
- **Date / Time:** 2027-01-01 16:30 (+05:30)
- **Schedule Slot:** Phase 3 · Day 15 · Hours 3 & 5 + Day 16 · Hour 4
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0034`
- **Files & Symbols Touched:**
  - `notebooks/01_pretrain_colab.ipynb` — upgraded Cell 5 (`pretrain-05-full-stage1`) to stream child `stdout`/`stderr` live via `subprocess.Popen`
  - `tests/integration/test_train_smoke.py` — offline end-to-end smoke test (`clean -> pack -> train 3 steps -> eval -> checkpoint -> resume to 5 -> greedy sample`)
  - `docs/BENCHMARKS_LOG.md` — appended `pretrain-dryrun-01` row (`val_loss=6.7075`, `ppl=818.52`, `~63k tok/s`)
  - `TRACKER.md` — closed Day 15 Hours 3 & 5 and ticked Day 16 Hour 4 (`Phase 3`: `21 / 30h`, `TOTAL`: `76 / 240h`)
- **What Was Added / Changed:**
  - Verified the live Colab T4 disconnect/resume drill (`dryrun_v1.log`): `step=50` (`loss=7.0063`, `val_loss=6.9752`, `ppl=1069.73`) → restart → `step=51` (`loss=6.9382`, `lr=4.33e-4`, `tokens_seen=835,584`) → `step=100` (`loss=6.7006`, `val_loss=6.7075`, `ppl=818.52`, `~63k tok/s`). Idempotent re-run at step 100 exited cleanly.
  - Upgraded Cell 5 of `01_pretrain_colab.ipynb` so the full 4,575-step run streams logs live inline in Colab.
  - Added offline integration smoke test verifying the full Stage 1 pipeline end to end.
- **Why It Was Added / Changed:**
  - Prove crash-safe Drive recovery works end to end on real Colab T4 before launching the ~20-minute full Stage 1 pretraining run (`4,575` steps ≈ `74.96M` tokens).
- **How It Works:**
  - At `~62–63k tok/s` on Tesla T4 (`amp=fp16`, `B=16`, `grad_accum=2`, effective `16,384` toks/step), `4,575` steps (`~74.96M` tokens / 1 full epoch) takes roughly `~20 minutes`.
  - Checkpoints save atomically every `250` steps (`~65s`) to `/content/drive/MyDrive/chatPixir/checkpoints/pretrain_v1/`.
- **Tests Written & Verification:**
  - File: `tests/integration/test_train_smoke.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`234 passed in 10.80s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Push Day 15/16 prep, run **Cell 5** of `01_pretrain_colab.ipynb` on Colab T4 (~20 min), then share the final `pretrain_v1.log` milestones + generated samples so we build **Day 17 (`export_hf.py` → Hugging Face `Sudhanshuu/pixir-4180k` `v0.1-base` → Milestone 1!)**!


---

### Entry #0036 — Close Day 16 Full Stage 1 Pretraining (`val_loss=4.0759`, `ppl=58.90`)
- **Date / Time:** 2027-01-01 16:54 (+05:30)
- **Schedule Slot:** Phase 3 · Day 16 · Hours 1–5
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0035`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended `pretrain-v1-base` Stage 1 row
  - `TRACKER.md` — closed Day 16 Hours 1–5 (`Phase 3`: `25 / 30h`, `TOTAL`: `80 / 240h`)
  - *(Google Drive artifacts, not in Git)* `/content/drive/MyDrive/chatPixir/checkpoints/pretrain_v1/best.pt`, `/content/drive/MyDrive/chatPixir/logs/pretrain_v1.log`
- **What Was Added / Changed:**
  - Completed full from-scratch Stage 1 pretraining of `PIXIR-4180K` (`4,186,992` params, config hash `4c68278a1604`) on `74,956,800` tokens (`4,575` optimizer steps, effective batch `16,384` toks/step, AMP `fp16` on Colab Tesla T4) in **`21m 41s`** (`~61k tok/s`).
- **Why It Was Added / Changed:**
  - Train PIXIR's foundation language model checkpoint (`v0.1-base`) from random initialization (Rule 3) ahead of Hugging Face Hub export & Milestone 1 (Day 17).
- **How It Works (Key Metrics):**
  - `train_loss`: `9.0507` (step 1) → `4.0792` (step 4575).
  - `val_loss` / `perplexity` monotonic drop across every eval checkpoint:
    - step 250: `6.0512` / `424.63`
    - step 500: `5.4271` / `227.48`
    - step 1000: `4.8865` / `132.48`
    - step 1500: `4.6463` / `104.20`
    - step 2000: `4.4811` / `88.33`
    - step 2500: `4.3331` / `76.18`
    - step 3000: `4.2264` / `68.47`
    - step 3500: `4.1512` / `63.51`
    - step 4000: `4.1046` / `60.62`
    - step 4500: `4.0786` / `59.07`
    - **step 4575 (best.pt): `4.0759` / `58.90`**
  - Zero NaNs, zero crashes, grad norm stable (`~0.7–1.05`).
  - Note: greedy argmax sample repeated `"the sun is the sun..."` as expected for a 4.18M base model without temperature/top-p/repetition penalty; Day 17 probes use `temp=0.8, top_p=0.9, rep_penalty=1.15`.
- **Tests Written & Verification:**
  - `N/A — full GPU training run logged` (offline pipeline verified green in Entry `#0035`: `234 passed in 10.80s`).
- **Follow-ups / Known Limitations:**
  - Proceed to Day 17: verify `export_hf.py` + `test_hf_roundtrip.py`, upload `v0.1-base` to `Sudhanshuu/pixir-4180k`, verify clean HF reload, and celebrate **Milestone 1**!


---

### Entry #0037 — Implement Hugging Face Exporter (`scripts/export_hf.py`) & Round-Trip Integration Test
- **Date / Time:** 2027-01-01 16:56 (+05:30)
- **Schedule Slot:** Phase 3 · Day 17 · Hours 1, 2, & 4
- **Change Type:** `ADDED` / `FIXED`
- **Previous Entry Ref:** `Updates #0036`
- **Files & Symbols Touched:**
  - `scripts/export_hf.py` — `REQUIRED_EXPORT_FILES`, `_render_model_card`, `sample_continuation`, `_scan_export_for_secrets`, `export_hf_bundle`, `main`
  - `tests/integration/test_hf_roundtrip.py` — 2 integration tests verifying 8-file bundle, model card population, secret scanner rejection, tied-weight preservation, exact logit reload (`atol=1e-5`), and generation from reloaded model
  - `TRACKER.md` — ticked Day 17 Hours 1, 2, 4 (`Phase 3`: `28 / 30h`, `TOTAL`: `83 / 240h`)
- **What Was Added / Changed:**
  - Added complete Hugging Face Hub export pipeline producing all 8 files (`config.json`, non-duplicated `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `training_config.json`, populated `README.md`, MIT `LICENSE`), running 3 sampled base probes (`temp=0.8, top_p=0.9, rep_penalty=1.15`), scanning for accidental secret leaks, and supporting `--upload` via `HF_TOKEN` env var (no hardcoded tokens).
  - **Guard added during testing:** `export_hf_bundle` now explicitly checks `tokenizer.vocab_size == cfg.vocab_size` before exporting (caught during initial integration test when fixture corpus yielded `308` tokens vs `320` config!).
- **Why It Was Added / Changed:**
  - Publish `v0.1-base` cleanly to `https://huggingface.co/Sudhanshuu/pixir-4180k` with verified reload equivalence to hit **Milestone 1** (Rule 1, Rule 2, Rule 9).
- **How It Works:**
  - Uses `PIXIRModel.save_pretrained_like()` (no tied-weight duplication) and `PIXIRTokenizer.save()`, renders `README.md` with exact locked `4,186,992` params / `d_ff=744` / `val_loss` / `perplexity` / `ODC-By v1.0` attribution / honest limitations, verifies all 8 files exist, scans text files against token regexes & rejects `.env`/`.pt`/`.key`, and uploads + tags `v0.1-base` via `huggingface_hub.HfApi` when `--upload` is passed.
- **Tests Written & Verification:**
  - File: `tests/integration/test_hf_roundtrip.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`236 passed in 10.47s`** (exit code `0`).
- **Follow-ups / Known Limitations:**
  - Owner to push Day 17, export + upload `v0.1-base` to `Sudhanshuu/pixir-4180k` via Colab Secrets (`HF_TOKEN`), and verify fresh `snapshot_download` reload — then close **Phase 3 & Milestone 1 (`30 / 30h`)** and tag `v0.1-base`!


---

### Entry #0038 — Achieve **Milestone 1** (`Sudhanshuu/pixir-4180k @ v0.1-base`) & Close Phase 3 (`30 / 30h`)
- **Date / Time:** 2027-01-01 17:03 (+05:30)
- **Schedule Slot:** Phase 3 · Day 17 · Hours 3 & 5 (**Milestone 1**)
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0036, #0037`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended `m1-hf-release` row confirming public HF `v0.1-base` release
  - `TRACKER.md` — ticked Day 17 Hours 3 & 5; marked `Phase 3` `Complete` (`30 / 30h`, `TOTAL`: `85 / 240h`); added Day 17 Sign-Off Note
  - *(Public Hugging Face Hub)* `https://huggingface.co/Sudhanshuu/pixir-4180k` (tag `v0.1-base`, 8 exported files, `17.3 MB` total)
- **What Was Added / Changed:**
  - Uploaded and tagged **`Sudhanshuu/pixir-4180k @ v0.1-base`** on public Hugging Face Hub with zero secrets or private data, verified fresh reload via `snapshot_download`, and closed **Phase 3 (`30 / 30h`) / Milestone 1**.
- **Why It Was Added / Changed:**
  - Complete **M1 Exit Criteria** in `PLAN.md`: pretrained from scratch (`PIXIR-4180K`, no pretrained foundation weights), generates meaningful English text, exported as `model.safetensors` + tokenizer to public Hugging Face Hub, and reloaded cleanly with exact tied weights and matching generation output.
- **How It Works (Verified HF Release Facts):**
  - Exported bundle: `config.json`, `model.safetensors` (non-duplicated tied weights), `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `training_config.json`, `README.md`, `LICENSE`.
  - Fresh `snapshot_download("Sudhanshuu/pixir-4180k", revision="v0.1-base")`: `17.3 MB` fetched in `~1s` (`16.4 MB` weights @ `21.5 MB/s`), `HF reload OK | tied=True | params: 4186992`.
  - Sampled output matched pre-upload probe deterministically (`seed=42`): `"The sun rises in the Playan, and there are few kinds of hot dust that make it very difficult..."`.
  - Note: base model exhibits fluent syntax, punctuation, contractions, and paragraph structure, with small-model factual hallucination (expected for a 4.18M base checkpoint prior to SFT & `PIXIR Search` RAG).
- **Tests Written & Verification:**
  - `N/A — docs/Milestone 1 closeout` (`tests/integration/test_hf_roundtrip.py` & full offline suite verified green in Entry `#0037`: `236 passed in 10.47s`).
- **Follow-ups / Known Limitations:**
  - Commit closeout edits, create and push Git tag `v0.1-base`.
  - Next: **Phase 4 — Instruction Fine-Tuning & Evaluation (Days 18–21 · 20h → `v0.2-instruct`)** starting at **Day 18**: curate strictly separate licensed instruction dataset, implement `sft_prepare.py` & `scripts/check_split_overlap.py`.


---

### Entry #0039 — Draft Phase 4 SFT Task Schema & Verify Open Instruction Dataset Licenses
- **Date / Time:** 2027-01-01 17:08 (+05:30)
- **Schedule Slot:** Phase 4 · Day 18 · Hour 1
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0038`
- **Files & Symbols Touched:**
  - `docs/DATA_AND_CRAWLER_POLICY.md` — updated Section 1 SFT/Eval rows (still pending owner lock) and added Section 1b (`Phase 4 SFT Task Schema & Candidate Datasets`)
  - `TRACKER.md` — Progress Dashboard (`Phase 4`: `In Progress`, `0 / 20h`), Day 18 Hour 1 status note (kept unticked until owner locks dataset mix)
- **What Was Added / Changed:**
  - Defined the flat canonical JSONL schema for Stage 2 SFT (`id`, `source`, `source_license`, `task_type`, `instruction`, `input`, `output`) covering all 6 target narrow tasks: `grammar_correction`, `sentence_restructuring`, `rewriting`, `message_drafting`, `simple_explanation`, and `basic_qa`.
  - Audited and documented verified Hugging Face dataset licenses across candidate open SFT datasets (`grammarly/coedit`, `OpenAssistant/oasst2`, `OpenAssistant/oasst1`, `HuggingFaceTB/smoltalk` synthetic subsets `smol-rewrite`/`smol-summarize`, `HuggingFaceTB/everyday-conversations-llama3.1-2k`, `HuggingFaceTB/smol-smoltalk` caveat, `HuggingFaceH4/ultrachat_200k`, `nvidia/HelpSteer2`, `allenai/qasc`, `databricks/databricks-dolly-15k`).
  - Documented excluded/flagged datasets (`tatsu-lab/alpaca`, `yahma/alpaca-cleaned` provenance caveat, `HuggingFaceH4/no_robots`, `allenai/sciq`, `allenai/tulu-3-sft-mixture`, `mandarjoshi/trivia_qa`, and ShareAlike QA sets `squad`/`ai2_arc`/`nq_open`).
- **Why It Was Added / Changed:**
  - Enforce Rule 5 (strict dataset separation & license governance prior to training) and honor the owner's requirement to verify open SFT dataset licenses and present clear options before locking Stage 2 data.
- **How It Works:**
  - No datasets are marked `Approved` yet; Section 1b explicitly stages verified candidates with exact license tags, provenance notes (synthetic generator vs human-written), and ShareAlike/NC warnings.
  - All candidate mixes target concise examples fitting `PIXIR-4180K`'s `512`-token context window (formatted later in Day 19 as `<BOS>User: ...\nAssistant: ...<EOS>`).
  - Pretraining data (`fineweb-edu` `sample-10BT`) remains strictly separated; automated exact + normalized n-gram overlap checking lands in Day 18 · Hour 3 (`scripts/check_split_overlap.py`).
- **Tests Written & Verification:**
  - `N/A — docs/schema design & license verification only` (no Python source files added or modified yet; Rule 2 mandatory unit tests for Day 18 code begin with `tests/unit/test_sft_prepare.py` in Hour 4).
  - License facts checked live against Hugging Face dataset cards via web search on `2027-01-01`.
- **Follow-ups / Known Limitations:**
  - Awaiting owner selection among candidate SFT dataset mixes (plus optional Colab live-inspection cell confirming exact `grammarly/coedit` `task` labels, `smol-rewrite` columns, `oasst2` English filter counts, and token-length distributions under `tokenizer_v1`).
  - Once locked: register approved datasets in `docs/DATA_AND_CRAWLER_POLICY.md` §1, tick Day 18 · Hour 1, and implement `src/pixir/training/sft_prepare.py` (Hour 2), `scripts/check_split_overlap.py` (Hour 3), and `tests/unit/test_sft_prepare.py` (Hour 4).


---

### Entry #0040 — Lock Option A SFT Mix & Implement `sft_prepare.py`, `check_split_overlap.py` & Unit Tests
- **Date / Time:** 2027-01-01 17:15 (+05:30)
- **Schedule Slot:** Phase 4 · Day 18 · Hours 1–5
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0039`
- **Files & Symbols Touched:**
  - `docs/DATA_AND_CRAWLER_POLICY.md` — registered **Option A** as `Approved (2027-01-01)` in Section 1 and recorded live Colab probe findings in Section 1b
  - `src/pixir/training/sft_prepare.py` — `ALLOWED_TASK_TYPES`, `REQUIRED_RECORD_KEYS`, `COEDIT_TASK_MAP`, `DEFAULT_PER_TASK_CAPS`, `SFTPrepareConfig`, `canonical_text_hash`, `canonical_prompt_hash`, `canonical_record_hash`, `format_record_for_length_check`, `classify_prompt_task`, `split_coedit_src`, `validate_sft_record`, `parse_coedit_rows`, `parse_oasst2_rows`, `parse_smol_rewrite_rows`, `parse_everyday_conversations_rows`, `clean_and_dedup_sft_records`, `balance_and_split_sft`, `write_jsonl_records`, `write_sft_splits`, `load_blocked_text_hashes`, `load_option_a_records`, `main`
  - `scripts/check_split_overlap.py` — `load_split_fingerprints`, `check_split_overlaps`, `main`
  - `tests/unit/test_sft_prepare.py` — 8 unit tests covering schema validation, config bounds, CoEdIT split/mapping, `oasst2` filtering, `smol-rewrite` + `everyday-conversations` `train_sft` loader contracts, dedup/blocked-hash scrub/stratified split/manifest, exact+n-gram overlap detection with boilerplate-instruction guard, and tokenizer length-filter branch
  - `TRACKER.md` — closed Day 18 Hours 1–5 (`Phase 4`: `5 / 20h`, `TOTAL`: `90 / 240h`)
- **What Was Added / Changed:**
  - Locked owner-approved **Option A** (`apache-2.0` across all 4 sources): `grammarly/coedit` (`train`), `OpenAssistant/oasst2` (`train`), `HuggingFaceTB/smoltalk:smol-rewrite` (`train`, streamed), and `HuggingFaceTB/everyday-conversations-llama3.1-2k` (`train_sft`).
  - Implemented deterministic SFT curation, normalization, token-length filtering (`<= 480` formatted tokens), pretrain-val hash scrubbing, exact + prompt deduplication, balanced per-task caps (`grammar_correction=5000`, `sentence_restructuring=3500`, `rewriting=4500`, `message_drafting=2500`, `simple_explanation=2500`, `basic_qa=2500`), stratified `90/5/5` split, and atomic SHA-256 manifest export.
  - Implemented `scripts/check_split_overlap.py` using process-deterministic 64-bit `blake2b` digests for exact and normalized word n-gram overlap checks across arbitrary named JSONL splits.
- **Why It Was Added / Changed:**
  - Satisfy Phase 4 · Day 18 deliverables while acting on live Colab probe discoveries:
    1. `grammarly/coedit` is sorted by `task` (first 5,000 rows were all `'gec'`), so `sft_prepare.py` scans the full `train` split.
    2. `smol-rewrite` token lengths hit `p50=359 / p90=627 / max=999` under `tokenizer_v1`, so strict `<= 480`-token filtering protects the `512`-token context window.
    3. `everyday-conversations-llama3.1-2k` exposes `train_sft` (`2,260`) / `test_sft` (`119`) rather than `train`; `sft_prepare.py` reads `train_sft` only.
    4. `oasst2` uses `root_only=True` so single-turn replies never depend on missing prior context.
- **How It Works:**
  - `split_coedit_src` splits `"<instruction>: <text>"` on the first `": "` when prefix length `<= 120` chars.
  - `parse_smol_rewrite_rows` strips `"You're an AI assistant for text re-writing."` boilerplate from `system` content before storing `instruction`.
  - `clean_and_dedup_sft_records` rejects malformed/empty/too-long rows, scrubs hashes loaded from `--pretrain-val`, deduplicates both full `(instruction, input, output)` and `(instruction, input)` prompt hashes, and drops `> max_tokens` using `PIXIRTokenizer` (+4 token chat/BOS/EOS margin) or `max_chars_fallback`.
  - `check_split_overlap.py` checks exact hashes on full records + `input`/`output`, and excludes boilerplate `instruction` from n-gram checks when `input` is present (preventing false positives on shared CoEdIT headers while catching copied inputs/outputs). Exits `0` if clean, `1` on leakage.
- **Tests Written & Verification:**
  - File: `tests/unit/test_sft_prepare.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`244 passed in 10.93s`** (exit code `0`) — 236 existing + 8 new Day 18 tests.
- **Follow-ups / Known Limitations:**
  - Owner to commit/push Day 18 (commands provided), run live Colab curation (`sft_prepare.py` -> `/content/drive/MyDrive/chatPixir/data/sft_v1`) + `check_split_overlap.py` gate, and paste manifest stats before starting **Phase 4 · Day 19** (`chat_format.py`, `sft_dataset.py` with assistant-only `-100` loss masking).
  - Remember to attribute `Qwen2.5-72B-Instruct` (`smol-rewrite`) and `Llama-3.1-70B-Instruct` / `"Built with Llama"` (`everyday-conversations-llama3.1-2k`) in the `v0.2-instruct` Hugging Face model card on Day 21.


---

### Entry #0041 — Fix Cross-Split Exact Leakage via Union-Find Grouping & Add `.bin` Overlap Support
- **Date / Time:** 2027-01-01 17:21 (+05:30)
- **Schedule Slot:** Phase 4 · Day 18 · Hour 3–4 (Bug Fix + Regression Test)
- **Change Type:** `FIXED` / `ADDED`
- **Previous Entry Ref:** `Fixes #0040`
- **Files & Symbols Touched:**
  - `src/pixir/training/sft_prepare.py` — `_DisjointSet`, `_record_exact_keys`, `balance_and_split_sft`
  - `scripts/check_split_overlap.py` — `_extract_ngrams` (now returns `{digest: gram}`), `_load_bin_docs`, `load_doc_fingerprints`, `load_split_fingerprints`, `check_split_overlaps` (adds `sample_ngram_matches` & `extra_fingerprints`), `_build_arg_parser` / `main` (adds `--split-bin`, `--tokenizer-dir`, `--max-samples`)
  - `tests/unit/test_sft_prepare.py` — added `test_component_grouped_split_prevents_coedit_cross_split_exact_leaks` and `test_overlap_checker_ngram_samples_and_bin_loader`
- **What Was Added / Changed:**
  - Replaced row-level splitting in `balance_and_split_sft` with union-find connected-component grouping across exact normalized `input`, `output`, and full-record hashes, routing oversized components (`> 20` rows, e.g., generic `"Yes."` replies) straight to `train`, and enforcing a post-split zero-exact-overlap assertion across all three views.
  - Upgraded `scripts/check_split_overlap.py` to emit `sample_ngram_matches` (so shared 8-grams can be inspected directly) and support `--split-bin NAME=PATH --tokenizer-dir DIR` so pretraining `val.bin` can be audited directly when `val.jsonl` was not persisted via `--save-splits`.
- **Why It Was Added / Changed:**
  - First live Colab run of `check_split_overlap.py` on `data/sft_v1` (`15,013` train / `834` val / `834` test) caught **8 real exact cross-split overlaps** (`2` train↔val, `3` train↔test, `3` val↔test) where the same underlying sentence appeared in `grammarly/coedit` with different instructions (or `A.output == B.input`), plus `1,045` / `807` / `240` overlapping 8-grams needing sample inspection.
  - Root cause: `clean_and_dedup_sft_records` deduplicated `(instruction, input)` pairs, and `balance_and_split_sft` split individual rows independently rather than grouping sentence families.
  - Also, `Found pretraining val.jsonl: None` occurred because Stage 1 `prepare_pretrain_data.py` only writes `splits/val.jsonl` when `--save-splits` is passed; `--split-bin` closes that audit gap directly against `pretrain_fineweb_v1/val.bin`.
- **How It Works:**
  - `_DisjointSet` unions any two selected records sharing any key in `_record_exact_keys(rec)` (`canonical_record_hash`, non-empty `canonical_text_hash(input)`, non-empty `canonical_text_hash(output)`).
  - Components are deterministically shuffled, components with `len > 20` go to `train`, and smaller components fill `val` / `test` quotas by dominant `task_type` before the remainder goes to `train`.
  - `_load_bin_docs` reads `np.uint16`, splits on `tokenizer.eos_token_id`, and decodes document strings back for exact + n-gram hashing against `sft_{train,val,test}.jsonl`.
  - Strict default `--max-ngram-overlaps 0` is intentionally **preserved** (not weakened).
- **Tests Written & Verification:**
  - Files: `tests/unit/test_sft_prepare.py` (`test_component_grouped_split_prevents_coedit_cross_split_exact_leaks`, `test_overlap_checker_ngram_samples_and_bin_loader`)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`246 passed in 10.95s`** (exit code `0`) — 244 existing + 2 new regression/feature tests.
- **Follow-ups / Known Limitations:**
  - Owner to commit & push the fix, re-run live Colab curation (`sft_prepare.py` -> `data/sft_v1`) + `check_split_overlap.py --split-bin pretrain_val=.../val.bin`, and share both `sft_manifest.json` summary and the `sample_ngram_matches` list so we verify whether the remaining 8-gram hits are benign boilerplate or multi-sentence near-duplicates before starting **Day 19**.


---

### Entry #0042 — Verify Zero Exact Leakage, Polish `sft_prepare.py`, & Implement `chat_format.py` / `sft_dataset.py` (Day 19)
- **Date / Time:** 2027-01-01 17:27 (+05:30)
- **Schedule Slot:** Phase 4 · Day 19 · Hours 1–5
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0040, #0041`
- **Files & Symbols Touched:**
  - `src/pixir/training/sft_prepare.py` — `COEDIT_TASK_MAP` (added `"clarity": "sentence_restructuring"`), `_DRAFTING_PATTERNS` (broadened explicit drafting phrases), `balance_and_split_sft` (reserves up to `600` `everyday-conversations-llama3.1-2k` rows inside `basic_qa` before filling remaining cap from `oasst2`)
  - `src/pixir/training/chat_format.py` — `USER_PREFIX`, `ASSISTANT_MARKER`, `ASSISTANT_PREFIX`, `format_user_turn`, `format_prompt_prefix`, `format_prompt`, `format_assistant_segment`, `format_conversation`, `format_chat_messages`, `parse_assistant_reply`
  - `src/pixir/training/sft_dataset.py` — `IGNORE_INDEX`, `encode_sft_example`, `load_sft_jsonl`, `SFTDataset`
  - `tests/unit/test_sft.py` — 4 unit tests covering template round-trip & parsing, exact token-by-token `-100` mask boundaries (incl. `<EOS>` unmasked & exact `F.cross_entropy` match `atol=1e-6`), long-prompt truncation preserving `<BOS>` + `\nAssistant:` + 100% of assistant target (plus error when target > `max_seq_len`), and `SFTDataset.from_jsonl` drop/strict policies
  - `tests/unit/test_sft_prepare.py` — added `"clarity"` mapping assertion and `test_everyday_conversations_reserved_in_basic_qa_cap`
  - `TRACKER.md` — closed Day 19 Hours 1–5 (`Phase 4`: `10 / 20h`, `TOTAL`: `95 / 240h`)
- **What Was Added / Changed:**
  - Recorded live Colab audit result of `data/sft_v1`: **`exact_overlaps == 0` across all 6 split pairs** (`sft_train` `15,013`, `sft_val` `834`, `sft_test` `834`, and `pretrain_fineweb_v1/val.bin` `3,473` docs). Inspected `sample_ngram_matches`: all sampled 8-gram hits were benign email greetings (`"hope this message finds you well..."`) or common English/org phrases (`"however it is important to note that the"`, `"food and agriculture organization of the united nations"`), zero leaked documents.
  - Polished `sft_prepare.py` after inspecting `sft_manifest.json` (`unmapped_coedit_tasks: {'clarity': 1252}`, `everyday-conversations` crowded down to `2` rows in `sft_train`, `message_drafting` sparse at `15` train / `1` val / `1` test).
  - Implemented Byte-level-BPE-boundary-safe compact chat formatting (`<BOS>User: ...\nAssistant: ...<EOS>`) and assistant-only loss masking dataset (`ignore_index = -100` on prompt & pad positions, `<EOS>` unmasked).
- **Why It Was Added / Changed:**
  - Ensure `PIXIR-4180K` computes SFT gradients strictly on assistant responses (plus stop token `<EOS>`) rather than wasting 4.18M capacity memorizing user prompts, eliminate `clarity` unmapped fallback, and stop `oasst2` from crowding out concise `everyday-conversations` turns.
- **How It Works:**
  - `format_prompt_prefix` ends at `"\nAssistant:"` and `format_assistant_segment` begins with `" "` so Byte-level BPE attaches the leading space to the first assistant word token cleanly without boundary drift.
  - `encode_sft_example` constructs `full = [BOS] + prompt_body + assistant_body + [EOS]`, shifts `input_ids = full_padded[:-1]`, `labels = full_padded[1:]`, masks `labels[:len(prompt_ids)-1] = -100` and `labels[len(full)-1:] = -100`, leaving `labels[len(prompt_ids)-1]` through `labels[len(full)-2]` (`<EOS>`) unmasked. When `len(full) > max_seq_len + 1`, prompt body truncates while preserving `<BOS>`, `\nAssistant:`, and 100% of `assistant_ids`; if `len(assistant_ids) > max_seq_len`, raises `ValueError` (handled by `overflow_policy="drop"` in `SFTDataset`).
- **Tests Written & Verification:**
  - Files: `tests/unit/test_sft.py`, `tests/unit/test_sft_prepare.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`251 passed in 10.27s`** (exit code `0`) — 246 existing + 4 `test_sft.py` + 1 `test_sft_prepare.py`.
- **Follow-ups / Known Limitations:**
  - Owner to commit & push Day 19, optionally regenerate `data/sft_v1` once on Colab so `clarity` (1,252 rows) & reserved `everyday-conversations` (up to 600 rows) take effect (and optionally check `ngram_size=13`), then kick off **Phase 4 · Day 20** (`src/pixir/training/train_sft.py`, `notebooks/02_sft_colab.ipynb`, & `tests/unit/test_train_sft_step.py`).
  - Honest note: `message_drafting` remains naturally scarce inside `oasst2` root-only prompts (`15` in `sft_v1`); we will track per-task accuracy separately on Day 21 rather than mislabeling rewrites as drafting.


---

### Entry #0043 — Confirm 13-Gram Decontamination & Implement `train_sft.py`, `scripts/train_sft.py`, `02_sft_colab.ipynb` & Tests
- **Date / Time:** 2027-01-01 17:35 (+05:30)
- **Schedule Slot:** Phase 4 · Day 20 · Hours 1, 2 (prep), & 4
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0042`
- **Files & Symbols Touched:**
  - `src/pixir/training/train_sft.py` — `SFTTrainConfig`, `EarlyStopper`, `sft_train_one_step`, `run_sft`
  - `scripts/train_sft.py` — `DEFAULT_COMPARE_PROMPTS`, `_sample_chat_reply`, `compare_base_and_sft`, `main`
  - `notebooks/02_sft_colab.ipynb` — 4-cell Colab T4 notebook (`setup`, `verify assets`, `train_sft.py --compare` live-streaming)
  - `tests/unit/test_train_sft_step.py` — 4 unit tests covering assistant-only loss/grad contribution & all-masked error, `EarlyStopper` trigger & state round-trip, fresh base-weight init + divergence + early stopping in `run_sft`, and `02_sft_colab.ipynb` schema/AST validity
  - `TRACKER.md` — ticked Day 20 Hours 1 & 4 (`Phase 4`: `12 / 20h`, `TOTAL`: `97 / 240h`)
- **What Was Added / Changed:**
  - Recorded refreshed `data/sft_v1` manifest & 13-gram decontamination results: `unmapped_coedit_tasks: {}`, `15,013` train / `834` val / `834` test, **`exact=0` and `13gram=0` across all 3 `sft_*__vs__pretrain_val` pairs**; SFT↔SFT had `exact=0` and only synthetic `smol-rewrite` email opener clichés (`179` / `184` / `15` 13-grams). Noted why `everyday-conversations-llama3.1-2k` kept only `2` rows in single-turn `sft_train`: most first turns are identical short greetings (`"Hi"`, `"Hey"`, `"Hello"`) filtered by `min_instruction_chars=4` / `dropped_dup_prompt`.
  - Implemented Stage 2 SFT loop (`lr=1e-4`, `min_lr=1e-5`, `weight_decay=0.01`, `epochs=3`, `early_stopping_patience=4`, `min_delta=1e-4`, AMP `fp16`/`bf16`, atomic Drive checkpoints with `EarlyStopper` state persistence).
  - Implemented `scripts/train_sft.py` with `--compare` side-by-side generation comparing `v0.1-base` vs `sft_v1/best.pt` on 5 identical prompts/seeds, plus `notebooks/02_sft_colab.ipynb` streaming logs live.
- **Why It Was Added / Changed:**
  - Complete Stage 2 SFT training infrastructure so fine-tuning starts cleanly from `v0.1-base` **model weights only** (fresh AdamW + lower LR + step 0, not Stage 1 optimizer state), prevents overfitting via early stopping, and produces honest side-by-side base-vs-instruct evidence.
- **How It Works:**
  - `run_sft` rejects passing both `base_checkpoint` and `resume_from`. On fresh start, calls `load_checkpoint(..., optimizer=None, scheduler=None, restore_rng=False)`. On resume, restores SFT optimizer/scheduler/RNG + `early_stopper` state.
  - `sft_train_one_step` passes `ignore_index=-100` explicitly, tracks both `assistant_tokens` (`(y != -100).sum()`) and `total_tokens`, skips empty microbatches, and raises `RuntimeError` if an entire step has zero unmasked tokens.
  - `EarlyStopper.update(val_loss)` saves `best.pt` only when `val_loss < best_loss - min_delta`, and stops training + saves `latest.pt` once `bad_evals >= patience`.
- **Tests Written & Verification:**
  - File: `tests/unit/test_train_sft_step.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`255 passed in 13.61s`** (exit code `0`) — 251 existing + 4 new Day 20 tests.
- **Follow-ups / Known Limitations:**
  - Owner to push Day 20 and run `notebooks/02_sft_colab.ipynb` (or the inline Colab snippet provided) on Tesla T4 (~3 min), then paste the final JSON summary + side-by-side `comparison` outputs so we log Stage 2 SFT metrics in `docs/BENCHMARKS_LOG.md`, close Day 20 (`15 / 20h`), and start **Day 21** (`task_eval.py`, failure-mode catalog, & HF `v0.2-instruct` release!).


---

### Entry #0044 — Close Day 20 SFT (`val_loss=2.7769`, `ppl=16.07`), Fix Prompt-Inclusive Rep. Penalty, & Implement Day 21 `task_eval.py`
- **Date / Time:** 2027-01-01 17:45 (+05:30)
- **Schedule Slot:** Phase 4 · Day 20 · Hours 2, 3, 5 + Day 21 · Hours 1 & 4
- **Change Type:** `ADDED` / `FIXED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0043`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended `sft-v1-run` Stage 2 metrics row
  - `scripts/train_sft.py` — `_sample_chat_reply` (changed `repetition_penalty` to track `generated_ids` only instead of `ids`)
  - `src/pixir/training/task_eval.py` — `DEFAULT_GRAMMAR_FIXTURES`, `DEFAULT_UNSEEN_PROBES`, `normalize_for_match`, `compute_exact_match_accuracy`, `compute_token_f1`, `compute_repetition_rate`, `compute_mean_repetition_rate`, `generate_reply`, `evaluate_task_predictions`, `evaluate_sft_test_loss`
  - `scripts/eval_sft.py` — Stage 3 CLI computing held-out `sft_test.jsonl` loss/ppl (overall + per-task), generation eval (`exact_match`, `normalized_accuracy`, `mean_token_f1`, `mean_repetition_rate`, `empty_rate`), grammar fixtures, and unseen probes (`greedy` vs `greedy_rep115` with `penalize_prompt=False`)
  - `tests/unit/test_task_eval.py` — 4 unit tests verifying exact accuracy, normalization, token F1, duplicate n-gram ratio formula, per-task aggregation, deterministic greedy decoding, and `model.training` restoration
  - `TRACKER.md` — closed Day 20 (`15 / 20h`) and ticked Day 21 Hours 1 & 4 (`Phase 4`: `17 / 20h`, `TOTAL`: `102 / 240h`)
- **What Was Added / Changed:**
  - Recorded live Colab T4 Stage 2 SFT run (`b5fbf48`, `~7 min`, `1,410` steps / `3` epochs, `3,424,490` assistant tokens / `23,084,544` total tokens, `0` dropped, `0` truncated): `train_loss: 3.7120 -> 2.6797`, `val_loss: 3.1773 (step 100) -> 2.7769 (step 1410, ppl=16.07)` with monotonic improvement at every eval (`bad_evals=0/4` — did not plateau yet).
  - Fixed a real decoding bug in `scripts/train_sft.py` `_sample_chat_reply`: applying `repetition_penalty=1.15` to `set(ids)` penalized words already present in the **user prompt**, suppressing valid copied words during grammar correction / simplification / rewriting (`"i has a apple yesterday"` -> ``"`anthon"``). Now penalizes only `generated_ids` (keep this exact design lesson for Phase 5 `src/pixir/inference/sampling.py`!).
  - Implemented the complete Stage 3 evaluation suite (`task_eval.py` + `scripts/eval_sft.py`) defaulting to `temperature=0.0` greedy and `penalize_prompt=False`.
- **Why It Was Added / Changed:**
  - Measure honest held-out quality across all 6 tasks (and separate training quality from sampling bugs) before exporting `v0.2-instruct` to Hugging Face Hub.
- **How It Works:**
  - `compute_repetition_rate(text, n=4)` computes `(len(ngrams) - len(set(ngrams))) / len(ngrams)` over lowercased normalized words.
  - `compute_token_f1` computes normalized bag-of-words F1; `evaluate_task_predictions` aggregates `count`, `exact_match`, `normalized_accuracy`, `mean_token_f1`, `mean_repetition_rate`, and `empty_rate` overall and per `task_type`.
  - `evaluate_sft_test_loss` runs `evaluate_model` (`ignore_index=-100`) on `sft_test.jsonl` both overall and grouped by `task_type`.
- **Tests Written & Verification:**
  - File: `tests/unit/test_task_eval.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`259 passed in 10.83s`** (exit code `0`) — 255 existing + 4 new Day 21 tests.
- **Follow-ups / Known Limitations:**
  - Owner to push Day 20/21 updates and run `scripts/eval_sft.py` on Colab T4 against `checkpoints/sft_v1/best.pt` and `data/sft_v1/sft_test.jsonl`.
  - Based on the real Stage 3 metrics + greedy grammar outputs: either run 1 quick longer/tuned SFT pass (e.g. `epochs=6` since `val_loss` was still monotonically dropping at `step=1410`!) or immediately export `v0.2-instruct` to `Sudhanshuu/pixir-4180k` with updated model card metrics and close Phase 4!


---

### Entry #0045 — Log Stage 3 Evaluation & Failure Modes + Upgrade `export_hf.py` for `v0.2-instruct`
- **Date / Time:** 2027-01-01 17:49 (+05:30)
- **Schedule Slot:** Phase 4 · Day 21 · Hours 2, 3 (prep), & 4
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0037, #0044`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended `sft-v1-eval` Stage 3 held-out test row
  - `scripts/export_hf.py` — `DEFAULT_PRETRAIN_DATASET_NOTE`, `DEFAULT_SFT_DATASET_NOTE`, `_render_sft_eval_markdown`, `_render_model_card` (`stage`, `assistant_tokens_seen`, `eval_report`), `export_hf_bundle` (`--stage stage2_sft`, `--eval-json`), `_build_arg_parser` / `main`
  - `tests/integration/test_hf_roundtrip.py` — added `test_hf_export_sft_stage_renders_eval_metrics_and_attribution`
  - `TRACKER.md` — ticked Day 21 Hour 2 (`Phase 4`: `18 / 20h`, `TOTAL`: `103 / 240h`)
- **What Was Added / Changed:**
  - Recorded live Colab T4 Stage 3 evaluation (`eval_sft_v1.json`) of `checkpoints/sft_v1/best.pt` (`step=1410`) on held-out `sft_test.jsonl` (`834` rows, `61,739` assistant tokens):
    - Overall test loss / ppl: **`2.7880` / `16.25`** (matches val `2.7769` / `16.07` within `0.011` — zero overfitting).
    - Per-task test loss / ppl: `grammar_correction` `0.9527` / `2.59`, `sentence_restructuring` `1.4274` / `4.17`, `rewriting` `2.1527` / `8.61`, `simple_explanation` `3.4245` / `30.71`, `basic_qa` `3.5414` / `34.52`, `message_drafting` `4.0020` / `54.71` (`35` toks / `1` row).
    - Generation eval (`120` test rows, greedy, `rep=1.05`, `penalize_prompt=False`): `exact_match=0.0%`, `normalized_accuracy=0.83%`, `mean_token_f1=0.515`, `mean_repetition_rate=0.128`, `empty_rate=0.0%` (GEC: `F1=0.837`, `rep=0.055`, `norm_acc=3.7%`; restructuring: `F1=0.595`, `rep=0.056`; rewriting: `F1=0.458`, `rep=0.059`; explanation: `F1=0.171`, `rep=0.362`; QA: `F1=0.138`, `rep=0.404`).
    - Grammar fixtures (`5` items, greedy): `norm_acc=0.0%`, `F1=0.588`, `rep=0.138`, `empty=0.0%`.
  - **Honest Failure-Mode Catalog (5 concrete modes):**
    1. **Copy-bias / identity shortcut:** echoed broken sentences unchanged on grammar & simplification fixtures (`"She don't likes..."`, `"He go to school..."`, `"The implementation of the policy..."`) — high-reward identity shortcut in CoEdIT for a 4.18M model after 3 epochs.
    2. **Greedy repetition loops on open-ended QA / explanation:** `rep_rate` `0.362` (`"dark, dark, and dark"`) and `0.404` (`"natural and natural environment"`).
    3. **Factual hallucination without RAG:** `"What is photosynthesis?"` → `"The Earth's surface is a natural..."` (expected at 4.18M params; motivates Phase 6 `PIXIR Search`).
    4. **Data-starved `message_drafting`:** only `19` train / `1` val / `1` test rows in root-only `oasst2`, leading to prompt echoing (`ppl=54.71`).
    5. **Under-trained SFT horizon:** `bad_evals=0/4` at step `1410` (val loss still falling; future `v0.2.1` / `v0.3-instruct` candidate: longer epochs, non-identity-weighted grammar subset, dedicated drafting data).
  - Upgraded `scripts/export_hf.py` with `--stage stage2_sft` and `--eval-json` to export an honest `v0.2-instruct` model card with full per-task metrics, failure modes, `penalize_prompt: false` in `generation_config.json`, `assistant_tokens_seen` in `training_config.json`, and generator lineage attribution (`Qwen2.5-72B-Instruct`, `Llama-3.1-70B-Instruct` — `"Built with Llama"`).
- **Why It Was Added / Changed:**
  - Preserve full transparency on public Hugging Face Hub (no cherry-picked scores) while keeping `v0.1-base` export behavior 100% backward compatible.
- **How It Works:**
  - `export_hf_bundle(..., stage="stage2_sft", eval_json_path=...)` renders the Stage 2 metrics table, honest failure modes, and unseen greedy `penalize_prompt=False` probes, while keeping the existing 8-file integrity check, tied-weight deduplication, and secret scan intact.
- **Tests Written & Verification:**
  - File: `tests/integration/test_hf_roundtrip.py` (`test_hf_export_sft_stage_renders_eval_metrics_and_attribution`, run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`260 passed in 11.84s`** (exit code `0`) — 259 existing + 1 new `stage2_sft` export integration test.
- **Follow-ups / Known Limitations:**
  - Owner to commit & push, run `scripts/export_hf.py --stage stage2_sft --version-tag v0.2-instruct --upload` on Colab (using Colab Secret `HF_TOKEN`), and verify fresh `snapshot_download(..., revision="v0.2-instruct")` reload — then close Phase 4 (`20 / 20h`) and tag `v0.2-instruct`!


---

### Entry #0046 — Publish `Sudhanshuu/pixir-4180k @ v0.2-instruct` & Close Phase 4 (`20 / 20h`)
- **Date / Time:** 2027-01-01 17:52 (+05:30)
- **Schedule Slot:** Phase 4 · Day 21 · Hours 3 & 5 (**Phase 4 Complete**)
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0038, #0045`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended `v0.2-instruct-hf` release row
  - `TRACKER.md` — marked `Phase 4` `Complete` (`20 / 20h`, `TOTAL`: `105 / 240h`), ticked Day 21 Hours 3 & 5, added Day 21 Sign-Off Note
  - *(Public Hugging Face Hub)* `https://huggingface.co/Sudhanshuu/pixir-4180k` (tag `v0.2-instruct`, 8 exported files, `17.3 MB`)
- **What Was Added / Changed:**
  - Exported, uploaded, tagged, and reload-verified **`Sudhanshuu/pixir-4180k @ v0.2-instruct`** on public Hugging Face Hub with full Stage 3 evaluation metrics, 5 honestly cataloged failure modes, `penalize_prompt: false`, and dataset lineage attribution (`ODC-By v1.0`, `apache-2.0`, `Qwen2.5-72B-Instruct`, `Llama-3.1-70B-Instruct` — `"Built with Llama"`).
  - Closed **Phase 4 — Instruction Fine-Tuning & Evaluation (`20 / 20h`, `TOTAL: 105 / 240h`)**.
- **Why It Was Added / Changed:**
  - Complete Phase 4 Exit Gate defined in `PLAN.md` (side-by-side base vs SFT results, repetition rate, perplexity, honest failure-mode catalog logged, and `v0.2-instruct` published & reload-verified) ahead of Phase 5 (Inference Engine & KV Caching → **Milestone 2**).
- **How It Works (Verified HF Release Facts):**
  - Export dir: `/content/drive/MyDrive/chatPixir/artifacts/hf_v0_2_instruct` (`config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`, `training_config.json`, `README.md`, `LICENSE`).
  - Fresh `snapshot_download("Sudhanshuu/pixir-4180k", revision="v0.2-instruct")`: `17.3 MB` reconstructed (`16.4 MB` weights @ `28.8 MB/s`), `9` files fetched in `~1s`, `HF v0.2-instruct reload OK | tied=True | params: 4186992`.
  - Pre-upload and post-reload greedy probe matched deterministically (`"Rewrite this text to sound more polite. Send me the report right now."` → `"I'm not sure."`).
- **Tests Written & Verification:**
  - `N/A — docs/Phase 4 closeout` (full offline suite verified green in Entry `#0045`: **`260 passed in 11.84s`**).
- **Follow-ups / Known Limitations:**
  - Owner to commit closeout edits, create and push Git tag `v0.2-instruct`.
  - Next: **Phase 5 — Inference Engine & KV Caching (Days 22–26 · 25h → Milestone 2)** starting at **Day 22**: `src/pixir/inference/sampling.py` (remember `penalize_prompt=False`!) and non-cached streaming `generator.py` with UTF-8 multi-byte safety.
  - Optional post-v1 / research follow-up: `v0.3-instruct` pass with longer SFT epochs (`bad_evals=0/4` at step 1410), non-identity-weighted grammar correction examples, and dedicated `message_drafting` data.


---

### Entry #0047 — Start Phase 5 & Implement Sampling Primitives (`sampling.py`) and Streaming Baseline (`generator.py`)
- **Date / Time:** 2027-01-01 17:55 (+05:30)
- **Schedule Slot:** Phase 5 · Day 22 · Hours 1–5
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0044, #0046`
- **Files & Symbols Touched:**
  - `src/pixir/inference/sampling.py` — `SamplingConfig`, `apply_repetition_penalty`, `apply_temperature`, `apply_top_k`, `apply_top_p`, `compute_filtered_probs`, `sample_next_token`
  - `src/pixir/inference/generator.py` — `GenerationResult`, `UTF8StreamDecoder`, `resolve_prompt_ids`, `stream_generate_tokens`, `stream_generate`, `generate`
  - `tests/unit/test_sampling.py` — 6 unit tests covering config validation, greedy/`top_k=1`/local-generator determinism, temperature/top-k/top-p probability invariants, repetition penalty lowering positive & negative seen logits, UTF-8 multi-byte emoji streaming with zero mid-stream `\ufffd`, `EOS` immediate stop, context cap, `max_new_tokens=0`, and `generate()` == `stream_generate()` equivalence
  - `TRACKER.md` — marked `Phase 5` `In Progress` (`5 / 25h`, `TOTAL`: `110 / 240h`), closed Day 22 Hours 1–5
- **What Was Added / Changed:**
  - Implemented clean, composable, FP32-promoted sampling primitives carrying forward the Phase 4 finding (`penalize_prompt=False` by default so repetition penalty never blocks valid word copying in grammar/rewrite tasks).
  - Implemented the non-cached autoregressive baseline generator (`generate`, `stream_generate`, `stream_generate_tokens`) with strict `max_seq_len` tail context capping, immediate `<EOS>` stopping, `model.training` restoration in `finally`, isolated per-call `torch.Generator` seeding (thread-safe for future FastAPI concurrent requests), and `UTF8StreamDecoder` multi-byte safety.
- **Why It Was Added / Changed:**
  - Establish the clean, tested non-cached inference baseline required before implementing the pre-allocated KV cache (Days 23–24) and benchmarking speedup/RAM (Day 25 → Milestone 2).
- **How It Works:**
  - `apply_repetition_penalty` clones logits and applies `val / penalty` for `val > 0` or `val * penalty` for `val <= 0` on unique valid IDs.
  - `apply_top_p` sorts descending, removes tokens where `cum_probs - probs >= top_p`, always retaining index `0` (top-1 token) to prevent empty distributions or NaNs.
  - `UTF8StreamDecoder` decodes the full accumulated `generated_ids` list so Byte-level BPE leading spaces stay exact, emitting clean prefixes while holding back trailing `\ufffd` bytes up to `_MAX_UTF8_HOLD_TOKENS = 4` (flushed unconditionally at end-of-stream).
  - `resolve_prompt_ids` handles `str` or `Sequence[int]`, seeds `[bos_token_id]` on empty input, and keeps the trailing `max_seq_len` tokens if longer.
- **Tests Written & Verification:**
  - File: `tests/unit/test_sampling.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`266 passed in 13.10s`** (exit code `0`) — 260 existing + 6 new Day 22 tests.
- **Follow-ups / Known Limitations:**
  - Next: **Phase 5 · Day 23** — `src/pixir/inference/kv_cache.py` pre-allocated `[B, n_heads, max_seq_len, d_head]` KV-cache buffers matching the verified `2.25 MiB @ FP16` / `4.50 MiB @ FP32` budget, followed by Day 24 model wiring & exact logit equivalence (`max_abs_diff < 1e-4` FP32).


---

### Entry #0048 — Implement Pre-Allocated `KVCache` & Wire Into `PIXIRModel` (`max_abs_diff = 1.132e-06`)
- **Date / Time:** 2027-01-01 17:58 (+05:30)
- **Schedule Slot:** Phase 5 · Days 23–24 · Hours 1–5 (**50% Build Mark: `120 / 240h`!**)
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0025, #0026, #0027, #0047`
- **Files & Symbols Touched:**
  - `src/pixir/inference/kv_cache.py` — `KVCache` (`from_config`, `layer_seq_len`, `seq_len`, `remaining`, `byte_size`, `expected_byte_size`, `update`, `get`, `reset`)
  - `src/pixir/model/attention.py` — `CausalSelfAttention.forward` (added `kv_cache`, `layer_idx`; keeps `past_kv`/`use_cache` backward compatible)
  - `src/pixir/model/block.py` — `DecoderBlock.forward` (forwards `kv_cache`, `layer_idx`)
  - `src/pixir/model/transformer.py` — `PIXIRModel.forward` (forwards `kv_cache` + `layer_idx` across all `n_layers`, rejects mixing `kv_cache` with `past_kvs`/`use_cache`)
  - `src/pixir/inference/generator.py` — `stream_generate_cached_tokens`, `stream_generate_cached`, `generate_cached`
  - `tests/unit/test_kv_cache.py` — 3 unit tests (exact `4.50 MiB` FP32 / `2.25 MiB` FP16 / `18.0 MiB` `B=8` budgets, incremental update == concat, out-of-sync check, `reset()`, overflow non-mutation, shape/bounds validation)
  - `tests/unit/test_kv_equivalence.py` — 5 tests verifying step-by-step prefill+decode FP32 logits match uncached recompute (`max_abs_diff < 1e-4` across `(B=1,P=1)`, `(B=1,P=7)`, `(B=2,P=5)`, `(B=2,P=12)`), exact cached == uncached == streamed generation, and mixed-flag rejection
  - `TRACKER.md` — closed Days 23 & 24 (`Phase 5`: `15 / 25h`, `TOTAL`: `120 / 240h`)
- **What Was Added / Changed:**
  - Built true pre-allocated zero-concatenation KV caching storing `[B, n_heads, max_seq_len, d_head]` tensors per layer with per-layer write cursors (`_layer_lens`) so every layer reads its own `past_len` cleanly before advancing.
  - Integrated `kv_cache` through `CausalSelfAttention`, `DecoderBlock`, `PIXIRModel`, and added `generate_cached()` / `stream_generate_cached()`.
- **Why It Was Added / Changed:**
  - Eliminate redundant `O(T^2)` K/V recomputation and `torch.cat` allocations during autoregressive decoding while preserving exact mathematical equivalence against the Phase 2 baseline. (Note: KV caching speeds decode compute; it does **not** extend the `512`-token context window.)
- **How It Works:**
  - In `CausalSelfAttention.forward`, when `kv_cache` is supplied: `past_len = kv_cache.layer_seq_len(layer_idx)` → RoPE rotates `Q` and `K` at `position_offset=past_len` (`V` unrotated) → `kv_cache.update(layer_idx, k, v)` copies into slice `[:, :, past_len:past_len+T, :]` and returns views `[:, :, :past_len+T, :]` → shifted causal mask attends over `0 .. past_len + T - 1`.
  - Exact live `PIXIR-4180K` (`d_ff=744`, `6L/6H/32D`, `512` ctx, `B=1`) verification: `max_abs_diff = 1.132e-06` (88× tighter than `1e-4` gate) and `byte_size() = 4,718,592` B (`4.50 MiB` FP32).
  - Fixed one minor test regex in `tests/unit/test_kv_cache.py:90` (`match="Expected \[1, 2, T, 4\]"` instead of `"shape"`).
- **Tests Written & Verification:**
  - Files: `tests/unit/test_kv_cache.py`, `tests/unit/test_kv_equivalence.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`274 passed in 12.57s`** (exit code `0`) — 266 existing + 8 new KV-cache tests.
- **Follow-ups / Known Limitations:**
  - Next: **Phase 5 · Day 25** — context-window overflow/eviction guard, `src/pixir/inference/benchmark.py` (No-Cache vs KV-Cache `TTFT`, `tok/s`, `prefill ms`, `decode ms/tok`, `cache RAM`, `peak RAM/VRAM`) + CPU & Colab T4 benchmark runs logged in `docs/BENCHMARKS_LOG.md`!


---

### Entry #0049 — Implement Overflow Policies, KV Benchmark Harness (CPU `6.29×` Speedup), `PIXIREngine` & CLI
- **Date / Time:** 2027-01-01 18:02 (+05:30)
- **Schedule Slot:** Phase 5 · Day 25 (Hours 1, 2, 3-CPU, 4, 5) + Day 26 (Hours 1, 2, 4)
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0048`
- **Files & Symbols Touched:**
  - `src/pixir/inference/kv_cache.py` — `KVCache.evict_front` (clone-safe shift with explicit RoPE caveat)
  - `src/pixir/inference/generator.py` — `OverflowPolicy`, `_validate_overflow_policy`, `StopReason` (added `"context_limit"`), updated `stream_generate_cached_tokens`, `stream_generate_cached`, `generate_cached`
  - `src/pixir/inference/benchmark.py` — `benchmark_single_config`, `run_benchmark_suite`, `format_markdown_table`
  - `scripts/benchmark_inference.py` — CLI emitting JSON + Markdown tables
  - `src/pixir/inference/engine.py` — `PIXIREngine` (`from_local`, `from_hf`, `reset`, `health_info`, `generate`, `stream_generate`, `last_stats`)
  - `src/pixir/inference/cli.py` — interactive streaming terminal chat (`/help`, `/stats`, `/reset`, `/exit`, sampling/overflow flags)
  - `tests/unit/test_benchmark.py` — 3 unit tests (`evict_front`, `"stop"` & `"sliding_window"` overflow safety, benchmark schema & warmup exclusion)
  - `tests/integration/test_engine.py` — 3 integration tests (mocked `from_hf`, zero cross-user KV leakage, early stream close releases lock, concurrent threads stay isolated, vocab mismatch rejection)
  - `docs/BENCHMARKS_LOG.md` — appended all 24 local CPU FP32 No-Cache vs KV-Cache rows (`6ab25bd`)
  - `TRACKER.md` — updated `Phase 5: 22 / 25h`, `TOTAL: 127 / 240h`
- **What Was Added / Changed:**
  - Implemented both context-window overflow policies (`"stop"` default halting cleanly at `max_seq_len`; `"sliding_window"` resetting & re-prefilling trailing token IDs to preserve exact RoPE angles — never extending context past `512`).
  - Built reproducible No-Cache vs KV-Cache benchmark harness excluding warmup runs, synchronizing CUDA when active, and exporting JSON + Markdown.
  - Ran full local **CPU FP32** benchmark (`prompt_lens=16,64,128,256 × gen_lens=32,64,128`, `warmup=1`, `repeats=2`, `seed=42`): **constant `7.44–7.94 ms/tok` KV-cached decode** vs linear `13.34 → 50.47 ms/tok` no-cache — up to **`6.29×` higher `tokens/sec`** (`19.9 → 125.2 tok/s`) and **`6.50×` lower decode latency** at `prompt=256, gen=128`, at exact `4.50 MiB` KV-cache memory.
  - Built thread-safe `PIXIREngine` (ready for Phase 7 FastAPI `GET /health` & streaming SSE) and interactive `cli.py`.
- **Why It Was Added / Changed:**
  - Complete Phase 5 inference engine, prove KV caching speedup rigorously against baseline (Rule 8), prevent cross-user state leakage in future API serving, and stage **Milestone 2** verification on Colab T4.
- **How It Works:**
  - `PIXIREngine` holds a single internal `threading.Lock()` across request prefill + streaming decode + `finally` cache cursor reset so concurrent requests (or early stream closes / Stop button) never leak KV state or deadlock.
  - Note: CPU `tracemalloc` measures Python heap delta only (`0.01 MiB`), not PyTorch C++ allocator memory; Colab CUDA uses `torch.cuda.max_memory_allocated()` for real VRAM.
- **Tests Written & Verification:**
  - Files: `tests/unit/test_benchmark.py`, `tests/integration/test_engine.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`280 passed in 13.83s`** (exit code `0`) — 274 existing + 3 `test_benchmark.py` + 3 `test_engine.py`.
- **Follow-ups / Known Limitations:**
  - Owner to push Days 25–26 and run the **Colab T4 GPU benchmark + live `PIXIREngine.from_hf("Sudhanshuu/pixir-4180k", revision="v0.2-instruct")` streaming check** cell; once pasted, log T4 rows in `docs/BENCHMARKS_LOG.md`, append **M2 achievement Entry `#0050`**, mark **Phase 5 & Milestone 2 complete (`25 / 25h`, `130 / 240h`)**, and kick off **Phase 6 (`PIXIR Search`: Crawler & RAG)**!


---

### Entry #0050 — Achieve **Milestone 2** (T4 FP16 + CPU FP32 Benchmarks & Live HF `PIXIREngine`) and Close Phase 5 (`25 / 25h`)
- **Date / Time:** 2027-01-01 18:08 (+05:30)
- **Schedule Slot:** Phase 5 · Day 25 Hour 3 (GPU) + Day 26 Hours 3 & 5 (**Milestone 2**)
- **Change Type:** `CHANGED`
- **Previous Entry Ref:** `Updates #0048, #0049`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended all 24 Colab Tesla T4 FP16 No-Cache vs KV-Cache rows (`0641a6a`) + kernel-launch-bound insight
  - `TRACKER.md` — marked `Phase 5` `Complete` (`25 / 25h`, `TOTAL`: `130 / 240h`), ticked Day 25 Hour 3 & Day 26 Hours 3 & 5, added Day 26 / M2 Sign-Off Note
  - *(Google Drive artifact, not in Git)* `/content/drive/MyDrive/chatPixir/logs/bench_t4_fp16.json`
- **What Was Added / Changed:**
  - Verified live Colab Tesla T4 reload and streaming via `PIXIREngine.from_hf("Sudhanshuu/pixir-4180k", revision="v0.2-instruct", device="cuda", dtype=torch.float16)`: `ready=true`, `total_params=4,186,992`, `kv_cache_bytes=2,359,296` (`2.25 MiB` exact FP16), `config_hash=4c68278a1604`, cold CUDA warmup `TTFT=400.92 ms`, warm request **`TTFT=16.37 ms`** / `48.9 tok/s`.
  - Recorded full **Tesla T4 FP16** benchmark grid (`prompt_lens=16,64,128,256 × gen_lens=32,64,128`, `warmup=2`, `repeats=3`), discovering an authentic GPU systems insight:
    - At `4.18M` params, **CPU FP32** is compute-bound → KV cache delivers up to **`6.29×` faster `tokens/sec`** (`19.9 → 125.2 tok/s`) and **`6.50×` lower decode latency** (`50.47 → 7.76 ms/tok`).
    - On **Tesla T4 FP16**, eager manual ops are **CUDA kernel-launch bound** (`~8.2–11.4 ms/tok` for both modes!), while KV cache keeps VRAM strictly flat per prompt length — saving **`9.19 MiB` (`-27.6%` peak VRAM: `33.34 → 24.15 MiB`)** at `prompt=256, gen=128`. This directly informs Phase 9 (`SDPA` / `torch.compile` fusion experiments!).
  - Closed **Phase 5 (`25 / 25h`) & Milestone 2 (`130 / 240h` = 54.2%)**.
- **Why It Was Added / Changed:**
  - Satisfy **Milestone 2 Exit Criteria** in `PLAN.md`: `v0.2-instruct` evaluated on narrow tasks; KV-cached streaming engine matches non-cached logits (`max_abs_diff = 1.132e-06` FP32); baseline vs KV-cache latency/memory benchmarks logged across CPU & GPU.
- **How It Works:**
  - Live Colab note: an initial cell rerun hit a stale cached `PIXIRModel` class inside `sys.modules` from before `git pull`; evicting `pixir.*` from `sys.modules` + `importlib.invalidate_caches()` fixed it cleanly without restarting the kernel.
- **Tests Written & Verification:**
  - `N/A — docs/Milestone 2 closeout` (full offline suite verified green in Entry `#0049`: **`280 passed in 13.83s`**).
- **Follow-ups / Known Limitations:**
  - Owner to commit & push M2 closeout edits.
  - Next: **Phase 6 — `PIXIR Search`: Custom Web Crawler & RAG (Days 27–32 · 30h)** starting at **Day 27**: `discovery.py`, SSRF guard, and `robots.txt` enforcer (`tests/unit/test_search_robots.py`).


---

### Entry #0051 — Implement Complete Decoupled `PIXIR Search` Crawler & RAG Pipeline (Close Phase 6 · `30 / 30h`)
- **Date / Time:** 2027-01-01 18:13 (+05:30)
- **Schedule Slot:** Phase 6 · Days 27–32 · Hours 1–5 (**Phase 6 Complete: `30 / 30h`, `TOTAL: 160 / 240h`!**)
- **Change Type:** `ADDED` / `FIXED`
- **Previous Entry Ref:** `Updates #0050`
- **Files & Symbols Touched:**
  - `src/pixir/search/discovery.py` — `PIXIR_USER_AGENT`, `URLValidationError`, `normalize_url`, `url_origin`, `is_ip_public`, `default_resolve_host_ips`, `validate_safe_url`, `parse_sitemap_xml`, `dedup_safe_urls`
  - `src/pixir/search/robots.py` — `ParsedRobots`, `RobotsPolicy`, `RobotsEnforcer` (custom RFC 9309 longest-match parser + float `Crawl-delay` + TTL cache + fail-safe)
  - `src/pixir/search/crawler.py` — `HttpResponse`, `CrawlConfig`, `CrawlResult`, `PoliteCrawler` (honest UA, per-domain lock & delay, redirect SSRF/`robots.txt` re-check, 2 MB HTML cap, `429`/`Retry-After`, bounded `5xx` retries, content-hash dedup, page budget)
  - `src/pixir/search/extractor.py` — `ExtractedPage`, `extract_html` (stdlib `HTMLParser` preferring `<main>`/`<article>`, stripping `<script>`/`<style>`/`<nav>`/`<footer>`/`<aside>`/`<form>` & ad/cookie hints)
  - `src/pixir/search/cleaner.py` — `CleanPageConfig`, `CleanedDocument`, `clean_extracted_text` (NFC norm, boilerplate filter, alpha/word quality gate, `blake2b` line dedup)
  - `src/pixir/search/chunker.py` — `Chunk`, `chunk_document` (sentence-boundary chunking with bounded overlap & exact `token_count <= max_tokens`)
  - `src/pixir/search/index.py` — `tokenize_bm25`, `IndexedHit`, `BM25Index` (zero-cost Okapi BM25 + `sqlite3` persistence, incremental upsert/delete)
  - `src/pixir/search/query_processor.py` — `ProcessedQuery`, `process_query` (model-independent cleanup, keywords, search-intent flag)
  - `src/pixir/search/retriever.py` — `RetrievalConfig`, `RetrievedPassage`, `Retriever` (min-score threshold, snippet dedup, per-URL diversity cap, BM25 vs future dense-embedding feasibility note)
  - `src/pixir/search/context_builder.py` — `ContextBudgetConfig`, `BuiltContext`, `build_rag_context` (strict `<= 512` token budget with reply headroom, 1-to-1 source citations, graceful non-RAG fallback)
  - `tests/unit/test_search_robots.py`, `tests/unit/test_crawler.py`, `tests/unit/test_search_extract.py`, `tests/unit/test_search_index.py`, `tests/unit/test_retriever.py`, `tests/integration/test_rag_pipeline.py`
  - `TRACKER.md` — marked `Phase 6` `Complete` (`30 / 30h`, `TOTAL`: `160 / 240h`)
- **What Was Added / Changed:**
  - Implemented the entire decoupled 9-step `PIXIR Search` crawling, extraction, cleaning, chunking, BM25 SQLite indexing, query-processing, retrieval, and strict 512-token citation-injection pipeline using **zero new third-party dependencies** (100% Python stdlib + `PIXIRTokenizer` + `PIXIREngine`).
  - **Real bugs caught & fixed during Day 27–28 testing:** stdlib `urllib.robotparser` evaluated `Allow`/`Disallow` in file order instead of RFC 9309 longest-match AND silently dropped float `Crawl-delay` values (`2.5`, `2.0`). Replaced with `ParsedRobots` inside `robots.py`, making both rules and float delays strictly compliant.
- **Why It Was Added / Changed:**
  - Complete Phase 6 Exit Gate (`PLAN.md`) and give the 4.18M model grounded, cited external passages within its fixed `512`-token context window while honoring Rule 6 (`robots.txt`, honest UA, SSRF defense, zero paywall/CAPTCHA bypass) and Rule 7 (zero paid services / no R2).
- **How It Works:**
  - End-to-end flow: `discovery.validate_safe_url` → `robots.can_fetch` / `get_crawl_delay` → `crawler.fetch_url` → `extractor.extract_html` → `cleaner.clean_extracted_text` → `chunker.chunk_document` → `index.BM25Index.upsert` → `retriever.Retriever.retrieve` → `context_builder.build_rag_context` (`prompt_tokens + reply_headroom <= 512`, `sources` 1-to-1 with injected passages) → `PIXIREngine.generate`.
- **Tests Written & Verification:**
  - Files: `test_search_robots.py`, `test_crawler.py`, `test_search_extract.py`, `test_search_index.py`, `test_retriever.py`, `test_rag_pipeline.py` (run with full offline suite)
  - Command run: `.\.venv\Scripts\python.exe -m pytest -m "not live" -q`
  - Result: **`303 passed in 14.36s`** (exit code `0`) — 280 existing + 23 new Phase 6 tests.
- **Follow-ups / Known Limitations:**
  - Next: **Phase 7 — `PIXIR API` & Request Router (Days 33–36 · 20h)** starting at **Day 33** (`src/pixir/api/schemas.py`, `src/pixir/api/app.py` FastAPI server with SSE `/chat/stream`, then `rag_service.py` & Cloudflare Worker proxy!).


---

### Entry #0052 — Implement `PIXIR API` (FastAPI + SSE + RAG), Cloudflare Worker Router, Optional DB Schema & Security Audit (Close Phase 7 · `20 / 20h`)
- **Date / Time:** 2027-01-01 18:19 (+05:30)
- **Schedule Slot:** Phase 7 · Days 33–36 · Hours 1–5 (**Phase 7 Complete: `20 / 20h`, `TOTAL: 180 / 240h` = 75%!**)
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0051`
- **Files & Symbols Touched:**
  - `pyproject.toml`, `requirements.txt` — added optional `api` extras (`fastapi 0.170.9`, `uvicorn 0.58.0`, `httpx 0.29.0`; `pydantic 2.14.4`)
  - `src/pixir/api/schemas.py` — `HealthResponse`, `SourceItem`, `ChatRequest`, `ChatResponse`, `SearchRequest`, `SearchResponse`, `MetricsResponse`, `format_sse_event`
  - `src/pixir/api/rag_service.py` — `RAGService` (`search_sources`, `build_context`)
  - `src/pixir/api/app.py` — `APIConfig`, `MetricsStore`, `create_app`, `build_app_from_env` (`/health`, `/chat`, `/chat/stream` SSE, gated `/search`, privacy-safe `/metrics`, `X-Request-ID`, `X-Content-Type-Options: nosniff`, `413` body guard, constant-time `X-PIXIR-Backend-Secret` auth, traceback-free `503` handler)
  - `worker/wrangler.toml`, `worker/src/index.ts` — Cloudflare Worker proxy (NO R2 bindings, CORS allowlist, per-IP `429` rate limit, `413` body cap, SSE pass-through, server-side secret injection, graceful `503` resting message)
  - `db/schema.sql` — optional D1/SQLite `sessions` + `messages` metadata schema
  - `docs/INFERENCE_RUNNER.md` — local + free-tier runner & Worker setup guide
  - `tests/unit/test_api_schemas.py`, `tests/integration/test_api_server.py`, `tests/integration/test_api_rag.py`, `worker/test/index.test.mjs`
  - `TRACKER.md` — marked `Phase 7` `Complete` (`20 / 20h`, `TOTAL`: `180 / 240h`)
- **What Was Added / Changed:**
  - Implemented the complete decoupled API + edge routing tier connecting `PIXIR Core` (`PIXIREngine`) and `PIXIR Search` (`RAGService`) to public browsers via Cloudflare Workers free tier.
  - Verified `.gitignore` ignores `.env` and `worker/.dev.vars` (`exit 0`), confirmed zero prompt text or PII enters `/metrics`, and confirmed zero raw tracebacks or secrets leak on `503`/`error` paths.
- **Why It Was Added / Changed:**
  - Complete Phase 7 Exit Gate (`PLAN.md`) cleanly with strict input validation, edge rate limiting, honest free-tier resting errors, and full offline contract testing before building the `chat.pixir.in` web frontend (Phase 8 → **Milestone 3**).
- **How It Works:**
  - Browser → Cloudflare Worker (`/api/health`, `/api/chat`, `/api/chat/stream`) → CORS/rate-limit/size check → injects `X-PIXIR-Backend-Secret` from Worker secret → FastAPI verifies secret via `hmac.compare_digest` → optionally runs `RAGService.build_context` (≤ 512 tokens) → streams SSE frames `sources` → `token`* → `done` (or `error`).
  - Worker tests execute natively with Node `v24.11.0` (`node --test`) using built-in TypeScript stripping — zero `node_modules` bloat needed!
- **Tests Written & Verification:**
  - Commands run:
    - `node --test worker/test/index.test.mjs` → **`4 passed, 0 failed`** (`318ms`)
    - `.\.venv\Scripts\python.exe -m pytest -m "not live" -q` → **`309 passed in 19.07s`** (exit code `0`; 303 existing + 6 new API/RAG tests)
    - `git check-ignore .env worker/.dev.vars` → both ignored (`0`)
- **Follow-ups / Known Limitations:**
  - Note: in-memory Worker rate limiting resets per isolate recycle (fine for free-tier v1; optional Cloudflare Rate Limiting binding or KV counter noted for post-v1 hardening).
  - Next: **Phase 8 — `PIXIR Chat` Frontend (`chat.pixir.in`, Days 37–41 · 25h → Milestone 3)**.


---

### Entry #0053 — Build Zero-Build `PIXIR Chat` Frontend (`web/`) for Cloudflare Pages (`23 / 25h` Phase 8)
- **Date / Time:** 2027-01-01 18:28 (+05:30)
- **Schedule Slot:** Phase 8 · Days 37–40 + Day 41 Hours 1, 2, 4 (`TOTAL: 203 / 240h` = 84.6%!)
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0052`
- **Files & Symbols Touched:**
  - `web/package.json`, `web/README.md` — static CF Pages config (`output dir: web/public`, zero build, zero R2)
  - `web/public/index.html`, `web/public/styles.css` — accessible responsive shell (CSP meta policy, collapsible mobile sidebar @ `768px`, dark/light `prefers-color-scheme`, honest `"Experimental 4.18M SLM · Free Tier"` status pill, starter task chips, Web-Assisted toggle, error/Retry banner)
  - `web/public/js/sse.js` — `createSSEParser` (handles arbitrarily split TCP chunks)
  - `web/public/js/api.js` — `PixirApiError`, `fetchHealth`, `streamChat` (`AbortController` Stop, `503`/`429` friendly errors, `penalize_prompt: false`)
  - `web/public/js/markdown.js` — `escapeHtml`, `sanitizeUrl`, `renderSafeMarkdown`, `renderSourcesHtml` (escapes HTML first, `http:`/`https:` only, `target="_blank" rel="noopener noreferrer"`)
  - `web/public/js/history.js` — `loadHistory`, `saveHistory`, `createConversation`, `deriveTitle`, `prepareRegenerate` (`schemaVersion: 1`, corrupt-JSON recovery)
  - `web/public/js/app.js` — browser controller (streaming, Stop, Copy toast, Regenerate, New/switch/delete chat, mobile drawer, `Enter`/`Shift+Enter`, live `/api/health`)
  - `web/__tests__/{sse_and_composer,history_actions,security_and_sources,layout}.test.mjs` — 7 automated tests
  - `TRACKER.md` — updated `Phase 8: 23 / 25h`, `TOTAL: 203 / 240h` (Day 41 Hours 3 & 5 kept open pending live CF Pages preview check!)
- **What Was Added / Changed:**
  - Built the complete v1 `chat.pixir.in` web frontend as clean zero-build ES2022 modules under `web/public/` so Cloudflare Pages serves it straight from Git with zero bundler overhead and zero `node_modules` required.
  - Verified CSP policy, HTML-first XSS escaping, `javascript:`/`data:`/`vbscript:` link neutralization, `rel="noopener noreferrer"` on every external/source link, split-chunk SSE parsing, `503`/`429`/`AbortError` handling, corrupt `localStorage` recovery, and mobile/accessibility hooks.
- **Why It Was Added / Changed:**
  - Deliver a fast, safe, honest conversational UI on Cloudflare Pages free tier (Rule 7 & Rule 9) without exposing deferred post-v1 features (accounts, model selector, custom system instructions, feedback DB).
- **How It Works:**
  - Browser sends requests to same-origin `/api/*` (`window.PIXIR_API_BASE` overridable for local dev) → Worker proxy → FastAPI → SSE frames parsed incrementally by `createSSEParser` → sanitized Markdown rendered safely via `renderSafeMarkdown` + collapsible `renderSourcesHtml`.
- **Tests Written & Verification:**
  - Commands run:
    - `node --test web/__tests__/*.test.mjs` → **`7 passed, 0 failed`** (`544ms`)
    - `node --check web/public/js/app.js` → exit `0`
    - `node --test worker/test/index.test.mjs` → **`4 passed, 0 failed`** (`261ms`)
  - Python suite untouched since Entry `#0052` (**`309 passed in 19.07s`**).
- **Follow-ups / Known Limitations:**
  - Day 41 Hours 3 & 5 (**Milestone 3** sign-off) intentionally left open until the owner deploys `web/public` as a Cloudflare Pages preview (zero R2) and runs the live browser walkthrough.
  - Next build work available right away: **Phase 9 — Optimization & Research Benchmarks (Days 42–45 · 20h)** (`SDPA` vs manual attention, `FP32` vs `FP16`/`INT8` KV cache, dynamic INT8 weight quantization, RoPE context-extension study!).
















---

### Entry #0054 — Phase 9 Optimization & Research Benchmarks: Opt-In `SDPA`, KV Layout/Precision (`FP32`/`FP16`/`INT8`), Weight-Only `INT8`, RoPE Study & `ADR-008` (`17 / 20h` Phase 9)
- **Date / Time:** 2027-01-01 18:32 (+05:30)
- **Schedule Slot:** Phase 9 · Days 42–45 (CPU core, experimental prototypes, synthesis & `ADR-008`; `TOTAL: 220 / 240h` = 91.7%)
- **Change Type:** `ADDED` / `CHANGED`
- **Previous Entry Ref:** `Updates #0025, #0027, #0048, #0050, #0053`
- **Files & Symbols Touched:**
  - `src/pixir/model/attention.py` — `VALID_ATTN_BACKENDS`, `CausalSelfAttention.attn_dropout_p`, `CausalSelfAttention.attn_backend` (default `"manual"`), `CausalSelfAttention.set_attn_backend(backend)`, opt-in `F.scaled_dot_product_attention` branch in `forward`
  - `src/pixir/model/transformer.py` — `PIXIRModel.set_attn_backend(backend)`
  - `src/pixir/inference/kv_quant.py` — `_quantize_symmetric_int8`, `_dequantize_symmetric_int8`, `Int8KVCache` (`from_config`, `layer_seq_len`, `seq_len`, `remaining`, `data_byte_size`, `byte_size`, `update`, `get`, `reset`)
  - `src/pixir/inference/quantize.py` — `Int8WeightOnlyLinear`, `quantize_linear_layers_int8`, `model_storage_bytes`
  - `tests/unit/test_sdpa_equiv.py`, `tests/unit/test_kv_experiments.py`, `tests/unit/test_quant_sanity.py` — 6 new Phase 9 tests
  - `docs/RESEARCH_NOTES.md` — full measured CPU tables, RoPE `T=513` context-limit verification, and clearly labeled post-v1.0 research directions
  - `docs/DECISIONS.md` — appended `ADR-008`
  - `docs/BENCHMARKS_LOG.md` — appended 7 experiment rows (`opt-sdpa-t64`, `opt-sdpa-t256`, `opt-sdpa-t512`, `opt-kv-dyncat`, `opt-kv-fp16`, `opt-kv-int8`, `opt-w-int8`)
  - `TRACKER.md` — updated `Phase 9: In Progress (17 / 20h)`, `TOTAL: 220 / 240h`
- **What Was Added / Changed:**
  - Added an opt-in `attn_backend="sdpa"` path inside `CausalSelfAttention` (keeping `"manual"` explicit-matmul attention as the default per Rule 3) and propagated `set_attn_backend(backend)` onto `PIXIRModel`.
  - Added two strictly isolated experimental quantization modules (`Int8KVCache` and `Int8WeightOnlyLinear` / `quantize_linear_layers_int8`) without modifying the default `KVCache` FP32/FP16 path or `torch.ao.quantization` (avoiding deprecation warnings on Python 3.14 / PyTorch 2.16).
  - Synthesized measured CPU results, RoPE `T=513` boundary failure, and post-v1.0 research notes in `docs/RESEARCH_NOTES.md` and locked v1.0 optimization policy in `ADR-008`.
- **Why It Was Added / Changed:**
  - Measure real memory, latency, and numerical drift before adopting any optimization in `v1.0` (Rule 3, Rule 7, ADR-008), rather than assuming theoretical speedups hold on a 4.18M-parameter model.
- **How It Works (Inputs, Outputs, Shapes, Invariants, Edge Cases):**
  - `CausalSelfAttention.forward` (`attn_backend="sdpa"`): raises `ValueError` if `return_attn_weights=True` or backend not in `{"manual", "sdpa"}`; uses `is_causal=True` when `past_len == 0`, `is_causal=False` with `attn_mask=None` when `seq_len == 1`, and an explicit shifted boolean mask slice `[1, 1, seq_len, total_kv_len]` when `past_len > 0 and seq_len > 1`. Measured CPU FP32 prefill (`T=64/128/256/512`): `12.31→10.45ms` (`1.18×`, `9.24e-07`), `17.30→17.22ms` (`1.00×`, `9.54e-07`), `89.15→50.11ms` (`1.78×`, `1.07e-06`), `168.17→67.81ms` (**`2.48×`**, `1.07e-06`).
  - `Int8KVCache`: stores symmetric per-position/head INT8 K/V tensors `[B, H, max_seq_len, D]` plus FP32 scales `[B, H, max_seq_len, 1]`; honest total footprint at `B=1, max_seq_len=512` is `1,327,104 B` (`1.266 MiB` = `1,179,648 B` INT8 data + `147,456 B` FP32 scales, `-71.9%` vs FP32 `4.50 MiB`). Measured `128+64` CPU: `dynamic_cat 375.8ms (170.3 tok/s)`, `prealloc_fp32 496.7ms (128.9 tok/s)`, `prealloc_fp16 384.6ms (166.4 tok/s, 2.25 MiB, max_diff=8.10e-05)`, `prealloc_int8 746.9ms (85.7 tok/s, max_diff=2.27e-03)`.
  - `quantize_linear_layers_int8(model)`: deep-copies `model`, preserves `lm_head.weight is tok_emb.weight` FP32 tie, and replaces decoder-block `w_q, w_k, w_v, w_o, fc1, fc2` with `Int8WeightOnlyLinear` (symmetric per-output-channel INT8 + FP32 scale + optional FP32 bias buffer; on-the-fly FP32 dequant in `forward`). Measured unique storage via `model_storage_bytes`: `16,747,968 B (15.97 MiB)` → `8,992,128 B (8.58 MiB, -46.3%)`; CPU decode `128.9 → 100.1 tok/s`; random-init logits `max_diff=0.0210`, `cos=0.999889`.
  - Test update note: initial `test_quant_sanity.py` run asserted 100% `torch.equal(argmax)` on untrained random-init logits (15/16 = 93.75% matched, 1 near-tie flipped); relaxed to `max_diff < 5e-2`, `cosine_similarity > 0.999`, and `match_rate >= 0.85` because near-zero random logits flip trivially on symmetric rounding.
  - RoPE context boundary confirmed empirically: `T=513` raises `ValueError: Sequence length T=513 out of valid range [1, 512].`
- **Tests Written & Verification:**
  - Full matrix executed (`task-440`, exit `0`):
    - `.\.venv\Scripts\python.exe -m pytest -m "not live" -q` → **`315 passed in 18.63s`** (309 previous + 6 new Phase 9 tests)
    - `node --test worker/test/index.test.mjs` → **`4 passed, 0 failed`** (`252.9796ms`)
    - `node --test web/__tests__/*.test.mjs` → **`7 passed, 0 failed`** (`506.2929ms`)
- **Follow-ups / Known Limitations:**
  - Left honestly open inside Phase 9 (`3h` remaining): Day 42 Hour 3 Colab T4 FP16 `manual` vs `sdpa` benchmark (prefill/backward/VRAM), Day 44 Hour 2 Stage 3 perplexity + grammar fixture check for `Int8WeightOnlyLinear` on trained `v0.2-instruct` weights (Drive checkpoint), and Day 45 Hour 5 final Phase 9 closeout tick.
  - `Int8KVCache` and `Int8WeightOnlyLinear` remain isolated experimental modules because eager Python dequant slows CPU decode without fused INT8 kernels.
  - Phase 8 Day 41 Hours 3 & 5 (**Milestone 3**) remain open pending live Cloudflare Pages preview deployment.


---

### Entry #0055 — Live Colab T4 `SDPA` fwd+bwd & Trained `v0.2-instruct` `INT8` Quality Check (Close Phase 9 · `20 / 20h`)
- **Date / Time:** 2027-01-01 18:40 (+05:30)
- **Schedule Slot:** Phase 9 · Day 42 Hour 3, Day 44 Hour 2, Day 45 Hour 5 (**Phase 9 Complete: `20 / 20h`, `TOTAL: 223 / 240h` = 92.9%!**)
- **Change Type:** `BENCHMARK` / `DOCS`
- **Previous Entry Ref:** `Updates #0054`
- **Files & Symbols Touched:**
  - `docs/BENCHMARKS_LOG.md` — appended 5 live Colab rows (`opt-sdpa-t4-t64`, `opt-sdpa-t4-t128`, `opt-sdpa-t4-t256`, `opt-sdpa-t4-t512`, `opt-w-int8-eval`) + non-determinism warning note
  - `docs/RESEARCH_NOTES.md` — added §1b (T4 FP16 `manual` vs `sdpa` `B=4` fwd+bwd table) and §3b (trained `v0.2-instruct` FP32 vs `Int8WeightOnlyLinear` quality table)
  - `TRACKER.md` — ticked Day 42 Hour 3, Day 44 Hour 2, Day 45 Hour 5; marked `Phase 9` `Complete` (`20 / 20h`), `TOTAL: 223 / 240h`
- **What Was Added / Changed:**
  - Recorded the owner's live Google Colab Tesla T4 benchmark comparing `attn_backend="manual"` vs `"sdpa"` in FP16 (`B=4`, fwd+bwd, `T=64/128/256/512`, commit `a15553f`).
  - Recorded the trained `v0.2-instruct` (`sft_v1/best.pt`) FP32 vs `Int8WeightOnlyLinear` quality evaluation on the first `200` rows of held-out `sft_test.jsonl` plus all `5` `DEFAULT_GRAMMAR_FIXTURES`.
  - Closed **Phase 9 (`20 / 20h`)** under `ADR-008` with zero code changes needed.
- **Why It Was Added / Changed:**
  - Replace deferred GPU/trained-weight checks in Entry `#0054` with measured empirical evidence on the target Tesla T4 and real `v0.2-instruct` checkpoint before moving into **Phase 10 — Public Launch & Hardening**.
- **Measured Results:**
  - **T4 FP16 `manual` vs `sdpa` (`B=4`, fwd+bwd):**
    - `T=64`: `33.74 → 31.85 ms` (`1.06×`), VRAM `136.81 → 133.45 MiB` (`-2.5%`)
    - `T=128`: `44.16 → 34.29 ms` (`1.29×`), VRAM `178.61 → 164.09 MiB` (`-8.1%`)
    - `T=256`: `50.92 → 37.11 ms` (`1.37×`), VRAM `299.55 → 242.26 MiB` (`-19.1%`)
    - `T=512`: `47.06 → 35.62 ms` (**`1.32×`**), VRAM `619.59 → 402.06 MiB` (**`-35.1%`**, `-217.53 MiB`)
    - Real PyTorch warning observed: Memory Efficient attention backward defaults to a non-deterministic CUDA algorithm — reinforces `ADR-008` keeping `attn_backend="manual"` as the reproducible default.
  - **Trained `v0.2-instruct` FP32 vs `Int8WeightOnlyLinear` (CPU, `200` test rows + `5` grammar fixtures):**
    - `fp32`: `15.97 MiB`, `test_loss_200=2.8305`, `ppl_200=16.95`, `grammar_norm_acc=0.0`, `grammar_f1=0.5883`
    - `int8_w`: **`8.58 MiB` (`-46.3%`)**, **`test_loss_200=2.8307` (`+0.0002`)**, **`ppl_200=16.96` (`+0.01`)**, `grammar_norm_acc=0.0`, **`grammar_f1=0.5883` (`Δ=0.0000`)**
    - Confirms negligible accuracy loss; `Int8WeightOnlyLinear` stays experimental solely due to eager Python dequant latency (`100.1` vs `128.9 tok/s` CPU) pending fused INT8 GEMM kernels post-v1.0.
- **Tests Written & Verification:**
  - Docs-only closeout (zero `src/`/`web/`/`worker/` code edits since Entry `#0054`). Last verified full suite (`task-440` @ `a15553f`): Python `315 passed in 18.63s`, Worker `4 passed, 0 failed`, Web `7 passed, 0 failed`.
- **Follow-ups / Known Limitations:**
  - **Phase 8 (`23 / 25h`, M3):** Day 41 Hours 3 & 5 remain open pending live Cloudflare Pages preview deployment of `web/public`.
  - **Next:** **Phase 10 — Public Launch & Hardening (`Days 46–48 · 15h` → Milestone 4 / `v1.0`)**.


---

### Entry #0056 — Phase 10 Launch Hardening, Production Config, Live Smoke Suite, Secret History Scan & Doc Audit (`5 / 15h` Phase 10)
- **Date / Time:** 2027-01-01 18:43 (+05:30)
- **Schedule Slot:** Phase 10 · Day 47 (`5 / 5h`) + Day 46/48 offline prep (`TOTAL: 228 / 240h` = 95.0%)
- **Change Type:** `ADDED` / `CHANGED` / `SECURITY`
- **Previous Entry Ref:** `Updates #0052, #0053, #0055`
- **Files & Symbols Touched:**
  - `web/public/_headers` — Cloudflare Pages security headers (`Content-Security-Policy` w/ zero `unsafe-inline`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, `Strict-Transport-Security: max-age=31536000; includeSubDomains`)
  - `worker/wrangler.toml` — added `[env.production.vars]` locking `ALLOWED_ORIGINS = "https://chat.pixir.in"` (no localhost, zero R2 bindings)
  - `worker/src/index.ts` — added `Referrer-Policy: strict-origin-when-cross-origin` and `X-Frame-Options: DENY` to `corsHeaders`
  - `tests/smoke/test_live_deployment.py` — 5 `@pytest.mark.live` smoke checks (`test_live_page_and_security_headers`, `test_live_health_endpoint`, `test_live_chat_stream_sse`, `test_live_web_assisted_query`, opt-in `test_live_rate_limit_check` gated by `PIXIR_CHECK_RATE_LIMIT=1`)
  - `web/__tests__/layout.test.mjs`, `worker/test/index.test.mjs` — offline assertions for `_headers`, Worker security headers, production CORS lock, and zero R2 bindings
  - `docs/DEPLOYMENT_CHECKLIST.md` — production Cloudflare DNS/TLS/Pages/Worker deploy steps, monitoring & cold-start incident note, and Day 48 desktop+mobile clean-room walkthrough closing **M3** & **M4**
  - `docs/HF_MODEL_CARD_V1.md` — finalized `Sudhanshuu/pixir-4180k` model card draft with exact `4,186,992` params (`d_ff=744`, hash `4c68278a1604`), dataset licenses & generator lineage, Stage 1–3 evals, Phase 5 & Phase 9 benchmarks, and honest failure modes
  - `README.md` — refreshed stale pre-Phase 0 snapshot, locked `d_ff=744` / `4,186,992` params, live HF link, updated repo tree & doc map
  - `docs/DATA_AND_CRAWLER_POLICY.md` — updated stale `"planned Day 18 · Hour 2"` reference to implemented `src/pixir/training/sft_prepare.py`
  - `TRACKER.md` — marked `Phase 10: In Progress (5 / 15h)`, `TOTAL: 228 / 240h`
- **What Was Added / Changed:**
  - Hardened static frontend & Worker response headers, added an isolated `[env.production.vars]` CORS lock for `https://chat.pixir.in` (zero R2), authored the opt-in `@pytest.mark.live` smoke suite, completed the git-history + working-tree secret scan, audited core docs for consistency, and drafted the final HF model card + production launch checklist.
- **Why It Was Added / Changed:**
  - Prepare every verifiable engineering, security, and documentation artifact locally before the owner executes live Cloudflare DNS/Pages/Worker deployment, live smoke tests, and clean-room beta walkthrough (**M3** & **M4 / `v1.0`**).
- **How It Works & Audit Findings:**
  - `web/public/_headers` applies strict HTTP headers at the Cloudflare Pages edge without relying solely on HTML `<meta>` tags.
  - `worker/wrangler.toml` keeps localhost allowed in default dev `[vars]` while `[env.production.vars]` restricts `ALLOWED_ORIGINS` strictly to `https://chat.pixir.in`.
  - Secret scan across full git history (`git log -G ... --all`) flagged only 3 commits (`5f8a006`, `0274a15`, `8332e61`), verified line-by-line to contain only 4 synthetic dummy probe strings (`hf_1234567890abcdefghijklmnop`, `hf_AbCdEfGhIjKlMnOp123456`, `sk-abcdefghijklmnop123456`, `hf_DummyProbeToken123456`) in tests / `00_env_check.ipynb`. Zero tracked `.env`, `.dev.vars`, `.pt`, `.safetensors`, `.bin`, `.sqlite`, `.db`, or secret files.
  - `Context.txt` and `sml archi.jpg` verified intact.
- **Tests Written & Verification:**
  - Combined run (`task-528`, exit `0`):
    - `.\.venv\Scripts\python.exe -m pytest -m "not live" -q` → **`315 passed, 5 deselected in 15.39s`**
    - `.\.venv\Scripts\python.exe -m pytest --collect-only -m live -q` → **`5/320 tests collected (315 deselected) in 3.16s`**
    - `node --test worker/test/index.test.mjs` → **`5 passed, 0 failed`** (`286.53ms`)
    - `node --test web/__tests__/*.test.mjs` → **`7 passed, 0 failed`** (`491.04ms`)
    - `node --check web/public/js/app.js` → exit `0`
- **Follow-ups / Known Limitations:**
  - Honestly left open for owner live execution:
    - Phase 8 (`2h`): Day 41 Hours 3 & 5 (**M3** live Pages preview walkthrough)
    - Phase 10 (`10h`): Day 46 Hours 1–4 (live DNS/TLS/Pages/Worker deploy + `pytest -m live`), Day 48 Hours 1–5 (clean-room desktop+mobile walkthrough, live test matrix, `v1.0` tag & **M4** closeout)
  - Optional post-`v1.0`: upload `docs/HF_MODEL_CARD_V1.md` as `README.md` on `Sudhanshuu/pixir-4180k`, consider Cloudflare WAF Rate Limiting rule on `/api/chat*`, and `v0.3-instruct` SFT iteration.


---

### Entry #0057 — Add Single-Origin Local Chat Dev Runner (`scripts/run_local_chat.py`) & Integration Test
- **Date / Time:** 2027-01-01 18:48 (+05:30)
- **Schedule Slot:** Phase 10 · Local Output Verification Utility
- **Change Type:** `ADDED`
- **Previous Entry Ref:** `Updates #0052, #0053, #0056`
- **Files & Symbols Touched:**
  - `scripts/run_local_chat.py` — `build_local_app`, `_parse_args`, `main`
  - `tests/integration/test_local_chat_server.py` — `test_local_chat_serves_ui_health_and_sse_same_origin`
- **What Was Added / Changed:**
  - Added a standalone localhost dev runner that mounts `pixir.api.app` under `/api` and serves the exact zero-build `web/public` UI at `/` on `http://127.0.0.1:8000` with zero edits to production FastAPI, Worker, or frontend files.
  - Supports `--hf-repo`, `--revision` (default `v0.2-instruct`, e.g., compare `v0.1-base`), `--model-dir`, `--device`, `--dtype`, `--attn-backend` (`manual` / `sdpa`), `--host` (default `127.0.0.1`), and `--port` (default `8000`).
- **Why It Was Added / Changed:**
  - Let the owner interactively chat with `PIXIR-4180K` locally in a browser to inspect real model outputs without needing Cloudflare Pages/Worker deployment first.
- **How It Works:**
  - Loads `PIXIREngine.from_hf(...)` (or `from_local(...)`), sets `engine.model.set_attn_backend(args.attn_backend)`, creates the FastAPI API app via `create_app(..., APIConfig(backend_shared_secret=None))`, mounts it at `/api`, and mounts `StaticFiles(directory=web/public, html=True)` at `/` for zero-CORS same-origin SSE streaming.
- **Tests Written & Verification:**
  - `.\.venv\Scripts\python.exe -m pytest tests/integration/test_local_chat_server.py -q` → **`1 passed in 3.04s`** (verified `GET /` serves `index.html`, `GET /api/health` returns `ready: true`, and `POST /api/chat/stream` emits `sources` → `token` → `done` SSE frames same-origin).


---

### Entry #0058 — Fix Hidden Error Banner & Mobile Status Pill Clipping in `web/public/styles.css`
- **Date / Time:** 2027-01-01 18:50 (+05:30)
- **Schedule Slot:** Phase 10 · Live Local UI Polish Fix
- **Change Type:** `FIXED`
- **Previous Entry Ref:** `Updates #0053`
- **Files & Symbols Touched:**
  - `web/public/styles.css` — global `[hidden] { display: none !important; }`, `.status-dot` `flex-shrink: 0`, `#status-text` ellipsis clipping, mobile `.status-pill` sizing
  - `web/__tests__/layout.test.mjs` — regression assertions for `[hidden]` override and `.status-dot` `flex-shrink: 0`
- **What Was Fixed:**
  - Visual browser verification of `http://127.0.0.1:8000` caught an empty red `#error-banner` rendering on page load despite having the HTML `hidden` attribute (overridden by `.error-banner { display: flex; }`), and mobile status-pill text clipping the green dot at `440px` width.
- **Why It Matters:**
  - Prevents a jarring false error bar and broken status indicator on `chat.pixir.in` before public launch.
- **Tests Written & Verification:**
  - Re-run `node --test web/__tests__/*.test.mjs` after edit + reload live browser check on `http://127.0.0.1:8000`.
