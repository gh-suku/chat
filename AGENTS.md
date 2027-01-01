# AGENTS.md — Instructions for AI Assistants Working on PIXIR

This repository follows strict engineering rules. Read [RULES.md](RULES.md), [PLAN.md](PLAN.md), and [ARCHITECTURE.md](ARCHITECTURE.md) before modifying code or docs.

## Non-Negotiable Checklist on EVERY Task

1. **Append Documentation (Rule 1):**
   Whenever you add, modify, fix, refactor, or remove any file, function, class, config, endpoint, schema, or UI component, **APPEND** a new sequential entry to [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) covering:
   - Entry ID, timestamp, phase/day/hour, change type
   - Files and symbols touched
   - **What** changed
   - **Why** it changed
   - **How** it works (inputs, outputs, shapes, invariants, edge cases)
   - Tests written and exact pass/fail results
   - Earlier Entry ID if modifying existing documented behavior
   **Never delete or rewrite old log entries.**

2. **Write & Run Required Tests (Rule 2):**
   Every code change MUST ship with targeted unit/integration/regression tests (see [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md)). Run them and report exact results before finishing. Never delete/weaken existing tests to hide failures.

3. **Respect Project Constraints:**
   - Build `PIXIR-4180K` from scratch in PyTorch (no pretrained LLM weights as foundation).
   - Keep `PIXIR Search` decoupled from the 4.18M model and respect `robots.txt` / crawl limits.
   - Keep pretraining and instruction datasets strictly separate.
   - Free-tier first; no Cloudflare R2 initially.
   - Never commit secrets, tokens, checkpoints, or private user data.
   - Record baselines before claiming any speedup; log numbers in [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md).

4. **Update Tracker:**
   When completing a planned task, tick its checkbox and add a brief status note in [TRACKER.md](TRACKER.md).
   If a test fails or a prerequisite is blocked, report it clearly instead of bypassing it.

5. **Preserve Reference Files:**
   Do not overwrite or delete [Context.txt](Context.txt) or [sml archi.jpg](sml%20archi.jpg).
