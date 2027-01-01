# Contributing to PIXIR

All changes — solo or collaborative — follow [RULES.md](RULES.md).

## Branch & Commit Workflow

- Keep `main` always green (all tests passing).
- Create short-lived branches per task/day: `phase-02/day-07-rope`, `phase-06/day-28-crawler`, `docs/update-arch`.
- Use conventional, descriptive commit prefixes:
  - `feat(model): implement RoPE cos/sin cache and rotation helper`
  - `test(model): add RoPE norm preservation and shape tests`
  - `docs(log): append entry #0014 for RoPE implementation`
  - `fix(cache): handle single-token prefill offset bug`
  - `perf(attn): benchmark SDPA vs manual attention`
  - `chore(repo): update .gitignore for checkpoints`

## Definition of Done (Every Change / PR)

Copy this checklist into every pull request or end-of-day commit review:

- [ ] Code matches [PLAN.md](PLAN.md) and [ARCHITECTURE.md](ARCHITECTURE.md) (no out-of-scope drift).
- [ ] No pretrained LLM weights, secrets, tokens, raw datasets, or Cloudflare R2 dependencies introduced.
- [ ] Required unit / integration / regression tests written in `tests/` (or `worker/` / `web/`).
- [ ] All relevant test suites executed locally and passing.
- [ ] New sequential entry **appended** (never overwriting prior history) to [docs/DOCUMENTATION_LOG.md](docs/DOCUMENTATION_LOG.md) detailing **what**, **why**, **how it works**, and **test results**.
- [ ] If benchmarks or model metrics were run, results **appended** to [docs/BENCHMARKS_LOG.md](docs/BENCHMARKS_LOG.md).
- [ ] [TRACKER.md](TRACKER.md) checkboxes and daily notes updated.
- [ ] If a major architectural decision changed, a new ADR was appended to [docs/DECISIONS.md](docs/DECISIONS.md).
