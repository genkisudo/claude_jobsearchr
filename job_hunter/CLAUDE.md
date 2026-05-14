# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All commands run from the `job_hunter/` directory:

```bash
# Install dependencies (Python 3.9+, uses a venv at repo root)
source ../.venv/bin/activate
pip install -r requirements.txt

# One-time research session to generate role_map.json (run monthly)
python bootstrap.py

# Daily pipeline (search → score → Telegram)
python main.py

# Dry run (search + score, print results, no Telegram, no state saved)
python main.py --dry-run

# Run all unit tests
python tests.py

# Run a single test class or method
python tests.py TestDedup
python tests.py TestDedup.test_make_dedup_key
```

## Architecture

The pipeline has two phases:

**Bootstrap (one-time, monthly):** `bootstrap.py` makes two Claude API calls with `web_search` enabled to build `role_map.json` — a JSON file with title variants, job boards, target companies, salary benchmarks, and search tips. This file drives the daily pipeline.

**Daily pipeline (`main.py` orchestrates):**
1. `searcher.py` — generates 8–12 NL queries from `role_map.json` (rotated daily via day-of-year), runs each as a Claude API call with `web_search`, returns a flat list of job dicts.
2. `dedup.py` — filters out jobs already in `seen_jobs.json` (keyed by `company::title`, TTL 90 days). Uses atomic write-then-rename to avoid corruption.
3. `scorer.py` — batches new jobs (20/call) to Claude (no web search) for 0–100 scoring against the candidate hypothesis defined in `config.py`.
4. `notifier.py` — sends per-job HTML cards and a digest summary to Telegram via Bot API. All user-supplied text **must** go through `_safe()` (wraps `html.escape()`) before embedding in messages.

## Key files

| File | Role |
|------|------|
| `config.py` | Single source of truth: API keys (from `.env`), `HYPOTHESIS` dict, model name, score threshold, file paths |
| `seen_jobs.json` | Runtime state — persisted dedup index (git-ignored) |
| `role_map.json` | Output of bootstrap — drives daily search (git-ignored) |
| `.env` | Secrets — copy from `.env.example` (git-ignored) |

## Coding conventions

- Google-style docstrings with Args/Returns/Raises sections on every function.
- Inline `# Python concept:` comments explaining non-obvious Python idioms (this is a learning project).
- `config.py` is imported by all modules; secrets and constants live only there.
- JSON parsing always uses the two-attempt pattern: direct parse → bracket-search fallback, to handle model output that ignores the "no markdown fences" instruction.
- Web search tool type is versioned (`WEB_SEARCH_TOOL_TYPE` / `WEB_SEARCH_TOOL_TYPE_FALLBACK`) because Anthropic versions this string. Always try primary first and catch `BadRequestError` to retry with fallback.
- Tests in `tests.py` use `unittest` with no real API calls — fake response objects simulate `anthropic.types.Message`.
