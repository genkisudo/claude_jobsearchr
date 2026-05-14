"""Configuration and constants for Job Hunter.

This module is the single source of truth for:
- API keys (loaded from .env at import time)
- The candidate hypothesis (who we are and what we want)
- Tuning constants (score thresholds, file paths, etc.)

Python concept: Module-level side effects
  Loading the .env and reading os.environ happens the moment Python imports
  this module, not when you call a function. That's why the `exit()` calls
  below act as "fail-fast" startup guards.
"""

import os

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_dotenv() -> None:
    """Parse a .env file and populate os.environ with missing keys.

    We implement this ourselves (instead of using the popular `python-dotenv`
    package) to keep dependencies minimal — one less thing to install.

    Python concepts demonstrated:
    - ``os.path.dirname(__file__)`` resolves the directory of *this* file,
      so the .env lookup works no matter where you run the script from.
    - ``os.environ.setdefault`` only sets a key if it's not already set,
      which lets shell environment variables override the .env file.
    - ``line.split("=", 1)`` — the ``1`` limits the split to one occurrence,
      so values like ``FOO=a=b`` are handled correctly.
    """
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    try:
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                # Skip blank lines and comments
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip())
    except FileNotFoundError:
        # .env is optional if keys are already in the environment (e.g., systemd
        # EnvironmentFile or shell exports).
        pass


# Run at import time so every module that does `from config import X` gets keys.
_load_dotenv()

# ---------------------------------------------------------------------------
# Required secrets — exit immediately with a clear message if any are missing.
# Python concept: `or` short-circuits: if the left side is falsy (None / ""),
# it evaluates and returns the right side. `exit()` raises SystemExit.
# ---------------------------------------------------------------------------

ANTHROPIC_API_KEY: str = os.environ.get("ANTHROPIC_API_KEY") or exit(
    "ERROR: Missing ANTHROPIC_API_KEY in environment or .env file"
)
TELEGRAM_BOT_TOKEN: str = os.environ.get("TELEGRAM_BOT_TOKEN") or exit(
    "ERROR: Missing TELEGRAM_BOT_TOKEN in environment or .env file"
)
TELEGRAM_CHAT_ID: str = os.environ.get("TELEGRAM_CHAT_ID") or exit(
    "ERROR: Missing TELEGRAM_CHAT_ID in environment or .env file"
)

# ---------------------------------------------------------------------------
# Candidate hypothesis — describes the ideal job for this person.
# This dict is passed to Claude as context in prompts.
# Python concept: dict literals with type annotation hints (dict[str, ...])
# ---------------------------------------------------------------------------

HYPOTHESIS: dict = {
    "roles": [
        "Technical Support Agent",
        "Technical Support L2",
        "Senior Customer Support",
        "Technical Support Analyst",
        "Customer Support Specialist",
        "Technical Account Manager",
        "Customer Experience Manager",
        "Operations Specialist",
        "Operations Analyst",
    ],
    "industries": ["crypto", "AI", "fintech", "iGaming"],
    "location": "Remote, Spain/EU, Worldwide",
    "salary_min_usd": 40_000,  # underscore separators make big numbers readable
    "language": "English",
    "dealbreakers": ["US-only", "US timezone only", "Non-English", "Spanish language is a must"],
}

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------

# Model for web_search calls (search quality matters here).
MODEL: str = "claude-sonnet-4-6"

# Opus for bootstrap — deep training knowledge replaces web search.
BOOTSTRAP_MODEL: str = "claude-opus-4-6"

# Haiku is fast and cheap — sufficient for scoring (pure reasoning, no web search).
SCORING_MODEL: str = "claude-haiku-4-5-20251001"

# The web_search tool type string — Anthropic may version-bump this.
WEB_SEARCH_TOOL_TYPE: str = "web_search_20250305"

# Fall-back tool type if the primary is rejected by the API.
WEB_SEARCH_TOOL_TYPE_FALLBACK: str = "web_search_20260209"

# Jobs with a score below this threshold are not sent to Telegram.
MIN_MATCH_SCORE: int = 45

# How many days before a seen job is eligible to be re-surfaced.
SEEN_JOBS_TTL_DAYS: int = 90

# File paths — relative to the working directory (where you run main.py from).
SEEN_JOBS_FILE: str = "seen_jobs.json"
ROLE_MAP_FILE: str = "role_map.json"
