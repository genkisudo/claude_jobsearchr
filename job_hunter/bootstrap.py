"""Bootstrap — one-time session to build role_map.json.

Run this manually once a month to refresh job-market intelligence:
    python bootstrap.py

Makes a single Claude Opus call (no web search — uses training knowledge)
to generate title variants, job boards, target companies, salary benchmarks,
and search tips in one shot. Much cheaper than the previous web-search approach.

Python concepts in this module:
- Making API calls via the Anthropic SDK
- Retry loop with escalating back-off for rate limits
- Safe JSON extraction from LLM output (two-attempt pattern)
- Saving structured data to disk with json.dump
"""

import json
import re
import sys
import time
from datetime import date

import anthropic

import config
from config import BOOTSTRAP_MODEL, ROLE_MAP_FILE

# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

_SYSTEM = (
    "You are a job market expert specializing in Technical Support, Customer Success, "
    "and Customer Experience roles across crypto/Web3, AI, fintech, and iGaming. "
    "The candidate is based in Spain and needs remote EU-friendly English-language roles."
)

_USER = (
    "Return a single JSON object with exactly these five keys:\n\n"
    '"title_variants": list of 20-25 real job title variations used on job boards\n'
    "  (include L1/L2/L3 support, analyst, specialist, support engineer, CSM,\n"
    "  technical account manager, player support, community support, etc.)\n\n"
    '"job_boards": list of 15 objects, each with "name", "url", "notes" —\n'
    "  cover general boards (LinkedIn, Indeed), ATS platforms (Greenhouse, Lever, Ashby),\n"
    "  and niche boards for crypto (CryptoJobsList, Web3.career) and iGaming\n\n"
    '"target_companies": list of 20 objects, each with "name", "industry", "careers_url" —\n'
    "  crypto exchanges, AI startups, fintech and iGaming companies known to hire\n"
    "  remote EU support staff\n\n"
    '"salary_benchmarks": object with keys "crypto", "AI", "fintech", "iGaming",\n'
    '  each a string like "$40k–$70k USD/year remote EU"\n\n'
    '"search_tips": list of 5 practical tips for finding remote EU support roles\n'
    "  in these four industries\n\n"
    "No markdown fences. JSON only."
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_text(response: anthropic.types.Message) -> str:
    """Pull plain text blocks out of an API response.

    Args:
        response: A completed ``Message`` object from the Anthropic SDK.

    Returns:
        All text blocks concatenated, stripped of leading/trailing whitespace.

    Python concept: ``hasattr(b, "text")`` guards against block types that
    have no ``.text`` attribute. Checking ``.type == "text"`` ensures we
    only grab Claude's own generated output, not tool metadata.
    """
    parts = [
        b.text
        for b in response.content
        if hasattr(b, "text") and b.type == "text"
    ]
    return "\n".join(parts).strip()


def _parse_json(raw: str) -> dict | list:
    """Robustly extract JSON from a string that may contain markdown fences.

    Args:
        raw: Raw text from the model, possibly wrapped in ```json ... ``` fences.

    Returns:
        Parsed Python object (dict or list).

    Raises:
        ValueError: If no valid JSON could be extracted.

    Python concept: ``re.sub`` with ``^`` and ``$`` anchors only works when
    ``re.MULTILINE`` is set. We strip fences first, then fall back to bracket
    hunting — a defensive pattern for when the model ignores "no fences".
    """
    # Strip optional ```json or ``` fences.
    cleaned = re.sub(r"^```(?:json)?\n?", "", raw, flags=re.MULTILINE)
    cleaned = re.sub(r"\n?```$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    # Attempt 1: direct parse.
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 2: find the outermost { ... } or [ ... ] and parse that slice.
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = cleaned.find(start_char)
        end = cleaned.rfind(end_char)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass

    raise ValueError(f"Could not extract JSON from response:\n{raw[:500]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_bootstrap() -> None:
    """Make one Opus call and save the result as role_map.json.

    Python concept: Separating "do the work" (this function) from the
    ``if __name__ == "__main__"`` entry point is best practice — it lets
    other modules import and call ``run_bootstrap()`` without side effects.
    """
    print(f"[bootstrap] Calling {BOOTSTRAP_MODEL} (no web search)…")
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    # Retry up to 3 times on rate limit with escalating back-off.
    # Python concept: ``range(1, 4)`` gives 1, 2, 3 — used as a multiplier
    # so each retry waits longer: 60s, 120s, 180s.
    response = None
    for attempt in range(1, 4):
        try:
            response = client.messages.create(
                model=BOOTSTRAP_MODEL,
                max_tokens=4096,
                system=_SYSTEM,
                messages=[{"role": "user", "content": _USER}],
                # No tools — Opus answers from training knowledge, not web search.
            )
            break  # success — exit the retry loop immediately
        except anthropic.RateLimitError:
            wait = 60 * attempt
            print(f"[bootstrap] Rate limited (attempt {attempt}/3). Waiting {wait}s…")
            time.sleep(wait)

    if response is None:
        sys.exit("[bootstrap] ERROR: All retry attempts exhausted. Aborting.")

    if response.stop_reason == "max_tokens":
        # Save raw output so the user can inspect the truncated response.
        with open("bootstrap_raw.txt", "w") as f:
            f.write(_extract_text(response))
        print("[bootstrap] WARNING: Hit max_tokens. Raw output saved to bootstrap_raw.txt")

    raw = _extract_text(response)
    role_map = _parse_json(raw)

    if not isinstance(role_map, dict):
        sys.exit(f"[bootstrap] ERROR: Expected a JSON object, got {type(role_map)}. Aborting.")

    # Stamp the file so main.py can warn if it's gone stale.
    role_map["last_updated"] = date.today().isoformat()

    with open(ROLE_MAP_FILE, "w") as f:
        json.dump(role_map, f, indent=2)

    n_titles = len(role_map.get("title_variants", []))
    n_boards = len(role_map.get("job_boards", []))
    n_companies = len(role_map.get("target_companies", []))
    print(
        f"[bootstrap] Done. {n_titles} title variants, "
        f"{n_boards} boards, {n_companies} companies."
    )
    print(f"[bootstrap] Saved to {ROLE_MAP_FILE}")


if __name__ == "__main__":
    # Python concept: The ``if __name__ == "__main__"`` guard ensures this block
    # only runs when you execute the file directly (``python bootstrap.py``),
    # not when another module imports it. This is the standard Python entry point.
    run_bootstrap()
