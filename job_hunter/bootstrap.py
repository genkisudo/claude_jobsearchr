"""Bootstrap — one-time deep research session to build role_map.json.

Run this manually once a month to refresh job-market intelligence:
    python bootstrap.py

It makes two Claude API calls with web_search enabled:
  1. Title variants + job boards
  2. Target companies + salary benchmarks + search tips

Results are merged and saved to role_map.json.

Python concepts in this module:
- Making real HTTP-style API calls via the Anthropic SDK
- Handling tool-use responses (the web_search blocks mixed into content)
- Merging dicts with the ``|`` operator (Python 3.9+) or ``{**a, **b}``
- Safe JSON extraction from messy LLM output
- Saving structured data to disk
"""

import json
import re
import sys
import time

import anthropic

import config
from config import MODEL, ROLE_MAP_FILE, WEB_SEARCH_TOOL_TYPE, WEB_SEARCH_TOOL_TYPE_FALLBACK

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_SYSTEM_CONTEXT = (
    "You are a job market researcher. Research Technical Support L2 and Senior "
    "Customer Support androles across crypto/Web3, AI, fintech, and iGaming. "
    "Candidate is in Spain, needs remote EU-friendly English roles."
)

_CALL1_USER = (
    "Search job boards and return JSON with exactly two keys:\n"
    '  "title_variants": list of 15-25 real title variations found on job boards\n'
    '  "job_boards": list of 10-15 objects each with "name", "url", "notes"\n'
    "No markdown fences. JSON only."
)

_CALL2_USER = (
    "Search for companies and salary data. Return JSON with exactly three keys:\n"
    '  "target_companies": list of objects each with "name", "industry", "careers_url"\n'
    '  "salary_benchmarks": object with keys "crypto", "AI", "fintech", "iGaming"\n'
    '  "search_tips": list of useful search tips for this candidate\n'
    "No markdown fences. JSON only."
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_web_search_tool(tool_type: str) -> dict:
    """Build the tool definition dict for the Claude API.

    Args:
        tool_type: The Anthropic tool type string (versioned).

    Returns:
        A dict matching the Claude tools API shape.

    Python concept: Functions that return dicts are common when you need to
    create structured data with slight variations (here: the tool type changes).
    """
    return {"type": tool_type, "name": "web_search", "max_uses": 8}


def _extract_text(response: anthropic.types.Message) -> str:
    """Pull plain text blocks out of a mixed-content API response.

    Web-search responses contain a mix of block types:
    - ``type="text"``         — Claude's generated text (what we want)
    - ``type="tool_use"``     — web_search invocations (metadata, ignore)
    - ``type="tool_result"``  — raw search results (ignore)

    Args:
        response: A completed ``Message`` object from the Anthropic SDK.

    Returns:
        All text blocks concatenated, stripped of leading/trailing whitespace.

    Python concept: ``hasattr(b, "text")`` guards against blocks that don't
    have a ``.text`` attribute at all (tool_use blocks). Checking ``.type``
    as well ensures we only grab Claude's own output.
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
    ``re.MULTILINE`` is set. Here we strip fences then fall back to bracket
    hunting — a useful defensive pattern when the model sometimes ignores
    "no markdown fences" instructions.
    """
    # Strip optional ```json or ``` fences
    cleaned = re.sub(r"^```(?:json)?\n?", "", raw, flags=re.MULTILINE)
    cleaned = re.sub(r"\n?```$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    # Try direct parse first
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fall back: find the outermost { ... } or [ ... ]
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        start = cleaned.find(start_char)
        end = cleaned.rfind(end_char)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass

    raise ValueError(f"Could not extract JSON from response:\n{raw[:500]}")


def _call_claude(client: anthropic.Anthropic, user_prompt: str, tool_type: str) -> anthropic.types.Message:
    """Make a single Claude API call with web_search enabled.

    Args:
        client: Authenticated Anthropic client.
        user_prompt: The user message to send.
        tool_type: The web_search tool type string to attempt first.

    Returns:
        The completed ``Message`` object.

    Python concept: try/except for API errors — we catch the specific
    ``anthropic.BadRequestError`` that indicates the tool type was rejected
    and retry with the fallback version. This is a real-world pattern:
    APIs version their features and old clients need graceful degradation.
    """
    tool = _build_web_search_tool(tool_type)

    def _attempt(t: dict) -> anthropic.types.Message:
        # Inner function so we can share the retry loop for both tool types.
        # Python concept: functions defined inside other functions (closures)
        # can read variables from the enclosing scope (client, user_prompt, etc.)
        for attempt in range(1, 4):  # up to 3 attempts
            try:
                return client.messages.create(
                    model=MODEL,
                    max_tokens=4096,
                    system=_SYSTEM_CONTEXT,
                    messages=[{"role": "user", "content": user_prompt}],
                    tools=[t],
                )
            except anthropic.RateLimitError:
                wait = 60 * attempt  # 60s, 120s, 180s back-off
                print(f"[bootstrap] Rate limited (attempt {attempt}/3). Waiting {wait}s…")
                time.sleep(wait)
        raise RuntimeError("All retry attempts exhausted due to rate limiting")

    try:
        return _attempt(tool)
    except anthropic.BadRequestError as err:
        if "tool" in str(err).lower():
            print(f"[bootstrap] Tool type {tool_type!r} rejected, retrying with fallback…")
            fallback_tool = _build_web_search_tool(WEB_SEARCH_TOOL_TYPE_FALLBACK)
            return _attempt(fallback_tool)
        raise


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_bootstrap() -> None:
    """Execute the two-call research session and save role_map.json.

    Python concept: Separating the "do the work" logic (this function) from
    the "entry point" guard (``if __name__ == "__main__"``) is best practice.
    It means other modules could import and call ``run_bootstrap()`` without
    side effects from ``__main__``.
    """
    print("[bootstrap] Starting research session (2 Claude API calls)…")
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

    # ---- Call 1: titles + boards ----
    print("[bootstrap] Call 1/2 — title variants and job boards…")
    resp1 = _call_claude(client, _CALL1_USER, WEB_SEARCH_TOOL_TYPE)

    if resp1.stop_reason == "max_tokens":
        # The model hit the token limit and may have returned truncated JSON.
        # Save the raw output so the user can inspect it manually.
        raw1 = _extract_text(resp1)
        with open("bootstrap_raw.txt", "w") as f:
            f.write(raw1)
        print("[bootstrap] WARNING: Call 1 hit max_tokens. Raw output saved to bootstrap_raw.txt")

    data1 = _parse_json(_extract_text(resp1))
    if not isinstance(data1, dict):
        print(f"[bootstrap] ERROR: Call 1 returned unexpected type {type(data1)}. Aborting.")
        sys.exit(1)

    # Brief pause between calls so we don't immediately exhaust the per-minute token budget.
    print("[bootstrap] Waiting 30s before Call 2 to respect rate limits…")
    time.sleep(30)

    # ---- Call 2: companies + salary + tips ----
    print("[bootstrap] Call 2/2 — companies, salaries, and tips…")
    resp2 = _call_claude(client, _CALL2_USER, WEB_SEARCH_TOOL_TYPE)

    if resp2.stop_reason == "max_tokens":
        raw2 = _extract_text(resp2)
        with open("bootstrap_raw.txt", "a") as f:
            f.write("\n\n--- CALL 2 ---\n")
            f.write(raw2)
        print("[bootstrap] WARNING: Call 2 hit max_tokens. Raw output appended to bootstrap_raw.txt")

    data2 = _parse_json(_extract_text(resp2))
    if not isinstance(data2, dict):
        print(f"[bootstrap] ERROR: Call 2 returned unexpected type {type(data2)}. Aborting.")
        sys.exit(1)

    # ---- Merge and save ----
    # Python 3.9+ dict merge operator: {**a, **b} works on older versions.
    role_map = data1 | data2

    with open(ROLE_MAP_FILE, "w") as f:
        json.dump(role_map, f, indent=2)

    # Print summary
    n_titles = len(role_map.get("title_variants", []))
    n_boards = len(role_map.get("job_boards", []))
    n_companies = len(role_map.get("target_companies", []))
    print(f"[bootstrap] Done. Found {n_titles} title variants, {n_boards} boards, {n_companies} companies.")
    print(f"[bootstrap] Saved to {ROLE_MAP_FILE}")


if __name__ == "__main__":
    # Python concept: The ``if __name__ == "__main__"`` guard ensures this block
    # only runs when you execute the file directly (``python bootstrap.py``),
    # not when another module imports it. This is the standard Python entry point.
    run_bootstrap()
