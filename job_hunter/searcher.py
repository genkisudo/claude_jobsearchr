"""Job search via Claude API with web_search tool.

Responsibilities:
1. Generate 8–12 natural-language queries from the role map.
2. Execute one Claude API call per query.
3. Parse the mixed-content response into a flat list of job dicts.
4. Return all jobs + a flag indicating whether every query returned 0 results.

Python concepts in this module:
- ``datetime`` for the day-of-year rotation trick
- List slicing and modular arithmetic for rotating through title variants
- ``time.sleep`` for rate limiting
- Regular expressions for JSON extraction
- Type hints (list[dict], tuple[list, bool])
"""

import json
import re
import time
from datetime import datetime, timezone

import anthropic

import config
from config import (
    HYPOTHESIS,
    MODEL,
    WEB_SEARCH_TOOL_TYPE,
    WEB_SEARCH_TOOL_TYPE_FALLBACK,
)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SEARCH_SYSTEM_PROMPT = """You are a job listing extractor. Search the web and extract real job postings.

For each job return a JSON object with these exact keys:
  title, company, location, salary, currency, url, snippet, posted_date, source

Return a JSON array of these objects. No markdown fences. Empty array [] if nothing found.
Only real listings with actual URLs. Skip non-English postings.
If a posting is US-only, include it but note "US-only" in the location field."""

# ---------------------------------------------------------------------------
# Query generation
# ---------------------------------------------------------------------------


def generate_queries(role_map: dict) -> list[str]:
    """Build 8–12 natural-language search queries from the role map.

    We rotate through title variants using the day-of-year as an offset.
    This means each day you get a different slice of titles, covering the
    full variant list over the course of a month.

    Args:
        role_map: The dict loaded from role_map.json (output of bootstrap).

    Returns:
        A list of query strings ready to pass to the search API.

    Python concept: Modular arithmetic with ``%`` — ``day % n`` gives a value
    in [0, n-1], which we use as a starting index for list slicing.
    ``list[start:start+4]`` is a slice that may "fall off the end" of the list;
    we use modular indexing of individual items instead to wrap correctly.
    """
    title_variants: list[str] = role_map.get("title_variants", [])
    if not title_variants:
        # Fall back to the hypothesis roles if bootstrap hasn't run yet.
        title_variants = HYPOTHESIS["roles"]

    industries: list[str] = HYPOTHESIS["industries"]

    # Pick 3–4 titles for today using day-of-year rotation.
    # Python concept: ``timetuple().tm_yday`` is the day number (1–365).
    day_of_year = datetime.now(timezone.utc).timetuple().tm_yday
    n = len(title_variants)
    # Pick 4 titles, wrapping around the list with modulo.
    todays_titles = [title_variants[(day_of_year + i) % n] for i in range(4)]

    queries: list[str] = []

    # Cross titles with industries for targeted queries.
    for title in todays_titles[:3]:  # use 3 titles × 4 industries = 12 max
        for industry in industries:
            queries.append(
                f"{title} {industry} remote Europe hiring 2026"
            )

    # Add broader queries that cover the wider title set.
    queries.append("customer success manager crypto Web3 remote EU English 2026")
    queries.append("technical support analyst fintech remote Europe CET timezone")
    queries.append("support engineer AI SaaS remote EU English speaking 2026")
    queries.append("Player Support Specialist iGaming remote English speaking")

    # Limit to 10 queries — 6 title×industry + 4 broad coverage.
    return queries[:10]


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def parse_response(response: anthropic.types.Message) -> list[dict]:
    """Extract job listings from a mixed-content API response.

    Web search responses include blocks of type ``"text"``, ``"tool_use"``,
    and ``"tool_result"``. We only want the text Claude generated, not the
    raw search results.

    Args:
        response: A completed ``Message`` from the Anthropic SDK.

    Returns:
        A list of job dicts, or an empty list if parsing fails.

    Python concept: ``getattr(b, "text", None)`` is safer than ``b.text``
    when the attribute may not exist. We use ``hasattr`` instead here,
    which reads more clearly in a list comprehension condition.
    """
    # Collect only text blocks (Claude's generated output).
    text_parts = [
        b.text
        for b in response.content
        if hasattr(b, "text") and b.type == "text"
    ]
    raw = "\n".join(text_parts).strip()

    if not raw:
        return []

    # Strip markdown fences (model sometimes ignores the "no fences" instruction).
    raw = re.sub(r"^```(?:json)?\n?", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\n?```$", "", raw, flags=re.MULTILINE)
    raw = raw.strip()

    # Attempt 1: direct JSON parse.
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    # Attempt 2: extract the outermost [ ... ] array.
    start, end = raw.find("["), raw.rfind("]")
    if start != -1 and end > start:
        try:
            result = json.loads(raw[start : end + 1])
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    return []


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def _make_api_call(
    client: anthropic.Anthropic,
    query: str,
    tool_type: str,
) -> anthropic.types.Message:
    """Execute one Claude API call for a single search query.

    Args:
        client: Authenticated Anthropic client.
        query: The natural-language search string.
        tool_type: The web_search tool type to use.

    Returns:
        The completed ``Message`` object.

    Python concept: f-strings for embedding variables in multi-line strings.
    The ``\\n`` inside the f-string is a literal newline, not an escape in
    the source — raw strings (r"...") would suppress that.
    """
    hypothesis_summary = (
        f"Candidate: {', '.join(HYPOTHESIS['roles'])}\n"
        f"Industries: {', '.join(HYPOTHESIS['industries'])}\n"
        f"Location: {HYPOTHESIS['location']}\n"
        f"Salary min: ${HYPOTHESIS['salary_min_usd']:,}/year\n"
        f"Dealbreakers: {', '.join(HYPOTHESIS['dealbreakers'])}"
    )

    # Retry up to 3 times on rate limit errors with escalating back-off.
    # Python concept: same pattern as bootstrap.py — 60s, 120s, 180s waits.
    for attempt in range(1, 4):
        try:
            return client.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=SEARCH_SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": f"Search: {query}\nContext: {hypothesis_summary}",
                    }
                ],
                tools=[{"type": tool_type, "name": "web_search", "max_uses": 1}],
            )
        except anthropic.RateLimitError:
            wait = 60 * attempt  # 60s, 120s, 180s
            print(f"[searcher] Rate limited (attempt {attempt}/3). Waiting {wait}s…")
            time.sleep(wait)
    raise RuntimeError("All retry attempts exhausted due to rate limiting")


def run_search(role_map: dict) -> tuple[list[dict], bool]:
    """Run all search queries and collect job listings.

    Args:
        role_map: The dict from role_map.json.

    Returns:
        A 2-tuple: ``(all_jobs, all_empty)``
        - ``all_jobs``: flat list of job dicts from all queries.
        - ``all_empty``: True if every single query returned 0 results
          (indicates a likely API issue rather than a quiet job market).

    Python concept: Tuple return values let a function communicate multiple
    pieces of related information without a class. The caller unpacks them:
    ``jobs, is_broken = run_search(role_map)``
    """
    queries = generate_queries(role_map)
    print(f"[searcher] Running {len(queries)} queries…")

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    all_jobs: list[dict] = []
    results_per_query: list[int] = []

    for i, query in enumerate(queries, start=1):
        print(f"[searcher] Query {i}/{len(queries)}: {query!r}")
        try:
            response = _make_api_call(client, query, WEB_SEARCH_TOOL_TYPE)
        except anthropic.BadRequestError as err:
            if "tool" in str(err).lower():
                print(f"[searcher] Tool type rejected, retrying with fallback…")
                try:
                    response = _make_api_call(client, query, WEB_SEARCH_TOOL_TYPE_FALLBACK)
                except Exception as retry_err:
                    print(f"[searcher] Fallback also failed: {retry_err}")
                    results_per_query.append(0)
                    time.sleep(2)
                    continue
            else:
                print(f"[searcher] API error: {err}")
                results_per_query.append(0)
                time.sleep(2)
                continue
        except Exception as err:
            print(f"[searcher] Unexpected error for query {i}: {err}")
            results_per_query.append(0)
            time.sleep(2)
            continue

        jobs = parse_response(response)
        print(f"[searcher]   → {len(jobs)} job(s) found")
        all_jobs.extend(jobs)
        results_per_query.append(len(jobs))

        # 5-second gap between calls to stay within the 30K tokens/min org limit.
        # Each web_search call can burn several thousand input tokens (search
        # results are fed back into context), so 2s was too aggressive.
        if i < len(queries):
            time.sleep(5)

    # If every single query returned nothing, flag it for the notifier.
    all_empty = all(count == 0 for count in results_per_query)

    print(f"[searcher] Total jobs collected: {len(all_jobs)}")
    return all_jobs, all_empty
