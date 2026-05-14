"""Batch job scoring via Claude (no web search — pure reasoning).

We send up to 20 jobs per API call and ask Claude to score each 0–100
against the candidate hypothesis. Results are matched back to the original
jobs by dedup key (company + title), not by array index, because Claude
may reorder or skip entries.

Python concepts in this module:
- List slicing for batching: ``jobs[i:i+BATCH_SIZE]``
- ``zip()`` for pairing two related lists
- Dict lookups with ``.get()`` for safe default values
- Building a reverse-lookup index (dedup_key → job)
"""

import json
import re

import anthropic

import config
from config import HYPOTHESIS, SCORING_MODEL
from dedup import make_dedup_key

BATCH_SIZE = 20  # Max jobs per scoring call (keeps prompt within token limits)

SCORING_SYSTEM_PROMPT = """Score each job 0–100 for this candidate:
- Role: Technical Support L2 / Senior Customer Support
- Industries: crypto, AI, fintech, iGaming
- Location: Remote from Spain (CET/CEST). US-only = score 0.
- Salary: $40k+ USD (€37k+, £33k+). Not listed = benefit of doubt.
- Language: English only. Non-English posting = score 0.

Scoring weights:
- Spain/EU eligibility (30%): "Remote" alone = partial. "Remote EU" = strong. US-only = 0.
  Check timezone requirements carefully.
- Role fit (25%): L2/senior support is good. L1 or management or disguised sales = lower.
- Industry match (20%): Target industries = full score. Adjacent SaaS = partial.
- Salary fit (15%): $40k+ or equivalent = full. Not listed = 10/15. Below $35k = 0.
- Quality (10%): Real company, recent posting, clear description.

For EACH job return a JSON object with these exact keys:
  company, title, score, spain_eligible, reason, flag

Where:
  spain_eligible: one of "yes", "likely", "no", "unclear"
  reason: 2-sentence explanation
  flag: a warning string or null

Return a JSON array. No markdown fences."""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_scores(raw: str) -> list[dict]:
    """Extract the JSON array of scored jobs from Claude's response.

    Args:
        raw: Raw text from Claude (may have markdown fences).

    Returns:
        List of score dicts, or empty list on parse failure.

    Python concept: The two-attempt parsing strategy (direct parse → bracket
    extraction) is a robust defensive pattern when working with LLM output.
    """
    cleaned = re.sub(r"^```(?:json)?\n?", "", raw, flags=re.MULTILINE)
    cleaned = re.sub(r"\n?```$", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.strip()

    try:
        result = json.loads(cleaned)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass

    start, end = cleaned.find("["), cleaned.rfind("]")
    if start != -1 and end > start:
        try:
            result = json.loads(cleaned[start : end + 1])
            if isinstance(result, list):
                return result
        except json.JSONDecodeError:
            pass

    return []


def _score_batch(client: anthropic.Anthropic, jobs: list[dict]) -> list[dict]:
    """Send one batch of jobs to Claude for scoring.

    Args:
        client: Authenticated Anthropic client.
        jobs: Up to ``BATCH_SIZE`` job dicts to score.

    Returns:
        List of score dicts from Claude. May be shorter than ``jobs`` if
        Claude skipped some entries.

    Python concept: ``json.dumps(obj, indent=2)`` converts a Python object
    to a JSON string. ``indent=2`` makes it readable inside the prompt,
    which helps Claude parse the structure correctly.
    """
    # Format jobs as a readable JSON block inside the prompt.
    jobs_json = json.dumps(jobs, indent=2)
    hypothesis_context = (
        f"Candidate roles: {', '.join(HYPOTHESIS['roles'])}\n"
        f"Target industries: {', '.join(HYPOTHESIS['industries'])}\n"
        f"Location: {HYPOTHESIS['location']}\n"
        f"Min salary: ${HYPOTHESIS['salary_min_usd']:,} USD/year\n"
        f"Dealbreakers: {', '.join(HYPOTHESIS['dealbreakers'])}"
    )

    user_message = (
        f"Candidate profile:\n{hypothesis_context}\n\n"
        f"Score these jobs:\n{jobs_json}"
    )

    response = client.messages.create(
        model=SCORING_MODEL,
        max_tokens=4096,
        system=SCORING_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
        # No tools here — scoring is pure reasoning, not web search.
    )

    raw = "\n".join(
        b.text for b in response.content if hasattr(b, "text") and b.type == "text"
    ).strip()

    return _parse_scores(raw)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def score_jobs(jobs: list[dict]) -> dict[str, dict]:
    """Score all jobs in batches and return a keyed result dict.

    Args:
        jobs: All new (unseen) job dicts from the searcher.

    Returns:
        A dict mapping dedup_key → score dict
        (with keys: score, spain_eligible, reason, flag).

    Python concept: ``range(0, n, step)`` generates indices 0, step, 2*step, …
    which is the standard Python idiom for chunking a list into batches.
    ``jobs[i : i + BATCH_SIZE]`` is a slice — safe even if fewer items remain.
    """
    if not jobs:
        return {}

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    results: dict[str, dict] = {}

    # Split jobs into batches of BATCH_SIZE.
    batches = [jobs[i : i + BATCH_SIZE] for i in range(0, len(jobs), BATCH_SIZE)]
    print(f"[scorer] Scoring {len(jobs)} job(s) in {len(batches)} batch(es)…")

    for batch_num, batch in enumerate(batches, start=1):
        print(f"[scorer] Batch {batch_num}/{len(batches)} ({len(batch)} jobs)…")
        try:
            scored = _score_batch(client, batch)
        except Exception as err:
            print(f"[scorer] ERROR in batch {batch_num}: {err}")
            continue

        # Match scored results back to jobs by company+title (dedup key).
        # We cannot rely on array index because Claude may reorder or skip entries.
        #
        # Python concept: Build a reverse-lookup dict first for O(1) access.
        # Without this we'd need a nested loop — O(n²) — for each scored item.
        batch_index: dict[str, dict] = {
            make_dedup_key(job): job for job in batch
        }

        for score_entry in scored:
            # Build a dedup key from the scored entry's company+title.
            key = make_dedup_key(score_entry)
            if key in batch_index:
                results[key] = {
                    "score": int(score_entry.get("score", 0)),
                    "spain_eligible": score_entry.get("spain_eligible", "unclear"),
                    "reason": score_entry.get("reason", ""),
                    "flag": score_entry.get("flag"),
                }
            else:
                # Claude returned a result for a job we didn't send — ignore it.
                print(f"[scorer] WARNING: unmatched scored entry: {score_entry.get('company')} / {score_entry.get('title')}")

        print(f"[scorer]   → {len(scored)} scored, {len(results)} total so far")

    return results


def attach_scores(jobs: list[dict], scores: dict[str, dict]) -> list[dict]:
    """Merge score data back into each job dict.

    Args:
        jobs: Original job dicts.
        scores: Output of ``score_jobs()``.

    Returns:
        New list of job dicts with ``score``, ``spain_eligible``, ``reason``,
        and ``flag`` fields added. Unscored jobs get score=0.

    Python concept: We return a *new* list rather than mutating the input.
    This makes the function pure (no side effects), which is easier to test
    and reason about.
    """
    enriched = []
    for job in jobs:
        key = make_dedup_key(job)
        score_data = scores.get(key, {})
        enriched.append({
            **job,  # spread the original job dict
            "score": score_data.get("score", 0),
            "spain_eligible": score_data.get("spain_eligible", "unclear"),
            "reason": score_data.get("reason", ""),
            "flag": score_data.get("flag"),
        })
    return enriched
