"""Job deduplication and seen-jobs state management.

We identify jobs by company + normalised title rather than URL because:
- The same job can appear on LinkedIn, Greenhouse, and the company's own site.
- URLs change (tracking params, reshares), company+title stays stable.

State is persisted in ``seen_jobs.json`` and pruned after ``SEEN_JOBS_TTL_DAYS``.

Python concepts in this module:
- Working with JSON files as a simple key-value store
- Atomic file writes (write-then-rename) to prevent corruption on crash
- ``datetime`` arithmetic and timezone-aware dates
- String normalisation with ``.lower()``, ``.split()``, ``str.replace()``
"""

import json
import os
from datetime import datetime, timedelta, timezone

from config import SEEN_JOBS_FILE, SEEN_JOBS_TTL_DAYS


# ---------------------------------------------------------------------------
# Dedup key
# ---------------------------------------------------------------------------


def make_dedup_key(job: dict) -> str:
    """Build a normalised string key from a job's company and title.

    Args:
        job: A job dict with at least ``"company"`` and ``"title"`` keys.

    Returns:
        A lowercase, whitespace-collapsed string like ``"acme corp::senior support"``.

    Python concept: ``" ".join(s.split())`` is the idiomatic way to collapse
    all whitespace (spaces, tabs, newlines) into single spaces and strip edges.
    ``str.split()`` with no args splits on any whitespace run.
    """
    company = " ".join(job.get("company", "").lower().split())
    title = " ".join(job.get("title", "").lower().split())

    # Normalise common abbreviations so "Sr. Support" and "Senior Support"
    # are not treated as different roles.
    abbreviations = [
        ("sr.", "senior"),
        ("jr.", "junior"),
        ("l2", "level 2"),
    ]
    for old, new in abbreviations:
        title = title.replace(old, new)

    return f"{company}::{title}"


# ---------------------------------------------------------------------------
# Load / Save
# ---------------------------------------------------------------------------


def load_seen_jobs() -> dict:
    """Load seen-jobs state from disk and prune stale entries.

    Returns:
        A dict mapping dedup_key → ``{"first_seen": "YYYY-MM-DD", "url": str, "score": int}``.
        Returns an empty dict if the file doesn't exist yet.

    Python concept: ``json.load(f)`` deserialises directly from a file object.
    We compare dates as strings (ISO 8601 format sorts lexicographically),
    which avoids needing to parse them back into datetime objects.
    """
    if not os.path.exists(SEEN_JOBS_FILE):
        return {}

    with open(SEEN_JOBS_FILE) as f:
        data: dict = json.load(f)

    # Prune entries older than TTL.
    # Python concept: ``datetime.now(timezone.utc).date()`` gives today's UTC date.
    # ``timedelta`` lets you do calendar arithmetic (e.g., "90 days ago").
    cutoff = (datetime.now(timezone.utc) - timedelta(days=SEEN_JOBS_TTL_DAYS)).date()
    cutoff_str = cutoff.isoformat()  # "2025-02-13" — compares correctly as a string

    # Dict comprehension: build a new dict keeping only recent entries.
    # Python concept: dict comprehensions mirror list comprehensions —
    # {k: v for k, v in iterable if condition}
    pruned = {
        key: val
        for key, val in data.items()
        if val.get("first_seen", "9999-12-31") >= cutoff_str
    }

    if len(pruned) < len(data):
        print(f"[dedup] Pruned {len(data) - len(pruned)} stale entries (>{SEEN_JOBS_TTL_DAYS} days old)")

    return pruned


def save_seen_jobs(seen: dict) -> None:
    """Atomically write the seen-jobs dict to disk.

    Args:
        seen: The dict returned (and mutated) by ``load_seen_jobs``.

    Why atomic write?
    If the process crashes mid-write, a partial JSON file would corrupt state
    and break all future runs. By writing to a temp file first and then calling
    ``os.replace()``, we guarantee the swap is atomic at the OS level — readers
    always see either the old complete file or the new complete file.

    Python concept: ``os.replace()`` is the POSIX ``rename()`` syscall under the
    hood — atomic on the same filesystem. This pattern is called "write-then-rename".
    """
    tmp_path = SEEN_JOBS_FILE + ".tmp"
    with open(tmp_path, "w") as f:
        # ``indent=2`` makes the JSON human-readable for debugging.
        json.dump(seen, f, indent=2)
    os.replace(tmp_path, SEEN_JOBS_FILE)


# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------


def filter_new_jobs(jobs: list[dict], seen: dict) -> list[dict]:
    """Return only jobs not already in ``seen``.

    Args:
        jobs: List of job dicts from the searcher.
        seen: The current seen-jobs state dict.

    Returns:
        Subset of ``jobs`` whose dedup key is not in ``seen``.

    Python concept: List comprehension with a function call in the condition.
    This is the idiomatic alternative to a for-loop + if + append.
    """
    return [job for job in jobs if make_dedup_key(job) not in seen]


def mark_jobs_seen(jobs: list[dict], seen: dict, scores: dict[str, int]) -> None:
    """Add jobs to the seen dict in-place.

    Args:
        jobs: Jobs to mark as seen.
        seen: The seen-jobs state dict (mutated in place).
        scores: Mapping of dedup_key → score (0 if not scored).

    Python concept: Mutating a dict in place — since dicts are passed by
    reference in Python, changes here are visible in the caller.
    ``datetime.now(timezone.utc).date().isoformat()`` gives "YYYY-MM-DD".
    """
    today = datetime.now(timezone.utc).date().isoformat()
    for job in jobs:
        key = make_dedup_key(job)
        seen[key] = {
            "first_seen": today,
            "url": job.get("url", ""),
            "score": scores.get(key, 0),
        }
