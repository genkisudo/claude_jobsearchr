"""Daily job-hunting pipeline.

Usage:
    python main.py            # Full run: search → score → Telegram
    python main.py --dry-run  # Search + score, print results, no Telegram

This script is the top-level orchestrator. It imports from all other modules
and runs each step in order, with error handling so one failing step doesn't
silently kill the whole pipeline.

Python concepts in this module:
- ``argparse`` for command-line argument parsing
- ``os.makedirs(exist_ok=True)`` for idempotent directory creation
- ``sys.exit()`` for fast-fail with a meaningful error code
- Sorting with a ``key`` function and ``reverse=True``
- ``ZoneInfo`` for timezone-aware datetimes (Python 3.9+)
"""

import argparse
import json
import os
import sys
from datetime import date, datetime
from zoneinfo import ZoneInfo

# Import all pipeline modules.
# Python concept: relative vs absolute imports.
# Since main.py is in the same directory as the other modules and we run it
# directly (python main.py), Python adds that directory to sys.path. So we
# use plain module names, not package paths.
import config
from config import MIN_MATCH_SCORE, ROLE_MAP_FILE
from dedup import filter_new_jobs, load_seen_jobs, mark_jobs_seen, save_seen_jobs
from notifier import notify, notify_error
from scorer import attach_scores, score_jobs
from searcher import generate_queries, run_search

# Madrid timezone — all log timestamps use this.
_TZ = ZoneInfo("Europe/Madrid")


def _now() -> str:
    """Return the current Madrid time as a readable string.

    Returns:
        ISO-formatted datetime string, e.g. "2026-05-14 09:01:23".
    """
    return datetime.now(_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _load_role_map() -> dict:
    """Load and validate role_map.json.

    Returns:
        The parsed role map dict.

    Raises:
        SystemExit: If the file is missing or malformed.

    Python concept: ``sys.exit(message)`` prints the message to stderr and
    exits with code 1. It's cleaner than ``print() + exit()`` because
    ``sys.exit`` is the canonical way to terminate with an error message.
    """
    if not os.path.exists(ROLE_MAP_FILE):
        sys.exit(
            f"ERROR: {ROLE_MAP_FILE} not found.\n"
            "Run: python bootstrap.py"
        )
    try:
        with open(ROLE_MAP_FILE) as f:
            role_map = json.load(f)
    except json.JSONDecodeError as err:
        sys.exit(f"ERROR: {ROLE_MAP_FILE} is malformed JSON: {err}")

    # Warn if the file was stamped by bootstrap.py and is older than 30 days.
    # Python concept: ``date.fromisoformat()`` parses "YYYY-MM-DD" strings back
    # into date objects so we can subtract them and get a timedelta.
    last_updated = role_map.get("last_updated")
    if last_updated:
        age_days = (date.today() - date.fromisoformat(last_updated)).days
        if age_days > 30:
            print(
                f"[main] WARNING: role_map.json is {age_days} days old "
                f"(last updated {last_updated}). Consider re-running bootstrap.py."
            )
        else:
            print(f"[main] role_map.json last updated {last_updated} ({age_days}d ago)")
    else:
        print("[main] WARNING: role_map.json has no last_updated stamp. Re-run bootstrap.py.")

    return role_map


def main() -> None:
    """Run the full daily job-search pipeline.

    Pipeline steps:
    0. Parse CLI args
    1. Validate role_map.json exists
    2. Load seen_jobs.json (create empty if missing; prune old entries)
    3. Search (try/except — send error digest on failure)
    4. Deduplicate against seen_jobs
    5. Score new jobs (try/except — send raw listings on failure)
    6. Filter by MIN_MATCH_SCORE
    7. If --dry-run: print and exit (no Telegram, no state save)
    8. Send Telegram notifications
    9. Save all new jobs to seen_jobs (even those below threshold)
    """
    # ---- Step 0: CLI args ----
    parser = argparse.ArgumentParser(description="Job Hunter daily pipeline")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Search and score but skip Telegram and don't update seen_jobs.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=MIN_MATCH_SCORE,
        help="Override the default minimum match score for this run.",
    )

    args = parser.parse_args()

    # Create logs directory for future use (doesn't harm anything if it exists).
    os.makedirs("logs", exist_ok=True)

    print(f"[main] Starting — {_now()}")
    if args.dry_run:
        print("[main] DRY RUN mode: will not send Telegram or update seen_jobs")

    # ---- Step 1: Load role map ----
    role_map = _load_role_map()
    print(f"[main] role_map loaded ({len(role_map.get('title_variants', []))} title variants)")

    # ---- Step 2: Load seen jobs ----
    seen = load_seen_jobs()
    print(f"[main] seen_jobs loaded ({len(seen)} entries)")

    # ---- Step 3: Search ----
    n_queries = len(generate_queries(role_map))
    try:
        all_jobs, all_empty = run_search(role_map)
    except Exception as err:
        msg = f"Search step failed: {err}"
        print(f"[main] ERROR: {msg}")
        if not args.dry_run:
            notify_error(msg)
        sys.exit(1)

    # ---- Step 4: Deduplicate ----
    new_jobs = filter_new_jobs(all_jobs, seen)
    print(f"[main] {len(all_jobs)} total jobs → {len(new_jobs)} new (unseen)")

    # ---- Step 5: Score ----
    scores: dict = {}
    scored_jobs: list[dict] = new_jobs  # fallback if scoring fails
    try:
        scores = score_jobs(new_jobs)
        scored_jobs = attach_scores(new_jobs, scores)
    except Exception as err:
        msg = f"Scoring step failed: {err}"
        print(f"[main] ERROR: {msg}")
        if not args.dry_run:
            # Send what we have as raw listings so the data isn't lost.
            notify_error(msg)

    # ---- Step 6: Filter ----
    passed_jobs = [j for j in scored_jobs if j.get("score", 0) >= args.min_score]
    # Sort best first so the most relevant cards arrive first in Telegram.
    passed_jobs.sort(key=lambda j: j.get("score", 0), reverse=True)
    print(f"[main] {len(passed_jobs)} job(s) passed score threshold (≥{args.min_score})")

    # ---- Step 7: Dry run exit ----
    if args.dry_run:
        print("\n--- DRY RUN RESULTS ---")
        if not passed_jobs:
            print("No jobs passed the score threshold.")
        for job in passed_jobs:
            print(
                f"  {job.get('score', 0):3d}/100  {job.get('company', '?'):30s}  "
                f"{job.get('title', '?')}"
            )
            if job.get("reason"):
                print(f"          {job['reason']}")
            if job.get("flag"):
                print(f"          ⚠️  {job['flag']}")
        print(f"\n  all_empty={all_empty}, new={len(new_jobs)}, passed={len(passed_jobs)}")
        print("[main] Dry run complete — no state saved, no Telegram sent")
        return

    # ---- Step 8: Notify ----
    notify(
        passed_jobs=passed_jobs,
        n_queries=n_queries,
        n_new=len(new_jobs),
        n_found=len(all_jobs),
        all_empty=all_empty,
    )
    print("[main] Telegram notifications sent")

    # ---- Step 9: Save seen jobs ----
    # We mark ALL new jobs as seen (not just those that passed scoring),
    # so we don't re-score poor matches tomorrow.
    score_map = {k: v["score"] for k, v in scores.items()}
    mark_jobs_seen(new_jobs, seen, score_map)
    save_seen_jobs(seen)
    print(f"[main] seen_jobs updated ({len(seen)} total entries)")

    print(f"[main] Done — {_now()}")


if __name__ == "__main__":
    main()
