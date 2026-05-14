"""Telegram notification module.

Sends job cards and a daily digest via the Telegram Bot HTTP API.
Uses only the ``requests`` library and Python's stdlib ``html`` module.

CRITICAL SAFETY NOTE:
    All user-supplied text (company names, job titles, locations, etc.) MUST be
    escaped with ``html.escape()`` before embedding in HTML messages. Strings like
    "AT&T" contain ``&`` which breaks Telegram's HTML parser silently — the message
    is either dropped or truncated with no error returned.

Python concepts in this module:
- ``html.escape()`` for safe HTML string interpolation
- Telegram Bot API via plain HTTP POST (no SDK needed)
- Retry logic with ``time.sleep``
- Splitting long strings on character boundaries
- Conditional expressions (ternary): ``a if condition else b``
"""

import html
import time
from datetime import datetime

import requests

import config
from config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

# Telegram hard-limits messages to 4096 UTF-16 code units.
# We stay comfortably below that.
_MAX_MSG_LEN = 4000

_TELEGRAM_API = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"


# ---------------------------------------------------------------------------
# Low-level send
# ---------------------------------------------------------------------------


def _send(text: str) -> bool:
    """Send one message to the configured Telegram chat, with one retry.

    Args:
        text: HTML-formatted message text (must be pre-escaped).

    Returns:
        True if the message was sent successfully, False otherwise.

    Python concept: ``requests.post()`` is a synchronous HTTP POST. We check
    ``response.ok`` (status 200–299) rather than catching exceptions for
    normal HTTP errors. The ``try/except`` wraps the network call itself to
    handle connection failures (no internet, Telegram down, etc.).
    """
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }

    for attempt in (1, 2):
        try:
            resp = requests.post(_TELEGRAM_API, data=payload, timeout=15)
            if resp.ok:
                return True
            print(f"[notifier] Telegram error (attempt {attempt}): {resp.status_code} {resp.text[:200]}")
        except requests.RequestException as err:
            print(f"[notifier] Network error (attempt {attempt}): {err}")

        if attempt == 1:
            time.sleep(5)  # Wait before retry

    return False


def _send_long(text: str) -> None:
    """Split a message that may exceed Telegram's 4096-char limit and send each chunk.

    Args:
        text: Potentially long HTML-formatted message.

    Python concept: We split on ``"\\n\\n"`` (paragraph breaks) to keep
    logical chunks together. If a single paragraph is longer than the limit
    we fall back to a hard character-count split — crude but safe.
    """
    if len(text) <= _MAX_MSG_LEN:
        _send(text)
        return

    # Try to split on paragraph breaks first.
    chunks: list[str] = []
    current = ""
    for paragraph in text.split("\n\n"):
        candidate = current + ("\n\n" if current else "") + paragraph
        if len(candidate) > _MAX_MSG_LEN:
            if current:
                chunks.append(current)
            # If this single paragraph is too long, hard-split it.
            while len(paragraph) > _MAX_MSG_LEN:
                chunks.append(paragraph[:_MAX_MSG_LEN])
                paragraph = paragraph[_MAX_MSG_LEN:]
            current = paragraph
        else:
            current = candidate

    if current:
        chunks.append(current)

    for chunk in chunks:
        _send(chunk)
        time.sleep(0.5)  # Small delay between chunks to avoid flood limits


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _score_emoji(score: int) -> str:
    """Return a green or yellow circle emoji based on score.

    Args:
        score: Integer score 0–100.

    Returns:
        "🟢" for strong matches (≥75), "🟡" for acceptable matches (60–74).

    Python concept: Chained comparisons — ``60 <= score < 75`` is idiomatic
    Python and reads exactly like the mathematical inequality.
    """
    if score >= 75:
        return "🟢"
    return "🟡"


def _spain_flag(spain_eligible: str) -> str:
    """Convert the ``spain_eligible`` field to a human-readable flag.

    Args:
        spain_eligible: One of "yes", "likely", "unclear", "no".

    Returns:
        A short label string.
    """
    return {
        "yes": "✅ EU-ok",
        "likely": "🤔 Check",
        "unclear": "🤔 Check",
        "no": "❌ Not EU",
    }.get(spain_eligible, "🤔 Check")


def _safe(text) -> str:
    """Escape a value for safe HTML embedding.

    Args:
        text: Any value — will be converted to str first.

    Returns:
        HTML-escaped string safe to embed in Telegram HTML messages.

    Python concept: ``html.escape()`` converts ``&`` → ``&amp;``,
    ``<`` → ``&lt;``, ``>`` → ``&gt;``. Without this, company names like
    "AT&T" or job titles containing ``<something>`` silently break the
    Telegram parser and the message is dropped.
    """
    return html.escape(str(text or ""))


# ---------------------------------------------------------------------------
# Message builders
# ---------------------------------------------------------------------------


def format_job_card(job: dict) -> str:
    """Build an HTML job card string for a single job.

    Args:
        job: A job dict with score data merged in (output of ``scorer.attach_scores``).

    Returns:
        An HTML-formatted string ready to send to Telegram.

    Python concept: Multi-line f-strings with embedded expressions.
    The ``\\n`` characters inside the string are literal newlines.
    The ``.strip()`` at the end removes any trailing whitespace/newlines
    from the template that might cause formatting issues.
    """
    score = int(job.get("score", 0))
    emoji = _score_emoji(score)
    spain = _spain_flag(job.get("spain_eligible", "unclear"))

    # Build salary display — show currency next to amount if present.
    salary = _safe(job.get("salary") or "Not listed")
    currency = job.get("currency", "")
    salary_line = f"{salary} {_safe(currency)}".strip()

    # Timezone note from location field.
    location = _safe(job.get("location", "Unknown"))
    tz_note = "⚠️ Check timezone" if "us" in location.lower() else ""

    flag = job.get("flag")
    flag_line = f"⚠️ {_safe(flag)}" if flag else ""

    card = (
        f"{emoji} <b>{score}/100</b> — {spain}\n\n"
        f"<b>{_safe(job.get('title', 'Unknown'))}</b>\n"
        f"🏢 {_safe(job.get('company', 'Unknown'))}\n"
        f"🌍 {location}\n"
        f"💰 {salary_line}\n"
        f"🕐 {tz_note if tz_note else 'CET-compatible'}\n"
        f"📅 {_safe(job.get('posted_date', 'Unknown'))}\n\n"
        f"{_safe(job.get('reason', ''))}\n"
        + (f"\n{flag_line}\n" if flag_line else "")
        + f"\n🔗 <a href=\"{_safe(job.get('url', '#'))}\">Apply</a>"
    )
    return card.strip()


def format_digest(
    date: str,
    n_queries: int,
    n_found: int,
    n_new: int,
    n_passed: int,
    top_jobs: list[dict],
) -> str:
    """Build the daily digest summary message.

    Args:
        date: Formatted date string for the header.
        n_queries: Number of search queries run today.
        n_found: Total number of jobs found before deduplication.
        n_new: Number of new (unseen) jobs found.
        n_passed: Number of jobs that passed the score threshold.
        top_jobs: Jobs that passed scoring, sorted by score descending.

    Returns:
        HTML-formatted digest string.
    """
    rate = (n_passed / n_new * 100) if n_new > 0 else 0
    lines = [
        f"📊 <b>Daily Digest — {_safe(date)}</b>",
        f"📈 Total: {n_found} found, {n_new} new, {n_passed} passed ({rate:.0f}%)\n",
    ]
    for job in top_jobs:
        score = int(job.get("score", 0))
        emoji = _score_emoji(score)
        lines.append(
            f"{emoji} {score} — {_safe(job.get('company', '?'))} ({_safe(job.get('title', '?'))})"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def notify(
    passed_jobs: list[dict],
    n_queries: int,
    n_new: int,
    n_found: int,
    all_empty: bool,
) -> None:
    """Send job cards and a digest to Telegram.

    Args:
        passed_jobs: Jobs that passed ``MIN_MATCH_SCORE``, sorted by score desc.
        n_queries: Number of queries run (for the digest).
        n_new: Number of new (unseen) jobs found before scoring.
        n_found: Total number of jobs found before deduplication.
        all_empty: If True, every search query returned 0 results.

    Python concept: This function never raises — Telegram errors are logged
    but do not crash the pipeline. Job data is too valuable to lose because
    a notification failed.
    """
    # Special case: API appears broken (no results from any query).
    if all_empty:
        _send("⚠️ No results from any query today. Possible API issue.")
        return

    # Special case: searched fine but nothing scored high enough.
    if not passed_jobs:
        date_str = datetime.now().strftime("%Y-%m-%d")
        _send(f"No new matches today. 🔍\n\n📅 {date_str}")
        return

    # Send one card per passing job.
    for job in passed_jobs:
        card = format_job_card(job)
        _send_long(card)
        time.sleep(0.3)  # Small delay to avoid Telegram flood limits

    # Send digest summary at the end.
    date_str = datetime.now().strftime("%Y-%m-%d")
    digest = format_digest(
        date=date_str,
        n_queries=n_queries,
        n_found=n_found,
        n_new=n_new,
        n_passed=len(passed_jobs),
        top_jobs=sorted(passed_jobs, key=lambda j: j.get("score", 0), reverse=True),
    )
    _send_long(digest)


def notify_error(message: str) -> None:
    """Send a plain error alert to Telegram.

    Args:
        message: Error description to send.

    Used by main.py when a pipeline step fails catastrophically.
    Never raises — if Telegram itself is down, we just log and move on.
    """
    _send(f"🔴 Job Hunter error:\n{_safe(message)}")
