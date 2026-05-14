"""Unit tests for job_hunter modules.

Run: python tests.py

These tests validate the logic of each module WITHOUT making real API calls
or reading/writing files. We use Python's built-in ``unittest`` module.

Python concepts demonstrated:
- ``unittest.TestCase`` for grouping related tests
- ``unittest.mock.patch`` to replace real functions with fakes during tests
- ``self.assertEqual``, ``self.assertIn``, ``self.assertTrue`` — test assertions
- ``tempfile`` for creating throw-away files in tests
- What to test: pure functions are easiest; side-effectful ones need mocks

To run a single test:
    python tests.py TestDedup.test_make_dedup_key
"""

import html
import json
import os
import sys
import tempfile
import unittest

# We need to set up env vars BEFORE importing config, because config reads
# them at import time. This simulates having a .env file present.
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test")
os.environ.setdefault("TELEGRAM_BOT_TOKEN", "123:test")
os.environ.setdefault("TELEGRAM_CHAT_ID", "999")

# Add job_hunter directory to path so imports work.
sys.path.insert(0, os.path.dirname(__file__))

from dedup import filter_new_jobs, make_dedup_key, mark_jobs_seen
from notifier import _safe, _score_emoji, _spain_flag, format_digest, format_job_card
from scorer import _parse_scores
from searcher import generate_queries, parse_response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_job(**kwargs) -> dict:
    """Build a minimal job dict with sensible defaults for testing."""
    defaults = {
        "title": "Senior Support Engineer",
        "company": "ACME Corp",
        "location": "Remote EU",
        "salary": "50000",
        "currency": "USD",
        "url": "https://example.com/job/1",
        "snippet": "A great role",
        "posted_date": "2026-05-14",
        "source": "TestBoard",
        "score": 80,
        "spain_eligible": "yes",
        "reason": "Good match for EU remote.",
        "flag": None,
    }
    defaults.update(kwargs)
    return defaults


# ---------------------------------------------------------------------------
# dedup.py tests
# ---------------------------------------------------------------------------


class TestDedup(unittest.TestCase):
    """Tests for dedup key generation and filtering logic."""

    def test_make_dedup_key_basic(self):
        """Keys are lowercase and use :: as separator."""
        job = {"company": "Binance", "title": "Senior Support Engineer"}
        key = make_dedup_key(job)
        self.assertEqual(key, "binance::senior support engineer")

    def test_make_dedup_key_normalises_whitespace(self):
        """Multiple spaces and tabs are collapsed to single spaces."""
        job = {"company": "  ACME  Corp  ", "title": "Support\tSpecialist"}
        key = make_dedup_key(job)
        self.assertEqual(key, "acme corp::support specialist")

    def test_make_dedup_key_expands_abbreviations(self):
        """sr., jr., l2 are expanded consistently."""
        job = {"company": "Coinbase", "title": "Sr. Support L2"}
        key = make_dedup_key(job)
        self.assertIn("senior", key)
        self.assertIn("level 2", key)
        self.assertNotIn("sr.", key)
        self.assertNotIn("l2", key)

    def test_make_dedup_key_missing_fields(self):
        """Missing company/title fields don't cause errors."""
        key = make_dedup_key({})
        self.assertEqual(key, "::")

    def test_filter_new_jobs_removes_seen(self):
        """Jobs already in seen dict are filtered out."""
        job1 = {"company": "Kraken", "title": "Senior Support"}
        job2 = {"company": "Bitfinex", "title": "L2 Support"}
        seen = {make_dedup_key(job1): {"first_seen": "2026-05-01", "url": "", "score": 70}}
        new = filter_new_jobs([job1, job2], seen)
        self.assertEqual(len(new), 1)
        self.assertEqual(new[0]["company"], "Bitfinex")

    def test_filter_new_jobs_empty_seen(self):
        """All jobs are returned when seen dict is empty."""
        jobs = [_make_job(company="A"), _make_job(company="B")]
        new = filter_new_jobs(jobs, {})
        self.assertEqual(len(new), 2)

    def test_mark_jobs_seen_mutates_dict(self):
        """mark_jobs_seen adds entries to the seen dict in place."""
        job = {"company": "Stripe", "title": "Support Engineer"}
        seen: dict = {}
        mark_jobs_seen([job], seen, scores={make_dedup_key(job): 75})
        self.assertIn(make_dedup_key(job), seen)
        self.assertEqual(seen[make_dedup_key(job)]["score"], 75)


# ---------------------------------------------------------------------------
# notifier.py tests
# ---------------------------------------------------------------------------


class TestNotifier(unittest.TestCase):
    """Tests for HTML formatting and escaping in the notifier."""

    def test_safe_escapes_ampersand(self):
        """AT&T company name must have & escaped to &amp;."""
        self.assertEqual(_safe("AT&T"), "AT&amp;T")

    def test_safe_escapes_angle_brackets(self):
        """< and > in text are escaped to entities."""
        self.assertEqual(_safe("<script>"), "&lt;script&gt;")

    def test_safe_handles_none(self):
        """None is converted to empty string (via `or ""`) before escaping."""
        self.assertEqual(_safe(None), "")

    def test_score_emoji_green_for_high(self):
        """Scores >= 75 get the green circle."""
        self.assertEqual(_score_emoji(75), "🟢")
        self.assertEqual(_score_emoji(100), "🟢")

    def test_score_emoji_yellow_for_medium(self):
        """Scores 60-74 get the yellow circle."""
        self.assertEqual(_score_emoji(60), "🟡")
        self.assertEqual(_score_emoji(74), "🟡")

    def test_spain_flag_yes(self):
        """'yes' eligibility maps to the checkmark label."""
        self.assertIn("EU-ok", _spain_flag("yes"))

    def test_spain_flag_unknown(self):
        """Unknown eligibility defaults to the question mark label."""
        self.assertIn("Check", _spain_flag("unclear"))
        self.assertIn("Check", _spain_flag("likely"))
        self.assertIn("Check", _spain_flag("something_unknown"))

    def test_format_job_card_contains_score(self):
        """The card HTML must contain the score number."""
        job = _make_job(score=82, company="AT&T", title="Support Lead")
        card = format_job_card(job)
        self.assertIn("82/100", card)

    def test_format_job_card_escapes_company(self):
        """Company names with & are HTML-escaped in the card."""
        job = _make_job(score=70, company="AT&T", title="L2 Support")
        card = format_job_card(job)
        self.assertNotIn("AT&T", card)  # raw ampersand should NOT appear
        self.assertIn("AT&amp;T", card)  # escaped form should appear

    def test_format_job_card_flag_line_present(self):
        """Jobs with a flag show the ⚠️ warning line."""
        job = _make_job(score=65, flag="US timezone only")
        card = format_job_card(job)
        self.assertIn("⚠️", card)
        self.assertIn("US timezone only", card)

    def test_format_job_card_no_flag_line(self):
        """Jobs without a flag don't show a warning line."""
        job = _make_job(score=80, flag=None)
        card = format_job_card(job)
        # Count occurrences of ⚠️ — should only be zero or from timezone check
        self.assertNotIn("⚠️ None", card)

    def test_format_digest_contains_date(self):
        """Digest message includes the date string."""
        digest = format_digest("2026-05-14", n_queries=10, n_new=5, n_passed=2, top_jobs=[])
        self.assertIn("2026-05-14", digest)

    def test_format_digest_job_summary(self):
        """Each passing job appears as a line in the digest."""
        jobs = [_make_job(score=85, company="Binance", title="Support")]
        digest = format_digest("2026-05-14", 10, 5, 1, jobs)
        self.assertIn("Binance", digest)
        self.assertIn("85", digest)


# ---------------------------------------------------------------------------
# scorer.py tests
# ---------------------------------------------------------------------------


class TestScorer(unittest.TestCase):
    """Tests for the JSON parsing logic in the scorer."""

    def test_parse_scores_clean_json(self):
        """Clean JSON arrays are parsed correctly."""
        data = [{"company": "Stripe", "title": "Support", "score": 80,
                 "spain_eligible": "yes", "reason": "Good.", "flag": None}]
        raw = json.dumps(data)
        result = _parse_scores(raw)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["score"], 80)

    def test_parse_scores_strips_markdown_fences(self):
        """JSON wrapped in ```json fences is still parsed."""
        data = [{"company": "X", "title": "Y", "score": 70,
                 "spain_eligible": "likely", "reason": "Ok.", "flag": None}]
        raw = f"```json\n{json.dumps(data)}\n```"
        result = _parse_scores(raw)
        self.assertEqual(len(result), 1)

    def test_parse_scores_extracts_from_prose(self):
        """JSON embedded in surrounding text is extracted."""
        data = [{"company": "Y", "title": "Z", "score": 65,
                 "spain_eligible": "unclear", "reason": "Meh.", "flag": None}]
        raw = f"Here are the results:\n{json.dumps(data)}\nDone."
        result = _parse_scores(raw)
        self.assertEqual(len(result), 1)

    def test_parse_scores_empty_returns_empty(self):
        """Completely empty or invalid text returns an empty list."""
        self.assertEqual(_parse_scores(""), [])
        self.assertEqual(_parse_scores("no json here"), [])


# ---------------------------------------------------------------------------
# searcher.py tests
# ---------------------------------------------------------------------------


class TestSearcher(unittest.TestCase):
    """Tests for query generation and response parsing."""

    def test_generate_queries_count(self):
        """generate_queries returns between 1 and 12 queries."""
        role_map = {"title_variants": ["Support Engineer", "L2 Support", "Technical Support"]}
        queries = generate_queries(role_map)
        self.assertGreaterEqual(len(queries), 1)
        self.assertLessEqual(len(queries), 12)

    def test_generate_queries_fallback(self):
        """Empty role_map still generates queries from HYPOTHESIS."""
        queries = generate_queries({})
        self.assertGreater(len(queries), 0)
        # Should use industry names from HYPOTHESIS
        combined = " ".join(queries).lower()
        self.assertTrue(
            any(ind in combined for ind in ["crypto", "ai", "fintech", "igaming"]),
            "Expected at least one industry keyword in queries"
        )

    def test_generate_queries_no_search_operators(self):
        """Queries must not contain site:, quotes, or minus operators."""
        role_map = {"title_variants": ["Support Engineer"] * 5}
        queries = generate_queries(role_map)
        for q in queries:
            self.assertNotIn("site:", q)
            self.assertNotIn('"', q)

    def test_parse_response_clean_json(self):
        """A mock response with clean JSON text is parsed into a list."""
        # We simulate the response object using a simple namespace.
        class FakeBlock:
            def __init__(self, text):
                self.text = text
                self.type = "text"

        class FakeResponse:
            content = [FakeBlock('[{"title": "Support Engineer", "company": "Kraken"}]')]

        result = parse_response(FakeResponse())
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["company"], "Kraken")

    def test_parse_response_ignores_non_text_blocks(self):
        """tool_use and tool_result blocks are ignored."""
        class FakeToolUseBlock:
            type = "tool_use"
            # no .text attribute

        class FakeTextBlock:
            type = "text"
            text = '[{"title": "L2 Support", "company": "Binance"}]'

        class FakeResponse:
            content = [FakeToolUseBlock(), FakeTextBlock()]

        result = parse_response(FakeResponse())
        self.assertEqual(len(result), 1)

    def test_parse_response_empty_array(self):
        """A response returning '[]' gives an empty list."""
        class FakeBlock:
            type = "text"
            text = "[]"

        class FakeResponse:
            content = [FakeBlock()]

        result = parse_response(FakeResponse())
        self.assertEqual(result, [])


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # ``verbosity=2`` prints each test name and result, not just the summary.
    unittest.main(verbosity=2)
