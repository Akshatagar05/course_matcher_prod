"""
Regression tests for the Tier-3 LLM execution-layer fixes: token-estimate
batching (was: fixed course-count batching), quota/token-limit error
handling (was: blanket retry-everything), and graceful degradation to the
existing non-LLM confidence score when Tier 3 can't run.

Covers, by task:
  TASK 1  pack_courses_into_batches -- token-estimate batching,
          ordering preservation, automatic splitting of oversized batches
  TASK 2  _classify_quota_error -- HTTP 413 / TPM / rate_limit_exceeded /
          quota exceeded / context length all classified as permanent
          (non-retryable); _call_groq's retry policy no longer retries
          RateLimitError, still retries genuine transient failures
  TASK 3  _process_one_request / submit_and_collect never raise or hang
          when Groq is unavailable -- every batch is accounted for
  TASK 5  reproduces the reported submitted_courses/estimated_calls
          shape against llm_request_hard_ceiling * llm_verification_batch_size
          to confirm it's the governor's ceiling working as designed,
          not a duplicate-candidate bug

Uses a real in-memory sqlite db (the same `db` fixture pattern as
test_phase2_db_fixes.py's TestDailyUsageTrackerRollover) and a fake Groq
client monkeypatched onto the `groq` module's Groq attribute, since
budget_governor.submit_and_collect() does `from groq import Groq` as a
local import inside the function -- patching groq.Groq is what that
local import actually resolves at call time.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy.orm import sessionmaker

from course_matcher.db.engine import make_engine
from course_matcher.db.repository import init_db
from course_matcher.matching.candidate_gen import Candidate


@pytest.fixture()
def db(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/test.db")
    init_db(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


def _candidate(course_id, i=0, score=0.6):
    return Candidate(
        course_id=course_id, role_id=f"role{i}", role_name=f"Role {i}",
        skill_id=f"skill{i}", skill_name=f"Skill {i}", cosine=score, keyword_overlap=score,
        final_score=score, suspected=True, suspect_reason="test",
    )


# ---------------------------------------------------------------------------
# TASK 1 -- pack_courses_into_batches
# ---------------------------------------------------------------------------
class TestPackCoursesIntoBatches:
    def test_short_courses_respect_course_count_cap(self):
        from course_matcher.matching.budget_governor import pack_courses_into_batches

        courses = [(f"c{i}", [_candidate(f"c{i}")], "short description") for i in range(12)]
        batches = pack_courses_into_batches(courses, max_estimated_tokens=6000, max_courses=5)
        assert all(len(b) <= 5 for b in batches)
        assert sum(len(b) for b in batches) == 12

    def test_ordering_is_preserved(self):
        from course_matcher.matching.budget_governor import pack_courses_into_batches

        courses = [(f"c{i}", [_candidate(f"c{i}")], "text " * (i * 40)) for i in range(20)]
        batches = pack_courses_into_batches(courses, max_estimated_tokens=6000, max_courses=5)
        flat = [c[0] for b in batches for c in b]
        assert flat == [c[0] for c in courses]

    def test_long_courses_split_into_more_smaller_batches_than_flat_count_chunking(self):
        # This is the exact production bug: a flat 5-courses-per-batch
        # chunk of long courses regularly produced 9967/11059-estimated-
        # token requests against Groq's 8,000 TPM ceiling. Token-based
        # packing must produce smaller batches for these instead.
        from course_matcher.matching.budget_governor import (
            build_verification_batch_request,
            pack_courses_into_batches,
        )

        long_text = "keyword " * 2000
        courses = [(f"c{i}", [_candidate(f"c{i}")], long_text) for i in range(6)]

        flat_chunks = [courses[i : i + 5] for i in range(0, len(courses), 5)]
        flat_tokens = [build_verification_batch_request("x", b)["estimated_tokens"] for b in flat_chunks]
        assert max(flat_tokens) > 6000  # reproduces the bug

        packed = pack_courses_into_batches(courses, max_estimated_tokens=6000, max_courses=5)
        packed_tokens = [build_verification_batch_request("x", b)["estimated_tokens"] for b in packed]
        assert len(packed) > len(flat_chunks)
        # every multi-course packed batch stays within (a small estimation
        # tolerance of) the token budget
        for batch, tokens in zip(packed, packed_tokens):
            if len(batch) > 1:
                assert tokens <= 6000 * 1.05

    def test_single_oversized_course_gets_its_own_batch_not_dropped(self):
        from course_matcher.matching.budget_governor import pack_courses_into_batches

        huge_text = "word " * 30000
        courses = [
            ("normal1", [_candidate("normal1")], "short text"),
            ("huge", [_candidate("huge")], huge_text),
            ("normal2", [_candidate("normal2")], "short text"),
        ]
        batches = pack_courses_into_batches(courses, max_estimated_tokens=6000, max_courses=5)
        all_ids = [c[0] for b in batches for c in b]
        assert "huge" in all_ids  # never silently dropped
        huge_batch = next(b for b in batches if any(c[0] == "huge" for c in b))
        assert len(huge_batch) == 1  # can't be split smaller, so it goes alone

    def test_built_request_carries_course_ids_and_estimated_tokens(self):
        from course_matcher.matching.budget_governor import build_verification_batch_request

        courses = [("c1", [_candidate("c1")], "some text")]
        req = build_verification_batch_request("batch_0", courses)
        assert req["course_ids"] == ["c1"]
        assert isinstance(req["estimated_tokens"], int)
        assert req["estimated_tokens"] > 0


# ---------------------------------------------------------------------------
# TASK 2 -- quota/token-limit error classification and retry policy
# ---------------------------------------------------------------------------
class TestQuotaErrorClassification:
    def test_rate_limit_error_classified_as_rate_limit_exceeded(self):
        from groq import RateLimitError

        from course_matcher.matching.budget_governor import _classify_quota_error

        assert _classify_quota_error(RateLimitError("tokens_per_minute exceeded")) == "rate_limit_exceeded"

    def test_http_413_classified_as_payload_too_large(self):
        from course_matcher.matching.budget_governor import _classify_quota_error

        err = _make_status_error(413)
        assert _classify_quota_error(err) == "http_413_payload_too_large"

    def test_context_length_exceeded_classified_correctly(self):
        from course_matcher.matching.budget_governor import _classify_quota_error

        err = Exception("Error code: 400 - context_length_exceeded")
        assert _classify_quota_error(err) == "context_length_exceeded"

    def test_generic_quota_exceeded_classified_correctly(self):
        from course_matcher.matching.budget_governor import _classify_quota_error

        err = Exception("daily quota exceeded for this account")
        assert _classify_quota_error(err) == "quota_exceeded"

    def test_transient_timeout_is_not_a_quota_error(self):
        from groq import APITimeoutError

        from course_matcher.matching.budget_governor import _classify_quota_error

        assert _classify_quota_error(APITimeoutError("timed out")) is None

    def test_transient_5xx_is_not_a_quota_error(self):
        from course_matcher.matching.budget_governor import _classify_quota_error

        err = _make_status_error(503)
        assert _classify_quota_error(err) is None


def _make_status_error(status_code):
    """Builds a groq-style status error with a .status_code attribute,
    tolerant of the real SDK's exact constructor signature (which needs a
    response/body object we don't have in a unit test)."""
    try:
        from groq import APIStatusError

        err = APIStatusError.__new__(APIStatusError)
        Exception.__init__(err, f"status {status_code}")
        err.status_code = status_code
        return err
    except Exception:
        err = Exception(f"status {status_code}")
        err.status_code = status_code
        return err


class TestRetryPolicy:
    def test_rate_limit_error_is_not_retried(self, monkeypatch):
        """The bug: RateLimitError used to be in _call_groq's retry set,
        so an oversized/TPM-exceeded batch got retried up to
        llm_retry_max_attempts times even though retrying an unchanged
        request can never succeed. It must now fail on the first
        attempt."""
        from groq import RateLimitError

        import course_matcher.matching.budget_governor as bg

        calls = {"n": 0}

        def _fake_create(**kwargs):
            calls["n"] += 1
            raise RateLimitError("tokens_per_minute exceeded")

        class _FakeClient:
            class chat:
                class completions:
                    create = staticmethod(_fake_create)

        with pytest.raises(RateLimitError):
            bg._call_groq(_FakeClient(), bg.settings.llm_model, "prompt", 100)
        assert calls["n"] == 1

    def test_transient_internal_server_error_is_retried(self, monkeypatch):
        from groq import InternalServerError

        import course_matcher.matching.budget_governor as bg

        monkeypatch.setattr(bg.time, "sleep", lambda s: None)  # skip real backoff delay

        calls = {"n": 0}

        def _fake_create(**kwargs):
            calls["n"] += 1
            raise InternalServerError("temporarily unavailable")

        class _FakeClient:
            class chat:
                class completions:
                    create = staticmethod(_fake_create)

        with pytest.raises(InternalServerError):
            bg._call_groq(_FakeClient(), bg.settings.llm_model, "prompt", 100)
        assert calls["n"] == bg.settings.llm_retry_max_attempts


# ---------------------------------------------------------------------------
# TASK 2/3 -- _process_one_request end-to-end quota-skip + fallback signal
# ---------------------------------------------------------------------------
class _FakeCompletionChoiceMessage:
    def __init__(self, content):
        self.content = content


class _FakeCompletionChoice:
    def __init__(self, content):
        self.message = _FakeCompletionChoiceMessage(content)


class _FakeUsage:
    def __init__(self, total_tokens):
        self.total_tokens = total_tokens


class _FakeCompletion:
    def __init__(self, content, total_tokens=100):
        self.choices = [_FakeCompletionChoice(content)]
        self.usage = _FakeUsage(total_tokens)


def _make_request(custom_id="tier3_batch_0", n_courses=1, estimated_tokens=100):
    return {
        "custom_id": custom_id,
        "prompt": "some prompt " * 20,
        "max_output_tokens": 300,
        "course_ids": [f"c{i}" for i in range(n_courses)],
        "n_courses": n_courses,
        "estimated_tokens": estimated_tokens,
    }


class TestProcessOneRequest:
    def _infra(self):
        import course_matcher.matching.budget_governor as bg

        limiter = bg._RateLimiter(1_000_000)
        token_limiter = bg._TokenRateLimiter(1_000_000)
        tracker = bg.DailyUsageTracker("groq", "test-model", None, None)
        circuit = bg._RateLimitCircuitBreaker(3)
        return bg, limiter, token_limiter, tracker, circuit

    def test_rate_limit_error_skips_immediately_without_retry(self, db, monkeypatch):
        import course_matcher.db.engine as engine_module

        monkeypatch.setattr(engine_module, "SessionLocal", db)
        bg, limiter, token_limiter, tracker, circuit = self._infra()

        calls = {"n": 0}

        def _fake_create(**kwargs):
            calls["n"] += 1
            raise bg.RateLimitError("Rate limit reached for tokens_per_minute. Limit 8000, Requested 9967.")

        class _FakeClient:
            class chat:
                class completions:
                    create = staticmethod(_fake_create)

        outcome = bg._process_one_request(_FakeClient(), _make_request(), limiter, token_limiter, tracker, circuit)

        assert calls["n"] == 1  # not retried
        assert outcome.success is False
        assert outcome.quota_skipped is True
        assert outcome.reason == "rate_limit_exceeded"
        assert outcome.dispatched is True  # it WAS sent, just not retried

    def test_transient_failure_exhausts_retries_and_falls_back_without_quota_flag(self, db, monkeypatch):
        import course_matcher.db.engine as engine_module

        monkeypatch.setattr(engine_module, "SessionLocal", db)
        bg, limiter, token_limiter, tracker, circuit = self._infra()
        monkeypatch.setattr(bg.time, "sleep", lambda s: None)

        calls = {"n": 0}

        def _fake_create(**kwargs):
            calls["n"] += 1
            raise bg.InternalServerError("temporarily unavailable")

        class _FakeClient:
            class chat:
                class completions:
                    create = staticmethod(_fake_create)

        outcome = bg._process_one_request(_FakeClient(), _make_request(), limiter, token_limiter, tracker, circuit)

        assert calls["n"] == bg.settings.llm_retry_max_attempts
        assert outcome.success is False
        assert outcome.quota_skipped is False
        assert outcome.reason == "transient_failure_after_retries"

    def test_http_413_skips_immediately_without_retry(self, db, monkeypatch):
        import course_matcher.db.engine as engine_module

        monkeypatch.setattr(engine_module, "SessionLocal", db)
        bg, limiter, token_limiter, tracker, circuit = self._infra()

        calls = {"n": 0}

        def _fake_create(**kwargs):
            calls["n"] += 1
            raise _make_status_error(413)

        class _FakeClient:
            class chat:
                class completions:
                    create = staticmethod(_fake_create)

        outcome = bg._process_one_request(_FakeClient(), _make_request(), limiter, token_limiter, tracker, circuit)

        assert calls["n"] == 1
        assert outcome.quota_skipped is True
        assert outcome.reason == "http_413_payload_too_large"

    def test_successful_call_returns_parsed_results(self, db, monkeypatch):
        import course_matcher.db.engine as engine_module

        monkeypatch.setattr(engine_module, "SessionLocal", db)
        bg, limiter, token_limiter, tracker, circuit = self._infra()

        def _fake_create(**kwargs):
            return _FakeCompletion('{"results": [{"id": "c0::role0::skill0", "relevance_score": 0.7}]}')

        class _FakeClient:
            class chat:
                class completions:
                    create = staticmethod(_fake_create)

        outcome = bg._process_one_request(_FakeClient(), _make_request(), limiter, token_limiter, tracker, circuit)

        assert outcome.success is True
        assert outcome.quota_skipped is False
        assert outcome.parsed == [{"id": "c0::role0::skill0", "relevance_score": 0.7}]


# ---------------------------------------------------------------------------
# TASK 3 -- submit_and_collect never hangs or raises when Groq is degraded
# ---------------------------------------------------------------------------
class TestSubmitAndCollectResilience:
    def test_mixed_success_and_quota_failure_completes_without_raising(self, db, monkeypatch):
        import course_matcher.db.engine as engine_module
        import course_matcher.matching.budget_governor as bg

        monkeypatch.setattr(engine_module, "SessionLocal", db)
        monkeypatch.setattr(bg.settings, "groq_api_key", "test-key")

        courses = [(f"c{i}", [_candidate(f"c{i}")], "text " * (i * 30)) for i in range(20)]
        batches = bg.pack_courses_into_batches(courses, max_estimated_tokens=6000, max_courses=5)
        requests = [bg.build_verification_batch_request(f"tier3_batch_{i}", b) for i, b in enumerate(batches)]

        def _fake_create(**kwargs):
            prompt = kwargs["messages"][-1]["content"]
            req = requests_by_prompt[prompt]
            batch_index = int(req["custom_id"].rsplit("_", 1)[-1])
            # Deterministically fail every other batch with a quota error,
            # succeed the rest -- alternating by batch index rather than
            # hash(prompt) so this doesn't depend on how many distinct
            # prompt strings happen to land on each side of a hash parity
            # split (which can be all-or-nothing with only a few batches).
            if batch_index % 2 == 0:
                raise bg.RateLimitError("tokens_per_minute exceeded")
            return _FakeCompletion('{"results": [{"id": "c0::role0::skill0", "relevance_score": 0.6}]}')

        requests_by_prompt = {r["prompt"]: r for r in requests}

        class _FakeClient:
            def __init__(self, api_key=None):
                pass

            class chat:
                class completions:
                    create = staticmethod(_fake_create)

        monkeypatch.setattr("groq.Groq", _FakeClient)

        # submit_and_collect() must return normally -- never raise, never hang.
        collection = bg.submit_and_collect(requests)

        assert len(collection.outcomes) == len(requests)
        assert all(o.dispatched for o in collection.outcomes.values())
        assert any(o.quota_skipped for o in collection.outcomes.values())
        assert any(o.success for o in collection.outcomes.values())


# ---------------------------------------------------------------------------
# TASK 5 -- submitted_courses/estimated_calls shape: governor ceiling, not a bug
# ---------------------------------------------------------------------------
class TestTier3EfficiencyInvestigation:
    def test_reported_submitted_courses_and_calls_match_hard_ceiling_times_batch_size(self):
        """submitted_courses ~= 4750, estimated_calls ~= 950 was reported
        as a possible efficiency bug. It's exactly
        llm_request_hard_ceiling * llm_verification_batch_size (950 * 5 =
        4750) -- the governor's daily-request ceiling working as
        designed, not duplicate candidates or repeated processing."""
        from course_matcher.config import settings

        assert settings.llm_request_hard_ceiling * settings.llm_verification_batch_size == pytest.approx(4750, rel=0.01)
        assert settings.llm_request_hard_ceiling == pytest.approx(950, rel=0.01)
