"""
Regression tests for the Phase 2 fixes that need a real (in-memory/temp)
database session: CG-2, DQ-1, DB-2, plus the alerting module (ARCH-2) and
E-2's embedder retry/fallback behavior.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

from course_matcher.db import repository as repo
from course_matcher.db.engine import make_engine
from course_matcher.db.models import Course
from course_matcher.db.repository import init_db
from course_matcher.domain.models import CourseIn


@pytest.fixture()
def db(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path}/test.db")
    init_db(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def _scope(session_factory):
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _course(course_id, title="A Course", provider=None, rating=None, instructors=None):
    return CourseIn(
        course_id=course_id, source="coursera", source_type="aggregator",
        title=title, description="", tags=[], provider=provider, rating=rating,
        instructors=instructors,
    )


# ---------------------------------------------------------------------------
# CG-2 -- single-pass load_all_and_stale_courses
# ---------------------------------------------------------------------------
class TestSinglePassCourseLoading:
    def test_returns_all_courses_and_correct_stale_subset(self, db):
        with _scope(db) as session:
            repo.upsert_courses(session, [_course("c1"), _course("c2")])

        with _scope(db) as session:
            all_courses, stale = repo.load_all_and_stale_courses(session, "v1")
        assert {c.course_id for c in all_courses} == {"c1", "c2"}
        # Never matched against v1 before -- both are stale.
        assert {c.course_id for c in stale} == {"c1", "c2"}

    def test_get_courses_needing_match_still_works_as_a_thin_wrapper(self, db):
        """Backward compatibility: the old function name/signature must
        still work for any external caller, even though run_pipeline
        itself no longer calls it directly."""
        with _scope(db) as session:
            repo.upsert_courses(session, [_course("c1")])
        with _scope(db) as session:
            stale = repo.get_courses_needing_match(session, "v1")
        assert [c.course_id for c in stale] == ["c1"]

    def test_course_matched_against_current_version_is_not_stale(self, db):
        with _scope(db) as session:
            repo.upsert_courses(session, [_course("c1")])
        with _scope(db) as session:
            row = session.query(Course).filter_by(course_id="c1").one()
            row.last_matched_content_hash = row.content_hash
            row.last_matched_taxonomy_version = "v1"

        with _scope(db) as session:
            all_courses, stale = repo.load_all_and_stale_courses(session, "v1")
        assert len(all_courses) == 1
        assert stale == []

    def test_single_query_produces_same_result_as_two_separate_loads_did(self, db):
        """Equivalence check against the old (pre-CG-2) two-call
        approach: load_courses() + get_courses_needing_match() should be
        interchangeable with one load_all_and_stale_courses() call."""
        with _scope(db) as session:
            repo.upsert_courses(session, [_course("c1"), _course("c2"), _course("c3")])
        with _scope(db) as session:
            row = session.query(Course).filter_by(course_id="c2").one()
            row.last_matched_content_hash = row.content_hash
            row.last_matched_taxonomy_version = "v1"

        with _scope(db) as session:
            all_courses, stale = repo.load_all_and_stale_courses(session, "v1")
        with _scope(db) as session:
            all_courses_old_style = repo.load_courses(session)
            stale_old_style = repo.get_courses_needing_match(session, "v1")

        assert {c.course_id for c in all_courses} == {c.course_id for c in all_courses_old_style}
        assert {c.course_id for c in stale} == {c.course_id for c in stale_old_style}
        assert {c.course_id for c in stale} == {"c1", "c3"}


# ---------------------------------------------------------------------------
# DQ-1 -- duplicate course detection and flagging
# ---------------------------------------------------------------------------
class TestDuplicateCourseDetection:
    def test_exact_title_and_provider_match_flags_duplicates(self, db):
        """The confirmed real case: 'Google Data Analytics' x5 regional
        mirrors -- same title, same provider, different course_ids."""
        with _scope(db) as session:
            repo.upsert_courses(session, [
                _course("c1", title="Google Data Analytics", provider="Google", rating=4.5),
                _course("c2", title="Google Data Analytics", provider="Google"),
                _course("c3", title="Google Data Analytics", provider="Google"),
            ])

        with _scope(db) as session:
            flagged = repo.detect_and_flag_duplicates(session)
        assert flagged == 2

        with _scope(db) as session:
            rows = {r.course_id: r for r in session.query(Course).all()}
        # The row with the most complete metadata (rating populated) is
        # kept as canonical.
        assert rows["c1"].is_duplicate is False
        assert rows["c1"].duplicate_of_course_id is None
        assert rows["c2"].is_duplicate is True
        assert rows["c2"].duplicate_of_course_id == "c1"
        assert rows["c3"].is_duplicate is True
        assert rows["c3"].duplicate_of_course_id == "c1"

    def test_title_normalization_ignores_case_and_punctuation(self, db):
        with _scope(db) as session:
            repo.upsert_courses(session, [
                _course("c1", title="Intro to Python!", provider="Acme"),
                _course("c2", title="  intro   to python  ", provider="acme"),
            ])
        with _scope(db) as session:
            flagged = repo.detect_and_flag_duplicates(session)
        assert flagged == 1

    def test_different_titles_are_not_flagged(self, db):
        with _scope(db) as session:
            repo.upsert_courses(session, [
                _course("c1", title="Python for Beginners", provider="Acme"),
                _course("c2", title="Advanced Kubernetes", provider="Acme"),
            ])
        with _scope(db) as session:
            flagged = repo.detect_and_flag_duplicates(session)
        assert flagged == 0

    def test_same_title_different_provider_is_not_flagged(self, db):
        """Same title alone isn't enough -- provider must also match, so
        two genuinely different courses that happen to share a generic
        title (e.g. 'Introduction to Python' from two different
        bootcamps) aren't incorrectly merged."""
        with _scope(db) as session:
            repo.upsert_courses(session, [
                _course("c1", title="Introduction to Python", provider="Bootcamp A"),
                _course("c2", title="Introduction to Python", provider="Bootcamp B"),
            ])
        with _scope(db) as session:
            flagged = repo.detect_and_flag_duplicates(session)
        assert flagged == 0

    def test_rerun_is_idempotent_and_self_heals_removed_duplicates(self, db):
        """Re-running after a title changes must un-flag a course that's
        no longer actually a duplicate of anything."""
        with _scope(db) as session:
            repo.upsert_courses(session, [
                _course("c1", title="Same Title", provider="Acme"),
                _course("c2", title="Same Title", provider="Acme"),
            ])
        with _scope(db) as session:
            assert repo.detect_and_flag_duplicates(session) == 1

        with _scope(db) as session:
            row = session.query(Course).filter_by(course_id="c2").one()
            row.title = "Now A Totally Different Title"

        with _scope(db) as session:
            repo.detect_and_flag_duplicates(session)
        with _scope(db) as session:
            row = session.query(Course).filter_by(course_id="c2").one()
        assert row.is_duplicate is False
        assert row.duplicate_of_course_id is None

    def test_ranking_excludes_flagged_duplicates_from_candidate_consideration(self, db):
        """The whole point of DQ-1: a course flagged is_duplicate=True
        must not occupy a recommendation slot."""
        from course_matcher.config import settings
        from course_matcher.ranking.scoring import build_top5

        with _scope(db) as session:
            repo.upsert_courses(session, [
                _course("c1", title="Google Data Analytics", provider="Google", rating=4.9),
                _course("c2", title="Google Data Analytics", provider="Google"),
            ])
            repo.detect_and_flag_duplicates(session)
            all_courses, _ = repo.load_all_and_stale_courses(session, "v1")

        courses_by_id = {c.course_id: c for c in all_courses}
        assert courses_by_id["c2"].is_duplicate is True

        rows = [
            {
                "course_id": "c2", "role_id": "r1", "role_name": "Role",
                "skill_id": "s1", "skill_name": "Skill",
                "relevance_score": settings.min_relevance_floor + 0.1,
                "method": "embedding", "taxonomy_version": "v1",
            }
        ]
        ranked, gaps = build_top5(rows, courses_by_id, {}, {}, {})
        # The only candidate row is for the flagged duplicate -- it must
        # be excluded, surfacing a coverage gap rather than a padded slot.
        assert ranked == []
        assert gaps == [("r1", "Role", "s1", "Skill")]


# ---------------------------------------------------------------------------
# DB-2 -- redundant/mismatched indexing
# ---------------------------------------------------------------------------
class TestIndexing:
    def test_course_id_has_no_redundant_standalone_index(self, db):
        """DB-2 fix: the standalone index=True on Course.course_id was
        redundant with the UniqueConstraint (which already creates its
        own unique index) -- only the unique-constraint-backed index
        should exist now, not two separate index structures over the
        same column."""
        engine = db.kw["bind"]
        inspector = inspect(engine)
        indexes = inspector.get_indexes("courses")
        unique_constraints = inspector.get_unique_constraints("courses")

        course_id_indexes = [ix for ix in indexes if ix["column_names"] == ["course_id"]]
        # No plain (non-unique-constraint-backed) index on course_id alone.
        assert course_id_indexes == []
        # The unique constraint itself still exists (identity is still enforced).
        assert any(uc["column_names"] == ["course_id"] for uc in unique_constraints)

    def test_mapping_row_index_matches_actual_query_pattern(self, db):
        """DB-2 fix: replaced the (role_id, skill_id) index -- which
        nothing actually queried by -- with one matching
        load_mapping_rows' real filter+sort pattern:
        (taxonomy_version, role_name, skill_name)."""
        engine = db.kw["bind"]
        inspector = inspect(engine)
        indexes = {ix["name"]: ix["column_names"] for ix in inspector.get_indexes("mapping_rows")}
        assert "ix_mapping_taxonomy_role_skill_name" in indexes
        assert indexes["ix_mapping_taxonomy_role_skill_name"] == ["taxonomy_version", "role_name", "skill_name"]
        assert "ix_mapping_role_skill" not in indexes


# ---------------------------------------------------------------------------
# BL-1 -- DailyUsageTracker UTC day rollover
# ---------------------------------------------------------------------------
class TestDailyUsageTrackerRollover:
    def test_rollover_resets_counters_for_the_new_day(self, db, monkeypatch):
        from datetime import datetime, timezone

        # DailyUsageTracker.__init__ / _maybe_rollover_locked go through
        # db.engine.session_scope(), which constructs sessions from the
        # module-level SessionLocal in db.engine -- patch that directly
        # so this tracker reads/writes the test database instead of the
        # real one.
        import course_matcher.db.engine as engine_module
        from course_matcher.matching.budget_governor import DailyUsageTracker

        monkeypatch.setattr(engine_module, "SessionLocal", db)

        fixed_day_one = datetime(2026, 1, 1, 23, 59, tzinfo=timezone.utc)

        class _FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_day_one

        monkeypatch.setattr("course_matcher.matching.budget_governor.datetime", _FrozenDatetime)
        tracker = DailyUsageTracker(daily_limit=10, daily_token_limit=None, provider="groq", model="test-model")
        tracker.record_call(tokens=5)
        assert tracker.used_today == 1

        # Cross midnight -- BL-1's exact bug: without rollover handling,
        # a tracker constructed before midnight kept writing to
        # yesterday's bucket indefinitely.
        fixed_day_two = datetime(2026, 1, 2, 0, 5, tzinfo=timezone.utc)

        class _FrozenDatetimeDayTwo(datetime):
            @classmethod
            def now(cls, tz=None):
                return fixed_day_two

        monkeypatch.setattr("course_matcher.matching.budget_governor.datetime", _FrozenDatetimeDayTwo)
        # A fresh day's counter should read 0 (nothing used yet today),
        # not the previous day's count of 1.
        assert tracker.used_today == 0
        tracker.record_call(tokens=3)
        assert tracker.used_today == 1


# ---------------------------------------------------------------------------
# ARCH-2 -- alerting module
# ---------------------------------------------------------------------------
class TestAlerting:
    def test_send_alert_does_not_raise_without_webhook_configured(self):
        """The real bug caught during Phase 2 test-writing: send_alert()
        used to pass extra={"message": ...} to the logging module, which
        raises KeyError('Attempt to overwrite "message" in LogRecord')
        because `message` is a reserved LogRecord attribute. This must
        not raise, with or without a webhook configured."""
        from course_matcher.alerting import send_alert

        send_alert("test_event", "a test alert message", severity="warning", extra_field=123)
        send_alert("test_event_info", "info level", severity="info")
        send_alert("test_event_error", "error level", severity="error")

    def test_send_alert_posts_to_configured_webhook(self, monkeypatch):
        import json

        from course_matcher import alerting
        from course_matcher.config import settings

        captured = {}

        class _FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def _fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResponse()

        monkeypatch.setattr(settings, "alert_webhook_url", "https://example.com/webhook")
        monkeypatch.setattr(alerting.urllib.request, "urlopen", _fake_urlopen)

        alerting.send_alert("coverage_gaps_found", "3 gaps", severity="warning", coverage_gaps_found=3)

        assert captured["url"] == "https://example.com/webhook"
        assert captured["body"]["event"] == "coverage_gaps_found"
        assert captured["body"]["coverage_gaps_found"] == 3

    def test_webhook_delivery_failure_does_not_raise(self, monkeypatch):
        """Alerting must never be able to crash the run it's reporting on."""
        from course_matcher import alerting
        from course_matcher.config import settings

        def _raise(*a, **kw):
            raise OSError("connection refused")

        monkeypatch.setattr(settings, "alert_webhook_url", "https://example.com/webhook")
        monkeypatch.setattr(alerting.urllib.request, "urlopen", _raise)

        alerting.send_alert("test_event", "test", severity="warning")  # must not raise
