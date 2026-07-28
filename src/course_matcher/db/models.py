"""
ORM tables. Column choices map directly back to the schemas in the
architecture doc (raw store / canonical courses / taxonomy / mapping table
/ recommendations) -- this is that design, actually persisted.

Unique constraints matter more than they look like they do: they're what
make `upsert` actually idempotent instead of accumulating duplicate rows
every time a course is re-ingested or re-matched.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class TaxonomyNode(Base):
    __tablename__ = "taxonomy_nodes"
    __table_args__ = (UniqueConstraint("role_id", "skill_id", "taxonomy_version", name="uq_taxonomy_node"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    role_id: Mapped[str] = mapped_column(String(64), index=True)
    role_name: Mapped[str] = mapped_column(String(128))
    skill_id: Mapped[str] = mapped_column(String(64), index=True)
    skill_name: Mapped[str] = mapped_column(String(128))
    other_skills: Mapped[str] = mapped_column(Text, default="")  # semicolon-joined
    # RM-1: explicit skill-category override (e.g. "infra_tooling",
    # "ai_product"); nullable, since most existing/ingested rows won't
    # have one and fall back to the heuristic classifier at the domain
    # layer (see TaxonomyNodeIn.effective_category). New column on an
    # existing DB file self-heals via _sync_missing_columns below.
    skill_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    taxonomy_version: Mapped[str] = mapped_column(String(32), index=True, default="v1")
    proficiency: Mapped[str | None] = mapped_column(String(32), nullable=True)
    reason: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Course(Base):
    __tablename__ = "courses"
    __table_args__ = (UniqueConstraint("course_id", name="uq_course_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    # DB-2 fix: course_id used to have BOTH index=True and the
    # UniqueConstraint("course_id") below -- two redundant index
    # structures over the same single column (a UNIQUE constraint
    # already creates its own index on every backend this project
    # targets, SQLite and Postgres alike). Dropped the standalone
    # index=True; the unique index from the constraint still covers
    # every lookup this column needs.
    course_id: Mapped[str] = mapped_column(String(128))
    source: Mapped[str] = mapped_column(String(64), index=True)
    source_type: Mapped[str] = mapped_column(String(16))  # "aggregator" | "official"
    title: Mapped[str] = mapped_column(String(512))
    description: Mapped[str] = mapped_column(Text, default="")
    tags: Mapped[str] = mapped_column(Text, default="")  # semicolon-joined
    rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    review_count: Mapped[float | None] = mapped_column(Float, nullable=True)
    url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(256), nullable=True)
    duration: Mapped[str | None] = mapped_column(String(64), nullable=True)
    paid_unpaid: Mapped[str | None] = mapped_column(String(32), nullable=True)
    certification: Mapped[str | None] = mapped_column(String(256), nullable=True)
    level: Mapped[str | None] = mapped_column(String(32), nullable=True)
    language: Mapped[str | None] = mapped_column(String(64), nullable=True)
    instructors: Mapped[str | None] = mapped_column(String(512), nullable=True)
    content_hash: Mapped[str] = mapped_column(String(32), index=True)  # drives idempotent re-matching
    # DQ-1 fix: real duplicate/near-duplicate courses (confirmed in the
    # shipped sample data: "Google Data Analytics" x5 regional/language
    # mirrors, 17 duplicate titles total in the Coursera file alone) used
    # to be indistinguishable from genuinely distinct courses everywhere
    # downstream -- a top-5/top-10 recommendation list could burn
    # multiple slots on functionally the same course, and
    # coverage_rescue_min_courses/guarantee_min_courses could be
    # satisfied by duplicates of one course while masking genuinely thin
    # coverage. Populated by
    # db.repository.detect_and_flag_duplicates() -- see its docstring --
    # not at ingestion/upsert time, since duplicate detection is a
    # cross-catalog operation (title-normalized matches can span
    # multiple ingestion batches or sources, e.g. two Coursera language
    # mirrors uploaded weeks apart). ranking/scoring.py::build_top5
    # excludes any course with is_duplicate=True from candidate
    # consideration, so duplicates can no longer occupy recommendation
    # slots or artificially satisfy a coverage-rescue threshold.
    is_duplicate: Mapped[bool] = mapped_column(Boolean, default=False)
    duplicate_of_course_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_matched_taxonomy_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    last_matched_content_hash: Mapped[str | None] = mapped_column(String(32), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class CrosswalkEntry(Base):
    """Curated Tier 1 lookup: a role-shaped source tag -> (role, skill)."""

    __tablename__ = "crosswalk_entries"
    __table_args__ = (UniqueConstraint("source_tag", "role_id", "skill_id", name="uq_crosswalk_entry"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    source_tag: Mapped[str] = mapped_column(String(256), index=True)
    role_id: Mapped[str] = mapped_column(String(64))
    skill_id: Mapped[str] = mapped_column(String(64))
    approved: Mapped[bool] = mapped_column(Boolean, default=False)
    curated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AuthorityEntry(Base):
    """Curated per (role, skill) node -- deliberately partial coverage.
    Absence of a row for a node means: authority is null there, and
    ranking falls back to relevance/engagement/recency."""

    __tablename__ = "authority_entries"
    __table_args__ = (UniqueConstraint("role_id", "skill_id", "source_type", name="uq_authority_entry"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    role_id: Mapped[str] = mapped_column(String(64), index=True)
    skill_id: Mapped[str] = mapped_column(String(64), index=True)
    source_type: Mapped[str] = mapped_column(String(16))
    tier_score: Mapped[float] = mapped_column(Float)


class AuthorizedProvider(Base):
    """The "authentic companies" curation table -- one row per recognized
    provider/company (Google, IBM, AWS, a university, ...) feeding the
    provider_authority ranking signal (see ranking/provider_authority.py).
    Curated separately from AuthorityEntry: AuthorityEntry scores
    official-vs-aggregator *source_type* per role/skill node; this scores
    *who specifically* backs an aggregator listing, independent of any
    node. provider_name is matched case-insensitively (normalized at
    lookup time, stored as originally provided for readability)."""

    __tablename__ = "authorized_providers"
    __table_args__ = (UniqueConstraint("provider_name", name="uq_authorized_provider"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    provider_name: Mapped[str] = mapped_column(String(256), index=True)
    prestige_score: Mapped[float] = mapped_column(Float)
    tier_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AuthorizedInstructor(Base):
    """The "authentic instructors" curation table -- one row per
    individually recognized instructor, feeding the same provider_authority
    signal. A named instructor absent from this table isn't penalized --
    see provider_authority.py's baseline-vs-excluded rules."""

    __tablename__ = "authorized_instructors"
    __table_args__ = (UniqueConstraint("instructor_name", name="uq_authorized_instructor"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    instructor_name: Mapped[str] = mapped_column(String(256), index=True)
    prestige_score: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class MappingRowRecord(Base):
    __tablename__ = "mapping_rows"
    __table_args__ = (
        UniqueConstraint("course_id", "role_id", "skill_id", "taxonomy_version", name="uq_mapping_row"),
        # DB-2 fix: this was previously an index on (role_id, skill_id)
        # ("ix_mapping_role_skill"), but no query against this table
        # actually filters/sorts on that column pair -- point lookups by
        # (course_id, role_id, skill_id, taxonomy_version) are already
        # covered by the uq_mapping_row unique index above.
        # db/repository.py::load_mapping_rows is the one real query that
        # scans this table at volume: it filters by taxonomy_version and
        # orders by (role_name, skill_name, course_id). This index is
        # built to match that actual access pattern instead.
        Index("ix_mapping_taxonomy_role_skill_name", "taxonomy_version", "role_name", "skill_name"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    course_id: Mapped[str] = mapped_column(String(128), ForeignKey("courses.course_id"), index=True)
    role_id: Mapped[str] = mapped_column(String(64))
    role_name: Mapped[str] = mapped_column(String(128))
    skill_id: Mapped[str] = mapped_column(String(64))
    skill_name: Mapped[str] = mapped_column(String(128))
    relevance_score: Mapped[float] = mapped_column(Float)
    method: Mapped[str] = mapped_column(String(16))  # "crosswalk" | "embedding" | "llm" | "llm_guaranteed"
    taxonomy_version: Mapped[str] = mapped_column(String(32), default="v1")
    mapped_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Recommendation(Base):
    """The top-5-per-(role,skill) output table -- what the export layer reads from."""

    __tablename__ = "recommendations"
    __table_args__ = (
        UniqueConstraint("role_id", "skill_id", "rank", "taxonomy_version", name="uq_recommendation_slot"),
        Index("ix_recommendation_role_skill", "role_id", "skill_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    role_id: Mapped[str] = mapped_column(String(64))
    role_name: Mapped[str] = mapped_column(String(128))
    skill_id: Mapped[str] = mapped_column(String(64))
    skill_name: Mapped[str] = mapped_column(String(128))
    rank: Mapped[int] = mapped_column()
    course_id: Mapped[str] = mapped_column(String(128))
    title: Mapped[str] = mapped_column(String(512))
    source_type: Mapped[str] = mapped_column(String(16))
    relevance_score: Mapped[float] = mapped_column(Float)
    authority_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    provider_authority_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    engagement_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    composite_score: Mapped[float] = mapped_column(Float)
    reserved_slot: Mapped[bool] = mapped_column(Boolean, default=False)
    taxonomy_version: Mapped[str] = mapped_column(String(32), default="v1")
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class CoverageGap(Base):
    __tablename__ = "coverage_gaps"
    __table_args__ = (UniqueConstraint("role_id", "skill_id", "taxonomy_version", name="uq_coverage_gap"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    role_id: Mapped[str] = mapped_column(String(64))
    role_name: Mapped[str] = mapped_column(String(128))
    skill_id: Mapped[str] = mapped_column(String(64))
    skill_name: Mapped[str] = mapped_column(String(128))
    taxonomy_version: Mapped[str] = mapped_column(String(32), default="v1")
    detected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class LlmUsageDaily(Base):
    """Cross-run, cross-process daily request counter for a given LLM
    provider/model. One row per (usage_date, provider, model), UTC date.

    This is what actually enforces a free-tier daily request cap across
    multiple pipeline runs in the same day. Without this table, a
    ceiling like settings.llm_request_hard_ceiling only ever counted
    calls made *within a single run* -- two runs of 600 calls each on
    the same day would each individually look fine (both under 950) but
    total 1,200, blowing past a real 1,000-requests-per-day provider cap
    with neither run ever noticing. Every real API call increments this
    row immediately (see DailyUsageTracker in matching/budget_governor.py),
    so the next call -- in this run or any other process -- sees the
    up-to-date total before deciding whether to proceed."""

    __tablename__ = "llm_usage_daily"
    __table_args__ = (UniqueConstraint("usage_date", "provider", "model", name="uq_llm_usage_daily"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    usage_date: Mapped[str] = mapped_column(String(10), index=True)  # "YYYY-MM-DD", UTC
    provider: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(128))
    requests_used: Mapped[int] = mapped_column(default=0)
    # Total tokens (prompt + completion) actually billed against the
    # provider's daily token cap (e.g. Groq's 500,000 TPD free-tier
    # wall for llama-4-scout) -- tracked the same way requests_used is,
    # so a token-heavy run can't blow past TPD while staying under RPD.
    tokens_used: Mapped[int] = mapped_column(default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class PipelineRun(Base):
    """One row per pipeline execution -- idempotency tracking and the
    observability trail a real ops team needs (what ran, when, what it cost,
    did it finish)."""

    __tablename__ = "pipeline_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="running")  # running | succeeded | failed
    taxonomy_version: Mapped[str] = mapped_column(String(32))
    courses_considered: Mapped[int] = mapped_column(default=0)
    courses_reprocessed: Mapped[int] = mapped_column(default=0)
    courses_skipped_unchanged: Mapped[int] = mapped_column(default=0)
    llm_calls_submitted: Mapped[int] = mapped_column(default=0)
    # Of llm_calls_submitted, how many actually got a request sent before
    # the run either finished the queue or hit the persisted daily cap.
    # submitted - completed = how many were left unprocessed this run
    # because the daily limit was reached (see llm_daily_limit_reached).
    llm_calls_completed: Mapped[int] = mapped_column(default=0)
    # True if this run stopped submitting Tier-3 requests early because
    # the persisted cross-run daily counter hit settings.llm_request_hard_ceiling
    # -- NOT the same as llm_target_exceeded below, which just means the
    # soft per-run target was passed, not that anything was actually cut off.
    llm_daily_limit_reached: Mapped[bool] = mapped_column(Boolean, default=False)
    llm_estimated_cost_usd: Mapped[float] = mapped_column(default=0.0)
    llm_target_exceeded: Mapped[bool] = mapped_column(Boolean, default=False)
    # How many taxonomy nodes had zero resolved candidates after Tier 1 +
    # Tier 2 and got their best remaining candidate force-escalated to
    # Tier 3 instead of silently becoming a coverage gap -- see
    # settings.coverage_rescue_enabled. Proof the fix is doing something.
    coverage_rescue_candidates: Mapped[int] = mapped_column(default=0)
    coverage_gaps_found: Mapped[int] = mapped_column(default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)