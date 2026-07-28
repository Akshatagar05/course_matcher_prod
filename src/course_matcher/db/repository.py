from __future__ import annotations

import re

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from course_matcher.db.models import (
    AuthorityEntry,
    AuthorizedInstructor,
    AuthorizedProvider,
    Base,
    Course,
    CoverageGap,
    CrosswalkEntry,
    LlmUsageDaily,
    MappingRowRecord,
    Recommendation,
    TaxonomyNode,
)
from course_matcher.domain.models import CourseIn, MappingRow, TaxonomyNodeIn
from course_matcher.exceptions import DatabaseError
from course_matcher.logging_config import get_logger

log = get_logger(__name__)

_METHOD_PRIORITY = {"crosswalk": 3, "llm": 2, "embedding": 1, "llm_guaranteed": 0}


def init_db(engine) -> None:
    Base.metadata.create_all(engine)
    _sync_missing_columns(engine)


def _sync_missing_columns(engine) -> None:
    """create_all() only creates tables that don't exist yet -- it never
    alters an existing table's columns. Any course_matcher.db file that
    predates a column added to a model later (this has now happened twice:
    llm_usage_daily.tokens_used, and separately pipeline_runs missing
    llm_calls_completed/llm_daily_limit_reached in the very sample db
    shipped with this project) would otherwise raise
    'no such column: <table>.<column>' the first time that column is
    touched. Rather than hand-write one ALTER TABLE per column as each is
    discovered, this walks every model in Base.metadata, diffs its
    columns against what's actually in the DB file, and ADD COLUMNs
    whatever's missing -- so a stale DB file self-heals on next init_db()
    (which every entry point, including main.py, already calls first)
    instead of needing a manual migration step per column, forever.

    SQLite's ALTER TABLE only supports ADD COLUMN (no renames, no type
    changes, no drops), which is all this needs. Added columns are never
    declared NOT NULL here even if the model says nullable=False --
    SQLite requires a non-NULL DEFAULT for that, and existing rows are
    historical data anyway; the application always supplies real values
    on new writes regardless of what the column allows at the DB level.
    """
    from sqlalchemy import inspect, text

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in existing_tables:
                continue  # brand new table -- create_all() already made it
            existing_columns = {col["name"] for col in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing_columns:
                    continue
                ddl_type = column.type.compile(dialect=engine.dialect)
                default_sql = ""
                default_arg = getattr(column.default, "arg", None) if column.default is not None else None
                if isinstance(default_arg, bool):
                    default_sql = f" DEFAULT {int(default_arg)}"
                elif isinstance(default_arg, (int, float)):
                    default_sql = f" DEFAULT {default_arg}"
                elif isinstance(default_arg, str):
                    default_sql = f" DEFAULT '{default_arg}'"
                conn.execute(text(f"ALTER TABLE {table.name} ADD COLUMN {column.name} {ddl_type}{default_sql}"))
                log.info("column_migrated", extra={"table": table.name, "column": column.name})


def _wrap(fn):
    def inner(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except SQLAlchemyError as e:
            raise DatabaseError(str(e)) from e

    return inner


@_wrap
def upsert_taxonomy_nodes(session: Session, nodes: list[TaxonomyNodeIn]) -> int:
    count = 0
    for n in nodes:
        existing = session.scalar(
            select(TaxonomyNode).where(
                TaxonomyNode.role_id == n.role_id,
                TaxonomyNode.skill_id == n.skill_id,
                TaxonomyNode.taxonomy_version == n.taxonomy_version,
            )
        )
        if existing:
            existing.role_name = n.role_name
            existing.skill_name = n.skill_name
            existing.other_skills = ";".join(n.other_skills)
            existing.skill_category = n.skill_category
            existing.proficiency = n.proficiency
            existing.reason = n.reason
        else:
            session.add(
                TaxonomyNode(
                    role_id=n.role_id,
                    role_name=n.role_name,
                    skill_id=n.skill_id,
                    skill_name=n.skill_name,
                    other_skills=";".join(n.other_skills),
                    skill_category=n.skill_category,
                    taxonomy_version=n.taxonomy_version,
                    proficiency=n.proficiency,
                    reason=n.reason,
                )
            )
        count += 1
    return count


@_wrap
def load_taxonomy(session: Session, taxonomy_version: str = "v1") -> list[TaxonomyNodeIn]:
    rows = session.scalars(select(TaxonomyNode).where(TaxonomyNode.taxonomy_version == taxonomy_version)).all()
    return [
        TaxonomyNodeIn(
            role_id=r.role_id,
            role_name=r.role_name,
            skill_id=r.skill_id,
            skill_name=r.skill_name,
            other_skills=r.other_skills,
            skill_category=r.skill_category,
            taxonomy_version=r.taxonomy_version,
            proficiency=r.proficiency,
            reason=r.reason,
        )
        for r in rows
    ]


@_wrap
def upsert_courses(session: Session, courses: list[CourseIn]) -> tuple[int, int]:
    """Returns (new_count, changed_count). A course whose content_hash
    matches what's already stored is left untouched -- this is the
    idempotency mechanism: re-ingesting the same file twice is a no-op."""
    new_count = changed_count = 0
    for c in courses:
        existing = session.scalar(select(Course).where(Course.course_id == c.course_id))
        if existing is None:
            session.add(
                Course(
                    course_id=c.course_id,
                    source=c.source,
                    source_type=c.source_type,
                    title=c.title,
                    description=c.description,
                    tags=";".join(c.tags),
                    rating=c.rating,
                    review_count=c.review_count,
                    url=c.url,
                    provider=c.provider,
                    duration=c.duration,
                    paid_unpaid=c.paid_unpaid,
                    certification=c.certification,
                    level=c.level,
                    language=c.language,
                    instructors=c.instructors,
                    content_hash=c.content_hash,
                )
            )
            new_count += 1
        elif existing.content_hash != c.content_hash:
            existing.title = c.title
            existing.description = c.description
            existing.tags = ";".join(c.tags)
            existing.rating = c.rating
            existing.review_count = c.review_count
            existing.url = c.url
            existing.provider = c.provider
            existing.duration = c.duration
            existing.paid_unpaid = c.paid_unpaid
            existing.certification = c.certification
            existing.level = c.level
            existing.language = c.language
            existing.instructors = c.instructors
            existing.content_hash = c.content_hash
            changed_count += 1
    return new_count, changed_count


_DEDUP_NON_WORD_RE = re.compile(r"[^a-z0-9]+")


def _normalize_title_for_dedup(title: str) -> str:
    """Lowercase, punctuation/whitespace-collapsed title -- deliberately
    coarse (not fuzzy/edit-distance matching) so it stays fast and
    dependency-free at real catalog scale, while still catching the
    confirmed real-world cases: exact-title regional/language mirrors
    like "Google Data Analytics" (x5) and "開始使用 Google Kubernetes
    Engine" (x3, itself a different-script mirror of a same-titled
    English course under this normalization)."""
    return _DEDUP_NON_WORD_RE.sub(" ", title.strip().lower()).strip()


_DUPLICATE_COMPLETENESS_FIELDS = (
    "provider", "rating", "review_count", "instructors", "duration",
    "certification", "level", "language", "url",
)


def _completeness_score(course: Course) -> int:
    """How many optional metadata fields this course row actually has
    populated -- used to pick which copy of a duplicate group to keep
    when they disagree on completeness (the confirmed real case: one
    copy has provider=Microsoft, rating=4.77; its duplicate has both
    blank)."""
    return sum(1 for f in _DUPLICATE_COMPLETENESS_FIELDS if getattr(course, f) not in (None, ""))


@_wrap
def detect_and_flag_duplicates(session: Session) -> int:
    """DQ-1 fix: real duplicate/near-duplicate courses used to be
    invisible to every downstream stage -- dedup at ingestion was keyed
    only on exact course_id (itself a hash of the course URL), so a
    scraper capturing the same course under a different URL (a
    regional/language mirror, or a re-scrape under a different
    searched_skill query) produced a distinct, undetected duplicate row
    every time. Confirmed in the shipped sample data: "Google Data
    Analytics" x5, "開始使用 Google Kubernetes Engine" x3, 17 duplicate
    titles total in the Coursera file, often with wildly different
    metadata completeness between copies.

    Groups every course by (normalized provider, normalized title) --
    same provider (or both blank) AND the same title after
    case/punctuation/whitespace normalization. Within any group of 2+,
    the row with the most populated optional metadata fields (see
    _completeness_score) is kept as the canonical copy
    (is_duplicate=False); every other row in the group is flagged
    is_duplicate=True with duplicate_of_course_id pointing at the
    canonical row's course_id. Courses with a well-formed course_id-based
    identity but no title/provider match to anything else are left
    is_duplicate=False.

    Idempotent and safe to re-run on every pipeline run (like
    upsert_courses) -- re-running after new courses are ingested
    re-evaluates every group from scratch, so a newly-ingested course
    that duplicates an existing one is caught on the very next run
    without needing a separate one-off backfill step. Returns the number
    of rows flagged as a duplicate this call.
    """
    rows = session.scalars(select(Course)).all()
    groups: dict[tuple[str, str], list[Course]] = {}
    for r in rows:
        key = ((r.provider or "").strip().lower(), _normalize_title_for_dedup(r.title))
        groups.setdefault(key, []).append(r)

    flagged = 0
    for (_, normalized_title), members in groups.items():
        if not normalized_title or len(members) < 2:
            # Blank/unusable title key, or no actual duplicate -- ensure
            # these are (still) marked as non-duplicates rather than
            # skipped, so a course that WAS flagged in a previous run but
            # whose duplicate sibling has since been removed self-heals.
            for m in members:
                if m.is_duplicate or m.duplicate_of_course_id is not None:
                    m.is_duplicate = False
                    m.duplicate_of_course_id = None
            continue

        ranked = sorted(members, key=lambda c: (-_completeness_score(c), c.course_id))
        canonical = ranked[0]
        canonical.is_duplicate = False
        canonical.duplicate_of_course_id = None
        for dup in ranked[1:]:
            dup.is_duplicate = True
            dup.duplicate_of_course_id = canonical.course_id
            flagged += 1
    return flagged


@_wrap
def get_courses_needing_match(session: Session, taxonomy_version: str) -> list[CourseIn]:
    """A course needs (re)matching if it's never been matched, its content
    changed since it last was, or the taxonomy version it was last matched
    against is stale. This is what makes a monthly run process only the
    delta instead of the whole catalog.

    Kept for backward compatibility with any external caller that only
    wants the stale subset -- run_pipeline() itself now calls
    load_all_and_stale_courses() below instead, so it only pays for one
    full-table scan + one CourseIn-validation pass per run rather than two
    (see CG-2 fix there)."""
    return load_all_and_stale_courses(session, taxonomy_version)[1]


@_wrap
def load_all_and_stale_courses(session: Session, taxonomy_version: str) -> tuple[list[CourseIn], list[CourseIn]]:
    """CG-2 fix: returns (all_courses, stale_courses) from a SINGLE
    `select(Course)` scan and a single CourseIn-construction pass.

    Previously, run_pipeline() called get_courses_needing_match()
    (unfiltered `select(Course)`, builds a CourseIn per row, filters to the
    stale subset in Python) and then immediately called load_courses() (the
    identical unfiltered query, reconstructing every CourseIn again) to get
    the full catalog for `courses_by_id`. That's two full-table scans and
    two full Pydantic-validation passes over the entire catalog on every
    run -- negligible at 2,905 rows, but growing linearly with catalog
    size on every run even when only a handful of courses actually
    changed, directly undermining the pipeline's own "incremental" design
    goal.

    This does the scan and CourseIn construction exactly once, then
    derives the stale subset from the already-built list plus each row's
    staleness fields (last_matched_content_hash/last_matched_taxonomy_version,
    which aren't part of CourseIn itself)."""
    rows = session.scalars(select(Course)).all()
    all_courses: list[CourseIn] = []
    stale_courses: list[CourseIn] = []
    for r in rows:
        course_in = CourseIn(
            course_id=r.course_id,
            source=r.source,
            source_type=r.source_type,
            title=r.title,
            description=r.description,
            tags=r.tags,
            rating=r.rating,
            review_count=r.review_count,
            url=r.url,
            provider=r.provider,
            duration=r.duration,
            paid_unpaid=r.paid_unpaid,
            certification=r.certification,
            level=r.level,
            language=r.language,
            instructors=r.instructors,
            is_duplicate=r.is_duplicate,
            duplicate_of_course_id=r.duplicate_of_course_id,
        )
        all_courses.append(course_in)
        if r.last_matched_content_hash != r.content_hash or r.last_matched_taxonomy_version != taxonomy_version:
            stale_courses.append(course_in)
    return all_courses, stale_courses


@_wrap
def mark_courses_matched(session: Session, course_ids: list[str], taxonomy_version: str) -> None:
    rows = session.scalars(select(Course).where(Course.course_id.in_(course_ids))).all()
    for r in rows:
        r.last_matched_content_hash = r.content_hash
        r.last_matched_taxonomy_version = taxonomy_version


@_wrap
def load_courses(session: Session, course_ids: list[str] | None = None) -> list[CourseIn]:
    stmt = select(Course)
    if course_ids is not None:
        stmt = stmt.where(Course.course_id.in_(course_ids))
    rows = session.scalars(stmt).all()
    return [
        CourseIn(
            course_id=r.course_id,
            source=r.source,
            source_type=r.source_type,
            title=r.title,
            description=r.description,
            tags=r.tags,
            rating=r.rating,
            review_count=r.review_count,
            url=r.url,
            provider=r.provider,
            duration=r.duration,
            paid_unpaid=r.paid_unpaid,
            certification=r.certification,
            level=r.level,
            language=r.language,
            instructors=r.instructors,
            is_duplicate=r.is_duplicate,
            duplicate_of_course_id=r.duplicate_of_course_id,
        )
        for r in rows
    ]


@_wrap
def upsert_crosswalk_entries(session: Session, entries: list[tuple[str, str, str, bool]]) -> int:
    """entries: (source_tag, role_id, skill_id, approved)"""
    count = 0
    for tag, role_id, skill_id, approved in entries:
        existing = session.scalar(
            select(CrosswalkEntry).where(
                CrosswalkEntry.source_tag == tag,
                CrosswalkEntry.role_id == role_id,
                CrosswalkEntry.skill_id == skill_id,
            )
        )
        if existing:
            existing.approved = approved
        else:
            session.add(CrosswalkEntry(source_tag=tag, role_id=role_id, skill_id=skill_id, approved=approved))
        count += 1
    return count


@_wrap
def load_crosswalk(session: Session) -> dict[str, list[tuple[str, str]]]:
    rows = session.scalars(select(CrosswalkEntry).where(CrosswalkEntry.approved.is_(True))).all()
    mapping: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        mapping.setdefault(r.source_tag.lower(), []).append((r.role_id, r.skill_id))
    return mapping


@_wrap
def upsert_authority_entries(session: Session, entries: list[tuple[str, str, str, float]]) -> int:
    """entries: (role_id, skill_id, source_type, tier_score). Deliberately
    only covers whatever's been curated -- nodes absent here are null in
    ranking, not defaulted to anything."""
    count = 0
    for role_id, skill_id, source_type, tier_score in entries:
        existing = session.scalar(
            select(AuthorityEntry).where(
                AuthorityEntry.role_id == role_id,
                AuthorityEntry.skill_id == skill_id,
                AuthorityEntry.source_type == source_type,
            )
        )
        if existing:
            existing.tier_score = tier_score
        else:
            session.add(AuthorityEntry(role_id=role_id, skill_id=skill_id, source_type=source_type, tier_score=tier_score))
        count += 1
    return count


@_wrap
def load_authority_map(session: Session) -> dict[str, dict[str, float]]:
    rows = session.scalars(select(AuthorityEntry)).all()
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        out.setdefault(f"{r.role_id}::{r.skill_id}", {})[r.source_type] = r.tier_score
    return out


@_wrap
def upsert_provider_authority_entries(session: Session, entries: list[tuple[str, float, str | None]]) -> int:
    """entries: (provider_name, prestige_score, tier_label). Keyed on a
    case-insensitive, whitespace-trimmed provider_name so "Google",
    "google", and " Google " all upsert the same row.

    Matching is done in Python (str.lower(), Unicode-aware) rather than
    via SQL func.lower(), because SQLite's built-in lower() only folds
    ASCII a-z/A-Z -- it leaves accented capitals like 'É' untouched. A
    provider name like "École Polytechnique Fédérale de Lausanne" would
    then never match its own previously-inserted row (Python's key is
    "école..." but SQLite's func.lower(existing) stays "École..."),
    so a second ingest of the same file went to the INSERT branch again
    and crashed on the table's UNIQUE(provider_name) constraint --
    breaking the documented "safe to re-run" idempotency guarantee for
    any accented name. Preloading every existing row once and matching
    against a Python-lowered dict sidesteps SQLite's ASCII-only lower()
    entirely, and is also one query for the whole batch instead of one
    SELECT per row."""
    existing_by_key = {r.provider_name.strip().lower(): r for r in session.scalars(select(AuthorizedProvider)).all()}
    count = 0
    for provider_name, prestige_score, tier_label in entries:
        key = provider_name.strip().lower()
        existing = existing_by_key.get(key)
        if existing:
            existing.prestige_score = prestige_score
            existing.tier_label = tier_label
        else:
            new_row = AuthorizedProvider(provider_name=provider_name.strip(), prestige_score=prestige_score, tier_label=tier_label)
            session.add(new_row)
            existing_by_key[key] = new_row  # so a duplicate key later in the same batch updates instead of re-inserting
        count += 1
    return count


@_wrap
def load_provider_authority_map(session: Session) -> dict[str, float]:
    """Lowercased provider_name -> prestige_score, ready to hand to
    ranking/provider_authority.py's matching logic."""
    rows = session.scalars(select(AuthorizedProvider)).all()
    return {r.provider_name.strip().lower(): r.prestige_score for r in rows}


@_wrap
def upsert_instructor_authority_entries(session: Session, entries: list[tuple[str, float]]) -> int:
    """entries: (instructor_name, prestige_score). Same case-insensitive
    upsert-by-name behavior as upsert_provider_authority_entries, and
    the same reason for matching in Python instead of via SQL
    func.lower() -- see the docstring there."""
    existing_by_key = {r.instructor_name.strip().lower(): r for r in session.scalars(select(AuthorizedInstructor)).all()}
    count = 0
    for instructor_name, prestige_score in entries:
        key = instructor_name.strip().lower()
        existing = existing_by_key.get(key)
        if existing:
            existing.prestige_score = prestige_score
        else:
            new_row = AuthorizedInstructor(instructor_name=instructor_name.strip(), prestige_score=prestige_score)
            session.add(new_row)
            existing_by_key[key] = new_row
        count += 1
    return count


@_wrap
def load_instructor_authority_map(session: Session) -> dict[str, float]:
    """Lowercased instructor_name -> prestige_score."""
    rows = session.scalars(select(AuthorizedInstructor)).all()
    return {r.instructor_name.strip().lower(): r.prestige_score for r in rows}


@_wrap
def save_mapping_rows(session: Session, rows: list[MappingRow]) -> None:
    """Upsert with method priority: crosswalk beats llm beats embedding for
    the SAME (course, role, skill, taxonomy_version) -- a lower-priority
    tier is never allowed to overwrite a higher-confidence result that's
    already there, even across separate pipeline runs."""
    for row in rows:
        existing = session.scalar(
            select(MappingRowRecord).where(
                MappingRowRecord.course_id == row.course_id,
                MappingRowRecord.role_id == row.role_id,
                MappingRowRecord.skill_id == row.skill_id,
                MappingRowRecord.taxonomy_version == row.taxonomy_version,
            )
        )
        if existing is None:
            session.add(
                MappingRowRecord(
                    course_id=row.course_id,
                    role_id=row.role_id,
                    role_name=row.role_name,
                    skill_id=row.skill_id,
                    skill_name=row.skill_name,
                    relevance_score=row.relevance_score,
                    method=row.method,
                    taxonomy_version=row.taxonomy_version,
                )
            )
        elif _METHOD_PRIORITY[row.method] >= _METHOD_PRIORITY[existing.method]:
            existing.relevance_score = row.relevance_score
            existing.method = row.method
        # else: existing row is higher-confidence, leave it untouched


@_wrap
def load_mapping_rows(session: Session, taxonomy_version: str) -> list[dict]:
    """Ordered by role -> skill -> course, not insertion order. Insertion
    order is whatever sequence Tier 1/2/3 happened to resolve courses in
    across possibly-many incremental runs, which interleaves roles
    (e.g. "Cloud Engineer" rows can land anywhere depending on when each
    course was ingested/matched) -- that's cosmetic noise, not a ranking
    input, so it's fixed here at the query level rather than relied on
    downstream. build_top5() already groups by (role_id, skill_id)
    regardless, but a stable, human-readable order matters for anyone
    inspecting this table directly (CLI, exports, a DB browser)."""
    rows = session.scalars(
        select(MappingRowRecord)
        .where(MappingRowRecord.taxonomy_version == taxonomy_version)
        .order_by(MappingRowRecord.role_name, MappingRowRecord.skill_name, MappingRowRecord.course_id)
    ).all()
    return [
        {
            "course_id": r.course_id,
            "role_id": r.role_id,
            "role_name": r.role_name,
            "skill_id": r.skill_id,
            "skill_name": r.skill_name,
            "relevance_score": r.relevance_score,
            "method": r.method,
        }
        for r in rows
    ]


@_wrap
def replace_recommendations(session: Session, taxonomy_version: str, recs: list[dict]) -> None:
    """Ranking is a full recompute of the affected nodes each run, so this
    clears and rewrites rather than incrementally patching -- simpler and
    correct, since composite scores can shift for reasons unrelated to any
    single course (e.g. a peer course was added)."""
    session.query(Recommendation).filter(Recommendation.taxonomy_version == taxonomy_version).delete()
    for r in recs:
        session.add(Recommendation(taxonomy_version=taxonomy_version, **r))


@_wrap
def replace_coverage_gaps(session: Session, taxonomy_version: str, gaps: list[dict]) -> None:
    session.query(CoverageGap).filter(CoverageGap.taxonomy_version == taxonomy_version).delete()
    for g in gaps:
        session.add(CoverageGap(taxonomy_version=taxonomy_version, **g))


@_wrap
def get_recommendation_export_rows(session: Session, taxonomy_version: str) -> list[dict]:
    """Flat rows for JSON export: every recommendation joined with the
    course fields that only live on the Course table (rating, description,
    url) -- Recommendation itself only denormalizes title/scores. Ordered
    by role then skill then rank so the caller can build the nested
    role -> skill -> ranked-list shape with a single pass, no re-sorting."""
    stmt = (
        select(Recommendation, Course)
        .join(Course, Course.course_id == Recommendation.course_id)
        .where(Recommendation.taxonomy_version == taxonomy_version)
        .order_by(Recommendation.role_name, Recommendation.skill_name, Recommendation.rank)
    )
    rows = session.execute(stmt).all()
    return [
        {
            "role_name": rec.role_name,
            "skill_name": rec.skill_name,
            "rank": rec.rank,
            "course_name": rec.title,
            "rating": course.rating,
            "description": course.description,
            "url": course.url,
            "provider": course.provider,
            "duration": course.duration,
            "paid_unpaid": course.paid_unpaid,
            "certification": course.certification,
            "level": course.level,
            "language": course.language,
            "instructors": course.instructors,
            "provider_authority_score": rec.provider_authority_score,
            "confidence_score": rec.composite_score,
        }
        for rec, course in rows
    ]


@_wrap
def get_top5(session: Session, taxonomy_version: str, role_id: str | None = None, skill_id: str | None = None) -> list[Recommendation]:
    stmt = select(Recommendation).where(Recommendation.taxonomy_version == taxonomy_version)
    if role_id:
        stmt = stmt.where(Recommendation.role_id == role_id)
    if skill_id:
        stmt = stmt.where(Recommendation.skill_id == skill_id)
    return list(session.scalars(stmt.order_by(Recommendation.role_id, Recommendation.skill_id, Recommendation.rank)).all())


@_wrap
def get_llm_usage(session: Session, usage_date: str, provider: str, model: str) -> int:
    """Current request count for this provider/model on this UTC date.
    0 if no row exists yet (nothing used today)."""
    row = session.execute(
        select(LlmUsageDaily).where(
            LlmUsageDaily.usage_date == usage_date,
            LlmUsageDaily.provider == provider,
            LlmUsageDaily.model == model,
        )
    ).scalar_one_or_none()
    return row.requests_used if row else 0


@_wrap
def get_llm_token_usage(session: Session, usage_date: str, provider: str, model: str) -> int:
    """Current token count (prompt + completion) for this provider/model
    on this UTC date. 0 if no row exists yet (nothing used today)."""
    row = session.execute(
        select(LlmUsageDaily).where(
            LlmUsageDaily.usage_date == usage_date,
            LlmUsageDaily.provider == provider,
            LlmUsageDaily.model == model,
        )
    ).scalar_one_or_none()
    return row.tokens_used if row else 0


@_wrap
def increment_llm_usage(session: Session, usage_date: str, provider: str, model: str, n: int = 1, tokens: int = 0) -> tuple[int, int]:
    """Atomically bumps today's request (and token) counters and
    returns the new (requests_used, tokens_used) totals. Called once
    per real API call (success or failure -- a failed call still
    consumed quota against the provider), immediately after the call
    returns, so a crash mid-run never loses usage that was actually
    spent. `tokens` should be the provider-reported total (prompt +
    completion) for that one call; pass 0 if unknown rather than
    estimating, since an undercount would silently defeat the TPD cap."""
    row = session.execute(
        select(LlmUsageDaily).where(
            LlmUsageDaily.usage_date == usage_date,
            LlmUsageDaily.provider == provider,
            LlmUsageDaily.model == model,
        )
    ).scalar_one_or_none()
    if row is None:
        row = LlmUsageDaily(usage_date=usage_date, provider=provider, model=model, requests_used=0, tokens_used=0)
        session.add(row)
    row.requests_used += n
    row.tokens_used += tokens
    session.flush()
    return row.requests_used, row.tokens_used

# C-1 / DQ-2 fix: fields whose absence directly weakens composite_score's
# ranking signal for a course (see ranking/scoring.py::composite_score
# and ranking/provider_authority.py) -- tracked per source so a QA report
# can surface exactly which upstream source needs an ingestion/enrichment
# fix, instead of the gap only being visible as an unexplained ranking
# quality difference.
_METADATA_QA_FIELDS = ("provider", "rating", "instructors")


@_wrap
def get_metadata_completeness_report(session: Session) -> dict[str, dict]:
    """C-1 / DQ-2 fix: no metadata-completeness validation or QA
    reporting existed anywhere in the ingestion pipeline -- the report's
    32%/44%/76% missing provider/rating/instructors figures for the
    Coursera source could previously only be found by someone manually
    querying the raw CSV. This surfaces the same metric as a queryable,
    per-source report (see cli.py's `metadata-qa` command) so a
    completeness regression in a newly-ingested source is visible
    immediately, not discovered later as an unexplained ranking-quality
    difference.

    Returns {source: {"total": int, "missing_<field>": int,
    "missing_<field>_pct": float, ...}} for every field in
    _METADATA_QA_FIELDS, for every distinct `source` value in the
    courses table.
    """
    rows = session.scalars(select(Course)).all()
    by_source: dict[str, list[Course]] = {}
    for r in rows:
        by_source.setdefault(r.source, []).append(r)

    report: dict[str, dict] = {}
    for source, courses in by_source.items():
        total = len(courses)
        entry: dict[str, float | int] = {"total": total}
        for field in _METADATA_QA_FIELDS:
            missing = sum(1 for c in courses if not getattr(c, field))
            entry[f"missing_{field}"] = missing
            entry[f"missing_{field}_pct"] = round(100.0 * missing / total, 1) if total else 0.0
        report[source] = entry
    return report
