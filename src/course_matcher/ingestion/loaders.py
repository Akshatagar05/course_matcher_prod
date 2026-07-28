from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import ValidationError

from course_matcher.domain.models import CourseIn, TaxonomyNodeIn
from course_matcher.exceptions import DataValidationError
from course_matcher.ingestion.column_aliases import (
    COURSE_ALIASES,
    INSTRUCTOR_AUTHORITY_ALIASES,
    PROVIDER_AUTHORITY_ALIASES,
    SKILL_LIST_COLUMNS,
    TAXONOMY_ALIASES,
    clean_id,
    expand_taxonomy_edge_list,
    remap_headers,
)
from course_matcher.ingestion.provider_registry import normalize_provider_name
from course_matcher.ingestion.readers import read_rows
from course_matcher.logging_config import get_logger

log = get_logger(__name__)


@dataclass
class LoadResult:
    valid: list
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _str_or_none(v) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _as_text(row: dict, *keys: str) -> None:
    """Excel and JSON can hand back numeric-looking IDs as int/float
    (e.g. a course_id of `1024` stored as a number, not text) -- force the
    fields that are always meant to be text back to str before validation,
    since Pydantic v2 does not implicitly coerce int/float -> str."""
    for k in keys:
        if row.get(k) is not None:
            row[k] = str(row[k]).strip()


def _as_id_text(row: dict, *keys: str) -> None:
    """Like _as_text, but strips a trailing .0 from numeric IDs (Excel
    stores 1 as 1.0) instead of leaving an ugly "1.0" as the actual ID
    stored everywhere downstream."""
    for k in keys:
        if row.get(k) is not None:
            row[k] = clean_id(row[k])


def _merge_defaults(row: dict, defaults: dict | None) -> dict:
    """Row values win whenever they're actually present and non-blank;
    defaults only fill in what's missing or empty. This is what lets
    ingest_raw_directory() inject `source`/`source_type` from the folder
    name without silently overriding a file that already specifies them."""
    if not defaults:
        return row
    merged = dict(defaults)
    merged.update({k: v for k, v in row.items() if v not in (None, "")})
    return merged


def _merge_skill_columns_into_tags(row: dict) -> dict:
    """skills_covered / searched_skill (common in scraped exports, see
    SKILL_LIST_COLUMNS) carry the same information a `tags` column would.
    Fold both into `tags` -- additively, so a source that already has a
    real Tags/Categories column doesn't lose it -- instead of letting them
    ride along unused."""
    parts: list[str] = []
    existing = row.get("tags")
    if isinstance(existing, str) and existing.strip():
        parts.extend(s.strip() for s in existing.replace(";", ",").split(",") if s.strip())
    elif isinstance(existing, list):
        parts.extend(str(x) for x in existing)
    for col in SKILL_LIST_COLUMNS:
        val = row.pop(col, None)
        s = _str_or_none(val)
        if not s:
            continue
        parts.extend(t.strip() for t in s.replace(";", ",").split(",") if t.strip())
    if parts:
        seen: set[str] = set()
        deduped: list[str] = []
        for p in parts:
            k = p.lower()
            if k not in seen:
                seen.add(k)
                deduped.append(p)
        row["tags"] = deduped
    return row


def _derive_course_id(row: dict) -> str | None:
    """Some scraped exports (course_name/description/course_url... with no
    explicit ID column) never had a course_id to begin with. Rather than
    reject every row as invalid, derive a stable one from whatever unique-ish
    field is available -- course_url first (usually unique per course),
    falling back to title -- so re-running ingestion on the same file still
    produces the same IDs (idempotency depends on this being stable)."""
    basis = _str_or_none(row.get("url")) or _str_or_none(row.get("title"))
    if not basis:
        return None
    import hashlib

    return hashlib.sha256(basis.encode("utf-8")).hexdigest()[:16]


# C-1 / DQ-2 fix: recognized vendor slugs that show up as the first
# hyphen-delimited token(s) of a Coursera-style URL path when the
# `provider` column itself is blank -- confirmed against the shipped
# sample data (753/2354 Coursera rows, 32%, are missing `provider`
# outright; many of those URLs still spell the real vendor in the slug,
# e.g. "coursera.org/learn/microsoft-advanced-security-compliance...",
# "coursera.org/learn/packt-application-integration...",
# "coursera.org/learn/ts-aws-solutionsarchitect-storage-vpc").
# Deliberately conservative: only distinctive brand tokens that are very
# unlikely to appear in an unrelated course's slug are included here.
# "amazon" is deliberately EXCLUDED even though "aws" is included --
# "amazon-sales" (a real slug in the sample data) is a dropshipping/retail
# course, not Amazon Web Services content, so treating a bare "amazon"
# token as a vendor match would misattribute unrelated marketing content
# to AWS. "aws" itself is specific enough in a course-catalog context to
# keep.
_URL_VENDOR_SLUG_MAP: dict[str, str] = {
    "aws": "Amazon Web Services",
    "microsoft": "Microsoft",
    "ibm": "IBM",
    "google": "Google",
    "packt": "Packt",
}


def backfill_provider_from_url(url: str | None) -> str | None:
    """C-1 / DQ-2 fix: when a course's `provider` field is missing,
    composite_score's null-safe renormalization drops the
    provider-authority signal for that row entirely (see
    ranking/scoring.py::composite_score and
    ranking/provider_authority.py) -- for 44% of the largest single data
    source, that collapses the composite score to almost pure relevance
    with no rating-based sanity check. Recovering a real provider name
    from the URL slug where one is genuinely present restores that
    signal instead of leaving it permanently null. Returns None (no
    backfill) if the URL is absent or doesn't contain a recognized
    vendor token -- callers should treat that exactly like a still-missing
    provider, not synthesize one.
    """
    if not url:
        return None
    slug = url.rstrip("/").rsplit("/", 1)[-1].lower()
    for token in slug.split("-"):
        vendor = _URL_VENDOR_SLUG_MAP.get(token)
        if vendor:
            return vendor
    return None


def load_taxonomy(path: str, *, skip_invalid: bool = True, field_defaults: dict | None = None) -> LoadResult:
    """
    Supported formats: .csv, .json, .txt, .xlsx
    Expected fields: role_id, role_name, skill_id, skill_name, taxonomy_version
    -- header names are tolerant of casing/spacing (RoleID, Role ID, role_id
    all work; see column_aliases.TAXONOMY_ALIASES for the full list).

    other_skills is optional: if your source is an edge list (one row per
    role+skill, which is how most real taxonomy exports look -- 163 roles
    x 15 skills each is 2445 rows, not 163), it's derived automatically by
    grouping every row sharing the same role_id. Provide it explicitly
    (semicolon string or list) only if you want to override that.

    proficiency/reason are optional and, when present, get folded into the
    embedding context text for extra disambiguating signal.

    skill_category is also optional (RM-1): an explicit tag like
    "infra_tooling" or "ai_product" used to decide which other_skills are
    genuinely related to this skill for embedding/keyword purposes (see
    TaxonomyNodeIn.related_other_skills). If omitted, it's inferred
    automatically via domain.skill_categories.categorize_skill().

    NOTE (T-2): this derives other_skills only from rows within THIS one
    file. If a single role's skills are split across multiple taxonomy
    files, call load_taxonomy_multi() instead so other_skills is derived
    across the full combined row set -- see that function's docstring.
    """
    rows = [remap_headers(dict(r), TAXONOMY_ALIASES) for r in read_rows(path)]
    rows = expand_taxonomy_edge_list(rows)
    return _validate_taxonomy_rows(rows, path, skip_invalid=skip_invalid, field_defaults=field_defaults)


def load_taxonomy_multi(
    paths: list[str], *, skip_invalid: bool = True, field_defaults: dict | None = None
) -> LoadResult:
    """T-2 fix: aggregates raw rows from EVERY file in `paths` before
    deriving other_skills, instead of calling load_taxonomy() once per
    file (which only ever sees one file's rows when grouping by role_id).

    Root cause this fixes: ingest_raw_directory() used to loop over the
    taxonomy folder's files and call load_taxonomy() once per file. If a
    role's skills were split across two taxonomy files (e.g. an
    incremental update that only touches some roles), other_skills for
    any node would only ever be derived from whichever file that specific
    row happened to load from -- silently degrading disambiguation
    quality for a role updated incrementally, with no error or warning.
    This is currently a latent trap rather than an active bug (the
    shipped taxonomy is a single file), but it's a real risk for any
    future multi-file/incremental taxonomy update.

    Each row still remembers which file it came from (for accurate error
    messages), but expand_taxonomy_edge_list() runs exactly once over the
    full combined row set, so other_skills for a role split across files
    is derived from ALL of that role's skills, not just the ones that
    happened to be in the same file.
    """
    tagged_rows: list[tuple[str, dict]] = []
    for path in paths:
        for r in read_rows(path):
            tagged_rows.append((path, remap_headers(dict(r), TAXONOMY_ALIASES)))

    expanded = expand_taxonomy_edge_list([r for _, r in tagged_rows])
    # expand_taxonomy_edge_list preserves row order and count 1:1, so
    # zipping back against the original per-row source path is safe.
    sources = [path for path, _ in tagged_rows]

    valid: list[TaxonomyNodeIn] = []
    errors: list[str] = []
    by_source: dict[str, list[dict]] = {}
    for path, row in zip(sources, expanded, strict=True):
        by_source.setdefault(path, []).append(row)

    for path, rows in by_source.items():
        result = _validate_taxonomy_rows(rows, path, skip_invalid=skip_invalid, field_defaults=field_defaults)
        valid.extend(result.valid)
        errors.extend(result.errors)
    return LoadResult(valid=valid, errors=errors)


def _validate_taxonomy_rows(
    rows: list[dict], path: str, *, skip_invalid: bool = True, field_defaults: dict | None = None
) -> LoadResult:
    valid: list[TaxonomyNodeIn] = []
    errors: list[str] = []
    for i, raw_row in enumerate(rows, start=1):
        row = _merge_defaults(dict(raw_row), field_defaults)
        _as_id_text(row, "role_id", "skill_id")
        _as_text(row, "role_name", "skill_name", "taxonomy_version", "skill_category", "proficiency", "reason")
        try:
            valid.append(TaxonomyNodeIn(**row))
        except ValidationError as e:
            msg = f"{path} record {i}: {e.errors()[0]['msg']}"
            if not skip_invalid:
                raise DataValidationError(msg, source=path, row=i) from e
            log.warning("taxonomy_row_invalid", extra={"source": path, "row": i, "error": str(e)})
            errors.append(msg)
    log.info("taxonomy_loaded", extra={"source": path, "valid": len(valid), "errors": len(errors)})
    return LoadResult(valid=valid, errors=errors)


def load_courses(path: str, *, skip_invalid: bool = True, field_defaults: dict | None = None) -> LoadResult:
    """
    Supported formats: .csv, .json, .txt, .xlsx
    Expected fields: course_id, source, source_type, title, description, tags, rating, review_count
    -- header names are tolerant of casing/spacing (CourseID, Course ID,
    course_id all work; see column_aliases.COURSE_ALIASES for the full list).
    tags may be a semicolon-separated string OR a native JSON/xlsx list.
    rating/review_count may be blank/missing -> None (never coerced to 0).
    field_defaults: applied only where the row doesn't already provide a
    non-blank value -- used by ingest_raw_directory() to inject `source`
    (and a fallback `source_type`) from the containing folder name.
    """
    valid: list[CourseIn] = []
    errors: list[str] = []
    rows = read_rows(path)
    for i, raw_row in enumerate(rows, start=1):
        row = remap_headers(dict(raw_row), COURSE_ALIASES)
        row = _merge_defaults(row, field_defaults)
        row = _merge_skill_columns_into_tags(row)
        _as_id_text(row, "course_id")
        _as_text(
            row,
            "source", "source_type", "title", "description", "url",
            "provider", "duration", "paid_unpaid", "certification", "level", "language", "instructors",
        )
        if not row.get("course_id"):
            derived = _derive_course_id(row)
            if derived:
                row["course_id"] = derived
        row["rating"] = row.get("rating") if row.get("rating") not in ("", None) else None
        row["review_count"] = row.get("review_count") if row.get("review_count") not in ("", None) else None
        row["url"] = row.get("url") if row.get("url") not in ("", None) else None
        for optional_field in ("provider", "duration", "paid_unpaid", "certification", "level", "language", "instructors"):
            if row.get(optional_field) == "":
                row[optional_field] = None
        if not row.get("provider"):
            # C-1 / DQ-2 fix: try to recover a real provider name from
            # the URL slug before giving up on this field entirely --
            # see backfill_provider_from_url()'s docstring for why this
            # matters for ranking quality and which vendor tokens are
            # trusted.
            backfilled = backfill_provider_from_url(row.get("url"))
            if backfilled:
                row["provider"] = backfilled
        # Fold any known alias/spelling of an onboarded official provider
        # (e.g. "AWS", "Amazon Web Services" -> "AWS Skill Builder") into
        # one canonical name -- see ingestion/provider_registry.py. A
        # provider not in that registry (including aggregator names and
        # any not-yet-onboarded vendor) passes through unchanged.
        row["provider"] = normalize_provider_name(row.get("provider"))
        try:
            valid.append(CourseIn(**row))
        except ValidationError as e:
            msg = f"{path} record {i}: {e.errors()[0]['msg']}"
            if not skip_invalid:
                raise DataValidationError(msg, source=path, row=i) from e
            log.warning("course_row_invalid", extra={"source": path, "row": i, "error": str(e)})
            errors.append(msg)
    log.info("courses_loaded", extra={"source": path, "valid": len(valid), "errors": len(errors)})
    return LoadResult(valid=valid, errors=errors)


def load_crosswalk(path: str) -> list[tuple[str, str, str, bool]]:
    """Supported formats: .csv, .json, .txt, .xlsx
    Expected fields: source_tag, role_id, skill_id, decision ('approve' -> approved=True)."""
    out: list[tuple[str, str, str, bool]] = []
    for raw_row in read_rows(path):
        row = remap_headers(dict(raw_row), TAXONOMY_ALIASES)
        approved = str(row.get("decision", "")).strip().lower() == "approve"
        out.append((
            _str_or_none(row.get("source_tag")) or "",
            clean_id(row.get("role_id")) or "",
            clean_id(row.get("skill_id")) or "",
            approved,
        ))
    return out


def load_authority(path: str) -> list[tuple[str, str, str, float]]:
    """Supported formats: .csv, .json, .txt, .xlsx
    Expected fields: role_id, skill_id, source_type, tier_score.
    Only include rows for nodes you've actually curated."""
    out: list[tuple[str, str, str, float]] = []
    for raw_row in read_rows(path):
        row = remap_headers(dict(raw_row), TAXONOMY_ALIASES)
        out.append((
            clean_id(row["role_id"]),
            clean_id(row["skill_id"]),
            _str_or_none(row["source_type"]),
            float(row["tier_score"]),
        ))
    return out


def load_provider_authority(path: str) -> list[tuple[str, float, str | None]]:
    """Supported formats: .csv, .json, .txt, .xlsx
    Expected fields: provider_name, prestige_score (0-1), tier_label (optional).
    This is the "authentic companies" curation list -- one row per
    recognized provider/company (Google, IBM, AWS, a university, ...) and
    how much ranking weight its backing should carry. A provider not
    listed here isn't penalized -- see ranking/provider_authority.py for
    how an unranked-but-present provider still gets a neutral baseline."""
    out: list[tuple[str, float, str | None]] = []
    for raw_row in read_rows(path):
        row = remap_headers(dict(raw_row), PROVIDER_AUTHORITY_ALIASES)
        name = _str_or_none(row.get("provider_name"))
        if not name:
            continue
        out.append((name, float(row["prestige_score"]), _str_or_none(row.get("tier_label"))))
    return out


def load_instructor_authority(path: str) -> list[tuple[str, float]]:
    """Supported formats: .csv, .json, .txt, .xlsx
    Expected fields: instructor_name, prestige_score (0-1).
    This is the "authentic instructors" curation list -- one row per
    individually recognized instructor. Same not-listed-isn't-penalized
    rule as load_provider_authority."""
    out: list[tuple[str, float]] = []
    for raw_row in read_rows(path):
        row = remap_headers(dict(raw_row), INSTRUCTOR_AUTHORITY_ALIASES)
        name = _str_or_none(row.get("instructor_name"))
        if not name:
            continue
        out.append((name, float(row["prestige_score"])))
    return out