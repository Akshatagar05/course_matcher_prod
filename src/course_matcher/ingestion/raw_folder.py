"""
Implements the manual-upload half of the architecture as originally
specified: a `raw/` folder with one subfolder per source. Drop a file in
`raw/coursera/`, it gets ingested and tagged source="coursera" -- no need
to put a `source` column in the file yourself, though one there always
wins over the folder-inferred value.

    raw/
      coursera/
        batch1.csv
        batch2.json
      udemy/
        export.xlsx
      aws/
        catalog.json
      role_skill_mapping/       <- special-cased: taxonomy, not courses
        taxonomy.csv

    course-matcher ingest-raw raw/
"""
from __future__ import annotations

from pathlib import Path

from course_matcher.db import repository as repo
from course_matcher.db.engine import session_scope
from course_matcher.exceptions import DataValidationError
from course_matcher.ingestion.loaders import load_courses, load_taxonomy_multi
from course_matcher.ingestion.provider_registry import OFFICIAL_PROVIDER_CANONICAL_NAMES
from course_matcher.ingestion.readers import SUPPORTED_EXTENSIONS
from course_matcher.logging_config import get_logger

log = get_logger(__name__)

TAXONOMY_FOLDER_NAME = "role_skill_mapping"

# Fallback source_type when a file doesn't already provide one. Extend this
# as you onboard sources -- or just put a source_type column in the file
# itself, which always takes precedence over this map.
DEFAULT_SOURCE_TYPES: dict[str, str] = {
    "coursera": "aggregator",
    "udemy": "aggregator",
    "edx": "aggregator",
    "linkedin_learning": "aggregator",
    "pluralsight": "aggregator",
    "skillshare": "aggregator",
    "aws": "official",
    "google": "official",
    "microsoft": "official",
    "ibm": "official",
    # Newly onboarded official-vendor sources (see provider_registry.py for
    # the alias -> canonical-name resolution applied to these providers'
    # own `provider` column values).
    "oracle": "official",
    "cisco": "official",
}

# R-2 fix: source_type used to be derived ENTIRELY from the containing
# raw/<folder> name -- fine in the originally-assumed shape (one folder
# per vendor: raw/aws/, raw/google/, ...), but the actual ingested data
# only ever populates raw/coursera/ and raw/udemy/, both mapped to
# "aggregator" above, even for rows whose real `provider` column says
# IBM, Google, Microsoft, or AWS. Confirmed against the shipped sample
# data: `SELECT source_type, count(*) FROM courses` returned a single
# row, ('aggregator', 2905) -- 100% -- which meant the "reserved
# official slot" ranking logic in ranking/scoring.py::build_top5 and
# authority_for()'s official-tier score could never fire at all.
#
# This maps a course's own `provider` field (when it names one of these
# vendors) to "official" regardless of which folder it was ingested
# from, so a real IBM/Google/Microsoft/AWS course scraped into
# raw/coursera/ or raw/udemy/ (as the real catalogs are shaped) is
# still recognized as official-vendor content instead of being
# silently flattened to generic aggregator content by folder name alone.
OFFICIAL_PROVIDER_NAMES: frozenset[str] = frozenset({
    "aws", "amazon web services",
    "google", "google cloud",
    "microsoft",
    "ibm",
} | OFFICIAL_PROVIDER_CANONICAL_NAMES | {
    # Raw aliases for the newly onboarded providers -- loaders.py's
    # normalize_provider_name() already canonicalizes these before a
    # CourseIn is built, but a course.provider read from an
    # already-ingested DB row (or a caller that bypassed load_courses)
    # may still carry a raw alias, so both forms are recognized here.
    "oracle",
    "cisco", "cisco netacad",
    "google skills", "google cloud skills boost",
})


def _derive_source_type(provider: str | None, fallback_source_type: str | None) -> str | None:
    """A course whose `provider` names a known official vendor is
    "official" regardless of the folder-name-based fallback -- see
    OFFICIAL_PROVIDER_NAMES above (R-2 fix). Falls back to
    fallback_source_type (the folder-derived default) when the provider
    doesn't match a known vendor, preserving prior behavior for every
    other row."""
    if provider and provider.strip().lower() in OFFICIAL_PROVIDER_NAMES:
        return "official"
    return fallback_source_type


def ingest_raw_directory(raw_dir: str) -> dict:
    root = Path(raw_dir)
    if not root.is_dir():
        raise DataValidationError(f"{raw_dir!r} is not a directory", source=raw_dir)

    summary = {
        "sources_processed": 0,
        "files_processed": 0,
        "courses_new": 0,
        "courses_changed": 0,
        "rows_skipped": 0,
        "taxonomy_upserted": 0,
    }

    for subfolder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(f for f in subfolder.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS)
        if not files:
            log.info("raw_folder_empty_subfolder", extra={"subfolder": str(subfolder)})
            continue

        if subfolder.name == TAXONOMY_FOLDER_NAME:
            # T-2 fix: previously called load_taxonomy() once PER FILE,
            # so other_skills was only ever derived from whichever file a
            # given role's rows happened to load from -- a role split
            # across two taxonomy files got incomplete sibling-skill
            # context. load_taxonomy_multi() reads every file in this
            # folder first, then derives other_skills exactly once across
            # the full combined row set.
            result = load_taxonomy_multi([str(f) for f in files])
            with session_scope() as session:
                n = repo.upsert_taxonomy_nodes(session, result.valid)
            summary["taxonomy_upserted"] += n
            summary["rows_skipped"] += len(result.errors)
            summary["files_processed"] += len(files)
            for err in result.errors:
                log.warning("raw_folder_taxonomy_row_invalid", extra={"subfolder": str(subfolder), "error": err})
            summary["sources_processed"] += 1
            continue

        source_name = subfolder.name
        defaults = {"source": source_name}
        fallback_type = DEFAULT_SOURCE_TYPES.get(source_name.lower())
        if fallback_type:
            defaults["source_type"] = fallback_type

        for f in files:
            result = load_courses(str(f), field_defaults=defaults)
            for course in result.valid:
                derived = _derive_source_type(course.provider, course.source_type)
                if derived != course.source_type:
                    course.source_type = derived
            with session_scope() as session:
                new, changed = repo.upsert_courses(session, result.valid)
            summary["courses_new"] += new
            summary["courses_changed"] += changed
            summary["rows_skipped"] += len(result.errors)
            summary["files_processed"] += 1
            for err in result.errors:
                # A row missing source_type with no folder-level fallback shows up
                # here as a normal validation error -- same reporting path as
                # every other bad row, no special-cased error message needed.
                log.warning("raw_folder_course_row_invalid", extra={"file": str(f), "source": source_name, "error": err})

        summary["sources_processed"] += 1

    log.info("raw_folder_ingested", extra=summary)
    return summary
