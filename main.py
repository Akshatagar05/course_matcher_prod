#!/usr/bin/env python3
"""
The one file to run. Does everything, in order:

    1. Initialize the database (safe to run repeatedly)
    2. Ingest raw/<source>/ folders (courses + taxonomy)
    3. Ingest crosswalk.csv (if present)
    4. Ingest authority.csv (if present)
    5. Ingest provider_authority.csv / instructor_authority.csv (if present)
    6. Run the matching + ranking pipeline (incremental -- only touches new/changed courses)
    7. Print the top 5 per (role, skill), and any coverage gaps

    python main.py

Ships pre-configured against the included sample data (data/raw/,
data/crosswalk.csv, data/authority.csv, data/authority/provider_authority.csv,
data/authority/instructor_authority.csv) so this works immediately with
zero setup. To point it at your real data, either replace those same
paths with your own files, or override the paths via environment
variables / a .env file (same mechanism as every other setting in this
project -- see .env.example):

    COURSE_MATCHER_RAW_DIR=/path/to/your/raw
    COURSE_MATCHER_CROSSWALK_FILE=/path/to/your/crosswalk.csv
    COURSE_MATCHER_AUTHORITY_FILE=/path/to/your/authority.csv
    COURSE_MATCHER_PROVIDER_AUTHORITY_FILE=/path/to/your/provider_authority.csv
    COURSE_MATCHER_INSTRUCTOR_AUTHORITY_FILE=/path/to/your/instructor_authority.csv

Re-running this is always safe -- ingestion and the pipeline are both
idempotent. A second run with nothing changed will report
`courses_reprocessed: 0` and cost nothing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Defensive path setup so this also works from a clone that hasn't been
# `pip install -e .`-ed yet. Harmless no-op once the package is installed.
sys.path.insert(0, str(Path(__file__).parent / "src"))

from sqlalchemy import select  # noqa: E402

from course_matcher.db import repository as repo  # noqa: E402
from course_matcher.db.engine import engine, session_scope  # noqa: E402
from course_matcher.db.models import CoverageGap  # noqa: E402
from course_matcher.export import export_recommendations_json  # noqa: E402
from course_matcher.ingestion.loaders import (  # noqa: E402
    load_authority,
    load_crosswalk,
    load_instructor_authority,
    load_provider_authority,
)
from course_matcher.ingestion.raw_folder import ingest_raw_directory  # noqa: E402
from course_matcher.pipeline.run import run_pipeline  # noqa: E402

RAW_DIR = os.environ.get("COURSE_MATCHER_RAW_DIR", "data/raw")
CROSSWALK_FILE = os.environ.get("COURSE_MATCHER_CROSSWALK_FILE", "data/crosswalk.csv")
AUTHORITY_FILE = os.environ.get("COURSE_MATCHER_AUTHORITY_FILE", "data/authority.csv")
PROVIDER_AUTHORITY_FILE = os.environ.get("COURSE_MATCHER_PROVIDER_AUTHORITY_FILE", "data/authority/provider_authority.csv")
INSTRUCTOR_AUTHORITY_FILE = os.environ.get("COURSE_MATCHER_INSTRUCTOR_AUTHORITY_FILE", "data/authority/instructor_authority.csv")
TAXONOMY_VERSION = os.environ.get("COURSE_MATCHER_TAXONOMY_VERSION", "v1")
EXPORT_FILE = os.environ.get("COURSE_MATCHER_EXPORT_FILE", "recommendations.json")


def _header(step: str, title: str) -> None:
    print("\n" + "=" * 70)
    print(f"{step} -- {title}")
    print("=" * 70)


def main() -> None:
    _header("STEP 1/7", "initializing database")
    repo.init_db(engine)
    print("  done")

    _header("STEP 2/7", f"ingesting raw/ folder ({RAW_DIR})")
    if Path(RAW_DIR).is_dir():
        summary = ingest_raw_directory(RAW_DIR)
        for k, v in summary.items():
            print(f"  {k}: {v}")
    else:
        print(f"  no directory at {RAW_DIR!r} -- skipping (create it with source subfolders, or set COURSE_MATCHER_RAW_DIR)")

    _header("STEP 3/7", f"ingesting tag crosswalk ({CROSSWALK_FILE})")
    if Path(CROSSWALK_FILE).is_file():
        entries = load_crosswalk(CROSSWALK_FILE)
        with session_scope() as session:
            n = repo.upsert_crosswalk_entries(session, entries)
        print(f"  upserted {n} crosswalk entries ({sum(1 for e in entries if e[3])} approved)")
    else:
        print(f"  no file at {CROSSWALK_FILE!r} -- skipping (optional; set COURSE_MATCHER_CROSSWALK_FILE)")

    _header("STEP 4/7", f"ingesting authority curation ({AUTHORITY_FILE})")
    if Path(AUTHORITY_FILE).is_file():
        entries = load_authority(AUTHORITY_FILE)
        with session_scope() as session:
            n = repo.upsert_authority_entries(session, entries)
        print(f"  upserted {n} authority entries")
    else:
        print(f"  no file at {AUTHORITY_FILE!r} -- skipping (optional; partial/no coverage is handled correctly)")

    _header("STEP 5/7", "ingesting authentic company/instructor curation")
    if Path(PROVIDER_AUTHORITY_FILE).is_file():
        entries = load_provider_authority(PROVIDER_AUTHORITY_FILE)
        with session_scope() as session:
            n = repo.upsert_provider_authority_entries(session, entries)
        print(f"  {PROVIDER_AUTHORITY_FILE}: upserted {n} authorized-provider entries")
    else:
        print(f"  no file at {PROVIDER_AUTHORITY_FILE!r} -- skipping (optional; built-in seed list is used)")
    if Path(INSTRUCTOR_AUTHORITY_FILE).is_file():
        entries = load_instructor_authority(INSTRUCTOR_AUTHORITY_FILE)
        with session_scope() as session:
            n = repo.upsert_instructor_authority_entries(session, entries)
        print(f"  {INSTRUCTOR_AUTHORITY_FILE}: upserted {n} authorized-instructor entries")
    else:
        print(f"  no file at {INSTRUCTOR_AUTHORITY_FILE!r} -- skipping (optional; built-in seed list is used)")

    _header("STEP 6/7", "running match + rank pipeline")
    summary = run_pipeline(TAXONOMY_VERSION)
    for k, v in summary.items():
        print(f"  {k}: {v}")

    _header("RESULTS", "top 5 per (role, skill)")
    with session_scope() as session:
        recs = repo.get_top5(session, TAXONOMY_VERSION)
        gaps = session.scalars(select(CoverageGap).where(CoverageGap.taxonomy_version == TAXONOMY_VERSION)).all()

    current = None
    for r in recs:
        key = (r.role_name, r.skill_name)
        if key != current:
            print(f"\n{r.role_name} / {r.skill_name}:")
            current = key
        reserved = "  <- reserved slot" if r.reserved_slot else ""
        prov = f", provider_authority={r.provider_authority_score:.3f}" if r.provider_authority_score is not None else ""
        print(f"  {r.rank}. [{r.source_type}] {r.title} (composite={r.composite_score:.3f}{prov}){reserved}")

    if gaps:
        print("\nCoverage gaps (no course cleared the relevance floor):")
        for g in gaps:
            print(f"  - {g.role_name} / {g.skill_name}")

    _header("STEP 7/7", f"writing recommendations JSON ({EXPORT_FILE})")
    with session_scope() as session:
        path = export_recommendations_json(session, TAXONOMY_VERSION, out_path=EXPORT_FILE)
    print(f"  wrote {path}")


if __name__ == "__main__":
    main()