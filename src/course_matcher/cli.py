from __future__ import annotations

import click

from course_matcher.db import repository as repo
from course_matcher.db.engine import engine, session_scope
from course_matcher.ingestion.loaders import load_courses, load_crosswalk, load_taxonomy
from course_matcher.logging_config import get_logger
from course_matcher.matching.crosswalk import bootstrap_suggestions
from course_matcher.pipeline.run import run_pipeline

log = get_logger(__name__)


@click.group()
def cli():
    """Course recommendation matching engine."""


@cli.command()
def metadata_qa():
    """C-1 / DQ-2 fix: print per-source missing-metadata rates for the
    fields that directly weaken composite_score's ranking signal when
    absent (provider, rating, instructors) -- e.g. the report's
    confirmed 32%/44%/76% missing rates for the Coursera source. Run
    this after ingesting a new source to catch a completeness problem
    immediately, instead of only noticing it later as an unexplained
    ranking-quality difference."""
    with session_scope() as session:
        report = repo.get_metadata_completeness_report(session)
    if not report:
        click.echo("no courses ingested yet")
        return
    for source, stats in sorted(report.items()):
        click.echo(f"\n{source} ({stats['total']} courses):")
        for field in ("provider", "rating", "instructors"):
            click.echo(f"  missing {field}: {stats[f'missing_{field}']} ({stats[f'missing_{field}_pct']}%)")


@cli.command()
def init_db():
    """Create all tables (safe to run repeatedly)."""
    repo.init_db(engine)
    click.echo("database initialized")


@cli.command()
@click.argument("path")
def ingest_taxonomy(path: str):
    """Load the role/skill taxonomy from a .csv, .json, .txt, or .xlsx file."""
    result = load_taxonomy(path)
    with session_scope() as session:
        n = repo.upsert_taxonomy_nodes(session, result.valid)
    click.echo(f"upserted {n} taxonomy nodes ({len(result.errors)} rows skipped)")
    for err in result.errors:
        click.echo(f"  SKIPPED: {err}", err=True)


@cli.command()
@click.argument("raw_dir")
def ingest_raw(raw_dir: str):
    """Walk raw_dir/<source>/ subfolders, auto-tagging rows with the
    subfolder name as `source`. A subfolder named exactly
    'role_skill_mapping' is treated as taxonomy input, not courses.
    This is the manual-upload half of the architecture -- drop files in,
    run this, done."""
    from course_matcher.ingestion.raw_folder import ingest_raw_directory

    summary = ingest_raw_directory(raw_dir)
    for k, v in summary.items():
        click.echo(f"  {k}: {v}")


@cli.command()
@click.argument("path")
def ingest_courses(path: str):
    """Load canonical courses from a .csv, .json, .txt, or .xlsx file. Idempotent -- unchanged rows are no-ops."""
    result = load_courses(path)
    with session_scope() as session:
        new, changed = repo.upsert_courses(session, result.valid)
    click.echo(f"{new} new, {changed} changed, {len(result.errors)} rows skipped")
    for err in result.errors:
        click.echo(f"  SKIPPED: {err}", err=True)


@cli.command()
@click.argument("path")
def ingest_crosswalk(path: str):
    """Load a curated (approved/rejected) tag crosswalk from a .csv, .json, .txt, or .xlsx file."""
    entries = load_crosswalk(path)
    with session_scope() as session:
        n = repo.upsert_crosswalk_entries(session, entries)
    click.echo(f"upserted {n} crosswalk entries ({sum(1 for e in entries if e[3])} approved)")


@cli.command()
@click.option("--taxonomy-version", default="v1")
@click.option("--out", default="crosswalk_review.csv")
def bootstrap_crosswalk(taxonomy_version: str, out: str):
    """Suggest crosswalk candidates for every distinct tag currently in the
    courses table, for a human to review and approve."""
    with session_scope() as session:
        nodes = repo.load_taxonomy(session, taxonomy_version)
        courses = repo.load_courses(session)
    distinct_tags = sorted({tag for c in courses for tag in c.tags})
    path = bootstrap_suggestions(distinct_tags, nodes, out_csv=out)
    click.echo(f"wrote {path} -- review it, set decision=approve on the rows you want, then run ingest-crosswalk")


@cli.command()
@click.argument("path")
def ingest_authority(path: str):
    """Load curated authority tiers from a .csv, .json, .txt, or .xlsx file.
    Only include rows for nodes you've actually curated -- partial coverage is expected and handled correctly."""
    from course_matcher.ingestion.loaders import load_authority

    entries = load_authority(path)
    with session_scope() as session:
        n = repo.upsert_authority_entries(session, entries)
    click.echo(f"upserted {n} authority entries")


@cli.command()
@click.argument("path")
def ingest_provider_authority(path: str):
    """Load the "authentic companies" curation list (provider_name,
    prestige_score, tier_label) from a .csv, .json, .txt, or .xlsx file.
    Feeds the provider_authority ranking signal -- see
    ranking/provider_authority.py. A company not in this list isn't
    penalized, it just doesn't get the prestige bonus."""
    from course_matcher.ingestion.loaders import load_provider_authority

    entries = load_provider_authority(path)
    with session_scope() as session:
        n = repo.upsert_provider_authority_entries(session, entries)
    click.echo(f"upserted {n} authorized-provider entries")


@cli.command()
@click.argument("path")
def ingest_instructor_authority(path: str):
    """Load the "authentic instructors" curation list (instructor_name,
    prestige_score) from a .csv, .json, .txt, or .xlsx file. Same
    not-listed-isn't-penalized rule as ingest-provider-authority."""
    from course_matcher.ingestion.loaders import load_instructor_authority

    entries = load_instructor_authority(path)
    with session_scope() as session:
        n = repo.upsert_instructor_authority_entries(session, entries)
    click.echo(f"upserted {n} authorized-instructor entries")


@cli.command()
@click.option("--provider", default="groq")
@click.option("--model", default=None, help="Defaults to settings.llm_model")
def llm_usage(provider: str, model: str | None):
    """Show today's Tier-3 LLM request usage against the daily cap
    (settings.llm_request_hard_ceiling) -- read-only, doesn't call the
    API or affect the count. Useful for checking headroom before
    kicking off a run, or diagnosing why a run stopped early with
    llm_daily_limit_reached=true."""
    from course_matcher.matching.budget_governor import get_todays_llm_usage

    usage = get_todays_llm_usage(provider=provider, model=model)
    click.echo(f"  date:           {usage['usage_date']} (UTC)")
    click.echo(f"  provider/model: {usage['provider']} / {usage['model']}")
    click.echo(f"  requests used:  {usage['requests_used']}")
    if usage["daily_limit"] is None:
        click.echo("  daily limit:    none configured")
    else:
        click.echo(f"  daily limit:    {usage['daily_limit']}")
        click.echo(f"  remaining:      {usage['remaining']}")
        if usage["limit_reached"]:
            click.echo("  status:         LIMIT REACHED -- Tier 3 will stop submitting new requests until this resets (next UTC day)")
        else:
            click.echo("  status:         ok")
    click.echo(f"  tokens used:    {usage['tokens_used']}")
    if usage["daily_token_limit"] is None:
        click.echo("  token limit:    none configured")
    else:
        click.echo(f"  token limit:    {usage['daily_token_limit']}")
        click.echo(f"  tokens left:    {usage['tokens_remaining']}")
        if usage["token_limit_reached"]:
            click.echo("  token status:   LIMIT REACHED -- Tier 3 will stop submitting new requests until this resets (next UTC day)")
        else:
            click.echo("  token status:   ok")


@cli.command()
@click.option("--taxonomy-version", default="v1")
def run(taxonomy_version: str):
    """Run the full incremental matching + ranking pipeline."""
    summary = run_pipeline(taxonomy_version)
    for k, v in summary.items():
        click.echo(f"  {k}: {v}")


@cli.command()
@click.option("--taxonomy-version", default="v1")
@click.option("--role-id", default=None)
@click.option("--skill-id", default=None)
def show_top5(taxonomy_version: str, role_id: str | None, skill_id: str | None):
    """Print the current top-5 recommendations."""
    with session_scope() as session:
        recs = repo.get_top5(session, taxonomy_version, role_id, skill_id)
    current = None
    for r in recs:
        key = (r.role_name, r.skill_name)
        if key != current:
            click.echo(f"\n{r.role_name} / {r.skill_name}:")
            current = key
        reserved = "  <- reserved slot" if r.reserved_slot else ""
        prov = f", provider_authority={r.provider_authority_score:.3f}" if r.provider_authority_score is not None else ""
        click.echo(f"  {r.rank}. [{r.source_type}] {r.title} (composite={r.composite_score:.3f}{prov}){reserved}")


@cli.command()
@click.option("--taxonomy-version", default="v1")
@click.option("--role-id", default=None)
def show_mapping_rows(taxonomy_version: str, role_id: str | None):
    """Print raw Tier 1/2/3 mapping rows, grouped role -> skill -> course
    (see repository.load_mapping_rows -- ordered at the query level, not
    left in whatever order they happened to be resolved/inserted in)."""
    with session_scope() as session:
        rows = repo.load_mapping_rows(session, taxonomy_version)
    if role_id:
        rows = [r for r in rows if r["role_id"] == role_id]
    current = None
    for r in rows:
        key = (r["role_name"], r["skill_name"])
        if key != current:
            click.echo(f"\n{r['role_name']} / {r['skill_name']}:")
            current = key
        click.echo(f"  [{r['method']}] {r['course_id']} (relevance={r['relevance_score']:.3f})")


@cli.command()
@click.option("--taxonomy-version", default="v1")
def show_gaps(taxonomy_version: str):
    """Print current coverage gaps -- nodes where no course cleared the relevance floor."""
    from sqlalchemy import select

    from course_matcher.db.models import CoverageGap

    with session_scope() as session:
        gaps = session.scalars(select(CoverageGap).where(CoverageGap.taxonomy_version == taxonomy_version)).all()
    if not gaps:
        click.echo("no coverage gaps")
    for g in gaps:
        click.echo(f"  {g.role_name} / {g.skill_name}")


@cli.command()
@click.option("--taxonomy-version", default="v1")
@click.option("--out", default="recommendations.json")
def export_json(taxonomy_version: str, out: str):
    """Write the current top-5 recommendations to a nested JSON file:
    role -> skill -> ranked list of {course_name, rating, description,
    url, confidence_score}. Reads whatever's currently in the
    recommendations table -- run `run` first if you want fresh results."""
    from course_matcher.export import export_recommendations_json

    with session_scope() as session:
        path = export_recommendations_json(session, taxonomy_version, out_path=out)
    click.echo(f"wrote {path}")


if __name__ == "__main__":
    cli()