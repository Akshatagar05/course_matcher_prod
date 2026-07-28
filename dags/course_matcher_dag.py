"""
Deploy this file to your Airflow DAGs folder to get the monthly incremental
run scheduled for real. It is NOT runnable standalone -- it needs an actual
Airflow deployment (scheduler + webserver + metadata DB), which is
infrastructure this codebase doesn't provision. This file has never been
exercised against a real Airflow instance; treat it as a starting point
that needs integration testing in your environment, not a verified
deployable artifact.

Env vars (COURSE_MATCHER_DATABASE_URL, COURSE_MATCHER_GROQ_API_KEY,
COURSE_MATCHER_ALERT_WEBHOOK_URL, etc.) need to reach the worker executing
these tasks -- via Airflow Connections/Variables or your usual secrets
manager, not committed here.

ARCH-3 fix: ingest_new_courses() used to hardcode its source path
(/data/raw/latest_courses.csv), requiring a code edit to point it anywhere
else. It now reads the Airflow Variable course_matcher_ingest_source_path
instead -- set it once via the UI/CLI/API:

    airflow variables set course_matcher_ingest_source_path /path/to/latest_courses.csv

Unset, it falls back to the old hardcoded path, so an unconfigured
deployment behaves exactly as before.

    pip install "course-matcher[embeddings]" apache-airflow
"""
from __future__ import annotations

from datetime import timedelta

from airflow.decorators import dag, task
from airflow.utils.dates import days_ago

DEFAULT_ARGS = {
    "owner": "course-matcher",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


@dag(
    dag_id="course_matcher_monthly_run",
    default_args=DEFAULT_ARGS,
    schedule="@monthly",  # matches the cadence discussed in the architecture doc; tighten if freshness needs it
    start_date=days_ago(1),
    catchup=False,
    tags=["course-matcher"],
)
def course_matcher_monthly_run():
    @task
    def ingest_new_courses():
        # ARCH-3 fix: this path used to be hardcoded
        # (/data/raw/latest_courses.csv) with a comment telling whoever
        # deployed this DAG to edit the source file to change it -- the
        # only documented production-scheduling mechanism couldn't be
        # deployed without a code modification, and that modification
        # was entirely untested. Now read from an Airflow Variable
        # (course_matcher_ingest_source_path, settable via the Airflow
        # UI/CLI/API with no code deploy) with the old hardcoded value
        # as the default, so an unconfigured deployment behaves exactly
        # as before rather than silently doing nothing.
        from airflow.models import Variable

        from course_matcher.db import repository as repo
        from course_matcher.db.engine import session_scope
        from course_matcher.ingestion.loaders import load_courses

        source_path = Variable.get("course_matcher_ingest_source_path", default_var="/data/raw/latest_courses.csv")

        # Any of .csv / .json / .txt / .xlsx works here -- point this at
        # wherever that month's agent output or manual upload landed.
        result = load_courses(source_path)
        with session_scope() as session:
            new, changed = repo.upsert_courses(session, result.valid)
        return {"new": new, "changed": changed, "errors": len(result.errors)}

    @task
    def run_matching_and_ranking(taxonomy_version: str = "v1"):
        from course_matcher.pipeline.run import run_pipeline

        summary = run_pipeline(taxonomy_version)
        if summary["status"] != "succeeded":
            raise RuntimeError(f"pipeline run failed: {summary}")
        return summary

    @task
    def alert_on_coverage_gaps(run_summary: dict):
        # ARCH-2 fix: was a print()-only stub. send_alert() always logs
        # (structured, same pipeline as everything else) and additionally
        # posts to COURSE_MATCHER_ALERT_WEBHOOK_URL (Slack/PagerDuty/any
        # JSON-webhook receiver) when one is configured -- see
        # alerting.py for the full rationale.
        from course_matcher.alerting import send_alert

        if run_summary["coverage_gaps_found"] > 0:
            send_alert(
                "coverage_gaps_found",
                f"{run_summary['coverage_gaps_found']} coverage gaps -- investigate",
                severity="warning",
                coverage_gaps_found=run_summary["coverage_gaps_found"],
                run_id=run_summary.get("run_id"),
            )

    ingested = ingest_new_courses()
    summary = run_matching_and_ranking()
    ingested >> summary >> alert_on_coverage_gaps(summary)


course_matcher_monthly_run()
