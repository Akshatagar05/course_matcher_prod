"""
ARCH-2 fix: the Airflow DAG's alert task (dags/course_matcher_dag.py::
alert_on_coverage_gaps) used to be an explicit print() stub, with a
comment reading "Wire this to your real alerting (Slack/PagerDuty/email)."
Coverage-gap spikes, LLM daily-limit exhaustion, rate-limit-circuit trips,
and embedding-backend fallback all only ever produced structured log
lines -- a production incident (recommendation quality collapsing, quota
exhaustion, silent TF-IDF fallback) was only visible to someone manually
reading JSON logs, with no proactive detection.

This module is that real wiring: send_alert() always logs (so nothing
regresses relative to before) and additionally POSTs a JSON payload to
settings.alert_webhook_url when one is configured (Slack incoming
webhooks, PagerDuty Events API, and most "generic webhook" integrations
all accept a simple JSON POST -- this deliberately doesn't hardcode a
vendor-specific payload shape beyond that, since which vendor you use is
a deployment choice, not a code choice). A webhook failure is caught and
logged, never raised -- alerting must never be able to crash the run it's
trying to report on.

Wired into:
  - dags/course_matcher_dag.py::alert_on_coverage_gaps (ARCH-2's primary
    target)
  - matching/budget_governor.py: daily LLM limit reached, rate-limit
    circuit breaker tripped
  - matching/embedder.py: sentence-transformer backend falling back to
    TF-IDF (E-2)
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from course_matcher.config import settings
from course_matcher.logging_config import get_logger

log = get_logger(__name__)


def send_alert(event: str, message: str, *, severity: str = "warning", **context) -> None:
    """Report a production-incident-worthy event.

    Always logs at `severity` (mapped to the matching stdlib logging
    level) with `event` and `context` as structured fields -- this alone
    is a strict improvement over the print() stub it replaces, since it
    goes through the same structured logging pipeline as everything else
    in the app instead of an unstructured stdout line.

    Additionally POSTs {"event", "message", "severity", **context} as
    JSON to settings.alert_webhook_url when one is configured. No-op
    (log only) if it isn't -- this keeps local/dev/test runs silent by
    default, matching prior behavior, while making real alerting a
    one-line config change (COURSE_MATCHER_ALERT_WEBHOOK_URL=...) rather
    than a code change.
    """
    log_fn = {"info": log.info, "warning": log.warning, "error": log.error, "critical": log.error}.get(
        severity, log.warning
    )
    # NOTE: the extra dict's key is deliberately `alert_message`, not
    # `message` -- Python's logging module reserves `message` as a
    # LogRecord attribute it sets itself, and passing `extra={"message":
    # ...}` raises `KeyError: "Attempt to overwrite 'message' in
    # LogRecord"` at call time. Caught by test_phase2_fixes.py exercising
    # this function for real instead of only checking it doesn't raise
    # on import.
    log_fn(f"alert_{event}", extra={"alert_message": message, "severity": severity, **context})

    if not settings.alert_webhook_url:
        return

    payload = json.dumps({"event": event, "message": message, "severity": severity, **context}).encode("utf-8")
    req = urllib.request.Request(
        settings.alert_webhook_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=settings.alert_webhook_timeout_seconds):
            pass
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        # An alert delivery failure must never take down the run it's
        # reporting on -- log it and move on.
        log.error("alert_webhook_delivery_failed", extra={"event": event, "error": str(e)})
