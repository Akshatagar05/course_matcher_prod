"""
Structured logging. In production this is what a coverage gap, a
budget-target crossing, or an LLM batch failure actually gets *seen*
through -- not a print() statement into a console nobody's watching.

    from course_matcher.logging_config import get_logger
    log = get_logger(__name__)
    log.info("budget_target_exceeded", extra={"target_usd": 2.5, "running_cost": 2.71})
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from course_matcher.config import settings

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extras = {k: v for k, v in record.__dict__.items() if k not in _RESERVED}
        payload.update(extras)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


_configured = False


def _configure_root() -> None:
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if settings.log_json else logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"
    ))
    root = logging.getLogger()
    root.setLevel(settings.log_level)
    root.handlers = [handler]
    _configured = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    return logging.getLogger(name)
