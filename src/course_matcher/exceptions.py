"""
A flat, specific exception hierarchy. The point isn't ceremony -- it's
that callers (the CLI, the pipeline orchestrator, eventually an Airflow
task) can catch DataValidationError vs. LLMArbitrationError vs.
DatabaseError and react differently: a bad CSV row shouldn't abort an
entire ingestion run, a transient batch API error should retry, a schema
mismatch should not.
"""


class CourseMatcherError(Exception):
    """Base class for every error this package raises on purpose."""


class DataValidationError(CourseMatcherError):
    """A row of input data failed validation. Carries enough context
    (source file, row number, field) to fix the data without re-deriving
    what went wrong from a stack trace."""

    def __init__(self, message: str, *, source: str | None = None, row: int | None = None):
        self.source = source
        self.row = row
        location = f" ({source}, row {row})" if source else ""
        super().__init__(f"{message}{location}")


class TaxonomyNotFoundError(CourseMatcherError):
    """Referenced a role_id/skill_id pair that doesn't exist in the loaded taxonomy."""


class EmbeddingError(CourseMatcherError):
    """The embedding backend failed to fit or transform text."""


class LLMArbitrationError(CourseMatcherError):
    """Tier 3 LLM call failed after retries, or a batch didn't finish
    within the configured poll timeout."""


class BudgetExceededError(CourseMatcherError):
    """Raised only if a hard_ceiling_usd is configured and hit -- the soft
    target on its own never raises, it only logs."""


class DatabaseError(CourseMatcherError):
    """Wraps SQLAlchemy errors at the repository boundary so callers don't
    need to import SQLAlchemy just to catch a persistence failure."""
