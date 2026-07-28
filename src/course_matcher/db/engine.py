from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from course_matcher.config import settings


def make_engine(database_url: str | None = None):
    url = database_url or settings.database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args)


engine = make_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    """
        with session_scope() as session:
            session.add(obj)
    Commits on clean exit, rolls back and re-raises on exception.

    PR-3 fix: was annotated `-> Session` instead of `-> Iterator[Session]`
    -- a @contextmanager-decorated generator function's return type
    annotation should describe what it yields wrapped in Generator/
    Iterator, not the yielded type directly. The wrong annotation was
    the single root cause behind mypy's "Need type annotation for
    session" error at every `with session_scope() as session:` call
    site across cli.py, pipeline/run.py, ingestion/raw_folder.py, and
    matching/budget_governor.py -- mypy couldn't infer `session`'s type
    from a contextmanager whose declared return type didn't actually
    describe a generator, so every call site needed its own workaround.
    Fixing it here resolves all of those without touching any call site.
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
