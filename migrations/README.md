# Database migrations (Alembic)

DB-1 fix: this is the real migration framework this project previously
lacked. Schema evolution used to be handled entirely by
`db/repository.py::_sync_missing_columns`, a hand-rolled ADD-COLUMN-only
walker: it diffs `Base.metadata` against the live DB file and issues
`ALTER TABLE ADD COLUMN` for anything missing. That's fine for adding a
new nullable column (and is left in place, unchanged, as a zero-config
auto-heal for local/dev SQLite use) -- but SQLite's `ALTER TABLE` only
supports `ADD COLUMN`. It cannot rename a column, change a column's type,
or drop a column, so any of those changes previously required manual,
untested surgery directly on a live database file with no rollback path.

## Day to day

```bash
# after changing a model in src/course_matcher/db/models.py:
alembic revision --autogenerate -m "describe the change"
# review the generated migrations/versions/<hash>_*.py file -- autogenerate
# is a good first draft, not a guarantee, especially for SQLite (renames in
# particular are detected as a drop+add unless you edit the migration to use
# op.alter_column / op.batch_alter_table's rename support explicitly)

alembic upgrade head          # apply pending migrations
alembic downgrade -1          # undo the most recent one
alembic current               # what revision is this DB actually on
```

`alembic upgrade head` targets the same database the application itself
uses (`COURSE_MATCHER_DATABASE_URL` / `.env` -- see `migrations/env.py`,
which reads `course_matcher.config.settings.database_url` directly rather
than a separately-maintained URL in `alembic.ini`).

`render_as_batch=True` is set in `env.py` so that column renames/retypes/
drops work against SQLite at all (Alembic emulates them via a
table-rebuild); this is close to a no-op on Postgres, which supports
those operations natively.

## Existing (pre-Alembic) databases

A `course_matcher.db` file created before this fix (including the sample
DB shipped with this project) predates Alembic's `alembic_version`
tracking table. Since its schema already matches the initial migration
(`migrations/versions/*_initial_schema.py` -- generated directly from the
current `db/models.py`, not written by hand), stamp it as already being at
that revision rather than re-running the migration against it:

```bash
alembic stamp head
```

From that point on, every further schema change should go through a new
`alembic revision --autogenerate` + `alembic upgrade head`, not a
hand-edited `ALTER TABLE`. `_sync_missing_columns` still runs on every
`init_db()` call as a safety net for anyone who adds a column without
generating a migration, but it is no longer the primary or recommended
path for schema changes.
