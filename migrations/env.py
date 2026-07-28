from __future__ import annotations

import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import engine_from_config, pool

# DB-1 fix: wire Alembic to the project's actual models/config instead of
# leaving target_metadata as None (which would make `alembic revision
# --autogenerate` produce empty, useless migrations). This is the real
# migration framework this project has never had -- schema evolution was
# previously handled entirely by db/repository.py::_sync_missing_columns,
# a hand-rolled ADD-COLUMN-only walker that works for adding a nullable
# column but cannot rename, retype, or drop one (SQLite's ALTER TABLE
# only supports ADD COLUMN). _sync_missing_columns is left in place
# unchanged -- it's still useful as a zero-config auto-heal for local/dev
# SQLite use -- but any REAL schema change (rename, retype, drop, a
# Postgres deployment) should now go through an Alembic migration
# instead of hand-editing the DB file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from course_matcher.config import settings  # noqa: E402
from course_matcher.db.models import Base  # noqa: E402

# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Use the project's real database URL (COURSE_MATCHER_DATABASE_URL / .env)
# instead of whatever static value is in alembic.ini, so `alembic upgrade
# head` always targets the same database the application itself would --
# no separate URL to keep in sync by hand.
config.set_main_option("sqlalchemy.url", settings.database_url)

target_metadata = Base.metadata

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        # SQLite can't ALTER TABLE beyond ADD COLUMN natively -- batch
        # mode has Alembic emulate rename/retype/drop by rebuilding the
        # table, which is what actually makes those migrations possible
        # against course_matcher.db's default sqlite:/// URL.
        render_as_batch=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.

    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata, render_as_batch=True
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
