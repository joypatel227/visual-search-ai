"""Alembic migration environment configured for local SQLite."""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import event, pool

from backend.app.core.config import get_settings
from backend.app.core.storage import resolve_storage_paths
from backend.app.database import models as _models  # noqa: F401
from backend.app.database.base import Base
from backend.app.database.session import create_sqlite_engine

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _resolve_database_url() -> str:
    configured = (config.get_main_option("sqlalchemy.url") or "").strip()
    if configured:
        return configured
    db_file = resolve_storage_paths(get_settings()).database_file
    db_file.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_file.resolve().as_posix()}"


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url = _resolve_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        render_as_batch=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    configured = (config.get_main_option("sqlalchemy.url") or "").strip()
    if configured.startswith("sqlite:///"):
        db_path = configured.removeprefix("sqlite:///")
        connectable = create_sqlite_engine(db_path)
    elif configured:
        from sqlalchemy import engine_from_config

        connectable = engine_from_config(
            config.get_section(config.config_ini_section, {}),
            prefix="sqlalchemy.",
            poolclass=pool.NullPool,
        )

        @event.listens_for(connectable, "connect")
        def _set_fk_pragma(dbapi_connection: object, _record: object) -> None:
            cursor = dbapi_connection.cursor()  # type: ignore[attr-defined]
            try:
                cursor.execute("PRAGMA foreign_keys = ON;")
            finally:
                cursor.close()
    else:
        db_file = resolve_storage_paths(get_settings()).database_file
        connectable = create_sqlite_engine(db_file)

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                render_as_batch=True,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

