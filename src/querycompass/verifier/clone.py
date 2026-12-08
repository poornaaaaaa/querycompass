"""A throw-away copy of the database: CREATE DATABASE ... TEMPLATE, used, then always dropped.

PostgreSQL can only copy a database that nothing else is connected to, so the source must be idle:
disconnect every session of yours first. If another session is attached the clone is refused with a
message that says how many; this code never terminates anyone's connection.
Only databases this module created (name starts with qc_clone_) are ever dropped.
"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from contextlib import contextmanager

import psycopg
from psycopg import sql

from querycompass.migrate import connection_kwargs

PREFIX = "qc_clone_"
MAINTENANCE_DB = "postgres"


class SourceBusy(RuntimeError):
    """Other sessions are connected to the source database, so it cannot be used as a template."""


def other_sessions(admin: psycopg.Connection, source: str) -> int:
    row = admin.execute(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
        (source,),
    ).fetchone()
    return int(row[0])


def clone_exists(admin: psycopg.Connection, name: str) -> bool:
    return (
        admin.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
        ).fetchone()
        is not None
    )


@contextmanager
def database_clone(source: str) -> Generator[str]:
    """Create qc_clone_<random> from `source`, yield its name, and drop it afterwards."""
    name = f"{PREFIX}{uuid.uuid4().hex[:10]}"
    admin = psycopg.connect(**connection_kwargs(MAINTENANCE_DB), autocommit=True)
    created = False
    try:
        busy = other_sessions(admin, source)
        if busy:
            raise SourceBusy(
                f"{busy} other session(s) are connected to {source!r}. CREATE DATABASE ... TEMPLATE "
                "needs the source to be idle: close psql sessions and running jobs, then retry."
            )
        try:
            admin.execute(
                sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(
                    sql.Identifier(name), sql.Identifier(source)
                )
            )
        except (
            psycopg.errors.ObjectInUse
        ) as exc:  # a session connected between the check and the copy
            raise SourceBusy(f"{source!r} became busy while cloning: {exc}") from exc
        created = True
        yield name
    finally:
        try:
            if created or clone_exists(admin, name):
                assert name.startswith(PREFIX)
                admin.execute(
                    sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(
                        sql.Identifier(name)
                    )
                )
        finally:
            admin.close()
