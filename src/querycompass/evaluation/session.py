"""A timing session with the same rules as the label run (docs/evaluation_protocol.md section 4).

Autocommit, one advisory lock per workload (the same lock the label run takes, so the two can never
overlap), parallel query off, the workload's schema first on the search path, and a statement
timeout. Everything is put back afterwards. Only indexes made by this evaluation are ever built,
and they are dropped again, also after an error.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import psycopg
from psycopg import sql

from querycompass.baselines.common import WorkloadInfo
from querycompass.labels.run import (
    LOCK_KEY,
    Settings,
    drop_leftover_indexes,
    timeout_ms,
)

RESET = ("statement_timeout", "search_path", "max_parallel_workers_per_gather")


def set_session(conn: psycopg.Connection, name: str, value: str) -> None:
    conn.execute("SELECT set_config(%s, %s, false)", (name, value))


@contextmanager
def timing_session(
    conn: psycopg.Connection, workload: WorkloadInfo, settings: Settings
) -> Generator[None]:
    conn.rollback()  # end any read transaction before switching to autocommit
    previous = conn.autocommit
    conn.autocommit = True
    locked = conn.execute(
        "SELECT pg_try_advisory_lock(%s, %s)", (LOCK_KEY, workload.workload_id)
    ).fetchone()
    if not locked or not locked[0]:
        conn.autocommit = previous
        raise RuntimeError(
            "a label run or another evaluation is working on this workload"
        )
    try:
        set_session(conn, "max_parallel_workers_per_gather", "0")
        set_session(
            conn,
            "search_path",
            sql.SQL("{}, public")
            .format(sql.Identifier(workload.schema))
            .as_string(conn),
        )
        set_session(conn, "statement_timeout", timeout_ms(settings))
        drop_leftover_indexes(conn, workload.schema)
        yield
    finally:
        try:
            for name in RESET:
                conn.execute(sql.SQL("RESET {}").format(sql.Identifier(name)))
            conn.execute(
                "SELECT pg_advisory_unlock(%s, %s)", (LOCK_KEY, workload.workload_id)
            )
        except psycopg.Error:  # a closed connection releases the lock by itself
            pass
        conn.autocommit = previous
