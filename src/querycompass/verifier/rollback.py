"""The SQL that applies a recommendation and the script that undoes it.

The index gets a fixed name, qc_rec_<candidate_id>, in the table's schema, so the rollback script
names exactly what the recommendation created. The verifier runs every rollback script on the clone
and checks that the clone's index list is back to what it was, so a script that is handed to a user
has been tested.
"""

from __future__ import annotations

from pathlib import Path

import psycopg
from psycopg import sql

from querycompass.baselines.common import StoredCandidate

PREFIX = "qc_rec_"


def index_name(candidate_id: int) -> str:
    return f"{PREFIX}{candidate_id}"


def create_statement(
    schema: str, stored: StoredCandidate, concurrently: bool = False
) -> sql.Composed:
    return sql.SQL("CREATE INDEX {c}{name} ON {table} ({cols})").format(
        c=sql.SQL("CONCURRENTLY ") if concurrently else sql.SQL(""),
        name=sql.Identifier(index_name(stored.candidate_id)),
        table=sql.Identifier(schema, stored.table),
        cols=sql.SQL(", ").join(sql.Identifier(c) for c in stored.columns),
    )


def rollback_script(
    conn: psycopg.Connection,
    schema: str,
    stored: StoredCandidate,
    recommendation_id: int | None = None,
    note: str = "",
) -> str:
    """The text of the rollback script for one recommended index (one DROP statement)."""
    create = create_statement(schema, stored, concurrently=True).as_string(conn)
    drop = sql.SQL("DROP INDEX CONCURRENTLY IF EXISTS {};").format(
        sql.Identifier(schema, index_name(stored.candidate_id))
    ).as_string(conn)  # fmt: skip
    who = (
        f"recommendation {recommendation_id}"
        if recommendation_id is not None
        else "a recommendation"
    )
    lines = [
        f"-- QueryCompass rollback for {who}: candidate {stored.candidate_id}, {stored.candidate}",
        f"-- Undoes: {create};",
        "-- DROP INDEX CONCURRENTLY cannot run inside a transaction block: run this file as it is",
        "-- (psql -f), not wrapped in BEGIN/COMMIT. Safe to run twice (IF EXISTS).",
    ]
    if note:
        lines.append(f"-- {note}")
    return "\n".join(lines) + "\n" + drop + "\n"


def write_script(directory: Path, name: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(text)
    return path


def run_script(conn: psycopg.Connection, text: str) -> None:
    """Execute a rollback script on a connection in autocommit mode."""
    if not conn.autocommit:
        raise ValueError("rollback scripts must run in autocommit mode")
    conn.execute(text)


def index_names(conn: psycopg.Connection, schema: str) -> list[str]:
    rows = conn.execute(
        "SELECT indexname FROM pg_indexes WHERE schemaname = %s ORDER BY indexname",
        (schema,),
    ).fetchall()
    return [r[0] for r in rows]
