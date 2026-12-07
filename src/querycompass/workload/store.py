"""Record a generated workload in the qc schema (qc.workload and qc.query).

Safe to run twice: the workload row is found by name and scale factor, and a query that is
already stored is skipped. Afterwards the number of queries stored for the workload must
equal the number in the generated file, so the database and the file cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import psycopg

from querycompass.workload.common import Workload


@dataclass(frozen=True)
class RecordResult:
    workload_id: int
    queries_inserted: int
    queries_existing: int


def record_workload(conn: psycopg.Connection, workload: Workload) -> RecordResult:
    """Insert the workload and its queries if missing. Commits on success, rolls back on error."""
    factor = Decimal(str(workload.scale_factor))
    try:
        row = conn.execute(
            "SELECT workload_id, generator_seed FROM qc.workload "
            "WHERE name = %s AND scale_factor = %s",
            (workload.name, factor),
        ).fetchone()
        if row is None:
            row = conn.execute(
                "INSERT INTO qc.workload (name, pg_schema, scale_factor, generator_seed, description) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING workload_id, generator_seed",
                (
                    workload.name,
                    workload.pg_schema,
                    factor,
                    workload.seed,
                    workload.description,
                ),
            ).fetchone()
        assert row is not None
        workload_id, stored_seed = row
        if stored_seed != workload.seed:
            raise ValueError(
                f"workload {workload.name} exists with seed {stored_seed}, not {workload.seed}"
            )

        inserted = 0
        for query in workload.queries:
            created = conn.execute(
                "INSERT INTO qc.query (workload_id, template_name, query_text) "
                "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING query_id",
                (workload_id, query.template, query.sql),
            ).fetchone()
            if created:
                inserted += 1

        stored = conn.execute(
            "SELECT count(*) FROM qc.query WHERE workload_id = %s", (workload_id,)
        ).fetchone()
        assert stored is not None
        if stored[0] != len(workload.queries):
            raise ValueError(
                f"qc has {stored[0]} queries for {workload.name} but the file has "
                f"{len(workload.queries)}. Use another seed or remove the old workload."
            )
    except Exception:
        conn.rollback()
        raise
    conn.commit()
    return RecordResult(workload_id, inserted, len(workload.queries) - inserted)
