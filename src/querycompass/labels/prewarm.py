"""Load a workload's tables and indexes into PostgreSQL's own cache before a timed block.

Why (docs/results_sf1/error_analysis.md section 6b): at SF 1 the TPC-H tables (1.47 GB) did not fit
in the default 128 MB of shared_buffers, so a "warm" run depended on the file cache of the Docker
VM, which macOS kept emptying. A query's no-index time then varied by about 2x between sets.

The fix, used with `--prewarm` on scripts/evaluate.py and scripts/verify.py:
  1. the server runs with a shared_buffers large enough for the whole schema (QC_SHARED_BUFFERS in
     docker-compose.yml);
  2. before every timed pass, every table, index and TOAST table of the workload's schema is read
     into shared_buffers with pg_prewarm (mode 'buffer');
  3. if the schema is larger than MAX_SHARE of shared_buffers the run stops before timing anything,
     because the data could not stay cached and the timings would be as unstable as before.

Large sequential scans use a small ring buffer, so they do not push prewarmed pages out of the cache.
CREATE EXTENSION pg_prewarm is run when needed (it ships with PostgreSQL; nothing is installed).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import psycopg
from psycopg import sql

log = logging.getLogger(__name__)

MAX_SHARE = 0.80  # the schema may use at most this share of shared_buffers; the rest is headroom


class CacheTooSmall(RuntimeError):
    """The workload's schema does not fit in shared_buffers with headroom."""


@dataclass(frozen=True)
class PrewarmReport:
    schema: str
    relations: int
    schema_bytes: int
    shared_buffers_bytes: int
    blocks_loaded: int

    @property
    def share(self) -> float:
        return self.schema_bytes / self.shared_buffers_bytes


def check_fits(
    schema: str,
    schema_bytes: int,
    shared_buffers_bytes: int,
    max_share: float = MAX_SHARE,
) -> None:
    """Raise CacheTooSmall unless schema_bytes <= max_share * shared_buffers_bytes. Pure."""
    if schema_bytes > max_share * shared_buffers_bytes:
        mb = 2**20
        need = schema_bytes / max_share / mb
        raise CacheTooSmall(
            f"schema {schema} needs {schema_bytes / mb:.0f} MB of cache but shared_buffers is "
            f"{shared_buffers_bytes / mb:.0f} MB; at most {max_share:.0%} may be used, so "
            f"shared_buffers must be at least {need:.0f} MB (set QC_SHARED_BUFFERS and restart "
            f"the database: docker compose up -d)"
        )


RELATIONS = """
SELECT c.oid::regclass::text, pg_relation_size(c.oid)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = %(schema)s AND c.relkind IN ('r', 'i', 'm')
UNION ALL
SELECT t.oid::regclass::text, pg_relation_size(t.oid)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_class t ON t.oid = c.reltoastrelid
WHERE n.nspname = %(schema)s AND c.relkind IN ('r', 'm')
ORDER BY 1
"""


def schema_relations(conn: psycopg.Connection, schema: str) -> list[tuple[str, int]]:
    """(name, bytes) of every table, index, materialized view and TOAST table of the schema."""
    return [
        (name, int(size)) for name, size in conn.execute(RELATIONS, {"schema": schema})
    ]


def shared_buffers_bytes(conn: psycopg.Connection) -> int:
    row = conn.execute(
        "SELECT pg_size_bytes(current_setting('shared_buffers'))"
    ).fetchone()
    assert row is not None
    return int(row[0])


def with_budget(schema_bytes: int, max_budget_pct: float) -> int:
    """The schema plus the indexes of the largest storage budget (a % of the schema). Pure."""
    return round(schema_bytes * (1 + max_budget_pct / 100.0))


def preflight(
    conn: psycopg.Connection,
    workload_names: list[str],
    max_budget_pct: float,
    max_share: float = MAX_SHARE,
) -> dict[str, int]:
    """Before a long run: each workload's schema, with its largest budget built, must fit.

    Raises CacheTooSmall at once, instead of hours later at the largest budget. Returns the bytes
    each schema needs.
    """
    buffers = shared_buffers_bytes(conn)
    needed: dict[str, int] = {}
    for name in workload_names:
        row = conn.execute(
            "SELECT pg_schema FROM qc.workload WHERE name = %s", (name,)
        ).fetchone()
        if row is None:
            raise ValueError(f"no workload named {name}")
        schema = row[0]
        total = sum(size for _, size in schema_relations(conn, schema))
        needed[schema] = with_budget(total, max_budget_pct)
        check_fits(schema, needed[schema], buffers, max_share)
    conn.rollback()  # leave no read transaction open
    return needed


def prewarm_function(conn: psycopg.Connection) -> sql.Composed:
    """The pg_prewarm call, qualified with the schema the extension lives in.

    CREATE EXTENSION without SCHEMA installs into the first schema of the search path, which in a
    timing session is the workload's schema (it put pg_prewarm in synth on 21 Dec 2026, and the
    TPC-H session, whose search path does not hold synth, then could not find it). So the extension
    is created in public when missing, and the call never depends on the search path.
    """
    conn.execute("CREATE EXTENSION IF NOT EXISTS pg_prewarm SCHEMA public")
    row = conn.execute(
        "SELECT n.nspname FROM pg_extension e "
        "JOIN pg_namespace n ON n.oid = e.extnamespace WHERE e.extname = 'pg_prewarm'"
    ).fetchone()
    assert row is not None
    return sql.SQL("SELECT {}.pg_prewarm(%s::regclass, 'buffer')").format(
        sql.Identifier(row[0])
    )


def prewarm_schema(
    conn: psycopg.Connection, schema: str, max_share: float = MAX_SHARE
) -> PrewarmReport:
    """Check that the schema fits, then read all of it into shared_buffers."""
    relations = schema_relations(conn, schema)
    total = sum(size for _, size in relations)
    buffers = shared_buffers_bytes(conn)
    check_fits(schema, total, buffers, max_share)
    call = prewarm_function(conn)
    blocks = 0
    for name, size in relations:
        if size == 0:
            continue
        row = conn.execute(call, (name,)).fetchone()
        blocks += int(row[0]) if row else 0
    report = PrewarmReport(schema, len(relations), total, buffers, blocks)
    log.info(
        "prewarmed %s: %d relations, %.0f MB (%.0f%% of shared_buffers), %d blocks",
        schema, report.relations, total / 2**20, 100 * report.share, blocks,
    )  # fmt: skip
    return report
