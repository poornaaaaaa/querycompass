"""Collector logic: read pg_stat_statements, store queries, snapshots and baseline plans in qc.

Safe to run twice:
  - a query is looked up by its pg_stat_statements queryid or its text hash before inserting;
  - a new snapshot is stored only if the counters changed since the last one;
  - a baseline plan is stored once per query, and EXPLAIN is skipped when it already exists.

EXPLAIN is never run with ANALYZE here, so no collected query is executed. Statements that
contain $1, $2 ... (which is how pg_stat_statements stores them) are explained with
GENERIC_PLAN (PostgreSQL 16+). A generic plan does not know the constant values, so its
estimates can differ from the plan a real run would get. That is a known limitation.

A placeholder that is a whole CASE branch, as in sum(CASE WHEN ... THEN $2 ELSE $3 END), has no
type the planner can infer: it becomes text and sum(text) does not exist. When planning fails
like that, the statement is planned once more with those branch placeholders cast to numeric.
The original constants (TPC-H q12 uses 1 and 0) are numbers, and the plan's shape does not depend
on the type of a constant in the select list.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from decimal import Decimal

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

PARAM_RE = re.compile(r"\$\d+")
# Statements that are not workload queries: our own bookkeeping and the system catalogs.
INTERNAL_RE = re.compile(
    r"\b(pg_stat_statements|pg_catalog|information_schema|pg_database|qc\.)",
    re.IGNORECASE,
)

READ_STATEMENTS_SQL = """
SELECT s.queryid,
       min(s.query)                          AS query,
       sum(s.calls)::bigint                  AS calls,
       sum(s.total_exec_time)                AS total_exec_time_ms,
       sum(s.rows)::bigint                   AS rows_returned,
       sum(s.shared_blks_hit)::bigint        AS shared_blks_hit,
       sum(s.shared_blks_read)::bigint       AS shared_blks_read
FROM pg_stat_statements s
JOIN pg_database d ON d.oid = s.dbid
WHERE d.datname = current_database() AND s.queryid IS NOT NULL
GROUP BY s.queryid
ORDER BY s.queryid
"""


@dataclass(frozen=True)
class Statement:
    """One row of pg_stat_statements, added up over users for one queryid."""

    queryid: int
    query: str
    calls: int
    total_exec_time_ms: float
    rows_returned: int
    shared_blks_hit: int
    shared_blks_read: int


@dataclass
class Report:
    """What one collector run did. Counts of rows added, not totals in the tables."""

    statements_seen: int = 0
    statements_skipped: int = 0
    queries_inserted: int = 0
    queries_existing: int = 0
    snapshots_inserted: int = 0
    snapshots_unchanged: int = 0
    plans_inserted: int = 0
    plans_existing: int = 0
    plans_failed: int = 0
    failures: list[str] = field(default_factory=list)


# ---------- pure helpers (no database) ----------


def normalize_sql(text: str) -> str:
    """Collapse whitespace and drop a trailing semicolon. Used for hashing only."""
    return " ".join(text.split()).rstrip(";").strip()


def fingerprint(queryid: int, text: str) -> str:
    """Stable id of a query: the pg_stat_statements queryid plus a hash of the normalized text."""
    digest = hashlib.sha256(normalize_sql(text).encode("utf-8")).hexdigest()[:16]
    return f"{queryid}-{digest}"


def is_collectable(text: str) -> bool:
    """True for plain SELECT / WITH statements that are not about the system catalogs."""
    stripped = text.lstrip().lower()
    if not stripped.startswith(("select", "with")):
        return False
    return INTERNAL_RE.search(text) is None


def needs_generic_plan(text: str) -> bool:
    """True if the statement has $n placeholders and so cannot use a plain EXPLAIN."""
    return PARAM_RE.search(text) is not None


def parse_plan(plan: object) -> tuple[str, float]:
    """Check the shape of EXPLAIN (FORMAT JSON) output. Returns (root node type, total cost)."""
    if not isinstance(plan, list) or len(plan) != 1 or not isinstance(plan[0], dict):
        raise ValueError("EXPLAIN JSON must be a list with exactly one object")
    root = plan[0].get("Plan")
    if (
        not isinstance(root, dict)
        or "Node Type" not in root
        or "Total Cost" not in root
    ):
        raise ValueError("EXPLAIN JSON object has no valid 'Plan' node")
    return str(root["Node Type"]), float(root["Total Cost"])


# ---------- database functions ----------


def read_statements(conn: psycopg.Connection) -> list[Statement]:
    """Read pg_stat_statements for the current database."""
    rows = conn.execute(READ_STATEMENTS_SQL).fetchall()
    return [Statement(*row) for row in rows]


# pg_stat_statements replaces the string of a typed literal too: DATE '1998-04-23' is stored as
# DATE $1, which is not valid SQL. CAST($1 AS date) means the same and can be planned.
TYPED_PARAM_RE = re.compile(
    r"\b(date|timestamptz|timestamp|time|interval)\s+(\$\d+)\b", re.IGNORECASE
)


def cast_typed_params(text: str) -> str:
    """Rewrite DATE $1, INTERVAL $2 ... as CAST($1 AS date), CAST($2 AS interval) ..."""
    return TYPED_PARAM_RE.sub(
        lambda m: f"CAST({m.group(2)} AS {m.group(1).lower()})", text
    )


# A placeholder that is a whole CASE branch: THEN $2 followed by WHEN, ELSE or END.
CASE_BRANCH_PARAM_RE = re.compile(
    r"\b(THEN|ELSE)\s+(\$\d+)(?=\s+(?:WHEN|ELSE|END)\b)", re.IGNORECASE
)


def cast_case_branch_params(text: str) -> str:
    """Rewrite THEN $2 / ELSE $3 (whole CASE branches) as THEN CAST($2 AS numeric) ..."""
    return CASE_BRANCH_PARAM_RE.sub(
        lambda m: f"{m.group(1)} CAST({m.group(2)} AS numeric)", text
    )


def _explain(conn: psycopg.Connection, text: str) -> list:
    options = "GENERIC_PLAN, FORMAT JSON" if needs_generic_plan(text) else "FORMAT JSON"
    query = sql.SQL("EXPLAIN ({}) ").format(sql.SQL(options)) + sql.SQL(
        text.strip().rstrip(";")
    )
    row = conn.execute(query).fetchone()
    assert row is not None
    return row[0]


def explain_json(conn: psycopg.Connection, text: str) -> list:
    """EXPLAIN (FORMAT JSON) without ANALYZE: the statement is planned, never run.

    If a generic plan fails because a function has no version for an untyped placeholder,
    it is retried once with CASE-branch placeholders cast to numeric (see the module notes).
    """
    if not needs_generic_plan(text):
        return _explain(conn, text)
    text = cast_typed_params(text)
    fallback = cast_case_branch_params(text)
    if fallback == text:
        return _explain(conn, text)
    try:
        with conn.transaction():  # a savepoint, so the retry can run after a failure
            return _explain(conn, text)
    except psycopg.errors.UndefinedFunction:
        return _explain(conn, fallback)


def get_or_create_workload(
    conn: psycopg.Connection, name: str, scale_factor: float, seed: int
) -> int:
    """Return the workload_id for (name, scale_factor), creating the row if needed."""
    factor = Decimal(str(scale_factor))
    row = conn.execute(
        "SELECT workload_id FROM qc.workload WHERE name = %s AND scale_factor = %s",
        (name, factor),
    ).fetchone()
    if row:
        return row[0]
    row = conn.execute(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES (%s, %s, %s) "
        "RETURNING workload_id",
        (name, factor, seed),
    ).fetchone()
    assert row is not None
    return row[0]


def _find_query(
    conn: psycopg.Connection, workload_id: int, stmt: Statement
) -> int | None:
    row = conn.execute(
        "SELECT query_id FROM qc.query WHERE workload_id = %s "
        "AND (pg_queryid = %s OR md5(query_text) = md5(%s)) ORDER BY query_id LIMIT 1",
        (workload_id, stmt.queryid, stmt.query.strip()),
    ).fetchone()
    return row[0] if row else None


def upsert_query(
    conn: psycopg.Connection, workload_id: int, stmt: Statement
) -> tuple[int, bool]:
    """Return (query_id, created). Reuses the existing row if the query is already stored."""
    found = _find_query(conn, workload_id, stmt)
    if found is not None:
        return found, False
    row = conn.execute(
        "INSERT INTO qc.query (workload_id, pg_queryid, query_text) VALUES (%s, %s, %s) "
        "ON CONFLICT DO NOTHING RETURNING query_id",
        (workload_id, stmt.queryid, stmt.query.strip()),
    ).fetchone()
    if row:
        return row[0], True
    found = _find_query(
        conn, workload_id, stmt
    )  # a conflicting row appeared in between
    if found is None:
        raise RuntimeError(f"could not store or find query {stmt.queryid}")
    return found, False


def add_snapshot_if_changed(
    conn: psycopg.Connection, query_id: int, stmt: Statement
) -> bool:
    """Store a new snapshot unless the counters equal the latest one. Returns True if stored."""
    values = (
        stmt.calls,
        stmt.total_exec_time_ms,
        stmt.rows_returned,
        stmt.shared_blks_hit,
        stmt.shared_blks_read,
    )
    latest = conn.execute(
        "SELECT calls, total_exec_time_ms, rows_returned, shared_blks_hit, shared_blks_read "
        "FROM qc.snapshot WHERE query_id = %s ORDER BY snapshot_no DESC LIMIT 1",
        (query_id,),
    ).fetchone()
    if latest is not None and tuple(latest) == values:
        return False
    conn.execute(
        "INSERT INTO qc.snapshot (query_id, snapshot_no, calls, total_exec_time_ms, "
        "rows_returned, shared_blks_hit, shared_blks_read) "
        "SELECT %s, COALESCE(max(snapshot_no), 0) + 1, %s, %s, %s, %s, %s "
        "FROM qc.snapshot WHERE query_id = %s",
        (query_id, *values, query_id),
    )
    return True


def has_baseline_plan(conn: psycopg.Connection, query_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM qc.plan_capture WHERE query_id = %s AND candidate_id IS NULL "
        "AND plan_kind = 'baseline' AND with_analyze = false",
        (query_id,),
    ).fetchone()
    return row is not None


def store_baseline_plan(conn: psycopg.Connection, query_id: int, plan: list) -> bool:
    """Store the baseline plan. Returns False if one already existed (nothing changes)."""
    parse_plan(plan)  # refuse malformed plans before they reach the table
    row = conn.execute(
        "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, plan_json) "
        "VALUES (%s, NULL, 'baseline', false, %s) ON CONFLICT DO NOTHING RETURNING plan_id",
        (query_id, Jsonb(plan)),
    ).fetchone()
    return row is not None


def collect(
    conn: psycopg.Connection,
    workload_id: int,
    statements: Iterable[Statement],
    explain: Callable[[str], list],
) -> Report:
    """Store queries, snapshots and baseline plans. Commits when everything is done.

    `explain` turns a statement text into EXPLAIN JSON; it is a parameter so tests can pass
    frozen plans. A statement whose EXPLAIN fails is reported and skipped, not fatal.
    """
    report = Report()
    for stmt in statements:
        report.statements_seen += 1
        if not is_collectable(stmt.query):
            report.statements_skipped += 1
            continue

        query_id, created = upsert_query(conn, workload_id, stmt)
        if created:
            report.queries_inserted += 1
        else:
            report.queries_existing += 1

        if add_snapshot_if_changed(conn, query_id, stmt):
            report.snapshots_inserted += 1
        else:
            report.snapshots_unchanged += 1

        if has_baseline_plan(conn, query_id):
            report.plans_existing += 1
            continue
        try:
            with (
                conn.transaction()
            ):  # a savepoint: a failed EXPLAIN must not abort the run
                plan = explain(stmt.query)
                stored = store_baseline_plan(conn, query_id, plan)
        except (psycopg.Error, ValueError) as exc:
            report.plans_failed += 1
            report.failures.append(f"{fingerprint(stmt.queryid, stmt.query)}: {exc}")
            continue
        if stored:
            report.plans_inserted += 1
        else:
            report.plans_existing += 1
    conn.commit()
    return report


def table_counts(conn: psycopg.Connection) -> dict[str, int]:
    """Row counts of the tables the collector writes to."""
    counts = {}
    for table in ("workload", "query", "snapshot", "plan_capture"):
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM qc.{}").format(sql.Identifier(table))
        ).fetchone()
        assert row is not None
        counts[table] = row[0]
    return counts
