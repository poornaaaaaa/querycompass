"""Database side of candidate generation: read the workload, generate, store in candidate_index.

Safe to run twice: a candidate is found by (workload, table, ordered column list) before it is
inserted, so a second run adds nothing. Nothing here builds an index; it only writes rows to
qc.candidate_index and qc.candidate_index_column (and, optionally, baseline plans to
qc.plan_capture, using the collector's functions).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import psycopg
from psycopg import sql

from querycompass.candidates.extract import Catalog, extract_column_uses
from querycompass.candidates.generate import (
    Candidate,
    ExistingIndex,
    candidates_for_query,
    merge_candidates,
)
from querycompass.collector import core as collector

CATALOG_SQL = """
SELECT c.table_name, c.column_name
FROM information_schema.columns c
JOIN information_schema.tables t
  ON t.table_schema = c.table_schema AND t.table_name = c.table_name
WHERE c.table_schema = %s AND t.table_type = 'BASE TABLE'
ORDER BY c.table_name, c.ordinal_position
"""

# Plain B-tree column indexes only (no hash, GIN, GiST, BRIN, expression or partial indexes),
# key columns in index order. Only a B-tree makes a B-tree candidate redundant.
EXISTING_INDEXES_SQL = """
SELECT c.relname, i.indisunique, array_agg(a.attname ORDER BY k.ord)
FROM pg_index i
JOIN pg_class c ON c.oid = i.indrelid
JOIN pg_class ic ON ic.oid = i.indexrelid
JOIN pg_am am ON am.oid = ic.relam AND am.amname = 'btree'
JOIN pg_namespace n ON n.oid = c.relnamespace
CROSS JOIN LATERAL unnest(i.indkey::int2[]) WITH ORDINALITY AS k(attnum, ord)
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = k.attnum
WHERE n.nspname = %s AND i.indisvalid AND i.indexprs IS NULL AND i.indpred IS NULL
  AND k.ord <= i.indnkeyatts
GROUP BY c.relname, i.indexrelid, i.indisunique
ORDER BY c.relname, i.indexrelid
"""

WORKLOAD_QUERIES_SQL = """
SELECT q.query_id, q.query_text, p.plan_json
FROM qc.query q
LEFT JOIN qc.plan_capture p
  ON p.query_id = q.query_id AND p.candidate_id IS NULL
 AND p.plan_kind = 'baseline' AND p.with_analyze = false
WHERE q.workload_id = %s
ORDER BY q.query_id
"""


@dataclass
class GenerationReport:
    workload: str
    queries: int = 0
    queries_with_plan: int = 0
    plans_captured: int = 0
    generated: int = 0  # distinct candidates over all queries
    inserted: int = 0
    already_stored: int = 0
    by_width: dict[int, int] = field(default_factory=dict)
    warnings: Counter = field(default_factory=Counter)


def load_catalog(conn: psycopg.Connection, schema: str) -> dict[str, frozenset[str]]:
    columns: dict[str, set[str]] = {}
    for table, column in conn.execute(CATALOG_SQL, (schema,)).fetchall():
        columns.setdefault(table.lower(), set()).add(column.lower())
    return {table: frozenset(names) for table, names in columns.items()}


def load_existing_indexes(conn: psycopg.Connection, schema: str) -> list[ExistingIndex]:
    rows = conn.execute(EXISTING_INDEXES_SQL, (schema,)).fetchall()
    return [
        ExistingIndex(table.lower(), tuple(c.lower() for c in cols), unique)
        for table, unique, cols in rows
    ]


def find_candidate(
    conn: psycopg.Connection, workload_id: int, candidate: Candidate
) -> int | None:
    row = conn.execute(
        "SELECT c.candidate_id FROM qc.candidate_index c "
        "WHERE c.workload_id = %s AND c.table_name = %s AND "
        "(SELECT array_agg(column_name ORDER BY position) FROM qc.candidate_index_column "
        " WHERE candidate_id = c.candidate_id) = %s::text[]",
        (workload_id, candidate.table, list(candidate.columns)),
    ).fetchone()
    return row[0] if row else None


def store_candidates(
    conn: psycopg.Connection, workload_id: int, candidates: list[Candidate]
) -> tuple[int, int]:
    """Insert the candidates that are not stored yet. Returns (inserted, already stored)."""
    inserted = existing = 0
    for candidate in candidates:
        if find_candidate(conn, workload_id, candidate) is not None:
            existing += 1
            continue
        row = conn.execute(
            "INSERT INTO qc.candidate_index (workload_id, table_name) VALUES (%s, %s) "
            "RETURNING candidate_id",
            (workload_id, candidate.table),
        ).fetchone()
        assert row is not None
        for position, column in enumerate(candidate.columns, start=1):
            conn.execute(
                "INSERT INTO qc.candidate_index_column (candidate_id, position, column_name) "
                "VALUES (%s, %s, %s)",
                (row[0], position, column),
            )
        inserted += 1
    return inserted, existing


def generate_for_workload(
    conn: psycopg.Connection,
    workload_name: str,
    capture_plans: bool = True,
    prune_prefixes: bool = True,
    store: bool = True,
) -> GenerationReport:
    """Generate and (unless store=False) store the candidates of every query of a workload."""
    rows = conn.execute(
        "SELECT workload_id, pg_schema FROM qc.workload WHERE name = %s ORDER BY workload_id",
        (workload_name,),
    ).fetchall()
    if len(rows) != 1:
        raise ValueError(
            f"expected exactly one workload named {workload_name!r}, found {len(rows)}"
        )
    workload_id, schema = rows[0]

    catalog: Catalog = load_catalog(conn, schema)
    existing = load_existing_indexes(conn, schema)
    report = GenerationReport(workload=workload_name)
    per_query: list[list[Candidate]] = []

    for query_id, query_text, plan in conn.execute(
        WORKLOAD_QUERIES_SQL, (workload_id,)
    ).fetchall():
        report.queries += 1
        if plan is None and capture_plans:
            try:
                with (
                    conn.transaction()
                ):  # a savepoint: a failed EXPLAIN must not abort the run
                    # plan the query in the workload's own schema, as the baselines do
                    conn.execute(
                        "SELECT set_config('search_path', %s, true)",
                        (f"{sql.Identifier(schema).as_string(conn)}, public",),
                    )
                    plan = collector.explain_json(conn, query_text)
                    if store:  # a dry run keeps the plan in memory only
                        collector.store_baseline_plan(conn, query_id, plan)
                report.plans_captured += 1
            except (psycopg.Error, ValueError) as exc:
                plan = None
                report.warnings[f"plan could not be captured: {str(exc)[:60]}"] += 1
        if plan is not None:
            report.queries_with_plan += 1
        extraction = extract_column_uses(query_text, plan, catalog)
        for warning in extraction.warnings:
            report.warnings[warning] += 1
        per_query.append(
            candidates_for_query(extraction.uses, existing, prune_prefixes)
        )

    merged = merge_candidates(per_query)
    report.generated = len(merged)
    report.by_width = dict(sorted(Counter(len(c.columns) for c in merged).items()))
    if store:
        report.inserted, report.already_stored = store_candidates(
            conn, workload_id, merged
        )
    if store:
        conn.commit()
    else:
        conn.rollback()  # a dry run leaves no trace
    return report
