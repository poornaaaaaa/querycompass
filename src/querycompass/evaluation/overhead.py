"""Write overhead of an index set: INSERT, UPDATE and DELETE batches with and without the indexes.

It is measured on scratch copies, never on the workload's own tables: for each table that carries a
chosen index, two copies are made in schema qc_overhead (same columns, no constraints and no other
indexes); the "with" copy gets the chosen indexes. Each repetition runs the same three statements on
both copies, in a transaction that is rolled back, alternating which copy goes first. The scratch
schema is dropped at the end, also after an error. The numbers therefore measure the cost of
maintaining only the recommended indexes (the tables' existing indexes are not part of it).

  INSERT: n rows copied from the real table;
  UPDATE: the first n physical rows get the next row's value in every indexed column (the values
          really change, so the indexes cannot be skipped);
  DELETE: the first n physical rows.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict

import psycopg
from psycopg import sql

from querycompass.baselines.common import StoredCandidate

SCRATCH = "qc_overhead"
KINDS = ("insert", "update", "delete")


def statements(
    source: sql.Composable, scratch: sql.Composable, columns: list[str], n: int
) -> dict[str, sql.Composable]:
    cols = [sql.Identifier(c) for c in columns]
    shifted = sql.SQL(", ").join(
        sql.SQL("coalesce(lead({c}) OVER (ORDER BY tid), {c}) AS {c}").format(c=c)
        for c in cols
    )
    assign = sql.SQL(", ").join(sql.SQL("{c} = r.{c}").format(c=c) for c in cols)
    return {
        "insert": sql.SQL("INSERT INTO {t} SELECT * FROM {s} LIMIT {n}").format(
            t=scratch, s=source, n=sql.Literal(n)
        ),
        "update": sql.SQL(
            "UPDATE {t} u SET {assign} FROM (SELECT tid, {shifted} FROM "
            "(SELECT ctid AS tid, {cols} FROM {t} LIMIT {n}) s) r WHERE u.ctid = r.tid"
        ).format(
            t=scratch,
            assign=assign,
            shifted=shifted,
            cols=sql.SQL(", ").join(cols),
            n=sql.Literal(n),
        ),
        "delete": sql.SQL(
            "DELETE FROM {t} WHERE ctid = ANY(ARRAY(SELECT ctid FROM {t} LIMIT {n}))"
        ).format(t=scratch, n=sql.Literal(n)),
    }


def _batch_ms(
    conn: psycopg.Connection, plan: dict[str, sql.Composable]
) -> dict[str, float]:
    """Run insert, update, delete in one transaction, time each, roll back."""
    out = {}
    with conn.transaction(force_rollback=True):
        for kind in KINDS:
            start = time.perf_counter()
            conn.execute(plan[kind])
            out[kind] = (time.perf_counter() - start) * 1000
    return out


def measure_overhead(
    conn: psycopg.Connection,
    schema: str,
    chosen: list[StoredCandidate],
    repeats: int = 5,
    batch_rows: int = 5000,
) -> dict:
    """{kind_without_ms, kind_with_ms, kind_overhead_pct for insert/update/delete, write_total_*}.

    Call inside timing_session (autocommit). Times are medians over `repeats`, summed over tables.
    """
    by_table: dict[str, list[StoredCandidate]] = defaultdict(list)
    for stored in chosen:
        by_table[stored.table].append(stored)
    totals = {f"{k}_{arm}_ms": 0.0 for k in KINDS for arm in ("without", "with")}
    if not by_table:
        return finish(totals)
    conn.execute(
        sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(SCRATCH))
    )
    conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(SCRATCH)))
    try:
        for table, candidates in by_table.items():
            source = sql.Identifier(schema, table)
            rows = conn.execute(
                sql.SQL("SELECT count(*) FROM {}").format(source)
            ).fetchone()[0]
            n = max(1, min(batch_rows, rows // 10))
            columns = sorted({c for stored in candidates for c in stored.columns})
            copies = {}
            for arm in ("without", "with"):
                copy = sql.Identifier(SCRATCH, f"{table}_{arm}")
                conn.execute(
                    sql.SQL("CREATE TABLE {} (LIKE {} INCLUDING DEFAULTS)").format(
                        copy, source
                    )
                )
                conn.execute(
                    sql.SQL("INSERT INTO {} SELECT * FROM {}").format(copy, source)
                )
                copies[arm] = copy
            for stored in candidates:
                conn.execute(
                    sql.SQL("CREATE INDEX {} ON {} ({})").format(
                        sql.Identifier(f"qc_ovh_{stored.candidate_id}"),
                        copies["with"],
                        sql.SQL(", ").join(sql.Identifier(c) for c in stored.columns),
                    )
                )
            for copy in copies.values():
                conn.execute(sql.SQL("ANALYZE {}").format(copy))
            plans = {
                a: statements(source, copy, columns, n) for a, copy in copies.items()
            }
            samples: dict[tuple[str, str], list[float]] = defaultdict(list)
            for repeat in range(
                repeats + 1
            ):  # the first repetition is a discarded warm-up
                order = ("without", "with") if repeat % 2 == 0 else ("with", "without")
                for arm in order:
                    ms = _batch_ms(conn, plans[arm])
                    if repeat:
                        for kind in KINDS:
                            samples[(kind, arm)].append(ms[kind])
            for (kind, arm), values in samples.items():
                totals[f"{kind}_{arm}_ms"] += statistics.median(values)
    finally:
        conn.execute(
            sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(SCRATCH))
        )
    return finish(totals)


def finish(totals: dict) -> dict:
    out = dict(totals)
    for kind in (*KINDS, "write_total"):
        if kind == "write_total":
            for arm in ("without", "with"):
                out[f"write_total_{arm}_ms"] = sum(
                    totals[f"{k}_{arm}_ms"] for k in KINDS
                )
        without, with_ = out[f"{kind}_without_ms"], out[f"{kind}_with_ms"]
        out[f"{kind}_overhead_pct"] = (
            100.0 * (with_ - without) / without if without else 0.0
        )
    return out
