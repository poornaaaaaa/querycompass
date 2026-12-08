"""Baseline 1: HypoPG what-if.

For every query and every candidate that applies to it:
  1. HypoPG creates a hypothetical index (it exists only in this session's memory; no file is
     written and no other session sees it);
  2. EXPLAIN (FORMAT JSON) plans the query, without running it, and the planner may use the
     hypothetical index;
  3. benefit = estimated total cost without any index  -  estimated total cost with the candidate;
  4. hypopg_reset() removes every hypothetical index again, even if the EXPLAIN failed.
The cost without an index is planned once per query in the same session and with the same
settings, so the two numbers are comparable. Costs are in the planner's own units, not
milliseconds; only their order and size relative to each other mean something.

The workload ranking adds up each candidate's benefit over the queries it applies to, which is the
estimated reduction of the whole workload's cost if that one index existed.

A candidate whose EXPLAIN fails is counted in the warnings and left out of the ranking. It is
never given an invented score.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Generator
from contextlib import contextmanager

import psycopg
from psycopg import sql

from querycompass.baselines.common import (
    BaselineResult,
    QueryInfo,
    Scored,
    StoredCandidate,
    WorkloadInfo,
    rank,
)
from querycompass.collector import core as collector

ALGORITHM = "hypopg_whatif"


class HypoPGMissing(RuntimeError):
    """The hypopg extension is not installed in this database."""


def hypothetical_ddl(schema: str, candidate: StoredCandidate, conn=None) -> str:
    """The CREATE INDEX text handed to hypopg_create_index, with every name quoted."""
    columns = sql.SQL(", ").join(sql.Identifier(c) for c in candidate.columns)
    statement = sql.SQL("CREATE INDEX ON {}.{} ({})").format(
        sql.Identifier(schema), sql.Identifier(candidate.table), columns
    )
    return statement.as_string(conn)


def total_cost(plan: list) -> float:
    """Estimated total cost of the whole plan, read from EXPLAIN (FORMAT JSON)."""
    return collector.parse_plan(plan)[1]


def benefit(cost_without: float, cost_with: float) -> float:
    """Estimated cost reduction. Negative if the planner thinks the index makes the query dearer."""
    return cost_without - cost_with


def require_hypopg(conn: psycopg.Connection) -> None:
    row = conn.execute("SELECT 1 FROM pg_extension WHERE extname = 'hypopg'").fetchone()
    if row is None:
        raise HypoPGMissing(
            "the hypopg extension is not installed in this database. "
            "Run once: CREATE EXTENSION hypopg;"
        )


def reset_hypothetical(conn: psycopg.Connection) -> None:
    conn.execute("SELECT hypopg_reset()")


@contextmanager
def search_path(conn: psycopg.Connection, schema: str) -> Generator[None]:
    """Plan unqualified table names in the workload's schema; hypopg lives in public.

    The old value is put back on the way out, because SET LOCAL would otherwise last until the
    end of the whole transaction.
    """
    previous = conn.execute("SELECT current_setting('search_path')").fetchone()
    assert previous is not None
    wanted = sql.SQL("{}, public").format(sql.Identifier(schema)).as_string(conn)
    conn.execute("SELECT set_config('search_path', %s, true)", (wanted,))
    try:
        yield
    finally:
        conn.execute("SELECT set_config('search_path', %s, true)", (previous[0],))


def estimate_query(
    conn: psycopg.Connection, schema: str, query: QueryInfo, warnings: Counter
) -> dict[int, tuple[float, list]]:
    """{candidate_id: (benefit, hypothetical plan)} for one query.

    Call inside search_path(). A failure for one candidate is counted and skipped.
    """
    reset_hypothetical(conn)
    base_plan = collector.explain_json(conn, query.text)
    base_cost = total_cost(base_plan)
    found: dict[int, tuple[float, list]] = {}
    for stored in query.applicable:
        try:
            with conn.transaction():  # a savepoint: one failure must not abort the run
                conn.execute(
                    "SELECT indexrelid FROM hypopg_create_index(%s)",
                    (hypothetical_ddl(schema, stored, conn),),
                ).fetchone()
                plan = collector.explain_json(conn, query.text)
                found[stored.candidate_id] = (
                    benefit(base_cost, total_cost(plan)),
                    plan,
                )
        except (psycopg.Error, ValueError) as exc:
            warnings[f"what-if failed: {str(exc)[:60]}"] += 1
        finally:
            reset_hypothetical(conn)
    return found


def run_whatif(conn: psycopg.Connection, workload: WorkloadInfo) -> BaselineResult:
    """Estimate every (query, applicable candidate) pair. Writes nothing to the qc tables."""
    require_hypopg(conn)
    per_query: dict[int, list[Scored]] = {}
    plans: dict[tuple[int, int], list] = {}
    totals: dict[int, float] = defaultdict(float)
    by_id = {c.candidate_id: c for c in workload.candidates}
    warnings: Counter = Counter()
    version = conn.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'hypopg'"
    ).fetchone()
    try:
        with search_path(conn, workload.schema):
            for query in workload.queries:
                try:
                    with conn.transaction():
                        found = estimate_query(conn, workload.schema, query, warnings)
                except (psycopg.Error, ValueError) as exc:
                    warnings[f"query could not be planned: {str(exc)[:60]}"] += 1
                    per_query[query.query_id] = []
                    continue
                per_query[query.query_id] = rank(
                    Scored(by_id[cid], value) for cid, (value, _) in found.items()
                )
                for cid, (value, plan) in found.items():
                    totals[cid] += value
                    plans[(query.query_id, cid)] = plan
    finally:
        reset_hypothetical(conn)
    return BaselineResult(
        algorithm=ALGORITHM,
        per_query=per_query,
        workload=rank(Scored(by_id[cid], value) for cid, value in totals.items()),
        hyperparameters={
            "score": "estimated total cost without minus with",
            "hypopg_version": version[0] if version else None,
        },
        warnings=warnings,
        plans=plans,
    )
