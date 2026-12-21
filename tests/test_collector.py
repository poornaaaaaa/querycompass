"""Tests for the collector.

Uses the hand-written fixtures in tests/fixtures/ (see the README there). The first group
needs no database. The second group needs the throwaway database from conftest.py and is
skipped when no PostgreSQL server is reachable.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import replace
from pathlib import Path

import psycopg
import pytest

from querycompass.collector import core

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load_json(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def statements():
    return [
        core.Statement(**row) for row in load_json("synthetic_pg_stat_statements.json")
    ]


@pytest.fixture
def q6_plan():
    return load_json("synthetic_plan_q6.json")


# ---------- tests that need no database ----------


def test_normalize_sql_collapses_whitespace_and_semicolon():
    assert core.normalize_sql("select  1\n from   t ;") == "select 1 from t"


def test_fingerprint_ignores_whitespace_but_not_queryid_or_text():
    base = core.fingerprint(7, "select 1 from t")
    assert core.fingerprint(7, "select   1\nfrom t;") == base
    assert core.fingerprint(8, "select 1 from t") != base
    assert core.fingerprint(7, "select 2 from t") != base
    assert base.startswith("7-")


def test_only_workload_selects_are_collectable(statements):
    flags = {s.queryid: core.is_collectable(s.query) for s in statements}
    assert flags == {1001: True, 1002: True, 1003: False, 1004: False, 1005: True}


def test_generic_plan_needed_only_with_placeholders(statements):
    flags = {s.queryid: core.needs_generic_plan(s.query) for s in statements}
    assert flags[1001] is True
    assert flags[1005] is False


class FakeConn:
    """Records the EXPLAIN statement instead of running it."""

    def __init__(self, plan):
        self.plan = plan
        self.executed = []

    def execute(self, query):
        self.executed.append(query.as_string())
        return self

    def fetchone(self):
        return (self.plan,)

    def transaction(self):
        return contextlib.nullcontext()


def test_explain_uses_generic_plan_for_placeholders_and_never_analyze(
    statements, q6_plan
):
    with_params = FakeConn(q6_plan)
    assert core.explain_json(with_params, statements[0].query) == q6_plan
    assert "GENERIC_PLAN" in with_params.executed[0]
    assert "FORMAT JSON" in with_params.executed[0]

    without_params = FakeConn(q6_plan)
    core.explain_json(without_params, statements[4].query)
    assert "GENERIC_PLAN" not in without_params.executed[0]
    for conn in (with_params, without_params):
        assert "ANALYZE" not in conn.executed[0].upper()


@pytest.mark.parametrize(
    ("fixture", "root_type"),
    [
        ("synthetic_plan_q6.json", "Aggregate"),
        ("synthetic_plan_join.json", "Hash Join"),
    ],
)
def test_parse_plan_reads_fixtures(fixture, root_type):
    node_type, total_cost = core.parse_plan(load_json(fixture))
    assert node_type == root_type
    assert total_cost > 0


@pytest.mark.parametrize(
    "bad",
    [{}, [], [1], [{}], [{"Plan": {"Node Type": "Seq Scan"}}], [{"Plan": 5}]],
)
def test_parse_plan_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        core.parse_plan(bad)


# ---------- tests that need a PostgreSQL server ----------


def counts(conn):
    return core.table_counts(conn)


def run(conn, workload_id, statements, plan):
    return core.collect(conn, workload_id, statements, lambda text: plan)


@pytest.fixture
def workload_id(conn):
    return core.get_or_create_workload(conn, "tpch", 0.1, 42)


def test_first_run_stores_queries_snapshots_and_plans(
    conn, workload_id, statements, q6_plan
):
    report = run(conn, workload_id, statements, q6_plan)
    assert report.statements_seen == 5
    assert report.statements_skipped == 2
    assert (report.queries_inserted, report.snapshots_inserted) == (3, 3)
    assert report.plans_inserted == 3
    assert counts(conn) == {"workload": 1, "query": 3, "snapshot": 3, "plan_capture": 3}


def test_running_twice_does_not_duplicate_rows(conn, workload_id, statements, q6_plan):
    run(conn, workload_id, statements, q6_plan)
    before = counts(conn)
    report = run(conn, workload_id, statements, q6_plan)
    assert counts(conn) == before
    assert report.queries_inserted == 0
    assert report.snapshots_inserted == 0
    assert report.plans_inserted == 0
    assert report.snapshots_unchanged == 3
    assert core.get_or_create_workload(conn, "tpch", 0.1, 42) == workload_id


def test_changed_counters_add_a_snapshot_only(conn, workload_id, statements, q6_plan):
    run(conn, workload_id, statements, q6_plan)
    busier = [
        replace(s, calls=s.calls + 1) if s.queryid == 1001 else s for s in statements
    ]
    report = run(conn, workload_id, busier, q6_plan)
    assert report.snapshots_inserted == 1
    assert report.snapshots_unchanged == 2
    assert counts(conn)["snapshot"] == 4
    assert counts(conn)["query"] == 3
    numbers = conn.execute(
        "SELECT snapshot_no FROM qc.snapshot s JOIN qc.query q USING (query_id) "
        "WHERE q.pg_queryid = 1001 ORDER BY snapshot_no"
    ).fetchall()
    assert [n[0] for n in numbers] == [1, 2]


def test_same_queryid_with_different_text_is_the_same_query(
    conn, workload_id, statements, q6_plan
):
    run(conn, workload_id, statements, q6_plan)
    reworded = [replace(statements[0], query=statements[0].query + "  ")]
    run(conn, workload_id, reworded, q6_plan)
    assert counts(conn)["query"] == 3


def test_failed_explain_is_reported_and_other_queries_continue(
    conn, workload_id, statements, q6_plan
):
    def explain(text):
        if "lineitem where" in text:
            raise ValueError("planner exploded")
        return q6_plan

    report = core.collect(conn, workload_id, statements, explain)
    assert report.plans_failed == 1
    assert report.plans_inserted == 2
    assert "1001-" in report.failures[0]
    assert counts(conn)["query"] == 3  # the query itself is still stored
    assert counts(conn)["plan_capture"] == 2
    # A later run with a working EXPLAIN fills the missing plan, without duplicating the rest.
    report = run(conn, workload_id, statements, q6_plan)
    assert report.plans_inserted == 1
    assert counts(conn)["plan_capture"] == 3


def test_stored_plan_is_the_frozen_fixture(conn, workload_id, statements, q6_plan):
    run(conn, workload_id, statements, q6_plan)
    (stored,) = conn.execute(
        "SELECT plan_json FROM qc.plan_capture p JOIN qc.query q USING (query_id) "
        "WHERE q.pg_queryid = 1001"
    ).fetchone()
    assert stored == q6_plan


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("WHERE d >= DATE $1", "WHERE d >= CAST($1 AS date)"),
        (
            "WHERE d < DATE $3 + INTERVAL $4 AND t > timestamp $5",
            "WHERE d < CAST($3 AS date) + CAST($4 AS interval) AND t > CAST($5 AS timestamp)",
        ),
        (
            "WHERE l_shipdate >= $1 AND updated = $2",
            "WHERE l_shipdate >= $1 AND updated = $2",
        ),
        (
            "SELECT candidate FROM t WHERE x = $10",
            "SELECT candidate FROM t WHERE x = $10",
        ),
    ],
)
def test_typed_placeholders_become_casts(text, expected):
    assert core.cast_typed_params(text) == expected


def test_a_normalized_date_literal_can_be_explained(conn):
    """pg_stat_statements stores DATE '1998-04-23' as DATE $1; EXPLAIN must still plan it."""
    conn.execute("CREATE TABLE public.t (d date, n integer)")
    text = "SELECT count(*) FROM t WHERE d >= DATE $1 AND d < DATE $1 + INTERVAL $2 AND n = $3"
    plan = core.explain_json(conn, text)
    node_type, _ = core.parse_plan(plan)
    assert node_type == "Aggregate"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "sum(CASE WHEN a = $1 THEN $2 ELSE $3 END)",
            "sum(CASE WHEN a = $1 THEN CAST($2 AS numeric) ELSE CAST($3 AS numeric) END)",
        ),
        (
            "CASE WHEN a THEN $1 WHEN b THEN $2 END",
            "CASE WHEN a THEN CAST($1 AS numeric) WHEN b THEN CAST($2 AS numeric) END",
        ),
        # not a whole branch: the other operand gives the placeholder its type
        ("CASE WHEN a THEN $1 + x ELSE 0 END", "CASE WHEN a THEN $1 + x ELSE 0 END"),
        ("WHERE x = $1", "WHERE x = $1"),
    ],
)
def test_case_branch_placeholders_become_numeric_casts(text, expected):
    assert core.cast_case_branch_params(text) == expected


def test_statement_without_case_branch_placeholders_is_explained_once(q6_plan):
    fake = FakeConn(q6_plan)
    core.explain_json(fake, "SELECT count(*) FROM t WHERE x = $1")
    assert len(fake.executed) == 1


Q12_NORMALIZED = """
    SELECT l_shipmode,
           sum(CASE WHEN o_orderpriority = $1 OR o_orderpriority = $2 THEN $3 ELSE $4 END),
           sum(CASE WHEN o_orderpriority <> $5 AND o_orderpriority <> $6 THEN $7 ELSE $8 END)
    FROM orders, lineitem
    WHERE o_orderkey = l_orderkey AND l_shipmode IN ($9, $10)
      AND l_receiptdate >= DATE $11 AND l_receiptdate < DATE $11 + INTERVAL $12
    GROUP BY l_shipmode ORDER BY l_shipmode
"""


def test_q12_with_untyped_case_placeholders_can_be_explained(conn):
    """Issue #10: pg_stat_statements turns THEN 1 ELSE 0 into THEN $3 ELSE $4."""
    conn.execute(
        "CREATE TABLE public.orders (o_orderkey integer, o_orderpriority text)"
    )
    conn.execute(
        "CREATE TABLE public.lineitem (l_orderkey integer, l_shipmode text, "
        "l_receiptdate date)"
    )
    with pytest.raises(psycopg.errors.UndefinedFunction), conn.transaction():
        core._explain(conn, core.cast_typed_params(Q12_NORMALIZED))
    plan = core.explain_json(conn, Q12_NORMALIZED)
    node_type, _ = core.parse_plan(plan)
    assert node_type in ("Sort", "GroupAggregate", "HashAggregate", "Aggregate")


def test_collect_stores_a_plan_for_q12(conn, workload_id):
    conn.execute(
        "CREATE TABLE public.orders (o_orderkey integer, o_orderpriority text)"
    )
    conn.execute(
        "CREATE TABLE public.lineitem (l_orderkey integer, l_shipmode text, "
        "l_receiptdate date)"
    )
    stmt = core.Statement(9012, Q12_NORMALIZED, 1, 1.0, 2, 0, 0)
    report = core.collect(
        conn, workload_id, [stmt], lambda text: core.explain_json(conn, text)
    )
    assert report.plans_failed == 0 and report.plans_inserted == 1
