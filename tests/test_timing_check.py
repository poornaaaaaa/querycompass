"""Tests for labels/timing_check.py (issue #4): sampling, the interleaved timing loop, the summary."""

from __future__ import annotations

import math

import pytest

from querycompass.labels import timing_check
from querycompass.labels.measure import QueryNotMeasurable, Run

# ---------- pure ----------


def test_the_sample_is_seeded_sorted_and_the_right_size():
    ids = list(range(100, 0, -1))
    a = timing_check.sample_ids(ids, 10, seed=42)
    assert a == timing_check.sample_ids(ids, 10, seed=42) and a == sorted(a)
    assert len(a) == 10 and set(a) <= set(ids)
    assert a != timing_check.sample_ids(ids, 10, seed=7)


def test_a_short_list_is_taken_whole():
    assert timing_check.sample_ids([3, 1, 2], 10, seed=42) == [1, 2, 3]


def test_planning_time_is_read_from_the_plan():
    assert timing_check.planning_ms([{"Planning Time": 0.25}]) == 0.25
    assert math.isnan(timing_check.planning_ms([{}]))


def test_both_methods_alternate_order_and_keep_medians():
    calls = []
    explain_ms = iter([99.0, 10.0, 12.0, 11.0])  # first is the warm-up
    client = iter([99.0, 13.0, 15.0, 14.0])

    def fake_explain(conn, text):
        calls.append("e")
        return Run(next(explain_ms), 0, 0, [{"Planning Time": 0.5}])

    def fake_client(conn, text):
        calls.append("c")
        return next(client)

    got = timing_check.time_both(None, "SELECT 1", 3, fake_explain, fake_client)
    assert calls == [
        "e",
        "c",
        "e",
        "c",
        "c",
        "e",
        "e",
        "c",
    ]  # warm-ups, then alternating
    assert got["explain_exec_ms"] == 11.0 and got["client_ms"] == 14.0
    assert got["explain_planning_ms"] == 0.5
    assert got["client_over_exec"] == pytest.approx(14 / 11)
    assert got["client_minus_exec_ms"] == pytest.approx(3.0)
    assert got["client_over_exec_plus_planning"] == pytest.approx(14 / 11.5)


def row(e, c):
    return {
        "explain_exec_ms": e, "client_ms": c, "client_over_exec": c / e,
        "client_minus_exec_ms": c - e, "client_over_exec_plus_planning": c / e,
    }  # fmt: skip


def test_the_summary_counts_failures_and_reports_agreement():
    failed = {"client_ms": None}
    got = timing_check.summarise([row(10, 11), row(100, 104), row(1, 2), failed])
    assert got["queries"] == 3 and got["failed"] == 1
    assert got["median_client_over_exec"] == pytest.approx(1.1)
    assert got["max_client_over_exec"] == pytest.approx(2.0)
    assert got["median_client_minus_exec_ms"] == pytest.approx(1.0)
    assert got["spearman_exec_vs_client"] == pytest.approx(1.0)
    assert timing_check.summarise([failed]) == {"queries": 0}


# ---------- against a real server ----------


def test_client_timing_runs_the_query_and_refuses_a_write(conn):
    conn.execute("CREATE TABLE tc (a int)")
    assert timing_check.client_ms(conn, "SELECT count(*) FROM tc;") > 0
    with pytest.raises(QueryNotMeasurable):
        timing_check.client_ms(conn, "DELETE FROM tc")


def test_both_methods_on_a_real_query(conn):
    conn.execute("CREATE TABLE tc AS SELECT g AS a FROM generate_series(1, 20000) g")
    got = timing_check.time_both(conn, "SELECT count(*) FROM tc WHERE a % 7 = 0", 3)
    assert set(got) == set(timing_check.COLUMNS)
    assert got["explain_exec_ms"] > 0 and got["client_ms"] > 0
