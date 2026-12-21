"""Tests for the evaluation package: set selection, regression counting, end-to-end summaries,
write overhead, error analysis, the results table and the figures.

Arithmetic is checked against hand-computed values. The timing code is run for real against a small
table in a throwaway database; its tests check structure and cleanup (indexes dropped, scratch schema
dropped, failures counted), not how fast anything is, so they cannot be flaky on a busy machine.
"""

from __future__ import annotations

import csv
import math

import numpy as np
import psycopg
import pytest
from test_model import COL, made_up

from querycompass.baselines.common import QueryInfo, StoredCandidate, WorkloadInfo
from querycompass.evaluation import (
    analysis,
    endtoend,
    figures,
    overhead,
    regression,
    report,
    selection,
)
from querycompass.evaluation.run import (
    ABLATED,
    HEURISTIC,
    LEARNED,
    RESIDUAL,
    WHATIF,
    Direction,
    choose_set,
    error_analysis,
    evaluate_direction,
    pair_rows,
    pair_savings,
)
from querycompass.evaluation.session import timing_session
from querycompass.features.build import FEATURE_NAMES
from querycompass.labels.run import Settings
from querycompass.model import metrics, train
from querycompass.model.data import Dataset

# ---------- choosing a set under a budget ----------


def test_choose_walks_the_ranking_and_skips_what_does_not_fit_but_keeps_going():
    ranking = [(1, 9.0), (2, 8.0), (3, 7.0), (4, 6.0)]
    sizes = {1: 40, 2: 70, 3: 65, 4: 10}
    # 1 fits (60 left); 2 (70) and 3 (65) do not fit and are skipped; 4 (10) still fits
    assert selection.choose(ranking, sizes, 100) == [1, 4]


def test_choose_skips_candidates_the_method_does_not_expect_to_help():
    ranking = [(1, 5.0), (2, 0.0), (3, -1.0)]
    assert selection.choose(ranking, {1: 1, 2: 1, 3: 1}, 100) == [1]


def test_choose_takes_a_candidate_that_fits_exactly_and_nothing_with_no_budget():
    assert selection.choose([(1, 1.0)], {1: 50}, 50) == [1]
    assert selection.choose([(1, 1.0)], {1: 50}, 49.9) == []
    assert selection.choose([(1, 1.0)], {1: 50}, 0) == []


def tiny(costs, candidates, n_cols=None) -> Dataset:
    n = len(costs)
    X = np.zeros((n, len(FEATURE_NAMES)))
    X[:, COL["plan_total_cost"]] = costs
    return Dataset(
        "w", 1, np.arange(1, n + 1, dtype=np.int64), np.array(candidates, dtype=np.int64),
        np.array(["t"] * n, dtype=object), X, np.ones(n),
        np.array(n_cols if n_cols is not None else [1] * n, dtype=float),
    )  # fmt: skip


# ---------- interaction_greedy ----------


def greedy(pairs, tables, sizes, budget):
    q, c, v = zip(*pairs, strict=True) if pairs else ((), (), ())
    return selection.choose_with_interactions(q, c, v, tables, sizes, budget)


def test_an_overlapping_index_gets_no_credit_for_a_query_already_served():
    # 1 and 2 both serve queries 10 and 11 on table t; 3 serves query 12 on t, less in total than 2.
    pairs = [(10, 1, 50.0), (11, 1, 50.0), (10, 2, 45.0), (11, 2, 45.0), (12, 3, 30.0)]
    tables = {1: "t", 2: "t", 3: "t"}
    sizes = {1: 10, 2: 10, 3: 10}
    # rank_fill takes 1 and 2 (scores 100 and 90) and never reaches 3
    ranking = [(1, 100.0), (2, 90.0), (3, 30.0)]
    assert selection.choose(ranking, sizes, 20) == [1, 2]
    # the greedy sees that 2 adds nothing once 1 is built, and takes 3 instead
    assert greedy(pairs, tables, sizes, 20) == [1, 3]


def test_indexes_on_different_tables_of_one_query_both_count():
    pairs = [(10, 1, 40.0), (10, 2, 30.0)]
    assert greedy(pairs, {1: "orders", 2: "lineitem"}, {1: 1, 2: 1}, 2) == [1, 2]
    assert greedy(pairs, {1: "orders", 2: "orders"}, {1: 1, 2: 1}, 2) == [1]


def test_a_better_index_on_the_same_table_adds_only_the_difference():
    # 2 is better for query 10 than the chosen 1, so it adds 70 - 40 = 30, and 3 adds 25
    pairs = [(10, 1, 40.0), (11, 1, 40.0), (10, 2, 70.0), (12, 3, 25.0)]
    tables = {1: "t", 2: "t", 3: "t"}
    assert greedy(pairs, tables, {1: 1, 2: 1, 3: 1}, 1) == [1]  # 80 beats 70 and 25
    assert greedy(pairs, tables, {1: 1, 2: 1, 3: 1}, 2) == [1, 2]
    assert greedy(pairs, tables, {1: 1, 2: 1, 3: 1}, 3) == [1, 2, 3]


def test_greedy_skips_what_does_not_fit_and_stops_when_nothing_helps():
    pairs = [(10, 1, 100.0), (11, 2, 60.0), (12, 3, -5.0), (13, 4, 0.0)]
    tables = dict.fromkeys((1, 2, 3, 4), "t")
    assert greedy(pairs, tables, {1: 30, 2: 10, 3: 1, 4: 1}, 20) == [2]
    assert greedy(pairs, tables, {1: 30, 2: 10, 3: 1, 4: 1}, 100) == [1, 2]
    assert greedy([], {}, {}, 100) == []


def test_an_expected_slowdown_counts_against_an_index_unless_a_better_one_serves_the_query():
    tables = {1: "t", 2: "t"}
    # index 2 helps query 11 by 10 but is expected to slow query 10 by 20: net loss, not taken
    assert greedy([(11, 2, 10.0), (10, 2, -20.0)], tables, {2: 1}, 10) == []
    # with index 1 serving query 10 (the planner would use the better index), 2 now adds 10
    pairs = [(10, 1, 50.0), (11, 2, 10.0), (10, 2, -20.0)]
    assert greedy(pairs, tables, {1: 1, 2: 1}, 10) == [1, 2]


def test_ties_take_the_smaller_index_then_the_lower_id():
    pairs = [(10, 5, 10.0), (11, 4, 10.0), (12, 3, 10.0)]
    tables = dict.fromkeys((3, 4, 5), "t")
    assert greedy(pairs, tables, {5: 1, 4: 2, 3: 2}, 1) == [5]
    assert greedy(pairs, tables, {5: 2, 4: 2, 3: 2}, 2) == [3]


def test_learned_ranking_sums_the_predicted_share_of_cost_saved():
    # speedup 2 saves half of the cost, speedup 4 saves three quarters, speedup 0.5 costs the same again
    data = tiny([100.0, 200.0, 100.0, 80.0], [7, 7, 8, 8])
    pred = np.log(np.array([2.0, 4.0, 0.5, 1.0]))
    ranking = selection.learned_ranking(data, pred)
    assert ranking[0] == (7, pytest.approx(100 * 0.5 + 200 * 0.75))
    assert ranking[1] == (
        8,
        pytest.approx(100 * (1 - 2.0) + 80 * 0.0),
    )  # negative: not chosen


def test_learned_ranking_ties_go_to_the_narrower_index_then_the_lower_id():
    data = tiny([100.0] * 3, [5, 6, 4], n_cols=[2, 1, 1])
    pred = np.log(np.full(3, 2.0))
    assert [c for c, _ in selection.learned_ranking(data, pred)] == [4, 6, 5]


# ---------- a small workload for the database-backed tests ----------


def add_workload(conn, sizes=(1000, 2000, 3000)):
    wid = conn.execute(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES ('w', 1, 42) "
        "RETURNING workload_id"
    ).fetchone()[0]
    ids = []
    for i, size in enumerate(sizes):
        cid = conn.execute(
            "INSERT INTO qc.candidate_index (workload_id, table_name, size_bytes) VALUES (%s, 'events', %s) "
            "RETURNING candidate_id",
            (wid, size),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO qc.candidate_index_column VALUES (%s, 1, %s)", (cid, "a")
        )
        ids.append(cid)
    return wid, ids


def test_candidate_sizes_are_read_and_a_missing_size_is_refused(conn):
    wid, ids = add_workload(conn)
    assert selection.candidate_sizes(conn, wid) == dict(
        zip(ids, (1000, 2000, 3000), strict=True)
    )
    conn.execute(
        "UPDATE qc.candidate_index SET size_bytes = NULL WHERE candidate_id = %s",
        (ids[0],),
    )
    with pytest.raises(ValueError, match="no measured size"):
        selection.candidate_sizes(conn, wid)


def test_the_baselines_own_workload_ranking_is_read_in_rank_order_from_the_latest_run(
    conn,
):
    wid, ids = add_workload(conn)
    for tag, scores in (("old", (1, 2, 3)), ("new", (5, 9, 7))):
        v = conn.execute(
            "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, "
            " feature_names, artifact_path) VALUES ('hypopg_whatif', %s, %s, 42, '[]', 'x') "
            "RETURNING model_version_id",
            (tag, wid),
        ).fetchone()[0]
        order = sorted(zip(ids, scores, strict=True), key=lambda t: -t[1])
        for rank, (cid, score) in enumerate(order, 1):
            conn.execute(
                "INSERT INTO qc.baseline_score (model_version_id, query_id, candidate_id, rank_no, score) "
                "VALUES (%s, NULL, %s, %s, %s)", (v, cid, rank, score),
            )  # fmt: skip
    assert selection.baseline_ranking(conn, "hypopg_whatif", wid) == [
        (ids[1], 9.0), (ids[2], 7.0), (ids[0], 5.0),
    ]  # fmt: skip
    with pytest.raises(ValueError, match="has not been run"):
        selection.baseline_ranking(conn, "column_frequency", wid)


def test_schema_bytes_counts_the_tables_of_one_schema_only(conn):
    conn.execute("CREATE SCHEMA ev")
    conn.execute("CREATE TABLE ev.t AS SELECT g FROM generate_series(1, 5000) g")
    conn.execute("CREATE SCHEMA other")
    conn.execute("CREATE TABLE other.t AS SELECT g FROM generate_series(1, 50000) g")
    small, big = (
        selection.schema_bytes(conn, "ev"),
        selection.schema_bytes(conn, "other"),
    )
    assert 0 < small < big and selection.schema_bytes(conn, "nothing") == 0


# ---------- regression counting ----------


def test_index_regressions_use_the_worst_measured_query_of_each_chosen_index():
    cand = np.array([1, 1, 2, 2, 3, 3, 4], dtype=np.int64)
    speed = np.array([2.0, 0.95, 3.0, 1.0, 5.0, 0.80, 9.0])
    got = regression.index_regressions(cand, speed, [1, 2, 3], threshold=1.10)
    # worst: index 1 -> 0.95 (slower, but within 10%), index 2 -> 1.0, index 3 -> 0.80 (more than 10% slower)
    assert got["regressing_indexes_any"] == 2 and got["regressing_indexes_10pct"] == 1
    assert got["regressing_index_share_any"] == pytest.approx(2 / 3)
    assert got["regressing_index_share_10pct"] == pytest.approx(1 / 3)
    assert got["worst_single_index_speedup"] == 0.80


def test_a_slowdown_of_exactly_ten_percent_is_not_counted():
    got = regression.index_regressions(
        np.array([1], dtype=np.int64), np.array([1 / 1.10]), [1], 1.10
    )
    assert got["regressing_indexes_10pct"] == 0 and got["regressing_indexes_any"] == 1


def test_an_empty_set_has_no_rate():
    got = regression.index_regressions(
        np.array([1], dtype=np.int64), np.array([2.0]), []
    )
    assert (
        math.isnan(got["regressing_index_share_10pct"])
        and got["regressing_indexes_any"] == 0
    )


# ---------- end-to-end totals from per-query medians ----------


def cand(i):
    return StoredCandidate(i, "events", ("a",))


def queries_for(*applicable):
    return [
        QueryInfo(i + 1, f"SELECT {i}", (), [cand(c) for c in app])
        for i, app in enumerate(applicable)
    ]


def test_summarise_totals_speedup_and_slower_queries_by_hand():
    qs = queries_for(
        [1], [1], [2], []
    )  # q1 and q2 can use index 1; q3 only the unchosen index 2
    m = endtoend.SetMeasurement(
        (1,), index_bytes={1: 2 * 2**20},
        without_ms={1: 100.0, 2: 50.0, 3: 30.0, 4: 20.0},
        with_ms={1: 10.0, 2: 60.0, 3: 30.0, 4: 20.0},
    )  # fmt: skip
    got = endtoend.summarise(m, qs)
    assert got["workload_ms_without"] == 200.0 and got["workload_ms_with"] == 120.0
    assert got["workload_speedup"] == pytest.approx(200 / 120)
    assert got["affected_queries"] == 2  # q1 and q2
    assert (
        got["affected_slower_10pct"] == 1 and got["affected_slower_10pct_share"] == 0.5
    )  # q2: 60 > 55
    assert got["queries_slower_10pct"] == 1
    assert (
        got["index_mb"] == 2.0 and got["n_indexes"] == 1 and got["queries_failed"] == 0
    )


def test_a_query_that_failed_in_either_pass_is_left_out_and_counted():
    qs = queries_for([1], [1], [1])
    m = endtoend.SetMeasurement(
        (1,), without_ms={1: 10.0, 2: None, 3: 10.0}, with_ms={1: 5.0, 2: 5.0, 3: None}
    )
    got = endtoend.summarise(m, qs)
    assert got["queries_measured"] == 1 and got["queries_failed"] == 2
    assert got["workload_ms_without"] == 10.0 and got["workload_speedup"] == 2.0


def test_the_empty_control_set_has_no_affected_queries():
    qs = queries_for([1], [1])
    m = endtoend.SetMeasurement(
        (), without_ms={1: 10.0, 2: 10.0}, with_ms={1: 10.5, 2: 9.5}
    )
    got = endtoend.summarise(m, qs)
    assert got["affected_queries"] == 0 and math.isnan(
        got["affected_slower_10pct_share"]
    )
    assert got["workload_speedup"] == pytest.approx(1.0)


# ---------- timing against a real small table ----------

SETTINGS = Settings(repeats=1, statement_timeout_s=30, burn_in_s=0.0)


@pytest.fixture
def small(conn):
    conn.execute("CREATE SCHEMA ev")
    conn.execute(
        "CREATE TABLE ev.events AS SELECT g AS a, g % 100 AS b, md5(g::text) AS c "
        "FROM generate_series(1, 20000) g"
    )
    conn.commit()
    queries = [
        QueryInfo(1, "SELECT count(*) FROM events WHERE a = 77", (), [cand(1)]),
        QueryInfo(2, "SELECT count(*) FROM events WHERE b = 5", (), []),
    ]
    return WorkloadInfo(99, "small", "ev", queries, [cand(1)])


def label_indexes(conn):
    return [
        r[0]
        for r in conn.execute(
            "SELECT indexname FROM pg_indexes WHERE indexname LIKE 'qc_label_%'"
        )
    ]


def test_measure_set_times_every_query_twice_builds_the_index_and_drops_it(conn, small):
    with timing_session(conn, small, SETTINGS):
        m = endtoend.measure_set(conn, small, [cand(1)], SETTINGS)
        assert label_indexes(conn) == []
    assert set(m.without_ms) == set(m.with_ms) == {1, 2}
    assert all(
        v is not None and v > 0 for v in (*m.without_ms.values(), *m.with_ms.values())
    )
    assert m.index_bytes[1] > 0 and m.build_ms[1] >= 0
    assert endtoend.summarise(m, small.queries)["queries_failed"] == 0


def test_measure_set_keeps_the_disk_reads_of_every_query(conn, small):
    with timing_session(conn, small, SETTINGS):
        m = endtoend.measure_set(conn, small, [cand(1)], SETTINGS)
    assert set(m.without_read) == set(m.with_read) == {1, 2}
    assert all(isinstance(v, int) and v >= 0 for v in m.without_read.values())


def test_with_prewarm_the_schema_is_loaded_before_both_passes(conn, small, monkeypatch):
    seen = []

    def fake_prewarm(c, schema):
        seen.append((schema, sorted(label_indexes(c))))

    monkeypatch.setattr(endtoend.prewarm, "prewarm_schema", fake_prewarm)
    warm = Settings(repeats=1, statement_timeout_s=30, burn_in_s=0.0, prewarm=True)
    with timing_session(conn, small, warm):
        endtoend.measure_set(conn, small, [cand(1)], warm)
    # before the "without" pass (no index yet), then again with the new index built
    assert seen == [("ev", []), ("ev", ["qc_label_1"])]


def test_without_prewarm_nothing_is_loaded(conn, small, monkeypatch):
    monkeypatch.setattr(
        endtoend.prewarm, "prewarm_schema", lambda *a: pytest.fail("prewarmed")
    )
    with timing_session(conn, small, SETTINGS):
        endtoend.measure_set(conn, small, [], SETTINGS)


def test_the_empty_set_builds_nothing_and_still_times_both_passes(conn, small):
    with timing_session(conn, small, SETTINGS):
        m = endtoend.measure_set(conn, small, [], SETTINGS)
    assert m.index_bytes == {} and set(m.with_ms) == {1, 2}


def test_a_query_that_cannot_run_is_recorded_as_failed_not_fatal(conn, small):
    bad = QueryInfo(3, "SELECT nope FROM events", (), [])
    small.queries.append(bad)
    with timing_session(conn, small, SETTINGS):
        m = endtoend.measure_set(conn, small, [], SETTINGS)
    assert (
        m.without_ms[3] is None and m.with_ms[3] is None and m.without_ms[1] is not None
    )
    assert endtoend.summarise(m, small.queries)["queries_failed"] == 1


def test_a_failure_in_the_with_pass_still_drops_the_index(conn, small, monkeypatch):
    real = endtoend.time_queries
    calls = []

    def flaky(c, qs, settings, reads=None):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(c, qs, settings, reads)

    monkeypatch.setattr(endtoend, "time_queries", flaky)
    with (
        timing_session(conn, small, SETTINGS),
        pytest.raises(RuntimeError, match="boom"),
    ):
        endtoend.measure_set(conn, small, [cand(1)], SETTINGS)
    assert label_indexes(conn) == []


def test_the_session_takes_the_label_lock_and_puts_every_setting_back(
    conn, small, empty_db
):
    before = conn.execute("SHOW search_path").fetchone()[0]
    with timing_session(conn, small, SETTINGS):
        assert conn.execute("SHOW max_parallel_workers_per_gather").fetchone()[0] == "0"
        assert conn.execute("SHOW search_path").fetchone()[0] == '"ev", public'
        with (
            psycopg.connect(**empty_db) as other,
            pytest.raises(RuntimeError, match="working on this workload"),
            timing_session(other, small, SETTINGS),
        ):
            pass  # pragma: no cover
    assert conn.execute("SHOW search_path").fetchone()[0] == before
    assert conn.execute("SELECT pg_try_advisory_lock(7101, 99)").fetchone()[
        0
    ]  # free again


# ---------- write overhead ----------


def test_overhead_statements_cover_insert_update_and_delete_of_n_rows():
    from psycopg import sql

    stmts = overhead.statements(
        sql.Identifier("s", "src"), sql.Identifier("x", "dst"), ["a", "b"], 10
    )
    assert set(stmts) == {"insert", "update", "delete"}
    text = {k: v.as_string() for k, v in stmts.items()}
    assert (
        "LIMIT 10" in text["insert"]
        and "lead(" in text["update"]
        and "ctid" in text["delete"]
    )


def test_measure_overhead_reports_all_kinds_and_leaves_nothing_behind(conn, small):
    stored = [
        StoredCandidate(1, "events", ("a",)),
        StoredCandidate(2, "events", ("b", "c")),
    ]
    with timing_session(conn, small, SETTINGS):
        got = overhead.measure_overhead(conn, "ev", stored, repeats=2, batch_rows=500)
    for kind in ("insert", "update", "delete", "write_total"):
        assert got[f"{kind}_without_ms"] > 0 and got[f"{kind}_with_ms"] > 0
        expected = (
            100
            * (got[f"{kind}_with_ms"] - got[f"{kind}_without_ms"])
            / got[f"{kind}_without_ms"]
        )
        assert got[f"{kind}_overhead_pct"] == pytest.approx(expected)
    assert got["write_total_with_ms"] == pytest.approx(
        sum(got[f"{k}_with_ms"] for k in overhead.KINDS)
    )
    assert (
        conn.execute(
            "SELECT count(*) FROM pg_namespace WHERE nspname = 'qc_overhead'"
        ).fetchone()[0]
        == 0
    )
    assert (
        conn.execute("SELECT count(*) FROM ev.events").fetchone()[0] == 20000
    )  # the real table is untouched
    assert label_indexes(conn) == []


def test_overhead_of_an_empty_set_is_zero_and_creates_nothing(conn, small):
    with timing_session(conn, small, SETTINGS):
        got = overhead.measure_overhead(conn, "ev", [])
    assert got["write_total_overhead_pct"] == 0.0 and got["insert_with_ms"] == 0.0


def test_the_scratch_schema_is_dropped_even_when_a_statement_fails(conn, small):
    bad = [StoredCandidate(1, "events", ("no_such_column",))]
    with timing_session(conn, small, SETTINGS), pytest.raises(psycopg.Error):
        overhead.measure_overhead(conn, "ev", bad, repeats=1)
    assert (
        conn.execute(
            "SELECT count(*) FROM pg_namespace WHERE nspname = 'qc_overhead'"
        ).fetchone()[0]
        == 0
    )


# ---------- ablation support in the model ----------


def test_dropping_features_removes_exactly_those_columns_and_keeps_the_tie_break_width():
    data = made_up(1)
    cut = data.without(("whatif_benefit", "whatif_benefit_ratio"))
    assert cut.X.shape == (len(data), len(FEATURE_NAMES) - 2)
    assert (
        "whatif_benefit" not in cut.feature_names
        and "plan_total_cost" in cut.feature_names
    )
    assert np.array_equal(cut.n_cols, data.n_cols) and np.array_equal(cut.y, data.y)
    assert np.array_equal(
        cut.X[:, cut.feature_names.index("table_rows")], data.X[:, COL["table_rows"]]
    )
    with pytest.raises(ValueError, match="unknown features"):
        data.without(("not_a_feature",))
    assert data.feature_names == FEATURE_NAMES  # the original is not changed


def test_a_model_retrained_on_fewer_features_knows_its_names_and_needs_that_width():
    data = made_up(1).without(("whatif_benefit", "whatif_benefit_ratio"))
    ensemble = train.train_ensemble(
        data, {"num_leaves": 7, "min_data_in_leaf": 10}, seeds=(42, 43)
    )
    assert (
        ensemble.feature_names == data.feature_names
        and len(ensemble.feature_names) == 36
    )
    ensemble.predict(made_up(2).without(("whatif_benefit", "whatif_benefit_ratio")).X)
    with pytest.raises(ValueError, match="expected 36 feature columns"):
        ensemble.predict(made_up(2).X)


# ---------- error analysis ----------


def two_query_case():
    q = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    c = np.array([1, 2, 3, 1, 2, 3], dtype=np.int64)
    n_cols = np.ones(6)
    speed = np.array([5.0, 2.0, 0.9, 4.0, 3.0, 0.8])
    tpl = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)
    scores = {
        "good": np.array([3.0, 2.0, 1.0, 3.0, 2.0, 1.0]),  # right order in both queries
        "bad": np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0]),  # reversed in q1, right in q2
    }
    return q, c, n_cols, speed, tpl, scores


def test_per_query_table_has_spearman_precision_and_the_top_picks_measured_speedup():
    rows = analysis.per_query_table(*two_query_case(), threshold=1.10, k=3)
    q1, q2 = rows
    assert (
        q1["template"] == "a" and q1["n_candidates"] == 3 and q1["best_speedup"] == 5.0
    )
    assert q1["spearman_good"] == pytest.approx(1.0) and q1[
        "spearman_bad"
    ] == pytest.approx(-1.0)
    assert q1["top1_speedup_good"] == 5.0 and q1["top1_speedup_bad"] == 0.9
    assert q1["precision_at_3_good"] == pytest.approx(
        2 / 3
    )  # speedups 5 and 2 are good, 0.9 is not
    assert q2["spearman_bad"] == pytest.approx(1.0) and q1["top1_candidate_bad"] == 3


def test_by_template_averages_each_template_and_ignores_undefined_spearman():
    rows = analysis.per_query_table(*two_query_case())
    rows[0]["spearman_bad"] = float("nan")
    out = {r["template"]: r for r in analysis.by_template(rows, ["good", "bad"])}
    assert out["a"]["queries"] == 1 and math.isnan(out["a"]["spearman_bad"])
    assert (
        out["b"]["spearman_good"] == pytest.approx(1.0)
        and out["b"]["mean_best_speedup"] == 4.0
    )


def test_paired_bootstrap_is_repeatable_and_brackets_a_constant_difference():
    a = [0.9, 0.8, 0.7, float("nan"), 0.6]
    b = [0.5, 0.4, 0.3, 0.2, 0.2]
    one = analysis.paired_bootstrap(a, b, seed=42, samples=300)
    assert one == analysis.paired_bootstrap(a, b, seed=42, samples=300)
    assert one["n"] == 4 and one["mean_diff"] == pytest.approx(0.4)
    assert (
        one["ci_low"] == pytest.approx(0.4) == pytest.approx(one["ci_high"])
    )  # every pair differs by 0.4
    empty = analysis.paired_bootstrap([float("nan")], [1.0])
    assert empty["n"] == 0 and math.isnan(empty["mean_diff"])


def test_worst_cases_are_the_queries_where_the_loser_ranks_worse_largest_gap_first():
    rows = analysis.per_query_table(*two_query_case())
    worst = analysis.worst_cases(rows, loser="bad", winner="good", n=5)
    assert [w["query_id"] for w in worst] == [1]  # q2 is a tie, so it is not a loss
    assert worst[0]["spearman_gap"] == pytest.approx(2.0)


# ---------- results table ----------


def test_results_csv_has_fixed_columns_empty_cells_for_nan_and_refuses_unknown_columns(
    tmp_path,
):
    path = report.write_results(
        [
            {
                "method": "a",
                "spearman": 0.5,
                "workload_speedup": float("nan"),
                "n_indexes": 3,
            }
        ],
        tmp_path / "r" / "results.csv",
    )
    rows = list(csv.reader(path.open()))
    assert tuple(rows[0]) == report.COLUMNS
    at = {name: i for i, name in enumerate(rows[0])}
    assert rows[1][at["spearman"]] == "0.5" and rows[1][at["workload_speedup"]] == ""
    assert rows[1][at["n_indexes"]] == "3" and rows[1][at["budget_pct"]] == ""
    with pytest.raises(ValueError, match="not in the results schema"):
        report.write_results([{"made_up": 1}], tmp_path / "x.csv")


def test_every_key_any_part_of_the_evaluation_puts_in_a_result_row_is_a_results_column():
    """A row with an unknown key makes write_results refuse the whole table, so every producer of
    keys is checked against the schema (this once lost a finished measurement run)."""
    columns = set(report.COLUMNS)
    q = np.array([1, 1, 2, 2], dtype=np.int64)
    c = np.array([1, 2, 1, 2], dtype=np.int64)
    ranking = metrics.evaluate(
        q, c, np.ones(4), np.array([2.0, 1.0, 3.0, 0.5]), np.array([2.0, 1.0, 3.0, 0.5])
    )
    produced = {
        "ranking metrics": ranking,
        "regression": regression.index_regressions(
            c, np.array([2.0, 1.0, 3.0, 0.5]), [1]
        ),
        "overhead": overhead.finish(
            {f"{k}_{a}_ms": 1.0 for k in overhead.KINDS for a in ("without", "with")}
        ),
        "end-to-end": endtoend.summarise(
            endtoend.SetMeasurement((1,), without_ms={1: 1.0}, with_ms={1: 1.0}),
            queries_for([1]),
        ),
    }
    for name, keys in produced.items():
        assert set(keys) <= columns, (name, sorted(set(keys) - columns))


# ---------- the direction glue: pairs, error analysis, dry-run selection ----------


@pytest.fixture
def direction(conn):
    wid, ids = add_workload(conn, sizes=(10 * 2**20, 6 * 2**20, 3 * 2**20))
    conn.execute("CREATE SCHEMA ev")
    conn.execute(
        "CREATE TABLE ev.events AS SELECT g AS a FROM generate_series(1, 100000) g"
    )
    conn.commit()
    cands = [StoredCandidate(c, "events", ("a",)) for c in ids]
    queries = [QueryInfo(q, f"SELECT {q}", (), cands) for q in (1, 2)]
    workload = WorkloadInfo(wid, "w", "ev", queries, cands)
    q = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    c = np.array(ids * 2, dtype=np.int64)
    X = np.zeros((6, len(FEATURE_NAMES)))
    X[:, COL["plan_total_cost"]] = 100.0
    test = Dataset("w", wid, q, c, np.array(["a"] * 3 + ["b"] * 3, dtype=object), X,
                   np.array([5.0, 2.0, 0.9, 4.0, 3.0, 0.8]), np.ones(6))  # fmt: skip
    pred = np.log(np.array([2.0, 3.0, 1.5, 4.0, 2.0, 0.5]))
    scores = {
        LEARNED: pred, ABLATED: pred, RESIDUAL: pred,
        WHATIF: np.array([9.0, 5.0, 1.0, 9.0, 5.0, 1.0]),
        HEURISTIC: np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
    }  # fmt: skip
    rankings = {
        WHATIF: [(ids[0], 18.0), (ids[1], 10.0), (ids[2], 2.0)],
        HEURISTIC: [(ids[2], 2.0), (ids[1], 2.0), (ids[0], 2.0)],
        LEARNED: selection.learned_ranking(test, pred),
        ABLATED: [(ids[0], -1.0)],
        RESIDUAL: selection.learned_ranking(test, pred),
    }
    return Direction(
        "train_w",
        "w",
        test,
        workload,
        scores,
        rankings,
        {m: {"spearman": 0.5} for m in scores},
        np.full(6, 0.1),
    )


def test_pair_rows_hold_every_pair_with_measured_and_predicted_speedups(direction):
    rows = pair_rows(direction)
    assert len(rows) == 6
    assert rows[0]["measured_speedup"] == 5.0 and rows[0][
        "predicted_speedup"
    ] == pytest.approx(2.0)
    assert rows[0]["candidate"] == "events(a)" and rows[0][
        "ensemble_spread"
    ] == pytest.approx(0.1)


def test_error_analysis_gives_one_row_per_query_and_paired_differences(direction):
    per_query, templates, paired, examples = error_analysis(direction)
    assert [r["query_id"] for r in per_query] == [1, 2] and {
        t["template"] for t in templates
    } == {"a", "b"}
    assert {p["learned_minus"] for p in paired} == {WHATIF, HEURISTIC, ABLATED}
    assert {p["metric"] for p in paired} == {
        "spearman",
        "precision_at_3",
        "top1_speedup",
    }
    for e in (
        examples
    ):  # only queries where the learned ranking is worse than what-if are listed
        assert e["spearman_gap_whatif_minus_learned"] > 0 and e["query"].startswith(
            "SELECT"
        )


def test_dry_run_chooses_sets_under_each_budget_without_timing_anything(
    conn, direction
):
    size_db = selection.schema_bytes(conn, "ev")
    rows, raw = evaluate_direction(conn, direction, (50.0,), SETTINGS, dry_run=True)
    assert raw == {} and {r["method"] for r in rows} == {
        WHATIF,
        HEURISTIC,
        LEARNED,
        RESIDUAL,
        ABLATED,
    }
    by = {r["method"]: r for r in rows}
    assert by[WHATIF]["budget_mb"] == pytest.approx(size_db * 0.5 / 2**20)
    for r in rows:
        assert r["index_mb"] <= r["budget_mb"] + 1e-9 and "workload_speedup" not in r
    assert by[ABLATED]["n_indexes"] == 0 and by[ABLATED]["note"].startswith(
        "retrained without"
    )


def test_pair_savings_are_the_stored_scores_or_the_predicted_cost_saved(direction):
    assert list(pair_savings(direction, WHATIF)) == [9.0, 5.0, 1.0, 9.0, 5.0, 1.0]
    # plan cost 100 * (1 - 1 / predicted speedup)
    assert pair_savings(direction, LEARNED) == pytest.approx(
        [50.0, 200 / 3, 100 / 3, 75.0, 50.0, -100.0]
    )


def test_choose_set_runs_either_selector_and_refuses_an_unknown_one(direction):
    sizes = {c.candidate_id: 1 for c in direction.workload.candidates}
    ids = [c.candidate_id for c in direction.workload.candidates]
    assert choose_set(direction, WHATIF, sizes, 10) == ids  # rank_fill takes all three
    # every candidate is on events and serves both queries, so only the best one counts
    assert choose_set(direction, WHATIF, sizes, 10, "interaction_greedy") == [ids[0]]
    with pytest.raises(ValueError, match="unknown selector"):
        choose_set(direction, WHATIF, sizes, 10, "best")


def test_dry_run_records_the_selector_in_every_row(conn, direction):
    rows, _ = evaluate_direction(
        conn, direction, (50.0,), SETTINGS, dry_run=True, selector="interaction_greedy"
    )
    assert {r["selector"] for r in rows} == {"interaction_greedy"}
    assert all(r["n_indexes"] <= 1 for r in rows)


def test_results_with_another_selector_do_not_replace_rank_fill_rows(tmp_path):
    path = tmp_path / "results.csv"
    report.write_results(
        [{"direction": "a", "method": "m", "budget_pct": 10, "n_indexes": 3}], path
    )
    report.merge_results(
        path,
        [{"direction": "a", "method": "m", "selector": "interaction_greedy", "budget_pct": 10,
          "n_indexes": 1}],
    )  # fmt: skip
    rows = list(csv.DictReader(path.open()))
    assert [(r["selector"], r["n_indexes"]) for r in rows] == [
        ("", "3"),
        ("interaction_greedy", "1"),
    ]
    report.merge_results(path, [{"direction": "a", "method": "m", "selector": "rank_fill",
                                 "budget_pct": 10, "n_indexes": 2}])  # fmt: skip
    rows = list(csv.DictReader(path.open()))
    assert sorted(r["n_indexes"] for r in rows) == ["1", "2"]


def test_another_selector_writes_to_its_own_folder_by_default():
    import importlib.util

    from querycompass.migrate import PROJECT_ROOT

    for script in ("evaluate", "verify"):
        spec = importlib.util.spec_from_file_location(
            script, PROJECT_ROOT / "scripts" / f"{script}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        base = PROJECT_ROOT / "docs" / "results"
        assert module.default_dir(base, "rank_fill") == base
        assert (
            module.default_dir(base, "interaction_greedy")
            == base / "interaction_greedy"
        )


# ---------- figures ----------


def fake_results():
    rows = []
    for direction, test in (("a -> b", "b"), ("b -> a", "a")):
        for budget in (10, 25):
            for i, method in enumerate([m for m, _, _ in figures.METHODS]):
                rows.append(
                    {
                        "direction": direction, "test_workload": test, "method": method,
                        "budget_pct": str(budget), "spearman": str(0.5 + i / 10),
                        "precision_at_3": "0.8", "chance_precision_at_3": "0.7",
                        "workload_speedup": str(1.5 + i), "regressing_index_share_10pct": "0.2",
                        "affected_slower_10pct_share": "", "write_total_overhead_pct": str(10 * i),
                    }
                )  # fmt: skip
        rows.append({"direction": direction, "test_workload": test, "method": "no_index_control",
                     "budget_pct": "0", "workload_speedup": "1.01"})  # fmt: skip
    return rows


def test_all_four_figures_are_written_from_the_csv_files(tmp_path):
    rows = fake_results()
    results = tmp_path / "results.csv"
    cols = sorted({k for r in rows for k in r})
    with results.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    pairs = tmp_path / "pairs.csv"
    rng = np.random.RandomState(0)
    with pairs.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "test_workload",
                "measured_speedup",
                "predicted_speedup",
                "ensemble_spread",
            ],
        )
        w.writeheader()
        for test in ("a", "b"):
            for _ in range(30):
                s = float(np.exp(rng.normal(0.5, 1)))
                w.writerow(
                    {
                        "test_workload": test,
                        "measured_speedup": s,
                        "predicted_speedup": s * 1.2,
                        "ensemble_spread": 0.1,
                    }
                )
    paths = figures.make_all(results, pairs, tmp_path / "out")
    assert [p.name for p in paths] == [
        "fig1_rank_quality.png", "fig2_end_to_end.png", "fig3_regressions_writes.png", "fig4_predicted_vs_measured.png",
    ]  # fmt: skip
    assert all(p.exists() and p.stat().st_size > 5000 for p in paths)
    assert (
        figures.METHODS[0][2] == "#257de0"
        and len({c for _, _, c in figures.METHODS}) == len(figures.METHODS) == 6
    )


def test_selector_package_exposes_the_selection_used_for_the_results():
    from querycompass import selector

    assert selector.choose is selection.choose
    assert selector.choose_with_interactions is selection.choose_with_interactions
    assert selector.SELECTORS == ("rank_fill", "interaction_greedy")
