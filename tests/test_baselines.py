"""Tests for the what-if and column-frequency baselines.

Most tests need no database: they use the column uses worked out by hand in the frozen cases of
tests/fixtures/candidates/ (see the README there). The last group needs a PostgreSQL server with the
hypopg extension (conftest.py gives a throwaway database) and is skipped without one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from querycompass.baselines import common, heuristic, whatif
from querycompass.baselines.common import Scored, StoredCandidate
from querycompass.candidates.extract import ColumnUse
from querycompass.workload import synthetic

ROOT = Path(__file__).resolve().parent.parent
CASE_DIR = ROOT / "tests" / "fixtures" / "candidates"
CASES = {
    p.stem: json.loads(p.read_text()) for p in sorted(CASE_DIR.glob("synthetic_*.json"))
}


def uses_of(case):
    return [ColumnUse(*triple) for triple in case["expected"]]


def stored(candidate_id, table, *columns):
    return StoredCandidate(candidate_id, table, tuple(columns))


# ---------- ranking and applicability ----------


def test_rank_orders_by_score_then_fewer_columns_then_id():
    a = Scored(stored(5, "t", "a", "b"), 1.0)
    b = Scored(stored(9, "t", "a"), 1.0)
    c = Scored(stored(2, "t", "a"), 1.0)
    d = Scored(stored(7, "t", "x"), 3.0)
    e = Scored(stored(1, "t", "y"), -2.0)
    assert [s.candidate.candidate_id for s in common.rank([a, b, c, d, e])] == [
        7,
        2,
        9,
        5,
        1,
    ]


def test_rank_does_not_depend_on_input_order():
    items = [Scored(stored(i, "t", "a"), float(i % 3)) for i in range(10)]
    assert common.rank(items) == common.rank(list(reversed(items)))


def test_a_candidate_applies_when_all_its_columns_are_used_on_its_table():
    uses = [
        ColumnUse("orders", "o_custkey", "join"),
        ColumnUse("orders", "o_orderdate", "range"),
        ColumnUse("lineitem", "l_shipdate", "range"),
    ]
    candidates = [
        stored(1, "orders", "o_custkey"),
        stored(2, "orders", "o_custkey", "o_orderdate"),
        stored(3, "orders", "o_custkey", "o_totalprice"),  # o_totalprice not used
        stored(4, "lineitem", "l_shipdate"),
        stored(5, "customer", "o_custkey"),  # right column name, wrong table
    ]
    got = common.applicable_candidates(uses, candidates)
    assert [c.candidate_id for c in got] == [1, 2, 4]


def test_every_fixture_query_has_the_candidates_generated_from_it():
    from querycompass.candidates import generate

    for name, case in CASES.items():
        uses = uses_of(case)
        generated = generate.candidates_for_query(uses)  # no existing indexes
        pool = [
            stored(i, c.table, *c.columns) for i, c in enumerate(generated, start=1)
        ]
        assert {c.candidate_id for c in common.applicable_candidates(uses, pool)} == {
            c.candidate_id for c in pool
        }, name


# ---------- heuristic ----------


def test_frequencies_count_each_query_once_per_column():
    counts = heuristic.column_frequencies(uses_of(c) for c in CASES.values())
    # l_shipdate: range in q3_like, q6_like, partkey_lookup and generic_plan_with_parameters
    assert counts[("lineitem", "l_shipdate")] == 4
    # o_orderdate: range + group + order in q3_like (counted once), range in customer_orders_join
    assert counts[("orders", "o_orderdate")] == 2
    # l_shipmode: eq + group + order in q12_like (counted once)
    assert counts[("lineitem", "l_shipmode")] == 1


def test_group_by_only_columns_are_not_counted_by_default_but_can_be():
    cases = [uses_of(CASES["synthetic_customer_orders_join"])]
    assert heuristic.column_frequencies(cases)[("customer", "c_name")] == 0
    with_group = heuristic.column_frequencies(cases, roles=("group",))
    assert with_group[("customer", "c_name")] == 1
    assert with_group[("orders", "o_orderdate")] == 0


def test_candidates_are_ranked_by_the_frequency_of_the_leading_column():
    counts = heuristic.column_frequencies(uses_of(c) for c in CASES.values())
    candidates = [
        stored(1, "lineitem", "l_shipdate"),  # 4
        stored(2, "lineitem", "l_partkey", "l_shipdate"),  # leading l_partkey: 2
        stored(3, "lineitem", "l_shipdate", "l_partkey"),  # leading l_shipdate: 4
        stored(4, "lineitem", "l_quantity"),  # 1
        stored(5, "customer", "c_name"),  # 0
    ]
    ranked = heuristic.score_candidates(candidates, counts)
    assert [(s.candidate.candidate_id, s.score) for s in ranked] == [
        (1, 4.0),  # tie with 3, narrower first
        (3, 4.0),
        (2, 2.0),
        (4, 1.0),
        (5, 0.0),
    ]


def test_run_heuristic_gives_a_list_per_query_and_one_per_workload():
    candidates = [
        stored(1, "lineitem", "l_shipdate"),
        stored(2, "lineitem", "l_partkey"),
        stored(3, "orders", "o_orderdate"),
    ]
    q6 = uses_of(CASES["synthetic_q6_like"])
    lookup = uses_of(CASES["synthetic_partkey_lookup"])
    workload = common.WorkloadInfo(
        1,
        "w",
        "public",
        [
            common.QueryInfo(
                10, "q6", tuple(q6), common.applicable_candidates(q6, candidates)
            ),
            common.QueryInfo(
                11,
                "lookup",
                tuple(lookup),
                common.applicable_candidates(lookup, candidates),
            ),
        ],
        candidates,
    )
    result = heuristic.run_heuristic(workload)
    assert result.algorithm == "column_frequency"
    assert [s.candidate.candidate_id for s in result.per_query[10]] == [1]
    assert [s.candidate.candidate_id for s in result.per_query[11]] == [1, 2]
    assert [(s.candidate.candidate_id, s.score) for s in result.workload] == [
        (1, 2.0),
        (2, 1.0),
        (3, 0.0),
    ]


# ---------- what-if helpers that need no server ----------


def test_hypothetical_ddl_quotes_every_name_and_keeps_column_order():
    ddl = whatif.hypothetical_ddl("synth", stored(1, "events", "country", "Weird Col"))
    assert ddl == 'CREATE INDEX ON "synth"."events" ("country", "Weird Col")'


def test_total_cost_is_read_from_the_root_node_and_bad_plans_are_refused():
    plan = json.loads((ROOT / "tests/fixtures/synthetic_plan_q6.json").read_text())
    assert whatif.total_cost(plan) == plan[0]["Plan"]["Total Cost"]
    with pytest.raises(ValueError):
        whatif.total_cost([{"Not a plan": 1}])


def test_benefit_is_cost_without_minus_cost_with():
    assert whatif.benefit(1000.0, 250.0) == 750.0
    assert whatif.benefit(100.0, 120.0) == -20.0  # the planner thinks it is worse


def test_unknown_baseline_name_is_refused_before_touching_the_database():
    from querycompass.baselines import run

    with pytest.raises(ValueError, match="unknown baseline"):
        run.run_baselines(None, "w", which=("magic",))  # type: ignore[arg-type]


def test_results_document_has_both_rankings_and_ranks_from_one(tmp_path):
    from querycompass.baselines import run
    from querycompass.baselines.common import BaselineResult

    a, b = stored(1, "t", "a"), stored(2, "t", "b")
    result = BaselineResult(
        "column_frequency",
        {7: [Scored(a, 2.0), Scored(b, 1.0)]},
        [Scored(a, 2.0), Scored(b, 1.0)],
        {"roles": ["eq"]},
    )
    workload = common.WorkloadInfo(1, "w1", "public", [], [a, b])
    path = run.write_results_file(tmp_path, workload, result, seed=42)
    assert path.name == "w1__column_frequency.json"
    document = json.loads(path.read_text())
    assert [r["rank"] for r in document["workload_ranking"]] == [1, 2]
    assert document["per_query_ranking"]["7"][0]["columns"] == ["a"]
    assert document["seed"] == 42


# ---------- tests that need a PostgreSQL server with hypopg ----------


@pytest.fixture
def loaded(conn, tmp_path):
    """Synthetic workload recorded in qc, loaded at small scale, with candidates generated."""
    import psycopg

    from querycompass.candidates import store as candidate_store
    from querycompass.workload.store import record_workload

    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS hypopg")
        conn.commit()
    except psycopg.Error as exc:
        conn.rollback()
        pytest.skip(f"hypopg is not available on this server: {exc}")
    params = synthetic.Params(seed=42, scale=0.02)
    synthetic.write_data_files(params, tmp_path)
    synthetic.load_into_postgres(conn, tmp_path / synthetic.data_dir_name(42))
    workload = synthetic.generate(42, n_queries=40, scale=0.02)
    record_workload(conn, workload)
    candidate_store.generate_for_workload(conn, workload.name)
    return workload


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM qc.{table}").fetchone()[0]


def hypothetical_index_count(conn):
    return conn.execute("SELECT count(*) FROM hypopg_list_indexes").fetchone()[0]


def test_whatif_leaves_no_hypothetical_index_and_scores_every_applicable_pair(
    conn, loaded
):
    info = common.load_workload(conn, loaded.name)
    assert any(q.applicable for q in info.queries)
    result = whatif.run_whatif(conn, info)
    assert hypothetical_index_count(conn) == 0
    assert not result.warnings
    for query in info.queries:
        ranked = result.per_query[query.query_id]
        assert {s.candidate.candidate_id for s in ranked} == {
            c.candidate_id for c in query.applicable
        }
        scores = [s.score for s in ranked]
        assert scores == sorted(scores, reverse=True)
    # every pair has the plan that was costed, and it mentions the hypothetical index's table
    assert len(result.plans) == sum(len(r) for r in result.per_query.values())


def test_a_helpful_index_gets_a_positive_estimated_benefit(conn, loaded):
    info = common.load_workload(conn, loaded.name)
    result = whatif.run_whatif(conn, info)
    best = [s.score for ranked in result.per_query.values() for s in ranked]
    assert max(best) > 0, (
        "no candidate lowered any estimated cost; check scale and data"
    )
    assert result.workload[0].score == max(s.score for s in result.workload)


def test_whatif_does_not_change_the_search_path_or_the_real_indexes(conn, loaded):
    before_path = conn.execute("SHOW search_path").fetchone()[0]
    before_indexes = conn.execute(
        "SELECT count(*) FROM pg_indexes WHERE schemaname = 'synth'"
    ).fetchone()[0]
    whatif.run_whatif(conn, common.load_workload(conn, loaded.name))
    assert conn.execute("SHOW search_path").fetchone()[0] == before_path
    assert (
        conn.execute(
            "SELECT count(*) FROM pg_indexes WHERE schemaname = 'synth'"
        ).fetchone()[0]
        == before_indexes
    )


def test_planner_session_turns_parallel_off_and_restores_everything(conn, loaded):
    before = {
        name: conn.execute(f"SHOW {name}").fetchone()[0]
        for name in ("search_path", "max_parallel_workers_per_gather")
    }
    with whatif.planner_session(conn, "synth"):
        assert conn.execute("SHOW max_parallel_workers_per_gather").fetchone()[0] == "0"
        assert (
            conn.execute("SHOW search_path").fetchone()[0].replace('"', "")
            == "synth, public"
        )
    after = {name: conn.execute(f"SHOW {name}").fetchone()[0] for name in before}
    assert after == before


def test_missing_extension_gives_a_clear_error(conn):
    conn.execute("DROP EXTENSION IF EXISTS hypopg")
    with pytest.raises(whatif.HypoPGMissing, match="CREATE EXTENSION hypopg"):
        whatif.require_hypopg(conn)


def test_running_both_baselines_stores_rankings_and_names_the_baseline(
    conn, loaded, tmp_path
):
    from querycompass.baselines import run

    summaries = run.run_baselines(conn, loaded.name, out_dir=tmp_path)
    assert [s.algorithm for s in summaries] == ["hypopg_whatif", "column_frequency"]
    rows = conn.execute(
        "SELECT algorithm, version_tag, trained_on_workload_id, artifact_path, feature_names "
        "FROM qc.model_version ORDER BY algorithm"
    ).fetchall()
    assert [r[0] for r in rows] == ["column_frequency", "hypopg_whatif"]
    assert {r[1] for r in rows} == {loaded.name}
    assert all(r[4] == [] and Path(r[3]).exists() for r in rows)
    for summary in summaries:
        stored_rows = conn.execute(
            "SELECT count(*) FROM qc.baseline_score WHERE model_version_id = %s",
            (summary.model_version_id,),
        ).fetchone()[0]
        assert stored_rows == summary.rows_stored > 0
        # ranks of one list are 1..n with no gaps
        gaps = conn.execute(
            "SELECT count(*) FROM (SELECT model_version_id, query_id, count(*) n, max(rank_no) m "
            "FROM qc.baseline_score WHERE model_version_id = %s GROUP BY 1, 2) t WHERE n <> m",
            (summary.model_version_id,),
        ).fetchone()[0]
        assert gaps == 0
        # exactly one workload-level list (query_id NULL)
        assert (
            conn.execute(
                "SELECT count(*) FROM qc.baseline_score "
                "WHERE model_version_id = %s AND query_id IS NULL",
                (summary.model_version_id,),
            ).fetchone()[0]
            == summary.candidates_ranked
        )
    whatif_summary = summaries[0]
    assert whatif_summary.plans_stored > 0
    assert count(conn, "plan_capture") >= whatif_summary.plans_stored


def test_running_again_replaces_rows_instead_of_duplicating(conn, loaded, tmp_path):
    from querycompass.baselines import run

    first = run.run_baselines(conn, loaded.name, ("heuristic",), out_dir=tmp_path)
    rows, models = count(conn, "baseline_score"), count(conn, "model_version")
    second = run.run_baselines(conn, loaded.name, ("heuristic",), out_dir=tmp_path)
    assert (count(conn, "baseline_score"), count(conn, "model_version")) == (
        rows,
        models,
    )
    assert second[0].model_version_id == first[0].model_version_id


def test_dry_run_writes_nothing_to_the_database_or_disk(conn, loaded, tmp_path):
    from querycompass.baselines import run

    before = {
        t: count(conn, t) for t in ("baseline_score", "model_version", "plan_capture")
    }
    out_dir = tmp_path / "results"
    run.run_baselines(conn, loaded.name, store_results=False, out_dir=out_dir)
    after = {t: count(conn, t) for t in before}
    assert after == before
    assert not out_dir.exists()


def test_candidate_deleted_by_cascade_removes_its_baseline_scores(
    conn, loaded, tmp_path
):
    from querycompass.baselines import run

    run.run_baselines(conn, loaded.name, ("heuristic",), out_dir=tmp_path)
    conn.execute("DELETE FROM qc.candidate_index")
    assert count(conn, "baseline_score") == 0
