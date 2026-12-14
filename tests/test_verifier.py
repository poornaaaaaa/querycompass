"""Tests for the verifier: confidence, the regression decision, rollback scripts, the clone, the
verification loop, storage and the evaluation glue.

Decisions and arithmetic are checked by hand on made-up numbers. The clone and the loop run for real
against a small table in a throwaway database (the source is a database the test creates, never
querycompass). The loop's regression handling is driven with faked timings, because a real
regression cannot be produced on demand; everything else in that path (building, ANALYZE, dropping,
rollback scripts, the clone) is real.
"""

# ruff: noqa: F811
# (fixtures imported from test_evaluation are used as test arguments, which ruff reads as redefinitions)
from __future__ import annotations

import csv
import importlib.util
import math
from pathlib import Path

import psycopg
import pytest
from test_evaluation import cand, direction, small  # noqa: F401  (fixtures and helpers)
from test_model import made_up

from querycompass.baselines.common import QueryInfo, StoredCandidate, WorkloadInfo
from querycompass.evaluation import report
from querycompass.evaluation.run import LEARNED
from querycompass.labels.measure import Timing
from querycompass.labels.run import Settings
from querycompass.migrate import PROJECT_ROOT, connection_kwargs
from querycompass.model import train
from querycompass.verifier import clone, confidence, rollback, store, verify
from querycompass.verifier import run as vrun
from querycompass.verifier.verify import Proposal, Verdict, Verification

# ---------- confidence ----------


def test_pair_confidence_is_the_normal_probability_of_staying_within_tolerance():
    # mean 0 (no change predicted), spread 0, residual sd 0.1, tolerance 10%:
    # P(log speedup > -log 1.1) = Phi(log(1.1) / 0.1) = Phi(0.9531)
    got = confidence.pair_confidence(0.0, 0.0, 0.1, 0.10)
    assert got == pytest.approx(confidence.normal_cdf(math.log(1.1) / 0.1))
    assert got == pytest.approx(0.8297, abs=1e-3)


def test_spread_and_residual_add_in_quadrature():
    a = confidence.pair_confidence(0.5, 0.3, 0.4, 0.10)  # sd = 0.5
    assert a == pytest.approx(confidence.normal_cdf((0.5 + math.log(1.1)) / 0.5))


def test_more_uncertainty_lowers_confidence_when_a_gain_is_predicted_and_raises_it_when_a_loss_is():
    assert confidence.pair_confidence(1.0, 0.1, 0.3, 0.1) > confidence.pair_confidence(
        1.0, 0.5, 0.3, 0.1
    )
    assert confidence.pair_confidence(-1.0, 0.1, 0.3, 0.1) < 0.5
    assert confidence.pair_confidence(-1.0, 0.1, 0.3, 0.1) < confidence.pair_confidence(
        -1.0, 0.5, 0.3, 0.1
    )


def test_with_no_uncertainty_the_pair_is_certain_either_way():
    assert confidence.pair_confidence(0.2, 0.0, 0.0, 0.1) == 1.0
    assert confidence.pair_confidence(-0.5, 0.0, 0.0, 0.1) == 0.0


def test_index_confidence_is_the_cost_weighted_mean_of_its_pairs():
    predicted = {
        1: (2.0, 0.0),
        2: (-3.0, 0.0),
    }  # one clear gain, one clear loss (no uncertainty)
    got = confidence.index_confidence(predicted, {1: 30.0, 2: 10.0}, 0.0, 0.1)
    assert got == pytest.approx(0.75)  # 30 / 40 of the cost stays within tolerance
    assert confidence.index_confidence(
        predicted, {1: 0.0, 2: 0.0}, 0.0, 0.1
    ) == pytest.approx(0.5)  # equal weights
    assert math.isnan(confidence.index_confidence({}, {}, 0.1, 0.1))


def test_predicted_speedup_is_the_cost_weighted_geometric_mean():
    predicted = {1: (math.log(4.0), 0.0), 2: (math.log(1.0), 0.0)}
    assert confidence.predicted_speedup(predicted, {1: 1.0, 2: 1.0}) == pytest.approx(
        2.0
    )
    assert confidence.predicted_speedup(predicted, {1: 3.0, 2: 1.0}) == pytest.approx(
        4.0**0.75
    )


# ---------- the regression decision and who to blame ----------


def timing(median, runs=None, plan=None) -> Timing:
    return Timing(
        median,
        0,
        0,
        plan or [{"Plan": {"Node Type": "Result"}}],
        tuple(runs or [median] * 3),
    )


def test_a_clear_and_repeatable_slowdown_is_a_regression():
    assert verify.regressed(timing(10, [9, 10, 11]), timing(15, [14, 15, 16]), 0.10)


def test_a_slowdown_inside_the_tolerance_is_not():
    assert not verify.regressed(
        timing(10, [9, 10, 11]), timing(10.9, [10.5, 10.9, 11.2]), 0.10
    )
    assert not verify.regressed(
        timing(10, [10, 10, 10]), timing(11, [11, 11, 11]), 0.10
    )  # exactly 10%: not beyond


def test_a_median_that_is_slower_but_whose_runs_overlap_is_noise_not_a_regression():
    assert not verify.regressed(timing(10, [8, 10, 14]), timing(12, [9, 12, 13]), 0.10)


def test_a_timeout_with_the_set_is_a_regression_and_an_untimed_baseline_cannot_be_judged():
    assert verify.regressed(timing(10), None, 0.10)
    assert not verify.regressed(None, timing(10), 0.10)
    assert not verify.regressed(None, None, 0.10)


def plan_using(*names) -> list:
    return [
        {
            "Plan": {
                "Node Type": "Nested Loop",
                "Plans": [{"Node Type": "Index Scan", "Index Name": n} for n in names],
            }
        }
    ]


def test_the_indexes_a_slow_plan_used_are_blamed():
    got = verify.offenders(plan_using("qc_rec_5"), [4, 5, 6], {4, 5, 6})
    assert got == [5]
    assert verify.offenders(
        plan_using("qc_rec_4", "qc_rec_6", "other_index"), [4, 5, 6], {4, 5, 6}
    ) == [4, 6]


def test_when_the_plan_used_none_of_them_every_applicable_index_is_blamed_and_so_when_there_is_no_plan():
    assert verify.offenders(plan_using("other_index"), [4, 5, 6], {4, 6}) == [4, 6]
    assert verify.offenders(None, [4, 5, 6], {5}) == [5]


# ---------- predicted vs measured ----------


def two_proposals():
    wide = {1: (math.log(4.0), 0.0), 2: (math.log(2.0), 0.0)}
    narrow = {2: (math.log(8.0), 0.0)}
    return {
        1: Proposal(cand(1), wide, {1: 100.0, 2: 50.0}),
        2: Proposal(cand(2), narrow, {2: 50.0}),
    }


def test_compare_uses_the_best_predicted_index_per_query_and_summarises_by_hand():
    proposals = two_proposals()
    queries = {
        1: QueryInfo(1, "q1", (), []),
        2: QueryInfo(2, "q2", (), []),
        3: QueryInfo(3, "q3", (), []),
    }
    without = {1: timing(40), 2: timing(30), 3: timing(5)}
    with_set = {1: timing(10), 2: timing(15), 3: timing(5)}
    rows, summary = verify.compare(proposals, queries, [1, 2], without, with_set)
    assert [r["query_id"] for r in rows] == [1, 2]  # q3 has no shown index
    assert rows[0]["predicted_speedup"] == pytest.approx(4.0) and rows[0][
        "measured_speedup"
    ] == pytest.approx(4.0)
    assert rows[1]["best_predicted_index"] == 2 and rows[1][
        "predicted_speedup"
    ] == pytest.approx(8.0)
    assert rows[1]["measured_speedup"] == pytest.approx(2.0)
    assert summary["queries"] == 2 and summary["direction_agreement"] == 1.0
    assert summary["mean_abs_log_error"] == pytest.approx((0.0 + math.log(4.0)) / 2)
    assert summary["measured_total_speedup"] == pytest.approx(70 / 25)
    assert summary["predicted_total_speedup"] == pytest.approx(150 / (100 / 4 + 50 / 8))


def test_compare_of_nothing_measured_is_empty():
    rows, summary = verify.compare(
        two_proposals(), {1: QueryInfo(1, "q", (), [])}, [1], {1: None}, {1: None}
    )
    assert rows == [] and summary == {"queries": 0}


# ---------- rollback scripts ----------


def test_the_rollback_script_names_exactly_what_the_recommendation_creates(conn):
    stored = StoredCandidate(12, "events", ("a", "b"))
    text = rollback.rollback_script(
        conn, "synth", stored, recommendation_id=7, note="Status: verified."
    )
    assert 'DROP INDEX CONCURRENTLY IF EXISTS "synth"."qc_rec_12";' in text
    assert (
        "recommendation 7" in text
        and "events(a, b)" in text
        and "Status: verified." in text
    )
    assert (
        'CREATE INDEX CONCURRENTLY "qc_rec_12" ON "synth"."events" ("a", "b")' in text
    )
    assert (
        rollback.create_statement("synth", stored).as_string(conn)
        == 'CREATE INDEX "qc_rec_12" ON "synth"."events" ("a", "b")'
    )


def test_running_a_rollback_script_removes_the_index_and_is_safe_to_run_twice(
    conn, small
):
    stored = StoredCandidate(3, "events", ("a",))
    conn.execute(rollback.create_statement("ev", stored))
    assert "qc_rec_3" in rollback.index_names(conn, "ev")
    conn.commit()
    conn.autocommit = True
    text = rollback.rollback_script(conn, "ev", stored)
    rollback.run_script(conn, text)
    rollback.run_script(conn, text)
    assert "qc_rec_3" not in rollback.index_names(conn, "ev")


def test_a_rollback_script_refuses_to_run_inside_a_transaction(conn):
    with pytest.raises(ValueError, match="autocommit"):
        rollback.run_script(conn, "SELECT 1")


def test_scripts_are_written_under_the_given_name(tmp_path):
    path = rollback.write_script(tmp_path / "out", "rollback_rec5.sql", "-- x\n")
    assert path.read_text() == "-- x\n" and path.parent.name == "out"


# ---------- the clone (a real CREATE DATABASE ... TEMPLATE) ----------


def clones_left(empty_db) -> set[str]:
    """Names of the clone databases on the server. Tests compare with the names that existed when
    they started, so a clone held by a real verify run on the same server is not counted."""
    with psycopg.connect(**connection_kwargs("postgres"), autocommit=True) as admin:
        return {
            r[0]
            for r in admin.execute(
                "SELECT datname FROM pg_database WHERE datname LIKE 'qc_clone_%'"
            )
        }


@pytest.fixture
def source(empty_db):
    """A database with one small table, and no connection left open to it."""
    with psycopg.connect(**empty_db) as c:
        c.execute("CREATE SCHEMA ev")
        c.execute(
            "CREATE TABLE ev.events AS SELECT g AS a, g % 100 AS b FROM generate_series(1, 20000) g"
        )
    return empty_db["dbname"]


def test_the_clone_has_the_data_changes_only_the_clone_and_is_dropped_afterwards(
    source, empty_db
):
    before = clones_left(empty_db)
    with clone.database_clone(source) as name:
        assert name.startswith(clone.PREFIX)
        with psycopg.connect(**connection_kwargs(name)) as c:
            assert c.execute("SELECT count(*) FROM ev.events").fetchone()[0] == 20000
            c.execute("CREATE INDEX only_here ON ev.events (a)")
            c.execute("DELETE FROM ev.events WHERE a < 100")
    with psycopg.connect(**empty_db) as c:  # the source is unchanged
        assert c.execute("SELECT count(*) FROM ev.events").fetchone()[0] == 20000
        assert (
            c.execute(
                "SELECT count(*) FROM pg_indexes WHERE indexname = 'only_here'"
            ).fetchone()[0]
            == 0
        )
    assert not clones_left(empty_db) - before


def test_the_clone_is_dropped_even_when_the_work_inside_fails(source, empty_db):
    before = clones_left(empty_db)
    with pytest.raises(RuntimeError, match="boom"), clone.database_clone(source):
        raise RuntimeError("boom")
    assert not clones_left(empty_db) - before


def test_a_source_with_another_session_is_refused_and_nothing_is_left_behind(
    source, empty_db
):
    before = clones_left(empty_db)
    with (
        psycopg.connect(**empty_db),
        pytest.raises(clone.SourceBusy, match="other session"),
        clone.database_clone(source),
    ):
        pass  # pragma: no cover
    assert not clones_left(empty_db) - before


# ---------- the verification loop ----------

SETTINGS = Settings(repeats=1, statement_timeout_s=30, burn_in_s=0.0)


@pytest.fixture
def small_workload(source):
    queries = [
        QueryInfo(1, "SELECT count(*) FROM events WHERE a = 77", (), [cand(1)]),
        QueryInfo(
            2,
            "SELECT count(*) FROM events WHERE b = 5",
            (),
            [StoredCandidate(2, "events", ("b",))],
        ),
    ]
    return WorkloadInfo(
        99, "small", "ev", queries, [cand(1), StoredCandidate(2, "events", ("b",))]
    )


def proposal(candidate_id, column, query_id, mean_log, spread=0.05, cost=100.0):
    return Proposal(
        StoredCandidate(candidate_id, "events", (column,)),
        {query_id: (mean_log, spread)},
        {query_id: cost},
    )


def test_a_low_confidence_index_is_rejected_without_making_a_clone(
    source, empty_db, small_workload
):
    before = clones_left(empty_db)
    weak = proposal(1, "a", 1, mean_log=-1.0)  # predicted to make the query 2.7x slower
    result = verify.verify_set(
        [weak], small_workload, source, SETTINGS, residual_sd=0.3
    )
    (v,) = result.verdicts
    assert (
        v.status == "rejected"
        and v.reason.startswith("confidence")
        and result.shown == []
    )
    assert (
        result.clone_name is None
        and result.rounds == 0
        and result.rollback_checked is None
    )
    assert result.rejected_by_confidence == 1 and not clones_left(empty_db) - before


def test_with_prewarm_the_clone_is_loaded_before_both_passes(
    source, empty_db, small_workload, monkeypatch
):
    seen = []

    def fake_prewarm(c, schema):
        db = c.execute("SELECT current_database()").fetchone()[0]
        idx = [r[0] for r in c.execute(
            "SELECT indexname FROM pg_indexes WHERE indexname LIKE 'qc_rec_%'")]  # fmt: skip
        seen.append((db, schema, idx))

    monkeypatch.setattr(verify.prewarm, "prewarm_schema", fake_prewarm)
    warm = Settings(repeats=1, statement_timeout_s=30, burn_in_s=0.0, prewarm=True)
    good = proposal(1, "a", 1, mean_log=math.log(20.0))
    result = verify.verify_set([good], small_workload, source, warm, residual_sd=0.3)
    assert len(seen) == 2
    (db1, schema1, idx1), (db2, schema2, idx2) = seen
    assert db1 == db2 == result.clone_name and schema1 == schema2 == "ev"
    assert idx1 == [] and len(idx2) == 1  # the second load includes the new index


def test_a_confident_index_that_helps_is_built_on_the_clone_measured_and_its_rollback_checked(
    source, empty_db, small_workload
):
    before = clones_left(empty_db)
    good = proposal(1, "a", 1, mean_log=math.log(20.0))
    result = verify.verify_set(
        [good], small_workload, source, SETTINGS, residual_sd=0.3
    )
    (v,) = result.verdicts
    assert v.status == "verified" and v.shown and result.shown == [1]
    assert v.confidence > 0.9 and v.measured_speedup > 1.0 and v.worst_query_ratio < 1.0
    assert result.rounds == 1 and result.rollback_checked is True
    assert (
        result.clone_name.startswith(clone.PREFIX)
        and not clones_left(empty_db) - before
    )
    assert [r["query_id"] for r in result.comparison] == [1] and result.summary[
        "queries"
    ] == 1
    with psycopg.connect(**empty_db) as c:  # the source never got the index
        assert (
            c.execute(
                "SELECT count(*) FROM pg_indexes WHERE indexname LIKE 'qc_rec_%'"
            ).fetchone()[0]
            == 0
        )


def test_a_regression_rejects_the_index_its_plan_used_and_the_rest_is_measured_again(
    source, empty_db, small_workload, monkeypatch
):
    before = clones_left(empty_db)
    rounds = []

    def fake_time_all(conn, queries, settings):
        rounds.append([q.query_id for q in queries])
        call = len(rounds)
        names = {
            r[0]
            for r in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE indexname LIKE 'qc_rec_%'"
            )
        }
        out = {}
        for q in queries:
            if call % 2 == 1 or "qc_rec_2" not in names or q.query_id == 1:
                out[q.query_id] = timing(
                    10, [10, 10, 10]
                )  # round 1 without, or nothing slower
            else:  # with index 2 present, query 2 is 3x slower and its plan uses that index
                out[q.query_id] = timing(30, [29, 30, 31], plan_using("qc_rec_2"))
        return out

    monkeypatch.setattr(verify, "time_all", fake_time_all)
    one = proposal(1, "a", 1, mean_log=math.log(20.0))
    two = proposal(2, "b", 2, mean_log=math.log(20.0))
    result = verify.verify_set(
        [one, two], small_workload, source, SETTINGS, residual_sd=0.3
    )
    verdicts = {v.candidate_id: v for v in result.verdicts}
    assert (
        verdicts[2].status == "rejected"
        and "query 2" in verdicts[2].reason
        and "200% slower" in verdicts[2].reason
    )
    assert verdicts[1].status == "verified" and result.shown == [1]
    assert (
        result.rounds == 2
        and result.rejected_by_measurement == 1
        and result.rollback_checked is True
    )
    assert rounds[2] == [1]  # round 2 only has query 1 left to measure
    assert not clones_left(empty_db) - before


def test_when_every_index_regresses_nothing_is_shown_and_there_is_nothing_to_roll_back(
    source, empty_db, small_workload, monkeypatch
):
    before = clones_left(empty_db)
    calls = []

    def always_slower(conn, queries, settings):
        calls.append(1)
        slow = len(calls) % 2 == 0
        return {
            q.query_id: timing(30, [30, 30, 30], plan_using("qc_rec_1", "qc_rec_2"))
            if slow
            else timing(10)
            for q in queries
        }

    monkeypatch.setattr(verify, "time_all", always_slower)
    result = verify.verify_set(
        [proposal(1, "a", 1, math.log(20.0)), proposal(2, "b", 2, math.log(20.0))],
        small_workload,
        source,
        SETTINGS,
        0.3,
    )
    assert (
        result.shown == []
        and result.rollback_checked is None
        and result.comparison == []
    )
    assert all(
        v.status == "rejected" and v.reason.startswith("measured")
        for v in result.verdicts
    )
    assert not clones_left(empty_db) - before


def test_a_busy_source_stops_the_verification_with_a_clear_error(
    source, empty_db, small_workload
):
    before = clones_left(empty_db)
    with psycopg.connect(**empty_db), pytest.raises(clone.SourceBusy):
        verify.verify_set(
            [proposal(1, "a", 1, math.log(20.0))], small_workload, source, SETTINGS, 0.3
        )
    assert not clones_left(empty_db) - before


# ---------- storing recommendations and their scripts ----------


def verification_for(proposals, statuses):
    verdicts = []
    for p, (status, measured) in zip(proposals, statuses, strict=True):
        c = p.candidate.candidate_id
        verdicts.append(
            Verdict(c, str(p.candidate), 0.9, 2.5, status, "" if status == "verified" else "measured: query 1 became 40% slower",
                    measured, 1, 1.0)
        )  # fmt: skip
    return Verification(verdicts)


@pytest.fixture
def stored_world(conn):
    wid = conn.execute(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES ('w', 1, 42) RETURNING workload_id"
    ).fetchone()[0]
    ids = []
    for column in ("a", "b"):
        cid = conn.execute(
            "INSERT INTO qc.candidate_index (workload_id, table_name) VALUES (%s, 'events') RETURNING candidate_id",
            (wid,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO qc.candidate_index_column VALUES (%s, 1, %s)", (cid, column)
        )
        ids.append((cid, column))
    mv = conn.execute(
        "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, feature_names, artifact_path) "
        "VALUES ('lightgbm_ensemble', 't', %s, 42, '[]', 'x') RETURNING model_version_id", (wid,)
    ).fetchone()[0]  # fmt: skip
    proposals = [proposal(cid, column, 1, 1.0) for cid, column in ids]
    return mv, proposals


def test_each_recommendation_is_stored_as_proposed_and_as_verified_or_rejected_with_a_script(
    conn, stored_world, tmp_path
):
    mv, proposals = stored_world
    v = verification_for(proposals, [("verified", 3.1), ("rejected", 0.6)])
    done = store.store_recommendations(
        conn, mv, 5_000_000, proposals, v, "synth", tmp_path / "w"
    )
    rows = conn.execute(
        "SELECT candidate_id, method, status, rank_no, score, confidence, verified_speedup, storage_budget_bytes "
        "FROM qc.recommendation ORDER BY candidate_id, method"
    ).fetchall()
    first, second = (
        proposals[0].candidate.candidate_id,
        proposals[1].candidate.candidate_id,
    )
    assert rows == [
        (first, "learned", "proposed", 1, 2.5, 0.9, None, 5_000_000),
        (first, "learned_verified", "verified", 1, 2.5, 0.9, 3.1, 5_000_000),
        (second, "learned", "proposed", 2, 2.5, 0.9, None, 5_000_000),
        (second, "learned_verified", "rejected", 2, 2.5, 0.9, 0.6, 5_000_000),
    ]
    assert len(done) == 4
    for item in done:  # a rollback script for every recommendation row
        text = Path(item["script"]).read_text()
        assert f"recommendation {item['recommendation_id']}" in text
        assert (
            f'DROP INDEX CONCURRENTLY IF EXISTS "synth"."qc_rec_{item["candidate_id"]}";'
            in text
        )
    rejected = next(i for i in done if i["status"] == "rejected")
    assert (
        "rejected" in Path(rejected["script"]).read_text()
        and "Never applied" in Path(rejected["script"]).read_text()
    )


def test_storing_again_replaces_the_earlier_outcome_and_a_verified_row_needs_a_measurement(
    conn, stored_world, tmp_path
):
    mv, proposals = stored_world
    store.store_recommendations(
        conn,
        mv,
        5_000_000,
        proposals,
        verification_for(proposals, [("verified", 3.1), ("rejected", 0.6)]),
        "synth",
        tmp_path,
    )
    store.store_recommendations(
        conn,
        mv,
        5_000_000,
        proposals,
        verification_for(proposals, [("rejected", 0.5), ("verified", 2.0)]),
        "synth",
        tmp_path,
    )
    assert conn.execute("SELECT count(*) FROM qc.recommendation").fetchone()[0] == 4
    status = conn.execute(
        "SELECT status FROM qc.recommendation WHERE method = 'learned_verified' AND candidate_id = %s",
        (proposals[0].candidate.candidate_id,),
    ).fetchone()[0]
    assert status == "rejected"
    with pytest.raises(ValueError, match="needs a measured speedup"):
        store.store_recommendations(
            conn,
            mv,
            6_000_000,
            proposals,
            verification_for(proposals, [("verified", None), ("rejected", 0.6)]),
            "synth",
            tmp_path,
        )


# ---------- glue for the evaluation ----------


def test_cv_rmse_is_a_repeatable_error_scale_smaller_than_the_spread_of_the_target():
    data = made_up(1)
    params = {"num_leaves": 7, "min_data_in_leaf": 10}
    a = train.cv_rmse(data, params, 42)
    assert a == train.cv_rmse(data, params, 42) and 0 < a < data.y.std()


def test_proposals_carry_the_models_prediction_spread_and_plan_cost_for_each_query(
    direction,
):
    props = vrun.build_proposals(direction, [int(direction.test.candidate_ids[0])])
    (p,) = props
    assert set(p.predicted) == {1, 2} and p.weights == {1: 100.0, 2: 100.0}
    mean, spread = p.predicted[1]
    assert mean == pytest.approx(
        direction.scores[LEARNED][0]
    ) and spread == pytest.approx(0.1)


def test_the_confidence_table_counts_passing_indexes_and_those_that_regress_in_the_labels(
    direction,
):
    direction.cv_residual_sd = 0.5
    table = vrun.confidence_table(direction)
    passing = [r["pass_confidence_gate"] for r in table]
    assert passing == sorted(
        passing, reverse=True
    )  # a higher threshold never lets more through
    assert all(
        r["pass_but_regress_10pct_in_labels"] <= r["pass_confidence_gate"]
        for r in table
    )
    assert {r["confidence_threshold"] for r in table} == set(vrun.SENSITIVITY)
    # candidate 3 has a negative summed saving, so only two are expected to help
    assert all(r["candidates_expected_to_help"] == 2 for r in table)


def test_the_verified_row_is_measured_for_real_and_carries_the_verifier_columns(
    conn, direction
):
    direction.cv_residual_sd = 0.5
    ids = [int(c) for c in direction.test.candidate_ids[:1]]
    props = vrun.build_proposals(direction, ids)
    v = verification_for(props, [("verified", 2.0)])
    v.rollback_checked, v.summary = (
        True,
        {"mean_abs_log_error": 0.4, "direction_agreement": 1.0},
    )
    sizes = {c.candidate_id: 1_000_000 for c in direction.workload.candidates}
    conn.commit()
    row = vrun.verified_row(
        conn, direction, v.shown, v, 10.0, 5e6, sizes, SETTINGS, 1.1, 500
    )
    assert (
        row["method"] == vrun.VERIFIED
        and row["n_indexes"] == 1
        and row["budget_pct"] == 10.0
    )
    assert row["verifier_proposed"] == 1 and row["verifier_rollback_checked"] is True
    assert row["verifier_confidence_threshold"] == 0.80 and row[
        "verifier_tolerance_pct"
    ] == pytest.approx(10.0)
    assert (
        row["workload_speedup"] > 0
        and row["write_total_overhead_pct"] == row["write_total_overhead_pct"]
    )
    assert row["regressing_index_share_10pct"] in (0.0, 1.0)
    assert set(row) <= set(report.COLUMNS)  # every key is a column of results.csv


def test_merging_replaces_rows_for_the_same_direction_method_and_budget(tmp_path):
    path = tmp_path / "results.csv"
    report.write_results(
        [
            {
                "direction": "a -> b",
                "method": "learned",
                "budget_pct": 10,
                "workload_speedup": 2.0,
            },
            {
                "direction": "a -> b",
                "method": "learned_verified",
                "budget_pct": 10,
                "workload_speedup": 9.9,
            },
            {
                "direction": "a -> b",
                "method": "learned_verified",
                "budget_pct": 25,
                "workload_speedup": 8.8,
            },
        ],
        path,
    )
    report.merge_results(
        path,
        [
            {
                "direction": "a -> b",
                "method": "learned_verified",
                "budget_pct": 10,
                "workload_speedup": 3.0,
            }
        ],
    )
    rows = {
        (r["method"], r["budget_pct"]): r["workload_speedup"]
        for r in csv.DictReader(path.open())
    }
    assert rows == {
        ("learned", "10"): "2",
        ("learned_verified", "10"): "3",
        ("learned_verified", "25"): "8.8",
    }


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, PROJECT_ROOT / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_command_line_reports_a_missing_workload_instead_of_crashing(
    conn, empty_db, capsys
):
    conn.commit()
    conn.close()
    script = load_script("verify")
    code = script.main(
        [
            "--workload-a",
            "x",
            "--workload-b",
            "y",
            "--statement-timeout-s",
            "5",
            "--dbname",
            empty_db["dbname"],
            "--dry-run",
        ]
    )
    assert code == 1 and "not in qc.workload" in capsys.readouterr().err


# ---------- where recommendations go, per database and per selector ----------


def test_each_database_gets_its_own_rollback_folder(tmp_path):
    base = tmp_path / "recommendations"
    assert store.recommendations_dir_for("querycompass", base) == base
    assert (
        store.recommendations_dir_for("querycompass_sf1", base)
        == base / "querycompass_sf1"
    )


def test_the_command_line_sends_another_database_to_its_own_rollback_folder(
    monkeypatch, tmp_path
):
    seen = {}

    def fake_verify(dbname, train_name, test_name, budgets, settings, recommendations_dir,
                    *args, **kwargs):  # fmt: skip
        seen[dbname] = (recommendations_dir, kwargs.get("selector"))
        return vrun.Outcome()

    script = load_script("verify")
    monkeypatch.setattr(script, "verify_direction", fake_verify)
    for dbname in ("querycompass", "querycompass_sf1"):
        argv = ["--workload-a", "a", "--workload-b", "b", "--statement-timeout-s", "5",
                "--dbname", dbname, "--out-dir", str(tmp_path), "--dry-run"]  # fmt: skip
        assert script.main(argv) == 0
    base = PROJECT_ROOT / "data" / "recommendations"
    assert seen == {
        "querycompass": (base, "rank_fill"),
        "querycompass_sf1": (base / "querycompass_sf1", "rank_fill"),
    }


@pytest.mark.parametrize(
    ("selector", "stored"), [("rank_fill", 1), ("interaction_greedy", 0)]
)
def test_only_the_frozen_selector_stores_recommendations(
    conn, empty_db, direction, monkeypatch, tmp_path, selector, stored
):
    direction.train_workload_id = direction.test.workload_id
    conn.execute(
        "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, "
        "feature_names, artifact_path) VALUES ('lightgbm_ensemble', 't', %s, 42, '[]', 'x')",
        (direction.train_workload_id,),
    )
    conn.commit()
    calls = []
    monkeypatch.setattr(vrun, "prepare_direction", lambda *a, **k: direction)
    monkeypatch.setattr(vrun.selection, "candidate_sizes", lambda *a: dict.fromkeys(
        [c.candidate_id for c in direction.workload.candidates], 1))  # fmt: skip
    monkeypatch.setattr(vrun.selection, "schema_bytes", lambda *a: 100)
    monkeypatch.setattr(
        vrun, "verify_set",
        lambda *a, **k: Verification([], rounds=1),
    )  # fmt: skip
    monkeypatch.setattr(vrun, "verified_row", lambda *a, **k: {"method": vrun.VERIFIED})
    monkeypatch.setattr(vrun.store, "store_recommendations",
                        lambda *a, **k: calls.append(a) or [])  # fmt: skip
    out = vrun.verify_direction(
        empty_db["dbname"],
        "train_w",
        "w",
        (10.0,),
        SETTINGS,
        tmp_path,
        selector=selector,
    )
    assert len(calls) == stored and len(out.rows) == 1


@pytest.mark.parametrize("name", ["evaluate", "verify"])
def test_prewarm_stops_both_scripts_at_once_when_the_cache_is_too_small(
    conn, empty_db, capsys, monkeypatch, name
):
    """A schema reported as 4,000 MB cannot fit in the test server's shared_buffers."""
    conn.execute(
        "INSERT INTO qc.workload (name, pg_schema, scale_factor, generator_seed) "
        "VALUES ('big', 'big', 1, 1), ('other', 'other', 1, 1)"
    )
    conn.execute("CREATE SCHEMA big")
    conn.execute("CREATE TABLE big.t (a int)")
    conn.commit()
    conn.close()
    script = load_script(name)
    monkeypatch.setattr(
        script.prewarm, "schema_relations", lambda c, s: [("t", 4000 * 2**20)]
    )
    code = script.main(
        ["--workload-a", "big", "--workload-b", "other", "--statement-timeout-s", "5",
         "--dbname", empty_db["dbname"], "--prewarm"]
    )  # fmt: skip
    assert code == 1
    assert "QC_SHARED_BUFFERS" in capsys.readouterr().err
