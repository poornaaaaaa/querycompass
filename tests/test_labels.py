"""Tests for label generation: measuring, resuming, progress estimate, and the real build loop.

The first groups need no database (frozen EXPLAIN ANALYZE fixtures in tests/fixtures/labels/ and
hand-made inputs). The last group needs a PostgreSQL server (conftest.py gives a throwaway database)
and is skipped without one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from querycompass.baselines.common import QueryInfo, StoredCandidate
from querycompass.labels import measure, run
from querycompass.labels.measure import QueryNotMeasurable, Run
from querycompass.workload import synthetic

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "labels"
INDEX_PLAN = json.loads((FIXTURES / "synthetic_analyze_index_scan.json").read_text())
SEQ_PLAN = json.loads((FIXTURES / "synthetic_analyze_seq_scan.json").read_text())


def query(query_id, *candidate_ids):
    applicable = [StoredCandidate(i, "t", ("a",)) for i in candidate_ids]
    return QueryInfo(query_id, f"SELECT {query_id}", (), applicable)


# ---------- reading an ANALYZE plan ----------


def test_time_and_shared_buffers_are_read_from_the_frozen_plans():
    index_run = measure.parse_run(INDEX_PLAN)
    assert (index_run.ms, index_run.shared_hit, index_run.shared_read) == (3.62, 40, 3)
    seq_run = measure.parse_run(SEQ_PLAN)
    assert (seq_run.ms, seq_run.shared_hit, seq_run.shared_read) == (95.4, 8000, 0)


def test_planning_buffers_are_not_counted():
    # the fixture's "Planning" block has 12 hits; the top node has 40
    assert measure.parse_run(INDEX_PLAN).shared_hit == 40


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [{"Plan": {"Node Type": "Seq Scan"}}],  # an EXPLAIN without ANALYZE or BUFFERS
        [
            {"Plan": {"Shared Hit Blocks": 1, "Shared Read Blocks": 0}}
        ],  # no Execution Time
    ],
)
def test_plans_without_analyze_numbers_are_refused(bad):
    with pytest.raises(QueryNotMeasurable):
        measure.parse_run(bad)


def test_plan_uses_index_looks_at_every_node_by_exact_name():
    assert measure.plan_uses_index(INDEX_PLAN, "qc_label_7")
    assert not measure.plan_uses_index(INDEX_PLAN, "qc_label_70")
    assert not measure.plan_uses_index(SEQ_PLAN, "qc_label_7")


# ---------- median ----------


def runs_of(*times):
    return [Run(t, int(t), 0, [{"t": t}]) for t in times]


def test_median_run_is_the_middle_run_with_its_own_buffers_and_plan():
    runs = runs_of(9.0, 1.0, 5.0, 3.0, 7.0)  # protocol: 5 repeats
    best = measure.median_run(runs)
    assert best.ms == 5.0 and best.shared_hit == 5 and best.plan == [{"t": 5.0}]


def test_median_of_one_run_and_of_an_even_count():
    assert measure.median_run(runs_of(4.0)).ms == 4.0
    assert measure.median_run(runs_of(1.0, 2.0, 3.0, 4.0)).ms == 3.0  # upper middle
    with pytest.raises(ValueError):
        measure.median_run([])


class RecordingConn:
    def __init__(self, times):
        self._times = list(times)
        self.calls = 0
        self._plan = None

    def execute(self, statement):
        self.calls += 1
        plan = json.loads(json.dumps(INDEX_PLAN))
        plan[0]["Execution Time"] = self._times.pop(0)
        self._plan = plan
        return self

    def fetchone(self):
        return (self._plan,)


def test_measure_query_discards_the_warm_up_and_takes_the_median_of_the_repeats():
    conn = RecordingConn([500.0, 9.0, 1.0, 5.0, 3.0, 7.0])  # first value is the warm-up
    timing = measure.measure_query(conn, "SELECT 1", repeats=5)
    assert conn.calls == 6  # 1 warm-up + 5 timed
    assert timing.median_ms == 5.0
    assert timing.times_ms == (9.0, 1.0, 5.0, 3.0, 7.0)
    assert 500.0 not in timing.times_ms


def test_measure_query_needs_at_least_one_repeat():
    with pytest.raises(ValueError):
        measure.measure_query(RecordingConn([1.0]), "SELECT 1", repeats=0)


@pytest.mark.parametrize(
    "text",
    [
        "INSERT INTO t VALUES (1)",
        "UPDATE t SET a = 1",
        "DELETE FROM t",
        "WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d",
        "SELECT * INTO newtable FROM t",
        "SELECT 1; SELECT 2",
        "SELECT * FROM t WHERE a = $1",
        "this is not sql ((",
    ],
)
def test_statements_that_could_write_or_cannot_run_are_refused_before_sending(text):
    conn = RecordingConn([1.0])
    with pytest.raises(QueryNotMeasurable):
        measure.explain_analyze(conn, text)
    assert conn.calls == 0


@pytest.mark.parametrize(
    "text",
    [
        "SELECT count(*) FROM t WHERE a = 1",
        "WITH x AS (SELECT 1) SELECT * FROM x",
        "SELECT 1 UNION ALL SELECT 2",
    ],
)
def test_plain_selects_are_accepted(text):
    measure.check_read_only(text)


# ---------- what is left to do (the resume rule) ----------


def test_pending_pairs_skip_what_is_stored_and_come_in_id_order():
    queries = [query(2, 10, 11), query(1, 10), query(3, 11)]
    pending = run.pending_by_candidate(queries, done={(1, 10)})
    assert {c: [q.query_id for q in qs] for c, qs in pending.items()} == {
        10: [2],
        11: [2, 3],
    }
    assert list(pending) == [10, 11]


def test_a_candidate_with_everything_stored_is_not_pending_so_it_is_never_built():
    queries = [query(1, 10), query(2, 10)]
    assert run.pending_by_candidate(queries, done={(1, 10), (2, 10)}) == {}


def test_a_second_pass_after_a_partial_first_pass_does_exactly_the_remaining_pairs():
    queries = [query(1, 10, 11), query(2, 10, 11), query(3, 10)]
    everything = {(q.query_id, c.candidate_id) for q in queries for c in q.applicable}
    done: set[tuple[int, int]] = set()
    seen: list[tuple[int, int]] = []
    for _ in range(10):  # a loop of "run, stop after one pair"
        pending = run.pending_by_candidate(queries, done)
        if not pending:
            break
        candidate_id, qs = next(iter(pending.items()))
        pair = (qs[0].query_id, candidate_id)
        seen.append(pair)
        done.add(pair)
    assert sorted(seen) == sorted(everything)  # each pair exactly once


def test_burn_in_repeats_until_the_time_is_up_and_throws_the_results_away():
    now = iter([0.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])  # clock readings
    conn = RecordingConn([1.0] * 20)
    runs = run.burn_in(conn, "SELECT 1", seconds=2.0, clock=lambda: next(now))
    assert (
        runs == conn.calls == 4
    )  # readings 0.0 (start), then 0.0 0.5 1.0 1.5 < end at 2.0
    assert run.burn_in(RecordingConn([]), "SELECT 1", seconds=0) == 0


def test_burn_in_stops_quietly_when_the_query_cannot_be_run():
    conn = RecordingConn([])
    assert run.burn_in(conn, "DELETE FROM t", seconds=5.0) == 0  # refused, not sent
    assert conn.calls == 0


def test_a_tiny_timeout_never_becomes_zero_which_would_mean_no_limit():
    assert run.timeout_ms(run.Settings(repeats=5, statement_timeout_s=0.0001)) == "1"
    assert run.timeout_ms(run.Settings(repeats=5, statement_timeout_s=60)) == "60000"


def test_index_names_use_the_reserved_prefix():
    assert run.index_name(17) == "qc_label_17"


# ---------- progress and time remaining ----------


def test_duration_format():
    assert run.format_duration(5) == "5s"
    assert run.format_duration(75) == "1m15s"
    assert run.format_duration(3725) == "1h02m"
    assert run.format_duration(-3) == "0s"


def test_remaining_time_is_average_time_per_experiment_times_what_is_left():
    now = [0.0]
    progress = run.Progress(total_pairs=10, clock=lambda: now[0])
    assert progress.remaining() is None
    assert "estimating" in progress.line()
    now[0] = 100.0
    progress.advance(4)  # 25 s each, 6 left
    assert progress.remaining() == pytest.approx(150.0)
    assert "4/10" in progress.line() and "2m30s" in progress.line()
    progress.advance(6)
    assert progress.remaining() == 0.0


def test_the_command_line_requires_a_timeout_and_limits_repeats_to_the_protocol_values():
    from querycompass.labels.__main__ import build_parser

    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--workload", "w"])  # no --statement-timeout-s
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--workload", "w", "--statement-timeout-s", "60", "--repeats", "7"]
        )
    args = parser.parse_args(
        ["--workload", "w", "--statement-timeout-s", "60", "--limit", "5"]
    )
    assert (args.repeats, args.limit, args.seed, args.run_no) == (5, 5, 42, 1)


# ---------- tests that need a PostgreSQL server ----------


@pytest.fixture
def loaded(conn, tmp_path):
    """Synthetic workload recorded in qc, loaded at small scale, with candidates generated."""
    from querycompass.candidates import store as candidate_store
    from querycompass.workload.store import record_workload

    params = synthetic.Params(seed=42, scale=0.02)
    synthetic.write_data_files(params, tmp_path)
    synthetic.load_into_postgres(conn, tmp_path / synthetic.data_dir_name(42))
    workload = synthetic.generate(42, n_queries=30, scale=0.02)
    record_workload(conn, workload)
    candidate_store.generate_for_workload(conn, workload.name)
    return workload


SETTINGS = run.Settings(repeats=2, statement_timeout_s=30.0, burn_in_s=0)


def table_count(conn, table):
    return conn.execute(f"SELECT count(*) FROM qc.{table}").fetchone()[0]


def label_indexes(conn):
    return conn.execute(
        "SELECT indexname FROM pg_indexes WHERE indexname LIKE 'qc\\_label\\_%'"
    ).fetchall()


def test_dry_run_counts_the_work_and_changes_nothing(conn, loaded):
    report = run.run_labels(conn, loaded.name, SETTINGS, dry_run=True)
    assert report.dry_run and report.candidates_total > 0 and report.pairs_pending > 0
    assert table_count(conn, "experiment") == 0
    assert label_indexes(conn) == []


def test_limit_builds_only_that_many_candidates_and_drops_every_index(conn, loaded):
    report = run.run_labels(conn, loaded.name, SETTINGS, limit=2)
    assert report.candidates_done == 2
    assert label_indexes(conn) == []
    rows = conn.execute(
        "SELECT count(DISTINCT candidate_id), count(*) FROM qc.experiment"
    ).fetchone()
    assert (
        rows[0] == 2 and rows[1] == sum(report.stored.values()) == report.pairs_pending
    )
    sizes = conn.execute(
        "SELECT count(*) FROM qc.candidate_index WHERE size_bytes > 0 AND build_time_ms >= 0"
    ).fetchone()[0]
    assert sizes == 2


def test_ok_rows_hold_the_median_times_buffers_repeats_and_seed(conn, loaded):
    run.run_labels(conn, loaded.name, SETTINGS, limit=3)
    rows = conn.execute(
        "SELECT query_id, status, repeats, seed, median_ms_without, median_ms_with, "
        "shared_hit_without + shared_read_without, shared_hit_with + shared_read_with "
        "FROM qc.experiment"
    ).fetchall()
    assert rows and all(r[2] == 2 and r[3] == 42 for r in rows)
    ok = [r for r in rows if r[1] == "ok"]
    assert ok and all(r[4] > 0 and r[5] > 0 and r[6] > 0 for r in ok)
    ok_queries = {r[0] for r in ok}
    baselines = conn.execute(
        "SELECT count(*) FROM qc.plan_capture WHERE plan_kind = 'baseline' AND with_analyze"
    ).fetchone()[0]
    assert baselines >= len(ok_queries)  # one stored ANALYZE baseline plan per query
    built = conn.execute(
        "SELECT count(*) FROM qc.plan_capture WHERE plan_kind = 'built' AND with_analyze"
    ).fetchone()[0]
    assert built == len(ok)


def test_each_candidate_measures_its_baselines_before_its_index_exists_and_then_with_it(
    conn, loaded, monkeypatch
):
    real = run.measure_query
    calls: list[bool] = []

    def record(c, text, repeats):
        calls.append(bool(label_indexes(c)))
        return real(c, text, repeats)

    monkeypatch.setattr(run, "measure_query", record)
    report = run.run_labels(conn, loaded.name, SETTINGS, limit=1)
    n = report.pairs_pending
    assert (
        calls == [False] * n + [True] * n
    )  # every baseline first, then every with-index run


def test_rerunning_skips_stored_experiments_and_continues(conn, loaded):
    first = run.run_labels(conn, loaded.name, SETTINGS, limit=2)
    stored = table_count(conn, "experiment")
    again = run.run_labels(conn, loaded.name, SETTINGS, limit=2)
    assert again.pairs_skipped == stored
    assert table_count(conn, "experiment") == stored + sum(again.stored.values())
    assert again.candidates_total == first.candidates_total - 2
    run.run_labels(conn, loaded.name, SETTINGS)  # the rest
    assert run.run_labels(conn, loaded.name, SETTINGS, dry_run=True).pairs_pending == 0
    dup = conn.execute(
        "SELECT count(*) FROM (SELECT 1 FROM qc.experiment GROUP BY query_id, candidate_id, run_no "
        "HAVING count(*) > 1) t"
    ).fetchone()[0]
    assert dup == 0


def test_an_interrupted_run_drops_its_index_keeps_finished_rows_and_resumes(
    conn, loaded, monkeypatch
):
    real = run.measure_query
    with_index_calls = {"n": 0}

    def stop_while_an_index_exists(c, text, repeats):
        if label_indexes(c):  # a measurement with a label index built
            with_index_calls["n"] += 1
            if with_index_calls["n"] == 3:
                raise KeyboardInterrupt
        return real(c, text, repeats)

    monkeypatch.setattr(run, "measure_query", stop_while_an_index_exists)
    with pytest.raises(KeyboardInterrupt):
        run.run_labels(conn, loaded.name, SETTINGS)
    assert label_indexes(conn) == []
    kept = table_count(conn, "experiment")
    assert kept >= 1
    monkeypatch.setattr(run, "measure_query", real)
    resumed = run.run_labels(conn, loaded.name, SETTINGS)
    assert resumed.pairs_skipped == kept
    assert run.run_labels(conn, loaded.name, SETTINGS, dry_run=True).pairs_pending == 0


def test_a_leftover_label_index_from_a_killed_run_is_dropped_at_the_start(conn, loaded):
    conn.execute("CREATE INDEX qc_label_99999 ON synth.events (country)")
    conn.execute("CREATE INDEX not_ours_ix ON synth.events (city)")
    conn.commit()
    run.run_labels(conn, loaded.name, SETTINGS, limit=1)
    names = {
        r[0]
        for r in conn.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = 'synth'"
        )
    }
    assert "qc_label_99999" not in names
    assert "not_ours_ix" in names  # only the reserved prefix is touched


def test_postgres_cancels_a_slow_timed_query_with_the_error_the_code_catches(conn):
    import psycopg

    conn.autocommit = True
    conn.execute("SELECT set_config('statement_timeout', '50', false)")
    with pytest.raises(psycopg.errors.QueryCanceled):
        measure.explain_analyze(conn, "SELECT pg_sleep(2)")
    conn.execute("RESET statement_timeout")
    conn.autocommit = False


def test_a_timeout_with_the_index_is_stored_as_a_failed_experiment_and_not_retried(
    conn, loaded, monkeypatch
):
    import psycopg

    real = run.measure_query

    def time_out_while_an_index_exists(c, text, repeats):
        if label_indexes(c):
            raise psycopg.errors.QueryCanceled(
                "canceling statement due to statement timeout"
            )
        return real(c, text, repeats)

    monkeypatch.setattr(run, "measure_query", time_out_while_an_index_exists)
    report = run.run_labels(conn, loaded.name, SETTINGS, limit=1)
    assert report.stored["timeout"] > 0 and report.stored["ok"] == 0
    rows = conn.execute(
        "SELECT median_ms_without, median_ms_with, shared_hit_with FROM qc.experiment "
        "WHERE status = 'timeout'"
    ).fetchall()
    assert len(rows) == report.stored["timeout"]
    assert set(rows) == {(None, None, None)}
    assert label_indexes(conn) == []
    monkeypatch.setattr(run, "measure_query", real)
    again = run.run_labels(conn, loaded.name, SETTINGS, limit=1)
    assert (
        again.pairs_skipped == report.stored["timeout"]
    )  # the failed pairs are not redone


def test_session_settings_are_put_back_after_the_run(conn, loaded):
    before = conn.execute("SHOW max_parallel_workers_per_gather").fetchone()[0]
    run.run_labels(conn, loaded.name, SETTINGS, limit=1)
    assert conn.execute("SHOW max_parallel_workers_per_gather").fetchone()[0] == before
    assert (
        conn.execute("SHOW search_path").fetchone()[0].replace('"', "")
        == "$user, public"
    )
    assert conn.autocommit is False


def test_a_second_run_on_the_same_workload_at_the_same_time_is_refused(
    conn, loaded, empty_db
):
    import psycopg

    workload_id = conn.execute("SELECT workload_id FROM qc.workload").fetchone()[0]
    conn.commit()
    with psycopg.connect(**empty_db) as other:
        other.execute("SELECT pg_advisory_lock(%s, %s)", (run.LOCK_KEY, workload_id))
        with pytest.raises(RuntimeError, match="already working"):
            run.run_labels(conn, loaded.name, SETTINGS, limit=1)
    assert conn.autocommit is False
