"""ui/data.py against a throwaway database with a few inserted rows (never the real qc)."""

import csv
import re
from pathlib import Path

import psycopg
import pytest
import streamlit as st

from querycompass import migrate
from querycompass.ui import data, logic, testdata

VERDICTS = (
    Path(__file__).resolve().parent.parent
    / "docs"
    / "results"
    / "verifier_verdicts.csv"
)


@pytest.fixture
def ui_db(conn, empty_db, monkeypatch):
    """The throwaway database with the fixture rows, selected through QC_DBNAME."""
    ids = testdata.build(conn)
    monkeypatch.setenv("QC_DBNAME", empty_db["dbname"])
    st.cache_data.clear()
    yield ids
    st.cache_data.clear()


@pytest.fixture
def empty_ui_db(conn, empty_db, monkeypatch):
    """A migrated database with no rows at all."""
    monkeypatch.setenv("QC_DBNAME", empty_db["dbname"])
    st.cache_data.clear()
    yield
    st.cache_data.clear()


# ---------- the SQL itself ----------


def test_every_statement_only_reads_qc_tables():
    assert len(data.ALL_SQL) >= 9
    for name, sql in data.ALL_SQL.items():
        tables = re.findall(
            r"\b(?:FROM|JOIN)\s+([A-Za-z_][\w.]*)", sql, flags=re.IGNORECASE
        )
        assert tables, f"{name} reads no table"
        assert all(t.startswith("qc.") for t in tables), (name, tables)
        assert not re.search(
            r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT)\b",
            sql,
            re.IGNORECASE,
        ), name
        assert not re.search(
            r"\b(public|synth|pg_catalog|information_schema)\.", sql
        ), name


def test_the_connection_is_read_only(ui_db, empty_db):
    assert data._rows(empty_db["dbname"], "SHOW default_transaction_read_only")[0] == {
        "default_transaction_read_only": "on"
    }
    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        data._rows(
            empty_db["dbname"],
            "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES ('x', 1, 1)",
        )


def test_unreachable_database_gives_a_readable_error(monkeypatch):
    monkeypatch.setenv("QC_DBNAME", "qc_test_does_not_exist")
    st.cache_data.clear()
    with pytest.raises(data.DataUnavailable, match="cannot be reached"):
        data.workloads()


def test_fixture_builder_refuses_other_databases():
    with (
        psycopg.connect(**migrate.connection_kwargs("postgres")) as other,
        pytest.raises(RuntimeError, match="refusing"),
    ):
        testdata.build(other)


# ---------- each function ----------


def test_workloads_and_counts(ui_db):
    frame = data.workloads()
    assert list(frame["name"]) == ["fixture_tpch", "fixture_synthetic"]
    assert list(frame["snapshots"]) == [6, 0]
    assert data.query_count(ui_db["workload"]) == 6
    assert data.query_count(ui_db["other_workload"]) == 1
    assert data.freshness(ui_db["workload"]) is not None


def test_workload_queries_sorted_by_total_time_with_share(ui_db):
    frame = data.workload_queries(ui_db["workload"])
    assert len(frame) == 6
    assert list(frame["total_exec_time_ms"]) == sorted(
        frame["total_exec_time_ms"], reverse=True
    )
    assert frame["share"].sum() == pytest.approx(1.0)
    top = frame.iloc[0]
    assert top["template_name"] == "q3_shipping"
    assert top["mean_ms"] == pytest.approx(4180.0 / 240)
    assert len(top["fingerprint"]) == 8 and "\n" not in top["sql_short"]
    # A workload whose queries have no snapshot gives an empty frame, not an error.
    assert data.workload_queries(ui_db["other_workload"]).empty


def test_baseline_plan_prefers_analyze_and_can_be_missing(ui_db):
    plan = data.baseline_plan(ui_db["queries"][0])
    assert plan["with_analyze"] is True
    assert logic.parse_plan(plan["plan_json"])[0].node_type == "Hash Join"
    assert data.baseline_plan(ui_db["queries"][1]) is None


def test_recommended_indexes_and_their_queries(ui_db):
    frame = data.recommended_indexes(ui_db["workload"])
    assert len(frame) == 6
    first = frame[frame["candidate_id"] == ui_db["candidates"]["orders_cust"]].iloc[0]
    assert (
        first["columns"] == ["o_custkey"]
        and first["methods"] == "learned, learned_verified"
    )
    assert data.recommended_indexes(ui_db["other_workload"]).empty
    queries = data.candidate_queries(ui_db["candidates"]["orders_cust"])
    assert list(queries["query_id"]) == [
        ui_db["queries"][0],
        ui_db["queries"][1],
        ui_db["queries"][2],
    ]
    assert list(queries["speedup"].round(2)) == [6.03, 1.07, 0.83]


def test_plan_pair_uses_built_analyze_plans_when_present(ui_db):
    cid = ui_db["candidates"]["orders_cust"]
    pair = data.plan_pair(ui_db["queries"][0], cid)
    assert pair["after_kind"] == "built" and pair["analyze"] is True
    assert pair["after"][1].node_type == "Index Scan"
    assert pair["before"][1].node_type == "Seq Scan"
    assert data.plan_pair(ui_db["queries"][1], cid) is None


def test_recommendations_derive_the_chip_for_every_row(ui_db):
    frame = data.recommendations(ui_db["workload"])
    assert len(frame) == 6
    assert frame["chip"].value_counts().to_dict() == {
        logic.PASSED: 3,
        logic.HELD_BACK: 2,
        logic.REGRESSED: 1,
    }
    held = frame[frame["chip"] == logic.HELD_BACK]
    assert held["verified"].isna().all()
    assert logic.threshold_is_consistent(frame.to_dict("records"), 0.80)
    assert data.recommendations(ui_db["other_workload"]).empty


def test_empty_database_gives_empty_frames_not_errors(empty_ui_db):
    assert data.workloads().empty
    assert data.recommendations(1).empty
    assert data.workload_queries(1).empty
    assert data.freshness(1) is None


# ---------- derived statuses against the committed verifier run ----------


def _load_verdicts():
    with VERDICTS.open() as handle:
        return list(csv.DictReader(handle))


def _expected_chip(row):
    if row["status"] == "verified":
        return logic.PASSED
    return (
        logic.HELD_BACK if "below the threshold" in row["reason"] else logic.REGRESSED
    )


def test_derived_counts_match_verifier_verdicts_csv(conn, empty_db, monkeypatch):
    """Store each CSV row the way verifier/store.py does, then derive the chips from the database."""
    rows = _load_verdicts()
    assert rows, "docs/results/verifier_verdicts.csv is empty"
    monkeypatch.setenv("QC_DBNAME", empty_db["dbname"])
    st.cache_data.clear()
    one = lambda sql, *p: conn.execute(sql, p).fetchone()[0]
    workloads, candidates, expected = {}, {}, {}
    for r in rows:
        direction = r["direction"]
        if direction not in workloads:
            workloads[direction] = one(
                "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES (%s, 0.1, 42) RETURNING workload_id",
                direction.split(" -> ")[1] if " -> " in direction else direction,
            )
            expected[direction] = {
                logic.PASSED: 0,
                logic.HELD_BACK: 0,
                logic.REGRESSED: 0,
            }
        match = re.search(r"candidate_id=(\d+)", r["candidate"])
        key = (direction, int(match.group(1)))
        if key not in candidates:
            candidates[key] = one(
                "INSERT INTO qc.candidate_index (workload_id, table_name, size_bytes) VALUES (%s, 't', 1000) RETURNING candidate_id",
                workloads[direction],
            )
    model = one(
        "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, feature_names, artifact_path) "
        "VALUES ('lightgbm_ensemble', 'csv', %s, 42, '[]'::jsonb, 'none') RETURNING model_version_id",
        next(iter(workloads.values())),
    )
    for rank, r in enumerate(rows, start=1):
        cid = candidates[
            (
                r["direction"],
                int(re.search(r"candidate_id=(\d+)", r["candidate"]).group(1)),
            )
        ]
        budget = int(float(r["budget_pct"]) * 1_000_000)
        measured = float(r["measured_speedup"]) if r["measured_speedup"] else None
        for method, status, verified in (
            ("learned", "proposed", None),
            ("learned_verified", r["status"], measured),
        ):
            conn.execute(
                "INSERT INTO qc.recommendation (candidate_id, method, model_version_id, storage_budget_bytes, rank_no, score, "
                "confidence, status, verified_speedup) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    cid,
                    method,
                    model,
                    budget,
                    rank,
                    float(r["predicted_speedup"]),
                    float(r["confidence"]),
                    status,
                    verified,
                ),
            )
        expected[r["direction"]][_expected_chip(r)] += 1
    conn.commit()
    for direction, wid in workloads.items():
        frame = data.recommendations(wid)
        got = {c: int((frame["chip"] == c).sum()) for c in expected[direction]}
        assert got == expected[direction], direction
        # The confidence-only reading of the gate holds for the committed run at the verifier default.
        from querycompass.verifier.verify import CONFIDENCE_THRESHOLD

        assert logic.threshold_is_consistent(
            frame.to_dict("records"), CONFIDENCE_THRESHOLD
        ), direction
    assert sum(sum(v.values()) for v in expected.values()) == len(rows)
