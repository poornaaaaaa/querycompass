"""Every database read the dashboard makes.

Rules this module keeps (tests/test_ui_data.py checks them):
  - read only from the qc schema, through a connection with default_transaction_read_only=on;
  - each statement is a module-level constant named *_SQL, so one test can scan them all;
  - every public function is behind st.cache_data, and pages never contain SQL.
The database name comes from QC_DBNAME (default querycompass) so tests and screenshots can use a
throwaway database. The password comes from the same place as every other script (.env).
"""

from __future__ import annotations

import os
import re
from datetime import datetime

import pandas as pd
import psycopg
import streamlit as st
from psycopg.rows import dict_row

from querycompass.migrate import MigrationError, connection_kwargs
from querycompass.ui import logic

CACHE_SECONDS = 60
READ_ONLY_OPTIONS = "-c default_transaction_read_only=on -c statement_timeout=15000"


class DataUnavailable(Exception):
    """The database cannot be reached or the qc tables are missing; the message says what to do."""


WORKLOADS_SQL = """
SELECT w.workload_id, w.name, w.scale_factor::float8 AS scale_factor,
       (SELECT count(*) FROM qc.snapshot s JOIN qc.query q ON q.query_id = s.query_id
         WHERE q.workload_id = w.workload_id) AS snapshots
FROM qc.workload w ORDER BY w.workload_id
"""

FRESHNESS_SQL = """
SELECT greatest(
  (SELECT max(s.captured_at) FROM qc.snapshot s JOIN qc.query q ON q.query_id = s.query_id
    WHERE q.workload_id = %(w)s),
  (SELECT max(e.measured_at) FROM qc.experiment e JOIN qc.query q ON q.query_id = e.query_id
    WHERE q.workload_id = %(w)s),
  (SELECT max(r.created_at) FROM qc.recommendation r
    JOIN qc.candidate_index c ON c.candidate_id = r.candidate_id WHERE c.workload_id = %(w)s)
) AS fresh
"""

QUERY_COUNT_SQL = "SELECT count(*) AS n FROM qc.query WHERE workload_id = %(w)s"

WORKLOAD_QUERIES_SQL = """
SELECT q.query_id, left(md5(q.query_text), 8) AS fingerprint, q.template_name, q.query_text,
       l.calls, l.total_exec_time_ms, l.captured_at
FROM qc.query q
JOIN (SELECT DISTINCT ON (s.query_id) s.query_id, s.calls, s.total_exec_time_ms, s.captured_at
      FROM qc.snapshot s JOIN qc.query q2 ON q2.query_id = s.query_id
      WHERE q2.workload_id = %(w)s
      ORDER BY s.query_id, s.snapshot_no DESC) l ON l.query_id = q.query_id
WHERE q.workload_id = %(w)s
ORDER BY l.total_exec_time_ms DESC, q.query_id
"""

BASELINE_PLAN_SQL = """
SELECT plan_json, with_analyze, captured_at FROM qc.plan_capture
WHERE query_id = %(q)s AND plan_kind = 'baseline'
ORDER BY with_analyze DESC, captured_at DESC LIMIT 1
"""

RECOMMENDED_INDEXES_SQL = """
SELECT c.candidate_id, c.table_name, c.size_bytes,
  (SELECT array_agg(cc.column_name ORDER BY cc.position)
     FROM qc.candidate_index_column cc WHERE cc.candidate_id = c.candidate_id) AS columns,
  (SELECT string_agg(DISTINCT r.method, ', ' ORDER BY r.method)
     FROM qc.recommendation r WHERE r.candidate_id = c.candidate_id) AS methods
FROM qc.candidate_index c
WHERE c.workload_id = %(w)s
  AND EXISTS (SELECT 1 FROM qc.recommendation r WHERE r.candidate_id = c.candidate_id)
ORDER BY c.candidate_id
"""

CANDIDATE_QUERIES_SQL = """
SELECT e.query_id, q.template_name, e.median_ms_without, e.median_ms_with,
       e.median_ms_without / e.median_ms_with AS speedup
FROM qc.experiment e JOIN qc.query q ON q.query_id = e.query_id
WHERE e.candidate_id = %(c)s AND e.status = 'ok'
  AND e.run_no = (SELECT max(e2.run_no) FROM qc.experiment e2
                  WHERE e2.query_id = e.query_id AND e2.candidate_id = e.candidate_id)
ORDER BY speedup DESC, e.query_id
"""

PLAN_PAIR_SQL = """
SELECT plan_kind, with_analyze, plan_json FROM qc.plan_capture
WHERE query_id = %(q)s AND (candidate_id IS NULL OR candidate_id = %(c)s)
"""

VERIFIED_SQL = """
SELECT v.recommendation_id, v.candidate_id, c.table_name, c.size_bytes,
       v.storage_budget_bytes, v.rank_no, l.score AS predicted, l.confidence,
       v.status, v.verified_speedup AS verified,
       (SELECT array_agg(cc.column_name ORDER BY cc.position)
          FROM qc.candidate_index_column cc WHERE cc.candidate_id = v.candidate_id) AS columns
FROM qc.recommendation v
JOIN qc.candidate_index c ON c.candidate_id = v.candidate_id
JOIN qc.recommendation l ON l.candidate_id = v.candidate_id AND l.method = 'learned'
     AND l.model_version_id = v.model_version_id
     AND l.storage_budget_bytes = v.storage_budget_bytes
WHERE v.method = 'learned_verified' AND c.workload_id = %(w)s
ORDER BY v.storage_budget_bytes, v.rank_no, v.recommendation_id
"""

ALL_SQL = {
    name: value
    for name, value in dict(globals()).items()
    if name.endswith("_SQL") and isinstance(value, str)
}


def db_name() -> str:
    """The database the dashboard reads (QC_DBNAME, default querycompass)."""
    return os.environ.get("QC_DBNAME", "querycompass")


def _rows(dbname: str, sql: str, params: dict | None = None) -> list[dict]:
    """Run one SELECT on a read-only connection and return dict rows."""
    try:
        with (
            psycopg.connect(
                **connection_kwargs(dbname),
                options=READ_ONLY_OPTIONS,
                connect_timeout=5,
                row_factory=dict_row,
            ) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(sql, params or {})
            return cur.fetchall()
    except psycopg.errors.UndefinedTable as exc:
        raise DataUnavailable(
            "The qc tables are missing. Run: uv run python -m querycompass.migrate"
        ) from exc
    except (psycopg.OperationalError, MigrationError) as exc:
        raise DataUnavailable(
            "The database cannot be reached. Start it with: docker compose up -d"
        ) from exc


def _frame(dbname: str, sql: str, params: dict | None = None) -> pd.DataFrame:
    return pd.DataFrame(_rows(dbname, sql, params))


# Each public function passes db_name() into a cached helper, so the cache key includes the database.


def workloads() -> pd.DataFrame:
    """One row per workload: workload_id, name, scale_factor."""
    return _workloads(db_name())


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _workloads(dbname: str) -> pd.DataFrame:
    return _frame(dbname, WORKLOADS_SQL)


def freshness(workload_id: int) -> datetime | None:
    """Time of the newest snapshot, experiment or recommendation of the workload."""
    return _freshness(db_name(), workload_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _freshness(dbname: str, workload_id: int) -> datetime | None:
    rows = _rows(dbname, FRESHNESS_SQL, {"w": workload_id})
    return rows[0]["fresh"] if rows else None


def query_count(workload_id: int) -> int:
    """Number of queries stored for the workload."""
    return _query_count(db_name(), workload_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _query_count(dbname: str, workload_id: int) -> int:
    return int(_rows(dbname, QUERY_COUNT_SQL, {"w": workload_id})[0]["n"])


def workload_queries(workload_id: int) -> pd.DataFrame:
    """Queries that have a snapshot, heaviest first, with mean latency and share of total time."""
    return _workload_queries(db_name(), workload_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _workload_queries(dbname: str, workload_id: int) -> pd.DataFrame:
    df = _frame(dbname, WORKLOAD_QUERIES_SQL, {"w": workload_id})
    if df.empty:
        return df
    df["mean_ms"] = df["total_exec_time_ms"] / df["calls"].where(df["calls"] > 0)
    total = df["total_exec_time_ms"].sum()
    df["share"] = df["total_exec_time_ms"] / total if total > 0 else 0.0
    df["sql_short"] = df["query_text"].map(lambda t: re.sub(r"\s+", " ", t).strip())
    return df


def baseline_plan(query_id: int) -> dict | None:
    """The newest baseline plan of a query (the ANALYZE one if there is one), or None."""
    return _baseline_plan(db_name(), query_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _baseline_plan(dbname: str, query_id: int) -> dict | None:
    rows = _rows(dbname, BASELINE_PLAN_SQL, {"q": query_id})
    return rows[0] if rows else None


def recommended_indexes(workload_id: int) -> pd.DataFrame:
    """Indexes that any method recommended for the workload."""
    return _recommended_indexes(db_name(), workload_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _recommended_indexes(dbname: str, workload_id: int) -> pd.DataFrame:
    return _frame(dbname, RECOMMENDED_INDEXES_SQL, {"w": workload_id})


def candidate_queries(candidate_id: int) -> pd.DataFrame:
    """Measured queries for one index, best speedup first."""
    return _candidate_queries(db_name(), candidate_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _candidate_queries(dbname: str, candidate_id: int) -> pd.DataFrame:
    return _frame(dbname, CANDIDATE_QUERIES_SQL, {"c": candidate_id})


def plan_pair(query_id: int, candidate_id: int) -> dict | None:
    """Before and after plan for one query and index, or None if no plan was stored.

    After is the plan with the index really built (ANALYZE) if stored, else the HypoPG plan. Before
    is the baseline plan of the same kind (ANALYZE with a built index, plain with HypoPG).
    """
    return _plan_pair(db_name(), query_id, candidate_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _plan_pair(dbname: str, query_id: int, candidate_id: int) -> dict | None:
    stored = {
        (r["plan_kind"], r["with_analyze"]): r["plan_json"]
        for r in _rows(dbname, PLAN_PAIR_SQL, {"q": query_id, "c": candidate_id})
    }
    for after_kind, analyze in (("built", True), ("hypothetical", False)):
        after, before = (
            stored.get((after_kind, analyze)),
            stored.get(("baseline", analyze)),
        )
        if after is not None and before is not None:
            return {
                "before": logic.parse_plan(before),
                "after": logic.parse_plan(after),
                "after_kind": after_kind,
                "analyze": analyze,
            }
    return None


def recommendations(workload_id: int) -> pd.DataFrame:
    """One row per verifier decision: predicted, verified, confidence and the derived chip."""
    return _recommendations(db_name(), workload_id)


@st.cache_data(ttl=CACHE_SECONDS, show_spinner=False)
def _recommendations(dbname: str, workload_id: int) -> pd.DataFrame:
    df = _frame(dbname, VERIFIED_SQL, {"w": workload_id})
    if df.empty:
        return df
    df["verified"] = df["verified"].astype("float64")  # None becomes NaN
    df["chip"] = [
        logic.derive_status(s, None if pd.isna(v) else v)
        for s, v in zip(df["status"], df["verified"], strict=True)
    ]
    return df
