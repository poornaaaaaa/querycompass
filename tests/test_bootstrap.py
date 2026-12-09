"""Tests for scripts/bootstrap.py: the .env file, the safety check and the summary.

The full bootstrap (Docker, TPC-H, labels) is too slow for the suite; CI runs it once with
--no-docker before the tests. The database tests use the throwaway database from conftest.py.
"""

import importlib.util
import stat
from decimal import Decimal
from pathlib import Path

import pytest

from querycompass import migrate

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "bootstrap.py"
spec = importlib.util.spec_from_file_location("bootstrap", SCRIPT)
assert spec is not None and spec.loader is not None
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)


def test_env_file_is_created_from_the_example_with_a_random_private_password(tmp_path):
    (tmp_path / ".env.example").write_text(
        "# comment\nPOSTGRES_PASSWORD=change_me\n# POSTGRES_PORT=5432\n"
    )
    assert bootstrap.ensure_env_file(tmp_path) is True
    first = migrate.read_env_file(tmp_path / ".env")["POSTGRES_PASSWORD"]
    assert first != "change_me" and len(first) >= 24
    assert (
        "# POSTGRES_PORT=5432" in (tmp_path / ".env").read_text()
    )  # the rest is copied
    assert stat.S_IMODE((tmp_path / ".env").stat().st_mode) == 0o600

    (tmp_path / "other").mkdir()
    (tmp_path / "other" / ".env.example").write_text("POSTGRES_PASSWORD=change_me\n")
    bootstrap.ensure_env_file(tmp_path / "other")
    assert (
        migrate.read_env_file(tmp_path / "other" / ".env")["POSTGRES_PASSWORD"] != first
    )


def test_an_existing_env_file_is_never_overwritten(tmp_path):
    (tmp_path / ".env.example").write_text("POSTGRES_PASSWORD=change_me\n")
    (tmp_path / ".env").write_text("POSTGRES_PASSWORD=mine\n")
    assert bootstrap.ensure_env_file(tmp_path) is False
    assert (tmp_path / ".env").read_text() == "POSTGRES_PASSWORD=mine\n"


def test_environment_wins_over_env_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("POSTGRES_PASSWORD=from_file\nPOSTGRES_PORT=5999\n")
    monkeypatch.setenv("POSTGRES_PORT", "6001")
    env = bootstrap.child_env(tmp_path)
    assert env["POSTGRES_PORT"] == "6001"
    assert env["POSTGRES_PASSWORD"] in {
        "from_file",
        migrate.os.environ.get("POSTGRES_PASSWORD"),
    }


def test_connection_settings_read_the_port_from_env_file(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("POSTGRES_PASSWORD=x\nPOSTGRES_PORT=6543\n")
    monkeypatch.setattr(migrate, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("POSTGRES_PORT", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)
    assert migrate.connection_kwargs()["port"] == 6543
    monkeypatch.setenv("POSTGRES_PORT", "6544")
    assert migrate.connection_kwargs()["port"] == 6544


def add_workload(conn, name, scale_factor):
    conn.execute(
        "INSERT INTO qc.workload (name, pg_schema, scale_factor, generator_seed) VALUES (%s, 'public', %s, 42)",
        (name, Decimal(str(scale_factor))),
    )


def test_safety_check_accepts_an_empty_server_and_the_bootstraps_own_workload(
    empty_db, conn
):
    import psycopg

    with psycopg.connect(**empty_db) as bare:  # no qc schema, no TPC-H tables at all
        assert bootstrap.safety_problem(bare) is None
    assert bootstrap.safety_problem(conn) is None
    add_workload(conn, bootstrap.WORKLOAD, 0.01)
    assert bootstrap.safety_problem(conn) is None


@pytest.mark.parametrize(
    ("name", "scale_factor"),
    [("tpch_templates_seed42", 0.1), ("synthetic_skew_seed42", 0.01)],
)
def test_safety_check_refuses_a_database_with_other_workloads(conn, name, scale_factor):
    add_workload(conn, name, scale_factor)
    problem = bootstrap.safety_problem(conn)
    assert problem is not None and name in problem


def test_safety_check_refuses_tpch_loaded_at_another_scale(conn):
    conn.execute("CREATE TABLE public.orders (o_orderkey integer)")
    assert bootstrap.safety_problem(conn) is None  # empty table: nothing to lose
    conn.execute("INSERT INTO public.orders SELECT generate_series(1, 150)")
    problem = bootstrap.safety_problem(conn)
    assert problem is not None and "150 rows" in problem and "15000" in problem
    conn.execute("INSERT INTO public.orders SELECT generate_series(151, 15000)")
    assert bootstrap.safety_problem(conn) is None  # exactly TPC-H at SF 0.01


def test_tpch_loaded_and_summary_on_an_empty_database(conn):
    assert bootstrap.tpch_loaded(conn) is False
    conn.execute("CREATE TABLE public.lineitem (l_orderkey integer)")
    assert bootstrap.tpch_loaded(conn) is False
    conn.execute("INSERT INTO public.lineitem VALUES (1)")
    assert bootstrap.tpch_loaded(conn) is True
    assert "is not stored" in bootstrap.summary(conn)
    add_workload(conn, bootstrap.WORKLOAD, 0.01)
    assert bootstrap.measured_pairs(conn) == 0
    text = bootstrap.summary(conn)
    assert "0 queries, 0 candidate indexes, 0 baseline scores, 0 measured" in text
    assert "not a result" in text and text.rstrip().endswith("none")


def test_main_stops_before_changing_a_database_that_is_not_safe(monkeypatch, capsys):
    class FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    calls = []
    monkeypatch.setattr(bootstrap, "connect", lambda attempts=30: FakeConn())
    monkeypatch.setattr(
        bootstrap,
        "safety_problem",
        lambda conn: "the database already holds other workloads",
    )
    monkeypatch.setattr(bootstrap, "run", lambda *args: calls.append(args))
    assert bootstrap.main(["--no-docker"]) == 1
    assert calls == []  # not even the migrations ran
    assert "stopped before changing anything" in capsys.readouterr().err


def test_summary_shows_each_index_once_on_its_best_query_with_aligned_columns(conn):
    add_workload(conn, bootstrap.WORKLOAD, 0.01)
    wid = conn.execute("SELECT workload_id FROM qc.workload").fetchone()[0]
    q = [
        conn.execute(
            "INSERT INTO qc.query (workload_id, template_name, query_text) VALUES (%s, %s, %s)"
            " RETURNING query_id",
            (wid, template, f"SELECT {i}"),
        ).fetchone()[0]
        for i, template in enumerate(["q6_like", "customer_segment_nation", "q6_like"])
    ]
    cands = {}
    for table, cols in [
        ("lineitem", ["l_shipdate"]),
        ("customer", ["c_mktsegment", "c_nationkey"]),
    ]:
        cid = conn.execute(
            "INSERT INTO qc.candidate_index (workload_id, table_name) VALUES (%s, %s) RETURNING candidate_id",
            (wid, table),
        ).fetchone()[0]
        for pos, col in enumerate(cols, start=1):
            conn.execute(
                "INSERT INTO qc.candidate_index_column VALUES (%s, %s, %s)",
                (cid, pos, col),
            )
        cands[table] = cid
    # (query, candidate, ms without, ms with): lineitem helps query 0 by 4x and query 2 by 2x.
    for query, table, without, with_ in [
        (q[0], "lineitem", 0.8, 0.2),
        (q[2], "lineitem", 0.6, 0.3),
        (q[1], "customer", 0.1234, 0.0098),
    ]:
        conn.execute(
            "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed,"
            " median_ms_without, median_ms_with, shared_hit_without, shared_read_without,"
            " shared_hit_with, shared_read_with) VALUES (%s, %s, 'ok', 5, 42, %s, %s, 1, 0, 1, 0)",
            (query, cands[table], without, with_),
        )

    text = bootstrap.summary(conn)
    assert (
        "3 queries, 2 candidate indexes, 0 baseline scores, 3 measured query-index pairs"
        in text
    )
    rows = [line for line in text.splitlines() if " ms -> " in line]
    assert len(rows) == 2  # one row per index, not one per query
    assert (
        rows[0].lstrip().startswith("customer (c_mktsegment, c_nationkey)")
    )  # 12.59x first
    assert (
        "0.123 ms ->     0.010 ms" in rows[0]
    )  # three decimals, so tiny times stay readable
    assert (
        "lineitem (l_shipdate)" in rows[1] and "4.00x" in rows[1]
    )  # its best query, not 2x
    assert rows[0].index(" ms -> ") == rows[1].index(" ms -> ")  # columns line up
