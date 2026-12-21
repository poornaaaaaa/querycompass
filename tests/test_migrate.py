"""Tests for the migration runner and the qc schema.

The first group needs no database. The second group creates a throwaway empty database
(qc_test_<random>) on the server, applies the migrations there and drops it afterwards.
It never touches the querycompass database. If PostgreSQL cannot be reached, those tests
are skipped (and pytest says so); they are not counted as passed.
"""

from __future__ import annotations

import re
import shutil

import psycopg
import pytest
from psycopg import errors

from querycompass import migrate

EXPECTED_TABLES = {
    "workload",
    "query",
    "snapshot",
    "candidate_index",
    "candidate_index_column",
    "plan_capture",
    "experiment",
    "model_version",
    "recommendation",
    "baseline_score",
    "schema_migrations",
}


# ---------- tests that need no database ----------


def test_real_migrations_are_numbered_without_gaps():
    files = migrate.list_migrations()
    assert len(files) >= 9
    assert [p.name[:3] for p in files] == [f"{i:03d}" for i in range(1, len(files) + 1)]


def test_every_object_is_created_in_the_qc_schema():
    pattern = re.compile(
        r"CREATE\s+(?:UNIQUE\s+)?(?:TABLE|VIEW)\s+(?:IF NOT EXISTS\s+)?(\S+)"
        r"|CREATE\s+(?:UNIQUE\s+)?INDEX\s+\S+\s+ON\s+(\S+)"
        r"|ALTER\s+TABLE\s+(?:IF EXISTS\s+)?(\S+)"
        r"|CREATE\s+(?:OR\s+REPLACE\s+)?FUNCTION\s+([^\s(]+)"
        r"|CREATE\s+TRIGGER\s+\S+[^;]*?\bON\s+(\S+)",
        re.IGNORECASE,
    )
    for path in migrate.list_migrations():
        targets = [
            next(g for g in found if g) for found in pattern.findall(path.read_text())
        ]
        assert targets, f"{path.name} creates nothing"
        for target in targets:
            assert target.startswith("qc."), (
                f"{path.name}: {target} is outside schema qc"
            )


def test_list_migrations_rejects_bad_names(tmp_path):
    (tmp_path / "create_stuff.sql").write_text("SELECT 1;")
    with pytest.raises(migrate.MigrationError):
        migrate.list_migrations(tmp_path)


def test_list_migrations_rejects_gaps(tmp_path):
    (tmp_path / "001_a.sql").write_text("SELECT 1;")
    (tmp_path / "003_c.sql").write_text("SELECT 1;")
    with pytest.raises(migrate.MigrationError):
        migrate.list_migrations(tmp_path)


def test_checksum_changes_with_content():
    assert migrate.checksum("a") == migrate.checksum("a")
    assert migrate.checksum("a") != migrate.checksum("b")
    assert len(migrate.checksum("a")) == 64


def test_read_env_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# note\nPOSTGRES_PASSWORD='secret'\n")
    assert migrate.read_env_file(env) == {"POSTGRES_PASSWORD": "secret"}
    assert migrate.read_env_file(tmp_path / "missing") == {}


# ---------- tests that need a PostgreSQL server ----------


def table_names(connection, schema):
    rows = connection.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = %s AND table_type = 'BASE TABLE'",
        (schema,),
    ).fetchall()
    return {r[0] for r in rows}


def test_migrations_create_every_table(conn):
    assert table_names(conn, "qc") == EXPECTED_TABLES


def test_nothing_is_created_outside_qc(conn):
    assert table_names(conn, "public") == set()


def test_label_view_exists(conn):
    row = conn.execute(
        "SELECT 1 FROM information_schema.views "
        "WHERE table_schema = 'qc' AND table_name = 'experiment_label'"
    ).fetchone()
    assert row is not None


def test_applied_files_are_recorded_and_second_run_does_nothing(conn):
    files = [p.name for p in migrate.list_migrations()]
    recorded = conn.execute(
        "SELECT filename FROM qc.schema_migrations ORDER BY filename"
    ).fetchall()
    assert [r[0] for r in recorded] == files
    assert migrate.migrate(conn) == []


def test_changed_applied_file_is_rejected(empty_db, tmp_path):
    for path in migrate.list_migrations():
        shutil.copy(path, tmp_path / path.name)
    with psycopg.connect(**empty_db) as connection:
        migrate.migrate(connection, tmp_path)
        (tmp_path / "002_snapshot.sql").write_text("-- edited after it was applied\n")
        with pytest.raises(migrate.MigrationError):
            migrate.migrate(connection, tmp_path)


def test_failed_file_is_rolled_back_and_not_recorded(empty_db, tmp_path):
    (tmp_path / "001_ok.sql").write_text("CREATE TABLE qc.t1 (id int PRIMARY KEY);")
    (tmp_path / "002_bad.sql").write_text(
        "CREATE TABLE qc.t2 (id int PRIMARY KEY); SELECT * FROM qc.does_not_exist;"
    )
    with psycopg.connect(**empty_db) as connection:
        with pytest.raises(migrate.MigrationError):
            migrate.migrate(connection, tmp_path)
        assert table_names(connection, "qc") == {"t1", "schema_migrations"}
        recorded = connection.execute(
            "SELECT filename FROM qc.schema_migrations"
        ).fetchall()
        assert [r[0] for r in recorded] == ["001_ok.sql"]


@pytest.fixture
def ids(conn):
    """Insert one valid workload, query and candidate; return their ids."""
    workload = conn.execute(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) "
        "VALUES ('tpch', 0.1, 42) RETURNING workload_id"
    ).fetchone()[0]
    query = conn.execute(
        "INSERT INTO qc.query (workload_id, query_text) VALUES (%s, 'SELECT 1') RETURNING query_id",
        (workload,),
    ).fetchone()[0]
    candidate = conn.execute(
        "INSERT INTO qc.candidate_index (workload_id, table_name) "
        "VALUES (%s, 'lineitem') RETURNING candidate_id",
        (workload,),
    ).fetchone()[0]
    return {"w": workload, "q": query, "c": candidate}


BAD_INSERTS = [
    (
        "scale factor must be positive",
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES ('x', 0, 1)",
        errors.CheckViolation,
    ),
    (
        "same query text twice in one workload",
        "INSERT INTO qc.query (workload_id, query_text) VALUES (%(w)s, 'SELECT 1')",
        errors.UniqueViolation,
    ),
    (
        "query needs a real workload",
        "INSERT INTO qc.query (workload_id, query_text) VALUES (999999, 'SELECT 2')",
        errors.ForeignKeyViolation,
    ),
    (
        "query text is required",
        "INSERT INTO qc.query (workload_id, query_text) VALUES (%(w)s, NULL)",
        errors.NotNullViolation,
    ),
    (
        "baseline plan must not name a candidate",
        (
            "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, plan_json) "
            "VALUES (%(q)s, %(c)s, 'baseline', false, '[]')"
        ),
        errors.CheckViolation,
    ),
    (
        "built plan must name a candidate",
        (
            "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, plan_json) "
            "VALUES (%(q)s, NULL, 'built', false, '[]')"
        ),
        errors.CheckViolation,
    ),
    (
        "plan json must be an array",
        (
            "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, plan_json) "
            "VALUES (%(q)s, NULL, 'baseline', false, '{}')"
        ),
        errors.CheckViolation,
    ),
    (
        "ok experiment needs its measurements",
        (
            "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed) "
            "VALUES (%(q)s, %(c)s, 'ok', 5, 42)"
        ),
        errors.CheckViolation,
    ),
    (
        "experiment needs a real query",
        (
            "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed) "
            "VALUES (999999, %(c)s, 'timeout', 5, 42)"
        ),
        errors.ForeignKeyViolation,
    ),
    (
        "learned recommendation needs a model version",
        (
            "INSERT INTO qc.recommendation (candidate_id, method, storage_budget_bytes, rank_no, score) "
            "VALUES (%(c)s, 'learned', 1000, 1, 1.5)"
        ),
        errors.CheckViolation,
    ),
    (
        "verified recommendation needs a verified speedup",
        (
            "INSERT INTO qc.recommendation "
            "(candidate_id, method, storage_budget_bytes, rank_no, score, status) "
            "VALUES (%(c)s, 'whatif', 1000, 1, 1.5, 'verified')"
        ),
        errors.CheckViolation,
    ),
]


@pytest.mark.parametrize(
    ("statement", "error"),
    [pytest.param(statement, error, id=why) for why, statement, error in BAD_INSERTS],
)
def test_bad_rows_are_rejected(conn, ids, statement, error):
    with pytest.raises(error), conn.transaction():
        conn.execute(statement, ids)


def test_good_rows_are_accepted(conn, ids):
    conn.execute(
        "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, plan_json) "
        "VALUES (%(q)s, NULL, 'baseline', true, '[]')",
        ids,
    )
    conn.execute(
        "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed, "
        "median_ms_without, median_ms_with, shared_hit_without, shared_read_without, "
        "shared_hit_with, shared_read_with) VALUES (%(q)s, %(c)s, 'ok', 5, 42, 200, 50, 900, 10, 100, 5)",
        ids,
    )
    speedup, without, with_ = conn.execute(
        "SELECT speedup, buffers_without, buffers_with FROM qc.experiment_label"
    ).fetchone()
    assert float(speedup) == pytest.approx(4.0)
    assert (without, with_) == (910, 105)


def test_one_baseline_plan_per_query(conn, ids):
    insert = (
        "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, plan_json) "
        "VALUES (%(q)s, NULL, 'baseline', true, '[]')"
    )
    conn.execute(insert, ids)
    with pytest.raises(errors.UniqueViolation), conn.transaction():
        conn.execute(insert, ids)


def test_snapshot_is_a_weak_entity_of_query(conn, ids):
    insert = (
        "INSERT INTO qc.snapshot (query_id, snapshot_no, calls, total_exec_time_ms, "
        "rows_returned, shared_blks_hit, shared_blks_read) VALUES (%(q)s, 1, 10, 55.5, 10, 100, 2)"
    )
    conn.execute(insert, ids)
    with pytest.raises(errors.UniqueViolation), conn.transaction():
        conn.execute(insert, ids)  # same (query_id, snapshot_no)
    conn.execute("DELETE FROM qc.query WHERE query_id = %(q)s", ids)
    left = conn.execute("SELECT count(*) FROM qc.snapshot").fetchone()[0]
    assert left == 0  # snapshots disappear with their query


# ---------- the same-workload rule (migration 010) ----------


@pytest.fixture
def other(conn, ids):
    """A second workload with its own query and candidate."""
    workload = conn.execute(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) "
        "VALUES ('synthetic', 1, 42) RETURNING workload_id"
    ).fetchone()[0]
    query = conn.execute(
        "INSERT INTO qc.query (workload_id, query_text) VALUES (%s, 'SELECT 2') "
        "RETURNING query_id",
        (workload,),
    ).fetchone()[0]
    candidate = conn.execute(
        "INSERT INTO qc.candidate_index (workload_id, table_name) "
        "VALUES (%s, 'events') RETURNING candidate_id",
        (workload,),
    ).fetchone()[0]
    model = conn.execute(
        "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, "
        "feature_names, artifact_path) VALUES ('hypopg_whatif', 'v1', %s, 42, '[]', 'x') "
        "RETURNING model_version_id",
        (ids["w"],),
    ).fetchone()[0]
    return {**ids, "w2": workload, "q2": query, "c2": candidate, "m": model}


CROSS_WORKLOAD_INSERTS = {
    "experiment": (
        "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed) "
        "VALUES (%(q)s, %(c2)s, 'timeout', 5, 42)"
    ),
    "plan_capture": (
        "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, "
        "plan_json) VALUES (%(q2)s, %(c)s, 'built', false, '[]')"
    ),
    "baseline_score": (
        "INSERT INTO qc.baseline_score (model_version_id, query_id, candidate_id, rank_no, "
        "score) VALUES (%(m)s, %(q)s, %(c2)s, 1, 1.0)"
    ),
}


@pytest.mark.parametrize("table", sorted(CROSS_WORKLOAD_INSERTS))
def test_a_pair_from_two_workloads_is_rejected(conn, other, table):
    with pytest.raises(errors.CheckViolation, match="workload"), conn.transaction():
        conn.execute(CROSS_WORKLOAD_INSERTS[table], other)


@pytest.mark.parametrize("table", sorted(CROSS_WORKLOAD_INSERTS))
def test_a_pair_from_one_workload_is_accepted(conn, other, table):
    same = {**other, "c2": other["c"], "q2": other["q"]}
    conn.execute(CROSS_WORKLOAD_INSERTS[table], same)


def test_rows_without_a_pair_are_not_checked(conn, other):
    conn.execute(
        "INSERT INTO qc.baseline_score (model_version_id, query_id, candidate_id, rank_no, "
        "score) VALUES (%(m)s, NULL, %(c2)s, 1, 1.0)",
        other,
    )


def test_repointing_a_pair_across_workloads_is_rejected(conn, other):
    conn.execute(
        "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed) "
        "VALUES (%(q)s, %(c)s, 'timeout', 5, 42)",
        other,
    )
    with pytest.raises(errors.CheckViolation), conn.transaction():
        conn.execute("UPDATE qc.experiment SET candidate_id = %(c2)s", other)


def test_moving_a_paired_query_or_candidate_is_rejected(conn, other):
    conn.execute(
        "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed) "
        "VALUES (%(q)s, %(c)s, 'timeout', 5, 42)",
        other,
    )
    with pytest.raises(errors.CheckViolation), conn.transaction():
        conn.execute(
            "UPDATE qc.query SET workload_id = %(w2)s WHERE query_id = %(q)s", other
        )
    with pytest.raises(errors.CheckViolation), conn.transaction():
        conn.execute(
            "UPDATE qc.candidate_index SET workload_id = %(w2)s "
            "WHERE candidate_id = %(c)s",
            other,
        )
    # an unpaired row may still move
    conn.execute(
        "UPDATE qc.query SET workload_id = %(w)s WHERE query_id = %(q2)s", other
    )


def test_migration_010_refuses_stored_rows_that_break_the_rule(empty_db, tmp_path):
    """Apply 001-009, store a mixed pair, then 010 must fail and leave nothing behind."""
    for path in migrate.list_migrations():
        if path.name < "010":
            shutil.copy(path, tmp_path / path.name)
    with psycopg.connect(**empty_db) as connection:
        migrate.migrate(connection, tmp_path)
        w1, w2 = (
            connection.execute(
                "INSERT INTO qc.workload (name, scale_factor, generator_seed) "
                "VALUES (%s, 1, 42) RETURNING workload_id",
                (name,),
            ).fetchone()[0]
            for name in ("a", "b")
        )
        query = connection.execute(
            "INSERT INTO qc.query (workload_id, query_text) VALUES (%s, 'SELECT 1') "
            "RETURNING query_id",
            (w1,),
        ).fetchone()[0]
        candidate = connection.execute(
            "INSERT INTO qc.candidate_index (workload_id, table_name) VALUES (%s, 't') "
            "RETURNING candidate_id",
            (w2,),
        ).fetchone()[0]
        connection.execute(
            "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed) "
            "VALUES (%s, %s, 'timeout', 5, 42)",
            (query, candidate),
        )
        connection.commit()
        shutil.copy(
            migrate.MIGRATIONS_DIR / "010_same_workload.sql",
            tmp_path / "010_same_workload.sql",
        )
        with pytest.raises(migrate.MigrationError, match="different workloads"):
            migrate.migrate(connection, tmp_path)
        functions = connection.execute(
            "SELECT count(*) FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace "
            "WHERE n.nspname = 'qc' AND p.proname = 'check_pair_same_workload'"
        ).fetchone()[0]
        assert functions == 0
