"""Tests for the workload generators.

The main promise: a workload is byte-for-byte reproducible from its seed. Most tests need no
database. The last group needs the throwaway database from conftest.py and is skipped when
no PostgreSQL server is reachable.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import subprocess
import sys
from collections import Counter

import pytest

from querycompass.workload import common, synthetic, tpch
from querycompass.workload.store import record_workload

SMALL = synthetic.Params(seed=42, scale=0.05)  # 1000 users, 100 products, 10000 events

# ---------- workload A ----------


def test_tpch_default_is_300_distinct_queries_25_per_template():
    workload = tpch.generate(42)
    assert len(workload.queries) == 300
    assert len({q.sql for q in workload.queries}) == 300
    counts = Counter(q.template for q in workload.queries)
    assert len(counts) == 12
    assert set(counts.values()) == {25}


def test_tpch_queries_cover_the_four_tables_and_are_plain_sql():
    queries = [q.sql for q in tpch.generate(42).queries]
    for table in ("lineitem", "orders", "customer", "part"):
        assert any(re.search(rf"\b{table}\b", sql) for sql in queries), table
    for sql in queries:
        assert "$" not in sql and ";" not in sql and "\n" not in sql
        assert " WHERE " in sql


def test_tpch_same_seed_gives_identical_workload_and_file_text():
    first, second = tpch.generate(42), tpch.generate(42)
    assert first == second
    assert common.render_sql_file(first) == common.render_sql_file(second)


def test_tpch_other_seed_gives_other_queries():
    assert tpch.generate(1).queries != tpch.generate(2).queries


def test_tpch_keys_stay_inside_the_scale_factor():
    small = tpch.generate(42, n_queries=120, scale_factor=0.01)
    partkeys = [
        int(m.group(1))
        for q in small.queries
        if (m := re.search(r"l_partkey = (\d+)", q.sql))
    ]
    assert partkeys and max(partkeys) <= 2000  # 200000 * 0.01


# ---------- workload B ----------


def test_synthetic_default_is_300_distinct_queries_30_per_template():
    workload = synthetic.generate(42)
    assert len(workload.queries) == 300
    assert len({q.sql for q in workload.queries}) == 300
    assert set(Counter(q.template for q in workload.queries).values()) == {30}
    assert workload.pg_schema == "synth"


def test_synthetic_queries_only_use_the_synth_schema():
    bare = re.compile(r"(?<!synth\.)\b(?:events|users|products)\b")
    for query in synthetic.generate(42).queries:
        assert "synth." in query.sql
        assert not bare.search(query.sql), query.sql


def test_synthetic_same_seed_gives_identical_workload_and_other_seed_differs():
    assert synthetic.generate(42) == synthetic.generate(42)
    assert synthetic.generate(1).queries != synthetic.generate(2).queries


def test_synthetic_data_is_identical_for_the_same_seed():
    assert synthetic.generate_tables(SMALL) == synthetic.generate_tables(SMALL)
    other = synthetic.generate_tables(synthetic.Params(seed=43, scale=0.05))
    assert other["events"] != synthetic.generate_tables(SMALL)["events"]


def test_synthetic_data_is_skewed_and_correlated():
    tables = synthetic.generate_tables(SMALL)
    events = tables["events"]
    assert [int(e[0]) for e in events] == list(
        range(1, len(events) + 1)
    )  # key is unique

    # correlation: city determines country, status follows category
    assert all(int(e[4]) // synthetic.CITIES_PER_COUNTRY == int(e[3]) for e in events)
    follows = sum(
        1 for e in events if (int(e[6]) - int(e[5])) % synthetic.N_STATUSES in (0, 1)
    )
    assert (
        follows / len(events) > 0.8
    )  # about 0.88 expected; an independent column gives 0.4

    # skew: the hottest user has far more events than the average user
    per_user = Counter(e[1] for e in events)
    average = len(events) / SMALL.n_users
    assert per_user.most_common(1)[0][1] > 10 * average

    # skew: the most frequent country is much more common than a middle one
    per_country = Counter(int(e[3]) for e in events)
    assert per_country.most_common(1)[0][1] > 5 * per_country[25]


def test_zipf_is_skewed_and_stays_in_range():
    zipf = common.Zipf(100, 1.2)
    rng = random.Random("zipf-test")
    counts = Counter(zipf.sample(rng) for _ in range(20_000))
    assert min(counts) >= 1 and max(counts) <= 100
    assert counts[1] > 5 * counts[10]  # expected ratio is 10**1.2, about 16


# ---------- reproducibility of the files ----------


def test_files_are_byte_identical_when_written_twice(tmp_path):
    for module, name in (
        (tpch, "tpch_templates_seed42"),
        (synthetic, "synthetic_skew_seed42"),
    ):
        workload = module.generate(42, n_queries=60)
        path_a, digest_a = common.write_workload_file(workload, tmp_path / "a")
        path_b, digest_b = common.write_workload_file(
            module.generate(42, n_queries=60), tmp_path / "b"
        )
        assert path_a.name == path_b.name == f"{name}.sql"
        assert path_a.read_bytes() == path_b.read_bytes()
        assert digest_a == digest_b == hashlib.sha256(path_a.read_bytes()).hexdigest()


def test_synthetic_data_files_are_byte_identical_when_written_twice(tmp_path):
    digests_a = synthetic.write_data_files(SMALL, tmp_path / "a")
    digests_b = synthetic.write_data_files(SMALL, tmp_path / "b")
    assert digests_a == digests_b
    assert set(digests_a) == {
        "synthetic_skew_seed42_schema.sql",
        "synthetic_skew_seed42_data/users.csv",
        "synthetic_skew_seed42_data/products.csv",
        "synthetic_skew_seed42_data/events.csv",
    }
    for name in digests_a:
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()


def test_output_does_not_depend_on_pythonhashseed(tmp_path):
    """Two fresh interpreters with different hash seeds must produce identical files."""
    code = (
        "import sys, hashlib; "
        "from pathlib import Path; "
        "from querycompass.workload import common, synthetic, tpch; "
        "out = Path(sys.argv[1]); "
        "parts = [common.write_workload_file(tpch.generate(7, 120), out)[1], "
        "common.write_workload_file(synthetic.generate(7, 120, 0.05), out)[1]]; "
        "parts += list(synthetic.write_data_files(synthetic.Params(7, 0.05), out).values()); "
        "print(hashlib.sha256(''.join(parts).encode()).hexdigest())"
    )
    results = []
    for hash_seed, folder in (("1", "one"), ("2", "two")):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        done = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / folder)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(done.stdout.strip())
    assert results[0] == results[1]
    assert len(results[0]) == 64


def test_sql_file_format():
    text = common.render_sql_file(tpch.generate(42, n_queries=12))
    lines = text.splitlines()
    assert lines[0] == "-- workload: tpch_templates_seed42"
    statements = [line for line in lines if line and not line.startswith("--")]
    assert len(statements) == 12 and all(line.endswith(";") for line in statements)
    assert text.endswith("\n")


def test_generate_queries_fails_when_a_template_cannot_vary():
    always_same = [("constant", lambda rng, ctx: "SELECT 1")]
    with pytest.raises(ValueError, match="constant"):
        common.generate_queries(always_same, random.Random(1), None, 2)


# ---------- tests that need a PostgreSQL server ----------


def stored_counts(conn):
    return conn.execute(
        "SELECT (SELECT count(*) FROM qc.workload), (SELECT count(*) FROM qc.query)"
    ).fetchone()


def test_recording_twice_does_not_duplicate_rows(conn):
    workload = tpch.generate(42, n_queries=24)
    first = record_workload(conn, workload)
    assert (first.queries_inserted, first.queries_existing) == (24, 0)
    second = record_workload(conn, workload)
    assert (second.queries_inserted, second.queries_existing) == (0, 24)
    assert second.workload_id == first.workload_id
    assert stored_counts(conn) == (1, 24)
    row = conn.execute(
        "SELECT name, pg_schema, generator_seed FROM qc.workload"
    ).fetchone()
    assert row == ("tpch_templates_seed42", "public", 42)


def test_recording_a_smaller_file_than_the_database_is_refused(conn):
    record_workload(conn, tpch.generate(42, n_queries=36))
    with pytest.raises(ValueError, match="qc has 36 queries"):
        record_workload(conn, tpch.generate(42, n_queries=24))
    assert stored_counts(conn) == (1, 36)  # nothing was changed by the refused call


def test_both_workloads_get_their_own_rows(conn):
    record_workload(conn, tpch.generate(42, n_queries=12))
    record_workload(conn, synthetic.generate(42, n_queries=10))
    names = conn.execute(
        "SELECT name, pg_schema FROM qc.workload ORDER BY name"
    ).fetchall()
    assert names == [
        ("synthetic_skew_seed42", "synth"),
        ("tpch_templates_seed42", "public"),
    ]


def test_synthetic_data_loads_and_every_query_runs(conn, tmp_path):
    params = synthetic.Params(seed=42, scale=0.02)
    synthetic.write_data_files(params, tmp_path)
    counts = synthetic.load_into_postgres(conn, tmp_path / synthetic.data_dir_name(42))
    assert counts == {
        "users": params.n_users,
        "products": params.n_products,
        "events": params.n_events,
    }
    for query in synthetic.generate(42, scale=0.02).queries:
        conn.execute(
            query.sql
        ).fetchall()  # raises if any query is invalid on PostgreSQL
