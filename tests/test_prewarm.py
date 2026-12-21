"""Tests for labels/prewarm.py: the fit check (pure) and loading a real schema into shared_buffers."""

from __future__ import annotations

import pytest

from querycompass.labels import prewarm

MB = 2**20

# ---------- pure ----------


def test_a_schema_within_the_share_fits():
    prewarm.check_fits("s", 800 * MB, 1000 * MB, max_share=0.8)  # exactly at the limit


def test_a_schema_over_the_share_is_refused_with_the_size_needed():
    with pytest.raises(prewarm.CacheTooSmall, match="at least 1250 MB"):
        prewarm.check_fits("s", 1000 * MB, 1000 * MB, max_share=0.8)


def test_the_sf1_tpch_schema_with_its_25_percent_budget_needs_more_than_2gb():
    """The numbers measured on querycompass_sf1 on 14 Dec 2026: 1,469 MB in schema public."""
    needed = prewarm.with_budget(1469 * MB, 25)
    with pytest.raises(prewarm.CacheTooSmall):
        prewarm.check_fits("public", needed, 2048 * MB)
    prewarm.check_fits("public", needed, 3072 * MB)


def test_with_budget_adds_the_largest_budget_share():
    assert prewarm.with_budget(1000, 25) == 1250
    assert prewarm.with_budget(1000, 0) == 1000


# ---------- against a real server ----------


@pytest.fixture
def warm_schema(conn):
    conn.execute("CREATE SCHEMA pw")
    conn.execute(
        "CREATE TABLE pw.t AS SELECT g AS a, repeat(md5(g::text), 3) AS b "
        "FROM generate_series(1, 5000) g"
    )
    conn.execute("CREATE INDEX t_a ON pw.t (a)")
    conn.execute("INSERT INTO qc.workload (name, pg_schema, scale_factor, generator_seed) "
                 "VALUES ('pw_load', 'pw', 1, 1)")  # fmt: skip
    conn.commit()
    return "pw"


def test_prewarm_loads_every_block_of_the_tables_and_indexes(conn, warm_schema):
    names = {name for name, _ in prewarm.schema_relations(conn, warm_schema)}
    assert {"pw.t", "pw.t_a"} <= names
    report = prewarm.prewarm_schema(conn, warm_schema)
    pages = report.schema_bytes // 8192
    assert report.blocks_loaded == pages > 0
    assert report.shared_buffers_bytes == prewarm.shared_buffers_bytes(conn)


def test_prewarm_refuses_a_schema_that_does_not_fit(conn, warm_schema):
    with pytest.raises(prewarm.CacheTooSmall, match="QC_SHARED_BUFFERS"):
        prewarm.prewarm_schema(conn, warm_schema, max_share=1e-9)


def test_preflight_checks_each_workload_with_its_largest_budget(conn, warm_schema):
    needed = prewarm.preflight(conn, ["pw_load"], 25)
    total = sum(size for _, size in prewarm.schema_relations(conn, warm_schema))
    assert needed == {"pw": prewarm.with_budget(total, 25)}
    with pytest.raises(prewarm.CacheTooSmall):
        prewarm.preflight(conn, ["pw_load"], 25, max_share=1e-9)


def test_preflight_names_an_unknown_workload(conn):
    with pytest.raises(ValueError, match="no workload named nope"):
        prewarm.preflight(conn, ["nope"], 25)


def test_prewarm_works_whatever_schema_comes_first_on_the_search_path(
    conn, warm_schema
):
    """The 21 Dec 2026 failure: created under one search path, called under another."""
    conn.execute("CREATE SCHEMA other")
    conn.execute("SET search_path = pw, public")
    first = prewarm.prewarm_schema(conn, warm_schema)
    conn.execute("SET search_path = other")
    again = prewarm.prewarm_schema(conn, warm_schema)
    assert first.blocks_loaded == again.blocks_loaded > 0
    where = conn.execute(
        "SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace "
        "WHERE e.extname = 'pg_prewarm'"
    ).fetchone()[0]
    assert where == "public"


def test_an_extension_already_in_another_schema_is_still_found(conn, warm_schema):
    conn.execute("CREATE EXTENSION pg_prewarm SCHEMA pw")
    conn.execute("SET search_path = public")
    assert prewarm.prewarm_schema(conn, warm_schema).blocks_loaded > 0
