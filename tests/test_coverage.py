"""Tests for features/coverage.py: which columns a query reads, and whether an index covers them."""

from __future__ import annotations

import math

from querycompass.features.coverage import coverage_features, read_columns

CATALOG = {
    "lineitem": frozenset(
        {"l_orderkey", "l_shipdate", "l_extendedprice", "l_linestatus"}
    ),
    "orders": frozenset({"o_orderkey", "o_orderdate", "o_orderpriority"}),
}


def test_columns_only_read_in_the_select_list_and_aggregates_count():
    sql = (
        "SELECT l_linestatus, sum(l_extendedprice) FROM lineitem "
        "WHERE l_shipdate >= DATE '1995-01-01' GROUP BY l_linestatus"
    )
    assert read_columns(sql, CATALOG) == {
        "lineitem": {"l_linestatus", "l_extendedprice", "l_shipdate"}
    }


def test_aliases_joins_and_subqueries_resolve_to_their_tables():
    sql = (
        "SELECT o.o_orderpriority, count(*) FROM orders o "
        "WHERE o.o_orderdate < DATE '1996-01-01' AND EXISTS "
        "(SELECT 1 FROM lineitem l WHERE l.l_orderkey = o.o_orderkey) "
        "GROUP BY o.o_orderpriority"
    )
    assert read_columns(sql, CATALOG) == {
        "orders": {"o_orderpriority", "o_orderdate", "o_orderkey"},
        "lineitem": {"l_orderkey"},
    }


def test_count_star_reads_nothing_but_select_star_reads_everything():
    assert read_columns("SELECT count(*) FROM orders", CATALOG) == {}
    assert read_columns("SELECT * FROM orders", CATALOG) == {
        "orders": set(CATALOG["orders"])
    }
    assert read_columns("SELECT o.* FROM orders o", CATALOG) == {
        "orders": set(CATALOG["orders"])
    }


def test_an_index_holding_every_read_column_covers_the_query():
    read = {"orders": {"o_orderdate", "o_orderpriority"}}
    got = coverage_features(read, "orders", ("o_orderpriority", "o_orderdate"))
    assert got == {"covers_query_columns": 1.0, "covered_column_share": 1.0}


def test_a_missing_column_means_no_cover_and_a_share():
    read = {"lineitem": {"l_linestatus", "l_shipdate", "l_extendedprice"}}
    got = coverage_features(read, "lineitem", ("l_linestatus", "l_shipdate"))
    assert got["covers_query_columns"] == 0.0
    assert got["covered_column_share"] == 2 / 3


def test_a_query_reading_no_column_of_the_table_is_covered_and_unparsed_sql_is_nan():
    assert coverage_features({}, "orders", ("o_orderdate",)) == {
        "covers_query_columns": 1.0,
        "covered_column_share": 1.0,
    }
    assert all(
        math.isnan(v) for v in coverage_features(None, "orders", ("x",)).values()
    )


def test_a_qualified_star_reads_only_its_own_table():
    sql = "SELECT o.* FROM orders o JOIN lineitem l ON l.l_orderkey = o.o_orderkey"
    assert read_columns(sql, CATALOG) == {
        "orders": set(CATALOG["orders"]),
        "lineitem": {"l_orderkey"},
    }
