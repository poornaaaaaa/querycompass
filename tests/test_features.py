"""Tests for feature extraction.

Frozen fixtures: tests/fixtures/features/tpch_sf0.1_*.json are REAL captures from the TPC-H SF 0.1
development database (plan = EXPLAIN FORMAT JSON with parallel query off, stats = pg_class and
pg_stats of the index columns). The expected values below were checked by hand against the printed
plans and stats, and the selectivities were recomputed with a separately written calculation. They
are also compared with PostgreSQL's own row estimate in the plan (an independent oracle).
Exact-arithmetic tests use tiny made-up statistics. The last group needs a PostgreSQL server.
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import pytest

from querycompass.candidates.extract import ColumnUse
from querycompass.features import plan as plan_features
from querycompass.features import predicates, selectivity
from querycompass.features.build import (
    FEATURE_NAMES,
    KEY_COLUMNS,
    FeatureTable,
    missing_counts,
    pair_features,
    write_csv,
)
from querycompass.features.predicates import Predicate
from querycompass.features.stats import ColumnStats, TableStats

ROOT = Path(__file__).resolve().parent.parent
FIXTURE_DIR = ROOT / "tests" / "fixtures" / "features"
NAN = math.nan
CASES = {
    p.stem.removeprefix("tpch_sf0.1_"): json.loads(p.read_text())
    for p in sorted(FIXTURE_DIR.glob("tpch_sf0.1_*.json"))
}
WHATIF = 1000.0  # a made-up what-if benefit; the feature just passes it through


def features_of(name, whatif=WHATIF, stats=True):
    case = CASES[name]
    return pair_features(
        case["plan"],
        case["candidate"]["table"],
        tuple(case["candidate"]["columns"]),
        [ColumnUse(*u) for u in case["uses"]],
        TableStats.from_fixture(case["table_stats"]) if stats else None,
        whatif,
    )


def same(a, b):
    if isinstance(b, float) and math.isnan(b):
        return isinstance(a, float) and math.isnan(a)
    return a == pytest.approx(b, rel=1e-6, abs=1e-12)


def flags(**on):
    """The ten node flags, all 0 except the ones named."""
    base = dict.fromkeys(plan_features.NODE_FLAGS, 0.0)
    assert set(on) <= set(base), set(on) - set(base)
    return {**base, **{k: float(v) for k, v in on.items()}}


# Hand-checked values, one dict per fixture, every feature named.
EXPECTED = {
    # Seq Scan customer; 3 index columns; segment and nation are equality, acctbal is a range.
    "customer_segment_three_columns": {
        "plan_total_cost": 623.5,
        "plan_est_rows": 102.0,
        "plan_n_nodes": 1.0,
        **flags(node_seq_scan=1),
        "table_scan_count": 1.0,
        "scan_rows_est": 102.0,
        "scan_rows_frac": 102 / 15000,
        "scan_is_seq": 1.0,
        "scan_cost_share": 1.0,
        "table_rows": 15000.0,
        "table_pages": 361.0,
        "n_index_cols": 3.0,
        "col1_n_distinct": 5.0,
        "col2_n_distinct": 25.0,
        "col3_n_distinct": 0.9924667 * 15000,
        "col1_abs_correlation": 0.21323153,
        "col2_abs_correlation": 0.04847743,
        "col3_abs_correlation": 0.004250644,
        "lead_null_frac": 0.0,
        "lead_distinct_frac": 5 / 15000,
        "lead_pred_selectivity": 0.1986,
        "index_pred_selectivity": 0.006822309949504003,
        "n_index_cols_with_pred": 3.0,
        "leading_is_eq": 1.0,
        "leading_is_range": 0.0,
        "leading_is_join": 0.0,
        "prefix_eq_len": 2.0,
        "whatif_benefit": WHATIF,
        "whatif_benefit_ratio": WHATIF / 623.5,
    },
    # Sort over Seq Scan orders; custkey = 2987 is not a common value; orderdate is a range + order.
    "orders_custkey_custkey_orderdate": {
        "plan_total_cost": 4898.14,
        "plan_est_rows": 8.0,
        "plan_n_nodes": 2.0,
        **flags(node_seq_scan=1, node_sort=1),
        "table_scan_count": 1.0,
        "scan_rows_est": 8.0,
        "scan_rows_frac": 8 / 150000,
        "scan_is_seq": 1.0,
        "scan_cost_share": 4898.0 / 4898.14,
        "table_rows": 150000.0,
        "table_pages": 2648.0,
        "n_index_cols": 2.0,
        "col1_n_distinct": 9684.0,
        "col2_n_distinct": 2406.0,
        "col3_n_distinct": NAN,
        "col1_abs_correlation": 0.0039449567,
        "col2_abs_correlation": 0.002887988,
        "col3_abs_correlation": NAN,
        "lead_null_frac": 0.0,
        "lead_distinct_frac": 9684 / 150000,
        "lead_pred_selectivity": 0.00010103644964732889,
        "index_pred_selectivity": 5.0926204393847835e-05,
        "n_index_cols_with_pred": 2.0,
        "leading_is_eq": 1.0,
        "leading_is_range": 0.0,
        "leading_is_join": 0.0,
        "prefix_eq_len": 1.0,
        "whatif_benefit": WHATIF,
        "whatif_benefit_ratio": WHATIF / 4898.14,
    },
    # Seq Scan lineitem; l_partkey = 19680 and l_shipdate >= a date.
    "partkey_lookup_partkey_shipdate": {
        "plan_total_cost": 20296.58,
        "plan_est_rows": 30.0,
        "plan_n_nodes": 1.0,
        **flags(node_seq_scan=1),
        "table_scan_count": 1.0,
        "scan_rows_est": 30.0,
        "scan_rows_frac": 30 / 600572,
        "scan_is_seq": 1.0,
        "scan_cost_share": 1.0,
        "table_rows": 600572.0,
        "table_pages": 11288.0,
        "n_index_cols": 2.0,
        "col1_n_distinct": 19783.0,
        "col2_n_distinct": 2508.0,
        "col3_n_distinct": NAN,
        "col1_abs_correlation": 0.010786394,
        "col2_abs_correlation": 0.003827169,
        "col3_abs_correlation": NAN,
        "lead_null_frac": 0.0,
        "lead_distinct_frac": 19783 / 600572,
        "lead_pred_selectivity": 5.0504744088174325e-05,
        "index_pred_selectivity": 5.037310253744523e-05,
        "n_index_cols_with_pred": 2.0,
        "leading_is_eq": 1.0,
        "leading_is_range": 0.0,
        "leading_is_join": 0.0,
        "prefix_eq_len": 1.0,
        "whatif_benefit": WHATIF,
        "whatif_benefit_ratio": WHATIF / 20296.58,
    },
    # Hash join of orders and lineitem; l_shipmode IN ('RAIL', 'REG AIR') is padded char(10) data.
    "q12_like_shipmode_in_list": {
        "plan_total_cost": 30540.44,
        "plan_est_rows": 7.0,
        "plan_n_nodes": 6.0,
        **flags(node_seq_scan=1, node_hash_join=1, node_sort=1, node_aggregate=1),
        "table_scan_count": 1.0,
        "scan_rows_est": 2797.0,
        "scan_rows_frac": 2797 / 600572,
        "scan_is_seq": 1.0,
        "scan_cost_share": 24800.87 / 30540.44,
        "table_rows": 600572.0,
        "table_pages": 11288.0,
        "n_index_cols": 1.0,
        "col1_n_distinct": 7.0,
        "col2_n_distinct": NAN,
        "col3_n_distinct": NAN,
        "col1_abs_correlation": 0.13969406,
        "col2_abs_correlation": NAN,
        "col3_abs_correlation": NAN,
        "lead_null_frac": 0.0,
        "lead_distinct_frac": 7 / 600572,
        "lead_pred_selectivity": 0.28526666,
        "index_pred_selectivity": 0.28526666,
        "n_index_cols_with_pred": 1.0,
        "leading_is_eq": 1.0,
        "leading_is_range": 0.0,
        "leading_is_join": 0.0,
        "prefix_eq_len": 1.0,
        "whatif_benefit": WHATIF,
        "whatif_benefit_ratio": WHATIF / 30540.44,
    },
    # Three-table join with an index scan on lineitem; the leading index column o_custkey is only
    # a join column of orders, so it has no literal predicate; o_orderdate < a date has one.
    "q3_like_orders_join_group": {
        "plan_total_cost": 20479.16,
        "plan_est_rows": 10.0,
        "plan_n_nodes": 9.0,
        **flags(
            node_seq_scan=1,
            node_index_scan=1,
            node_nested_loop=1,
            node_hash_join=1,
            node_sort=1,
            node_aggregate=1,
            node_limit=1,
        ),
        "table_scan_count": 1.0,
        "scan_rows_est": 38497.0,
        "scan_rows_frac": 38497 / 150000,
        "scan_is_seq": 1.0,
        "scan_cost_share": 4523.0 / 20479.16,
        "table_rows": 150000.0,
        "table_pages": 2648.0,
        "n_index_cols": 3.0,
        "col1_n_distinct": 9684.0,
        "col2_n_distinct": 2406.0,
        "col3_n_distinct": 1.0,
        "col1_abs_correlation": 0.0039449567,
        "col2_abs_correlation": 0.002887988,
        "col3_abs_correlation": 1.0,
        "lead_null_frac": 0.0,
        "lead_distinct_frac": 9684 / 150000,
        "lead_pred_selectivity": NAN,
        "index_pred_selectivity": 0.25705586112779166,
        "n_index_cols_with_pred": 1.0,
        "leading_is_eq": 0.0,
        "leading_is_range": 0.0,
        "leading_is_join": 1.0,
        "prefix_eq_len": 0.0,
        "whatif_benefit": WHATIF,
        "whatif_benefit_ratio": WHATIF / 20479.16,
    },
    # Aggregate over Seq Scan lineitem; three range predicates; the index column is l_shipdate.
    "q6_like_shipdate": {
        "plan_total_cost": 24850.07,
        "plan_est_rows": 1.0,
        "plan_n_nodes": 2.0,
        **flags(node_seq_scan=1, node_aggregate=1),
        "table_scan_count": 1.0,
        "scan_rows_est": 9838.0,
        "scan_rows_frac": 9838 / 600572,
        "scan_is_seq": 1.0,
        "scan_cost_share": 24800.87 / 24850.07,
        "table_rows": 600572.0,
        "table_pages": 11288.0,
        "n_index_cols": 1.0,
        "col1_n_distinct": 2508.0,
        "col2_n_distinct": NAN,
        "col3_n_distinct": NAN,
        "col1_abs_correlation": 0.003827169,
        "col2_abs_correlation": NAN,
        "col3_abs_correlation": NAN,
        "lead_null_frac": 0.0,
        "lead_distinct_frac": 2508 / 600572,
        "lead_pred_selectivity": 0.1442412649399461,
        "index_pred_selectivity": 0.1442412649399461,
        "n_index_cols_with_pred": 1.0,
        "leading_is_eq": 0.0,
        "leading_is_range": 1.0,
        "leading_is_join": 0.0,
        "prefix_eq_len": 0.0,
        "whatif_benefit": WHATIF,
        "whatif_benefit_ratio": WHATIF / 24850.07,
    },
    # The leading index column l_linestatus is only grouped and ordered by (no predicate, no
    # equality, no range, no join); the second column l_shipdate has the range.
    "shipdate_range_group_led": {
        "plan_total_cost": 20434.32,
        "plan_est_rows": 6.0,
        "plan_n_nodes": 3.0,
        **flags(node_seq_scan=1, node_sort=1, node_aggregate=1),
        "table_scan_count": 1.0,
        "scan_rows_est": 13757.0,
        "scan_rows_frac": 13757 / 600572,
        "scan_is_seq": 1.0,
        "scan_cost_share": 20296.58 / 20434.32,
        "table_rows": 600572.0,
        "table_pages": 11288.0,
        "n_index_cols": 2.0,
        "col1_n_distinct": 2.0,
        "col2_n_distinct": 2508.0,
        "col3_n_distinct": NAN,
        "col1_abs_correlation": 0.4973751,
        "col2_abs_correlation": 0.003827169,
        "col3_abs_correlation": NAN,
        "lead_null_frac": 0.0,
        "lead_distinct_frac": 2 / 600572,
        "lead_pred_selectivity": NAN,
        "index_pred_selectivity": 0.022907162632591405,
        "n_index_cols_with_pred": 1.0,
        "leading_is_eq": 0.0,
        "leading_is_range": 0.0,
        "leading_is_join": 0.0,
        "prefix_eq_len": 0.0,
        "whatif_benefit": WHATIF,
        "whatif_benefit_ratio": WHATIF / 20434.32,
    },
}


# ---------- every feature on the frozen fixtures ----------


def test_there_are_at_least_five_frozen_fixtures_and_each_has_expected_values():
    assert len(CASES) >= 5
    assert set(CASES) == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_every_feature_of_each_fixture_has_a_hand_checked_value(name):
    assert set(EXPECTED[name]) == set(FEATURE_NAMES)  # none forgotten, none invented
    got = features_of(name)
    assert list(got) == list(FEATURE_NAMES)  # fixed column order
    wrong = {k: (got[k], v) for k, v in EXPECTED[name].items() if not same(got[k], v)}
    assert not wrong, wrong


def test_the_fixtures_between_them_exercise_every_node_flag_where_a_real_plan_has_it():
    seen = {k: {EXPECTED[n][k] for n in EXPECTED} for k in plan_features.NODE_FLAGS}
    assert seen["node_seq_scan"] == {
        1.0
    }  # every TPC-H plan here scans something sequentially
    for flag in (
        "node_index_scan",
        "node_nested_loop",
        "node_hash_join",
        "node_sort",
        "node_aggregate",
        "node_limit",
    ):
        assert seen[flag] == {0.0, 1.0}, flag
    # no fixture has these; they are tested on hand-made plans below
    for flag in ("node_merge_join", "node_bitmap_scan", "node_index_only_scan"):
        assert seen[flag] == {0.0}, flag


@pytest.mark.parametrize(
    "name",
    [
        "customer_segment_three_columns",
        "orders_custkey_custkey_orderdate",
        "partkey_lookup_partkey_shipdate",
        "q3_like_orders_join_group",
        "shipdate_range_group_led",
    ],
)
def test_estimated_selectivity_agrees_with_the_planners_own_row_estimate(name):
    """Where the scan's filter holds only predicates on index columns, the planner's rows for that
    scan are table_rows * (the same independent product), so the two must agree."""
    got = features_of(name)
    planner_rows = got["scan_rows_est"]
    mine = got["index_pred_selectivity"] * got["table_rows"]
    assert abs(mine - planner_rows) <= max(1.0, 0.01 * planner_rows), (
        mine,
        planner_rows,
    )


def test_parallel_plans_are_not_what_the_fixtures_hold():
    for case in CASES.values():
        assert "Gather" not in json.dumps(case["plan"])
        assert '"Parallel Aware": true' not in json.dumps(case["plan"])


# ---------- missing information gives NaN, never an invented number ----------


def test_without_statistics_everything_from_pg_stats_is_nan_but_plan_features_remain():
    got = features_of("customer_segment_three_columns", stats=False)
    for name in (
        "table_rows",
        "table_pages",
        "scan_rows_frac",
        "col1_n_distinct",
        "col1_abs_correlation",
        "lead_null_frac",
        "lead_distinct_frac",
        "lead_pred_selectivity",
        "index_pred_selectivity",
    ):
        assert math.isnan(got[name]), name
    assert got["n_index_cols_with_pred"] == 0.0
    assert got["plan_total_cost"] == 623.5 and got["scan_rows_est"] == 102.0
    assert (
        got["leading_is_eq"] == 1.0 and got["prefix_eq_len"] == 2.0
    )  # these come from the query


def test_without_a_what_if_score_both_whatif_features_are_nan():
    got = features_of("q6_like_shipdate", whatif=None)
    assert math.isnan(got["whatif_benefit"]) and math.isnan(got["whatif_benefit_ratio"])


def test_a_table_that_is_not_in_the_plan_has_no_scan_features():
    plan = CASES["q6_like_shipdate"]["plan"]
    got = plan_features.scan_features(plan, "orders", 150000.0)
    assert got["table_scan_count"] == 0.0
    assert all(math.isnan(got[k]) for k in got if k != "table_scan_count")


def test_a_table_never_analyzed_has_unknown_size():
    case = CASES["q6_like_shipdate"]
    stats = TableStats(
        rows=-1.0, pages=0, columns=TableStats.from_fixture(case["table_stats"]).columns
    )
    got = pair_features(
        case["plan"],
        "lineitem",
        ("l_shipdate",),
        [ColumnUse(*u) for u in case["uses"]],
        stats,
        None,
    )
    assert math.isnan(got["table_rows"]) and math.isnan(got["scan_rows_frac"])
    assert math.isnan(got["lead_pred_selectivity"]) and math.isnan(
        got["col1_n_distinct"]
    )


# ---------- plan features on hand-made plans for the node types the fixtures lack ----------


def hand_plan(*node_types):
    node = {"Node Type": node_types[-1], "Plan Rows": 1, "Total Cost": 5.0}
    for node_type in reversed(node_types[:-1]):
        node = {
            "Node Type": node_type,
            "Plan Rows": 2,
            "Total Cost": 9.0,
            "Plans": [node],
        }
    return [{"Plan": node}]


@pytest.mark.parametrize(
    ("node_type", "flag"),
    [
        ("Index Only Scan", "node_index_only_scan"),
        ("Bitmap Heap Scan", "node_bitmap_scan"),
        ("Bitmap Index Scan", "node_bitmap_scan"),
        ("Merge Join", "node_merge_join"),
        ("Incremental Sort", "node_sort"),
        ("Index Scan", "node_index_scan"),
        ("Nested Loop", "node_nested_loop"),
        ("Hash Join", "node_hash_join"),
        ("Limit", "node_limit"),
        ("Aggregate", "node_aggregate"),
        ("Seq Scan", "node_seq_scan"),
    ],
)
def test_each_node_type_switches_on_its_flag_and_only_that_flag(node_type, flag):
    got = plan_features.plan_features(hand_plan("Result", node_type))
    assert got[flag] == 1.0
    assert sum(got[k] for k in plan_features.NODE_FLAGS) == 1.0
    assert got["plan_n_nodes"] == 2.0 and got["plan_total_cost"] == 9.0


def test_a_scan_with_an_index_is_not_flagged_as_sequential():
    plan = [
        {
            "Plan": {
                "Node Type": "Index Scan",
                "Relation Name": "t",
                "Plan Rows": 5,
                "Total Cost": 3.0,
            }
        }
    ]
    got = plan_features.scan_features(plan, "t", 100.0)
    assert (
        got["scan_is_seq"] == 0.0
        and got["scan_rows_frac"] == 0.05
        and got["scan_cost_share"] == 1.0
    )


def test_a_table_scanned_twice_is_counted_twice_and_the_first_scan_is_used():
    inner = {
        "Node Type": "Seq Scan",
        "Relation Name": "t",
        "Plan Rows": 7,
        "Total Cost": 1.0,
    }
    other = {
        "Node Type": "Seq Scan",
        "Relation Name": "T",
        "Plan Rows": 9,
        "Total Cost": 2.0,
    }
    plan = [
        {
            "Plan": {
                "Node Type": "Nested Loop",
                "Plan Rows": 3,
                "Total Cost": 10.0,
                "Plans": [inner, other],
            }
        }
    ]
    got = plan_features.scan_features(plan, "t", 100.0)
    assert got["table_scan_count"] == 2.0 and got["scan_rows_est"] == 7.0


# ---------- selectivity: exact arithmetic on tiny made-up statistics ----------


def col(n_distinct=10.0, null_frac=0.0, mcv=(), hist=(), correlation=None):
    return ColumnStats(n_distinct, null_frac, correlation, tuple(mcv), tuple(hist))


def test_negative_n_distinct_means_a_fraction_of_the_rows():
    assert col(n_distinct=-0.5).distinct(2000.0) == 1000.0
    assert col(n_distinct=-1.0).distinct(300.0) == 300.0
    assert col(n_distinct=42.0).distinct(300.0) == 42.0


def test_equality_on_a_common_value_is_its_stored_frequency():
    c = col(mcv=[("a", 0.4), ("b", 0.2)])
    assert selectivity.eq_selectivity(c, 1000.0, "a") == 0.4
    assert selectivity.eq_selectivity(c, 1000.0, "b") == 0.2


def test_equality_on_another_value_shares_the_rest_over_the_remaining_distinct_values():
    c = col(n_distinct=10.0, mcv=[("a", 0.4), ("b", 0.2)])
    # (1 - 0.6) / (10 - 2) = 0.05
    assert selectivity.eq_selectivity(c, 1000.0, "z") == pytest.approx(0.05)


def test_equality_on_another_value_is_never_above_the_rarest_common_value_and_counts_nulls():
    c = col(
        n_distinct=3.0, mcv=[("a", 0.1), ("b", 0.1)]
    )  # (1-0.2)/(3-2) = 0.8 -> capped at 0.1
    assert selectivity.eq_selectivity(c, 1000.0, "z") == 0.1
    d = col(n_distinct=5.0, null_frac=0.2)  # (1 - 0 - 0.2) / 5 = 0.16
    assert selectivity.eq_selectivity(d, 1000.0, "q") == pytest.approx(0.16)


def test_equality_with_a_fractional_n_distinct_uses_the_row_count():
    c = col(n_distinct=-0.01)  # 1% of 1000 rows = 10 distinct values
    assert selectivity.eq_selectivity(c, 1000.0, "x") == pytest.approx(0.1)


def test_equality_ignores_the_blank_padding_of_char_columns_and_compares_numbers_as_numbers():
    assert (
        selectivity.eq_selectivity(col(mcv=[("MAIL      ", 0.3)]), 100.0, "MAIL") == 0.3
    )
    assert selectivity.eq_selectivity(col(mcv=[("22", 0.3)]), 100.0, "22.0") == 0.3


def test_in_list_adds_the_values_counts_repeats_once_and_stops_at_one():
    c = col(mcv=[("a", 0.4), ("b", 0.2)])
    assert selectivity.in_selectivity(c, 100.0, ["a", "b"]) == pytest.approx(0.6)
    assert selectivity.in_selectivity(c, 100.0, ["a", "a"]) == 0.4
    assert (
        selectivity.in_selectivity(col(mcv=[("a", 0.7), ("b", 0.6)]), 100.0, ["a", "b"])
        == 1.0
    )


NUM = col(
    hist=["0", "10", "20", "30", "40"]
)  # 4 equal-frequency bins, no common values


def test_range_selectivity_interpolates_inside_a_bin():
    # below 25: 2 whole bins + half of the third = 2.5 / 4
    assert selectivity.range_selectivity(NUM, high="25") == pytest.approx(0.625)
    assert selectivity.range_selectivity(NUM, low="25") == pytest.approx(0.375)
    assert selectivity.range_selectivity(NUM, low="5", high="25") == pytest.approx(0.5)


def test_range_outside_the_histogram_is_zero_or_everything():
    assert selectivity.range_selectivity(NUM, high="-5") == 0.0
    assert selectivity.range_selectivity(NUM, low="100") == 0.0
    assert selectivity.range_selectivity(NUM, low="-5", high="100") == pytest.approx(
        1.0
    )


def test_range_scales_by_the_non_null_share():
    c = col(null_frac=0.1, hist=["0", "10", "20", "30", "40"])
    assert selectivity.range_selectivity(c, high="25") == pytest.approx(0.9 * 0.625)
    assert selectivity.range_selectivity(c, low="25") == pytest.approx(
        0.9 - 0.9 * 0.625
    )


def test_range_counts_common_values_and_their_inclusive_edge():
    c = col(
        mcv=[("10", 0.3)], hist=["0", "10", "20", "30"]
    )  # histogram holds 0.7 of the rows
    below = 0.7 * (1 / 3)
    assert selectivity.range_selectivity(
        c, high="10", high_inclusive=False
    ) == pytest.approx(below)
    assert selectivity.range_selectivity(
        c, high="10", high_inclusive=True
    ) == pytest.approx(0.3 + below)
    assert selectivity.range_selectivity(
        c, low="10", low_inclusive=True
    ) == pytest.approx(1 - below)
    assert selectivity.range_selectivity(
        c, low="10", low_inclusive=False
    ) == pytest.approx(1 - 0.3 - below)


def test_range_on_dates_and_timestamps():
    c = col(hist=["2020-01-01", "2020-01-11"])
    assert selectivity.range_selectivity(c, high="2020-01-06") == pytest.approx(0.5)
    assert selectivity.range_selectivity(
        c, high="2020-01-06 00:00:00"
    ) == pytest.approx(0.5)
    assert selectivity.range_selectivity(
        c, low="2020-01-02", high="2020-01-04"
    ) == pytest.approx(0.2)


def test_range_on_text_or_without_a_usable_bound_is_not_estimated():
    assert (
        selectivity.range_selectivity(col(mcv=[("F", 0.5), ("O", 0.5)]), high="G")
        is None
    )
    assert selectivity.range_selectivity(NUM, high="not a number") is None
    assert (
        selectivity.range_selectivity(col(), high="5") is None
    )  # no statistics at all


def test_column_selectivity_equality_wins_over_a_range_and_combines_range_bounds():
    c = NUM
    both = [Predicate("x", "=", ("5",)), Predicate("x", ">", ("20",))]
    assert selectivity.column_selectivity(c, 100.0, both) == selectivity.eq_selectivity(
        c, 100.0, "5"
    )
    ranges = [
        Predicate("x", ">=", ("5",)),
        Predicate("x", ">", ("8",)),
        Predicate("x", "<", ("30",)),
        Predicate("x", "<=", ("25",)),
    ]
    # the strongest lower bound is > 8 and the strongest upper bound is <= 25
    assert selectivity.column_selectivity(c, 100.0, ranges) == pytest.approx(
        0.625 - 0.2
    )
    assert (
        selectivity.column_selectivity(c, 100.0, [Predicate("x", "<", ("abc",))])
        is None
    )
    assert selectivity.column_selectivity(c, 100.0, []) is None


# ---------- reading predicates out of plan conditions ----------


def parse(text, columns=("a", "b", "c"), names=("t",)):
    return predicates.parse_condition(text, set(columns), set(names))


def test_comparisons_with_casts_and_constants_on_either_side():
    assert parse(
        "((a > '549'::numeric) AND (b = 'MACHINERY'::bpchar) AND (c = 1))"
    ) == [
        Predicate("a", ">", ("549",)),
        Predicate("b", "=", ("MACHINERY",)),
        Predicate("c", "=", ("1",)),
    ]
    assert parse("(5 < a)") == [Predicate("a", ">", ("5",))]
    assert parse("(a < '1993-12-17 00:00:00'::timestamp without time zone)") == [
        Predicate("a", "<", ("1993-12-17 00:00:00",))
    ]
    assert parse("(a >= -5)") == [Predicate("a", ">=", ("-5",))]
    assert parse("(a >= 0.07)") == [Predicate("a", ">=", ("0.07",))]


def test_any_array_becomes_an_in_list_with_quoted_items():
    assert parse("(a = ANY ('{RAIL,\"REG AIR\"}'::bpchar[]))") == [
        Predicate("a", "in", ("RAIL", "REG AIR"))
    ]
    assert parse("(a IN (1, 2, 3))") == [Predicate("a", "in", ("1", "2", "3"))]


def test_between_gives_two_bounds():
    assert parse("(a BETWEEN 1 AND 9)") == [
        Predicate("a", ">=", ("1",)),
        Predicate("a", "<=", ("9",)),
    ]


def test_conditions_that_are_not_column_versus_constant_are_ignored():
    assert parse("(a = t.b)") == []  # column = column
    assert parse("(a < b)") == []
    assert parse("(a = other.b)") == []  # a join to another table
    assert parse("((a = 1) OR (b = 2))") == []
    assert parse("(NOT (a = 1))") == []
    assert parse("(a <> 1)") == []
    assert parse("(a ~~ 'x%'::text)") == []
    assert parse("(lower(a) = 'x')") == []
    assert parse("(unknown_column = 1)") == []  # not a column of this table
    assert parse("this is ((not sql") == []


def test_a_qualified_column_must_belong_to_this_scan():
    assert parse("(t.a = 1)") == [Predicate("a", "=", ("1",))]
    assert parse("(u.a = 1)") == []


def test_cast_around_the_column_is_looked_through():
    assert parse("((a)::text = 'x'::text)") == [Predicate("a", "=", ("x",))]


@pytest.mark.parametrize(
    ("text", "items"),
    [
        ("{1,2,3}", ["1", "2", "3"]),
        ('{RAIL,"REG AIR"}', ["RAIL", "REG AIR"]),
        ('{"a,b",c}', ["a,b", "c"]),
        ('{"say \\"hi\\""}', ['say "hi"']),
        ("{}", []),
        ("plain", ["plain"]),
    ],
)
def test_postgres_array_text(text, items):
    assert predicates.parse_pg_array(text) == items


def test_scan_predicates_read_filter_index_cond_and_recheck_without_repeats():
    plan = [
        {
            "Plan": {
                "Node Type": "Bitmap Heap Scan",
                "Relation Name": "t",
                "Alias": "x",
                "Recheck Cond": "(a = 1)",
                "Filter": "((a = 1) AND (b > 2))",
                "Plans": [{"Node Type": "Bitmap Index Scan", "Index Cond": "(c = 9)"}],
            }
        }
    ]
    found = predicates.scan_predicates(plan, "t", {"a", "b", "c"})
    assert found == [
        Predicate("a", "=", ("1",)),
        Predicate("b", ">", ("2",)),
    ]  # c is on another node
    assert predicates.scan_predicates(plan, "missing", {"a"}) == []


def test_only_the_first_scan_of_a_table_is_read():
    first = {"Node Type": "Seq Scan", "Relation Name": "t", "Filter": "(a = 1)"}
    second = {"Node Type": "Seq Scan", "Relation Name": "t", "Filter": "(a = 2)"}
    plan = [{"Plan": {"Node Type": "Nested Loop", "Plans": [first, second]}}]
    assert predicates.scan_predicates(plan, "t", {"a"}) == [Predicate("a", "=", ("1",))]


# ---------- the roles of the index columns (from the query, not the plan) ----------


def roles_row(columns, uses):
    case = CASES["q6_like_shipdate"]
    stats = TableStats.from_fixture(case["table_stats"])
    return pair_features(
        case["plan"],
        "lineitem",
        columns,
        [ColumnUse("lineitem", c, r) for c, r in uses],
        stats,
        None,
    )


def test_prefix_eq_len_counts_the_unbroken_run_of_equality_columns_from_the_front():
    uses = [("l_shipdate", "eq"), ("l_discount", "eq"), ("l_quantity", "range")]
    assert (
        roles_row(("l_shipdate", "l_discount", "l_quantity"), uses)["prefix_eq_len"]
        == 2.0
    )
    assert (
        roles_row(("l_shipdate", "l_quantity", "l_discount"), uses)["prefix_eq_len"]
        == 1.0
    )
    assert roles_row(("l_quantity", "l_shipdate"), uses)["prefix_eq_len"] == 0.0
    all_eq = [("l_shipdate", "eq"), ("l_discount", "eq"), ("l_quantity", "eq")]
    assert (
        roles_row(("l_shipdate", "l_discount", "l_quantity"), all_eq)["prefix_eq_len"]
        == 3.0
    )


def test_a_leading_column_with_several_roles_sets_every_matching_flag():
    got = roles_row(
        ("l_shipdate",),
        [("l_shipdate", "eq"), ("l_shipdate", "range"), ("l_shipdate", "join")],
    )
    assert (got["leading_is_eq"], got["leading_is_range"], got["leading_is_join"]) == (
        1.0,
        1.0,
        1.0,
    )
    none = roles_row(
        ("l_shipdate",), [("l_shipdate", "group"), ("l_shipdate", "order")]
    )
    assert (
        none["leading_is_eq"],
        none["leading_is_range"],
        none["leading_is_join"],
    ) == (0.0, 0.0, 0.0)


def test_uses_of_another_table_do_not_count():
    case = CASES["q6_like_shipdate"]
    stats = TableStats.from_fixture(case["table_stats"])
    got = pair_features(
        case["plan"],
        "lineitem",
        ("l_shipdate",),
        [ColumnUse("orders", "l_shipdate", "eq")],
        stats,
        None,
    )
    assert got["leading_is_eq"] == 0.0


def test_the_what_if_ratio_divides_by_the_plan_cost():
    got = features_of("customer_segment_three_columns", whatif=311.75)
    assert got["whatif_benefit"] == 311.75 and got[
        "whatif_benefit_ratio"
    ] == pytest.approx(0.5)
    assert features_of("customer_segment_three_columns", whatif=-62.35)[
        "whatif_benefit_ratio"
    ] == pytest.approx(-0.1)


# ---------- the CSV table and the documentation ----------


def test_csv_has_keys_then_features_in_fixed_order_with_empty_cells_for_nan(tmp_path):
    table = FeatureTable("w")
    for query_id, name in ((3, "q6_like_shipdate"), (1, "q12_like_shipmode_in_list")):
        table.rows.append(
            {"query_id": query_id, "candidate_id": 7, **features_of(name)}
        )
    path = write_csv(table, tmp_path / "out" / "w.csv")
    rows = list(csv.reader(path.open()))
    assert rows[0] == [*KEY_COLUMNS, *FEATURE_NAMES]
    assert rows[1][:2] == ["3", "7"] and rows[2][:2] == ["1", "7"]
    index = rows[0].index("col2_n_distinct")
    assert rows[1][index] == ""  # a one-column index has no second column
    assert float(rows[1][rows[0].index("table_rows")]) == 600572.0
    assert missing_counts(table)["col2_n_distinct"] == 2


def test_docs_features_md_lists_exactly_the_features_the_code_produces():
    text = (ROOT / "docs" / "features.md").read_text()
    documented = re.findall(r"^\|\s*`([a-z0-9_]+)`\s*\|", text, re.MULTILINE)
    assert sorted(documented) == sorted(FEATURE_NAMES)
    assert len(set(documented)) == len(documented)


def test_feature_names_are_unique_and_there_are_no_label_columns():
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
    assert not [
        n for n in FEATURE_NAMES if "speedup" in n or "median" in n or "measured" in n
    ]


# ---------- tests that need a PostgreSQL server ----------


@pytest.fixture
def loaded(conn, tmp_path):
    """The synthetic workload loaded at small scale, candidates generated, tables analyzed."""
    from querycompass.candidates import store as candidate_store
    from querycompass.workload import synthetic
    from querycompass.workload.store import record_workload

    synthetic.write_data_files(synthetic.Params(seed=42, scale=0.02), tmp_path)
    synthetic.load_into_postgres(conn, tmp_path / synthetic.data_dir_name(42))
    workload = synthetic.generate(42, n_queries=40, scale=0.02)
    record_workload(conn, workload)
    candidate_store.generate_for_workload(conn, workload.name)
    return workload


def test_load_stats_reads_sizes_and_column_statistics(conn, loaded):
    from querycompass.features.stats import load_stats

    stats = load_stats(conn, "synth")
    assert {"events", "users", "products"} <= set(stats)
    events = stats["events"]
    assert events.rows > 0 and events.pages > 0
    country = events.columns["country"]
    assert 0 < country.n_distinct and country.mcv and abs(country.correlation) <= 1.0
    assert all(isinstance(v, str) for v, _ in country.mcv)


def test_the_workload_table_has_one_row_per_applicable_pair_and_changes_nothing(
    conn, loaded
):
    from querycompass.baselines.common import load_workload
    from querycompass.features.build import build_feature_table

    info = load_workload(conn, loaded.name)
    before = conn.execute(
        "SELECT (SELECT count(*) FROM qc.plan_capture), (SELECT count(*) FROM qc.baseline_score)"
    ).fetchone()
    table = build_feature_table(conn, loaded.name)
    pairs = {(q.query_id, c.candidate_id) for q in info.queries for c in q.applicable}
    assert {(r["query_id"], r["candidate_id"]) for r in table.rows} == pairs
    assert len(table.rows) == len(pairs) > 0
    assert all(list(r)[2:] == list(FEATURE_NAMES) for r in table.rows)
    after = conn.execute(
        "SELECT (SELECT count(*) FROM qc.plan_capture), (SELECT count(*) FROM qc.baseline_score)"
    ).fetchone()
    assert after == before
    assert any("no what-if baseline" in w for w in table.warnings)
    assert all(math.isnan(r["whatif_benefit"]) for r in table.rows)


def test_plans_for_features_are_planned_with_parallel_query_off(conn, loaded):
    from collections import Counter

    from querycompass.baselines.common import load_workload
    from querycompass.collector import core as collector
    from querycompass.features.build import plan_queries

    info = load_workload(conn, loaded.name)
    queries = [(q.query_id, q.text) for q in info.queries]
    # make the planner eager to go parallel, even on these tiny tables
    for name, value in (
        ("min_parallel_table_scan_size", "0"),
        ("min_parallel_index_scan_size", "0"),
        ("parallel_setup_cost", "0"),
        ("parallel_tuple_cost", "0"),
        ("max_parallel_workers_per_gather", "2"),
        ("search_path", "synth, public"),
    ):
        conn.execute("SELECT set_config(%s, %s, true)", (name, value))
    unwrapped = [collector.explain_json(conn, text) for _, text in queries]
    assert any("Gather" in json.dumps(p) for p in unwrapped), (
        "precondition: parallel plans exist"
    )
    plans = plan_queries(conn, "synth", queries, Counter())
    assert len(plans) == len(queries)
    assert not any("Gather" in json.dumps(p) for p in plans.values())
    assert not any('"Parallel Aware": true' in json.dumps(p) for p in plans.values())


def test_what_if_scores_are_picked_up_once_the_baseline_has_run(conn, loaded, tmp_path):
    import psycopg

    from querycompass.baselines import run as baseline_run
    from querycompass.features.build import build_feature_table

    try:
        conn.execute("CREATE EXTENSION IF NOT EXISTS hypopg")
        conn.commit()
    except psycopg.Error as exc:
        conn.rollback()
        pytest.skip(f"hypopg is not available: {exc}")
    baseline_run.run_baselines(conn, loaded.name, ("whatif",), out_dir=tmp_path)
    table = build_feature_table(conn, loaded.name)
    assert not any("no what-if baseline" in w for w in table.warnings)
    filled = [r for r in table.rows if not math.isnan(r["whatif_benefit"])]
    assert len(filled) == len(table.rows) > 0
    stored = conn.execute(
        "SELECT query_id, candidate_id, score FROM qc.baseline_score WHERE query_id IS NOT NULL"
    ).fetchall()
    by_pair = {(q, c): s for q, c, s in stored}
    assert all(
        r["whatif_benefit"] == by_pair[(r["query_id"], r["candidate_id"])]
        for r in table.rows
    )
