"""Dashboard logic that needs no database: plan trees, changed nodes, statuses, the threshold check."""

import math

import pytest

from querycompass.ui import logic, testdata


def test_parse_plan_flattens_in_display_order_with_depths():
    nodes = logic.parse_plan(testdata.baseline_plan(analyze=True))
    assert [(n.depth, n.node_type, n.relation) for n in nodes] == [
        (0, "Hash Join", None),
        (1, "Seq Scan", "orders"),
        (1, "Hash", None),
        (2, "Seq Scan", "customer"),
    ]
    assert nodes[0].cost == 1520.4
    assert nodes[0].relations == ("customer", "orders")
    assert nodes[1].actual_ms == 41.0
    assert logic.root_cost(nodes) == 1520.4


def test_parse_plan_multiplies_actual_time_by_loops():
    plan = [
        {
            "Plan": {
                "Node Type": "Seq Scan",
                "Relation Name": "t",
                "Total Cost": 1,
                "Plan Rows": 1,
                "Actual Total Time": 2.0,
                "Actual Loops": 3,
            }
        }
    ]
    assert logic.parse_plan(plan)[0].actual_ms == 6.0


@pytest.mark.parametrize("bad", [None, [], {}, [{"x": 1}], "text"])
def test_parse_plan_rejects_other_shapes(bad):
    with pytest.raises(ValueError):
        logic.parse_plan(bad)


def test_only_the_replaced_scan_is_marked_changed():
    before = logic.parse_plan(testdata.baseline_plan(analyze=True))
    after = logic.parse_plan(testdata.indexed_plan(analyze=True, index="qc_label_1"))
    changed_before, changed_after = logic.mark_changes(before, after)
    assert [before[i].node_type for i in changed_before] == ["Seq Scan"]
    assert before[next(iter(changed_before))].relation == "orders"
    assert [after[i].node_type for i in changed_after] == ["Index Scan"]
    # The join, the hash and the customer scan did not change and stay neutral.
    assert len(changed_before) == len(changed_after) == 1


def test_identical_plans_have_no_changes():
    nodes = logic.parse_plan(testdata.baseline_plan(analyze=False))
    assert logic.mark_changes(nodes, nodes) == (set(), set())


def test_matching_is_one_to_one():
    scan = {
        "Node Type": "Seq Scan",
        "Relation Name": "t",
        "Total Cost": 1,
        "Plan Rows": 1,
    }
    two = [
        {
            "Plan": {
                "Node Type": "Append",
                "Total Cost": 2,
                "Plan Rows": 2,
                "Plans": [scan, scan],
            }
        }
    ]
    one = [
        {
            "Plan": {
                "Node Type": "Append",
                "Total Cost": 2,
                "Plan Rows": 2,
                "Plans": [scan],
            }
        }
    ]
    changed_before, changed_after = logic.mark_changes(
        logic.parse_plan(two), logic.parse_plan(one)
    )
    assert len(changed_before) == 1
    assert changed_after == set()


def test_summarise_plan():
    summary = logic.summarise_plan(
        logic.parse_plan(testdata.baseline_plan(analyze=True))
    )
    assert summary["root"] == "Hash Join"
    assert summary["nodes"] == 4
    assert summary["tables"] == ("customer", "orders")
    assert summary["scans"] == {"Seq Scan": 2}
    assert summary["actual_ms"] == 58.5


@pytest.mark.parametrize(
    ("status", "speedup", "expected"),
    [
        ("verified", 6.5, logic.PASSED),
        ("rejected", None, logic.HELD_BACK),
        ("rejected", 0.8, logic.REGRESSED),
    ],
)
def test_derive_status(status, speedup, expected):
    assert logic.derive_status(status, speedup) == expected


def test_derive_status_rejects_a_proposed_row():
    with pytest.raises(ValueError):
        logic.derive_status("proposed", None)


def _row(chip, confidence):
    return {"chip": chip, "confidence": confidence}


def test_threshold_consistent_when_gate_explains_the_rows():
    rows = [
        _row(logic.PASSED, 0.9),
        _row(logic.REGRESSED, 0.8),
        _row(logic.HELD_BACK, 0.79),
    ]
    assert logic.threshold_is_consistent(rows, 0.80)


@pytest.mark.parametrize(
    "rows",
    [
        [_row(logic.HELD_BACK, 0.9)],  # held back although above the threshold
        [_row(logic.PASSED, 0.5)],  # reached the clone although below the threshold
        [_row(logic.REGRESSED, 0.79)],
        [_row(logic.PASSED, None)],  # no confidence stored
        [_row(logic.PASSED, math.nan)],
    ],
)
def test_threshold_inconsistent_cases(rows):
    assert not logic.threshold_is_consistent(rows, 0.80)


def test_worst_miss_uses_the_ratio_in_either_direction():
    rows = [
        {"predicted": 10.0, "verified": 9.0},
        {"predicted": 2.0, "verified": 20.0},  # ten times better than predicted
        {"predicted": 30.0, "verified": 6.0},  # five times worse
        {"predicted": 5.0, "verified": None},
    ]
    assert logic.worst_miss(rows) is rows[1]
    assert logic.worst_miss([{"predicted": 5.0, "verified": None}]) is None
    assert logic.worst_miss([]) is None


def test_stack_offsets_separate_close_points():
    assert logic.stack_offsets([0.1, 0.9]) == [0, 0]
    assert logic.stack_offsets([0.5, 0.5, 0.51, 0.9]) == [0, 1, 2, 0]


def test_create_index_sql_is_text_only():
    assert (
        logic.create_index_sql("orders", ["a", "b"]) == "CREATE INDEX ON orders (a, b);"
    )


def test_format_sql_pretty_prints_and_falls_back():
    assert logic.format_sql("select a from t where x = 1").startswith("SELECT")
    assert logic.format_sql("  not sql at all (((  ") == "not sql at all ((("


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("tpch_templates_seed42", "TPC-H, seed 42"),
        ("synthetic_skew_seed7", "Synthetic, seed 7"),
        ("tpch", "tpch"),  # any other name is shown as stored
        ("fixture_tpch", "fixture_tpch"),
        ("tpch_templates_seed42_extra", "tpch_templates_seed42_extra"),
    ],
)
def test_workload_label_is_readable_for_generated_workloads_only(name, label):
    assert logic.workload_label(name) == label
