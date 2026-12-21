"""HTML builders: formats, escaping, status marks, the plan tree and the gate scale."""

import math
import re

import pytest

from querycompass.ui import components as ui
from querycompass.ui import logic, testdata


def test_formats_handle_none_and_nan():
    for fmt in (ui.fmt_ms, ui.fmt_bytes, ui.fmt_speedup, ui.fmt_cost):
        assert fmt(None) == "n/a"
        assert fmt(math.nan) == "n/a"
    assert ui.fmt_ms(17.43) == "17.4 ms"
    assert ui.fmt_ms(8426.0) == "8,426 ms"
    assert ui.fmt_bytes(1_409_024) == "1.41 MB"
    assert ui.fmt_speedup(6.5149) == "6.51x"
    assert ui.fmt_cost(1520.44) == "1,520.4"
    assert ui.fmt_time(None) == "no data yet"


def test_kpi_strip_escapes_database_text():
    html = ui.kpi_strip_html([("<b>label</b>", "<script>alert(1)</script>", "a & b")])
    assert "<script>" not in html and "&lt;script&gt;" in html and "a &amp; b" in html
    assert html.count('class="qc-cell"') == 1


@pytest.mark.parametrize("chip", [logic.PASSED, logic.HELD_BACK, logic.REGRESSED])
def test_chip_carries_the_status_by_shape_and_label_without_svg(chip):
    html = ui.status_chip_html(chip)
    assert logic.STATUS_LABELS[chip] in html
    assert "<svg" not in html  # st.html strips svg, so marks are drawn with CSS
    shape = {
        logic.PASSED: "is-passed",
        logic.HELD_BACK: "is-held",
        logic.REGRESSED: "is-regressed",
    }[chip]
    assert f"qc-mark {shape}" in html


def test_plan_tree_marks_changed_nodes_scales_bars_and_escapes():
    nodes = logic.parse_plan(testdata.baseline_plan(analyze=True))
    html = ui.plan_tree_html(nodes, {1}, scale=3040.8, title="Before", subtitle="x")
    assert html.count("qc-node is-changed") == 1 and html.count('class="qc-node"') == 3
    assert "width:50.0%" in html  # the root costs 1520.4 of 3040.8
    assert "margin-left:48px" in html  # depth 2 on the 24px step
    evil = logic.PlanNode(0, "Seq Scan", "<img src=x>", None, 1, 1, None, ())
    assert "<img" not in ui.plan_tree_html([evil], set(), 1.0, "t", "s")
    assert "width:0.0%" in ui.plan_tree_html(
        [evil], set(), 0.0, "t", "s"
    )  # no division by zero


def rows():
    return [
        {"chip": logic.PASSED, "confidence": 0.97, "label": "a (x)", "predicted": 29.6},
        {"chip": logic.PASSED, "confidence": 0.91, "label": "b <y>", "predicted": 13.5},
        {"chip": logic.HELD_BACK, "confidence": 0.62, "label": "c", "predicted": 1.2},
        {"chip": logic.REGRESSED, "confidence": 0.88, "label": "d", "predicted": 2.4},
    ]


def test_gate_scale_draws_one_dot_per_row_and_the_threshold_line():
    html = ui.gate_scale_html(rows(), 0.80, consistent=True)
    assert html.count('class="qc-dot"') == 4
    assert "left:97.0%" in html and "left:62.0%" in html
    assert 'class="qc-threshold" style="left:80.0%"' in html
    assert "verifier default 0.80" in html and "Threshold unverified" not in html
    assert "<svg" not in html
    assert "b &lt;y&gt;" in html and "b <y>" not in html  # tooltips are escaped


def test_gate_scale_without_a_consistent_threshold_draws_no_line_and_says_so():
    html = ui.gate_scale_html(rows(), 0.80, consistent=False)
    assert "qc-threshold" not in html and "Threshold unverified" in html
    assert html.count('class="qc-dot"') == 4


def test_gate_scale_stacks_dots_with_equal_confidence():
    same = [
        {"chip": logic.PASSED, "confidence": 0.88, "label": str(i), "predicted": 1.0}
        for i in range(3)
    ]
    tops = re.findall(
        r"top:calc\(50% \+ (-?\d+)px\)", ui.gate_scale_html(same, 0.8, True)
    )
    assert len(set(tops)) == 3


def test_empty_state_names_the_step_and_escapes_the_title():
    html = ui.empty_state_html(
        "<b>No data</b>", "Run <code>uv run python scripts/verify.py</code>."
    )
    assert (
        "&lt;b&gt;No data" in html
        and "<code>uv run python scripts/verify.py</code>" in html
    )


def test_gate_shades_the_held_back_zone_and_counts_each_lane():
    html = ui.gate_scale_html(rows(), 0.80, consistent=True)
    assert 'class="qc-zone" style="width:80.0%"' in html
    assert 'Passed<b class="qc-fig">2</b>' in html
    assert 'Held back<b class="qc-fig">1</b>' in html
    assert 'Regressed<b class="qc-fig">1</b>' in html
    # no zone without a trustworthy threshold
    assert "qc-zone" not in ui.gate_scale_html(rows(), 0.80, consistent=False)


def test_page_intro_escapes_title_and_text():
    html = ui.page_intro_html("A <b>", "x & y")
    assert 'class="qc-title">A &lt;b&gt;' in html and "x &amp; y" in html


def test_kpi_values_use_the_interface_face_not_the_code_face():
    html = ui.kpi_strip_html([("Queries", "300", None)])
    assert 'class="qc-cell-value qc-fig"' in html
