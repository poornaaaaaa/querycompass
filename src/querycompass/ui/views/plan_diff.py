"""Plan diff page: one recommended index, the same query planned without and with it."""

from __future__ import annotations

from html import escape

import streamlit as st

from querycompass.ui import components as ui
from querycompass.ui import data, logic


def _strip(
    statement: str,
    size: float | None,
    plans: dict | None,
    without_ms: float,
    with_ms: float,
    speedup: float,
) -> str:
    before_cost = after_cost = None
    if plans:
        before_cost, after_cost = (
            logic.root_cost(plans["before"]),
            logic.root_cost(plans["after"]),
        )
    verdict = f"{speedup:,.2f}x {'faster' if speedup >= 1 else 'slower'}"
    return ui.strip_html(
        [
            {
                "label": "Statement",
                "value_html": escape(statement),
                "value_class": "qc-stmt",
                "wide": True,
                "sub": "shown for review; QueryCompass never runs it outside a clone",
            },
            {"label": "Index size", "value_html": escape(ui.fmt_bytes(size))},
            {
                "label": "Estimated cost",
                "value_html": ui.pair_html(
                    ui.fmt_cost(before_cost), ui.fmt_cost(after_cost)
                ),
                "sub": "planner units, without to with",
            },
            {
                "label": "Measured latency",
                "value_html": ui.pair_html(ui.fmt_ms(without_ms), ui.fmt_ms(with_ms)),
                "sub": f"median of repeats, {verdict}",
            },
        ],
        compact=True,
    )


def render() -> None:
    chosen = ui.selected_workload()
    if chosen is None:
        ui.show_empty(
            "No workload stored yet",
            "Create one with <code>uv run python -m querycompass.workload tpch</code>.",
        )
        return
    workload_id, name = chosen
    ui.show_intro(
        "Plan diff",
        "One recommended index and one query it affects, planned without and with the index.",
    )
    indexes = data.recommended_indexes(workload_id)
    if indexes.empty:
        ui.show_empty(
            f"No recommended indexes for {name} yet",
            "Recommendations are stored by the verifier: <code>uv run python scripts/verify.py</code>.",
        )
        return
    by_id = {int(r["candidate_id"]): r for r in indexes.to_dict("records")}

    def index_text(candidate_id: int) -> str:
        r = by_id[candidate_id]
        return f"{ui.index_label(r['table_name'], r['columns'])}, {ui.fmt_bytes(r['size_bytes'])}"

    pick_index, pick_query = st.columns(2, gap="large")
    candidate_id = pick_index.selectbox(
        "Recommended index", list(by_id), format_func=index_text
    )
    queries = data.candidate_queries(candidate_id)
    if queries.empty:
        ui.show_empty(
            "No measured queries for this index",
            "Measurements come from <code>uv run python -m querycompass.labels</code>.",
        )
        return
    q_by_id = {int(r["query_id"]): r for r in queries.to_dict("records")}

    def query_text(query_id: int) -> str:
        r = q_by_id[query_id]
        return f"Query {query_id} ({r['template_name'] or 'no template'}), measured {r['speedup']:,.2f}x"

    query_id = pick_query.selectbox("Query", list(q_by_id), format_func=query_text)
    row, index = q_by_id[query_id], by_id[candidate_id]
    plans = data.plan_pair(query_id, candidate_id)
    ui.show(
        _strip(
            logic.create_index_sql(index["table_name"], index["columns"]),
            index["size_bytes"],
            plans,
            row["median_ms_without"],
            row["median_ms_with"],
            row["speedup"],
        )
    )
    if plans is None:
        ui.show_empty(
            "No plans stored for this query and index",
            "Plans are captured by <code>uv run python -m querycompass.labels</code> and the baselines step.",
        )
        return
    changed_before, changed_after = logic.mark_changes(plans["before"], plans["after"])
    scale = max(logic.root_cost(plans["before"]), logic.root_cost(plans["after"]))
    how = "with ANALYZE" if plans["analyze"] else "estimates only"
    after_text = (
        "index built for real"
        if plans["after_kind"] == "built"
        else "index simulated by HypoPG"
    )
    left, right = st.columns(2, gap="large")
    left.html(
        ui.plan_tree_html(
            plans["before"],
            changed_before,
            scale,
            "Before",
            f"Baseline plan, {how}. Bars share one cost scale.",
        )
    )
    right.html(
        ui.plan_tree_html(
            plans["after"],
            changed_after,
            scale,
            "After",
            f"Plan with the {after_text}, {how}. Highlighted nodes changed.",
        )
    )


render()
