"""Workload page: what the database was asked, heaviest query first, with a detail panel."""

from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from querycompass.ui import components as ui
from querycompass.ui import data, logic


def _kpis(workload_id: int, frame: pd.DataFrame) -> None:
    slowest = (
        frame.loc[frame["mean_ms"].idxmax()] if frame["mean_ms"].notna().any() else None
    )
    ui.show(
        ui.kpi_strip_html(
            [
                (
                    "Queries",
                    f"{data.query_count(workload_id):,}",
                    f"{len(frame):,} with a snapshot",
                ),
                (
                    "Total workload time",
                    ui.fmt_ms(frame["total_exec_time_ms"].sum()),
                    "sum of the latest snapshots",
                ),
                (
                    "Slowest query",
                    ui.fmt_ms(None if slowest is None else slowest["mean_ms"]),
                    None
                    if slowest is None
                    else f"mean, fingerprint {slowest['fingerprint']}",
                ),
                (
                    "Snapshot taken",
                    ui.fmt_time(frame["captured_at"].max()),
                    "newest counters read",
                ),
            ]
        )
    )


def _detail(row: pd.Series) -> None:
    left, right = st.columns([3, 2], gap="large")
    left.html(
        f'<div class="qc-card"><div class="qc-panel-title">Query {escape(str(row["fingerprint"]))}</div>'
        f'<pre class="qc-code">{escape(logic.format_sql(str(row["query_text"])))}</pre></div>'
    )
    plan = data.baseline_plan(int(row["query_id"]))
    facts = [
        ("Template", str(row["template_name"] or "none")),
        ("Calls", f"{int(row['calls']):,}"),
        ("Mean latency", ui.fmt_ms(row["mean_ms"])),
        ("Share of total time", f"{row['share'] * 100:.1f}%"),
    ]
    summary = ""
    if plan is None:
        summary = (
            '<div class="qc-muted">No baseline plan is stored for this query. The collector stores one '
            "(<code>uv run python -m querycompass.collector</code>); if it has run, EXPLAIN failed for "
            "this statement and the collector printed the reason.</div>"
        )
    else:
        nodes = logic.parse_plan(plan["plan_json"])
        s = logic.summarise_plan(nodes)
        scans = (
            ", ".join(f"{name} x{count}" for name, count in s["scans"].items())
            or "none"
        )
        facts += [
            ("Plan root", s["root"]),
            ("Estimated cost", ui.fmt_cost(s["cost"])),
            ("Estimated rows", f"{s['rows']:,.0f}"),
            ("Plan nodes", str(s["nodes"])),
            ("Tables", ", ".join(s["tables"]) or "none"),
            ("Scans", scans),
        ]
        if s["actual_ms"] is not None:
            facts.append(("Actual time", ui.fmt_ms(s["actual_ms"])))
    right.html(
        '<div class="qc-card"><div class="qc-panel-title">Latest plan summary</div>'
        + ui.facts_html(facts)
        + summary
        + "</div>"
    )


@st.fragment
def _table_and_detail(workload_id: int, frame: pd.DataFrame) -> None:
    shown = pd.DataFrame(
        {
            "Template": frame["template_name"].fillna("none"),
            "SQL": frame["sql_short"],
            "Calls": frame["calls"],
            "Mean ms": frame["mean_ms"],
            "Total ms": frame["total_exec_time_ms"],
            "Share of total time": frame["share"] * 100,
            "Fingerprint": frame["fingerprint"],
        }
    )
    cc = st.column_config
    event = st.dataframe(
        shown,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        selection_default={"selection": {"rows": [0]}},
        key=f"workload_table_{workload_id}",
        column_config={
            "Template": cc.TextColumn(width="medium"),
            "SQL": cc.TextColumn(width="large"),
            "Calls": cc.NumberColumn(format="%d", width="small"),
            "Mean ms": cc.NumberColumn(format="%.1f", width="small"),
            "Total ms": cc.NumberColumn(format="%.0f", width="small"),
            "Share of total time": cc.ProgressColumn(
                format="%.1f%%",
                min_value=0.0,
                max_value=float(shown["Share of total time"].max()),
                width="medium",
            ),
            "Fingerprint": cc.TextColumn(width="small"),
        },
    )
    rows = event.selection.rows
    if rows:
        _detail(frame.iloc[rows[0]])
    else:
        ui.show_empty(
            "No query selected",
            "Select a row in the table to see its SQL and plan summary.",
        )


def render() -> None:
    chosen = ui.selected_workload()
    if chosen is None:
        ui.show_empty(
            "No workload stored yet",
            "Workloads are created by <code>uv run python -m querycompass.workload tpch</code>.",
        )
        return
    workload_id, name = chosen
    ui.show_intro(
        "Workload",
        "What the database was asked, from pg_stat_statements snapshots: heaviest query first. "
        "Select a row to read its SQL and plan.",
    )
    frame = data.workload_queries(workload_id)
    if frame.empty:
        workloads = data.workloads()
        others = [
            str(n)
            for n in workloads.loc[workloads["snapshots"] > 0, "name"]
            if n != name
        ]
        hint = (
            f" Snapshots are stored for {', '.join(ui.escape(n) for n in others)}: choose it in the header."
            if others
            else ""
        )
        ui.show_empty(
            f"No snapshots for {name} yet",
            "Latency and call counts come from pg_stat_statements snapshots. Run the workload on "
            "PostgreSQL, then <code>uv run python -m querycompass.collector</code>."
            + hint,
        )
        return
    _kpis(workload_id, frame)
    st.markdown("## Queries by total time")
    _table_and_detail(workload_id, frame)


render()
