"""Predicted vs verified page: what the model promised, what the clone measured, and the gate."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from querycompass.ui import charts, data, logic
from querycompass.ui import components as ui
from querycompass.verifier.verify import CONFIDENCE_THRESHOLD, TOLERANCE

GLYPH = {
    logic.PASSED: "● Passed",
    logic.HELD_BACK: "○ Held back",
    logic.REGRESSED: "◆ Regressed",
}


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
        "Predicted vs verified",
        "What the model predicted for each recommended index, and what the clone measured. "
        "Only indexes that pass the confidence gate and the clone are shown to the user.",
    )
    frame = data.recommendations(workload_id)
    if frame.empty:
        ui.show_empty(
            f"No verifier decisions for {name} yet",
            "Run the verifier on a model trained on the other workload: <code>uv run python scripts/verify.py</code>.",
        )
        return
    frame = frame.assign(
        label=[
            ui.index_label(t, c)
            for t, c in zip(frame["table_name"], frame["columns"], strict=True)
        ],
        chip_label=frame["chip"].map(GLYPH),
        status_label=frame["chip"].map(logic.STATUS_LABELS),
    )
    rows = frame.to_dict("records")
    counts = frame["chip"].value_counts()
    consistent = logic.threshold_is_consistent(rows, CONFIDENCE_THRESHOLD)
    ui.show(
        ui.kpi_strip_html(
            [
                (
                    "Recommendations",
                    f"{len(frame):,}",
                    "one per index and storage budget",
                ),
                ("Passed", f"{counts.get(logic.PASSED, 0):,}", "shown to the user"),
                (
                    "Held back",
                    f"{counts.get(logic.HELD_BACK, 0):,}",
                    "confidence below the threshold",
                ),
                (
                    "Regressed",
                    f"{counts.get(logic.REGRESSED, 0):,}",
                    f"a query got over {TOLERANCE:.0%} slower on the clone",
                ),
            ]
        )
    )
    st.markdown("## Confidence gate")
    ui.show(ui.gate_scale_html(rows, CONFIDENCE_THRESHOLD, consistent))

    st.markdown("## Decisions")
    table = pd.DataFrame(
        {
            "Index": frame["label"],
            "Budget": frame["storage_budget_bytes"] / 1e6,
            "Status": frame["chip_label"],
            "Confidence": frame["confidence"],
            "Predicted": frame["predicted"],
            "Verified": frame["verified"],
        }
    )
    cc = st.column_config
    st.dataframe(
        table,
        hide_index=True,
        placeholder="not built",
        column_config={
            "Index": cc.TextColumn(width="large"),
            "Budget": cc.NumberColumn(format="%.2f MB", width="small"),
            "Status": cc.TextColumn(
                width="small",
                help=(
                    "Passed: shown. Held back: confidence below the verifier default, never built. "
                    f"Regressed: built on the clone and a query got over {TOLERANCE:.0%} slower, "
                    "even if the index helps overall."
                ),
            ),
            "Confidence": cc.ProgressColumn(
                format="%.2f", min_value=0.0, max_value=1.0, width="small"
            ),
            "Predicted": cc.NumberColumn(format="%.2fx", width="small"),
            "Verified": cc.NumberColumn(
                format="%.2fx",
                width="small",
                help="Empty when the index was never built on the clone.",
            ),
        },
    )

    st.markdown("## Predicted against verified")
    measured = frame[frame["verified"].notna()]
    if measured.empty:
        ui.show_empty(
            "Nothing was measured yet",
            "Held-back indexes are never built, so they have no verified speedup.",
        )
        return
    worst = logic.worst_miss(measured.to_dict("records"))
    chart_column, note_column = st.columns([3, 2], gap="large")
    chart_column.altair_chart(
        charts.predicted_vs_verified(measured, worst), width="stretch", theme=None
    )
    if worst is not None:
        gap = max(
            worst["predicted"] / worst["verified"],
            worst["verified"] / worst["predicted"],
        )
        direction = (
            "overestimated"
            if worst["predicted"] > worst["verified"]
            else "underestimated"
        )
        note_column.html(
            '<div class="qc-card"><div class="qc-panel-title">Worst miss</div>'
            + ui.facts_html(
                [
                    ("Index", str(worst["label"])),
                    ("Confidence", f"{worst['confidence']:.2f}"),
                    ("Predicted", ui.fmt_speedup(worst["predicted"])),
                    ("Verified", ui.fmt_speedup(worst["verified"])),
                    ("Off by", f"{gap:.1f}x ({direction})"),
                ]
            )
            + '<div class="qc-muted" style="margin-top:16px">Points on the dashed line were predicted exactly. '
            "Held-back indexes were never built, so they are not plotted.</div></div>"
        )


render()
