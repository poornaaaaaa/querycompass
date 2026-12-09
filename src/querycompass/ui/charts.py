"""Altair chart for the Predicted vs verified page."""

from __future__ import annotations

from collections.abc import Mapping

import altair as alt
import pandas as pd

from querycompass.ui import logic, theme

TICKS = (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)
CHART_HEIGHT = 440
DRAWN = (
    logic.PASSED,
    logic.REGRESSED,
)  # held-back indexes were never built, so they have no point


def predicted_vs_verified(
    measured: pd.DataFrame, worst: Mapping | None
) -> alt.LayerChart:
    """Verified against predicted speedup on log axes, a y = x line and the worst miss labelled.

    `measured` needs the columns predicted, verified, confidence, label and status_label (the
    display name of each status, as in logic.STATUS_LABELS).
    """
    values = pd.concat([measured["predicted"], measured["verified"]])
    low, high = min(values.min(), 1.0) / 1.5, values.max() * 1.5
    scale = alt.Scale(type="log", domain=[low, high], base=10, nice=False)
    names = [logic.STATUS_LABELS[c] for c in DRAWN]
    ticks = [t for t in TICKS if low <= t <= high]
    points = (
        alt.Chart(measured)
        .mark_point(filled=True, size=110, opacity=1)
        .encode(
            x=alt.X(
                "predicted:Q",
                scale=scale,
                axis=alt.Axis(values=ticks),
                title="Predicted speedup (log scale)",
            ),
            y=alt.Y(
                "verified:Q",
                scale=scale,
                axis=alt.Axis(values=ticks),
                title="Verified speedup (log scale)",
            ),
            color=alt.Color(
                "status_label:N",
                scale=alt.Scale(domain=names, range=[theme.ACCENT, theme.WARNING]),
                legend=alt.Legend(title=None, orient="top", direction="horizontal"),
            ),
            shape=alt.Shape(
                "status_label:N",
                scale=alt.Scale(domain=names, range=["circle", "diamond"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Index"),
                alt.Tooltip("predicted:Q", format=".2f"),
                alt.Tooltip("verified:Q", format=".2f"),
                alt.Tooltip("confidence:Q", format=".2f"),
            ],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"v": [low, high]}))
        .mark_line(color=theme.INK_2, strokeDash=[5, 4], strokeWidth=1.2)
        .encode(
            x=alt.X("v:Q", scale=scale, axis=alt.Axis(values=ticks)),
            y=alt.Y("v:Q", scale=scale, axis=alt.Axis(values=ticks)),
        )
    )
    layers = [diagonal, points]
    if worst is not None:
        note = pd.DataFrame(
            [
                {
                    "predicted": worst["predicted"],
                    "verified": worst["verified"],
                    "text": "Worst miss",
                }
            ]
        )
        layers.append(
            alt.Chart(note)
            .mark_text(
                align="center",
                dy=-16,
                color=theme.INK,
                font=theme.FONT_SANS,
                fontSize=theme.TEXT["table"],
                fontWeight=500,
            )
            .encode(
                x=alt.X("predicted:Q", scale=scale),
                y=alt.Y("verified:Q", scale=scale),
                text="text:N",
            )
        )
    return (
        alt.layer(*layers)
        .properties(height=CHART_HEIGHT)
        .configure(**theme.chart_config())
    )
