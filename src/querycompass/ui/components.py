"""Reusable pieces of HTML for the dashboard: KPI strip, status chip, plan tree, gate scale.

Each builder returns an HTML string (so tests can read it) and each has a small show_* wrapper where
it is written to the page. Every value that comes from the database is escaped.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from html import escape

import streamlit as st

from querycompass.ui import data, logic, theme

# ---------- number and text formats ----------


def _missing(value: float | None) -> bool:
    """True for None and NaN (a SQL NULL read through pandas becomes NaN)."""
    return value is None or math.isnan(value)


def fmt_ms(value: float | None) -> str:
    """Latency in milliseconds with a precision that keeps columns readable."""
    if _missing(value):
        return "n/a"
    return f"{value:,.1f} ms" if value < 1000 else f"{value:,.0f} ms"


def fmt_bytes(value: float | None) -> str:
    """Size in MB (decimal, as pg_size_pretty rounds them for a dashboard)."""
    if _missing(value):
        return "n/a"
    return f"{value / 1e6:,.2f} MB"


def fmt_speedup(value: float | None) -> str:
    if _missing(value):
        return "n/a"
    return f"{value:,.2f}x"


def fmt_cost(value: float | None) -> str:
    if _missing(value):
        return "n/a"
    return f"{value:,.1f}"


def fmt_time(value: datetime | None) -> str:
    """UTC timestamp for the header and KPI strip."""
    if value is None:
        return "no data yet"
    return value.astimezone(UTC).strftime("%d %b %Y, %H:%M UTC")


def index_label(table: str, columns: Iterable[str]) -> str:
    return f"{table} ({', '.join(columns)})"


# ---------- building blocks ----------


def strip_html(cells: list[dict], compact: bool = False) -> str:
    """One ruled bar of cells. Each cell: label, value_html (already safe), sub (text), wide (bool)."""
    out = []
    for cell in cells:
        sub = cell.get("sub")
        sub_html = (
            f'<div class="qc-cell-sub qc-muted">{escape(sub)}</div>' if sub else ""
        )
        wide = " qc-cell-wide" if cell.get("wide") else ""
        out.append(
            f'<div class="qc-cell{wide}"><div class="qc-cell-label">{escape(cell["label"])}</div>'
            f'<div class="qc-cell-value {cell.get("value_class", "qc-fig")}">{cell["value_html"]}</div>'
            f"{sub_html}</div>"
        )
    return (
        f'<div class="qc-strip{" is-compact" if compact else ""}">{"".join(out)}</div>'
    )


def kpi_strip_html(items: list[tuple[str, str, str | None]]) -> str:
    """The KPI bar: (label, value, optional small line under the value)."""
    return strip_html(
        [
            {"label": label, "value_html": escape(value), "sub": sub}
            for label, value, sub in items
        ]
    )


def pair_html(before: str, after: str) -> str:
    """'before to after' with the before value muted, for the plan-diff strip."""
    return f'<span class="qc-muted">{escape(before)}</span> to {escape(after)}'


def status_mark(chip: str) -> str:
    """A small shape that carries the status (circle, hollow circle, diamond), not colour alone."""
    css = {logic.PASSED: "is-passed", logic.REGRESSED: "is-regressed"}.get(
        chip, "is-held"
    )
    return f'<span class="qc-mark {css}" aria-hidden="true"></span>'


def status_chip_html(chip: str) -> str:
    css = {logic.PASSED: "is-passed", logic.REGRESSED: "is-regressed"}.get(
        chip, "is-held"
    )
    return f'<span class="qc-chip {css}">{status_mark(chip)}{escape(logic.STATUS_LABELS[chip])}</span>'


def plan_tree_html(
    nodes: list[logic.PlanNode],
    changed: set[int],
    scale: float,
    title: str,
    subtitle: str,
) -> str:
    """A plan as indented node cards. Bars are scaled to `scale` (a cost shared by both plans)."""
    cards = []
    for i, node in enumerate(nodes):
        where = (
            f' <span class="qc-rel">on {escape(node.relation)}</span>'
            if node.relation
            else ""
        )
        using = (
            f' <span class="qc-rel">using {escape(node.index_name)}</span>'
            if node.index_name
            else ""
        )
        facts = [f"rows {node.rows:,.0f}", f"cost {fmt_cost(node.cost)}"]
        if node.actual_ms is not None:
            facts.append(f"actual {fmt_ms(node.actual_ms)}")
        meta = "".join(f"<span>{escape(f)}</span>" for f in facts)
        width = 0.0 if scale <= 0 else min(100.0, 100.0 * node.cost / scale)
        cls = "qc-node is-changed" if i in changed else "qc-node"
        cards.append(
            f'<div class="{cls}" style="margin-left:{node.depth * theme.SPACE[4]}px">'
            f'<div class="qc-node-title">{escape(node.node_type)}{where}{using}</div>'
            f'<div class="qc-node-meta">{meta}</div>'
            f'<div class="qc-rule" role="img" aria-label="cost {fmt_cost(node.cost)} of {fmt_cost(scale)}">'
            f'<i style="width:{width:.1f}%"></i></div></div>'
        )
    return (
        f'<div class="qc-plan-head">{escape(title)}</div>'
        f'<div class="qc-plan-sub">{escape(subtitle)}</div>'
        f'<div class="qc-plan">{"".join(cards)}</div>'
    )


def gate_scale_html(rows: list[Mapping], threshold: float, consistent: bool) -> str:
    """Each recommendation placed on a 0 to 1 confidence scale, one lane per status.

    The vertical line is the verifier's threshold. If the stored data contradicts it (see
    logic.threshold_is_consistent) the line is not drawn and the page says so.
    """
    lanes = [logic.PASSED, logic.HELD_BACK, logic.REGRESSED]
    labels, plot = [], []
    for lane in lanes:
        members = sorted(
            (r for r in rows if r["chip"] == lane), key=lambda r: float(r["confidence"])
        )
        slots = logic.stack_offsets([float(r["confidence"]) for r in members])
        step = theme.SPACE[3] - 2
        height = theme.SPACE[5] + step * max(slots, default=0)
        dots = []
        for row, slot in zip(members, slots, strict=True):
            x = 100 * min(1.0, max(0.0, float(row["confidence"])))
            dy = step * slot - step * max(slots, default=0) / 2
            tip = (
                f"{row['label']}: confidence {float(row['confidence']):.2f}, "
                f"predicted {fmt_speedup(row['predicted'])}"
            )
            dots.append(
                f'<span class="qc-dot" style="left:{x:.1f}%;top:calc(50% + {dy:.0f}px)" title="{escape(tip)}">'
                f"{status_mark(lane)}</span>"
            )
        labels.append(
            f'<div style="height:{height}px">{escape(logic.STATUS_LABELS[lane])}'
            f'<b class="qc-fig">{len(members)}</b></div>'
        )
        plot.append(
            f'<div class="qc-lane" style="height:{height}px">{"".join(dots)}</div>'
        )
    ticks = "".join(
        f'<span class="qc-fig" style="left:{t * 100:.0f}%">{t:.1f}</span>'
        for t in (0, 0.2, 0.4, 0.6, 0.8, 1.0)
    )
    labels.append(f'<div style="height:{theme.SPACE[4]}px"></div>')
    line, note, zone = "", "", ""
    if consistent:
        line = (
            f'<div class="qc-threshold" style="left:{threshold * 100:.1f}%">'
            f'<span class="qc-fig">Threshold, verifier default {threshold:.2f}</span></div>'
        )
        zone = (
            f'<div class="qc-zone" style="width:{threshold * 100:.1f}%" aria-hidden="true">'
            "<span>held back below the threshold</span></div>"
        )
    else:
        note = (
            '<div class="qc-muted">Threshold unverified: the stored confidences do not match a '
            "confidence-only gate at the verifier default, so no line is drawn.</div>"
        )
    legend = "".join(status_chip_html(c) for c in lanes)
    return (
        '<div class="qc-gate"><div class="qc-gate-grid" role="group" aria-label="Confidence of each recommendation by status">'
        f'<div class="qc-gate-labels">{"".join(labels)}</div>'
        f'<div class="qc-plot">{zone}{"".join(plot)}<div class="qc-axis">{ticks}</div>{line}</div></div>'
        f'<div class="qc-gate-legend">{legend}</div>{note}</div>'
    )


def facts_html(pairs: list[tuple[str, str]]) -> str:
    """A two-column list of label and value (values in the mono face)."""
    rows = "".join(
        f'<dt>{escape(k)}</dt><dd class="qc-fig">{escape(v)}</dd>' for k, v in pairs
    )
    return f'<dl class="qc-facts">{rows}</dl>'


def page_intro_html(title: str, lede: str) -> str:
    """Page title with one sentence that says what the page answers."""
    return (
        f'<div class="qc-intro"><div class="qc-title">{escape(title)}</div>'
        f'<div class="qc-lede">{escape(lede)}</div></div>'
    )


def empty_state_html(title: str, step: str) -> str:
    """A calm message that names the step that produces the missing data."""
    return (
        f'<div class="qc-empty"><div class="qc-empty-title">{escape(title)}</div>'
        f'<div class="qc-muted">{step}</div></div>'
    )


# ---------- wrappers that write to the page ----------


def show(html: str) -> None:
    st.html(html)


def show_intro(title: str, lede: str) -> None:
    show(page_intro_html(title, lede))


def show_empty(title: str, step: str) -> None:
    """`step` may contain <code> tags; it is written by this project, not by the database."""
    show(empty_state_html(title, step))


def selected_workload() -> tuple[int, str] | None:
    """The workload chosen in the header (first one if nothing is chosen yet), or None if none exist."""
    frame = data.workloads()
    if frame.empty:
        return None
    wanted = st.session_state.get("workload_name")
    match = frame[frame["name"] == wanted]
    row = match.iloc[0] if not match.empty else frame.iloc[0]
    return int(row["workload_id"]), str(row["name"])


def header(pages: list, current=None) -> None:
    """Slim header: product name, page tabs, workload selector, data freshness.

    The current page is drawn as a label with an accent underline, not as a link to itself.
    """
    frame = data.workloads()
    brand, nav, picker, fresh = st.columns([4, 5, 4, 3], vertical_alignment="center")
    brand.html(
        '<div class="qc-brand"><span class="qc-logo" aria-hidden="true"></span>QueryCompass'
        '<span class="qc-tag">Index advisor</span></div>'
    )
    with nav:
        links = st.columns([len(page.title) + 4 for page in pages], gap="small")
        for column, page in zip(links, pages, strict=True):
            if current is not None and page.url_path == current.url_path:
                column.html(
                    f'<span class="qc-nav-current" aria-current="page">{escape(page.title)}</span>'
                )
            else:
                column.page_link(page)
    if frame.empty:
        picker.html('<span class="qc-meta">No workload stored yet</span>')
        fresh.html("")
    else:
        names = list(frame["name"])
        if st.session_state.get("workload_name") not in names:
            st.session_state["workload_name"] = names[0]
        if len(names) <= 2:  # two names fit side by side; more would be clipped
            picker.segmented_control(
                "Workload",
                names,
                key="workload_name",
                required=True,
                format_func=logic.workload_label,
                label_visibility="collapsed",
            )
        else:
            picker.selectbox(
                "Workload",
                names,
                key="workload_name",
                format_func=logic.workload_label,
                label_visibility="collapsed",
            )
        chosen = selected_workload()
        stamp = fmt_time(data.freshness(chosen[0])) if chosen else "no data yet"
        fresh.html(
            f'<div class="qc-meta qc-right">Data from <b class="qc-fig">{escape(stamp)}</b></div>'
        )
    st.html('<div class="qc-line"></div>')
