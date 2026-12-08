"""Four figures from results.csv and pair_scores.csv (matplotlib, light surface, static png).

Colour follows the method, in a fixed order, in every figure (validated with the dataviz skill's
validate_palette.js: all hard gates pass; three colours are under 3:1 contrast on white, so every bar
carries its value as a label and results.csv is the table view). Text uses the text colours, never the
series colour. Gridlines are hairlines; bars are thin with a gap between neighbours.

  fig1_rank_quality.png      Spearman and precision@3 on each held-out workload
  fig2_end_to_end.png        workload latency speedup with the built set, by budget
  fig3_regressions_writes.png  regression rates and write overhead, by budget
  fig4_predicted_vs_measured.png  the learned model's predicted vs measured speedup, per pair
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

SURFACE, INK, INK2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
METHODS = [
    ("hypopg_whatif", "What-if (HypoPG)", "#257de0"),
    ("column_frequency", "Column frequency", "#f47230"),
    ("lightgbm_ensemble", "Learned (LightGBM ensemble)", "#00b894"),
    (
        "lightgbm_ensemble_no_whatif_features",
        "Learned, no what-if features (ablation)",
        "#f2a600",
    ),
    ("lightgbm_ensemble_verified", "Learned + verifier", "#ee7fac"),
]
DPI = 150
SCORING = METHODS[:4]  # the verifier gates a set; it does not change any score


def read_rows(path: Path) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def num(value: str | None) -> float:
    return float(value) if value not in (None, "") else math.nan


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def legend(fig, handles=None, methods=None) -> None:
    handles = handles or [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="",
            markersize=8,
            markerfacecolor=c,
            markeredgecolor=c,
            label=n,
        )
        for _, n, c in (methods or METHODS)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        frameon=False,
        fontsize=8,
        labelcolor=INK,
        bbox_to_anchor=(0.5, 1.0),
    )


def grouped_bars(
    ax,
    group_labels: list[str],
    values: dict[str, list[float]],
    fmt="{:.2f}",
    methods=None,
) -> None:
    """One cluster per group, one thin bar per method (fixed colours), value at each tip."""
    methods = methods or METHODS
    n = len(methods)
    width = 0.16
    for k, (key, _, color) in enumerate(methods):
        xs = [g + (k - (n - 1) / 2) * (width + 0.02) for g in range(len(group_labels))]
        for x, v in zip(xs, values[key], strict=True):
            if math.isnan(v):
                continue
            ax.bar(
                x,
                v,
                width=width,
                color=color,
                edgecolor=SURFACE,
                linewidth=1.0,
                zorder=3,
            )
            ax.annotate(
                fmt.format(v),
                (x, v),
                ha="center",
                va="bottom" if v >= 0 else "top",
                xytext=(0, 2 if v >= 0 else -2),
                textcoords="offset points",
                fontsize=6.5,
                color=INK,
                zorder=4,
            )
    ax.set_xticks(range(len(group_labels)), group_labels)
    ax.axhline(0, color=GRID, linewidth=1.0, zorder=2)
    style(ax)


def panels(rows: list[dict]) -> list[tuple[str, str]]:
    """[(direction, test_workload)] in file order."""
    seen: list[tuple[str, str]] = []
    for r in rows:
        key = (r["direction"], r["test_workload"])
        if key not in seen:
            seen.append(key)
    return seen


def pick(rows, direction, method, budget=None) -> dict | None:
    for r in rows:
        if (
            r["direction"] == direction
            and r["method"] == method
            and (budget is None or num(r["budget_pct"]) == budget)
        ):
            return r
    return None


def fig_rank_quality(rows: list[dict], out: Path) -> Path:
    ps = panels(rows)
    fig, axes = plt.subplots(
        2, len(ps), figsize=(5.2 * len(ps), 6.2), squeeze=False, facecolor=SURFACE
    )
    for col, (direction, test) in enumerate(ps):
        for row, (metric, title) in enumerate(
            (
                ("spearman", "Spearman (per query, averaged)"),
                ("precision_at_3", "Precision@3"),
            )
        ):
            ax = axes[row][col]
            values = {}
            first = min(
                num(r["budget_pct"])
                for r in rows
                if r["direction"] == direction and r["method"] != "no_index_control"
            )
            for key, _, _ in SCORING:
                r = pick(rows, direction, key, first)
                values[key] = [num(r[metric]) if r else math.nan]
            grouped_bars(ax, [""], values, "{:.3f}", SCORING)
            if metric == "precision_at_3":
                chance = num(
                    pick(rows, direction, METHODS[0][0], first)["chance_precision_at_3"]
                )
                ax.axhline(
                    chance, color=INK2, linewidth=1.0, linestyle=(0, (1, 2)), zorder=2
                )
                ax.annotate(
                    f"chance {chance:.2f}",
                    (0.5, chance),
                    xycoords=("axes fraction", "data"),
                    xytext=(0, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color=INK2,
                    ha="right",
                )
            ax.set_ylim(min(0, ax.get_ylim()[0]), 1.0)
            ax.set_title(
                f"{title}\nheld-out: {test}", fontsize=9, color=INK, loc="left"
            )
    fig.suptitle(
        "Ranking quality on the held-out workload",
        fontsize=11,
        color=INK,
        y=0.995,
        x=0.01,
        ha="left",
    )
    legend(fig, methods=SCORING)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / "fig1_rank_quality.png"
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return path


def budget_figure(
    rows,
    out: Path,
    name: str,
    title: str,
    metrics: list[tuple[str, str, str]],
    control=False,
) -> Path:
    """Rows of panels = metrics, columns = held-out workloads; clusters = budgets."""
    ps = panels(rows)
    budgets = sorted(
        {num(r["budget_pct"]) for r in rows if r["method"] != "no_index_control"}
    )
    fig, axes = plt.subplots(
        len(metrics),
        len(ps),
        figsize=(5.2 * len(ps), 3.0 * len(metrics) + 0.8),
        squeeze=False,
        facecolor=SURFACE,
    )
    for col, (direction, test) in enumerate(ps):
        for row, (metric, label, fmt) in enumerate(metrics):
            ax = axes[row][col]
            values = {
                key: [
                    num(r[metric]) if (r := pick(rows, direction, key, b)) else math.nan
                    for b in budgets
                ]
                for key, _, _ in METHODS
            }
            grouped_bars(ax, [f"{b:g}% budget" for b in budgets], values, fmt)
            if control and (c := pick(rows, direction, "no_index_control")):
                level = num(c[metric])
                ax.axhline(
                    level, color=INK2, linewidth=1.0, linestyle=(0, (1, 2)), zorder=2
                )
                ax.annotate(
                    f"no-index control {level:.2f}",
                    (1, level),
                    xycoords=("axes fraction", "data"),
                    xytext=(0, 3),
                    textcoords="offset points",
                    fontsize=7,
                    color=INK2,
                    ha="right",
                )
            ax.set_title(
                f"{label}\nheld-out: {test}", fontsize=9, color=INK, loc="left"
            )
            ax.margins(y=0.18)
    fig.suptitle(title, fontsize=11, color=INK, y=0.995, x=0.01, ha="left")
    legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / name
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return path


def fig_scatter(pairs: list[dict], out: Path) -> Path:
    tests = list(dict.fromkeys(r["test_workload"] for r in pairs))
    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", ["#cce3fd", "#338ced", "#0e3d7e"]
    )
    fig, axes = plt.subplots(
        1, len(tests), figsize=(5.4 * len(tests), 5.2), squeeze=False, facecolor=SURFACE
    )
    last = None
    for ax, test in zip(axes[0], tests, strict=True):
        part = [r for r in pairs if r["test_workload"] == test]
        x = [num(r["measured_speedup"]) for r in part]
        y = [num(r["predicted_speedup"]) for r in part]
        c = [num(r["ensemble_spread"]) for r in part]
        last = ax.scatter(x, y, c=c, cmap=cmap, s=9, alpha=0.75, linewidths=0, zorder=3)
        lo, hi = 0.3, 1500
        ax.plot([lo, hi], [lo, hi], color=INK2, linewidth=1.0, zorder=2)
        ax.axhline(1, color=GRID, linewidth=0.8, zorder=1)
        ax.axvline(1, color=GRID, linewidth=0.8, zorder=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("measured speedup (log scale)", fontsize=8, color=INK2)
        ax.set_ylabel("predicted speedup (log scale)", fontsize=8, color=INK2)
        ax.set_title(f"held-out: {test}", fontsize=9, color=INK, loc="left")
        ax.annotate(
            "perfect prediction",
            (hi, hi),
            xytext=(-4, -12),
            textcoords="offset points",
            fontsize=7,
            color=INK2,
            ha="right",
        )
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    cbar = fig.colorbar(last, ax=list(axes[0]), shrink=0.8, pad=0.02)
    cbar.set_label(
        "ensemble spread (std of predicted log-speedup)", fontsize=8, color=INK2
    )
    cbar.ax.tick_params(colors=INK2, labelsize=7)
    cbar.outline.set_edgecolor(GRID)
    fig.suptitle(
        "Learned model: predicted vs measured speedup, every held-out pair",
        fontsize=11,
        color=INK,
        x=0.01,
        ha="left",
    )
    path = out / "fig4_predicted_vs_measured.png"
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


def make_all(results_csv: Path, pairs_csv: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, pairs = read_rows(results_csv), read_rows(pairs_csv)
    return [
        fig_rank_quality(rows, out_dir),
        budget_figure(
            rows,
            out_dir,
            "fig2_end_to_end.png",
            "End-to-end: workload latency without / with the chosen index set (built for real)",
            [
                (
                    "workload_speedup",
                    "Workload speedup (total latency without / with the set)",
                    "{:.2f}",
                )
            ],
            control=True,
        ),
        budget_figure(
            rows,
            out_dir,
            "fig3_regressions_writes.png",
            "Regressions and write overhead of the chosen sets",
            [
                (
                    "regressing_index_share_10pct",
                    "Recommended indexes that made a query >10% slower (share)",
                    "{:.2f}",
                ),
                (
                    "affected_slower_10pct_share",
                    "Affected queries >10% slower with the whole set (share)",
                    "{:.2f}",
                ),
                (
                    "write_total_overhead_pct",
                    "Write overhead: insert + update + delete time, % more",
                    "{:.0f}",
                ),
            ],
        ),
        fig_scatter(pairs, out_dir),
    ]
