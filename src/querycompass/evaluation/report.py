"""The results table: a wide CSV with one row per (direction, method, budget)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

COLUMNS = (
    "direction", "train_workload", "test_workload", "method", "budget_pct", "budget_mb",
    "n_indexes", "index_mb", "chosen_indexes",
    "spearman", "spearman_queries_used", "spearman_queries_left_out", "precision_at_3", "precision_at_5",
    "chance_precision_at_3", "chance_precision_at_5",
    "workload_ms_without", "workload_ms_with", "workload_speedup",
    "queries_measured", "queries_failed",
    "affected_queries", "affected_slower_10pct", "affected_slower_10pct_share", "queries_slower_10pct",
    "regressing_indexes_10pct", "regressing_indexes_any",
    "regressing_index_share_10pct", "regressing_index_share_any", "worst_single_index_speedup",
    "insert_without_ms", "insert_with_ms", "insert_overhead_pct",
    "update_without_ms", "update_with_ms", "update_overhead_pct",
    "delete_without_ms", "delete_with_ms", "delete_overhead_pct",
    "write_total_without_ms", "write_total_with_ms", "write_total_overhead_pct",
    "good_speedup_threshold", "repeats", "seed", "note",
)  # fmt: skip


def cell(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def rename_overhead(overhead: dict) -> dict:
    """overhead.measure_overhead keys (insert_without_ms ...) are already the column names."""
    return {k: v for k, v in overhead.items() if k in COLUMNS}


def write_results(rows: list[dict], path: Path) -> Path:
    unknown = {k for r in rows for k in r} - set(COLUMNS)
    if unknown:
        raise ValueError(f"columns not in the results schema: {sorted(unknown)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in rows:
            writer.writerow([cell(row.get(c)) for c in COLUMNS])
    return path


def write_dicts(rows: list[dict], path: Path) -> Path:
    """Any list of flat dicts as CSV (columns from the first row)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([cell(row.get(c)) for c in columns])
    return path
