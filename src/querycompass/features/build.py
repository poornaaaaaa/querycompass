"""The feature row of one (query, candidate) pair, and the feature table of a workload.

A missing value (no statistics, no predicate, no such index column) is NaN, written as an empty
cell in the CSV. LightGBM reads NaN as "missing", so nothing is filled with an invented number.
Every feature is documented, with its source and the reason it should help, in docs/features.md;
a test keeps that file and FEATURE_NAMES in step.
"""

from __future__ import annotations

import csv
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from querycompass.baselines.common import load_workload
from querycompass.baselines.whatif import planner_session
from querycompass.candidates.extract import ColumnUse
from querycompass.collector import core as collector
from querycompass.features.plan import (
    PLAN_FEATURES,
    SCAN_FEATURES,
    plan_features,
    scan_features,
)
from querycompass.features.predicates import scan_predicates
from querycompass.features.selectivity import column_selectivity
from querycompass.features.stats import TableStats, load_stats

NAN = math.nan
MAX_COLUMNS = 3  # candidates have at most 3 columns

TABLE_FEATURES = ("table_rows", "table_pages")
INDEX_FEATURES = (
    "n_index_cols",
    *(f"col{i}_n_distinct" for i in range(1, MAX_COLUMNS + 1)),
    *(f"col{i}_abs_correlation" for i in range(1, MAX_COLUMNS + 1)),
    "lead_null_frac",
    "lead_distinct_frac",
)
PREDICATE_FEATURES = (
    "lead_pred_selectivity",
    "index_pred_selectivity",
    "n_index_cols_with_pred",
    "leading_is_eq",
    "leading_is_range",
    "leading_is_join",
    "prefix_eq_len",
)
WHATIF_FEATURES = ("whatif_benefit", "whatif_benefit_ratio")

FEATURE_NAMES: tuple[str, ...] = (
    *PLAN_FEATURES,
    *SCAN_FEATURES,
    *TABLE_FEATURES,
    *INDEX_FEATURES,
    *PREDICATE_FEATURES,
    *WHATIF_FEATURES,
)
KEY_COLUMNS = ("query_id", "candidate_id")


def _roles(uses: Iterable[ColumnUse], table: str) -> dict[str, set[str]]:
    roles: dict[str, set[str]] = {}
    for use in uses:
        if use.table == table:
            roles.setdefault(use.column, set()).add(use.role)
    return roles


def pair_features(
    plan: list,
    table: str,
    columns: tuple[str, ...],
    uses: Iterable[ColumnUse],
    table_stats: TableStats | None,
    whatif_benefit: float | None,
) -> dict[str, float]:
    """All features of one (query, candidate) pair, in FEATURE_NAMES order.

    plan         EXPLAIN (FORMAT JSON) of the query WITHOUT the candidate (estimates only)
    table        the candidate's table;  columns  its index columns, leading column first
    uses         the query's column uses (candidates.extract), any table
    table_stats  pg_class and pg_stats of the table, or None if it was never analyzed
    whatif_benefit  the HypoPG estimated cost reduction for this pair, or None
    """
    features: dict[str, float] = {}
    features.update(plan_features(plan))
    rows = table_stats.rows if table_stats and table_stats.rows > 0 else NAN
    features.update(scan_features(plan, table, rows))
    features["table_rows"] = rows
    features["table_pages"] = float(table_stats.pages) if table_stats else NAN

    stats = table_stats.columns if table_stats else {}
    features["n_index_cols"] = float(len(columns))
    for position in range(1, MAX_COLUMNS + 1):
        column = stats.get(columns[position - 1]) if position <= len(columns) else None
        features[f"col{position}_n_distinct"] = (
            column.distinct(rows) if column and not math.isnan(rows) else NAN
        )
        features[f"col{position}_abs_correlation"] = (
            abs(column.correlation)
            if column and column.correlation is not None
            else NAN
        )
    lead = stats.get(columns[0])
    features["lead_null_frac"] = lead.null_frac if lead else NAN
    features["lead_distinct_frac"] = (
        lead.distinct(rows) / rows if lead and not math.isnan(rows) else NAN
    )

    predicates = scan_predicates(plan, table, set(stats))
    selectivity: dict[str, float] = {}
    for column_name in columns:
        column = stats.get(column_name)
        mine = [p for p in predicates if p.column == column_name]
        if column and mine and not math.isnan(rows):
            value = column_selectivity(column, rows, mine)
            if value is not None:
                selectivity[column_name] = value
    features["lead_pred_selectivity"] = selectivity.get(columns[0], NAN)
    features["index_pred_selectivity"] = (
        math.prod(selectivity.values()) if selectivity else NAN
    )
    features["n_index_cols_with_pred"] = float(len(selectivity))

    roles = _roles(uses, table)
    leading = roles.get(columns[0], set())
    features["leading_is_eq"] = 1.0 if "eq" in leading else 0.0
    features["leading_is_range"] = 1.0 if "range" in leading else 0.0
    features["leading_is_join"] = 1.0 if "join" in leading else 0.0
    prefix = 0
    for column_name in columns:
        if "eq" not in roles.get(column_name, set()):
            break
        prefix += 1
    features["prefix_eq_len"] = float(prefix)

    features["whatif_benefit"] = (
        NAN if whatif_benefit is None else float(whatif_benefit)
    )
    cost = features["plan_total_cost"]
    features["whatif_benefit_ratio"] = (
        features["whatif_benefit"] / cost if cost > 0 else NAN
    )
    return {name: features[name] for name in FEATURE_NAMES}


# ---------- a whole workload ----------


@dataclass
class FeatureTable:
    workload: str
    rows: list[dict[str, float]] = field(
        default_factory=list
    )  # query_id, candidate_id, features
    warnings: Counter = field(default_factory=Counter)


WHATIF_SCORES_SQL = """
SELECT b.query_id, b.candidate_id, b.score
FROM qc.baseline_score b
JOIN qc.model_version m ON m.model_version_id = b.model_version_id
WHERE m.algorithm = 'hypopg_whatif' AND m.trained_on_workload_id = %s AND b.query_id IS NOT NULL
"""


def plan_queries(
    conn: psycopg.Connection,
    schema: str,
    queries: Iterable[tuple[int, str]],
    warnings: Counter,
) -> dict[int, list]:
    """Plan each query WITHOUT running it, under the protocol's session settings.

    The stored baseline plans are not used: they were planned with parallel query on, so their
    scan row estimates are per worker, while the labels were measured with it off.
    """
    plans: dict[int, list] = {}
    with planner_session(conn, schema):
        for query_id, text in queries:
            try:
                with conn.transaction():
                    plans[query_id] = collector.explain_json(conn, text)
            except (psycopg.Error, ValueError) as exc:
                warnings[f"query could not be planned: {str(exc)[:60]}"] += 1
    return plans


def build_feature_table(conn: psycopg.Connection, workload_name: str) -> FeatureTable:
    """One row per (query, applicable candidate) pair of the workload. Reads only."""
    workload = load_workload(conn, workload_name)
    table = FeatureTable(workload_name)
    table.warnings.update(workload.warnings)
    stats = load_stats(conn, workload.schema)
    scores: Mapping[tuple[int, int], float] = {
        (q, c): s
        for q, c, s in conn.execute(
            WHATIF_SCORES_SQL, (workload.workload_id,)
        ).fetchall()
    }
    if not scores:
        table.warnings["no what-if baseline stored: whatif_* features are empty"] += 1
    plans = plan_queries(
        conn,
        workload.schema,
        ((q.query_id, q.text) for q in workload.queries),
        table.warnings,
    )
    for query in sorted(workload.queries, key=lambda q: q.query_id):
        plan = plans.get(query.query_id)
        if plan is None:
            continue
        for stored in sorted(query.applicable, key=lambda c: c.candidate_id):
            features = pair_features(
                plan,
                stored.table,
                stored.columns,
                query.uses,
                stats.get(stored.table),
                scores.get((query.query_id, stored.candidate_id)),
            )
            if stored.table not in stats:
                table.warnings[f"no statistics for table {stored.table}"] += 1
            table.rows.append(
                {
                    "query_id": query.query_id,
                    "candidate_id": stored.candidate_id,
                    **features,
                }
            )
    conn.rollback()  # nothing was written
    return table


def write_csv(table: FeatureTable, path: Path) -> Path:
    """Write the feature table; NaN becomes an empty cell. Column order is fixed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*KEY_COLUMNS, *FEATURE_NAMES])
        for row in table.rows:
            writer.writerow(
                [
                    int(row[name])
                    if name in KEY_COLUMNS
                    else ("" if math.isnan(row[name]) else repr(row[name]))
                    for name in (*KEY_COLUMNS, *FEATURE_NAMES)
                ]
            )
    return path


def missing_counts(table: FeatureTable) -> dict[str, int]:
    """How many rows have an empty value, per feature (only features with at least one)."""
    counts = {
        name: sum(1 for row in table.rows if math.isnan(row[name]))
        for name in FEATURE_NAMES
    }
    return {name: n for name, n in counts.items() if n}
