"""Features read from one EXPLAIN (FORMAT JSON) plan (no ANALYZE: estimates only).

Everything here is known before any index exists or any query runs, which is what the advisor
has when it must decide. A plan from EXPLAIN ANALYZE is never used: it contains the measured
times that the model is supposed to predict.
"""

from __future__ import annotations

import math

from querycompass.features.predicates import first_scan

NAN = math.nan

# feature name -> the plan node types that switch it on
NODE_FLAGS: dict[str, tuple[str, ...]] = {
    "node_seq_scan": ("Seq Scan",),
    "node_index_scan": ("Index Scan",),
    "node_index_only_scan": ("Index Only Scan",),
    "node_bitmap_scan": ("Bitmap Heap Scan", "Bitmap Index Scan"),
    "node_nested_loop": ("Nested Loop",),
    "node_hash_join": ("Hash Join",),
    "node_merge_join": ("Merge Join",),
    "node_sort": ("Sort", "Incremental Sort"),
    "node_aggregate": ("Aggregate",),
    "node_limit": ("Limit",),
}
PLAN_FEATURES = ("plan_total_cost", "plan_est_rows", "plan_n_nodes", *NODE_FLAGS)
SCAN_FEATURES = (
    "table_scan_count",
    "scan_rows_est",
    "scan_rows_frac",
    "scan_is_seq",
    "scan_cost_share",
)


def nodes(plan: list):
    """Every plan node, parents before children."""

    def walk(node: dict):
        yield node
        for child in node.get("Plans") or []:
            yield from walk(child)

    yield from walk(plan[0]["Plan"])


def plan_features(plan: list) -> dict[str, float]:
    """Whole-plan features: total cost, estimated result rows, node count, node-type flags."""
    root = plan[0]["Plan"]
    present = {node["Node Type"] for node in nodes(plan)}
    features: dict[str, float] = {
        "plan_total_cost": float(root["Total Cost"]),
        "plan_est_rows": float(root["Plan Rows"]),
        "plan_n_nodes": float(sum(1 for _ in nodes(plan))),
    }
    for name, node_types in NODE_FLAGS.items():
        features[name] = 1.0 if present & set(node_types) else 0.0
    return features


def scan_features(plan: list, table: str, table_rows: float) -> dict[str, float]:
    """Features of the plan's first scan of the candidate's table.

    scan_rows_est   rows the planner expects that scan to return (after its filters), per loop
    scan_rows_frac  that, as a fraction of the table: the planner's own selectivity estimate
    scan_is_seq     1 if the table is read with a sequential scan today (an index could replace it)
    scan_cost_share the scan's cost as a share of the whole plan's cost
    """
    scans = [
        n
        for n in nodes(plan)
        if str(n.get("Relation Name", "")).lower() == table.lower()
    ]
    node = first_scan(plan, table)
    features = dict.fromkeys(SCAN_FEATURES, NAN)
    features["table_scan_count"] = float(len(scans))
    if node is None:
        return features
    rows = float(node["Plan Rows"])
    features["scan_rows_est"] = rows
    features["scan_rows_frac"] = rows / table_rows if table_rows > 0 else NAN
    features["scan_is_seq"] = 1.0 if node["Node Type"] == "Seq Scan" else 0.0
    root_cost = float(plan[0]["Plan"]["Total Cost"])
    features["scan_cost_share"] = (
        min(1.0, float(node["Total Cost"]) / root_cost) if root_cost > 0 else NAN
    )
    return features
