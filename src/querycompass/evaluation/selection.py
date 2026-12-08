"""Pick an index set under a storage budget from a method's workload-level ranking.

One rule for every method, so differences come from the ranking and not from the chooser: walk the
method's ranked candidates best first, skip any whose score is not positive (the method does not
expect it to help), and take a candidate if its size still fits in what is left of the budget;
a candidate that does not fit is skipped and the walk goes on.
This is deliberately plain. It does not model interactions between chosen indexes (two indexes on
the same columns both get picked); the selector with interaction handling is a later step.

Workload-level score of a candidate:
  what-if      sum over queries of (planner cost without - cost with)   [stored by the baseline]
  heuristic    number of queries using the candidate's leading column   [stored by the baseline]
  learned      sum over queries of plan_cost * (1 - 1 / predicted_speedup), the predicted share of
               the query's planner cost that the index saves, in the what-if baseline's units
"""

from __future__ import annotations

import numpy as np
import psycopg

from querycompass.model.data import LATEST_BASELINE_SQL, Dataset


def schema_bytes(conn: psycopg.Connection, schema: str) -> int:
    """Size of the workload's database: its ordinary tables with their indexes and TOAST."""
    row = conn.execute(
        "SELECT coalesce(sum(pg_total_relation_size(c.oid)), 0)::bigint "
        "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = %s AND c.relkind = 'r'",
        (schema,),
    ).fetchone()
    return int(row[0])


def candidate_sizes(conn: psycopg.Connection, workload_id: int) -> dict[int, int]:
    """Measured size of each built candidate (stored by the label run)."""
    rows = conn.execute(
        "SELECT candidate_id, size_bytes FROM qc.candidate_index WHERE workload_id = %s",
        (workload_id,),
    ).fetchall()
    missing = [c for c, size in rows if size is None]
    if missing:
        raise ValueError(
            f"{len(missing)} candidates have no measured size; run the label step"
        )
    return {c: int(size) for c, size in rows}


def baseline_ranking(
    conn: psycopg.Connection, algorithm: str, workload_id: int
) -> list[tuple[int, float]]:
    """(candidate_id, score), best first, of the baseline's own workload-level ranking."""
    row = conn.execute(LATEST_BASELINE_SQL, (algorithm, workload_id)).fetchone()
    if row is None:
        raise ValueError(f"{algorithm} has not been run on workload {workload_id}")
    rows = conn.execute(
        "SELECT candidate_id, score FROM qc.baseline_score "
        "WHERE model_version_id = %s AND query_id IS NULL ORDER BY rank_no",
        row,
    ).fetchall()
    return [(int(c), float(s)) for c, s in rows]


def learned_ranking(
    data: Dataset, predicted_log_speedup: np.ndarray
) -> list[tuple[int, float]]:
    """Workload-level ranking of the learned method, from its per-pair predictions."""
    cost_at = data.feature_names.index("plan_total_cost")
    saving = data.X[:, cost_at] * (1.0 - np.exp(-predicted_log_speedup))
    totals: dict[int, float] = {}
    width: dict[int, float] = {}
    for candidate, value, n_cols in zip(
        data.candidate_ids, saving, data.n_cols, strict=True
    ):
        totals[int(candidate)] = totals.get(int(candidate), 0.0) + float(value)
        width[int(candidate)] = float(n_cols)
    return sorted(totals.items(), key=lambda kv: (-kv[1], width[kv[0]], kv[0]))


def choose(
    ranking: list[tuple[int, float]], sizes: dict[int, int], budget_bytes: float
) -> list[int]:
    """Candidate ids to build, in the order they were taken."""
    left = float(budget_bytes)
    taken = []
    for candidate, score in ranking:
        if not score > 0:
            continue
        if sizes[candidate] <= left:
            taken.append(candidate)
            left -= sizes[candidate]
    return taken
