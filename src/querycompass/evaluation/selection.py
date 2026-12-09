"""Pick an index set under a storage budget from a method's workload-level ranking.

Two selectors, each applied the same way to every method, so differences come from the method's
estimates and not from the chooser.

rank_fill (choose; the frozen protocol and every SF 0.1 result): walk the method's ranked candidates
best first, skip any whose score is not positive (the method does not expect it to help), and take a
candidate if its size still fits in what is left of the budget; a candidate that does not fit is
skipped and the walk goes on. It does not model interactions: two indexes that help the same query
are both credited with the full saving and can both be taken.

interaction_greedy (choose_with_interactions; added 9 Dec 2026, after the SF 0.1 results, so a
secondary analysis): the method's per-query savings are combined assuming a query scans each table
with at most one index, so for every (query, table) only the best chosen index counts. Greedy: at
each step take the candidate that fits the budget and adds the most saving on top of what is
already chosen; stop when nothing that fits adds a positive saving. An index the method expects to
slow a query counts against it unless a better chosen index on the same table serves that query.
Approximations: bitmap scans that combine two indexes, and self-joins (one table scanned twice), are
treated as a single index per table.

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


RANK_FILL = "rank_fill"
INTERACTION = "interaction_greedy"
SELECTORS = (RANK_FILL, INTERACTION)


def learned_savings(data: Dataset, predicted_log_speedup: np.ndarray) -> np.ndarray:
    """Per pair: plan_cost * (1 - 1 / predicted_speedup), the predicted planner cost saved."""
    cost_at = data.feature_names.index("plan_total_cost")
    return data.X[:, cost_at] * (1.0 - np.exp(-predicted_log_speedup))


def learned_ranking(
    data: Dataset, predicted_log_speedup: np.ndarray
) -> list[tuple[int, float]]:
    """Workload-level ranking of the learned method, from its per-pair predictions."""
    saving = learned_savings(data, predicted_log_speedup)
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


def choose_with_interactions(
    query_ids,
    candidate_ids,
    savings,
    tables: dict[int, str],
    sizes: dict[int, int],
    budget_bytes: float,
) -> list[int]:
    """Candidate ids to build, in the order the greedy took them (see interaction_greedy above).

    query_ids, candidate_ids and savings are parallel, one entry per (query, candidate) pair the
    method scored; a saving is in the method's own units and only its order and sums matter.
    """
    pairs: dict[int, list[tuple[int, float]]] = {}
    for q, c, value in zip(query_ids, candidate_ids, savings, strict=True):
        pairs.setdefault(int(c), []).append((int(q), float(value)))
    best: dict[
        tuple[int, str], float
    ] = {}  # (query, table) -> saving of the best chosen index

    def gain(c: int) -> float:
        table = tables[c]
        total = 0.0
        for q, value in pairs[c]:
            old = best.get((q, table))
            total += value if old is None else max(0.0, value - old)
        return total

    left = float(budget_bytes)
    taken: list[int] = []
    open_ = set(pairs)
    while True:
        fitting = [c for c in open_ if sizes[c] <= left]
        scored = [(gain(c), c) for c in fitting]
        scored = [(g, c) for g, c in scored if g > 0]
        if not scored:
            return taken
        # most added saving first; ties: the smaller index, then the lower id (deterministic)
        _, c = min(scored, key=lambda gc: (-gc[0], sizes[gc[1]], gc[1]))
        taken.append(c)
        left -= sizes[c]
        open_.discard(c)
        table = tables[c]
        for q, value in pairs[c]:
            key = (q, table)
            best[key] = value if key not in best else max(best[key], value)
