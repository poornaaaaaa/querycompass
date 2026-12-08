"""Baseline 2: column-frequency heuristic. No cost model, no database calls.

score of a candidate = the number of workload queries that use the candidate's LEADING column
(same table) in a WHERE or JOIN condition or in ORDER BY. A query counts once per column, however
often it repeats the column, so one query with five conditions on a column does not outweigh five
queries with one each. Only the leading column is looked at: a B-tree is searched from its first
column, so that is the column that decides whether the index can be used at all.

The roles counted follow docs/evaluation_protocol.md section 5 (WHERE, JOIN, ORDER BY): equality,
range, join and order uses. GROUP BY uses are not counted by default; pass roles= to change that.

The score does not depend on the query, so the workload ranking is the same scores over all
stored candidates, and a query's ranking is the same scores over the candidates that apply to it.
Many candidates share a leading column and therefore tie; ties are resolved by common.rank
(fewer columns first, then candidate_id), which is stated here so nobody reads the order of tied
candidates as a finding.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from querycompass.baselines.common import (
    BaselineResult,
    Scored,
    StoredCandidate,
    WorkloadInfo,
    rank,
)
from querycompass.candidates.extract import ColumnUse

ALGORITHM = "column_frequency"
DEFAULT_ROLES = ("eq", "range", "join", "order")


def column_frequencies(
    uses_per_query: Iterable[Iterable[ColumnUse]], roles: Iterable[str] = DEFAULT_ROLES
) -> Counter:
    """{(table, column): number of queries that use it in one of the roles}."""
    wanted = set(roles)
    counts: Counter = Counter()
    for uses in uses_per_query:
        counts.update({(u.table, u.column) for u in uses if u.role in wanted})
    return counts


def score_candidates(
    candidates: Iterable[StoredCandidate], frequencies: Counter
) -> list[Scored]:
    """Rank candidates by the frequency of their leading column."""
    return rank(
        Scored(c, float(frequencies[(c.table, c.columns[0])])) for c in candidates
    )


def run_heuristic(
    workload: WorkloadInfo, roles: Iterable[str] = DEFAULT_ROLES
) -> BaselineResult:
    roles = tuple(roles)
    frequencies = column_frequencies((q.uses for q in workload.queries), roles)
    per_query = {
        q.query_id: score_candidates(q.applicable, frequencies)
        for q in workload.queries
    }
    return BaselineResult(
        algorithm=ALGORITHM,
        per_query=per_query,
        workload=score_candidates(workload.candidates, frequencies),
        hyperparameters={"roles": list(roles), "counts": "queries, not occurrences"},
    )
