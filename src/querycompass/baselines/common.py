"""What both baselines share: the candidate set of a query, scored items, and the ranking rule.

WHICH CANDIDATES BELONG TO A QUERY
  qc.candidate_index is stored per workload, so the link "this candidate came from that query" is
  not kept. A stored candidate is said to APPLY to a query when its table is used by the query and
  every column of the candidate is one of the columns the query uses on that table (in any role:
  equality, join, range, group or order). The columns come from the same extraction the candidate
  generator used (candidates.extract), so a candidate always applies to the query it was generated
  from, and it can also apply to other queries (that is the point of a shared candidate).
  The label generator should use this same rule to choose its (query, candidate) pairs.

RANKING RULE
  Highest score first. Ties are broken by fewer columns first (a narrower index is cheaper to
  build and to keep), then by candidate_id, so a ranking never depends on dictionary order.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

import psycopg

from querycompass.candidates.extract import ColumnUse, extract_column_uses
from querycompass.candidates.generate import Candidate
from querycompass.candidates.store import WORKLOAD_QUERIES_SQL, load_catalog

STORED_CANDIDATES_SQL = """
SELECT c.candidate_id, c.table_name, array_agg(k.column_name ORDER BY k.position)
FROM qc.candidate_index c
JOIN qc.candidate_index_column k ON k.candidate_id = c.candidate_id
WHERE c.workload_id = %s
GROUP BY c.candidate_id, c.table_name
ORDER BY c.candidate_id
"""


@dataclass(frozen=True)
class StoredCandidate:
    """A row of qc.candidate_index with its ordered columns."""

    candidate_id: int
    table: str
    columns: tuple[str, ...]

    @property
    def candidate(self) -> Candidate:
        return Candidate(self.table, self.columns)


@dataclass(frozen=True)
class Scored:
    """One candidate with the score a baseline gave it."""

    candidate: StoredCandidate
    score: float


@dataclass
class QueryInfo:
    query_id: int
    text: str
    uses: tuple[ColumnUse, ...]
    applicable: list[StoredCandidate]


@dataclass
class WorkloadInfo:
    workload_id: int
    name: str
    schema: str
    queries: list[QueryInfo]
    candidates: list[StoredCandidate]
    warnings: Counter = field(default_factory=Counter)


@dataclass
class BaselineResult:
    """What a baseline returns: a ranked list per query and one for the whole workload."""

    algorithm: str
    per_query: dict[int, list[Scored]]
    workload: list[Scored]
    hyperparameters: dict
    warnings: Counter = field(default_factory=Counter)
    # (query_id, candidate_id) -> hypothetical plan; filled by the what-if baseline only
    plans: dict[tuple[int, int], list] = field(default_factory=dict)


def rank(items: Iterable[Scored]) -> list[Scored]:
    """Highest score first; ties: fewer columns, then lower candidate_id."""
    return sorted(
        items,
        key=lambda s: (-s.score, len(s.candidate.columns), s.candidate.candidate_id),
    )


def applicable_candidates(
    uses: Iterable[ColumnUse], stored: Iterable[StoredCandidate]
) -> list[StoredCandidate]:
    """The stored candidates whose table and columns are all used by the query."""
    used: dict[str, set[str]] = {}
    for use in uses:
        used.setdefault(use.table, set()).add(use.column)
    return [c for c in stored if set(c.columns) <= used.get(c.table, set())]


def load_stored_candidates(
    conn: psycopg.Connection, workload_id: int
) -> list[StoredCandidate]:
    rows = conn.execute(STORED_CANDIDATES_SQL, (workload_id,)).fetchall()
    return [StoredCandidate(i, t, tuple(cols)) for i, t, cols in rows]


def load_workload(conn: psycopg.Connection, name: str) -> WorkloadInfo:
    """Read a workload, extract the column uses of its queries and attach applicable candidates."""
    rows = conn.execute(
        "SELECT workload_id, pg_schema FROM qc.workload WHERE name = %s ORDER BY workload_id",
        (name,),
    ).fetchall()
    if len(rows) != 1:
        raise ValueError(
            f"expected exactly one workload named {name!r}, found {len(rows)}"
        )
    workload_id, schema = rows[0]
    catalog = load_catalog(conn, schema)
    stored = load_stored_candidates(conn, workload_id)
    info = WorkloadInfo(workload_id, name, schema, [], stored)
    if not stored:
        info.warnings[
            "no candidates stored: run python -m querycompass.candidates first"
        ] += 1
    for query_id, text, plan in conn.execute(
        WORKLOAD_QUERIES_SQL, (workload_id,)
    ).fetchall():
        extraction = extract_column_uses(text, plan, catalog)
        for warning in extraction.warnings:
            info.warnings[warning] += 1
        info.queries.append(
            QueryInfo(
                query_id,
                text,
                extraction.uses,
                applicable_candidates(extraction.uses, stored),
            )
        )
    return info
