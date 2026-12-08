"""Turn the column uses of one query into candidate B-tree indexes.

Candidates per table: every used column alone, plus composites of 2 and 3 columns.

COLUMN ORDER (one order per column set, so there is no permutation explosion)
  Columns are sorted by the best role they play, then by where they first appear in the query:
    1. eq     equality filters (=, IN)           - they pin the leading part of the key
    2. join   join keys                          - used as equality probes
    3. group  GROUP BY columns                   - sorted order lets grouping stream
    4. order  ORDER BY columns                   - sorted order avoids a sort
    5. range  range filters (<, >, BETWEEN, ...) - a range stops the key from narrowing, so
                                                   anything after it could not narrow the scan
  A composite never holds two columns that are only range filters (the second would be
  useless as a search key). Only the first MAX_KEY_COLUMNS columns of a table form composites.

WHAT IS REMOVED, AND WHY IT IS SAFE
  R1 duplicates      The same table and the same ordered column list is kept once.
  R2 already indexed A candidate equal to, or a leading prefix of, an index that exists (for
                     example the primary key) is dropped. The planner can already use that
                     index, so building the candidate could add nothing.
  R3 unique columns  A composite containing a column that is unique on its own (a single-column
                     primary key or unique index) is dropped. That column already identifies
                     one row, so the other columns can only matter for index-only scans,
                     which this project does not model.
  R4 prefixes        A candidate A is dropped when another candidate B of the same query and
                     table starts with all of A's columns AND every extra column of B is an
                     equality or join column of that query. Then B does everything A does, and
                     more selectively: it answers the same lookups, its sort order starts the
                     same way, and the extra columns only narrow the match further without
                     changing how the index is scanned. The price of B is a few bytes per entry.
                     If an extra column is a range, group or order column, both are KEPT: the
                     short index is a genuinely cheaper and differently behaving alternative
                     (smaller, lower write cost, no change in sort order), and the later
                     storage budget and write-overhead measurements should be allowed to choose
                     it. Dropping would hide it from the experiments for good.
  Dropping by R4 is order-independent: if B is itself dropped because of C, then C starts
  with A too and adds only equality or join columns, so A is still dominated by a survivor.

Nothing here builds an index. The candidates are only a search space; measured experiments
decide what is useful.
"""

from __future__ import annotations

import itertools
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from querycompass.candidates.extract import ColumnUse

MAX_WIDTH = 3
MAX_KEY_COLUMNS = 6
ROLE_RANK = {"eq": 0, "join": 1, "group": 2, "order": 3, "range": 4}
EQUALITY_ROLES = {"eq", "join"}


@dataclass(frozen=True, order=True)
class Candidate:
    """A possible B-tree index: a table and an ordered list of columns."""

    table: str
    columns: tuple[str, ...]

    def __str__(self) -> str:
        return f"{self.table}({', '.join(self.columns)})"


@dataclass(frozen=True)
class ExistingIndex:
    """An index that already exists (read from the catalog)."""

    table: str
    columns: tuple[str, ...]
    unique: bool = False


@dataclass
class _ColumnInfo:
    roles: set[str]
    first_seen: int

    @property
    def rank(self) -> int:
        return min(ROLE_RANK[role] for role in self.roles)

    @property
    def is_equality(self) -> bool:
        return bool(self.roles & EQUALITY_ROLES)

    @property
    def is_pure_range(self) -> bool:
        return self.roles == {"range"}


def _group_by_table(uses: Iterable[ColumnUse]) -> dict[str, dict[str, _ColumnInfo]]:
    tables: dict[str, dict[str, _ColumnInfo]] = {}
    for position, use in enumerate(uses):
        columns = tables.setdefault(use.table, {})
        info = columns.setdefault(use.column, _ColumnInfo(set(), position))
        info.roles.add(use.role)
    return tables


def key_order(columns: dict[str, _ColumnInfo]) -> list[str]:
    """Columns of one table in the order they should appear inside a composite key."""
    return sorted(columns, key=lambda c: (columns[c].rank, columns[c].first_seen, c))


def _is_prefix(short: Sequence[str], long: Sequence[str]) -> bool:
    return len(short) <= len(long) and tuple(long[: len(short)]) == tuple(short)


def candidates_for_query(
    uses: Iterable[ColumnUse],
    existing: Iterable[ExistingIndex] = (),
    prune_prefixes: bool = True,
) -> list[Candidate]:
    """Candidates for one query after rules R1 to R4 (R4 only if prune_prefixes)."""
    existing = list(existing)
    unique_columns = {
        (index.table, index.columns[0])
        for index in existing
        if index.unique and len(index.columns) == 1
    }
    found: set[Candidate] = set()  # a set removes exact duplicates (R1)
    equality_columns: dict[str, set[str]] = defaultdict(set)

    for table, columns in _group_by_table(uses).items():
        ordered = key_order(columns)
        equality_columns[table] = {c for c in ordered if columns[c].is_equality}
        for column in ordered:
            found.add(Candidate(table, (column,)))
        key_columns = ordered[:MAX_KEY_COLUMNS]
        for width in range(2, MAX_WIDTH + 1):
            for combo in itertools.combinations(key_columns, width):  # keeps key order
                if sum(columns[c].is_pure_range for c in combo) > 1:
                    continue
                if any((table, c) in unique_columns for c in combo):  # R3
                    continue
                found.add(Candidate(table, combo))

    # R2: already covered by an existing index
    found = {
        c
        for c in found
        if not any(
            i.table == c.table and _is_prefix(c.columns, i.columns) for i in existing
        )
    }

    # R4: prefix of a candidate that only adds equality or join columns
    if prune_prefixes:
        found = {
            a
            for a in found
            if not any(
                b.table == a.table
                and len(b.columns) > len(a.columns)
                and _is_prefix(a.columns, b.columns)
                and all(
                    c in equality_columns[a.table] for c in b.columns[len(a.columns) :]
                )
                for b in found
            )
        }
    return sorted(found)


def merge_candidates(per_query: Iterable[Iterable[Candidate]]) -> list[Candidate]:
    """Union of the candidates of many queries, without duplicates, in a fixed order."""
    return sorted({c for candidates in per_query for c in candidates})
