"""Does a candidate index hold every column the query reads from its table? (coverage features)

Why (docs/results_sf1/error_analysis.md section 2): a composite index helped a lot when the query
read no column outside it, probably through an index-only scan, and not at all otherwise. No other
feature says this, because candidates.extract only records columns in WHERE, JOIN, GROUP BY and
ORDER BY, not columns that are only read (for example l_extendedprice inside sum()).

Here every column reference of the SQL text counts: select list, aggregates, predicates, joins,
grouping, ordering, in every sub-select. Names are resolved to tables with the same scope rules as
candidates.extract (innermost SELECT first, never guessed). A * reads every column of the tables in
its scope (or of the one table it is qualified with).

Two features per (query, candidate) pair:
  covers_query_columns   1 if the index holds every column read from its table, else 0
  covered_column_share   index columns among those read / columns read (1 when none are read,
                         for example count(*))
Both are NaN when the SQL cannot be parsed.
"""

from __future__ import annotations

import math

import sqlglot
from sqlglot import exp

from querycompass.candidates.extract import (
    Catalog,
    _enclosing_scopes,
    _scope_of,
    _sql_resolver,
)

COVERAGE_FEATURES = ("covers_query_columns", "covered_column_share")


def read_columns(sql: str, catalog: Catalog) -> dict[str, set[str]]:
    """{table: columns the query reads from it}. Raises sqlglot errors if it cannot be parsed."""
    tree = sqlglot.parse_one(sql, read="postgres")
    out: dict[str, set[str]] = {}
    for select in tree.find_all(exp.Select):
        aliases, tables = _scope_of(select)
        resolve = _sql_resolver(aliases, tables, catalog, _enclosing_scopes(select))
        for node in select.find_all(exp.Column, exp.Star):
            if _owner(node) is not select:
                continue  # belongs to a sub-select, which is visited on its own
            if isinstance(node, exp.Star) and isinstance(node.parent, exp.Column):
                continue  # the * of t.*: handled with its column
            if isinstance(node, exp.Star) or isinstance(node.this, exp.Star):
                if isinstance(node.parent, exp.Count) or (
                    isinstance(node.parent, exp.Column)
                    and isinstance(node.parent.parent, exp.Count)
                ):
                    continue  # count(*) reads no column
                qualifier = node.table.lower() if isinstance(node, exp.Column) else ""
                starred = [aliases[qualifier]] if qualifier in aliases else tables
                for table in starred:
                    out.setdefault(table, set()).update(catalog.get(table, ()))
                continue
            resolved = resolve(node)
            if resolved is not None:
                out.setdefault(resolved[0], set()).add(resolved[1])
    return out


def _owner(node: exp.Expression) -> exp.Select | None:
    return node.find_ancestor(exp.Select)


def coverage_features(
    read: dict[str, set[str]] | None, table: str, columns: tuple[str, ...]
) -> dict[str, float]:
    """The two coverage features of one pair; read is None when the SQL could not be parsed."""
    if read is None:
        return dict.fromkeys(COVERAGE_FEATURES, math.nan)
    needed = read.get(table.lower(), set())
    held = needed & {c.lower() for c in columns}
    return {
        "covers_query_columns": 1.0 if held == needed else 0.0,
        "covered_column_share": len(held) / len(needed) if needed else 1.0,
    }
