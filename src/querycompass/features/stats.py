"""Planner statistics of the tables a workload uses: pg_class sizes and pg_stats per column.

These are the same numbers the PostgreSQL planner uses, read after ANALYZE. A column's n_distinct
follows pg_stats: a positive value is a count, a negative value is minus the fraction of rows
(-1 means every value is different).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import psycopg


@dataclass(frozen=True)
class ColumnStats:
    n_distinct: float
    null_frac: float
    correlation: float | None
    mcv: tuple[
        tuple[str, float], ...
    ] = ()  # (value as text, frequency), most common first
    histogram: tuple[str, ...] = ()  # equal-frequency bin bounds, as text

    def distinct(self, rows: float) -> float:
        """Number of distinct values, also when pg_stats stores it as a fraction of the rows."""
        return -self.n_distinct * rows if self.n_distinct < 0 else self.n_distinct

    @classmethod
    def from_row(cls, row: Mapping) -> ColumnStats:
        values = row.get("most_common_vals") or []
        freqs = row.get("most_common_freqs") or []
        return cls(
            n_distinct=float(row["n_distinct"]),
            null_frac=float(row["null_frac"]),
            correlation=None
            if row.get("correlation") is None
            else float(row["correlation"]),
            mcv=tuple(zip(values, (float(f) for f in freqs), strict=True)),
            histogram=tuple(row.get("histogram_bounds") or ()),
        )


@dataclass(frozen=True)
class TableStats:
    rows: float  # pg_class.reltuples; -1 in PostgreSQL means "never analyzed"
    pages: int  # pg_class.relpages
    columns: dict[str, ColumnStats] = field(default_factory=dict)

    @classmethod
    def from_fixture(cls, data: Mapping) -> TableStats:
        return cls(
            rows=float(data["reltuples"]),
            pages=int(data["relpages"]),
            columns={
                name: ColumnStats.from_row(row) for name, row in data["columns"].items()
            },
        )


RELATIONS_SQL = """
SELECT c.relname, c.relpages, c.reltuples
FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = %s AND c.relkind = 'r'
"""

# most_common_vals and histogram_bounds are pseudo-arrays; casting through text gives text[].
COLUMN_STATS_SQL = """
SELECT tablename, attname, n_distinct, null_frac, correlation,
       most_common_vals::text::text[], most_common_freqs, histogram_bounds::text::text[]
FROM pg_stats
WHERE schemaname = %s AND NOT inherited
"""


def load_stats(conn: psycopg.Connection, schema: str) -> dict[str, TableStats]:
    """{table: TableStats} for every ordinary table of the schema that ANALYZE has seen."""
    tables: dict[str, tuple[float, int]] = {
        name.lower(): (float(reltuples), int(relpages))
        for name, relpages, reltuples in conn.execute(
            RELATIONS_SQL, (schema,)
        ).fetchall()
    }
    columns: dict[str, dict[str, ColumnStats]] = {}
    for (
        table,
        column,
        n_distinct,
        null_frac,
        corr,
        values,
        freqs,
        bounds,
    ) in conn.execute(COLUMN_STATS_SQL, (schema,)).fetchall():
        columns.setdefault(table.lower(), {})[column.lower()] = ColumnStats.from_row(
            {
                "n_distinct": n_distinct,
                "null_frac": null_frac,
                "correlation": corr,
                "most_common_vals": values,
                "most_common_freqs": freqs,
                "histogram_bounds": bounds,
            }
        )
    return {
        table: TableStats(rows, pages, columns.get(table, {}))
        for table, (rows, pages) in tables.items()
    }
