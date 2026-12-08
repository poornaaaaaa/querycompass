"""Measure one query: warm the cache, run it several times, keep the median.

Follows docs/evaluation_protocol.md sections 3 and 4:
  - the timing is the "Execution Time" of EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON), and the buffer
    counts come from the same run (planning time is not included);
  - warm cache: the query is run once and that run is thrown away, then it is run `repeats` more
    times and those are the timed runs;
  - the result is the median run. With an odd number of repeats (5 or 11, as in the protocol) the
    median is a real run, so its time, its buffer counts and its plan all belong together. With an
    even number the upper of the two middle runs is used, for the same reason.
Buffers are the "Shared Hit Blocks" and "Shared Read Blocks" of the top plan node, which already
include everything below it.

EXPLAIN ANALYZE really executes the statement, so only plain read-only queries are accepted.
A statement that could write is refused before it is sent.
"""

from __future__ import annotations

from dataclasses import dataclass

import psycopg
import sqlglot
from psycopg import sql
from sqlglot import exp

from querycompass.collector.core import needs_generic_plan


class QueryNotMeasurable(ValueError):
    """The statement cannot be timed with EXPLAIN ANALYZE (not read-only, has $n parameters, ...)."""


@dataclass(frozen=True)
class Run:
    """One EXPLAIN ANALYZE execution."""

    ms: float
    shared_hit: int
    shared_read: int
    plan: list


@dataclass(frozen=True)
class Timing:
    """The median of the timed runs."""

    median_ms: float
    shared_hit: int
    shared_read: int
    plan: list  # EXPLAIN JSON of the median run
    times_ms: tuple[float, ...]  # all timed runs, in the order they ran


def check_read_only(text: str) -> None:
    """Raise QueryNotMeasurable unless the text is one plain SELECT (or UNION of SELECTs)."""
    if needs_generic_plan(text):
        raise QueryNotMeasurable("the statement has $n parameters and cannot be run")
    try:
        trees = [t for t in sqlglot.parse(text, read="postgres") if t is not None]
    except sqlglot.errors.SqlglotError as exc:
        raise QueryNotMeasurable(
            f"cannot parse the statement: {str(exc)[:60]}"
        ) from exc
    if len(trees) != 1 or not isinstance(trees[0], (exp.Select, exp.SetOperation)):
        raise QueryNotMeasurable("only a single SELECT statement is measured")
    if trees[0].find(exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Into):
        raise QueryNotMeasurable("the statement writes data; it is not run")


def parse_run(plan: object) -> Run:
    """Read time and shared buffers from EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) output."""
    try:
        top = plan[0]  # type: ignore[index]
        node = top["Plan"]
        ms = float(top["Execution Time"])
        hit = int(node["Shared Hit Blocks"])
        read = int(node["Shared Read Blocks"])
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise QueryNotMeasurable(f"not an ANALYZE, BUFFERS plan: {exc!r}") from exc
    if ms <= 0:
        raise QueryNotMeasurable("execution time was not positive")
    return Run(ms, hit, read, plan)  # type: ignore[arg-type]


def explain_analyze(conn: psycopg.Connection, text: str) -> Run:
    """Run the query once under EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)."""
    check_read_only(text)
    statement = sql.SQL("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) ") + sql.SQL(
        text.strip().rstrip(";")
    )
    row = conn.execute(statement).fetchone()
    assert row is not None
    return parse_run(row[0])


def median_run(runs: list[Run]) -> Run:
    """The median run by time (upper middle for an even count)."""
    if not runs:
        raise ValueError("no runs")
    return sorted(runs, key=lambda r: r.ms)[len(runs) // 2]


def measure_query(conn: psycopg.Connection, text: str, repeats: int) -> Timing:
    """One discarded warm-up run, then `repeats` timed runs; returns the median run."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    explain_analyze(conn, text)  # warm-up: its numbers are thrown away
    runs = [explain_analyze(conn, text) for _ in range(repeats)]
    best = median_run(runs)
    return Timing(
        median_ms=best.ms,
        shared_hit=best.shared_hit,
        shared_read=best.shared_read,
        plan=best.plan,
        times_ms=tuple(r.ms for r in runs),
    )


def _nodes(node: dict):
    yield node
    for child in node.get("Plans") or []:
        yield from _nodes(child)


def plan_uses_index(plan: list, index_name: str) -> bool:
    """True if any node of the plan scans the index of that name."""
    return any(node.get("Index Name") == index_name for node in _nodes(plan[0]["Plan"]))
