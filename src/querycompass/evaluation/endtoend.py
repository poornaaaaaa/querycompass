"""End-to-end workload latency with a chosen index set, measured by really building the set.

For one set of candidate indexes: time every workload query without the set, build the set (then
ANALYZE), time every query again, drop the set. The "without" pass is taken right before the
build, so slow drift of the machine hits both passes alike (the same pairing the label run uses).
The empty set is a valid input: it builds nothing and gives the noise of the whole comparison, a
control that should come out near 1.0.

A query that fails or times out in either pass is left out of the totals and counted.

With settings.prewarm, the workload's schema is loaded into shared_buffers (labels/prewarm.py)
before each pass, and the second time with the new indexes too. The shared blocks each query's
median run read from disk are kept, so a run can show afterwards whether the data stayed cached.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import psycopg

from querycompass.baselines.common import QueryInfo, StoredCandidate, WorkloadInfo
from querycompass.evaluation.session import set_session
from querycompass.labels import prewarm
from querycompass.labels.measure import measure_query
from querycompass.labels.run import (
    Settings,
    build_index,
    burn_in,
    drop_index,
    timeout_ms,
)

log = logging.getLogger(__name__)
SLOWER = 1.10  # protocol section 6: a regression is slower by more than 10%


@dataclass
class SetMeasurement:
    candidate_ids: tuple[int, ...]
    index_bytes: dict[int, int] = field(
        default_factory=dict
    )  # real size of each built index
    build_ms: dict[int, float] = field(default_factory=dict)
    without_ms: dict[int, float | None] = field(
        default_factory=dict
    )  # query_id -> median
    with_ms: dict[int, float | None] = field(default_factory=dict)
    without_read: dict[int, int | None] = field(
        default_factory=dict
    )  # query_id -> shared blocks read from disk in the median run
    with_read: dict[int, int | None] = field(default_factory=dict)


def time_queries(
    conn: psycopg.Connection,
    queries: list[QueryInfo],
    settings: Settings,
    reads: dict[int, int | None] | None = None,
) -> dict[int, float | None]:
    """Median latency per query in ms; None when it failed or hit the statement timeout.

    If `reads` is given, the shared blocks read from disk in each median run are put in it.
    """
    out: dict[int, float | None] = {}
    for query in queries:
        if reads is not None:
            reads[query.query_id] = None
        try:
            timing = measure_query(conn, query.text, settings.repeats)
            out[query.query_id] = timing.median_ms
            if reads is not None:
                reads[query.query_id] = timing.shared_read
        except psycopg.errors.QueryCanceled:
            out[query.query_id] = None
        except (psycopg.Error, ValueError) as exc:
            log.warning(
                "query %s could not be timed: %s", query.query_id, str(exc)[:80]
            )
            out[query.query_id] = None
    return out


def measure_set(
    conn: psycopg.Connection,
    workload: WorkloadInfo,
    chosen: list[StoredCandidate],
    settings: Settings,
) -> SetMeasurement:
    """Call inside timing_session. Builds and always drops the chosen indexes."""
    result = SetMeasurement(tuple(c.candidate_id for c in chosen))
    queries = workload.queries
    if settings.prewarm:
        prewarm.prewarm_schema(conn, workload.schema)
    burn_in(conn, queries[0].text, settings.burn_in_s)
    result.without_ms = time_queries(conn, queries, settings, result.without_read)
    try:
        for stored in chosen:
            ms, size = build_index(conn, workload.schema, stored)
            result.build_ms[stored.candidate_id] = ms
            result.index_bytes[stored.candidate_id] = size
        set_session(
            conn, "statement_timeout", timeout_ms(settings)
        )  # build_index clears it
        if settings.prewarm:
            prewarm.prewarm_schema(conn, workload.schema)  # now with the new indexes
        if chosen:
            burn_in(conn, queries[0].text, settings.burn_in_s)
        result.with_ms = time_queries(conn, queries, settings, result.with_read)
    finally:
        for stored in chosen:
            drop_index(conn, workload.schema, stored.candidate_id)
    return result


def summarise(
    result: SetMeasurement, queries: list[QueryInfo], threshold: float = SLOWER
) -> dict:
    """Totals and regression counts from per-query medians. Pure arithmetic."""
    chosen = set(result.candidate_ids)
    both = {
        q.query_id: (result.without_ms[q.query_id], result.with_ms[q.query_id])
        for q in queries
        if result.without_ms.get(q.query_id) is not None
        and result.with_ms.get(q.query_id) is not None
    }
    affected = {
        q.query_id
        for q in queries
        if any(c.candidate_id in chosen for c in q.applicable)
    } & set(both)
    without = sum(w for w, _ in both.values())
    with_set = sum(v for _, v in both.values())
    slower = {qid for qid, (w, v) in both.items() if v > threshold * w}
    return {
        "queries_measured": len(both),
        "queries_failed": len(queries) - len(both),
        "workload_ms_without": without,
        "workload_ms_with": with_set,
        "workload_speedup": without / with_set if with_set else float("nan"),
        "affected_queries": len(affected),
        "affected_slower_10pct": len(slower & affected),
        "affected_slower_10pct_share": (len(slower & affected) / len(affected))
        if affected
        else float("nan"),
        "queries_slower_10pct": len(slower),
        "index_mb": sum(result.index_bytes.values()) / 2**20,
        "n_indexes": len(chosen),
    }
