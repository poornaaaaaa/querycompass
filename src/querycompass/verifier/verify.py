"""Verify a recommended index set on a database clone and gate it.

Steps (nothing here touches the source database, which only has to be idle for the copy):
  1. Confidence gate. Each recommended index gets a confidence (confidence.py). Below the threshold
     it is rejected, and if none is left no clone is made.
  2. Clone the database (clone.py). On the clone only, repeat until no query regresses:
       - time the affected queries (those some surviving index applies to) without the set,
       - build the surviving indexes (named qc_rec_<id>, the names the rollback scripts use) and ANALYZE,
       - time the same queries again with the protocol's method (one discarded warm-up run, then the
         protocol's repeats, median),
       - a query REGRESSED if its median is more than `tolerance` slower AND every timed run with the
         set is slower than every run without it (so timing noise on tiny queries is not a regression),
       - for each regressed query reject the indexes its plan used (all applicable ones if the plan
         used none, or the run timed out), drop the set, and go round again without them.
  3. Compare measured with predicted benefit for the final set: per index and per query.
  4. Run every shown index's rollback script on the clone and check the clone's index list is back to
     what it was before.
  5. Drop the clone (always, also after an error).
An index is shown (status 'verified') only if it passed both gates.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np
import psycopg
from psycopg import sql

from querycompass.baselines.common import QueryInfo, StoredCandidate, WorkloadInfo
from querycompass.evaluation.session import timing_session
from querycompass.labels import prewarm
from querycompass.labels.measure import Timing, measure_query, plan_uses_index
from querycompass.labels.run import Settings
from querycompass.model import metrics
from querycompass.verifier import clone, confidence, rollback

log = logging.getLogger(__name__)
CONFIDENCE_THRESHOLD = 0.80  # fixed in advance, not tuned on any test workload
TOLERANCE = 0.10  # protocol section 6: a regression is slower by more than 10%


@dataclass(frozen=True)
class Proposal:
    """One recommended index and what the model predicted for the queries it applies to."""

    candidate: StoredCandidate
    predicted: dict[
        int, tuple[float, float]
    ]  # query_id -> (mean log speedup, ensemble spread)
    weights: dict[int, float]  # query_id -> plan cost, the weight of that query


@dataclass
class Verdict:
    candidate_id: int
    label: str
    confidence: float
    predicted_speedup: float
    status: str = "verified"  # verified | rejected
    reason: str = ""
    measured_speedup: float | None = (
        None  # total latency without / with, over its queries
    )
    affected_queries: int = 0
    worst_query_ratio: float | None = None  # slowest query: latency with / without

    @property
    def shown(self) -> bool:
        return self.status == "verified"


@dataclass
class Verification:
    verdicts: list[Verdict]
    rounds: int = 0
    comparison: list[dict] = field(
        default_factory=list
    )  # one row per affected query, final set
    summary: dict = field(default_factory=dict)
    rollback_checked: bool | None = (
        None  # None: nothing was applied, so nothing to roll back
    )
    clone_name: str | None = None
    confidence_threshold: float = CONFIDENCE_THRESHOLD
    tolerance: float = TOLERANCE

    @property
    def shown(self) -> list[int]:
        return [v.candidate_id for v in self.verdicts if v.shown]

    @property
    def rejected_by_confidence(self) -> int:
        return sum(1 for v in self.verdicts if v.reason.startswith("confidence"))

    @property
    def rejected_by_measurement(self) -> int:
        return sum(1 for v in self.verdicts if v.reason.startswith("measured"))


# ---------- pure decisions ----------


def regressed(
    without: Timing | None, with_set: Timing | None, tolerance: float
) -> bool:
    """True if the query got slower than the tolerance, beyond timing noise.

    A timeout with the set (when it ran without) is a regression. A query that could not be timed
    without the set cannot be judged and is not counted.
    """
    if without is None:
        return False
    if with_set is None:
        return True
    slower = with_set.median_ms > (1.0 + tolerance) * without.median_ms
    separated = min(with_set.times_ms) > max(without.times_ms)
    return slower and separated


def offenders(plan: list | None, chosen: list[int], applicable: set[int]) -> list[int]:
    """Indexes to blame for a regressed query: those its plan used, else all applicable ones."""
    if plan is not None:
        used = [c for c in chosen if plan_uses_index(plan, rollback.index_name(c))]
        if used:
            return used
    return [c for c in chosen if c in applicable]


def compare(
    proposals: dict[int, Proposal],
    queries: dict[int, QueryInfo],
    final: list[int],
    without: dict[int, Timing | None],
    with_set: dict[int, Timing | None],
) -> tuple[list[dict], dict]:
    """Predicted vs measured speedup per affected query and for the set as a whole."""
    rows = []
    for qid in queries:
        mine = [c for c in final if qid in proposals[c].predicted]
        w, v = without.get(qid), with_set.get(qid)
        if not mine or w is None or v is None:
            continue
        best = max(mine, key=lambda c: proposals[c].predicted[qid][0])
        predicted = math.exp(proposals[best].predicted[qid][0])
        rows.append(
            {
                "query_id": qid,
                "predicted_speedup": predicted,
                "measured_speedup": w.median_ms / v.median_ms,
                "without_ms": w.median_ms,
                "with_ms": v.median_ms,
                "best_predicted_index": best,
                "weight": proposals[best].weights[qid],
            }
        )
    if not rows:
        return rows, {"queries": 0}
    pred = np.array([r["predicted_speedup"] for r in rows])
    meas = np.array([r["measured_speedup"] for r in rows])
    weight = np.array([r["weight"] for r in rows])
    log_error = np.abs(np.log(pred) - np.log(meas))
    summary = {
        "queries": len(rows),
        "mean_abs_log_error": float(log_error.mean()),
        "median_abs_log_error": float(np.median(log_error)),
        "direction_agreement": float(np.mean((pred > 1.0) == (meas > 1.0))),
        "spearman": metrics.spearman(pred, meas),
        "predicted_total_speedup": float(weight.sum() / (weight / pred).sum()),
        "measured_total_speedup": float(
            sum(r["without_ms"] for r in rows) / sum(r["with_ms"] for r in rows)
        ),
    }
    return rows, summary


# ---------- on the clone ----------


def time_all(
    conn: psycopg.Connection, queries: list[QueryInfo], settings: Settings
) -> dict[int, Timing | None]:
    out: dict[int, Timing | None] = {}
    for query in queries:
        try:
            out[query.query_id] = measure_query(conn, query.text, settings.repeats)
        except psycopg.errors.QueryCanceled:
            out[query.query_id] = None
        except (psycopg.Error, ValueError) as exc:
            log.warning(
                "query %s could not be timed: %s", query.query_id, str(exc)[:80]
            )
            out[query.query_id] = None
    return out


def build_set(
    conn: psycopg.Connection, schema: str, chosen: list[StoredCandidate]
) -> None:
    for stored in chosen:
        conn.execute(rollback.create_statement(schema, stored))
    for table in sorted({s.table for s in chosen}):
        conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(schema, table)))


def drop_set(
    conn: psycopg.Connection, schema: str, chosen: list[StoredCandidate]
) -> None:
    for stored in chosen:
        conn.execute(
            sql.SQL("DROP INDEX IF EXISTS {}").format(
                sql.Identifier(schema, rollback.index_name(stored.candidate_id))
            )
        )


def verify_set(
    proposals: list[Proposal],
    workload: WorkloadInfo,
    source_db: str,
    settings: Settings,
    residual_sd: float,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    tolerance: float = TOLERANCE,
) -> Verification:
    """Gate and verify a recommended set. `source_db` must be idle when a clone is needed."""
    by_id = {p.candidate.candidate_id: p for p in proposals}
    verdicts = {}
    for p in proposals:
        cid = p.candidate.candidate_id
        conf = confidence.index_confidence(
            p.predicted, p.weights, residual_sd, tolerance
        )
        verdicts[cid] = Verdict(
            cid, str(p.candidate), conf, confidence.predicted_speedup(p.predicted, p.weights),
            affected_queries=len(p.predicted),
        )  # fmt: skip
        if not conf >= confidence_threshold:
            verdicts[cid].status = "rejected"
            verdicts[
                cid
            ].reason = f"confidence {conf:.2f} is below the threshold {confidence_threshold:.2f}"
    result = Verification(
        list(verdicts.values()),
        confidence_threshold=confidence_threshold,
        tolerance=tolerance,
    )
    alive = [c for c, v in verdicts.items() if v.shown]
    if not alive:
        return result  # nothing to measure, so no clone

    queries = {q.query_id: q for q in workload.queries}
    with clone.database_clone(source_db) as name:
        result.clone_name = name
        from querycompass.migrate import (
            connection_kwargs,  # local: keeps the module importable without a server
        )

        with (
            psycopg.connect(**connection_kwargs(name)) as conn,
            timing_session(conn, workload, settings),
        ):
            before = rollback.index_names(conn, workload.schema)
            final_without: dict[int, Timing | None] = {}
            final_with: dict[int, Timing | None] = {}
            while alive:
                result.rounds += 1
                chosen = [by_id[c].candidate for c in alive]
                applicable = {c: {q for q in by_id[c].predicted} for c in alive}
                affected = [
                    q
                    for qid, q in queries.items()
                    if any(qid in applicable[c] for c in alive)
                ]
                if settings.prewarm:
                    prewarm.prewarm_schema(conn, workload.schema)
                final_without = time_all(conn, affected, settings)
                build_set(conn, workload.schema, chosen)
                try:
                    if settings.prewarm:  # the clone's schema, now with the new indexes
                        prewarm.prewarm_schema(conn, workload.schema)
                    final_with = time_all(conn, affected, settings)
                    bad = {
                        q.query_id for q in affected
                        if regressed(final_without[q.query_id], final_with[q.query_id], tolerance)
                    }  # fmt: skip
                    blamed: dict[int, str] = {}
                    for qid in sorted(bad):
                        timing = final_with[qid]
                        owners = offenders(
                            timing.plan if timing else None,
                            alive,
                            {c for c in alive if qid in applicable[c]},
                        )
                        slower = (
                            (timing.median_ms / final_without[qid].median_ms - 1) * 100
                            if timing
                            else math.inf
                        )
                        for c in owners:
                            blamed.setdefault(
                                c,
                                f"measured: query {qid} became {slower:.0f}% slower with the set",
                            )
                    if bad:
                        _record(
                            verdicts,
                            alive,
                            final_without,
                            final_with,
                            applicable,
                        )
                    if (
                        not blamed and bad
                    ):  # a regression nobody can be blamed for: be conservative
                        for c in alive:
                            blamed[c] = (
                                "measured: a query regressed and no index could be blamed"
                            )
                finally:
                    drop_set(conn, workload.schema, chosen)
                if not bad:
                    break
                for c, why in blamed.items():
                    verdicts[c].status, verdicts[c].reason = "rejected", why
                alive = [c for c in alive if c not in blamed]
            if alive:
                _record(
                    verdicts,
                    alive,
                    final_without,
                    final_with,
                    {c: set(by_id[c].predicted) for c in alive},
                )
                for c in list(alive):
                    if (
                        verdicts[c].measured_speedup is None
                    ):  # a shown index must have been measured
                        verdicts[c].status = "rejected"
                        verdicts[
                            c
                        ].reason = "measured: none of its queries could be timed"
                        alive.remove(c)
            if alive:
                chosen = [by_id[c].candidate for c in alive]
                result.comparison, result.summary = compare(
                    by_id, queries, alive, final_without, final_with
                )
                result.rollback_checked = _check_rollback(
                    conn, workload, chosen, before
                )
    return result


def _record(verdicts, alive, without, with_set, applicable) -> None:
    """Measured speedup and worst-query ratio of each index over the queries it applies to."""
    for c in alive:
        mine = [
            q
            for q in applicable[c]
            if without.get(q) is not None and with_set.get(q) is not None
        ]
        verdicts[c].measured_speedup = verdicts[c].worst_query_ratio = None
        if not mine:
            continue
        verdicts[c].measured_speedup = sum(without[q].median_ms for q in mine) / sum(
            with_set[q].median_ms for q in mine
        )
        verdicts[c].worst_query_ratio = max(
            with_set[q].median_ms / without[q].median_ms for q in mine
        )


def _check_rollback(
    conn: psycopg.Connection,
    workload: WorkloadInfo,
    chosen: list[StoredCandidate],
    before: list[str],
) -> bool:
    """Apply the set again, run each rollback script, and see that the clone is as it was."""
    for stored in chosen:
        conn.execute(rollback.create_statement(workload.schema, stored))
    try:
        for stored in chosen:
            rollback.run_script(
                conn, rollback.rollback_script(conn, workload.schema, stored)
            )
        return rollback.index_names(conn, workload.schema) == before
    finally:
        drop_set(conn, workload.schema, chosen)
