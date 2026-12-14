"""Check that EXPLAIN (ANALYZE) timing agrees with plain client-side timing (protocol section 4).

The labels use the "Execution Time" of EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON). That number leaves
out planning and sending the rows to the client, and it includes the cost of timing every plan node.
This check times a sample of labelled queries both ways, in the same session as the label run:

  - explain: Execution Time (and, separately, Planning Time) from measure.explain_analyze;
  - client: wall-clock time in Python around sending the plain query and fetching every row.

Per query: one discarded warm-up of each kind, then `repeats` rounds; each round runs both, and the
order alternates between rounds, so slow drift of the machine hits both alike. Medians are kept.
Read-only: nothing is built, and only plain SELECTs are run (measure.check_read_only).
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable

import numpy as np
import psycopg
from psycopg import sql

from querycompass.labels import measure
from querycompass.model import metrics

LABELLED_QUERIES = """
SELECT DISTINCT e.query_id FROM qc.experiment e
JOIN qc.query q ON q.query_id = e.query_id
WHERE q.workload_id = %s AND e.status = 'ok'
ORDER BY 1
"""


COLUMNS = (
    "explain_exec_ms",
    "explain_planning_ms",
    "client_ms",
    "client_over_exec",
    "client_minus_exec_ms",
    "client_over_exec_plus_planning",
)


def sample_ids(ids: list[int], n: int, seed: int) -> list[int]:
    """A seeded sample of n ids (all of them if there are fewer), sorted. Pure."""
    ids = sorted(ids)
    if len(ids) <= n:
        return ids
    return sorted(random.Random(seed).sample(ids, n))


def planning_ms(plan: list) -> float:
    return float(plan[0].get("Planning Time", float("nan")))


def client_ms(conn: psycopg.Connection, text: str, clock=time.perf_counter) -> float:
    """Wall-clock ms to send the query and fetch every row."""
    measure.check_read_only(text)
    statement = sql.SQL(text.strip().rstrip(";"))
    start = clock()
    conn.execute(statement).fetchall()
    return (clock() - start) * 1000.0


def time_both(
    conn: psycopg.Connection,
    text: str,
    repeats: int,
    explain: Callable = measure.explain_analyze,
    client: Callable = client_ms,
) -> dict:
    """Medians of both methods for one query."""
    explain(conn, text)  # warm-ups, thrown away
    client(conn, text)
    exec_ms, plan_ms, client_runs = [], [], []
    for i in range(repeats):
        order = ("explain", "client") if i % 2 == 0 else ("client", "explain")
        for kind in order:
            if kind == "explain":
                run = explain(conn, text)
                exec_ms.append(run.ms)
                plan_ms.append(planning_ms(run.plan))
            else:
                client_runs.append(client(conn, text))
    e, p, c = (statistics.median(x) for x in (exec_ms, plan_ms, client_runs))
    return {
        "explain_exec_ms": e,
        "explain_planning_ms": p,
        "client_ms": c,
        "client_over_exec": c / e,
        "client_minus_exec_ms": c - e,
        "client_over_exec_plus_planning": c / (e + p),
    }


def summarise(rows: list[dict]) -> dict:
    """Agreement over the measured queries. Pure."""
    ok = [r for r in rows if r.get("client_ms") is not None]
    if not ok:
        return {"queries": 0}
    ratio = np.array([r["client_over_exec"] for r in ok])
    ratio_p = np.array([r["client_over_exec_plus_planning"] for r in ok])
    diff = np.array([r["client_minus_exec_ms"] for r in ok])
    return {
        "queries": len(ok),
        "failed": len(rows) - len(ok),
        "median_client_over_exec": float(np.median(ratio)),
        "min_client_over_exec": float(ratio.min()),
        "max_client_over_exec": float(ratio.max()),
        "median_client_over_exec_plus_planning": float(np.median(ratio_p)),
        "median_client_minus_exec_ms": float(np.median(diff)),
        "spearman_exec_vs_client": metrics.spearman(
            np.array([r["explain_exec_ms"] for r in ok]),
            np.array([r["client_ms"] for r in ok]),
        ),
    }
