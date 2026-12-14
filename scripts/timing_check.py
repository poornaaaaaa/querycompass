"""Time a seeded sample of labelled queries with EXPLAIN (ANALYZE) and from the client (issue #4).

Protocol section 4 asks for this check. Read-only: no index is built and only SELECTs are run. It
takes the label run's advisory lock (timing_session), so it never overlaps a label, evaluation or
verifier run on the same workload. See src/querycompass/labels/timing_check.py for the method.

Usage:
    uv run python scripts/timing_check.py --dbname querycompass_sf1 \
        --workloads tpch_templates_seed42,synthetic_skew_seed42 \
        --out docs/results_sf1/timing_check.csv
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import psycopg

from querycompass.baselines.common import load_workload
from querycompass.evaluation import report
from querycompass.evaluation.session import timing_session
from querycompass.labels import timing_check
from querycompass.labels.measure import QueryNotMeasurable
from querycompass.labels.run import Settings
from querycompass.migrate import MigrationError, connection_kwargs

log = logging.getLogger("querycompass.timing_check")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workloads", required=True, help="comma-separated names")
    parser.add_argument("--per-workload", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--statement-timeout-s", type=float, default=60.0)
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--out", type=Path, required=True, help="CSV, one row per query"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S"
    )
    settings = Settings(
        args.repeats, args.statement_timeout_s, args.seed, burn_in_s=0.0
    )
    rows: list[dict] = []
    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            for name in args.workloads.split(","):
                workload = load_workload(conn, name)
                labelled = [r[0] for r in conn.execute(
                    timing_check.LABELLED_QUERIES, (workload.workload_id,))]  # fmt: skip
                chosen = set(
                    timing_check.sample_ids(labelled, args.per_workload, args.seed)
                )
                queries = [q for q in workload.queries if q.query_id in chosen]
                with timing_session(conn, workload, settings):
                    for q in queries:
                        row = {"workload": name, "query_id": q.query_id}
                        row |= dict.fromkeys(timing_check.COLUMNS)
                        try:
                            row |= timing_check.time_both(conn, q.text, args.repeats)
                        except (psycopg.Error, QueryNotMeasurable) as exc:
                            log.warning(
                                "query %s failed: %s", q.query_id, str(exc)[:80]
                            )
                        rows.append(row)
                        log.info("%s query %s: %s", name, q.query_id, _short(row))
    except (ValueError, MigrationError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        print(f"ERROR: cannot reach the database: {exc}", file=sys.stderr)
        return 1
    report.write_dicts(rows, args.out)
    print(f"wrote {args.out}")
    for name in args.workloads.split(","):
        summary = timing_check.summarise([r for r in rows if r["workload"] == name])
        print(name, {k: _round(v) for k, v in summary.items()})
    print("all", {k: _round(v) for k, v in timing_check.summarise(rows).items()})
    return 0


def _round(v):
    return round(v, 3) if isinstance(v, float) and not math.isnan(v) else v


def _short(row: dict) -> str:
    if row["client_ms"] is None:
        return "failed"
    return f"explain {row['explain_exec_ms']:.1f} ms, client {row['client_ms']:.1f} ms"


if __name__ == "__main__":
    raise SystemExit(main())
