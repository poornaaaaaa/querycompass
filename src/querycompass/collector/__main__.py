"""Command line entry point: uv run python -m querycompass.collector"""

from __future__ import annotations

import argparse
import sys

import psycopg

from querycompass.collector import core
from querycompass.migrate import MigrationError, connection_kwargs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect queries, snapshots and baseline plans from pg_stat_statements into qc."
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--workload", default="tpch", help="workload name (default tpch)"
    )
    parser.add_argument(
        "--scale-factor", type=float, default=0.1, help="data scale (default 0.1)"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="seed stored with a new workload row"
    )
    args = parser.parse_args(argv)

    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            workload_id = core.get_or_create_workload(
                conn, args.workload, args.scale_factor, args.seed
            )
            statements = core.read_statements(conn)
            report = core.collect(
                conn,
                workload_id,
                statements,
                lambda text: core.explain_json(conn, text),
            )
            counts = core.table_counts(conn)
    except psycopg.errors.UndefinedTable:
        print(
            "ERROR: qc tables are missing. Run: uv run python -m querycompass.migrate",
            file=sys.stderr,
        )
        return 1
    except (MigrationError, psycopg.OperationalError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"statements read:     {report.statements_seen}")
    print(f"  skipped (not a workload SELECT): {report.statements_skipped}")
    print(
        f"queries added:       {report.queries_inserted} (already stored: {report.queries_existing})"
    )
    print(
        f"snapshots added:     {report.snapshots_inserted} (unchanged: {report.snapshots_unchanged})"
    )
    print(
        f"plans added:         {report.plans_inserted} (already stored: {report.plans_existing})"
    )
    if report.plans_failed:
        print(f"plans FAILED:        {report.plans_failed}")
        for line in report.failures:
            print(f"  {line}")
    print("\nRows now in qc:")
    for table, count in counts.items():
        print(f"  {table:<14} {count:>8,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
