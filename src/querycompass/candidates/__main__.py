"""Command line entry point: uv run python -m querycompass.candidates --workload <name>

Reads the queries of a workload recorded in qc, extracts the columns they use, generates B-tree
candidates and stores them in qc.candidate_index. No index is ever built.
"""

from __future__ import annotations

import argparse
import sys

import psycopg

from querycompass.candidates.store import generate_for_workload
from querycompass.migrate import MigrationError, connection_kwargs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate candidate indexes for a workload."
    )
    parser.add_argument(
        "--workload", required=True, help="name, e.g. tpch_templates_seed42"
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--no-explain",
        action="store_true",
        help="do not capture missing baseline plans; use the SQL text only for those queries",
    )
    parser.add_argument(
        "--no-prune-prefixes",
        action="store_true",
        help="keep prefix candidates (rule R4 off); duplicates and existing indexes still removed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be stored, store nothing",
    )
    args = parser.parse_args(argv)

    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            report = generate_for_workload(
                conn,
                args.workload,
                capture_plans=not args.no_explain,
                prune_prefixes=not args.no_prune_prefixes,
                store=not args.dry_run,
            )
    except psycopg.errors.UndefinedTable:
        print(
            "ERROR: qc tables are missing. Run: uv run python -m querycompass.migrate",
            file=sys.stderr,
        )
        return 1
    except (MigrationError, psycopg.OperationalError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"workload {report.workload}: {report.queries} queries")
    print(
        f"  with a baseline plan: {report.queries_with_plan} (captured now: {report.plans_captured})"
    )
    print(f"  candidates generated: {report.generated}")
    for width, count in report.by_width.items():
        print(f"    {width}-column: {count}")
    if args.dry_run:
        print("  dry run: nothing stored")
    else:
        print(f"  stored: {report.inserted} new, {report.already_stored} already there")
    for warning, count in report.warnings.most_common():
        print(f"  warning x{count}: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
