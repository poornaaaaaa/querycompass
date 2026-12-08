"""Run the two baselines on a workload and store their rankings.

What it does, in order:
  1. reads the workload's queries and the candidates stored for it (run
     `uv run python -m querycompass.candidates --workload <name>` first);
  2. what-if: for each query and each candidate that applies to it, HypoPG creates a hypothetical
     index, EXPLAIN gives the estimated cost, and the benefit is cost without minus cost with.
     Nothing is built; hypothetical indexes live only in this session and are reset after each one;
  3. heuristic: ranks candidates by how many queries use their leading column;
  4. writes data/baselines/<workload>__<algorithm>.json and stores the rankings in
     qc.baseline_score, with one qc.model_version row per baseline saying who produced them.

Usage:
    uv run python scripts/run_baselines.py --workload tpch_templates_seed42
    uv run python scripts/run_baselines.py --workload <name> --baseline heuristic
    uv run python scripts/run_baselines.py --workload <name> --dry-run   # writes nothing

Needs the hypopg extension in the database (run once: CREATE EXTENSION hypopg;).
Writes only to the qc tables and data/baselines/. Re-running replaces the earlier rankings.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psycopg

from querycompass.baselines.run import run_baselines
from querycompass.baselines.whatif import HypoPGMissing
from querycompass.migrate import MigrationError, connection_kwargs

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the what-if and heuristic baselines."
    )
    parser.add_argument(
        "--workload", required=True, help="workload name stored in qc.workload"
    )
    parser.add_argument(
        "--baseline",
        choices=["whatif", "heuristic", "both"],
        default="both",
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--seed", type=int, default=42, help="recorded in model_version"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=PROJECT_ROOT / "data" / "baselines"
    )
    parser.add_argument(
        "--no-plans",
        action="store_true",
        help="do not keep the what-if plans in qc.plan_capture",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compute and print the rankings; write nothing to the database or to disk",
    )
    args = parser.parse_args(argv)
    which = ("whatif", "heuristic") if args.baseline == "both" else (args.baseline,)

    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            summaries = run_baselines(
                conn,
                args.workload,
                which,
                seed=args.seed,
                out_dir=args.out_dir,
                store_results=not args.dry_run,
                store_plans=not args.no_plans,
            )
    except psycopg.errors.UndefinedTable:
        print(
            "ERROR: qc tables are missing. Run: uv run python -m querycompass.migrate",
            file=sys.stderr,
        )
        return 1
    except (HypoPGMissing, MigrationError, psycopg.OperationalError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for summary in summaries:
        print(
            f"{summary.algorithm}: {summary.queries} queries, {summary.pairs} (query, candidate) scores"
        )
        print(f"  candidates in the workload ranking: {summary.candidates_ranked}")
        for line in summary.top:
            print(f"    {line}")
        if args.dry_run:
            print("  dry run: nothing stored")
        else:
            print(
                f"  stored: model_version {summary.model_version_id}, {summary.rows_stored} "
                f"baseline_score rows, {summary.plans_stored} hypothetical plans"
            )
            print(f"  results file: {summary.results_file}")
        for warning, count in summary.warnings.most_common():
            print(f"  warning x{count}: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
