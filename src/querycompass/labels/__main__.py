"""Command line entry point for label generation.

    uv run python -m querycompass.labels --workload <name> --statement-timeout-s 60 --limit 5
    uv run python -m querycompass.labels --workload <name> --statement-timeout-s 60

Builds each candidate index for real (named qc_label_<id>), measures the affected queries, drops
the index and stores one qc.experiment row per query and index. Rerun the same command after a stop
and it carries on where it stopped. See querycompass/labels/run.py for the details and
docs/evaluation_protocol.md sections 3 and 4 for the method.
"""

from __future__ import annotations

import argparse
import logging
import sys

import psycopg

from querycompass.labels.run import LabelReport, Settings, run_labels
from querycompass.migrate import MigrationError, connection_kwargs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure the real benefit of candidate indexes (the labels)."
    )
    parser.add_argument(
        "--workload", required=True, help="workload name in qc.workload"
    )
    parser.add_argument(
        "--statement-timeout-s",
        type=float,
        required=True,
        help="seconds a timed query may run; the protocol leaves this value open ([FILL]), "
        "so it has no default",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        choices=[5, 11],
        default=5,
        help="timed runs per measurement: 5 at SF 0.1 (default), 11 only for the final SF 1 re-check",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="work on at most this many candidates that still have experiments to do",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="recorded in each experiment row"
    )
    parser.add_argument(
        "--run-no",
        type=int,
        default=1,
        help="experiment.run_no; use 2, 3, ... to measure every pair again",
    )
    parser.add_argument(
        "--burn-in-s",
        type=float,
        default=2.0,
        help="seconds of throw-away runs before measuring, so the machine is at full speed "
        "(default 2; 0 = none)",
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only count what is left to do; builds, measures and writes nothing",
    )
    return parser


def print_report(report: LabelReport) -> None:
    print(f"workload {report.workload}")
    print(f"  candidates with experiments still to do: {report.candidates_total}")
    print(f"  selected for this run: {report.candidates_selected}")
    print(f"  experiments pending in them: {report.pairs_pending}")
    print(f"  experiments already stored (skipped): {report.pairs_skipped}")
    if report.dry_run:
        print("  dry run: nothing was built, measured or written")
        return
    print(f"  candidates finished: {report.candidates_done}")
    print(
        "  stored this run: "
        + ", ".join(f"{count} {status}" for status, count in report.stored.items())
    )
    print(f"  measured plans that did not use the new index: {report.index_not_used}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit is not None and args.limit < 1:
        print("ERROR: --limit must be at least 1", file=sys.stderr)
        return 2
    if args.statement_timeout_s <= 0:
        print("ERROR: --statement-timeout-s must be positive", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    settings = Settings(
        repeats=args.repeats,
        statement_timeout_s=args.statement_timeout_s,
        seed=args.seed,
        run_no=args.run_no,
        burn_in_s=args.burn_in_s,
    )
    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            report = run_labels(
                conn, args.workload, settings, limit=args.limit, dry_run=args.dry_run
            )
    except KeyboardInterrupt:
        print(
            "\nStopped. Indexes were dropped and finished experiments are saved. "
            "Run the same command again to continue.",
            file=sys.stderr,
        )
        return 130
    except psycopg.errors.UndefinedTable:
        print(
            "ERROR: qc tables are missing. Run: uv run python -m querycompass.migrate",
            file=sys.stderr,
        )
        return 1
    except (MigrationError, psycopg.OperationalError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
