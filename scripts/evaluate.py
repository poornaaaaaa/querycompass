"""Evaluate what-if, heuristic and learned recommendations on both held-out workloads.

What it does, in order (each direction = train on one workload, test on the other):
  1. trains the learned model on the training workload only, and the ablation (the same model
     without the what-if feature group);
  2. scores every labelled pair of the held-out workload with all methods: Spearman and precision@k;
  3. for each storage budget (10% of the database, and 25% as a sensitivity check) every method picks
     an index set; each distinct set is BUILT for real, every workload query is timed with and without
     it (end-to-end latency), and INSERT/UPDATE/DELETE batches are timed on scratch copies of the
     indexed tables with and without the set (write overhead);
  4. regression rates, error analysis tables, the results table and the figures.

It changes the dev database only by building and dropping indexes named qc_label_<id> and by creating
and dropping the scratch schema qc_overhead. It never recommends or applies anything.
It takes the same advisory lock as the label run, so run it when the machine is otherwise idle.

Usage:
    uv run python scripts/evaluate.py --workload-a tpch_templates_seed42 \
        --workload-b synthetic_skew_seed42 --statement-timeout-s 60
    ... --dry-run     # ranking metrics and the chosen sets only; nothing is built or timed

Writes docs/results/results.csv, figures (png) and the error-analysis tables, and
data/evaluation/ (raw per-query timings of every measured set).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import psycopg

from querycompass.evaluation import figures, report, selection
from querycompass.evaluation.run import (
    error_analysis,
    evaluate_direction,
    pair_rows,
    prepare_direction,
)
from querycompass.labels import prewarm
from querycompass.labels.run import Settings
from querycompass.migrate import PROJECT_ROOT, MigrationError, connection_kwargs
from querycompass.model import metrics, train
from querycompass.model.data import DataError


def default_dir(base: Path, selector: str) -> Path:
    """The frozen rank_fill results keep their folder; another selector never overwrites them."""
    return base if selector == selection.RANK_FILL else base / selector


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workload-a", required=True)
    parser.add_argument("--workload-b", required=True)
    parser.add_argument(
        "--statement-timeout-s", type=float, required=True,
        help="per-query limit while timing (the protocol leaves it open, so it must be chosen)",
    )  # fmt: skip
    parser.add_argument(
        "--budgets", default="10,25", help="storage budgets, %% of database size"
    )
    parser.add_argument("--repeats", type=int, choices=(5, 11), default=5)
    parser.add_argument(
        "--batch-rows", type=int, default=5000, help="rows per write-overhead batch"
    )
    parser.add_argument("--good-speedup", type=float, default=metrics.GOOD_SPEEDUP)
    parser.add_argument("--seed", type=int, default=train.MASTER_SEED)
    parser.add_argument("--burn-in-s", type=float, default=2.0)
    parser.add_argument(
        "--prewarm",
        action="store_true",
        help="load the workload's schema into shared_buffers before every timed pass "
        "(labels/prewarm.py); stops at once if shared_buffers is too small",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="default docs/results, or docs/results/interaction_greedy with that selector",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="default data/evaluation (per selector)",
    )
    parser.add_argument(
        "--selector",
        choices=selection.SELECTORS,
        default=selection.RANK_FILL,
        help="rank_fill (the frozen protocol) or interaction_greedy (secondary analysis)",
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--dry-run", action="store_true", help="no building, timing or writing"
    )
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir or default_dir(
        PROJECT_ROOT / "docs" / "results", args.selector
    )
    args.raw_dir = args.raw_dir or default_dir(
        PROJECT_ROOT / "data" / "evaluation", args.selector
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    budgets = tuple(float(b) for b in args.budgets.split(","))
    settings = Settings(
        args.repeats,
        args.statement_timeout_s,
        args.seed,
        burn_in_s=args.burn_in_s,
        prewarm=args.prewarm,
    )
    if args.prewarm and not args.dry_run:
        try:
            with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
                prewarm.preflight(
                    conn, [args.workload_a, args.workload_b], max(budgets)
                )
        except (prewarm.CacheTooSmall, ValueError, psycopg.Error) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
    start = time.monotonic()
    rows, pairs, per_query, templates, paired, examples, raw = (
        [],
        [],
        [],
        [],
        [],
        [],
        {},
    )
    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            for train_name, test_name in (
                (args.workload_a, args.workload_b),
                (args.workload_b, args.workload_a),
            ):
                d = prepare_direction(
                    conn,
                    train_name,
                    test_name,
                    seed=args.seed,
                    threshold=args.good_speedup,
                )
                direction_rows, direction_raw = evaluate_direction(
                    conn,
                    d,
                    budgets,
                    settings,
                    args.good_speedup,
                    args.batch_rows,
                    args.dry_run,
                    args.selector,
                )
                rows += direction_rows
                raw[d.label] = direction_raw
                pairs += pair_rows(d)
                pq, tpl, pr, ex = error_analysis(d, args.good_speedup)
                per_query += [{"direction": d.label, **r} for r in pq]
                templates += [{"direction": d.label, **r} for r in tpl]
                paired += pr
                examples += ex
    except (DataError, ValueError, MigrationError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        print(f"ERROR: cannot reach the database: {exc}", file=sys.stderr)
        return 1
    print_summary(rows)
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out = args.out_dir
    # Save everything measured BEFORE building any table, so a problem in a table can never lose a run.
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    (args.raw_dir / "endtoend_raw.json").write_text(json.dumps(raw, indent=1) + "\n")
    (args.raw_dir / "result_rows.json").write_text(
        json.dumps(rows, indent=1, default=str) + "\n"
    )
    report.write_results(rows, out / "results.csv")
    report.write_dicts(pairs, out / "pair_scores.csv")
    report.write_dicts(per_query, out / "per_query.csv")
    report.write_dicts(templates, out / "error_by_template.csv")
    report.write_dicts(paired, out / "paired_differences.csv")
    report.write_dicts(examples, out / "error_examples.csv")
    written = figures.make_all(out / "results.csv", out / "pair_scores.csv", out)
    print(
        f"wrote {out / 'results.csv'} and {len(written)} figures in {out} ({time.monotonic() - start:.0f}s)"
    )
    return 0


def print_summary(rows: list[dict]) -> None:
    print(
        f"\n{'direction':58s}{'method':40s}{'bud%':>5s}{'n':>3s}{'spearman':>9s}{'speedup':>9s}"
    )
    for r in rows:
        print(
            f"{r['direction']:58s}{r['method']:40s}{r.get('budget_pct', ''):>5}"
            f"{r.get('n_indexes', ''):>3}{_f(r.get('spearman')):>9s}{_f(r.get('workload_speedup')):>9s}"
        )


def _f(value) -> str:
    return "" if value is None or math.isnan(value) else f"{value:.3f}"


if __name__ == "__main__":
    raise SystemExit(main())
