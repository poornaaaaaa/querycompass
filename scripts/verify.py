"""Verify the learned model's recommendations on a database clone and measure the regression rate.

What it does, for each direction (train on one workload, recommend for the other) and each budget:
  1. trains the learned model on the training workload only and picks the index set it recommends;
  2. CONFIDENCE GATE: an index whose confidence is below the threshold is not shown;
  3. CLONE: CREATE DATABASE qc_clone_<random> TEMPLATE <your database>. The recommended indexes are
     built on the clone only, the affected queries are timed with and without them with the
     protocol's method, and any index that made a query more than the tolerance slower is rejected
     (then the rest is re-measured). Measured and predicted benefit are compared, and every rollback
     script is run on the clone to check it. The clone is dropped afterwards, also after an error;
  4. stores the recommendations (qc.recommendation, method learned and learned_verified) and writes
     one rollback script per recommendation to data/recommendations/<workload>/;
  5. BUILDS the shown set on the dev database, times the whole workload and the write batches like the
     other methods, and adds a "lightgbm_ensemble_verified" row to docs/results/results.csv next to
     the "lightgbm_ensemble" row (the same method without the verifier).

The source database must be IDLE during the copy: close psql sessions and other jobs first. The script
refuses to run (and never kills a connection) if another session is attached.

Usage:
    uv run python scripts/verify.py --workload-a tpch_templates_seed42 \
        --workload-b synthetic_skew_seed42 --statement-timeout-s 60
    ... --dry-run    # confidence gate only; no clone, nothing stored or built
Defaults fixed in advance, not tuned on a test workload: confidence threshold 0.80, tolerance 10%.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import psycopg

from querycompass.evaluation import figures, report, selection
from querycompass.labels import prewarm
from querycompass.labels.run import Settings
from querycompass.migrate import PROJECT_ROOT, MigrationError, connection_kwargs
from querycompass.model import metrics, train
from querycompass.model.data import DataError
from querycompass.verifier.clone import SourceBusy
from querycompass.verifier.run import verify_direction
from querycompass.verifier.store import recommendations_dir_for
from querycompass.verifier.verify import CONFIDENCE_THRESHOLD, TOLERANCE


def default_dir(base: Path, selector: str) -> Path:
    """The frozen rank_fill results keep their folder; another selector never overwrites them."""
    return base if selector == selection.RANK_FILL else base / selector


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workload-a", required=True)
    parser.add_argument("--workload-b", required=True)
    parser.add_argument("--statement-timeout-s", type=float, required=True)
    parser.add_argument(
        "--budgets", default="10,25", help="storage budgets, %% of database size"
    )
    parser.add_argument(
        "--confidence-threshold", type=float, default=CONFIDENCE_THRESHOLD
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=TOLERANCE,
        help="0.10 = 10%% slower is a regression",
    )
    parser.add_argument("--repeats", type=int, choices=(5, 11), default=5)
    parser.add_argument("--batch-rows", type=int, default=5000)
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
        "--recommendations-dir",
        type=Path,
        default=None,
        help="rollback scripts; default data/recommendations, or data/recommendations/<dbname> "
        "for a database other than querycompass",
    )
    parser.add_argument(
        "--selector",
        choices=selection.SELECTORS,
        default=selection.RANK_FILL,
        help="rank_fill (the frozen protocol) or interaction_greedy (secondary analysis)",
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir or default_dir(
        PROJECT_ROOT / "docs" / "results", args.selector
    )
    args.recommendations_dir = args.recommendations_dir or recommendations_dir_for(
        args.dbname, PROJECT_ROOT / "data" / "recommendations"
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
    rows, verdicts, comparison, summaries, sensitivity, stored = [], [], [], [], [], []
    try:
        for train_name, test_name in (
            (args.workload_a, args.workload_b),
            (args.workload_b, args.workload_a),
        ):
            out = verify_direction(
                args.dbname, train_name, test_name, budgets, settings, args.recommendations_dir,
                args.confidence_threshold, args.tolerance, args.good_speedup, args.batch_rows,
                dry_run=args.dry_run, selector=args.selector,
            )  # fmt: skip
            rows += out.rows
            verdicts += out.verdicts
            comparison += out.comparison
            summaries += out.summaries
            sensitivity += out.sensitivity
            stored += out.stored
    except (DataError, SourceBusy, ValueError, MigrationError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        print(f"ERROR: cannot reach the database: {exc}", file=sys.stderr)
        return 1
    print_verdicts(verdicts)
    print(
        "\nconfidence gate alone (labels used for this table only, never by the verifier):"
    )
    for r in sensitivity:
        print(
            f"  {r['direction']}: threshold {r['confidence_threshold']:.2f}: "
            f"{r['pass_confidence_gate']}/{r['candidates_expected_to_help']} pass, "
            f"{r['pass_but_regress_10pct_in_labels']} of them regress a query by more than 10% in the labels"
        )
    if args.dry_run:
        print("dry run: no clone made, nothing stored")
        return 0
    out_dir = args.out_dir
    report.merge_results(out_dir / "results.csv", rows)
    report.write_dicts(verdicts, out_dir / "verifier_verdicts.csv")
    report.write_dicts(comparison, out_dir / "verifier_pred_vs_measured.csv")
    report.write_dicts(summaries, out_dir / "verifier_summary.csv")
    report.write_dicts(sensitivity, out_dir / "verifier_confidence_gate.csv")
    pairs = out_dir / "pair_scores.csv"
    if pairs.exists():
        figures.make_all(out_dir / "results.csv", pairs, out_dir)
    if args.selector == selection.RANK_FILL:
        print(
            f"stored {len(stored)} recommendations with rollback scripts in {args.recommendations_dir}"
        )
    else:
        print(
            f"{args.selector} is a secondary analysis: no recommendations were stored"
        )
    print(f"updated {out_dir / 'results.csv'} ({time.monotonic() - start:.0f}s)")
    return 0


def print_verdicts(verdicts: list[dict]) -> None:
    for v in verdicts:
        shown = v.get("status", "gate-only")
        print(
            f"{v['direction'][:12]:12s} budget {v['budget_pct']:>4}%  {v['candidate']:46s} "
            f"conf {v['confidence']:.2f}  {shown}  {v.get('reason', '')}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
