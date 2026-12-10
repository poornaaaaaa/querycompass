"""Train and evaluate the model in both cross-workload directions.

    uv run python -m querycompass.model --workload-a tpch_templates_seed42 --workload-b <synthetic>

Trains on A and tests on B, then trains on B and tests on A. Needs, for each workload, the feature
table (python -m querycompass.features) and labels (python -m querycompass.labels). The baselines are
included in the comparison when they have been run (scripts/run_baselines.py). With --dry-run nothing
is written to the database or to disk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psycopg

from querycompass.migrate import MigrationError, connection_kwargs
from querycompass.model import metrics, train
from querycompass.model.data import DataError
from querycompass.model.run import (
    MODEL_KEY,
    ModelExists,
    SplitReport,
    models_dir_for,
    run_split,
)

COLUMNS = ("spearman", *(f"precision_at_{k}" for k in metrics.KS))


def fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:6.3f}"


def print_report(report: SplitReport) -> None:
    print(
        f"\n=== train on {report.train_workload}  ->  test on {report.test_workload} ==="
    )
    print(
        f"train: {report.n_train_rows} pairs, {report.n_train_queries} queries | "
        f"test: {report.n_test_rows} pairs, {report.n_test_queries} queries"
    )
    print(f"chosen by cross-validation on the training workload: {report.params}")
    print(f"'good' = measured speedup above {report.threshold}\n")
    print(f"{'method':20s}" + "".join(f"{c:>15s}" for c in COLUMNS))
    for name, values in report.methods.items():
        print(f"{name:20s}" + "".join(f"{fmt(values[c]):>15s}" for c in COLUMNS))
    any_method = next(iter(report.methods.values()))
    print(
        f"{'(chance level)':20s}{'':>15s}"
        + "".join(f"{fmt(any_method[f'chance_{c}']):>15s}" for c in COLUMNS[1:])
    )
    for name, why in report.unavailable.items():
        print(f"{name:20s}  not available: {why}")
    left_out = report.methods[MODEL_KEY]["spearman_queries_left_out"]
    print(
        f"(Spearman is averaged over queries where it is defined; {left_out} left out for the model)"
    )
    u = report.uncertainty
    print(
        f"\nuncertainty (5-seed spread of the predicted log-speedup): mean {u['mean_spread']:.3f}, "
        f"RMSE of the prediction {u['rmse']:.3f}, "
        f"Spearman(spread, |error|) = {fmt(u['spearman_spread_vs_abs_error']).strip()}"
    )
    for note in report.notes:
        print(f"note: {note}")
    if report.model_version_id is not None:
        print(
            f"stored: model_version_id {report.model_version_id}, files in {report.artifact_dir}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workload-a", required=True)
    parser.add_argument("--workload-b", required=True)
    parser.add_argument("--seed", type=int, default=train.MASTER_SEED)
    parser.add_argument(
        "--good-speedup",
        type=float,
        default=metrics.GOOD_SPEEDUP,
        help="measured speedup above this counts as a good index (precision@k)",
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="where the member files go (default data/models, or data/models/<dbname> "
        "for a database other than querycompass)",
    )
    parser.add_argument("--dry-run", action="store_true", help="store nothing")
    args = parser.parse_args(argv)
    models_dir = args.models_dir or models_dir_for(args.dbname)
    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            for train_name, test_name in (
                (args.workload_a, args.workload_b),
                (args.workload_b, args.workload_a),
            ):
                print_report(
                    run_split(
                        conn,
                        train_name,
                        test_name,
                        seed=args.seed,
                        threshold=args.good_speedup,
                        dry_run=args.dry_run,
                        models_dir=models_dir,
                    )
                )
    except (DataError, ModelExists, MigrationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except psycopg.errors.UndefinedColumn:
        print(
            "ERROR: qc.model_version has no metrics column. Run: uv run python -m querycompass.migrate",
            file=sys.stderr,
        )
        return 1
    except psycopg.OperationalError as exc:
        print(f"ERROR: cannot reach the database: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
