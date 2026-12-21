"""Score the 21 Dec 2026 model variant and its diagnostics against what-if, in both directions.

Ranking metrics only (src/querycompass/model/variants.py); nothing is built, timed or stored in the
database. Fixed in advance in docs/evaluation_protocol.md (dated note of 21 Dec 2026).

Usage:
    uv run python scripts/model_variants.py --dbname querycompass_sf1 \
        --workload-a tpch_templates_seed42 --workload-b synthetic_skew_seed42 \
        --out docs/results_sf1/model_variants.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import psycopg

from querycompass.evaluation import report
from querycompass.migrate import MigrationError, connection_kwargs
from querycompass.model import metrics, train, variants
from querycompass.model.data import FEATURES_DIR, DataError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--workload-a", required=True)
    parser.add_argument("--workload-b", required=True)
    parser.add_argument("--seed", type=int, default=train.MASTER_SEED)
    parser.add_argument("--good-speedup", type=float, default=metrics.GOOD_SPEEDUP)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows: list[dict] = []
    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            for train_name, test_name in (
                (args.workload_a, args.workload_b),
                (args.workload_b, args.workload_a),
            ):
                test_data, scores, details = variants.score_direction(
                    conn, train_name, test_name, args.seed, args.features_dir
                )
                rows += variants.compare(
                    test_data, scores, details, f"{train_name} -> {test_name}",
                    args.good_speedup, args.seed,
                )  # fmt: skip
    except (DataError, ValueError, MigrationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        print(f"ERROR: cannot reach the database: {exc}", file=sys.stderr)
        return 1
    columns = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    report.write_dicts([{c: r.get(c, "") for c in columns} for r in rows], args.out)
    for r in rows:
        diff = r.get("spearman_minus_whatif", "")
        extra = (
            f"  vs what-if {diff:+.3f} [{r['spearman_minus_whatif_ci_low']:+.3f}, "
            f"{r['spearman_minus_whatif_ci_high']:+.3f}]  lam={r['lam']}"
            if diff != ""
            else ""
        )
        print(
            f"{r['direction'][:48]:48s} {r['method']:30s} spearman {_f(r['spearman'])}"
            f"  P@3 {_f(r['precision_at_3'])}{extra}"
        )
    print(f"wrote {args.out}")
    return 0


def _f(v) -> str:
    return (
        "  nan" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
