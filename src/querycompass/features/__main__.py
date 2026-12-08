"""Build the feature table of a workload.

    uv run python -m querycompass.features --workload tpch_templates_seed42

Reads the workload, its stored candidates, the table statistics and (if stored) the what-if
baseline scores; plans each query with EXPLAIN (never ANALYZE, nothing is run or built); writes
data/features/<workload>.csv with one row per (query, candidate) pair. Nothing is written to the
database. Run the what-if baseline first, or the whatif_* columns stay empty.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psycopg

from querycompass.features.build import (
    FEATURE_NAMES,
    build_feature_table,
    missing_counts,
    write_csv,
)
from querycompass.migrate import PROJECT_ROOT, MigrationError, connection_kwargs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the (query, candidate) feature table."
    )
    parser.add_argument(
        "--workload", required=True, help="workload name in qc.workload"
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument(
        "--out",
        type=Path,
        help="CSV path (default: data/features/<workload>.csv)",
    )
    args = parser.parse_args(argv)
    out = args.out or PROJECT_ROOT / "data" / "features" / f"{args.workload}.csv"
    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            table = build_feature_table(conn, args.workload)
    except psycopg.errors.UndefinedTable:
        print(
            "ERROR: qc tables are missing. Run: uv run python -m querycompass.migrate",
            file=sys.stderr,
        )
        return 1
    except (MigrationError, psycopg.OperationalError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    write_csv(table, out)
    print(
        f"workload {table.workload}: {len(table.rows)} (query, candidate) rows, {len(FEATURE_NAMES)} features"
    )
    print(f"  written: {out}")
    missing = missing_counts(table)
    if missing:
        print("  features with empty values (rows):")
        for name, count in missing.items():
            print(f"    {name}: {count}")
    for warning, count in table.warnings.most_common():
        print(f"  warning x{count}: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
