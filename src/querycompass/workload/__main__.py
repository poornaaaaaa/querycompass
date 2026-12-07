"""Command line entry point: uv run python -m querycompass.workload tpch|synthetic

  tpch       writes data/workloads/tpch_templates_seed<N>.sql
  synthetic  writes data/workloads/synthetic_skew_seed<N>.sql plus the schema and CSV data
             of schema synth (use --load to create schema synth in PostgreSQL and fill it)

Both record the workload in qc.workload / qc.query unless --no-db is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import psycopg

from querycompass.migrate import PROJECT_ROOT, MigrationError, connection_kwargs
from querycompass.workload import synthetic, tpch
from querycompass.workload.common import write_workload_file
from querycompass.workload.store import record_workload

DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "workloads"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a seeded query workload.")
    parser.add_argument("kind", choices=["tpch", "synthetic"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="tpch: TPC-H scale factor (default 0.1); synthetic: row multiplier (default 1.0)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--no-db", action="store_true", help="only write files, do not touch PostgreSQL"
    )
    parser.add_argument(
        "--load",
        action="store_true",
        help="synthetic only: create schema synth and load the data",
    )
    parser.add_argument("--dbname", default="querycompass")
    args = parser.parse_args(argv)

    if args.load and (args.kind != "synthetic" or args.no_db):
        parser.error(
            "--load needs the synthetic workload and cannot be combined with --no-db"
        )

    if args.kind == "tpch":
        scale = tpch.DEFAULT_SCALE_FACTOR if args.scale is None else args.scale
        workload = tpch.generate(args.seed, args.queries, scale)
    else:
        scale = synthetic.DEFAULT_SCALE if args.scale is None else args.scale
        workload = synthetic.generate(args.seed, args.queries, scale)

    path, digest = write_workload_file(workload, args.out_dir)
    print(f"wrote {path} ({len(workload.queries)} queries, sha256 {digest[:16]})")

    data_dir = None
    if args.kind == "synthetic":
        params = synthetic.Params(seed=args.seed, scale=scale)
        digests = synthetic.write_data_files(params, args.out_dir)
        data_dir = args.out_dir / synthetic.data_dir_name(args.seed)
        for name, file_digest in digests.items():
            print(f"wrote {args.out_dir / name} (sha256 {file_digest[:16]})")

    if args.no_db:
        return 0

    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            if args.load:
                assert data_dir is not None
                counts = synthetic.load_into_postgres(conn, data_dir)
                for table, count in counts.items():
                    print(f"loaded synth.{table}: {count:,} rows")
            result = record_workload(conn, workload)
    except psycopg.errors.UndefinedTable:
        print(
            "ERROR: qc tables are missing. Run: uv run python -m querycompass.migrate",
            file=sys.stderr,
        )
        return 1
    except (MigrationError, psycopg.OperationalError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"recorded workload {workload.name} (id {result.workload_id}): "
        f"{result.queries_inserted} queries added, {result.queries_existing} already stored"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
