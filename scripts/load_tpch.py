"""Generate TPC-H data with DuckDB and load it into PostgreSQL.

Steps:
  1. DuckDB's tpch extension generates the 8 tables at the given scale factor.
  2. Each table is written as a CSV file into data/tpch/sf<N>/.
  3. The 8 tables are (re)created in PostgreSQL with primary keys only (no secondary indexes).
  4. The CSV files are loaded with COPY, then ANALYZE refreshes the planner statistics.
  5. The row count of every table is printed.

Usage:
    uv run python scripts/load_tpch.py              # scale factor 0.1
    uv run python scripts/load_tpch.py --sf 1       # scale factor 1

The database password is read from POSTGRES_PASSWORD (environment or the .env file).
WARNING: the 8 TPC-H tables are dropped and recreated, so run this only on the dev database.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import duckdb
import psycopg

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load order: tables that others refer to come first (no foreign keys are created, but keep it tidy).
TABLES = [
    "region",
    "nation",
    "part",
    "supplier",
    "partsupp",
    "customer",
    "orders",
    "lineitem",
]

# Primary keys only. No secondary indexes: the advisor must find them later.
DDL = {
    "region": """
        CREATE TABLE region (
            r_regionkey integer PRIMARY KEY,
            r_name      char(25) NOT NULL,
            r_comment   varchar(152)
        )""",
    "nation": """
        CREATE TABLE nation (
            n_nationkey integer PRIMARY KEY,
            n_name      char(25) NOT NULL,
            n_regionkey integer NOT NULL,
            n_comment   varchar(152)
        )""",
    "part": """
        CREATE TABLE part (
            p_partkey     integer PRIMARY KEY,
            p_name        varchar(55) NOT NULL,
            p_mfgr        char(25) NOT NULL,
            p_brand       char(10) NOT NULL,
            p_type        varchar(25) NOT NULL,
            p_size        integer NOT NULL,
            p_container   char(10) NOT NULL,
            p_retailprice numeric(15, 2) NOT NULL,
            p_comment     varchar(23) NOT NULL
        )""",
    "supplier": """
        CREATE TABLE supplier (
            s_suppkey   integer PRIMARY KEY,
            s_name      char(25) NOT NULL,
            s_address   varchar(40) NOT NULL,
            s_nationkey integer NOT NULL,
            s_phone     char(15) NOT NULL,
            s_acctbal   numeric(15, 2) NOT NULL,
            s_comment   varchar(101) NOT NULL
        )""",
    "partsupp": """
        CREATE TABLE partsupp (
            ps_partkey    integer NOT NULL,
            ps_suppkey    integer NOT NULL,
            ps_availqty   integer NOT NULL,
            ps_supplycost numeric(15, 2) NOT NULL,
            ps_comment    varchar(199) NOT NULL,
            PRIMARY KEY (ps_partkey, ps_suppkey)
        )""",
    "customer": """
        CREATE TABLE customer (
            c_custkey    integer PRIMARY KEY,
            c_name       varchar(25) NOT NULL,
            c_address    varchar(40) NOT NULL,
            c_nationkey  integer NOT NULL,
            c_phone      char(15) NOT NULL,
            c_acctbal    numeric(15, 2) NOT NULL,
            c_mktsegment char(10) NOT NULL,
            c_comment    varchar(117) NOT NULL
        )""",
    "orders": """
        CREATE TABLE orders (
            o_orderkey      integer PRIMARY KEY,
            o_custkey       integer NOT NULL,
            o_orderstatus   char(1) NOT NULL,
            o_totalprice    numeric(15, 2) NOT NULL,
            o_orderdate     date NOT NULL,
            o_orderpriority char(15) NOT NULL,
            o_clerk         char(15) NOT NULL,
            o_shippriority  integer NOT NULL,
            o_comment       varchar(79) NOT NULL
        )""",
    "lineitem": """
        CREATE TABLE lineitem (
            l_orderkey      integer NOT NULL,
            l_partkey       integer NOT NULL,
            l_suppkey       integer NOT NULL,
            l_linenumber    integer NOT NULL,
            l_quantity      numeric(15, 2) NOT NULL,
            l_extendedprice numeric(15, 2) NOT NULL,
            l_discount      numeric(15, 2) NOT NULL,
            l_tax           numeric(15, 2) NOT NULL,
            l_returnflag    char(1) NOT NULL,
            l_linestatus    char(1) NOT NULL,
            l_shipdate      date NOT NULL,
            l_commitdate    date NOT NULL,
            l_receiptdate   date NOT NULL,
            l_shipinstruct  char(25) NOT NULL,
            l_shipmode      char(10) NOT NULL,
            l_comment       varchar(44) NOT NULL,
            PRIMARY KEY (l_orderkey, l_linenumber)
        )""",
}


def sf_dir_name(sf: float) -> str:
    """Folder name for a scale factor: 0.1 -> 'sf0.1', 1.0 -> 'sf1'."""
    return f"sf{sf:g}"


def read_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE lines from a .env file. Missing file gives an empty dict."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip("'\"")
    return values


def generate_csv(sf: float, out_dir: Path) -> dict[str, int]:
    """Generate TPC-H data with DuckDB and write one CSV per table. Returns DuckDB row counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()  # in-memory
    con.execute(
        "INSTALL tpch"
    )  # downloads the extension the first time (needs internet)
    con.execute("LOAD tpch")
    con.execute(
        f"CALL dbgen(sf={float(sf)})"
    )  # deterministic: same sf gives the same data
    counts: dict[str, int] = {}
    for table in TABLES:
        path = out_dir / f"{table}.csv"
        # No header, comma separated: this is what PostgreSQL COPY ... CSV expects below.
        con.execute(f"COPY {table} TO '{path}' (FORMAT CSV, HEADER false)")
        counts[table] = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        print(f"  wrote {path.relative_to(PROJECT_ROOT)} ({counts[table]:,} rows)")
    con.close()
    return counts


def create_tables(conn: psycopg.Connection) -> None:
    """Drop and recreate the 8 TPC-H tables (primary keys only)."""
    with conn.cursor() as cur:
        for table in reversed(TABLES):
            cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
        for table in TABLES:
            cur.execute(DDL[table])
    conn.commit()


def copy_csv(conn: psycopg.Connection, table: str, path: Path) -> None:
    """Stream one CSV file into a table with COPY."""
    with (
        conn.cursor() as cur,
        cur.copy(f"COPY {table} FROM STDIN WITH (FORMAT csv)") as copy,
        path.open("rb") as f,
    ):
        while chunk := f.read(1024 * 1024):
            copy.write(chunk)
    conn.commit()


def count_rows(conn: psycopg.Connection) -> dict[str, int]:
    with conn.cursor() as cur:
        counts = {}
        for table in TABLES:
            cur.execute(f"SELECT count(*) FROM {table}")
            counts[table] = cur.fetchone()[0]
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate TPC-H data and load it into PostgreSQL."
    )
    parser.add_argument(
        "--sf", type=float, default=0.1, help="TPC-H scale factor (default 0.1)"
    )
    env_file = read_env_file(PROJECT_ROOT / ".env")
    parser.add_argument(
        "--host",
        default=os.environ.get("POSTGRES_HOST")
        or env_file.get("POSTGRES_HOST", "localhost"),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(
            os.environ.get("POSTGRES_PORT") or env_file.get("POSTGRES_PORT", "5432")
        ),
    )
    parser.add_argument("--dbname", default="querycompass")
    parser.add_argument("--user", default="postgres")
    args = parser.parse_args()

    if args.sf <= 0:
        parser.error("--sf must be greater than 0")

    password = os.environ.get("POSTGRES_PASSWORD") or read_env_file(
        PROJECT_ROOT / ".env"
    ).get("POSTGRES_PASSWORD")
    if not password:
        print(
            "POSTGRES_PASSWORD not found. Copy .env.example to .env and set it.",
            file=sys.stderr,
        )
        return 1

    out_dir = PROJECT_ROOT / "data" / "tpch" / sf_dir_name(args.sf)

    print(f"1/4 Generating TPC-H sf={args.sf:g} with DuckDB")
    expected = generate_csv(args.sf, out_dir)

    print("2/4 Creating tables in PostgreSQL (primary keys only)")
    with psycopg.connect(
        host=args.host,
        port=args.port,
        dbname=args.dbname,
        user=args.user,
        password=password,
    ) as conn:
        create_tables(conn)

        print("3/4 Loading CSV files with COPY")
        for table in TABLES:
            copy_csv(conn, table, out_dir / f"{table}.csv")
            print(f"  loaded {table}")

        print("4/4 Running ANALYZE")
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("ANALYZE")

        counts = count_rows(conn)

    print("\nRow counts in PostgreSQL:")
    for table in TABLES:
        print(f"  {table:<10} {counts[table]:>12,}")

    mismatched = [t for t in TABLES if counts[t] != expected[t]]
    if mismatched:
        print(
            f"\nERROR: row counts differ from DuckDB for: {', '.join(mismatched)}",
            file=sys.stderr,
        )
        return 1
    print("\nAll row counts match the generated CSV files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
