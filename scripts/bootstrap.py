"""Bring QueryCompass up from a fresh clone with one command, then run a small benchmark.

    make up                                    # the same as the next line
    uv run python scripts/bootstrap.py
    uv run python scripts/bootstrap.py --no-docker   # use a server that is already running (CI)

Steps, each one an existing command of the project:
  1. .env: if it is missing, copy .env.example with a random password (the password is never printed);
  2. Docker: docker compose up --build --wait (PostgreSQL 17 with pg_stat_statements and HypoPG);
  3. safety check: stop if the database already holds data at another scale factor, so this command
     can never replace an existing development database;
  4. migrations (python -m querycompass.migrate) and the hypopg and pg_stat_statements extensions;
  5. TPC-H at scale factor 0.01 (scripts/load_tpch.py), skipped if it is already loaded;
  6. small benchmark: a seeded TPC-H workload of 60 queries, its candidate indexes, the what-if and
     heuristic baselines, and measured speedups (warm cache, median of 5 runs) for 5 candidates;
  7. a summary of what was measured.

Safe to run twice: every step skips what is already there. The benchmark is a smoke run at SF 0.01:
its numbers are not results and are never written to docs/results.
Connection settings (POSTGRES_HOST, POSTGRES_PORT, POSTGRES_PASSWORD) come from the environment or .env.
"""

from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import psycopg

from querycompass.migrate import connection_kwargs, read_env_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCALE_FACTOR = 0.01
SEED = 42
QUERIES = 60
LABEL_CANDIDATES = 5
# The protocol leaves the timeout open ([FILL]). At SF 0.01 every query takes milliseconds, so this
# value only stops a runaway query in the smoke run; it is not the protocol's value.
STATEMENT_TIMEOUT_S = 30
WORKLOAD = f"tpch_templates_seed{SEED}"
ORDERS_PER_SF = (
    1_500_000  # TPC-H: the orders table has 1.5 million rows per unit of scale factor
)


class BootstrapError(RuntimeError):
    """A step failed or the database is not safe to use; the message says what to do."""


def ensure_env_file(root: Path) -> bool:
    """Create .env from .env.example with a random password. Returns True if it was created."""
    env = root / ".env"
    if env.exists():
        return False
    example = root / ".env.example"
    if not example.is_file():
        raise BootstrapError(f"{example} is missing")
    password = secrets.token_urlsafe(24)
    lines = [
        f"POSTGRES_PASSWORD={password}"
        if line.startswith("POSTGRES_PASSWORD=")
        else line
        for line in example.read_text().splitlines()
    ]
    env.write_text("\n".join(lines) + "\n")
    env.chmod(0o600)
    return True


def child_env(root: Path) -> dict[str, str]:
    """Environment for the steps: .env values, with the real environment taking precedence."""
    merged = {**read_env_file(root / ".env"), **os.environ}
    merged["PYTHONUNBUFFERED"] = "1"
    return merged


def safety_problem(
    conn: psycopg.Connection, scale_factor: float = SCALE_FACTOR
) -> str | None:
    """Why this database must not be used for the bootstrap, or None if it is safe.

    Safe means: empty, or holding only what an earlier bootstrap at the same scale factor stored.
    Reads only.
    """
    if conn.execute("SELECT to_regclass('qc.workload')").fetchone()[0] is not None:
        others = conn.execute(
            "SELECT name, scale_factor FROM qc.workload WHERE NOT (name = %s AND scale_factor = %s)"
            " ORDER BY workload_id",
            (WORKLOAD, Decimal(str(scale_factor))),
        ).fetchall()
        if others:
            listed = ", ".join(
                f"{name} (scale factor {float(sf):g})" for name, sf in others
            )
            return f"the database already holds other workloads: {listed}"
    if conn.execute("SELECT to_regclass('public.orders')").fetchone()[0] is not None:
        orders = conn.execute("SELECT count(*) FROM public.orders").fetchone()[0]
        expected = round(ORDERS_PER_SF * scale_factor)
        if orders not in (0, expected):
            return (
                f"public.orders has {orders} rows, but TPC-H at scale factor {scale_factor:g} has"
                f" {expected}: the database holds TPC-H at another scale"
            )
    return None


def tpch_loaded(conn: psycopg.Connection) -> bool:
    if conn.execute("SELECT to_regclass('public.lineitem')").fetchone()[0] is None:
        return False
    return conn.execute("SELECT EXISTS (SELECT 1 FROM public.lineitem)").fetchone()[0]


def measured_pairs(conn: psycopg.Connection) -> int:
    return conn.execute(
        """SELECT count(*) FROM qc.experiment e
           JOIN qc.query q USING (query_id) JOIN qc.workload w USING (workload_id)
           WHERE w.name = %s AND w.scale_factor = %s""",
        (WORKLOAD, Decimal(str(SCALE_FACTOR))),
    ).fetchone()[0]


SUMMARY_SQL = """
WITH cols AS (
    SELECT candidate_id, string_agg(column_name, ', ' ORDER BY position) AS columns
    FROM qc.candidate_index_column GROUP BY candidate_id
),
best AS (
    -- the query each measured candidate helped most, one row per candidate
    SELECT DISTINCT ON (l.candidate_id)
           l.candidate_id, q.template_name, e.median_ms_without, e.median_ms_with, l.speedup
    FROM qc.experiment_label l
    JOIN qc.experiment e USING (experiment_id)
    JOIN qc.query q ON q.query_id = l.query_id
    JOIN qc.workload w ON w.workload_id = q.workload_id
    WHERE w.name = %s AND w.scale_factor = %s
    ORDER BY l.candidate_id, l.speedup DESC, l.query_id
)
SELECT b.template_name, c.table_name || ' (' || cols.columns || ')' AS index_name,
       b.median_ms_without, b.median_ms_with, b.speedup
FROM best b
JOIN qc.candidate_index c ON c.candidate_id = b.candidate_id
JOIN cols ON cols.candidate_id = b.candidate_id
ORDER BY b.speedup DESC, b.candidate_id
LIMIT 5
"""

COUNTS_SQL = """
SELECT (SELECT count(*) FROM qc.query WHERE workload_id = w.workload_id),
       (SELECT count(*) FROM qc.candidate_index WHERE workload_id = w.workload_id),
       (SELECT count(*) FROM qc.baseline_score b JOIN qc.model_version m USING (model_version_id)
         WHERE m.trained_on_workload_id = w.workload_id),
       (SELECT count(*) FROM qc.experiment e JOIN qc.query q USING (query_id)
         WHERE q.workload_id = w.workload_id AND e.status = 'ok'),
       (SELECT count(*) FROM qc.experiment e JOIN qc.query q USING (query_id)
         WHERE q.workload_id = w.workload_id AND e.status <> 'ok')
FROM qc.workload w WHERE w.name = %s AND w.scale_factor = %s
"""


def summary(conn: psycopg.Connection) -> str:
    counts = conn.execute(COUNTS_SQL, (WORKLOAD, Decimal(str(SCALE_FACTOR)))).fetchone()
    if counts is None:
        return f"workload {WORKLOAD} is not stored"
    queries, candidates, scores, ok, failed = counts
    lines = [
        f"workload {WORKLOAD} at scale factor {SCALE_FACTOR:g}:",
        (
            f"  {queries} queries, {candidates} candidate indexes, {scores} baseline scores,"
            f" {ok} measured query-index pairs ({failed} timed out or failed)"
        ),
        (
            "  largest measured speedup per index, on the query it helped most"
            " (smoke run at SF 0.01, not a result):"
        ),
    ]
    rows = conn.execute(SUMMARY_SQL, (WORKLOAD, Decimal(str(SCALE_FACTOR)))).fetchall()
    if rows:
        index_w = max(len(r[1]) for r in rows)
        template_w = max(len(r[0]) for r in rows)
    for template, index_name, without, with_, speedup in rows:
        lines.append(
            f"    {index_name:<{index_w}}  {template:<{template_w}}"
            f"  {without:9.3f} ms -> {with_:9.3f} ms  {speedup:7.2f}x"
        )
    if not rows:
        lines.append("    none")
    return "\n".join(lines)


def run(step: str, command: list[str], env: dict[str, str]) -> None:
    print(f"\n== {step}\n   $ {' '.join(command)}", flush=True)
    started = time.monotonic()
    done = subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=False)
    if done.returncode != 0:
        raise BootstrapError(f"step failed ({step}), exit code {done.returncode}")
    print(f"   done in {time.monotonic() - started:.1f} s", flush=True)


def connect(attempts: int = 30) -> psycopg.Connection:
    """Connect to the querycompass database, waiting for the server to accept connections."""
    for attempt in range(attempts):
        try:
            return psycopg.connect(
                **connection_kwargs(), autocommit=True, connect_timeout=3
            )
        except psycopg.OperationalError:
            if attempt == attempts - 1:
                raise
            time.sleep(1)
    raise AssertionError("unreachable")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Start the database, migrate, load TPC-H at SF 0.01 and run a small benchmark."
    )
    parser.add_argument(
        "--no-docker",
        action="store_true",
        help="do not create .env or start Docker; use the server the environment points to",
    )
    args = parser.parse_args(argv)
    py = sys.executable

    try:
        if not args.no_docker and ensure_env_file(PROJECT_ROOT):
            print(
                "created .env with a random database password (kept in .env, not printed)"
            )
        env = child_env(PROJECT_ROOT)
        if not args.no_docker:
            run(
                "start PostgreSQL 17 in Docker",
                ["docker", "compose", "up", "--detach", "--build", "--wait"],
                env,
            )

        with connect() as conn:
            problem = safety_problem(conn)
            if problem:
                raise BootstrapError(
                    f"stopped before changing anything: {problem}.\nThis command sets up a new"
                    " database at scale factor 0.01. Use a fresh clone (its own Docker volume), or"
                    " point POSTGRES_PORT at another server."
                )
            print(
                "\nsafety check passed: the database is empty or holds only this bootstrap's data"
            )

        run("apply migrations", [py, "-m", "querycompass.migrate"], env)
        with connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS hypopg")
            conn.execute("CREATE EXTENSION IF NOT EXISTS pg_stat_statements")
            print("hypopg and pg_stat_statements extensions are installed")
            loaded = tpch_loaded(conn)
        if loaded:
            print("\nTPC-H is already loaded: skipping the load")
        else:
            run(
                f"load TPC-H at scale factor {SCALE_FACTOR:g}",
                [py, "scripts/load_tpch.py", "--sf", f"{SCALE_FACTOR:g}"],
                env,
            )

        run(
            f"generate and store the TPC-H workload ({QUERIES} queries, seed {SEED})",
            [
                py, "-m", "querycompass.workload", "tpch",
                "--seed", str(SEED), "--queries", str(QUERIES), "--scale", f"{SCALE_FACTOR:g}",
            ],
            env,
        )  # fmt: skip
        run(
            "generate candidate indexes",
            [py, "-m", "querycompass.candidates", "--workload", WORKLOAD],
            env,
        )
        run(
            "run the what-if and heuristic baselines",
            [py, "scripts/run_baselines.py", "--workload", WORKLOAD],
            env,
        )
        with connect() as conn:
            already = measured_pairs(conn)
        if already:
            print(
                f"\n{already} query-index pairs are already measured: skipping the label run"
            )
        else:
            run(
                f"measure real speedups for {LABEL_CANDIDATES} candidates",
                [
                    py, "-m", "querycompass.labels", "--workload", WORKLOAD,
                    "--statement-timeout-s", str(STATEMENT_TIMEOUT_S),
                    "--limit", str(LABEL_CANDIDATES), "--seed", str(SEED),
                ],
                env,
            )  # fmt: skip

        with connect() as conn:
            print("\n== summary\n" + summary(conn))
    except (BootstrapError, psycopg.Error) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1
    print(
        "\nQueryCompass is up. Dashboard: uv run streamlit run src/querycompass/ui/app.py"
        "\nStop the database: docker compose down"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
