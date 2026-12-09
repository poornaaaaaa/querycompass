"""Apply the numbered SQL files in db/migrations/ and record them in qc.schema_migrations.

Usage:
    uv run python -m querycompass.migrate                # applies pending files to querycompass
    uv run python -m querycompass.migrate --dbname other

Rules:
  - File names look like 001_name.sql; numbers start at 001 with no gaps or duplicates.
  - A file is applied once, inside one transaction (all of it or none of it).
  - Applied files are immutable: if a file changes after it was applied, the runner stops.
    Fix mistakes with a new numbered file instead.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

import psycopg
from psycopg import sql

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS_DIR = PROJECT_ROOT / "db" / "migrations"
FILENAME_RE = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")
LOCK_ID = (
    7_351_001  # arbitrary number: stops two runners from migrating at the same time
)

BOOKKEEPING_SQL = """
CREATE SCHEMA IF NOT EXISTS qc;
CREATE TABLE IF NOT EXISTS qc.schema_migrations (
    filename   text        PRIMARY KEY,
    checksum   text        NOT NULL CHECK (length(checksum) = 64),
    applied_at timestamptz NOT NULL DEFAULT now()
);
"""


class MigrationError(Exception):
    """Raised when migrations cannot be applied safely."""


def read_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE lines from a .env file. A missing file gives an empty dict."""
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


def connection_kwargs(dbname: str = "querycompass") -> dict[str, object]:
    """Connection settings: host, port, user and password come from the environment or .env.

    The environment wins over .env; docker-compose.yml reads the same POSTGRES_PORT, so the
    published port and the port Python connects to stay the same.
    """
    env_file = read_env_file(PROJECT_ROOT / ".env")

    def setting(name: str, default: str | None = None) -> str | None:
        return os.environ.get(name) or env_file.get(name) or default

    password = setting("POSTGRES_PASSWORD")
    if not password:
        raise MigrationError(
            "POSTGRES_PASSWORD not found. Copy .env.example to .env and set it."
        )
    return {
        "host": setting("POSTGRES_HOST", "localhost"),
        "port": int(setting("POSTGRES_PORT", "5432")),
        "dbname": dbname,
        "user": setting("POSTGRES_USER", "postgres"),
        "password": password,
    }


def list_migrations(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """Return the .sql files in order, after checking their names and numbers."""
    files = sorted(directory.glob("*.sql"))
    numbers: list[int] = []
    for path in files:
        match = FILENAME_RE.match(path.name)
        if not match:
            raise MigrationError(
                f"Bad migration file name: {path.name} (expected 001_name.sql)"
            )
        numbers.append(int(match.group(1)))
    if numbers != list(range(1, len(numbers) + 1)):
        raise MigrationError(
            "Migration numbers must be 001, 002, ... with no gaps or duplicates"
        )
    return files


def checksum(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ensure_bookkeeping(conn: psycopg.Connection) -> None:
    """Create the qc schema and qc.schema_migrations if they do not exist yet."""
    conn.execute(sql.SQL(BOOKKEEPING_SQL))
    conn.commit()


def applied_migrations(conn: psycopg.Connection) -> dict[str, str]:
    """Return {filename: checksum} of the files already applied."""
    rows = conn.execute(
        "SELECT filename, checksum FROM qc.schema_migrations"
    ).fetchall()
    return {filename: digest for filename, digest in rows}


def migrate(conn: psycopg.Connection, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every pending file in order. Returns the names of the files applied now."""
    files = list_migrations(directory)  # fail before touching the database
    conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_ID,))
    try:
        ensure_bookkeeping(conn)
        applied = applied_migrations(conn)

        missing = sorted(set(applied) - {p.name for p in files})
        if missing:
            raise MigrationError(
                f"Applied migrations are missing on disk: {', '.join(missing)}"
            )

        newly_applied: list[str] = []
        for path in files:
            text = path.read_text(encoding="utf-8")
            digest = checksum(text)
            if path.name in applied:
                if applied[path.name] != digest:
                    raise MigrationError(
                        f"{path.name} changed after it was applied. "
                        "Do not edit applied files; add a new numbered file instead."
                    )
                continue
            try:
                conn.execute(sql.SQL(text))  # whole file, one transaction
                conn.execute(
                    "INSERT INTO qc.schema_migrations (filename, checksum) VALUES (%s, %s)",
                    (path.name, digest),
                )
                conn.commit()
            except psycopg.Error as exc:
                conn.rollback()
                raise MigrationError(
                    f"{path.name} failed and was rolled back: {exc}"
                ) from exc
            newly_applied.append(path.name)
        return newly_applied
    finally:
        conn.rollback()
        conn.execute("SELECT pg_advisory_unlock(%s)", (LOCK_ID,))
        conn.commit()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply QueryCompass SQL migrations.")
    parser.add_argument(
        "--dbname", default="querycompass", help="database name (default querycompass)"
    )
    parser.add_argument(
        "--dir", type=Path, default=MIGRATIONS_DIR, help="folder with the .sql files"
    )
    args = parser.parse_args(argv)

    try:
        with psycopg.connect(**connection_kwargs(args.dbname)) as conn:
            applied = migrate(conn, args.dir)
    except (MigrationError, psycopg.OperationalError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if applied:
        for name in applied:
            print(f"applied {name}")
    else:
        print("nothing to apply: database is up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
