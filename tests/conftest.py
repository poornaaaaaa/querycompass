"""Shared fixtures: a throwaway empty PostgreSQL database for tests that need a server.

The database is called qc_test_<random>, is created on the server from POSTGRES_PASSWORD
(environment or .env) and dropped after the test. The querycompass database is never touched.
If the server cannot be reached the test is skipped (pytest lists it as skipped, not passed).
With QC_REQUIRE_DB=1 (set in CI) every skip is reported as a failure instead, so a missing server or
a missing extension cannot make the suite pass silently.
"""

from __future__ import annotations

import os
import uuid

import psycopg
import pytest
from psycopg import sql

from querycompass import migrate


@pytest.fixture
def empty_db():
    """Create an empty throwaway database and return its connection settings."""
    try:
        admin = psycopg.connect(
            **migrate.connection_kwargs("postgres"), autocommit=True, connect_timeout=3
        )
    except (psycopg.OperationalError, migrate.MigrationError) as exc:
        pytest.skip(f"PostgreSQL not reachable: {exc}")
    name = f"qc_test_{uuid.uuid4().hex[:12]}"
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        yield migrate.connection_kwargs(name)
    finally:
        admin.execute(
            sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
        )
        admin.close()


@pytest.fixture
def conn(empty_db):
    """A connection to the empty database with all migrations applied."""
    with psycopg.connect(**empty_db) as connection:
        migrate.migrate(connection)
        yield connection


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """With QC_REQUIRE_DB=1, turn a skipped test into a failure."""
    outcome = yield
    report = outcome.get_result()
    if report.skipped and os.environ.get("QC_REQUIRE_DB") == "1":
        report.outcome = "failed"
        report.longrepr = (
            f"skipped, but QC_REQUIRE_DB=1 requires it to run: {report.longrepr}"
        )
