"""Start the dashboard and take a screenshot of each page with Playwright.

    uv run python scripts/ui_screenshots.py --source fixture --out /some/folder
    uv run python scripts/ui_screenshots.py --source real --out docs/screenshots --pages verified
    uv run python scripts/ui_screenshots.py --source real --workload tpch --pages workload --out /x

--source fixture  builds a throwaway database qc_test_<random> with a few invented rows, runs the app
                  on it and drops it afterwards (the real qc schema is never touched);
--source real     points the app at the querycompass database. The app only reads (read-only
                  connection), so nothing is changed.
--workload NAME   picks that workload in the header on every page (default: the first one).
Also checks that the self-hosted fonts loaded and that Streamlit's own toolbar is hidden; the script
exits with an error if either check fails.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import socket
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import psycopg
from playwright.sync_api import sync_playwright
from psycopg import sql

from querycompass import migrate
from querycompass.ui import logic, testdata

ROOT = Path(__file__).resolve().parent.parent
# The default page is served at the root, so its URL is "/" and not "/workload".
PAGES = {"workload": "/", "plan-diff": "/plan-diff", "verified": "/verified"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def database(source: str, dbname: str = "querycompass"):
    """Yield the database name to show; for a fixture, create it and drop it afterwards."""
    if source == "real":
        yield dbname
        return
    admin = psycopg.connect(**migrate.connection_kwargs("postgres"), autocommit=True)
    name = f"{testdata.PREFIX}{uuid.uuid4().hex[:12]}"
    admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    try:
        with psycopg.connect(**migrate.connection_kwargs(name)) as conn:
            migrate.migrate(conn)
            testdata.build(conn)
        yield name
    finally:
        admin.execute(
            sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name))
        )
        admin.close()


@contextlib.contextmanager
def server(dbname: str):
    port = free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/querycompass/ui/app.py",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
        ],
        cwd=ROOT,
        env={**os.environ, "QC_DBNAME": dbname},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                if (
                    urllib.request.urlopen(
                        f"http://localhost:{port}/_stcore/health", timeout=1
                    ).status
                    == 200
                ):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise RuntimeError("the Streamlit server did not start")
        yield port
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def choose_workload(page, name: str) -> None:
    """Pick a workload in the header: buttons for two workloads, a select box for more."""
    label = logic.workload_label(name)
    # the header is drawn after the page shell; wait until its picker is there
    page.wait_for_selector(
        '[data-testid="stSelectbox"], [data-testid="stButtonGroup"]', timeout=30000
    )
    box = page.get_by_role("combobox", name="Workload")
    if box.count():
        box.first.click()
        page.get_by_role("option", name=label, exact=True).click()
    else:
        page.get_by_role("button", name=label, exact=True).first.click()
    page.evaluate("document.activeElement && document.activeElement.blur()")
    page.wait_for_timeout(1500)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Screenshot each dashboard page at 1440x900."
    )
    parser.add_argument("--source", choices=["fixture", "real"], default="fixture")
    parser.add_argument(
        "--dbname",
        default="querycompass",
        help="with --source real: the database to show (default querycompass); read only",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pages", nargs="+", choices=list(PAGES), default=list(PAGES))
    parser.add_argument(
        "--workload",
        help="workload name to pick in the header (default: the first one)",
    )
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument(
        "--full-page", action="store_true", help="also save a full-length screenshot"
    )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    with (
        database(args.source, args.dbname) as dbname,
        server(dbname) as port,
        sync_playwright() as pw,
    ):
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": args.width, "height": args.height})
        for key in args.pages:
            page.goto(f"http://localhost:{port}{PAGES[key]}")
            page.wait_for_selector(
                '[data-testid="stMainBlockContainer"]', timeout=30000
            )
            if args.workload:
                choose_workload(page, args.workload)
            page.wait_for_timeout(3500)  # the table is drawn on a canvas; give it time
            if (
                key == args.pages[0]
            ):  # a cold deep link: the shell must still wrap the page
                if page.get_by_text("Page not found").count():
                    problems.append("a visit to a page URL shows 'Page not found'")
                for family in ("Instrument Sans", "Spline Sans Mono"):
                    loaded = page.evaluate(
                        "f => [...document.fonts].some(x => x.family === f && x.status === 'loaded')",
                        family,
                    )
                    if not loaded:
                        problems.append(f"font not loaded: {family}")
                for testid in (
                    "stToolbar",
                    "stMainMenu",
                    "stAppDeployButton",
                    "stHeader",
                ):
                    box = page.locator(f'[data-testid="{testid}"]')
                    if box.count() and box.first.is_visible():
                        problems.append(f"Streamlit chrome still visible: {testid}")
            path = args.out / f"{key}.png"
            page.screenshot(path=str(path))
            if args.full_page:
                page.screenshot(path=str(args.out / f"{key}-full.png"), full_page=True)
            print(f"saved {path}")
        browser.close()
    for problem in problems:
        print(f"PROBLEM: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
