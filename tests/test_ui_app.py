"""AppTest smoke tests: every page renders without an exception, with data, without data and with no database."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

# The fixtures live in test_ui_data; importing them here makes pytest use them in this module too.
from test_ui_data import empty_ui_db, ui_db  # noqa: F401

from querycompass.ui import data, testdata  # noqa: F401  (testdata keeps the fixture import explicit)

UI = Path(__file__).resolve().parent.parent / "src" / "querycompass" / "ui"
PAGES = ["workload.py", "plan_diff.py", "verified.py"]


def run(script: str) -> AppTest:
    return AppTest.from_file(str(UI / script), default_timeout=60).run()


def html_of(at: AppTest) -> str:
    return "\n".join(str(el.value) for el in at.get("html"))


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_data(ui_db, page):  # noqa: F811
    at = run(f"views/{page}")
    assert not at.exception
    assert html_of(at)


def test_workload_page_shows_kpis_table_and_detail(ui_db):  # noqa: F811
    at = run("views/workload.py")
    html = html_of(at)
    assert "8,426 ms" in html  # total of the six fixture snapshots
    assert "Total workload time" in html
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 6
    assert (
        "Latest plan summary" in html and "Hash Join" in html
    )  # the first query is selected by default
    assert "SELECT" in html


def test_plan_diff_marks_the_replaced_scan_on_each_side(ui_db):  # noqa: F811
    at = run("views/plan_diff.py")
    html = html_of(at)
    assert len(at.selectbox) == 2
    assert "CREATE INDEX ON orders (o_custkey);" in html
    assert (
        html.count("qc-node is-changed") == 2
    )  # the Seq Scan before and the Index Scan after
    assert "Index Scan" in html and "using qc_label_" in html
    assert "index built for real" in html


def test_verified_page_draws_the_gate_the_table_and_the_chart(ui_db):  # noqa: F811
    at = run("views/verified.py")
    html = html_of(at)
    assert "verifier default 0.80" in html
    assert "Threshold unverified" not in html
    for label in ("Passed", "Held back", "Regressed"):
        assert label in html
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 6
    assert len(at.get("vega_lite_chart")) == 1
    # The worst miss in the fixture is the lineitem(l_shipdate) index: predicted 29.6x, verified 6.5x.
    assert (
        "Worst miss" in html
        and "lineitem (l_shipdate)" in html
        and "4.6x (overestimated)" in html
    )
    assert "never built" in html


@pytest.mark.parametrize(
    ("page", "message"),
    [
        ("workload.py", "No workload stored yet"),
        ("plan_diff.py", "No workload stored yet"),
        ("verified.py", "No workload stored yet"),
    ],
)
def test_empty_database_shows_an_empty_state(empty_ui_db, page, message):  # noqa: F811
    at = run(f"views/{page}")
    assert not at.exception
    assert message in html_of(at)
    assert "querycompass.workload" in html_of(at)  # names the step that fills the data


def test_workload_without_snapshots_names_the_collector(ui_db):  # noqa: F811
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60).run()
    at.get("button_group")[0].set_value("fixture_synthetic").run()
    assert not at.exception
    html = html_of(at)
    assert "No snapshots for fixture_synthetic yet" in html
    assert "querycompass.collector" in html
    assert (
        "Snapshots are stored for fixture_tpch" in html
    )  # points to the workload that has them


def test_more_than_two_workloads_use_a_dropdown_instead_of_a_clipped_button_row(
    ui_db,  # noqa: F811
    conn,
):
    conn.execute(
        "INSERT INTO qc.workload (name, pg_schema, scale_factor, generator_seed) VALUES ('tpch', 'public', 0.1, 42)"
    )
    conn.commit()
    st.cache_data.clear()
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert len(at.get("button_group")) == 0
    picker = at.selectbox[0]
    assert picker.options == ["fixture_tpch", "fixture_synthetic", "tpch"]
    picker.set_value("tpch").run()
    assert not at.exception and "No snapshots for tpch yet" in html_of(at)


def test_app_runs_navigation_and_header(ui_db):  # noqa: F811
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60).run()
    assert not at.exception
    html = html_of(at)
    assert "QueryCompass" in html and "Data from" in html
    assert at.session_state["workload_name"] == "fixture_tpch"
    assert "Queries by total time" in "\n".join(m.value for m in at.markdown)


def test_app_says_what_to_do_when_the_database_is_unreachable(monkeypatch):
    monkeypatch.setenv("QC_DBNAME", "qc_test_does_not_exist")
    st.cache_data.clear()
    at = AppTest.from_file(str(UI / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert "cannot read the database" in html_of(at)
    assert "docker compose up -d" in html_of(at)
