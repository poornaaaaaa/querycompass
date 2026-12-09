"""Tests for candidate extraction and generation.

The frozen cases in tests/fixtures/candidates/ are hand-built (see the README there): SQL, a plan in
PostgreSQL's EXPLAIN JSON shape, and the column uses worked out by reading the query. Most tests need
no database; the last group needs the throwaway database from conftest.py and is skipped without one.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

from querycompass.candidates import extract, generate
from querycompass.candidates.extract import ColumnUse
from querycompass.candidates.generate import Candidate, ExistingIndex
from querycompass.workload import synthetic

ROOT = Path(__file__).resolve().parent.parent
CASE_FILES = sorted(
    (ROOT / "tests" / "fixtures" / "candidates").glob("synthetic_*.json")
)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def catalog_from_ddl(ddl_texts):
    """{table: columns} read from the CREATE TABLE statements the project itself uses."""
    catalog = {}
    for text in ddl_texts:
        for match in re.finditer(
            r"CREATE TABLE (?:\w+\.)?(\w+) \((.*?)\n\s*\)", text, re.DOTALL
        ):
            table, body = match.groups()
            for line in body.splitlines():
                column = re.match(
                    r"\s+(\w+)\s+(?:integer|char|varchar|numeric|date)\b", line
                )
                if column:
                    catalog.setdefault(table, set()).add(column.group(1))
    return {t: frozenset(c) for t, c in catalog.items()}


CATALOG = catalog_from_ddl([*_load_script("load_tpch").DDL.values(), synthetic.DDL])

PRIMARY_KEYS = [
    ExistingIndex("region", ("r_regionkey",), True),
    ExistingIndex("nation", ("n_nationkey",), True),
    ExistingIndex("part", ("p_partkey",), True),
    ExistingIndex("supplier", ("s_suppkey",), True),
    ExistingIndex("partsupp", ("ps_partkey", "ps_suppkey"), True),
    ExistingIndex("customer", ("c_custkey",), True),
    ExistingIndex("orders", ("o_orderkey",), True),
    ExistingIndex("lineitem", ("l_orderkey", "l_linenumber"), True),
    ExistingIndex("users", ("user_id",), True),
    ExistingIndex("products", ("product_id",), True),
    ExistingIndex("events", ("event_id",), True),
]


def load_case(path):
    case = json.loads(path.read_text())
    case["expected"] = {ColumnUse(*triple) for triple in case["expected"]}
    return case


CASES = {p.stem: load_case(p) for p in CASE_FILES}


# ---------- extraction on frozen plans ----------


def test_there_are_at_least_five_frozen_cases():
    assert len(CASES) >= 5


def test_catalog_was_read_from_the_project_ddl():
    assert {"lineitem", "orders", "customer", "part", "events", "users"} <= set(CATALOG)
    assert "l_shipdate" in CATALOG["lineitem"] and "city" in CATALOG["events"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_sql_and_plan_together_give_the_expected_uses(name):
    case = CASES[name]
    result = extract.extract_column_uses(case["sql"], case["plan"], CATALOG)
    assert not result.warnings
    assert set(result.uses) == case["expected"]
    assert len(result.uses) == len(set(result.uses))  # no duplicates


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_source_alone_finds_part_of_the_answer_and_never_something_else(name):
    case = CASES[name]
    from_sql = set(extract.extract_from_sql(case["sql"], CATALOG))
    from_plan = set(extract.extract_from_plan(case["plan"], CATALOG, []))
    assert from_sql and from_plan
    assert from_sql <= case["expected"]
    assert from_plan <= case["expected"]
    assert from_sql | from_plan == case["expected"]


def test_plan_alone_still_works_when_sql_cannot_be_parsed():
    case = CASES["synthetic_q6_like"]
    result = extract.extract_column_uses("SELEC FROM WHERE ((", case["plan"], CATALOG)
    assert any("SQL could not be parsed" in w for w in result.warnings)
    assert set(result.uses) == {
        ColumnUse("lineitem", c, "range")
        for c in ("l_shipdate", "l_discount", "l_quantity")
    }


def test_sql_alone_works_without_a_plan_and_warns():
    case = CASES["synthetic_partkey_lookup"]
    result = extract.extract_column_uses(case["sql"], None, CATALOG)
    assert result.warnings == ("no plan stored, using the SQL only",)
    assert set(result.uses) == case["expected"]


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT 1 FROM orders WHERE o_orderkey <> 5", set()),  # not index-friendly
        ("SELECT 1 FROM orders WHERE NOT o_custkey = 5", set()),
        (
            "SELECT 1 FROM orders WHERE extract(year FROM o_orderdate) = 1995",
            set(),
        ),  # function of a column
        ("SELECT 1 FROM part WHERE p_type LIKE '%BRASS'", set()),  # leading wildcard
        (
            "SELECT 1 FROM part WHERE p_type LIKE 'PROMO%'",
            {ColumnUse("part", "p_type", "range")},
        ),
        (
            "SELECT 1 FROM orders WHERE 5 < o_custkey",
            {ColumnUse("orders", "o_custkey", "range")},
        ),  # value on the left
        (
            "SELECT 1 FROM orders o WHERE o.o_custkey = 7",
            {ColumnUse("orders", "o_custkey", "eq")},
        ),  # alias
        (
            "SELECT 1 FROM orders WHERE o_custkey IN (1, 2, 3)",
            {ColumnUse("orders", "o_custkey", "eq")},
        ),
        (
            "SELECT 1 FROM orders WHERE o_custkey > (SELECT avg(c_acctbal) FROM customer)",
            {ColumnUse("orders", "o_custkey", "range")},
        ),
        ("SELECT 1 FROM orders ORDER BY 1", set()),  # position, not a column
        (
            "SELECT 1 FROM orders WHERE no_such_column = 4",
            set(),
        ),  # not in the catalog: never guessed
    ],
)
def test_what_counts_as_a_use(sql, expected):
    assert set(extract.extract_from_sql(sql, CATALOG)) == expected


def test_unqualified_column_in_two_tables_is_skipped():
    catalog = {"a": frozenset({"id", "x"}), "b": frozenset({"id", "y"})}
    assert extract.extract_from_sql("SELECT 1 FROM a, b WHERE id = 3", catalog) == []
    assert extract.extract_from_sql("SELECT 1 FROM a, b WHERE x = 3", catalog) == [
        ColumnUse("a", "x", "eq")
    ]


# ---------- generation rules ----------


def uses(*triples):
    return [ColumnUse(*t) for t in triples]


def cols(candidates):
    return {c.columns for c in candidates}


def test_column_order_is_equality_then_join_then_group_then_order_then_range():
    found = generate.candidates_for_query(
        uses(
            ("t", "r", "range"),
            ("t", "o", "order"),
            ("t", "g", "group"),
            ("t", "j", "join"),
            ("t", "e", "eq"),
        ),
        prune_prefixes=False,
    )
    triples = {c.columns for c in found if len(c.columns) == 3}
    assert ("e", "j", "g") in triples  # equality, then join, then group
    assert ("g", "o", "r") in triples  # group, then order, then the range column last
    assert ("r", "o", "g") not in triples
    for candidate in (
        found
    ):  # whatever is generated follows that rank order, ties by first appearance
        ranks = [
            generate.ROLE_RANK[
                {"r": "range", "o": "order", "g": "group", "j": "join", "e": "eq"}[c]
            ]
            for c in candidate.columns
        ]
        assert ranks == sorted(ranks)
    assert not any(
        c.columns[0] == "r" and len(c.columns) > 1 for c in found
    )  # a range never leads


def test_two_range_only_columns_are_never_combined():
    found = generate.candidates_for_query(
        uses(("t", "a", "range"), ("t", "b", "range")), prune_prefixes=False
    )
    assert cols(found) == {("a",), ("b",)}


def test_widths_are_one_to_three():
    found = generate.candidates_for_query(
        uses(*[("t", c, "eq") for c in "abcde"]), prune_prefixes=False
    )
    assert {len(c.columns) for c in found} == {1, 2, 3}
    assert len(found) == 5 + 10 + 10  # C(5,1) + C(5,2) + C(5,3)


def test_r1_duplicates_are_merged():
    same_twice = uses(("t", "a", "eq"), ("t", "a", "group"), ("t", "b", "range"))
    found = generate.candidates_for_query(same_twice)
    assert len(found) == len(set(found))
    merged = generate.merge_candidates([found, found])
    assert merged == sorted(set(found))


def test_r2_candidates_covered_by_an_existing_index_are_dropped():
    found = generate.candidates_for_query(
        uses(("lineitem", "l_orderkey", "join"), ("lineitem", "l_shipdate", "range")),
        PRIMARY_KEYS,
        prune_prefixes=False,
    )
    assert cols(found) == {
        ("l_shipdate",),
        ("l_orderkey", "l_shipdate"),
    }  # (l_orderkey) is a prefix of the primary key


def test_r3_composites_with_a_unique_column_are_dropped():
    found = generate.candidates_for_query(
        uses(
            ("orders", "o_custkey", "join"),
            ("orders", "o_orderkey", "join"),
            ("orders", "o_orderdate", "range"),
        ),
        PRIMARY_KEYS,
        prune_prefixes=False,
    )
    assert cols(found) == {
        ("o_custkey",),
        ("o_orderdate",),
        ("o_custkey", "o_orderdate"),
    }


def test_r4_prefix_is_dropped_only_when_the_extension_is_all_equality_or_join():
    # a, b equality; c range:  (a) is dominated by (a, b); (a, b) and (b) are NOT dominated, because
    # the longer candidates add a range column; both are kept for the experiments to compare.
    found = generate.candidates_for_query(
        uses(("t", "a", "eq"), ("t", "b", "eq"), ("t", "c", "range"))
    )
    assert cols(found) == {
        ("b",),
        ("c",),
        ("a", "b"),
        ("a", "c"),
        ("b", "c"),
        ("a", "b", "c"),
    }


def test_r4_with_only_equality_columns_keeps_just_the_ends():
    found = generate.candidates_for_query(
        uses(("t", "a", "eq"), ("t", "b", "eq"), ("t", "c", "join"))
    )
    assert cols(found) == {("c",), ("a", "c"), ("b", "c"), ("a", "b", "c")}


def test_r4_keeps_a_prefix_when_the_extension_is_a_group_or_order_column():
    found = generate.candidates_for_query(uses(("t", "a", "eq"), ("t", "g", "group")))
    assert cols(found) == {("a",), ("g",), ("a", "g")}


def test_r4_never_crosses_tables_and_can_be_switched_off():
    two_tables = uses(("t", "a", "eq"), ("u", "a", "eq"), ("u", "b", "eq"))
    found = generate.candidates_for_query(two_tables)
    assert Candidate("t", ("a",)) in found  # (u.a) was dropped, (t.a) is untouched
    assert Candidate("u", ("a",)) not in found
    unpruned = generate.candidates_for_query(two_tables, prune_prefixes=False)
    assert Candidate("u", ("a",)) in unpruned


def test_q3_like_example_end_to_end():
    case = CASES["synthetic_q3_like"]
    result = extract.extract_column_uses(case["sql"], case["plan"], CATALOG)
    by_table = {}
    for candidate in generate.candidates_for_query(result.uses, PRIMARY_KEYS):
        by_table.setdefault(candidate.table, set()).add(candidate.columns)
    assert by_table["customer"] == {
        ("c_mktsegment",)
    }  # the primary key c_custkey is already indexed
    assert by_table["lineitem"] == {("l_shipdate",), ("l_orderkey", "l_shipdate")}
    assert by_table["orders"] == {
        ("o_orderdate",),
        ("o_shippriority",),
        ("o_custkey",),
        ("o_custkey", "o_orderdate"),
        ("o_custkey", "o_shippriority"),
        ("o_orderdate", "o_shippriority"),
        ("o_custkey", "o_orderdate", "o_shippriority"),
    }


def test_generation_is_deterministic():
    case = CASES["synthetic_q3_like"]
    runs = []
    for _ in range(2):
        result = extract.extract_column_uses(case["sql"], case["plan"], CATALOG)
        runs.append(generate.candidates_for_query(result.uses, PRIMARY_KEYS))
    assert runs[0] == runs[1]


def test_every_candidate_over_all_cases_uses_only_known_columns():
    for case in CASES.values():
        result = extract.extract_column_uses(case["sql"], case["plan"], CATALOG)
        for candidate in generate.candidates_for_query(result.uses, PRIMARY_KEYS):
            assert set(candidate.columns) <= CATALOG[candidate.table]
            assert 1 <= len(candidate.columns) <= generate.MAX_WIDTH
            assert len(set(candidate.columns)) == len(candidate.columns)


# ---------- tests that need a PostgreSQL server ----------


@pytest.fixture
def loaded(conn, tmp_path):
    """Schema synth loaded at small scale and the synthetic workload recorded in qc."""
    from querycompass.workload.store import record_workload

    params = synthetic.Params(seed=42, scale=0.02)
    synthetic.write_data_files(params, tmp_path)
    synthetic.load_into_postgres(conn, tmp_path / synthetic.data_dir_name(42))
    workload = synthetic.generate(42, n_queries=60, scale=0.02)
    record_workload(conn, workload)
    return workload


def test_catalog_and_existing_indexes_are_read_from_postgres(conn, loaded):
    from querycompass.candidates import store

    catalog = store.load_catalog(conn, "synth")
    assert catalog["events"] >= {"event_id", "country", "city", "created_at"}
    indexes = store.load_existing_indexes(conn, "synth")
    assert ExistingIndex("events", ("event_id",), True) in indexes


def test_generating_for_a_workload_stores_candidates_once(conn, loaded):
    from querycompass.candidates import store

    first = store.generate_for_workload(conn, loaded.name)
    assert first.queries == 60 and first.plans_captured == 60
    assert first.inserted == first.generated > 0
    stored = conn.execute("SELECT count(*) FROM qc.candidate_index").fetchone()[0]
    assert stored == first.generated
    second = store.generate_for_workload(conn, loaded.name)
    assert (second.inserted, second.already_stored) == (0, first.generated)
    assert (
        conn.execute("SELECT count(*) FROM qc.candidate_index").fetchone()[0] == stored
    )
    assert conn.execute("SELECT count(*) FROM qc.plan_capture").fetchone()[0] == 60


def test_stored_candidates_have_ordered_columns_and_skip_primary_keys(conn, loaded):
    from querycompass.candidates import store

    store.generate_for_workload(conn, loaded.name)
    rows = conn.execute(
        "SELECT c.table_name, array_agg(k.column_name ORDER BY k.position) "
        "FROM qc.candidate_index c JOIN qc.candidate_index_column k USING (candidate_id) "
        "GROUP BY c.candidate_id, c.table_name"
    ).fetchall()
    assert rows
    assert ("events", ["event_id"]) not in rows and ("users", ["user_id"]) not in rows
    assert all(1 <= len(columns) <= 3 for _, columns in rows)


def test_dry_run_stores_nothing(conn, loaded):
    from querycompass.candidates import store

    report = store.generate_for_workload(conn, loaded.name, store=False)
    assert report.generated > 0 and report.inserted == 0
    assert conn.execute("SELECT count(*) FROM qc.candidate_index").fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM qc.plan_capture").fetchone()[0] == 0


# ---------- review fixes: subplans, correlated subqueries, NOT LIKE, B-tree only ----------


def plan_with_filter(relation, alias, text):
    return [
        {
            "Plan": {
                "Node Type": "Seq Scan",
                "Relation Name": relation,
                "Alias": alias,
                "Filter": text,
            }
        }
    ]


@pytest.mark.parametrize(
    "text",
    [
        "((o_totalprice > (SubPlan 1)) AND (o_orderstatus = 'F'::bpchar))",
        "((o_totalprice > (InitPlan 1).col1) AND (o_orderstatus = 'F'::bpchar))",
        "((o_orderstatus = 'F'::bpchar) AND (o_totalprice > (hashed SubPlan 2)))",
    ],
)
def test_a_subplan_reference_does_not_hide_the_other_conditions(text):
    warnings = []
    found = set(
        extract.extract_from_plan(
            plan_with_filter("orders", "orders", text), CATALOG, warnings
        )
    )
    assert ColumnUse("orders", "o_orderstatus", "eq") in found
    assert (
        ColumnUse("orders", "o_totalprice", "range") in found
    )  # a subplan value is a constant
    assert warnings == []


def test_pg17_any_with_a_hashed_subplan_is_an_equality():
    text = "(ANY (ps_suppkey = (hashed SubPlan 1).col1))"
    found = extract.extract_from_plan(
        plan_with_filter("partsupp", "partsupp", text), CATALOG, []
    )
    assert found == [ColumnUse("partsupp", "ps_suppkey", "eq")]


def test_one_unreadable_part_keeps_the_rest_and_warns():
    text = "((o_orderstatus = 'F'::bpchar) AND (o_comment @@@ ))"
    warnings = []
    found = extract.extract_from_plan(
        plan_with_filter("orders", "orders", text), CATALOG, warnings
    )
    assert found == [ColumnUse("orders", "o_orderstatus", "eq")]
    assert len(warnings) == 1


def test_and_inside_quotes_or_parentheses_is_not_a_split_point():
    assert extract._conjuncts("((a = 'x AND y') AND (b IN (1, 2)))") == [
        "(a = 'x AND y')",
        "(b IN (1, 2))",
    ]
    assert extract._conjuncts("((a = 1) OR (b = 2))") == ["(a = 1) OR (b = 2)"]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1 FROM part WHERE p_name NOT LIKE 'forest%'",
        "SELECT 1 FROM part WHERE NOT p_name LIKE 'forest%'",
    ],
)
def test_not_like_is_not_a_range_on_the_sql_side(sql):
    assert extract.extract_from_sql(sql, CATALOG) == []


def test_not_like_is_not_a_range_on_the_plan_side():
    plan = plan_with_filter("part", "part", "(p_name !~~ 'forest%'::text)")
    assert extract.extract_from_plan(plan, CATALOG, []) == []


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders o WHERE EXISTS (SELECT 1 FROM lineitem l WHERE l.l_orderkey = o.o_orderkey)",
        "SELECT * FROM orders WHERE EXISTS (SELECT 1 FROM lineitem WHERE l_orderkey = o_orderkey)",
    ],
)
def test_correlated_subquery_resolves_names_of_the_outer_select(sql):
    found = set(extract.extract_from_sql(sql, CATALOG))
    assert {
        ColumnUse("lineitem", "l_orderkey", "join"),
        ColumnUse("orders", "o_orderkey", "join"),
    } <= found


def test_inner_select_wins_over_the_outer_one_and_ambiguity_is_never_guessed():
    catalog = {
        "a": frozenset({"id", "x"}),
        "b": frozenset({"id", "y"}),
        "c": frozenset({"id"}),
    }
    inner_first = "SELECT 1 FROM a WHERE EXISTS (SELECT 1 FROM b WHERE id = 3)"
    assert extract.extract_from_sql(inner_first, catalog) == [
        ColumnUse("b", "id", "eq")
    ]
    ambiguous = "SELECT 1 FROM a WHERE EXISTS (SELECT 1 FROM b, c WHERE id = 3)"
    assert extract.extract_from_sql(ambiguous, catalog) == []
    outer_alias = "SELECT 1 FROM a t WHERE EXISTS (SELECT 1 FROM b WHERE b.y = t.x)"
    assert set(extract.extract_from_sql(outer_alias, catalog)) == {
        ColumnUse("b", "y", "join"),
        ColumnUse("a", "x", "join"),
    }


def test_only_btree_indexes_count_as_existing(conn):
    from querycompass.candidates import store

    conn.execute(
        "CREATE SCHEMA s; CREATE TABLE s.t (id integer PRIMARY KEY, u integer, v integer, w integer)"
    )
    conn.execute("CREATE INDEX ON s.t USING hash (u)")
    conn.execute("CREATE INDEX ON s.t USING brin (v)")
    conn.execute("CREATE INDEX ON s.t (w)")
    found = store.load_existing_indexes(conn, "s")
    assert {index.columns for index in found} == {("id",), ("w",)}


# ---------- the command line ----------


def test_command_line_dry_run_and_store(empty_db, conn, loaded, capsys):
    from querycompass.candidates.__main__ import main

    conn.commit()  # the command opens its own connection
    name = empty_db["dbname"]
    assert main(["--workload", loaded.name, "--dbname", name, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "60 queries" in out and "dry run: nothing stored" in out
    assert conn.execute("SELECT count(*) FROM qc.candidate_index").fetchone()[0] == 0

    assert main(["--workload", loaded.name, "--dbname", name]) == 0
    stored = conn.execute("SELECT count(*) FROM qc.candidate_index").fetchone()[0]
    assert (
        stored > 0
        and f"stored: {stored} new, 0 already there" in capsys.readouterr().out
    )


def test_command_line_reports_an_unknown_workload(empty_db, conn, capsys):
    from querycompass.candidates.__main__ import main

    assert main(["--workload", "no_such_workload", "--dbname", empty_db["dbname"]]) == 1
    assert "found 0" in capsys.readouterr().err
