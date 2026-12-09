"""A few hand-made rows for tests and screenshots, written only into a throwaway test database.

The builder refuses to run unless the database name starts with qc_test_, so it can never put
sample rows into the real qc schema. The numbers are invented for layout and tests; they are not
results and must never appear in a report.
"""

from __future__ import annotations

import psycopg
from psycopg.types.json import Jsonb

PREFIX = "qc_test_"


def _plan(
    node_type: str, cost: float, rows: int, plans: list | None = None, **extra
) -> dict:
    node = {"Node Type": node_type, "Total Cost": cost, "Plan Rows": rows, **extra}
    if plans:
        node["Plans"] = plans
    return node


def _seq(relation: str, cost: float, rows: int, **extra) -> dict:
    return _plan("Seq Scan", cost, rows, **{"Relation Name": relation, **extra})


def baseline_plan(analyze: bool) -> list:
    """Hash Join of orders and customer, orders read by a Seq Scan."""
    t = (
        (lambda ms: {"Actual Total Time": ms, "Actual Loops": 1})
        if analyze
        else (lambda ms: {})
    )
    return [
        {
            "Plan": _plan(
                "Hash Join",
                1520.4,
                420,
                [
                    _seq("orders", 980.0, 15000, **t(41.0)),
                    _plan(
                        "Hash",
                        100.0,
                        1500,
                        [_seq("customer", 85.0, 1500, **t(2.1))],
                        **t(2.9),
                    ),
                ],
                **t(58.5),
            )
        }
    ]


def indexed_plan(analyze: bool, index: str) -> list:
    """The same join with orders read through the new index."""
    t = (
        (lambda ms: {"Actual Total Time": ms, "Actual Loops": 1})
        if analyze
        else (lambda ms: {})
    )
    scan = _plan(
        "Index Scan",
        212.6,
        420,
        **{"Relation Name": "orders", "Index Name": index},
        **t(4.4),
    )
    return [
        {
            "Plan": _plan(
                "Hash Join",
                398.2,
                420,
                [
                    scan,
                    _plan(
                        "Hash",
                        100.0,
                        1500,
                        [_seq("customer", 85.0, 1500, **t(2.1))],
                        **t(2.9),
                    ),
                ],
                **t(9.7),
            )
        }
    ]


def build(conn: psycopg.Connection) -> dict:
    """Insert two workloads, snapshots, plans, experiments and verifier decisions. Returns ids."""
    name = conn.info.dbname
    if not name.startswith(PREFIX):
        raise RuntimeError(
            f"refusing to write test rows into {name!r}: not a {PREFIX}* database"
        )
    one = lambda sql, *params: conn.execute(sql, params).fetchone()[0]
    wa = one(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES (%s, 0.1, 42) RETURNING workload_id",
        "fixture_tpch",
    )
    wb = one(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES (%s, 0.1, 42) RETURNING workload_id",
        "fixture_synthetic",
    )
    texts = [
        (
            "q3_shipping",
            "SELECT o.o_orderkey, c.c_name FROM orders o JOIN customer c ON c.c_custkey = o.o_custkey WHERE o.o_orderdate < DATE '1995-03-15' AND c.c_mktsegment = 'BUILDING' ORDER BY o.o_orderkey",
        ),
        (
            "q6_revenue",
            "SELECT sum(l_extendedprice * l_discount) FROM lineitem WHERE l_shipdate >= DATE '1994-01-01' AND l_shipdate < DATE '1995-01-01' AND l_discount BETWEEN 0.05 AND 0.07",
        ),
        (
            "q1_summary",
            "SELECT l_returnflag, l_linestatus, sum(l_quantity), avg(l_extendedprice) FROM lineitem WHERE l_shipdate <= DATE '1998-09-02' GROUP BY l_returnflag, l_linestatus",
        ),
        (
            "q14_promo",
            "SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%' THEN l_extendedprice ELSE 0 END) / sum(l_extendedprice) FROM lineitem JOIN part ON p_partkey = l_partkey WHERE l_shipdate >= DATE '1995-09-01'",
        ),
        (
            "q12_modes",
            "SELECT l_shipmode, count(*) FROM orders JOIN lineitem ON l_orderkey = o_orderkey WHERE l_shipmode IN ('MAIL', 'SHIP') GROUP BY l_shipmode",
        ),
        (
            "q5_local",
            "SELECT n_name, sum(l_extendedprice) FROM customer JOIN orders ON o_custkey = c_custkey JOIN lineitem ON l_orderkey = o_orderkey JOIN nation ON n_nationkey = c_nationkey GROUP BY n_name",
        ),
    ]
    totals = [
        (240, 4180.0),
        (60, 2290.0),
        (12, 910.0),
        (300, 540.0),
        (95, 410.0),
        (8, 96.0),
    ]
    queries = []
    for (template, text), (calls, total) in zip(texts, totals, strict=True):
        qid = one(
            "INSERT INTO qc.query (workload_id, template_name, query_text) VALUES (%s, %s, %s) RETURNING query_id",
            wa, template, text,
        )  # fmt: skip
        conn.execute(
            "INSERT INTO qc.snapshot (query_id, snapshot_no, calls, total_exec_time_ms, rows_returned, shared_blks_hit, shared_blks_read) "
            "VALUES (%s, 1, %s, %s, 100, 1000, 10)",
            (qid, calls, total),
        )
        queries.append(qid)
    other = one(
        "INSERT INTO qc.query (workload_id, template_name, query_text) VALUES (%s, 'skew_a', 'SELECT 1 FROM synth.events') RETURNING query_id",
        wb,
    )
    candidates = {}
    for key, table, cols, size in [
        ("orders_cust", "orders", ["o_custkey"], 1_409_024),
        ("lineitem_ship", "lineitem", ["l_shipdate"], 2_039_808),
        ("part_type", "part", ["p_type"], 163_840),
        ("customer_seg", "customer", ["c_mktsegment"], 57_344),
        ("lineitem_mode", "lineitem", ["l_shipmode"], 1_433_600),
        ("orders_date", "orders", ["o_orderdate", "o_custkey"], 1_900_000),
    ]:
        cid = one(
            "INSERT INTO qc.candidate_index (workload_id, table_name, size_bytes) VALUES (%s, %s, %s) RETURNING candidate_id",
            wa, table, size,
        )  # fmt: skip
        for pos, col in enumerate(cols, start=1):
            conn.execute(
                "INSERT INTO qc.candidate_index_column VALUES (%s, %s, %s)",
                (cid, pos, col),
            )
        candidates[key] = cid
    # Plans and experiments for the first candidate and the first query (the plan-diff example).
    cid, qid = candidates["orders_cust"], queries[0]
    index = f"qc_label_{cid}"
    for kind, analyze, candidate, plan in [
        ("baseline", False, None, baseline_plan(False)),
        ("baseline", True, None, baseline_plan(True)),
        ("hypothetical", False, cid, indexed_plan(False, index)),
        ("built", True, cid, indexed_plan(True, index)),
    ]:
        conn.execute(
            "INSERT INTO qc.plan_capture (query_id, candidate_id, plan_kind, with_analyze, plan_json) "
            "VALUES (%s, %s, %s, %s, %s::jsonb)",
            (qid, candidate, kind, analyze, Jsonb(plan)),
        )
    for q, without, with_ in [
        (qid, 58.5, 9.7),
        (queries[1], 31.0, 29.0),
        (queries[2], 12.0, 14.5),
    ]:
        conn.execute(
            "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed, median_ms_without, median_ms_with, "
            "shared_hit_without, shared_read_without, shared_hit_with, shared_read_with) "
            "VALUES (%s, %s, 'ok', 5, 42, %s, %s, 900, 10, 300, 5)",
            (q, cid, without, with_),
        )
    model = one(
        "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, feature_names, artifact_path) "
        "VALUES ('lightgbm_ensemble', 'fixture', %s, 42, '[]'::jsonb, 'none') RETURNING model_version_id",
        wb,
    )
    budget = 2_170_061
    # (candidate, confidence, predicted, status, verified): two Passed, two Held back, one Regressed.
    decisions = [
        ("lineitem_ship", 0.97, 29.6, "verified", 6.5),
        ("orders_cust", 0.91, 13.5, "verified", 6.1),
        ("part_type", 0.71, 1.6, "rejected", None),
        ("customer_seg", 0.62, 1.2, "rejected", None),
        ("lineitem_mode", 0.88, 2.4, "rejected", 0.8),
        ("orders_date", 0.84, 3.1, "verified", 3.4),
    ]
    for rank, (key, confidence, predicted, status, verified) in enumerate(
        decisions, start=1
    ):
        for method, row_status, value in (
            ("learned", "proposed", None),
            ("learned_verified", status, verified),
        ):
            conn.execute(
                "INSERT INTO qc.recommendation (candidate_id, method, model_version_id, storage_budget_bytes, rank_no, "
                "score, confidence, status, verified_speedup) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    candidates[key],
                    method,
                    model,
                    budget,
                    rank,
                    predicted,
                    confidence,
                    row_status,
                    value,
                ),
            )
    conn.commit()
    return {
        "workload": wa,
        "other_workload": wb,
        "queries": queries,
        "other_query": other,
        "candidates": candidates,
        "model": model,
    }
