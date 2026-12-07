"""Workload A: parametrized TPC-H style queries (predicates on lineitem, orders, customer, part).

12 templates, cycled in order, so the default 300 queries are 25 of each template.
Constants are drawn from the value ranges the TPC-H generator really produces, so the
queries return rows on the data loaded by scripts/load_tpch.py. Keys are bounded by the
scale factor. The queries are plain TPC-H tables only (primary keys, no secondary indexes),
so many of them are good index candidates on purpose.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta

from querycompass.workload.common import (
    Workload,
    generate_queries,
    rng_for,
    workload_name,
)

BASE_NAME = "tpch_templates"
DEFAULT_QUERIES = 300
DEFAULT_SCALE_FACTOR = 0.1

SEGMENTS = ["AUTOMOBILE", "BUILDING", "FURNITURE", "HOUSEHOLD", "MACHINERY"]
SHIP_MODES = ["AIR", "FOB", "MAIL", "RAIL", "REG AIR", "SHIP", "TRUCK"]
RETURN_FLAGS = ["A", "N", "R"]

FIRST_DATE = date(1992, 1, 1)
LAST_ORDER_DATE = date(1998, 8, 2)
LAST_SHIP_DATE = date(1998, 11, 30)


@dataclass(frozen=True)
class Context:
    """Key ranges that depend on the scale factor (TPC-H row counts per scale factor 1)."""

    n_part: int
    n_customer: int
    n_supplier: int


def make_context(scale_factor: float) -> Context:
    return Context(
        n_part=max(1, int(200_000 * scale_factor)),
        n_customer=max(1, int(150_000 * scale_factor)),
        n_supplier=max(1, int(10_000 * scale_factor)),
    )


def random_date(rng: random.Random, first: date, last: date) -> str:
    return (first + timedelta(days=rng.randint(0, (last - first).days))).isoformat()


def hundredths(value: int) -> str:
    """Integer hundredths as a decimal literal: 7 -> '0.07'. Avoids float formatting."""
    return f"{value // 100}.{value % 100:02d}"


# ---------- templates: each returns one SQL string ----------


def lineitem_shipdate_range(rng: random.Random, c: Context) -> str:
    d = random_date(rng, FIRST_DATE, date(1998, 6, 30))
    days = rng.randint(7, 90)
    return f"""
        SELECT l_returnflag, l_linestatus, count(*) AS cnt, sum(l_extendedprice) AS revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '{d}' AND l_shipdate < DATE '{d}' + INTERVAL '{days} days'
        GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus"""


def q6_like(rng: random.Random, c: Context) -> str:
    d = random_date(rng, FIRST_DATE, date(1997, 12, 31))
    discount = rng.randint(2, 8)
    quantity = rng.randint(20, 30)
    return f"""
        SELECT sum(l_extendedprice * l_discount) AS revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '{d}' AND l_shipdate < DATE '{d}' + INTERVAL '1 year'
          AND l_discount BETWEEN {hundredths(discount - 1)} AND {hundredths(discount + 1)}
          AND l_quantity < {quantity}"""


def lineitem_partkey_lookup(rng: random.Random, c: Context) -> str:
    part = rng.randint(1, c.n_part)
    d = random_date(rng, FIRST_DATE, LAST_SHIP_DATE)
    return f"""
        SELECT l_orderkey, l_linenumber, l_quantity, l_extendedprice
        FROM lineitem
        WHERE l_partkey = {part} AND l_shipdate >= DATE '{d}'"""


def lineitem_suppkey_flag(rng: random.Random, c: Context) -> str:
    supplier = rng.randint(1, c.n_supplier)
    flag = rng.choice(RETURN_FLAGS)
    mode = rng.choice(SHIP_MODES)
    return f"""
        SELECT count(*) AS cnt, sum(l_quantity) AS quantity
        FROM lineitem
        WHERE l_suppkey = {supplier} AND l_returnflag = '{flag}' AND l_shipmode = '{mode}'"""


def orders_date_range(rng: random.Random, c: Context) -> str:
    d = random_date(rng, FIRST_DATE, date(1998, 4, 30))
    return f"""
        SELECT o_orderpriority, count(*) AS order_count
        FROM orders
        WHERE o_orderdate >= DATE '{d}' AND o_orderdate < DATE '{d}' + INTERVAL '3 months'
        GROUP BY o_orderpriority ORDER BY o_orderpriority"""


def orders_custkey(rng: random.Random, c: Context) -> str:
    customer = rng.randint(1, c.n_customer)
    if customer % 3 == 0:  # TPC-H gives no orders to every third customer
        customer = customer - 1 if customer > 1 else customer + 1
    d = random_date(rng, FIRST_DATE, date(1996, 12, 31))
    return f"""
        SELECT o_orderkey, o_orderdate, o_totalprice
        FROM orders
        WHERE o_custkey = {customer} AND o_orderdate >= DATE '{d}'
        ORDER BY o_orderdate"""


def customer_segment_nation(rng: random.Random, c: Context) -> str:
    segment = rng.choice(SEGMENTS)
    nation = rng.randint(0, 24)
    balance = rng.randint(0, 9000)
    return f"""
        SELECT c_custkey, c_name, c_acctbal
        FROM customer
        WHERE c_mktsegment = '{segment}' AND c_nationkey = {nation} AND c_acctbal > {balance}"""


def part_brand_size(rng: random.Random, c: Context) -> str:
    brand = f"Brand#{rng.randint(1, 5)}{rng.randint(1, 5)}"
    low = rng.randint(1, 40)
    high = low + rng.randint(0, 10)
    return f"""
        SELECT p_partkey, p_name, p_retailprice
        FROM part
        WHERE p_brand = '{brand}' AND p_size BETWEEN {low} AND {high}"""


def q3_like(rng: random.Random, c: Context) -> str:
    segment = rng.choice(SEGMENTS)
    d = random_date(rng, date(1993, 1, 1), date(1997, 12, 31))
    return f"""
        SELECT l_orderkey, sum(l_extendedprice * (1 - l_discount)) AS revenue,
               o_orderdate, o_shippriority
        FROM customer, orders, lineitem
        WHERE c_mktsegment = '{segment}' AND c_custkey = o_custkey AND l_orderkey = o_orderkey
          AND o_orderdate < DATE '{d}' AND l_shipdate > DATE '{d}'
        GROUP BY l_orderkey, o_orderdate, o_shippriority
        ORDER BY revenue DESC, o_orderdate LIMIT 10"""


def q12_like(rng: random.Random, c: Context) -> str:
    first, second = rng.sample(SHIP_MODES, 2)
    d = random_date(rng, FIRST_DATE, date(1997, 12, 31))
    return f"""
        SELECT l_shipmode,
               sum(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH'
                        THEN 1 ELSE 0 END) AS high_line_count,
               sum(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH'
                        THEN 1 ELSE 0 END) AS low_line_count
        FROM orders, lineitem
        WHERE o_orderkey = l_orderkey AND l_shipmode IN ('{first}', '{second}')
          AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
          AND l_receiptdate >= DATE '{d}' AND l_receiptdate < DATE '{d}' + INTERVAL '1 year'
        GROUP BY l_shipmode ORDER BY l_shipmode"""


def q14_like(rng: random.Random, c: Context) -> str:
    d = random_date(rng, FIRST_DATE, date(1998, 10, 31))
    return f"""
        SELECT 100.00 * sum(CASE WHEN p_type LIKE 'PROMO%'
                                 THEN l_extendedprice * (1 - l_discount) ELSE 0 END)
               / sum(l_extendedprice * (1 - l_discount)) AS promo_revenue
        FROM lineitem, part
        WHERE l_partkey = p_partkey
          AND l_shipdate >= DATE '{d}' AND l_shipdate < DATE '{d}' + INTERVAL '1 month'"""


def customer_orders_join(rng: random.Random, c: Context) -> str:
    nation = rng.randint(0, 24)
    d = random_date(rng, FIRST_DATE, date(1998, 2, 28))
    return f"""
        SELECT c_name, sum(o_totalprice) AS total
        FROM customer, orders
        WHERE c_custkey = o_custkey AND c_nationkey = {nation}
          AND o_orderdate >= DATE '{d}' AND o_orderdate < DATE '{d}' + INTERVAL '6 months'
        GROUP BY c_name ORDER BY total DESC LIMIT 20"""


TEMPLATES = [
    ("lineitem_shipdate_range", lineitem_shipdate_range),
    ("q6_like", q6_like),
    ("lineitem_partkey_lookup", lineitem_partkey_lookup),
    ("lineitem_suppkey_flag", lineitem_suppkey_flag),
    ("orders_date_range", orders_date_range),
    ("orders_custkey", orders_custkey),
    ("customer_segment_nation", customer_segment_nation),
    ("part_brand_size", part_brand_size),
    ("q3_like", q3_like),
    ("q12_like", q12_like),
    ("q14_like", q14_like),
    ("customer_orders_join", customer_orders_join),
]


def generate(
    seed: int,
    n_queries: int = DEFAULT_QUERIES,
    scale_factor: float = DEFAULT_SCALE_FACTOR,
) -> Workload:
    """Generate workload A. The same arguments always give the same queries."""
    rng = rng_for("tpch-queries", seed)
    queries = generate_queries(TEMPLATES, rng, make_context(scale_factor), n_queries)
    return Workload(
        name=workload_name(BASE_NAME, seed),
        seed=seed,
        pg_schema="public",
        scale_factor=scale_factor,
        description=(
            f"Workload A: {len(queries)} parametrized TPC-H queries from {len(TEMPLATES)} "
            "templates, predicates on lineitem, orders, customer and part."
        ),
        queries=queries,
    )
