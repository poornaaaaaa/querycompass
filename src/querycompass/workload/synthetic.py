"""Workload B: a synthetic schema with skewed (Zipf) and correlated columns.

Schema `synth` has three tables: users, products and events. Primary keys only, no other
index, so the advisor has something to find. The data is built to break the planner's
independence assumption:
  skew         user_id, product_id, country and category follow Zipf distributions, and
               created_at is concentrated on recent dates;
  correlation  city determines country (city = country*10 + 0..9); status follows category
               (80% of rows); device follows country (70% of rows); brand follows category;
               segment follows country.
events deliberately repeats country and category from users and products. That is
denormalized on purpose: it is what puts correlated columns into one table, and it is test
data, not the qc metadata schema.

Everything is generated from the seed, so data files and queries are reproducible.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import psycopg
from psycopg import sql

from querycompass.workload.common import (
    Workload,
    Zipf,
    generate_queries,
    rng_for,
    workload_name,
    write_text,
)

BASE_NAME = "synthetic_skew"
PG_SCHEMA = "synth"
DEFAULT_QUERIES = 300
DEFAULT_SCALE = 1.0

N_COUNTRIES = 50
CITIES_PER_COUNTRY = 10
N_CATEGORIES = 40
BRANDS_PER_CATEGORY = 5
N_STATUSES = 5
N_DEVICES = 4
N_SEGMENTS = 8
EVENT_START = date(2020, 1, 1)
EVENT_DAYS = 1500
SIGNUP_START = date(2015, 1, 1)
SIGNUP_DAYS = 3000

TABLES = ["users", "products", "events"]

DDL = f"""\
DROP SCHEMA IF EXISTS {PG_SCHEMA} CASCADE;
CREATE SCHEMA {PG_SCHEMA};

CREATE TABLE {PG_SCHEMA}.users (
    user_id     integer PRIMARY KEY,
    country_id  integer NOT NULL,
    segment     integer NOT NULL,
    signup_date date    NOT NULL
);

CREATE TABLE {PG_SCHEMA}.products (
    product_id integer PRIMARY KEY,
    category   integer NOT NULL,
    brand      integer NOT NULL,
    price      numeric(10, 2) NOT NULL
);

CREATE TABLE {PG_SCHEMA}.events (
    event_id   integer PRIMARY KEY,
    user_id    integer NOT NULL,
    product_id integer NOT NULL,
    country    integer NOT NULL,
    city       integer NOT NULL,
    category   integer NOT NULL,
    status     integer NOT NULL,
    device     integer NOT NULL,
    created_at date    NOT NULL,
    amount     numeric(12, 2) NOT NULL
);
"""


@dataclass(frozen=True)
class Params:
    """Table sizes for one seed and scale (scale 1.0 is 20k users, 5k products, 200k events)."""

    seed: int
    scale: float

    @property
    def n_users(self) -> int:
        return max(100, int(20_000 * self.scale))

    @property
    def n_products(self) -> int:
        return max(50, int(5_000 * self.scale))

    @property
    def n_events(self) -> int:
        return max(1_000, int(200_000 * self.scale))


def permutation(n: int, label: str, seed: int) -> list[int]:
    """Ids 1..n in a seeded random order, so the hot (most frequent) ids are not 1, 2, 3."""
    ids = list(range(1, n + 1))
    rng_for(label, seed).shuffle(ids)
    return ids


def cents(value: int) -> str:
    """Integer cents as a decimal string: 1234 -> '12.34'."""
    return f"{value // 100}.{value % 100:02d}"


def recent_day(rng: random.Random) -> int:
    """Day offset in 0..EVENT_DAYS, concentrated near the end (recent dates)."""
    return int(EVENT_DAYS * (1 - rng.random() ** 3))


# ---------- data ----------


def generate_tables(params: Params) -> dict[str, list[tuple[str, ...]]]:
    """Rows of every table as tuples of strings, in a fixed order."""
    rng = rng_for("synthetic-data", params.seed)
    country_zipf = Zipf(N_COUNTRIES, 1.1)
    category_zipf = Zipf(N_CATEGORIES, 1.0)
    user_zipf = Zipf(params.n_users, 1.2)
    product_zipf = Zipf(params.n_products, 1.0)
    user_order = permutation(params.n_users, "synthetic-user-order", params.seed)
    product_order = permutation(
        params.n_products, "synthetic-product-order", params.seed
    )

    users: list[tuple[str, ...]] = []
    user_country: list[int] = []
    for user_id in range(1, params.n_users + 1):
        country = country_zipf.sample(rng) - 1
        segment = (country * 3 + rng.randrange(2)) % N_SEGMENTS
        signup = SIGNUP_START + timedelta(days=rng.randrange(SIGNUP_DAYS))
        user_country.append(country)
        users.append((str(user_id), str(country), str(segment), signup.isoformat()))

    products: list[tuple[str, ...]] = []
    product_category: list[int] = []
    for product_id in range(1, params.n_products + 1):
        category = category_zipf.sample(rng) - 1
        brand = category * BRANDS_PER_CATEGORY + rng.randrange(BRANDS_PER_CATEGORY)
        price = max(100, int(rng.lognormvariate(4.0, 0.8) * 100))
        product_category.append(category)
        products.append((str(product_id), str(category), str(brand), cents(price)))

    events: list[tuple[str, ...]] = []
    for event_id in range(1, params.n_events + 1):
        user_id = user_order[user_zipf.sample(rng) - 1]
        product_id = product_order[product_zipf.sample(rng) - 1]
        country = user_country[user_id - 1]
        city = country * CITIES_PER_COUNTRY + rng.randrange(CITIES_PER_COUNTRY)
        category = product_category[product_id - 1]
        if rng.random() < 0.8:
            status = (category + rng.randrange(2)) % N_STATUSES
        else:
            status = rng.randrange(N_STATUSES)
        if rng.random() < 0.7:
            device = country % N_DEVICES
        else:
            device = rng.randrange(N_DEVICES)
        created = EVENT_START + timedelta(days=recent_day(rng))
        amount = max(1, int(rng.lognormvariate(3.0, 1.2) * 100))
        events.append(
            (
                str(event_id),
                str(user_id),
                str(product_id),
                str(country),
                str(city),
                str(category),
                str(status),
                str(device),
                created.isoformat(),
                cents(amount),
            )
        )
    return {"users": users, "products": products, "events": events}


def data_dir_name(seed: int) -> str:
    return f"{workload_name(BASE_NAME, seed)}_data"


def write_data_files(params: Params, out_dir: Path) -> dict[str, str]:
    """Write <name>_schema.sql and <name>_data/<table>.csv. Returns {file name: sha256}."""
    name = workload_name(BASE_NAME, params.seed)
    digests = {f"{name}_schema.sql": write_text(out_dir / f"{name}_schema.sql", DDL)}
    for table, rows in generate_tables(params).items():
        text = "".join(",".join(row) + "\n" for row in rows)
        path = out_dir / data_dir_name(params.seed) / f"{table}.csv"
        digests[f"{data_dir_name(params.seed)}/{table}.csv"] = write_text(path, text)
    return digests


def load_into_postgres(conn: psycopg.Connection, data_dir: Path) -> dict[str, int]:
    """Recreate schema synth (dropping the old one) and COPY the CSV files in. Returns row counts."""
    conn.execute(sql.SQL(DDL))
    for table in TABLES:
        statement = sql.SQL("COPY {}.{} FROM STDIN WITH (FORMAT csv)").format(
            sql.Identifier(PG_SCHEMA), sql.Identifier(table)
        )
        with (
            conn.cursor() as cur,
            cur.copy(statement) as copy,
            (data_dir / f"{table}.csv").open("rb") as handle,
        ):
            while chunk := handle.read(1024 * 1024):
                copy.write(chunk)
    conn.commit()
    conn.autocommit = (
        True  # ANALYZE cannot run inside a transaction block on some setups
    )
    for table in TABLES:
        conn.execute(
            sql.SQL("ANALYZE {}.{}").format(
                sql.Identifier(PG_SCHEMA), sql.Identifier(table)
            )
        )
    conn.autocommit = False
    counts = {}
    for table in TABLES:
        row = conn.execute(
            sql.SQL("SELECT count(*) FROM {}.{}").format(
                sql.Identifier(PG_SCHEMA), sql.Identifier(table)
            )
        ).fetchone()
        assert row is not None
        counts[table] = row[0]
    return counts


# ---------- queries ----------


@dataclass(frozen=True)
class Context:
    """Samplers that mirror the data distributions, so the workload asks for hot values."""

    params: Params
    country: Zipf
    category: Zipf
    user: Zipf
    user_order: list[int]


def make_context(params: Params) -> Context:
    return Context(
        params=params,
        country=Zipf(N_COUNTRIES, 1.1),
        category=Zipf(N_CATEGORIES, 1.0),
        user=Zipf(params.n_users, 1.2),
        user_order=permutation(params.n_users, "synthetic-user-order", params.seed),
    )


def event_date(rng: random.Random) -> str:
    return (EVENT_START + timedelta(days=recent_day(rng))).isoformat()


def events_country_city(rng: random.Random, c: Context) -> str:
    country = c.country.sample(rng) - 1
    city = country * CITIES_PER_COUNTRY + rng.randrange(CITIES_PER_COUNTRY)
    d = event_date(rng)
    return f"""
        SELECT count(*) AS n, avg(amount) AS avg_amount
        FROM {PG_SCHEMA}.events
        WHERE country = {country} AND city = {city} AND created_at >= DATE '{d}'"""


def events_user_lookup(rng: random.Random, c: Context) -> str:
    user = c.user_order[c.user.sample(rng) - 1]
    d = event_date(rng)
    return f"""
        SELECT event_id, created_at, amount
        FROM {PG_SCHEMA}.events
        WHERE user_id = {user} AND created_at >= DATE '{d}'"""


def events_category_status(rng: random.Random, c: Context) -> str:
    category = c.category.sample(rng) - 1
    status = (category + rng.randrange(2)) % N_STATUSES
    amount = rng.randint(1, 500)
    return f"""
        SELECT count(*) AS n, sum(amount) AS total
        FROM {PG_SCHEMA}.events
        WHERE category = {category} AND status = {status} AND amount > {amount}"""


def events_date_window(rng: random.Random, c: Context) -> str:
    d = event_date(rng)
    days = rng.randint(3, 60)
    return f"""
        SELECT status, count(*) AS n
        FROM {PG_SCHEMA}.events
        WHERE created_at >= DATE '{d}' AND created_at < DATE '{d}' + INTERVAL '{days} days'
        GROUP BY status ORDER BY status"""


def events_amount_range(rng: random.Random, c: Context) -> str:
    low = rng.randint(1, 800)
    high = low + rng.randint(1, 200)
    return f"""
        SELECT event_id, user_id, amount
        FROM {PG_SCHEMA}.events
        WHERE amount BETWEEN {low} AND {high} AND device = {rng.randrange(N_DEVICES)}"""


def join_events_users(rng: random.Random, c: Context) -> str:
    country = c.country.sample(rng) - 1
    status = rng.randrange(N_STATUSES)
    d = event_date(rng)
    return f"""
        SELECT u.segment, count(*) AS n, avg(e.amount) AS avg_amount
        FROM {PG_SCHEMA}.events e JOIN {PG_SCHEMA}.users u ON u.user_id = e.user_id
        WHERE u.country_id = {country} AND e.status = {status} AND e.created_at >= DATE '{d}'
        GROUP BY u.segment ORDER BY u.segment"""


def join_events_products(rng: random.Random, c: Context) -> str:
    category = c.category.sample(rng) - 1
    d = event_date(rng)
    return f"""
        SELECT p.brand, sum(e.amount) AS revenue
        FROM {PG_SCHEMA}.events e JOIN {PG_SCHEMA}.products p ON p.product_id = e.product_id
        WHERE p.category = {category} AND e.created_at >= DATE '{d}'
        GROUP BY p.brand ORDER BY revenue DESC LIMIT 10"""


def users_country_segment(rng: random.Random, c: Context) -> str:
    country = c.country.sample(rng) - 1
    segment = (country * 3 + rng.randrange(2)) % N_SEGMENTS
    d = (SIGNUP_START + timedelta(days=rng.randrange(SIGNUP_DAYS))).isoformat()
    return f"""
        SELECT user_id, signup_date
        FROM {PG_SCHEMA}.users
        WHERE country_id = {country} AND segment = {segment} AND signup_date >= DATE '{d}'"""


def products_category_brand(rng: random.Random, c: Context) -> str:
    category = c.category.sample(rng) - 1
    brand = category * BRANDS_PER_CATEGORY + rng.randrange(BRANDS_PER_CATEGORY)
    price = rng.randint(1, 200)
    return f"""
        SELECT product_id, price
        FROM {PG_SCHEMA}.products
        WHERE category = {category} AND brand = {brand} AND price > {price}"""


def events_device_country(rng: random.Random, c: Context) -> str:
    country = c.country.sample(rng) - 1
    device = country % N_DEVICES
    d = event_date(rng)
    return f"""
        SELECT count(*) AS n
        FROM {PG_SCHEMA}.events
        WHERE device = {device} AND country = {country} AND created_at >= DATE '{d}'"""


TEMPLATES = [
    ("events_country_city", events_country_city),
    ("events_user_lookup", events_user_lookup),
    ("events_category_status", events_category_status),
    ("events_date_window", events_date_window),
    ("events_amount_range", events_amount_range),
    ("join_events_users", join_events_users),
    ("join_events_products", join_events_products),
    ("users_country_segment", users_country_segment),
    ("products_category_brand", products_category_brand),
    ("events_device_country", events_device_country),
]


def generate(
    seed: int,
    n_queries: int = DEFAULT_QUERIES,
    scale: float = DEFAULT_SCALE,
) -> Workload:
    """Generate workload B queries. The same arguments always give the same queries."""
    params = Params(seed=seed, scale=scale)
    rng = rng_for("synthetic-queries", seed)
    queries = generate_queries(TEMPLATES, rng, make_context(params), n_queries)
    return Workload(
        name=workload_name(BASE_NAME, seed),
        seed=seed,
        pg_schema=PG_SCHEMA,
        scale_factor=scale,
        description=(
            f"Workload B: {len(queries)} queries from {len(TEMPLATES)} templates on the "
            "synthetic schema synth (Zipf-skewed and correlated columns). "
            "scale_factor is the row-count multiplier."
        ),
        queries=queries,
    )
