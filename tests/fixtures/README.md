# Test fixtures

The `synthetic_*` files are **hand-written**, not captured from a running database. They copy the shape of PostgreSQL's `EXPLAIN (FORMAT JSON)` output and of `pg_stat_statements` rows, but their cost, row and timing numbers are made up. They only test that code handles the format. Never quote numbers from them as results.

Real frozen plans (captured from the TPC-H database, one file per query) will be added here later and named `tpch_sf0.1_q<N>.json`.
