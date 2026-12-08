# Test fixtures

The `synthetic_*` files are **hand-written**, not captured from a running database. They copy the shape of PostgreSQL's `EXPLAIN (FORMAT JSON)` output and of `pg_stat_statements` rows, but their cost, row and timing numbers are made up. They only test that code handles the format. Never quote numbers from them as results.

Real frozen plans (captured from the TPC-H database, one file per query) will be added here later and named `tpch_sf0.1_q<N>.json`.

`candidates/synthetic_*.json` are hand-built cases for the candidate extraction tests: one SQL text, a plan written in PostgreSQL's real `EXPLAIN (FORMAT JSON)` shape (deparsed expressions such as `'1994-01-01'::date` and `= ANY ('{MAIL,SHIP}'::bpchar[])`), and the column uses a person worked out by reading the query. Their cost and row numbers are made up. Replace or add captured plans once the TPC-H database is running.

`labels/synthetic_analyze_*.json` are hand-built `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` outputs for the label-measurement tests: one plan that scans an index named `qc_label_7` and one sequential scan. The shape (Execution Time, the Shared Hit/Read Blocks of the top node) copies PostgreSQL's; every time and block count is made up. Never quote them as results.

`features/tpch_sf0.1_*.json` are **real captures**, not hand-built: each holds one query, its `EXPLAIN (FORMAT JSON)` plan (taken with `max_parallel_workers_per_gather = 0`, estimates only), the candidate index, the query's column uses, and the `pg_class` and `pg_stats` rows of the index columns, all read from the TPC-H scale-factor-0.1 development database. The statistics are a frozen snapshot (ANALYZE samples the big tables, so a fresh capture would differ slightly). The one made-up value is the what-if benefit, which the tests pass in themselves because HypoPG had not been run when these were captured.
