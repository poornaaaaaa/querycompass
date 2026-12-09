# Environment of the recorded runs

Read on 9 Dec 2026 from the running development server (`SELECT version()`, `pg_settings`, `pg_extension`) and from `uv.lock`. The SF 0.1 results in `docs/results/` were produced on this setup. Update this page if anything below changes before the final SF 1 run, and record the date.

## Database server

| Item | Value |
|---|---|
| PostgreSQL | 17.12 (Debian 17.12-1.pgdg13+1) on aarch64-unknown-linux-gnu, 64-bit |
| Image | `querycompass-db:17`, built from `db/Dockerfile` (`postgres:17` plus `postgresql-17-hypopg`) |
| Extensions in `querycompass` | `hypopg` 1.4.5, `plpgsql` 1.0 |
| Preloaded | `shared_preload_libraries = pg_stat_statements`, `pg_stat_statements.track = all` (extension 1.11 is available; `CREATE EXTENSION pg_stat_statements` is needed before the collector can read it) |

Server settings (defaults of the image; none were changed for the runs):

| Setting | Value |
|---|---|
| `shared_buffers` | 128 MB (16384 × 8 kB) |
| `work_mem` | 4 MB |
| `maintenance_work_mem` | 64 MB |
| `effective_cache_size` | 4 GB (524288 × 8 kB) |
| `random_page_cost` | 4 |
| `max_parallel_workers_per_gather` | 2 on the server; **0 in every timed session** (the label, evaluation and verifier code sets it, protocol section 1) |
| `jit` | on |
| `max_connections` | 100 |

## Host

| Item | Value |
|---|---|
| Machine | Apple M5, 10 cores, 16 GB memory, macOS 26.7.1 |
| Docker | Engine 29.10.1, Compose 5.8.1; the Docker VM has 10 CPUs and about 7.7 GiB of memory |

## Software

Python 3.12.16, managed by uv; exact versions are pinned in `uv.lock`.

| Package | Version |
|---|---|
| lightgbm | 4.7.0 |
| psycopg | 3.3.9 |
| sqlglot | 30.38.0 |
| duckdb (TPC-H generator) | 2.0.1 |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| streamlit | 1.68.0 |
| altair | 6.4.0 |
| pytest | 9.2.0 |
| ruff | 0.17.6 |

## Run settings

| Item | Value | Evidence |
|---|---|---|
| Statement timeout of the label runs | 60 s | `data/logs/labels_synthetic.log` ("statement timeout=60s"); no log was kept of the TPC-H label run, and the evaluation and verifier logs do not print it |
| Timed repeats | 5, median | `repeats` column of `docs/results/results.csv` |
| Master seed | 42; ensemble seeds 42 to 46 | `seed` column of `results.csv`; `ENSEMBLE_SEEDS` in `src/querycompass/model/train.py` |
| Timing noise (no index built, same queries timed twice) | per query, median difference 1.4% on the synthetic workload and 2.6% on TPC-H; 90th percentile 4.7% and 8.6% | computed from the `empty` set in `data/evaluation/endtoend_raw.json`; the workload totals (0.998 and 0.997) are the `no_index_control` rows of `results.csv` |
