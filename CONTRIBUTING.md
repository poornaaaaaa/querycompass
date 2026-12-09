# Contributing to QueryCompass

Thank you for helping. This is a course project, so the rules below are mostly about keeping results honest and reproducible.

## Getting started

```
git clone https://github.com/poornaaaaaa/querycompass.git
cd querycompass
make up      # Docker, migrations, TPC-H at SF 0.01, a small benchmark
make test
```

You need Docker with Compose v2, [uv](https://docs.astral.sh/uv/), `make` and `git`. Use uv for everything Python (`uv add`, `uv run`, `uv sync`), not pip or conda. Python is 3.12 and the database is PostgreSQL 17 with pg_stat_statements and HypoPG (see `db/Dockerfile`).

## Before you open a pull request

1. `make format`, then `make lint` passes.
2. `make test` passes with the database running. Tests that need PostgreSQL are skipped without it. CI runs with `QC_REQUIRE_DB=1`, which makes those skips fail, so run them locally too.
3. A new module comes with a test in `tests/`. Tests that need a database use the `conn` or `empty_db` fixture from `tests/conftest.py`, which creates a throwaway `qc_test_<random>` database and drops it afterwards. Never write tests against the `querycompass` database.
4. Keep each pull request to one change, and say in the description what you ran to check it.

## Rules for results

- **Never invent numbers.** Numbers in the README and `docs/` come only from runs saved in the database or in `docs/results/`. Where a result is missing, write `[FILL]`. The README Results section is generated: change the files in `docs/results/` by rerunning the experiment, then run `uv run python scripts/readme_results.py --write`. A test fails if the two disagree.
- **Labels are measured latency:** warm cache, repeated runs, the median, with buffer counts stored too. Planner estimates are features, never labels.
- **Fix the seeds.** Every experiment must be reproducible from its seed (the project uses 42).
- **Headline results use the cross-workload split only:** train on one workload, test on the other. Never tune anything on the test workload. The verifier's threshold (0.80) and tolerance (10%) were fixed in advance; changing them means a new, labelled run.
- **Do not claim novelty.** Ding 2019, Shi 2022 and RIB 2026 exist.

## Rules for the database

- Recommendations are advisory. Code may build indexes only on a clone or the development database, never anywhere else.
- Schema changes are new numbered files in `db/migrations/` (`010_name.sql`, and so on). Applied files are immutable: the migration runner stops if one changes. Update `docs/er_diagram.md` in the same pull request, then run `scripts/readme_results.py --write` so the README copy of the diagram follows.
- The dashboard reads only the `qc` schema, through a read-only connection, and every SQL string lives in `src/querycompass/ui/data.py`.
- `scripts/bootstrap.py` must stay safe on an existing database: it stops before changing anything unless the database is empty or holds only its own SF 0.01 run.

## Secrets

`.env` holds the database password and is never committed (it is in `.gitignore`). Do not paste it into issues, logs or pull requests. CI uses a throwaway password for a server that lives for one job.

## Commits

Small commits with a message that says what changed and why, in plain words. One logical change per commit.
