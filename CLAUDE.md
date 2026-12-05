# QueryCompass

An index advisor for PostgreSQL. It compares a HypoPG what-if baseline, a column-frequency heuristic and a LightGBM model that predicts measured speedup, then verifies recommendations on a database clone before showing them. Full plan: docs/project_plan.md. Read it before starting any new phase.

## Who I am
I am a student and a beginner with the terminal and Claude Code. Explain what you are doing in simple words, one step at a time. Before running a command that installs software, deletes files or changes the database, tell me what it does and ask.

## Stack
- Python 3.12, managed with uv (uv add, uv run). No pip, no conda.
- PostgreSQL 17 in Docker (docker compose), with pg_stat_statements and HypoPG.
- TPC-H at scale factor 0.1 for development, 1 for final runs.
- LightGBM, pandas, psycopg 3, pytest, ruff.
- UI: Streamlit (Week 4).

## Folder layout
- src/querycompass/  Python package (collector, workload, candidates, baselines, labels, features, model, selector, verifier, ui)
- db/migrations/     numbered SQL files for the metadata schema
- scripts/           one-off scripts (load TPC-H, run benchmark)
- tests/             pytest tests, with frozen plan JSON fixtures
- docs/              plan, evaluation protocol, ER diagram, results
- data/              generated data, never committed

## Commands
- Start database: docker compose up -d
- Stop database: docker compose down
- Open psql: docker compose exec db psql -U postgres -d querycompass
- Run tests: uv run pytest
- Lint and format: uv run ruff check . --fix && uv run ruff format .

## Rules
- Never claim QueryCompass is new or first. Ding 2019, Shi 2022 and RIB 2026 exist.
- Never invent results. Numbers in docs come only from runs saved in the database or results files. Leave [FILL] where results are missing.
- Labels are measured latency: warm cache, repeated runs, median. Store buffer counts too.
- Fix random seeds. Every experiment must be reproducible from a seed.
- Headline results use the cross-workload split only (train on one workload, test on the other).
- Recommendations are advisory. Never apply an index outside a clone or the dev database.
- Write a test for every new module. Run uv run pytest before saying a task is done.
- Keep changes small. After each working step, suggest a git commit message.
