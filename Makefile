# One-command setup and the everyday commands. Every target only calls uv or docker compose.
.PHONY: help up down test lint format dashboard

help:  ## list the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

up:  ## start Docker, migrate, load TPC-H at SF 0.01, run a small benchmark
	uv run python scripts/bootstrap.py

down:  ## stop the database (the data volume is kept)
	docker compose down

test:  ## run the tests (database tests need the server from `make up`)
	uv run pytest

lint:  ## check lint and formatting without changing files
	uv run ruff check .
	uv run ruff format --check .

format:  ## fix lint and formatting
	uv run ruff check . --fix
	uv run ruff format .

dashboard:  ## open the dashboard
	uv run streamlit run src/querycompass/ui/app.py
