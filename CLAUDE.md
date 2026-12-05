# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state

Planning stage: no code, build system, or tests exist yet. The source of truth is `querycompass_project_plan.md` (problem statement, abstract, literature plan, 4-week timeline Dec 1–28 2026, risks). Read it before proposing designs. `docs/` is empty and reserved for the evaluation protocol, ER diagram, and report material. Update this file with real build/test/run commands once they exist; do not invent them.

## What QueryCompass is

An index advisor for single-node PostgreSQL (B-tree indexes only: single-column, composite, optional partial) for read-heavy analytical workloads. Recommendations are advisory only; nothing is applied to production automatically.

Planned stack: PostgreSQL in Docker with `pg_stat_statements` and HypoPG; TPC-H (SF 0.1 for development, SF 1 for final runs) plus a seeded skewed/correlated synthetic workload; LightGBM or XGBoost; Streamlit or a small FastAPI page for the UI; Docker Compose for one-command start; GitHub Actions CI on a small scale factor.

## Planned pipeline architecture

1. **Collector**: captures workload from `pg_stat_statements`, fingerprints queries, stores `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` plans.
2. **Workload generator**: parametrized query templates, reproducible from seeds (TPC-H + synthetic).
3. **Candidate generator**: single and composite columns from predicates and joins; removes prefix-redundant candidates.
4. **Baselines**: HypoPG what-if cost estimate and a column-frequency heuristic.
5. **Label generation** (critical path): build each candidate for real, run affected queries with warm cache, repeated runs, median latency. Store buffer counts as a second, noise-resistant target.
6. **Features + model**: features from plan JSON and `pg_stats` (node types, estimated rows, table size, column cardinality, correlation, selectivity, leading-column match); gradient-boosted model predicting measured speedup, with uncertainty (ensemble or quantile).
7. **Selector**: greedy choice under a storage budget, accounting for index interactions (evaluate sets, not just single indexes).
8. **Verifier**: applies the recommendation set on a database clone, measures it, compares with the prediction, gates on confidence, provides a rollback script.

All metadata lives in a normalized relational schema: `query`, `snapshot` (weak entity), `plan_capture`, `candidate_index`, `experiment` (associative entity between query and index), `model_version`, `recommendation`. Schema changes go through migrations.

## Rules from the plan

- **Positioning**: learned index-benefit estimation is established prior work (Ding 2019, Shi 2022, RIB 2026). Never describe QueryCompass as novel or "first". The contribution is reproducibility, the cross-workload protocol, verification/confidence gating, and honest reporting.
- **Evaluation**: train on one workload, test on another. Never report in-workload results as the headline. Labels must be measured, not estimated. Metrics: rank correlation, precision@k, end-to-end latency under a storage budget, regression rate, write overhead.
- **No fabricated results**: `[FILL]` placeholders (e.g. the headline in the abstract) stay until numbers are actually measured. If the learned model does not beat what-if, report that.
- **Reproducibility**: fixed seeds and a frozen protocol (Postgres version, workloads, label definition, baselines, split).
- **Scope**: out of scope are RL advisors, automatic production changes, non-B-tree indexes, distributed databases, and JOB. Anything not in the protocol goes on the roadmap, not into the month's work.
- **Tests**: feature extraction gets unit tests on frozen plan fixtures.
