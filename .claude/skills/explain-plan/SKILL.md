---
name: explain-plan
description: Runs EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) for a SQL query on the local TPC-H database and explains the plan node by node. Use when the user asks what a plan means or why a query is slow.
argument-hint: [sql or path to .sql file]
disable-model-invocation: false
---

Run the query in $ARGUMENTS against the Docker database with
`docker compose exec -T db psql -U postgres -d querycompass` using
EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON). Then, for each node from the leaves up:
name the node type, estimated vs actual rows (and the ratio), loops, buffers hit/read,
and say in one sentence why the planner chose it. Finish with: the worst cardinality
misestimate, and which candidate index (if any) could change the plan. Explain for a
student who is still learning query plans. Never run CREATE INDEX.
