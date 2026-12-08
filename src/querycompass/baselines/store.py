"""Database side of the baselines: record which baseline ran, and store its ranked lists.

Each (baseline, workload) pair is one qc.model_version row: algorithm is hypopg_whatif or
column_frequency, version_tag is the workload name, trained_on_workload_id is the workload it
ranked (a baseline trains nothing; the column is only the workload it was run on).
Running a baseline again on the same workload REPLACES its earlier rows in qc.baseline_score, in the
same transaction, so a half-written ranking is never left behind.
Nothing here builds an index.
"""

from __future__ import annotations

import psycopg
from psycopg.types.json import Jsonb

from querycompass.baselines.common import BaselineResult, Scored


def register_run(
    conn: psycopg.Connection,
    result: BaselineResult,
    workload_id: int,
    version_tag: str,
    seed: int,
    artifact_path: str,
) -> int:
    """Insert (or update) the model_version row of this baseline run and return its id."""
    row = conn.execute(
        "INSERT INTO qc.model_version "
        "(algorithm, version_tag, trained_on_workload_id, seed, feature_names, "
        " hyperparameters, artifact_path) "
        "VALUES (%s, %s, %s, %s, '[]'::jsonb, %s, %s) "
        "ON CONFLICT (algorithm, version_tag) DO UPDATE SET "
        " seed = EXCLUDED.seed, hyperparameters = EXCLUDED.hyperparameters, "
        " artifact_path = EXCLUDED.artifact_path, trained_at = now() "
        "RETURNING model_version_id",
        (
            result.algorithm,
            version_tag,
            workload_id,
            seed,
            Jsonb(result.hyperparameters),
            artifact_path,
        ),
    ).fetchone()
    assert row is not None
    return row[0]


def _rows(
    model_version_id: int, query_id: int | None, ranked: list[Scored]
) -> list[tuple]:
    return [
        (model_version_id, query_id, item.candidate.candidate_id, position, item.score)
        for position, item in enumerate(ranked, start=1)
    ]


def store_result(
    conn: psycopg.Connection, model_version_id: int, result: BaselineResult
) -> int:
    """Replace the stored ranking of this run. Returns the number of rows written."""
    conn.execute(
        "DELETE FROM qc.baseline_score WHERE model_version_id = %s", (model_version_id,)
    )
    rows = _rows(model_version_id, None, result.workload)
    for query_id, ranked in result.per_query.items():
        rows += _rows(model_version_id, query_id, ranked)
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO qc.baseline_score "
            "(model_version_id, query_id, candidate_id, rank_no, score) "
            "VALUES (%s, %s, %s, %s, %s)",
            rows,
        )
    return len(rows)


def store_hypothetical_plans(conn: psycopg.Connection, result: BaselineResult) -> int:
    """Keep the what-if plans in plan_capture (plan_kind = 'hypothetical') for the feature step."""
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO qc.plan_capture "
            "(query_id, candidate_id, plan_kind, with_analyze, plan_json) "
            "VALUES (%s, %s, 'hypothetical', false, %s) "
            "ON CONFLICT (query_id, candidate_id, plan_kind, with_analyze) DO UPDATE SET "
            " plan_json = EXCLUDED.plan_json, captured_at = now()",
            [
                (query_id, candidate_id, Jsonb(plan))
                for (query_id, candidate_id), plan in result.plans.items()
            ],
        )
    return len(result.plans)
