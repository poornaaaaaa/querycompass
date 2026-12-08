"""Run the baselines on one workload, write a results file and store the rankings.

Order of work: read the workload (read only), run each baseline in memory, and only then write.
With store=False nothing is written to the database or to disk. Otherwise, per baseline:
  1. results file  <out_dir>/<workload>__<algorithm>.json  (the numbers a report may quote);
  2. a qc.model_version row naming the baseline, pointing at that file;
  3. its ranked lists in qc.baseline_score, and (what-if only) its plans in qc.plan_capture;
all three database steps in one transaction.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from querycompass.baselines import heuristic, store, whatif
from querycompass.baselines.common import (
    BaselineResult,
    Scored,
    WorkloadInfo,
    load_workload,
)

NAMES = {"whatif": whatif.ALGORITHM, "heuristic": heuristic.ALGORITHM}


@dataclass
class RunSummary:
    algorithm: str
    queries: int
    pairs: int  # (query, candidate) scores
    candidates_ranked: int  # in the workload ranking
    model_version_id: int | None = None
    rows_stored: int = 0
    plans_stored: int = 0
    results_file: str | None = None
    top: list[str] = field(default_factory=list)
    warnings: Counter = field(default_factory=Counter)


def _item(position: int, scored: Scored) -> dict:
    candidate = scored.candidate
    return {
        "rank": position,
        "candidate_id": candidate.candidate_id,
        "table": candidate.table,
        "columns": list(candidate.columns),
        "score": scored.score,
    }


def results_document(workload: WorkloadInfo, result: BaselineResult, seed: int) -> dict:
    return {
        "workload": workload.name,
        "algorithm": result.algorithm,
        "seed": seed,
        "hyperparameters": result.hyperparameters,
        "workload_ranking": [
            _item(i, s) for i, s in enumerate(result.workload, start=1)
        ],
        "per_query_ranking": {
            str(query_id): [_item(i, s) for i, s in enumerate(ranked, start=1)]
            for query_id, ranked in sorted(result.per_query.items())
        },
    }


def write_results_file(
    out_dir: Path, workload: WorkloadInfo, result: BaselineResult, seed: int
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{workload.name}__{result.algorithm}.json"
    document = results_document(workload, result, seed)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return path


def run_baselines(
    conn: psycopg.Connection,
    workload_name: str,
    which: tuple[str, ...] = ("whatif", "heuristic"),
    seed: int = 42,
    out_dir: Path = Path("data/baselines"),
    store_results: bool = True,
    store_plans: bool = True,
) -> list[RunSummary]:
    unknown = set(which) - set(NAMES)
    if unknown:
        raise ValueError(f"unknown baseline(s): {sorted(unknown)}")
    workload = load_workload(conn, workload_name)
    summaries: list[RunSummary] = []
    for name in which:
        if name == "whatif":
            result = whatif.run_whatif(conn, workload)
        else:
            result = heuristic.run_heuristic(workload)
        result.warnings.update(workload.warnings)
        summary = RunSummary(
            algorithm=result.algorithm,
            queries=len(result.per_query),
            pairs=sum(len(r) for r in result.per_query.values()),
            candidates_ranked=len(result.workload),
            top=[
                f"{s.candidate.candidate} score={s.score:g}"
                for s in result.workload[:5]
            ],
            warnings=result.warnings,
        )
        if store_results:
            path = write_results_file(out_dir, workload, result, seed)
            with conn.transaction():
                summary.model_version_id = store.register_run(
                    conn, result, workload.workload_id, workload.name, seed, str(path)
                )
                summary.rows_stored = store.store_result(
                    conn, summary.model_version_id, result
                )
                if store_plans:
                    summary.plans_stored = store.store_hypothetical_plans(conn, result)
            summary.results_file = str(path)
        summaries.append(summary)
    if store_results:
        conn.commit()
    else:
        conn.rollback()
    return summaries
