"""Evaluate what-if, heuristic and learned on one held-out workload (one cross-workload direction).

Per direction: train the learned model on the other workload (and, for the ablation, the same model
without one feature group), score every labelled pair of the held-out workload with every method,
then for each storage budget let each method choose a set and measure it for real:
  * ranking quality: Spearman and precision@k against the measured speedups of the labels;
  * end-to-end workload latency with the set built, against the same queries without it;
  * regression rate: from the single-index labels (index level) and from the set measurement
    (query level);
  * write overhead on scratch copies of the indexed tables.
Identical sets (two methods picking the same indexes) are measured once and shared.
The ablation is fixed in advance: remove the what-if feature group (whatif_benefit and its ratio)
and retrain, which asks whether the model adds anything beyond the HypoPG estimate it is given.
The what-if correction model (model/residual.py, with the coverage features) is a secondary method,
fixed in the protocol's dated note of 21 Dec 2026; the verifier still verifies the frozen model.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psycopg

from querycompass.baselines import heuristic, whatif
from querycompass.baselines.common import StoredCandidate, WorkloadInfo, load_workload
from querycompass.evaluation import analysis, endtoend, overhead, regression, selection
from querycompass.evaluation.session import timing_session
from querycompass.features.build import WHATIF_FEATURES
from querycompass.labels.run import Settings
from querycompass.model import metrics, residual, train
from querycompass.model.data import (
    FEATURES_DIR,
    Dataset,
    load_baseline_scores,
    load_dataset,
    with_coverage,
)
from querycompass.model.run import MODEL_KEY, evaluate_split

log = logging.getLogger(__name__)

WHATIF = whatif.ALGORITHM
HEURISTIC = heuristic.ALGORITHM
LEARNED = MODEL_KEY
ABLATED = f"{MODEL_KEY}_no_whatif_features"
ABLATION_DROPS = tuple(WHATIF_FEATURES)
RESIDUAL = (
    "lightgbm_whatif_residual"  # secondary analysis, protocol dated note 21 Dec 2026
)
METHODS = (WHATIF, HEURISTIC, LEARNED, ABLATED, RESIDUAL)
LEARNED_METHODS = (LEARNED, ABLATED, RESIDUAL)
MB = 2**20


@dataclass
class Direction:
    train_name: str
    test_name: str
    test: Dataset
    workload: WorkloadInfo
    scores: dict[str, np.ndarray]
    rankings: dict[str, list[tuple[int, float]]]
    ranking_metrics: dict[str, dict]
    spread: np.ndarray  # ensemble spread of the full model, per pair
    params: dict = field(default_factory=dict)
    ablated_params: dict = field(default_factory=dict)
    cv_residual_sd: float = float(
        "nan"
    )  # CV RMSE of log-speedup on the training workload
    train_workload_id: int = 0
    ensemble: object = None  # the full learned model, kept for the verifier
    residual_lam: float = float(
        "nan"
    )  # lambda the correction model chose on the training workload

    @property
    def label(self) -> str:
        return f"{self.train_name} -> {self.test_name}"


def prepare_direction(
    conn: psycopg.Connection,
    train_name: str,
    test_name: str,
    features_dir: Path = FEATURES_DIR,
    seed: int = train.MASTER_SEED,
    threshold: float = metrics.GOOD_SPEEDUP,
) -> Direction:
    """Train both learned variants on train_name only and score every pair of test_name."""
    train_data = load_dataset(conn, train_name, features_dir)
    test_data = load_dataset(conn, test_name, features_dir)
    seeds = tuple(range(seed, seed + len(train.ENSEMBLE_SEEDS)))
    report, ensemble = evaluate_split(
        conn, train_data, test_data, seed, seeds, threshold
    )
    report_a, ensemble_a = evaluate_split(
        conn,
        train_data.without(ABLATION_DROPS),
        test_data.without(ABLATION_DROPS),
        seed,
        seeds,
        threshold,
    )
    predicted, spread = ensemble.predict(test_data.X)
    predicted_a, _ = ensemble_a.predict(test_data.without(ABLATION_DROPS).X)
    test_cov = with_coverage(conn, test_data)
    corrector, _ = residual.train_residual(with_coverage(conn, train_data), seed, seeds)
    predicted_r, _ = corrector.predict(test_cov)
    scores = {LEARNED: predicted, ABLATED: predicted_a, RESIDUAL: predicted_r}
    for algorithm in (WHATIF, HEURISTIC):
        values, why = load_baseline_scores(conn, algorithm, test_data)
        if values is None:
            raise ValueError(why)
        scores[algorithm] = values
    workload = load_workload(conn, test_name)
    rankings = {
        WHATIF: selection.baseline_ranking(conn, WHATIF, test_data.workload_id),
        HEURISTIC: selection.baseline_ranking(conn, HEURISTIC, test_data.workload_id),
        LEARNED: selection.learned_ranking(test_data, predicted),
        ABLATED: selection.learned_ranking(test_data, predicted_a),
        RESIDUAL: selection.learned_ranking(test_data, predicted_r),
    }
    ranking_metrics = {
        name: metrics.evaluate(
            test_data.query_ids,
            test_data.candidate_ids,
            test_data.n_cols,
            test_data.speedup,
            score,
            threshold=threshold,
        )
        for name, score in scores.items()
    }
    return Direction(
        train_name,
        test_name,
        test_data,
        workload,
        scores,
        rankings,
        ranking_metrics,
        spread,
        report.params,
        report_a.params,
        train.cv_rmse(train_data, report.params, seed),
        train_data.workload_id,
        ensemble,
        corrector.lam,
    )


def pair_savings(d: Direction, method: str) -> np.ndarray:
    """The method's per-pair saving estimate: what-if and heuristic scores as stored, learned
    predictions turned into planner cost saved (the same units its workload ranking adds up)."""
    if method in LEARNED_METHODS:
        return selection.learned_savings(d.test, d.scores[method])
    return np.asarray(d.scores[method], dtype=float)


def choose_set(
    d: Direction,
    method: str,
    sizes: dict[int, int],
    budget_bytes: float,
    selector: str = selection.RANK_FILL,
) -> list[int]:
    """The index set a method picks under the budget with the chosen selector."""
    if selector == selection.RANK_FILL:
        return selection.choose(d.rankings[method], sizes, budget_bytes)
    if selector == selection.INTERACTION:
        tables = {c.candidate_id: c.table for c in d.workload.candidates}
        return selection.choose_with_interactions(
            d.test.query_ids,
            d.test.candidate_ids,
            pair_savings(d, method),
            tables,
            sizes,
            budget_bytes,
        )
    raise ValueError(f"unknown selector {selector!r}; use one of {selection.SELECTORS}")


def describe(stored: list[StoredCandidate]) -> str:
    return "; ".join(str(c.candidate) for c in stored)


def evaluate_direction(
    conn: psycopg.Connection,
    d: Direction,
    budgets_pct: tuple[float, ...],
    settings: Settings,
    threshold: float = metrics.GOOD_SPEEDUP,
    batch_rows: int = 5000,
    dry_run: bool = False,
    selector: str = selection.RANK_FILL,
) -> tuple[list[dict], dict]:
    """Result rows for the held-out workload, and the raw per-query measurements of each set."""
    by_id = {c.candidate_id: c for c in d.workload.candidates}
    sizes = selection.candidate_sizes(conn, d.test.workload_id)
    db_bytes = selection.schema_bytes(conn, d.workload.schema)
    base = {
        "direction": d.label,
        "train_workload": d.train_name,
        "test_workload": d.test_name,
        "selector": selector,
        "good_speedup_threshold": threshold,
        "repeats": settings.repeats,
        "seed": settings.seed,
    }
    rows: list[dict] = []
    raw: dict[str, dict] = {}
    cache: dict[tuple[int, ...], tuple[endtoend.SetMeasurement, dict]] = {}

    def measure(chosen_ids: list[int]) -> tuple[endtoend.SetMeasurement, dict]:
        key = tuple(sorted(chosen_ids))
        if key not in cache:
            chosen = [by_id[c] for c in key]
            log.info("%s: measuring a set of %d indexes", d.label, len(chosen))
            m = endtoend.measure_set(conn, d.workload, chosen, settings)
            ov = overhead.measure_overhead(
                conn, d.workload.schema, chosen, settings.repeats, batch_rows
            )
            cache[key] = (m, ov)
            raw["+".join(map(str, key)) or "empty"] = {
                "candidates": [str(by_id[c].candidate) for c in key],
                "build_ms": m.build_ms,
                "index_bytes": m.index_bytes,
                "without_ms": m.without_ms,
                "with_ms": m.with_ms,
                "without_read_blocks": m.without_read,
                "with_read_blocks": m.with_read,
                "prewarm": settings.prewarm,
            }
        return cache[key]

    def run_all() -> None:
        if not dry_run:
            control, _ = measure([])
            rows.append(
                {
                    **base,
                    "method": "no_index_control",
                    "budget_pct": 0,
                    "note": "same queries timed twice with no index built: the noise of the comparison",
                    **endtoend.summarise(control, d.workload.queries),
                }
            )
        for pct in budgets_pct:
            budget = db_bytes * pct / 100.0
            for method in METHODS:
                chosen_ids = choose_set(d, method, sizes, budget, selector)
                row = {
                    **base,
                    "method": method,
                    "budget_pct": pct,
                    "budget_mb": budget / MB,
                    "n_indexes": len(chosen_ids),
                    "index_mb": sum(sizes[c] for c in chosen_ids) / MB,
                    "chosen_indexes": describe([by_id[c] for c in chosen_ids]),
                    **d.ranking_metrics[method],
                    **regression.index_regressions(
                        d.test.candidate_ids, d.test.speedup, chosen_ids
                    ),
                }
                if method == ABLATED:
                    row["note"] = "retrained without " + ", ".join(ABLATION_DROPS)
                if method == RESIDUAL:
                    row["note"] = (
                        "secondary (protocol 21 Dec 2026): what-if + "
                        f"{d.residual_lam:g} x learned correction, with coverage features"
                    )
                if not dry_run:
                    m, ov = measure(chosen_ids)
                    row.update(endtoend.summarise(m, d.workload.queries))
                    row.update(ov)
                rows.append(row)
                log.info(
                    "%s %s budget %s%%: %d indexes",
                    d.label,
                    method,
                    pct,
                    len(chosen_ids),
                )

    if dry_run:
        run_all()
    else:
        with timing_session(conn, d.workload, settings):
            run_all()
    return rows, raw


def pair_rows(d: Direction) -> list[dict]:
    """Every held-out pair with its measured speedup and each method's score (for plots)."""
    labels = {c.candidate_id: str(c.candidate) for c in d.workload.candidates}
    t = d.test
    return [
        {
            "direction": d.label,
            "test_workload": d.test_name,
            "query_id": int(t.query_ids[i]),
            "template": str(t.groups[i]),
            "candidate_id": int(t.candidate_ids[i]),
            "candidate": labels[int(t.candidate_ids[i])],
            "n_index_cols": int(t.n_cols[i]),
            "measured_speedup": float(t.speedup[i]),
            "predicted_speedup": float(np.exp(d.scores[LEARNED][i])),
            "predicted_speedup_no_whatif": float(np.exp(d.scores[ABLATED][i])),
            "predicted_speedup_whatif_residual": float(np.exp(d.scores[RESIDUAL][i])),
            "ensemble_spread": float(d.spread[i]),
            "whatif_benefit": float(d.scores[WHATIF][i]),
            "heuristic_score": float(d.scores[HEURISTIC][i]),
        }
        for i in range(len(t))
    ]


def error_analysis(
    d: Direction, threshold: float = metrics.GOOD_SPEEDUP
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """(per-query rows, per-template rows, paired differences, worst-case example rows)."""
    t = d.test
    per_query = analysis.per_query_table(
        t.query_ids, t.candidate_ids, t.n_cols, t.speedup, t.groups, d.scores, threshold
    )
    templates = analysis.by_template(per_query, list(METHODS))
    paired = []
    for other in (WHATIF, HEURISTIC, ABLATED):
        for metric in ("spearman", "precision_at_3", "top1_speedup"):
            a = [r[f"{metric}_{LEARNED}"] for r in per_query]
            b = [r[f"{metric}_{other}"] for r in per_query]
            paired.append(
                {
                    "direction": d.label,
                    "metric": metric,
                    "learned_minus": other,
                    **analysis.paired_bootstrap(a, b),
                }
            )
    labels = {c.candidate_id: str(c.candidate) for c in d.workload.candidates}
    text = {q.query_id: " ".join(q.text.split()) for q in d.workload.queries}
    examples = []
    for case in analysis.worst_cases(per_query, loser=LEARNED, winner=WHATIF, n=6):
        g = np.flatnonzero(t.query_ids == case["query_id"])
        model_rank = {
            int(t.candidate_ids[j]): r
            for r, j in enumerate(
                g[
                    metrics.best_first(
                        d.scores[LEARNED][g], t.n_cols[g], t.candidate_ids[g]
                    )
                ],
                1,
            )
        }
        whatif_rank = {
            int(t.candidate_ids[j]): r
            for r, j in enumerate(
                g[
                    metrics.best_first(
                        d.scores[WHATIF][g], t.n_cols[g], t.candidate_ids[g]
                    )
                ],
                1,
            )
        }
        for j in g:
            cid = int(t.candidate_ids[j])
            examples.append(
                {
                    "direction": d.label,
                    "query_id": case["query_id"],
                    "template": case["template"],
                    "spearman_gap_whatif_minus_learned": case["spearman_gap"],
                    "candidate": labels[cid],
                    "measured_speedup": float(t.speedup[j]),
                    "learned_predicted_speedup": float(np.exp(d.scores[LEARNED][j])),
                    "learned_rank": model_rank[cid],
                    "whatif_benefit": float(d.scores[WHATIF][j]),
                    "whatif_rank": whatif_rank[cid],
                    "query": text[case["query_id"]][:200],
                }
            )
    return per_query, templates, paired, examples


def elapsed(start: float) -> str:
    return f"{time.monotonic() - start:.0f}s"
