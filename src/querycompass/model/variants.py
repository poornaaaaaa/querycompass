"""Ranking comparison of the frozen model, the 21 Dec 2026 variant and its two diagnostics.

Fixed in advance in docs/evaluation_protocol.md (dated note of 21 Dec 2026). For one direction
(train on one workload, test on the other), every learned method is trained on the training
workload only and scored once on the test workload, next to the stored what-if and heuristic scores:

  lightgbm_ensemble             the frozen model (same code path as the headline)
  lightgbm_ensemble_coverage    diagnostic: the frozen model plus the coverage features
  lightgbm_residual_no_coverage diagnostic: the what-if correction without the coverage features
  lightgbm_whatif_residual      the variant: what-if correction with the coverage features

Ranking metrics only (per-query Spearman, precision@3 and @5) with paired bootstrap intervals
against what-if. Nothing is built, timed or written to the database.
"""

from __future__ import annotations

import numpy as np
import psycopg

from querycompass.baselines import heuristic, whatif
from querycompass.evaluation.analysis import paired_bootstrap, per_query_table
from querycompass.model import metrics, residual, train
from querycompass.model.data import (
    FEATURES_DIR,
    Dataset,
    load_baseline_scores,
    load_dataset,
    with_coverage,
)

FROZEN = "lightgbm_ensemble"
FROZEN_COVERAGE = "lightgbm_ensemble_coverage"
RESIDUAL_ONLY = "lightgbm_residual_no_coverage"
PRIMARY = "lightgbm_whatif_residual"
WHATIF = whatif.ALGORITHM
HEURISTIC = heuristic.ALGORITHM
LEARNED = (FROZEN, FROZEN_COVERAGE, RESIDUAL_ONLY, PRIMARY)


def _plain(
    train_data: Dataset, test_data: Dataset, seed: int, seeds
) -> tuple[np.ndarray, dict]:
    params, _ = train.cross_validate(train_data, seed)
    ensemble = train.train_ensemble(train_data, params, seeds)
    predicted, _ = ensemble.predict(test_data.X)
    return predicted, {"params": params}


def _residual(
    train_data: Dataset, test_data: Dataset, seed: int, seeds
) -> tuple[np.ndarray, dict]:
    model, table = residual.train_residual(train_data, seed, seeds)
    predicted, _ = model.predict(test_data)
    best = max(r["cv_spearman"] for r in table if not np.isnan(r["cv_spearman"]))
    cv_whatif = max(
        r["cv_spearman"]
        for r in table
        if r["lam"] == 0.0 and not np.isnan(r["cv_spearman"])
    )
    return predicted, {
        "params": model.ensemble.params,
        "lam": model.lam,
        "cv_spearman_chosen": best,
        "cv_spearman_lam0": cv_whatif,
    }


def score_direction(
    conn: psycopg.Connection,
    train_name: str,
    test_name: str,
    seed: int = train.MASTER_SEED,
    features_dir=FEATURES_DIR,
) -> tuple[Dataset, dict[str, np.ndarray], dict[str, dict]]:
    """(test data, scores per method, training details per learned method)."""
    train_data = load_dataset(conn, train_name, features_dir)
    test_data = load_dataset(conn, test_name, features_dir)
    train_cov, test_cov = (
        with_coverage(conn, train_data),
        with_coverage(conn, test_data),
    )
    seeds = tuple(range(seed, seed + len(train.ENSEMBLE_SEEDS)))
    scores: dict[str, np.ndarray] = {}
    details: dict[str, dict] = {}
    scores[FROZEN], details[FROZEN] = _plain(train_data, test_data, seed, seeds)
    scores[FROZEN_COVERAGE], details[FROZEN_COVERAGE] = _plain(
        train_cov, test_cov, seed, seeds
    )
    scores[RESIDUAL_ONLY], details[RESIDUAL_ONLY] = _residual(
        train_data, test_data, seed, seeds
    )
    scores[PRIMARY], details[PRIMARY] = _residual(train_cov, test_cov, seed, seeds)
    for name in (WHATIF, HEURISTIC):
        values, why = load_baseline_scores(conn, name, test_data)
        if values is None:
            raise ValueError(why)
        scores[name] = values
    return test_data, scores, details


def compare(
    test_data: Dataset,
    scores: dict[str, np.ndarray],
    details: dict[str, dict],
    label: str,
    threshold: float = metrics.GOOD_SPEEDUP,
    seed: int = train.MASTER_SEED,
) -> list[dict]:
    """One row per method: ranking metrics, and for learned methods the paired difference with
    what-if over queries (mean and 95% bootstrap interval) for Spearman and precision@3."""
    per_query = per_query_table(
        test_data.query_ids,
        test_data.candidate_ids,
        test_data.n_cols,
        test_data.speedup,
        test_data.groups,
        scores,
        threshold,
    )
    rows = []
    for name, score in scores.items():
        row = {
            "direction": label,
            "method": name,
            **metrics.evaluate(
                test_data.query_ids,
                test_data.candidate_ids,
                test_data.n_cols,
                test_data.speedup,
                score,
                threshold=threshold,
            ),
        }
        if name in LEARNED:
            for metric in ("spearman", "precision_at_3"):
                diff = paired_bootstrap(
                    [r[f"{metric}_{name}"] for r in per_query],
                    [r[f"{metric}_{WHATIF}"] for r in per_query],
                    seed,
                )
                row[f"{metric}_minus_whatif"] = diff["mean_diff"]
                row[f"{metric}_minus_whatif_ci_low"] = diff["ci_low"]
                row[f"{metric}_minus_whatif_ci_high"] = diff["ci_high"]
            info = details[name]
            row["lam"] = info.get("lam", "")
            row["params"] = str(info["params"])
            row["cv_spearman_chosen"] = info.get("cv_spearman_chosen", "")
            row["cv_spearman_lam0"] = info.get("cv_spearman_lam0", "")
        rows.append(row)
    return rows
