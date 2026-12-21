"""The what-if correction model (secondary analysis, protocol dated note of 21 Dec 2026).

The frozen model predicts log(speedup) from scratch and ranks below what-if at SF 1. This variant
starts FROM what-if and learns only how wrong it is:

  b      = -log(1 - whatif_benefit_ratio)   the what-if estimate as a log speedup (0 when missing).
           whatif_benefit_ratio is the estimated cost saved / the query's estimated cost, and the
           cost is the same for every candidate of a query, so within a query b orders candidates
           exactly as the stored what-if baseline does.
  target = log(measured speedup) - b        what the model learns (the correction)
  score  = b + lam * mean correction of the seed ensemble

lam (from LAMBDAS) and the grid cell are chosen together by cross-validation INSIDE the training
workload (template-wise folds, mean per-query Spearman, as train.cross_validate). A tie goes to the
smaller lam. With lam = 0 the score ranks exactly like what-if, so the variant is never fitted to
move away from what-if unless that helped on held-out templates of the training workload. That is
no promise about the test workload, which is never seen here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from querycompass.model import train
from querycompass.model.data import Dataset
from querycompass.model.metrics import per_query_spearman

LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
RATIO = "whatif_benefit_ratio"


def whatif_log_speedup(data: Dataset) -> np.ndarray:
    """b per row. Strictly increasing in the what-if benefit within a query; 0 when missing."""
    ratio = data.X[:, data.feature_names.index(RATIO)]
    out = np.zeros(len(ratio))
    known = ~np.isnan(ratio)
    if np.any(ratio[known] >= 1.0):
        raise ValueError(
            "a what-if benefit ratio is 1 or more: the estimate has no log speedup"
        )
    out[known] = -np.log1p(-ratio[known])
    return out


@dataclass
class ResidualModel:
    ensemble: train.Ensemble
    lam: float

    def predict(self, data: Dataset) -> tuple[np.ndarray, np.ndarray]:
        """(score as a log speedup, spread of the scaled correction over the seed members)."""
        correction, spread = self.ensemble.predict(data.X)
        return whatif_log_speedup(data) + self.lam * correction, self.lam * spread


def cross_validate(
    train_data: Dataset,
    seed: int = train.MASTER_SEED,
    grid: tuple[dict, ...] = train.GRID,
    lambdas: tuple[float, ...] = LAMBDAS,
) -> tuple[dict, float, list[dict]]:
    """Best (grid cell, lam) by mean per-query Spearman on held-out template folds.

    Returns (params, lam, one record per (cell, lam)). Ties: smaller lam, then the earlier cell.
    """
    folds = train.group_folds(train_data.groups, train.CV_FOLDS, seed)
    base = whatif_log_speedup(train_data)
    target = train_data.y - base
    table = []
    for params in grid:
        correction = np.empty(len(target))
        for fold in sorted(set(folds.tolist())):
            held = folds == fold
            model = train.fit(
                train_data.X[~held],
                target[~held],
                params,
                seed,
                train_data.feature_names,
            )
            correction[held] = model.predict(train_data.X[held])
        for lam in lambdas:
            score = base + lam * correction
            rhos = []
            for fold in sorted(set(folds.tolist())):
                held = folds == fold
                rho, used, _ = per_query_spearman(
                    train_data.query_ids[held], score[held], train_data.speedup[held]
                )
                if used:
                    rhos.append(rho)
            table.append(
                {
                    "params": params,
                    "lam": lam,
                    "cv_spearman": float(np.mean(rhos)) if rhos else float("nan"),
                    "folds": len(rhos),
                }
            )
    usable = [r for r in table if not np.isnan(r["cv_spearman"])]
    if not usable:
        raise ValueError("cross-validation produced no usable fold")
    order = {id(r): i for i, r in enumerate(table)}
    best = max(usable, key=lambda r: (r["cv_spearman"], -r["lam"], -order[id(r)]))
    return best["params"], best["lam"], table


def train_residual(
    train_data: Dataset,
    seed: int = train.MASTER_SEED,
    seeds: tuple[int, ...] = train.ENSEMBLE_SEEDS,
) -> tuple[ResidualModel, list[dict]]:
    """Choose (cell, lam) by CV, then train the seed ensemble on the whole training workload."""
    params, lam, table = cross_validate(train_data, seed)
    target = train_data.y - whatif_log_speedup(train_data)
    boosters = [
        train.fit(train_data.X, target, params, s, train_data.feature_names)
        for s in seeds
    ]
    ensemble = train.Ensemble(boosters, tuple(seeds), params, train_data.feature_names)
    return ResidualModel(ensemble, lam), table
