"""Train LightGBM to predict log(measured speedup), with uncertainty from a seed ensemble.

UNCERTAINTY: an ensemble of 5 models, seeds 42 to 46 (docs/evaluation_protocol.md section 8).
Why this and not quantile regression:
  * the prediction we rank by is the ensemble mean, which is steadier than any single model, and
    the spread (standard deviation over the members) says how much the answer depends on luck;
  * quantile regression would train separate models for each quantile, whose predictions can cross
    (a "10% quantile" above the "90% quantile"), and the median is a different target from the mean
    that the other methods are compared against;
  * both cost seconds here, so the simpler thing to explain wins.
The spread measures model variance only. It cannot see label noise, so it is checked against the
real error on the held-out workload (metrics.uncertainty_summary) before anyone trusts it.

Seeds differ only through LightGBM's own randomness (row bagging and feature sampling), so the
ensemble members use bagging_fraction and feature_fraction below 1. With deterministic=True, one
thread and fixed seeds, the same data always gives the same models.

HYPER-PARAMETERS are chosen by cross-validation inside the training workload only. The folds hold out
whole templates (a template's queries differ only in constants, so splitting them between train and
validation would flatter the model). The test workload is never passed to anything in this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from querycompass.features.build import FEATURE_NAMES
from querycompass.model.data import Dataset
from querycompass.model.metrics import per_query_spearman

MASTER_SEED = 42
ENSEMBLE_SEEDS = (42, 43, 44, 45, 46)
NUM_BOOST_ROUND = 200
BASE_PARAMS: dict = {
    "objective": "regression",
    "learning_rate": 0.05,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "verbose": -1,
}
# Small on purpose: about 1.5k rows per workload. Every cell is tried by cross-validation.
GRID: tuple[dict, ...] = tuple(
    {"num_leaves": leaves, "min_data_in_leaf": leaf_rows}
    for leaves in (7, 15)
    for leaf_rows in (10, 40)
)
CV_FOLDS = 5


def fit(
    X: np.ndarray,
    y: np.ndarray,
    params: dict,
    seed: int,
    names: tuple[str, ...] = FEATURE_NAMES,
) -> lgb.Booster:
    """One model. NaN in X means "missing" and is handled by LightGBM."""
    dataset = lgb.Dataset(X, label=y, feature_name=list(names))
    return lgb.train(
        {**BASE_PARAMS, **params, "seed": seed},
        dataset,
        num_boost_round=NUM_BOOST_ROUND,
    )


@dataclass
class Ensemble:
    boosters: list[lgb.Booster]
    seeds: tuple[int, ...]
    params: dict  # the grid cell chosen by cross-validation
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean predicted log-speedup, spread = sample standard deviation over the members)."""
        if X.shape[1] != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} feature columns, got {X.shape[1]}"
            )
        each = np.vstack([b.predict(X) for b in self.boosters])
        spread = each.std(axis=0, ddof=1) if len(self.boosters) > 1 else 0 * each[0]
        return each.mean(axis=0), spread

    def save(self, directory: Path) -> list[Path]:
        directory.mkdir(parents=True, exist_ok=False)
        paths = []
        for seed, booster in zip(self.seeds, self.boosters, strict=True):
            path = directory / f"member_seed{seed}.txt"
            booster.save_model(str(path))
            paths.append(path)
        return paths

    @classmethod
    def load(cls, directory: Path, seeds: tuple[int, ...], params: dict) -> Ensemble:
        boosters = [
            lgb.Booster(model_file=str(directory / f"member_seed{s}.txt"))
            for s in seeds
        ]
        return cls(boosters, seeds, params)


def group_folds(groups: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold number per row; all rows of a group share a fold. Same inputs, same folds."""
    names = sorted(set(groups.tolist()))
    if len(names) < 2:
        raise ValueError(
            "cross-validation needs at least 2 templates (or queries) in the training workload"
        )
    n_folds = min(n_folds, len(names))
    order = np.random.RandomState(seed).permutation(len(names))
    fold_of = {names[i]: position % n_folds for position, i in enumerate(order)}
    return np.array([fold_of[g] for g in groups.tolist()])


def cross_validate(
    train: Dataset, seed: int = MASTER_SEED, grid: tuple[dict, ...] = GRID
) -> tuple[dict, list[dict]]:
    """Pick the grid cell with the best mean per-query Spearman on held-out folds.

    Returns (best params, one record per cell). Ties go to the earlier cell of the grid.
    """
    folds = group_folds(train.groups, CV_FOLDS, seed)
    y = train.y
    table = []
    for params in grid:
        scores = []
        for fold in sorted(set(folds.tolist())):
            held = folds == fold
            model = fit(train.X[~held], y[~held], params, seed, train.feature_names)
            rho, used, _ = per_query_spearman(
                train.query_ids[held], model.predict(train.X[held]), train.speedup[held]
            )
            if used:
                scores.append(rho)
        table.append(
            {
                "params": params,
                "cv_spearman": float(np.mean(scores)) if scores else float("nan"),
                "folds": len(scores),
            }
        )
    usable = [r for r in table if not np.isnan(r["cv_spearman"])]
    if not usable:
        raise ValueError("cross-validation produced no usable fold")
    best = max(usable, key=lambda r: r["cv_spearman"])
    return best["params"], table


def cv_rmse(train: Dataset, params: dict, seed: int = MASTER_SEED) -> float:
    """Root mean squared error of log-speedup on held-out folds of the TRAINING workload.

    This is the error scale the verifier uses to turn a prediction into a confidence. It comes from
    the training workload only (the same template-wise folds as cross_validate), so no test data is
    involved. One model per fold, seed fixed.
    """
    folds = group_folds(train.groups, CV_FOLDS, seed)
    y = train.y
    out = np.empty(len(y))
    for fold in sorted(set(folds.tolist())):
        held = folds == fold
        model = fit(train.X[~held], y[~held], params, seed, train.feature_names)
        out[held] = model.predict(train.X[held])
    return float(np.sqrt(np.mean((out - y) ** 2)))


def train_ensemble(
    train: Dataset,
    params: dict,
    seeds: tuple[int, ...] = ENSEMBLE_SEEDS,
) -> Ensemble:
    """Train one model per seed on the whole training workload. Takes no test data by design."""
    X, y = train.X, train.y
    boosters = [fit(X, y, params, s, train.feature_names) for s in seeds]
    return Ensemble(boosters, tuple(seeds), params, train.feature_names)
