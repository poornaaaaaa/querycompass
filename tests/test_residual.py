"""Tests for model/residual.py: the what-if correction model (protocol dated note, 21 Dec 2026)."""

from __future__ import annotations

import numpy as np
import pytest

from querycompass.features.build import FEATURE_NAMES
from querycompass.model import metrics, residual
from querycompass.model.data import Dataset, with_columns

RATIO = FEATURE_NAMES.index("whatif_benefit_ratio")
SIGNAL = FEATURE_NAMES.index("lead_pred_selectivity")


def made_up(seed=0, n_templates=10, queries=4, cands=5, whatif_useful=True):
    """Templates of queries with candidates; the measured speedup follows either the what-if
    ratio (whatif_useful) or a feature the what-if estimate does not see."""
    rng = np.random.RandomState(seed)
    n = n_templates * queries * cands
    X = rng.rand(n, len(FEATURE_NAMES))
    ratio = rng.uniform(0, 0.9, n)
    signal = rng.rand(n)
    X[:, RATIO] = ratio
    X[:, SIGNAL] = signal
    log_speedup = -np.log1p(-ratio) if whatif_useful else 3 * signal
    q = np.repeat(np.arange(n_templates * queries), cands)
    return Dataset(
        "w", 1, q.astype(np.int64), np.arange(n, dtype=np.int64),
        np.array([f"t{i // queries}" for i in q], dtype=object),
        X, np.exp(log_speedup + rng.normal(0, 0.01, n)), np.ones(n),
    )  # fmt: skip


def test_the_whatif_estimate_keeps_the_order_and_is_zero_when_missing():
    d = made_up()
    d.X[:3, RATIO] = [0.0, 0.5, np.nan]
    b = residual.whatif_log_speedup(d)
    assert b[0] == 0.0 and b[1] == pytest.approx(np.log(2.0)) and b[2] == 0.0
    order = np.argsort(d.X[3:, RATIO])
    assert np.all(np.diff(b[3:][order]) > 0)  # strictly increasing in the ratio


def test_a_ratio_of_one_or_more_is_refused():
    d = made_up()
    d.X[0, RATIO] = 1.0
    with pytest.raises(ValueError, match="1 or more"):
        residual.whatif_log_speedup(d)


def test_with_lambda_zero_the_ranking_is_exactly_what_ifs():
    train_data, test = made_up(0), made_up(1, whatif_useful=False)
    model, _ = residual.train_residual(train_data, seeds=(42, 43))
    model.lam = 0.0
    score, spread = model.predict(test)
    mine = metrics.evaluate(
        test.query_ids, test.candidate_ids, test.n_cols, test.speedup, score
    )
    theirs = metrics.evaluate(
        test.query_ids, test.candidate_ids, test.n_cols, test.speedup, test.X[:, RATIO]
    )
    assert mine == theirs and np.all(spread == 0)


def test_when_what_if_is_already_right_no_correction_is_chosen():
    """Every lambda then scores the same on the folds, and a tie goes to lambda 0."""
    d = made_up(0)
    d.speedup = np.exp(residual.whatif_log_speedup(d))  # exactly what-if, no noise
    _, lam, table = residual.cross_validate(d)
    assert lam == 0.0
    assert {r["lam"] for r in table} == set(residual.LAMBDAS) and len(table) == 4 * 5


def test_when_what_if_misses_the_signal_the_correction_is_used_and_beats_it():
    d = made_up(0, whatif_useful=False)
    _, lam, table = residual.cross_validate(d)
    assert lam > 0
    best = max(r["cv_spearman"] for r in table)
    at_zero = max(r["cv_spearman"] for r in table if r["lam"] == 0.0)
    assert best > at_zero + 0.3


def test_training_uses_the_training_rows_only():
    train_data = made_up(0, whatif_useful=False)
    test = made_up(1, whatif_useful=False)
    model_a, _ = residual.train_residual(train_data, seeds=(42, 43))
    test.speedup = test.speedup[
        ::-1
    ].copy()  # changing test labels cannot change the model
    model_b, _ = residual.train_residual(train_data, seeds=(42, 43))
    assert np.array_equal(model_a.predict(test)[0], model_b.predict(test)[0])


def test_extra_feature_columns_are_appended_in_order():
    d = made_up()
    extra = with_columns(d, ("a", "b"), np.zeros((len(d), 2)))
    assert (
        extra.feature_names[-2:] == ("a", "b") and extra.X.shape[1] == d.X.shape[1] + 2
    )
    with pytest.raises(ValueError, match="shape"):
        with_columns(d, ("a",), np.zeros((3, 1)))
