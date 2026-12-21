"""Tests for model/variants.py and with_coverage, on two small labelled workloads in a test database."""

from __future__ import annotations

import numpy as np
import pytest
from test_model import build_workload

from querycompass.features.coverage import COVERAGE_FEATURES
from querycompass.model import train, variants
from querycompass.model.data import load_dataset, with_coverage
from querycompass.model.run import MODEL_KEY, evaluate_split


@pytest.fixture
def two(conn, tmp_path):
    feats = tmp_path / "features"
    build_workload(conn, feats, "wl_a", 1)
    build_workload(conn, feats, "wl_b", 2)
    conn.commit()
    return feats


def test_coverage_columns_are_added_for_every_pair(conn, two):
    data = load_dataset(conn, "wl_a", two)
    cov = with_coverage(conn, data)
    assert cov.feature_names[-2:] == COVERAGE_FEATURES and len(cov) == len(data)
    assert np.array_equal(cov.X[:, : data.X.shape[1]], data.X, equal_nan=True)
    # the made-up queries are "SELECT <n>", which read no column: every index covers them
    assert np.all(cov.X[:, -2:] == 1.0)


def test_every_method_is_scored_and_the_frozen_row_matches_the_headline_code(conn, two):
    test_data, scores, details = variants.score_direction(conn, "wl_a", "wl_b", 42, two)
    assert set(scores) == {*variants.LEARNED, variants.WHATIF, variants.HEURISTIC}
    assert details[variants.PRIMARY]["lam"] in (0.0, 0.25, 0.5, 0.75, 1.0)
    rows = variants.compare(test_data, scores, details, "wl_a -> wl_b")
    by_method = {r["method"]: r for r in rows}
    headline, _ = evaluate_split(
        conn, load_dataset(conn, "wl_a", two), load_dataset(conn, "wl_b", two),
        42, train.ENSEMBLE_SEEDS,
    )  # fmt: skip
    expected = headline.methods[MODEL_KEY]
    for key in ("spearman", "precision_at_3", "precision_at_5"):
        assert by_method[variants.FROZEN][key] == pytest.approx(expected[key])
    learned = by_method[variants.PRIMARY]
    assert learned["spearman_minus_whatif_ci_low"] <= learned["spearman_minus_whatif"]
    assert learned["spearman_minus_whatif"] <= learned["spearman_minus_whatif_ci_high"]
    assert "lam" not in by_method[variants.WHATIF]
