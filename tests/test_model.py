"""Tests for the model package: metrics, training, data loading and the cross-workload run.

The maths is checked against hand-computed values and, for Spearman, against scipy's own
implementation. Training is checked on made-up data whose rule is known (so the model must find it).
The last group builds two small workloads in a throwaway database (the `conn` fixture) and runs the
whole split, including a leakage test: changing the test workload's labels must not change the
saved model.
"""

from __future__ import annotations

import csv
import json
import math

import numpy as np
import pytest
from scipy.stats import spearmanr

from querycompass.features.build import FEATURE_NAMES, KEY_COLUMNS
from querycompass.model import metrics, train
from querycompass.model.data import (
    DataError,
    Dataset,
    load_baseline_scores,
    load_dataset,
    read_feature_csv,
)
from querycompass.model.run import (
    ALGORITHM,
    MODELS_DIR,
    ModelExists,
    default_tag,
    evaluate_split,
    json_safe,
    models_dir_for,
    run_split,
)

COL = {name: i for i, name in enumerate(FEATURE_NAMES)}


def arr(*values, dtype=float):
    return np.array(values, dtype=dtype)


# ---------- metrics: hand-computed ----------


def test_spearman_perfect_reversed_and_constant():
    assert metrics.spearman(arr(1, 2, 3), arr(10, 20, 30)) == pytest.approx(1.0)
    assert metrics.spearman(arr(1, 2, 3), arr(30, 20, 10)) == pytest.approx(-1.0)
    assert math.isnan(metrics.spearman(arr(5, 5, 5), arr(1, 2, 3)))  # no ranking at all
    assert math.isnan(metrics.spearman(arr(1), arr(1)))  # one candidate


def test_spearman_uses_average_ranks_for_ties():
    # ranks a = (1.5, 1.5, 3), b = (1, 2, 3): covariance 1.5, variances 1.5 and 2 -> 1.5 / sqrt(3)
    assert metrics.spearman(arr(1, 1, 2), arr(1, 2, 3)) == pytest.approx(
        1.5 / math.sqrt(3)
    )


def test_spearman_agrees_with_scipy_on_random_data_with_ties():
    rng = np.random.RandomState(0)
    for _ in range(20):
        a = rng.randint(0, 6, 15).astype(float)
        b = rng.randint(0, 6, 15).astype(float)
        expected = spearmanr(a, b).statistic
        got = metrics.spearman(a, b)
        assert (math.isnan(expected) and math.isnan(got)) or got == pytest.approx(
            expected
        )


def test_per_query_spearman_averages_queries_and_leaves_out_undefined_ones():
    query = arr(1, 1, 1, 2, 2, 2, 3, 3, 3, dtype=np.int64)
    score = arr(1, 2, 3, 1, 2, 3, 7, 7, 7)  # q1 right, q2 reversed below, q3 all tied
    truth = arr(1, 5, 9, 9, 5, 1, 1, 5, 9)
    mean, used, left_out = metrics.per_query_spearman(query, score, truth)
    assert (mean, used, left_out) == (pytest.approx(0.0), 2, 1)


def test_rows_of_a_query_need_not_be_next_to_each_other():
    query = arr(2, 1, 2, 1, dtype=np.int64)
    mean, used, _ = metrics.per_query_spearman(
        query, arr(1, 1, 2, 2), arr(10, 10, 20, 20)
    )  # q1 scores (1, 2) vs truth (10, 20); q2 scores (1, 2) vs (10, 20)
    assert used == 2 and mean == pytest.approx(1.0)


def test_best_first_breaks_ties_by_fewer_columns_then_lower_candidate_id():
    order = metrics.best_first(
        arr(1, 1, 1, 5), arr(2, 1, 1, 3), arr(5, 9, 3, 7, dtype=np.int64)
    )
    assert order.tolist() == [
        3,
        2,
        1,
        0,
    ]  # score 5 first; then width 1 ids 3 and 9; then width 2


def test_precision_at_k_by_hand_with_chance_level():
    query = arr(1, 1, 1, 1, 2, 2, dtype=np.int64)
    cand = arr(1, 2, 3, 4, 5, 6, dtype=np.int64)
    n_cols = arr(1, 1, 1, 1, 1, 1)
    speedup = arr(5.0, 1.0, 2.0, 0.5, 1.2, 0.9)
    score = arr(4, 3, 2, 1, 0.1, 0.9)
    # q1 top 3 = speedups 5, 1.0, 2 -> 2 good of 3; good share overall 2 of 4
    # q2 top 3 = the only 2 candidates (0.9, 1.2) -> 1 good of 2; good share 1 of 2
    p3, chance = metrics.precision_at_k(query, score, n_cols, cand, speedup, 3)
    assert p3 == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert chance == pytest.approx((2 / 4 + 1 / 2) / 2)
    p1, _ = metrics.precision_at_k(query, score, n_cols, cand, speedup, 1)
    assert p1 == pytest.approx(
        (1 + 0) / 2
    )  # q1's best is 5.0 (good); q2's best is 0.9 (not)


def test_a_speedup_exactly_at_the_threshold_is_not_good():
    one = arr(1, 1, dtype=np.int64)
    p, _ = metrics.precision_at_k(
        one, arr(2, 1), arr(1, 1), arr(1, 2, dtype=np.int64), arr(1.10, 1.1000001), 2
    )
    assert p == pytest.approx(0.5)


def test_evaluate_returns_every_metric_for_every_k():
    query = arr(1, 1, 1, dtype=np.int64)
    out = metrics.evaluate(
        query,
        arr(1, 2, 3, dtype=np.int64),
        arr(1, 1, 1),
        arr(3, 2, 1.5),
        arr(3, 2, 1.5),
    )
    assert out["spearman"] == pytest.approx(1.0)
    assert out["spearman_queries_used"] == 1 and out["spearman_queries_left_out"] == 0
    assert out["precision_at_3"] == 1.0 and out["precision_at_5"] == 1.0
    assert out["chance_precision_at_3"] == 1.0


def test_uncertainty_summary_by_hand():
    out = metrics.uncertainty_summary(arr(0.1, 0.3), arr(1, 2), arr(1.5, 1.5))
    assert out["mean_spread"] == pytest.approx(0.2)
    assert out["mean_abs_error"] == pytest.approx(0.5) and out["rmse"] == pytest.approx(
        0.5
    )
    assert math.isnan(out["spearman_spread_vs_abs_error"])  # the error is constant
    good = metrics.uncertainty_summary(arr(0.1, 0.3), arr(1, 3), arr(1.1, 1.0))
    assert good["spearman_spread_vs_abs_error"] == pytest.approx(1.0)


def test_json_safe_turns_undefined_numbers_into_null():
    assert json_safe({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 2}}) == {
        "a": None,
        "b": [1.0, None],
        "c": {"d": 2},
    }


# ---------- training on made-up data with a known rule ----------


def made_up(seed, n_queries=60, per_query=4, n_templates=6, noise=0.1) -> Dataset:
    """log speedup = 1.2 * prefix_eq_len - 2 * scan_rows_frac + noise. Other features are noise."""
    rng = np.random.RandomState(seed)
    n = n_queries * per_query
    X = rng.uniform(0, 1, size=(n, len(FEATURE_NAMES)))
    X[:, COL["prefix_eq_len"]] = rng.randint(0, 4, n)
    X[:, COL["n_index_cols"]] = rng.randint(1, 4, n)
    X[rng.uniform(size=n) < 0.2, COL["col3_n_distinct"]] = np.nan  # missing is allowed
    y = (
        1.2 * X[:, COL["prefix_eq_len"]]
        - 2.0 * X[:, COL["scan_rows_frac"]]
        + rng.normal(0, noise, n)
    )
    query_ids = np.repeat(np.arange(1, n_queries + 1), per_query).astype(np.int64)
    templates = np.array([f"t{(q - 1) % n_templates}" for q in query_ids], dtype=object)
    return Dataset(
        "made_up",
        1,
        query_ids,
        np.arange(1, n + 1, dtype=np.int64),
        templates,
        X,
        np.exp(y),
        X[:, COL["n_index_cols"]].copy(),
    )


def test_the_target_is_the_log_of_the_measured_speedup():
    data = made_up(1)
    assert np.allclose(np.exp(data.y), data.speedup)


FAST = {"num_leaves": 7, "min_data_in_leaf": 10}


def test_the_ensemble_has_five_models_with_seeds_42_to_46_that_really_differ():
    ensemble = train.train_ensemble(made_up(1), FAST)
    assert ensemble.seeds == (42, 43, 44, 45, 46) and len(ensemble.boosters) == 5
    mean, spread = ensemble.predict(made_up(2).X)
    assert spread.shape == mean.shape and (spread > 0).all()  # seeds change the models


def test_same_data_and_seeds_give_identical_models():
    a = train.train_ensemble(made_up(1), FAST).predict(made_up(2).X)
    b = train.train_ensemble(made_up(1), FAST).predict(made_up(2).X)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_the_model_finds_the_rule_on_data_it_has_not_seen_and_beats_a_constant():
    test = made_up(2)
    mean, _ = train.train_ensemble(made_up(1), FAST).predict(test.X)
    rho, _, _ = metrics.per_query_spearman(test.query_ids, mean, test.speedup)
    assert rho > 0.8
    assert np.sqrt(np.mean((mean - test.y) ** 2)) < 0.5 * test.y.std()


def test_the_two_features_that_carry_the_rule_get_the_most_gain():
    ensemble = train.train_ensemble(made_up(1), FAST)
    gain = np.sum([b.feature_importance("gain") for b in ensemble.boosters], axis=0)
    top_two = {FEATURE_NAMES[i] for i in np.argsort(gain)[-2:]}
    assert top_two == {"prefix_eq_len", "scan_rows_frac"}


def test_a_one_model_ensemble_has_no_spread_and_a_wrong_width_is_refused():
    one = train.train_ensemble(made_up(1), FAST, seeds=(42,))
    assert (one.predict(made_up(2).X)[1] == 0).all()
    with pytest.raises(ValueError, match="feature columns"):
        one.predict(np.zeros((3, 5)))


def test_saved_models_load_back_with_the_same_predictions_and_never_overwrite(tmp_path):
    ensemble = train.train_ensemble(made_up(1), FAST)
    paths = ensemble.save(tmp_path / "m")
    assert sorted(p.name for p in paths) == [
        f"member_seed{s}.txt" for s in range(42, 47)
    ]
    loaded = train.Ensemble.load(tmp_path / "m", ensemble.seeds, FAST)
    X = made_up(2).X
    assert np.allclose(ensemble.predict(X)[0], loaded.predict(X)[0])
    with pytest.raises(FileExistsError):
        ensemble.save(tmp_path / "m")


def test_folds_keep_every_group_together_and_are_repeatable():
    groups = np.array([f"t{i % 7}" for i in range(70)], dtype=object)
    folds = train.group_folds(groups, 5, seed=42)
    for g in set(groups.tolist()):
        assert len(set(folds[groups == g].tolist())) == 1
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    assert np.array_equal(folds, train.group_folds(groups, 5, seed=42))
    assert not np.array_equal(folds, train.group_folds(groups, 5, seed=7))


def test_folds_are_capped_by_the_number_of_groups_and_need_two_groups():
    three = np.array(["a", "b", "c", "a"], dtype=object)
    assert set(train.group_folds(three, 5, 42).tolist()) == {0, 1, 2}
    with pytest.raises(ValueError, match="at least 2"):
        train.group_folds(np.array(["a", "a"], dtype=object), 5, 42)


def test_cross_validation_picks_a_grid_cell_and_never_trains_on_a_held_out_template(
    monkeypatch,
):
    data = made_up(1)
    seen = []
    real_fit = train.fit

    def spy(X, y, params, seed, *rest):
        seen.append(len(y))
        return real_fit(X, y, params, seed, *rest)

    monkeypatch.setattr(train, "fit", spy)
    best, table = train.cross_validate(data, 42)
    assert best in train.GRID and len(table) == len(train.GRID)
    assert all(r["folds"] == 5 and r["cv_spearman"] > 0.5 for r in table)
    assert len(seen) == 5 * len(train.GRID) and max(seen) < len(data)
    again, _ = train.cross_validate(data, 42)
    assert again == best  # repeatable


# ---------- two small workloads in a throwaway database ----------

N_CANDIDATES = 6


def build_workload(conn, features_dir, name, seed, n_queries=40, baselines=True):
    """Insert a workload with queries, candidates, labels and baseline scores; write its CSV."""
    rng = np.random.RandomState(seed)
    workload_id = conn.execute(
        "INSERT INTO qc.workload (name, scale_factor, generator_seed) VALUES (%s, 1, %s) "
        "RETURNING workload_id",
        (name, seed),
    ).fetchone()[0]
    candidates = []
    for i in range(N_CANDIDATES):
        cid = conn.execute(
            "INSERT INTO qc.candidate_index (workload_id, table_name) VALUES (%s, 't') "
            "RETURNING candidate_id",
            (workload_id,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO qc.candidate_index_column VALUES (%s, 1, %s)", (cid, f"c{i}")
        )
        candidates.append(cid)
    pairs = []  # (query_id, candidate_id, features, speedup)
    for q in range(n_queries):
        qid = conn.execute(
            "INSERT INTO qc.query (workload_id, template_name, query_text) VALUES (%s, %s, %s) "
            "RETURNING query_id",
            (workload_id, f"{name}_t{q % 5}", f"SELECT {q}"),
        ).fetchone()[0]
        for cid in rng.choice(candidates, 4, replace=False):
            x = rng.uniform(0, 1, len(FEATURE_NAMES))
            x[COL["prefix_eq_len"]] = rng.randint(0, 4)
            x[COL["n_index_cols"]] = 1
            y = (
                1.2 * x[COL["prefix_eq_len"]]
                - 2.0 * x[COL["scan_rows_frac"]]
                + rng.normal(0, 0.1)
            )
            pairs.append((qid, int(cid), x, float(np.exp(y))))
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO qc.experiment (query_id, candidate_id, status, repeats, seed, "
            " median_ms_without, median_ms_with, shared_hit_without, shared_read_without, "
            " shared_hit_with, shared_read_with) VALUES (%s, %s, 'ok', 5, 42, %s, %s, 1, 1, 1, 1)",
            [(q, c, 100.0 * s, 100.0) for q, c, _, s in pairs],
        )
    features_dir.mkdir(parents=True, exist_ok=True)
    with (features_dir / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*KEY_COLUMNS, *FEATURE_NAMES])
        for q, c, x, _ in pairs:
            writer.writerow([q, c, *("" if np.isnan(v) else repr(float(v)) for v in x)])
    if baselines:
        add_baseline(conn, workload_id, "hypopg_whatif", name, pairs, rng, "truth")
        add_baseline(
            conn, workload_id, "column_frequency", name, pairs, rng, "candidate"
        )
    return {"workload_id": workload_id, "pairs": pairs}


def add_baseline(conn, workload_id, algorithm, tag, pairs, rng, kind, skip_last=False):
    version = conn.execute(
        "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, "
        " feature_names, artifact_path) VALUES (%s, %s, %s, 42, '[]', 'x') "
        "RETURNING model_version_id",
        (algorithm, tag, workload_id),
    ).fetchone()[0]
    rows, counter = [], {}
    for q, c, _, s in pairs[: -1 if skip_last else None]:
        score = float(np.log(s) + rng.normal(0, 0.3)) if kind == "truth" else float(c)
        counter[q] = counter.get(q, 0) + 1
        rows.append((version, q, c, counter[q], score))  # rank_no only has to be unique
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO qc.baseline_score (model_version_id, query_id, candidate_id, rank_no, score) "
            "VALUES (%s, %s, %s, %s, %s)",
            rows,
        )
    return version


@pytest.fixture
def two(conn, tmp_path):
    feats = tmp_path / "features"
    a = build_workload(conn, feats, "wl_a", 1)
    b = build_workload(conn, feats, "wl_b", 2)
    return {"a": a, "b": b, "features": feats, "models": tmp_path / "models"}


def split(conn, two, train_name="wl_a", test_name="wl_b", **kw):
    return run_split(
        conn,
        train_name,
        test_name,
        features_dir=two["features"],
        models_dir=two["models"],
        **kw,
    )


def test_the_migration_adds_a_metrics_column_that_baseline_rows_leave_empty(conn, two):
    row = conn.execute(
        "SELECT metrics FROM qc.model_version WHERE algorithm = 'hypopg_whatif' LIMIT 1"
    ).fetchone()
    assert row[0] == {}


def test_load_dataset_aligns_features_labels_templates_and_missing_values(conn, two):
    data = load_dataset(conn, "wl_a", two["features"])
    assert len(data) == 160 and data.n_queries == 40 and data.X.shape == (160, 38)
    assert sorted(set(data.groups.tolist())) == [f"wl_a_t{i}" for i in range(5)]
    assert list(zip(data.query_ids, data.candidate_ids, strict=True)) == sorted(
        zip(data.query_ids, data.candidate_ids, strict=True)
    )
    truth = {(q, c): s for q, c, _, s in two["a"]["pairs"]}
    for q, c, s in zip(data.query_ids, data.candidate_ids, data.speedup, strict=True):
        assert s == pytest.approx(truth[(q, c)])
    assert (data.n_cols == 1).all() and data.unlabelled == 0 and data.unfeatured == 0


def test_an_empty_csv_cell_is_read_as_missing(tmp_path):
    path = tmp_path / "w.csv"
    row = ["1", "2"] + ["1"] * (len(FEATURE_NAMES) - 1) + [""]
    path.write_text(
        ",".join([*KEY_COLUMNS, *FEATURE_NAMES]) + "\n" + ",".join(row) + "\n"
    )
    keys, matrix = read_feature_csv(path)
    assert keys == [(1, 2)] and np.isnan(matrix[0, -1]) and matrix[0, 0] == 1.0


def test_pairs_without_a_label_or_without_features_are_dropped_and_counted(conn, two):
    conn.execute(
        "DELETE FROM qc.experiment WHERE experiment_id = (SELECT min(experiment_id) FROM qc.experiment "
        "JOIN qc.query USING (query_id) WHERE workload_id = %s)",
        (two["a"]["workload_id"],),
    )
    conn.execute(
        "UPDATE qc.experiment SET status = 'timeout', median_ms_without = NULL, median_ms_with = NULL, "
        "shared_hit_without = NULL, shared_read_without = NULL, shared_hit_with = NULL, "
        "shared_read_with = NULL WHERE experiment_id = (SELECT max(experiment_id) FROM qc.experiment "
        "JOIN qc.query USING (query_id) WHERE workload_id = %s)",
        (two["a"]["workload_id"],),
    )
    data = load_dataset(conn, "wl_a", two["features"])
    assert len(data) == 158 and data.unlabelled == 2  # a failed experiment is no label


def test_repeated_runs_of_a_pair_are_combined_by_their_median(conn, two):
    q, c, _, s = two["a"]["pairs"][0]
    conn.execute(
        "INSERT INTO qc.experiment (query_id, candidate_id, run_no, status, repeats, seed, "
        " median_ms_without, median_ms_with, shared_hit_without, shared_read_without, "
        " shared_hit_with, shared_read_with) VALUES (%s, %s, 2, 'ok', 5, 42, %s, 100, 1, 1, 1, 1)",
        (q, c, 100.0 * (s + 2)),
    )
    data = load_dataset(conn, "wl_a", two["features"])
    at = int(np.flatnonzero((data.query_ids == q) & (data.candidate_ids == c))[0])
    assert data.speedup[at] == pytest.approx(s + 1)  # the middle of two runs


def test_unusable_inputs_say_what_to_run(conn, two, tmp_path):
    with pytest.raises(DataError, match="not in qc.workload"):
        load_dataset(conn, "nope", two["features"])
    with pytest.raises(DataError, match="querycompass.features"):
        load_dataset(conn, "wl_a", tmp_path / "empty")
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "wl_a.csv").write_text("query_id,candidate_id,old_feature\n")
    with pytest.raises(DataError, match="different column list"):
        load_dataset(conn, "wl_a", bad)


def test_baseline_scores_are_read_per_pair_and_missing_runs_are_reported(conn, two):
    data = load_dataset(conn, "wl_b", two["features"])
    scores, why = load_baseline_scores(conn, "hypopg_whatif", data)
    assert why == "" and scores.shape == (len(data),) and not np.isnan(scores).any()
    none, why = load_baseline_scores(conn, "no_such_baseline", data)
    assert none is None and "has not been run" in why
    wl_c = build_workload(conn, two["features"], "wl_c", 3, baselines=False)
    rng = np.random.RandomState(0)
    add_baseline(
        conn,
        wl_c["workload_id"],
        "hypopg_whatif",
        "wl_c",
        wl_c["pairs"],
        rng,
        "truth",
        True,
    )
    partial, why = load_baseline_scores(
        conn, "hypopg_whatif", load_dataset(conn, "wl_c", two["features"])
    )
    assert partial is None and "no score for 1 of 160" in why


def test_the_latest_baseline_run_is_the_one_used(conn, two):
    data = load_dataset(conn, "wl_b", two["features"])
    first, _ = load_baseline_scores(conn, "column_frequency", data)
    add_baseline(
        conn,
        two["b"]["workload_id"],
        "column_frequency",
        "wl_b_again",
        two["b"]["pairs"],
        np.random.RandomState(0),
        "truth",
    )
    second, _ = load_baseline_scores(conn, "column_frequency", data)
    assert not np.array_equal(first, second)


def test_a_split_trains_on_one_workload_tests_on_the_other_and_stores_the_model(
    conn, two
):
    report = split(conn, two)
    assert (report.train_workload, report.test_workload) == ("wl_a", "wl_b")
    assert report.version_tag == default_tag("wl_a", 42) == "train_wl_a_seed42"
    model = report.methods["lightgbm_ensemble"]
    assert (
        model["spearman"] > 0.7
        and model["precision_at_3"] > model["chance_precision_at_3"]
    )
    # the what-if stand-in in this test is the truth plus noise, so its ranking is clearly positive
    assert report.methods["hypopg_whatif"]["spearman"] > 0.3
    assert not report.unavailable
    row = conn.execute(
        "SELECT algorithm, version_tag, trained_on_workload_id, seed, feature_names, hyperparameters, "
        "metrics, artifact_path FROM qc.model_version WHERE model_version_id = %s",
        (report.model_version_id,),
    ).fetchone()
    algorithm, tag, trained_on, seed, names, params, stored, _path = row
    assert (algorithm, tag, trained_on, seed) == (
        ALGORITHM,
        "train_wl_a_seed42",
        two["a"]["workload_id"],
        42,
    )
    assert names == list(FEATURE_NAMES)
    assert params["ensemble_seeds"] == [42, 43, 44, 45, 46]
    assert params["deterministic"] is True and params["num_threads"] == 1
    assert stored["train_workload"] == "wl_a" and stored["test_workload"] == "wl_b"
    assert stored["heldout"]["lightgbm_ensemble"]["spearman"] == pytest.approx(
        model["spearman"]
    )
    assert set(stored["heldout"]) == {
        "lightgbm_ensemble",
        "hypopg_whatif",
        "column_frequency",
    }
    assert stored["uncertainty"]["mean_spread"] > 0
    folder = two["models"] / f"{ALGORITHM}__train_wl_a_seed42"
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        ["report.json", *(f"member_seed{s}.txt" for s in range(42, 47))]
    )
    on_disk = json.loads((folder / "report.json").read_text())
    assert (
        on_disk["heldout"] == stored["heldout"]
        and on_disk["model_version_id"] == report.model_version_id
    )


def test_the_reverse_direction_is_its_own_model_trained_on_the_other_workload(
    conn, two
):
    forward = split(conn, two, "wl_a", "wl_b")
    backward = split(conn, two, "wl_b", "wl_a")
    rows = conn.execute(
        "SELECT version_tag, trained_on_workload_id FROM qc.model_version WHERE algorithm = %s "
        "ORDER BY model_version_id",
        (ALGORITHM,),
    ).fetchall()
    assert rows == [
        ("train_wl_a_seed42", two["a"]["workload_id"]),
        ("train_wl_b_seed42", two["b"]["workload_id"]),
    ]
    assert forward.model_version_id != backward.model_version_id
    assert (
        backward.test_workload == "wl_a"
        and backward.methods["lightgbm_ensemble"]["spearman"] > 0.7
    )


def test_a_model_folder_left_by_another_database_is_refused_before_any_work(
    conn, two, monkeypatch
):
    # the SF 1 run: same workload names and seed as the SF 0.1 run, so the same folder name
    folder = two["models"] / f"{ALGORITHM}__train_wl_a_seed42"
    folder.mkdir(parents=True)
    (folder / "member_seed42.txt").write_text("the other database's model\n")
    monkeypatch.setattr(
        "querycompass.model.run.evaluate_split",
        lambda *a, **k: pytest.fail("trained although the folder exists"),
    )
    with pytest.raises(ModelExists, match="exists already"):
        split(conn, two)
    assert (folder / "member_seed42.txt").read_text() == "the other database's model\n"
    assert (
        conn.execute(
            "SELECT count(*) FROM qc.model_version WHERE algorithm = %s", (ALGORITHM,)
        ).fetchone()[0]
        == 0
    )


def test_each_database_gets_its_own_model_folder():
    assert models_dir_for("querycompass") == MODELS_DIR
    assert models_dir_for("querycompass_sf1") == MODELS_DIR / "querycompass_sf1"


def test_a_second_run_with_the_same_tag_is_refused_before_any_work(conn, two):
    split(conn, two)
    with pytest.raises(ModelExists, match="already exists"):
        split(conn, two)
    assert (
        conn.execute(
            "SELECT count(*) FROM qc.model_version WHERE algorithm = %s", (ALGORITHM,)
        ).fetchone()[0]
        == 1
    )
    other = split(conn, two, tag="second")
    assert other.version_tag == "second"


def test_a_dry_run_stores_nothing_in_the_database_or_on_disk(conn, two):
    report = split(conn, two, dry_run=True)
    assert report.model_version_id is None and report.artifact_dir is None
    assert (
        conn.execute(
            "SELECT count(*) FROM qc.model_version WHERE algorithm = %s", (ALGORITHM,)
        ).fetchone()[0]
        == 0
    )
    assert not two["models"].exists()
    split(
        conn, two, dry_run=True
    )  # repeatable even though the tag would be free anyway


def test_training_on_the_test_workload_is_refused(conn, two):
    with pytest.raises(ValueError, match="cross-workload"):
        split(conn, two, "wl_a", "wl_a")


def test_a_baseline_that_was_not_run_is_reported_not_invented(conn, two):
    build_workload(conn, two["features"], "wl_nobase", 9, baselines=False)
    report = split(conn, two, "wl_a", "wl_nobase", dry_run=True)
    assert set(report.methods) == {"lightgbm_ensemble"}
    assert set(report.unavailable) == {"hypopg_whatif", "column_frequency"}
    assert "has not been run" in report.unavailable["hypopg_whatif"]


def test_changing_the_test_workloads_labels_cannot_change_the_saved_model(conn, two):
    """The leakage test: the model is a function of the training workload and the seeds only."""
    train_data = load_dataset(conn, "wl_a", two["features"])
    test_before = load_dataset(conn, "wl_b", two["features"])
    report_before, ensemble_before = evaluate_split(conn, train_data, test_before)
    conn.execute(
        "UPDATE qc.experiment SET median_ms_with = 100.0 * (1 + (experiment_id %% 7)) "
        "WHERE query_id IN (SELECT query_id FROM qc.query WHERE workload_id = %s)",
        (two["b"]["workload_id"],),
    )
    test_after = load_dataset(conn, "wl_b", two["features"])
    assert not np.allclose(
        test_before.speedup, test_after.speedup
    )  # the labels did change
    report_after, ensemble_after = evaluate_split(conn, train_data, test_after)
    for one, other in zip(
        ensemble_before.boosters, ensemble_after.boosters, strict=True
    ):
        assert one.model_to_string() == other.model_to_string()
    assert (
        report_before.params == report_after.params
        and report_before.cv == report_after.cv
    )
    # while the held-out scores do depend on the test labels, as they should
    assert (
        report_before.methods["lightgbm_ensemble"]
        != report_after.methods["lightgbm_ensemble"]
    )


def test_undefined_metrics_are_stored_as_null_not_nan(conn, two):
    # the column_frequency stand-in scores a candidate the same in every query, so for a query whose
    # candidates are all different it is fine; force a constant score to make Spearman undefined
    conn.execute(
        "UPDATE qc.baseline_score SET score = 1 WHERE model_version_id = "
        "(SELECT model_version_id FROM qc.model_version WHERE algorithm = 'column_frequency' "
        " AND trained_on_workload_id = %s)",
        (two["b"]["workload_id"],),
    )
    report = split(conn, two)
    stored = conn.execute(
        "SELECT metrics -> 'heldout' -> 'column_frequency' ->> 'spearman' FROM qc.model_version "
        "WHERE model_version_id = %s",
        (report.model_version_id,),
    ).fetchone()[0]
    assert stored is None
    assert report.methods["column_frequency"]["spearman_queries_used"] == 0


def test_the_command_line_reports_unknown_workloads_and_prints_a_table(
    conn, two, empty_db, capsys
):
    from querycompass.model.__main__ import main, print_report

    assert (
        main(["--workload-a", "x", "--workload-b", "y", "--dbname", empty_db["dbname"]])
        == 1
    )
    assert "not in qc.workload" in capsys.readouterr().err
    print_report(split(conn, two, dry_run=True))
    out = capsys.readouterr().out
    assert "train on wl_a  ->  test on wl_b" in out
    for word in (
        "lightgbm_ensemble",
        "hypopg_whatif",
        "column_frequency",
        "chance level",
        "spearman",
        "precision_at_3",
    ):
        assert word in out
