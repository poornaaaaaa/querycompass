"""One cross-workload split: train on one workload, test on the other, compare with both baselines.

Order of work (nothing is written until the end, and never when dry_run=True):
  1. read both workloads (read only);
  2. choose hyper-parameters by cross-validation INSIDE the training workload;
  3. train the 5-model ensemble on the training workload alone;
  4. score the held-out workload once: the model, and the stored what-if and heuristic baselines;
  5. write the model files and report.json, and one qc.model_version row carrying the metrics.
The test workload enters at step 4 only. tests/test_model.py checks that changing its labels
cannot change the saved model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

from querycompass.baselines import heuristic, whatif
from querycompass.migrate import PROJECT_ROOT
from querycompass.model import metrics, train
from querycompass.model.data import (
    FEATURES_DIR,
    Dataset,
    load_baseline_scores,
    load_dataset,
)

ALGORITHM = "lightgbm_ensemble"
MODELS_DIR = PROJECT_ROOT / "data" / "models"
DEFAULT_DBNAME = "querycompass"


def models_dir_for(dbname: str) -> Path:
    """data/models for the development database, data/models/<dbname> for any other one, so a run
    on a second database (the SF 1 run) never collides with the files of the first."""
    return MODELS_DIR if dbname == DEFAULT_DBNAME else MODELS_DIR / dbname


MODEL_KEY = "lightgbm_ensemble"
BASELINES = {"hypopg_whatif": whatif.ALGORITHM, "column_frequency": heuristic.ALGORITHM}


def json_safe(value):
    """NaN and infinity cannot be stored in JSON or jsonb; they become null (= not defined)."""
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(v) for v in value]
    return value


class ModelExists(RuntimeError):
    """A model_version row with this tag exists already."""


@dataclass
class SplitReport:
    train_workload: str
    test_workload: str
    version_tag: str
    seed: int
    threshold: float
    n_train_rows: int
    n_train_queries: int
    n_test_rows: int
    n_test_queries: int
    params: dict
    cv: list[dict]
    methods: dict[str, dict] = field(default_factory=dict)  # name -> metrics
    unavailable: dict[str, str] = field(default_factory=dict)  # baseline -> reason
    uncertainty: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    model_version_id: int | None = None
    artifact_dir: str | None = None

    def as_dict(self) -> dict:
        return json_safe(
            {
                "split": "cross-workload",
                "train_workload": self.train_workload,
                "test_workload": self.test_workload,
                "version_tag": self.version_tag,
                "seed": self.seed,
                "good_speedup_threshold": self.threshold,
                "ks": list(metrics.KS),
                "n_train_rows": self.n_train_rows,
                "n_train_queries": self.n_train_queries,
                "n_test_rows": self.n_test_rows,
                "n_test_queries": self.n_test_queries,
                "chosen_params": self.params,
                "cross_validation_on_training_workload": self.cv,
                "heldout": self.methods,
                "baselines_unavailable": self.unavailable,
                "uncertainty": self.uncertainty,
                "notes": self.notes,
            }
        )


def default_tag(train_workload: str, seed: int) -> str:
    """The model depends on the training workload and the seed only, so the tag says just that."""
    return f"train_{train_workload}_seed{seed}"


def _check_free(conn: psycopg.Connection, tag: str) -> None:
    taken = conn.execute(
        "SELECT 1 FROM qc.model_version WHERE algorithm = %s AND version_tag = %s",
        (ALGORITHM, tag),
    ).fetchone()
    if taken:
        raise ModelExists(
            f"model_version ({ALGORITHM}, {tag}) already exists. Pass a different --tag, "
            "or run with --dry-run to see the numbers without storing."
        )


def _notes(train_data: Dataset, test_data: Dataset) -> list[str]:
    notes = []
    for data in (train_data, test_data):
        if data.unlabelled:
            notes.append(
                f"{data.workload}: {data.unlabelled} feature rows have no measured label and were left out"
            )
        if data.unfeatured:
            notes.append(
                f"{data.workload}: {data.unfeatured} measured pairs have no feature row and were left out"
            )
    return notes


def evaluate_split(
    conn: psycopg.Connection,
    train_data: Dataset,
    test_data: Dataset,
    seed: int = train.MASTER_SEED,
    seeds: tuple[int, ...] = train.ENSEMBLE_SEEDS,
    threshold: float = metrics.GOOD_SPEEDUP,
    tag: str | None = None,
) -> tuple[SplitReport, train.Ensemble]:
    """Train on train_data, test on test_data. Reads the database for baselines; writes nothing."""
    if train_data.workload_id == test_data.workload_id:
        raise ValueError(
            "train and test are the same workload; the headline protocol is cross-workload only"
        )
    params, cv = train.cross_validate(train_data, seed)  # training workload only
    ensemble = train.train_ensemble(train_data, params, seeds)  # training workload only
    predicted, spread = ensemble.predict(test_data.X)
    report = SplitReport(
        train_workload=train_data.workload,
        test_workload=test_data.workload,
        version_tag=tag or default_tag(train_data.workload, seed),
        seed=seed,
        threshold=threshold,
        n_train_rows=len(train_data),
        n_train_queries=train_data.n_queries,
        n_test_rows=len(test_data),
        n_test_queries=test_data.n_queries,
        params=params,
        cv=cv,
        notes=_notes(train_data, test_data),
    )

    def score_with(scores: np.ndarray) -> dict:
        return metrics.evaluate(
            test_data.query_ids,
            test_data.candidate_ids,
            test_data.n_cols,
            test_data.speedup,
            scores,
            threshold=threshold,
        )

    report.methods[MODEL_KEY] = score_with(predicted)
    for name, algorithm in BASELINES.items():
        scores, why = load_baseline_scores(conn, algorithm, test_data)
        if scores is None:
            report.unavailable[name] = why
        else:
            report.methods[name] = score_with(scores)
    report.uncertainty = metrics.uncertainty_summary(spread, predicted, test_data.y)
    return report, ensemble


def store_model(
    conn: psycopg.Connection,
    report: SplitReport,
    ensemble: train.Ensemble,
    train_data: Dataset,
    models_dir: Path = MODELS_DIR,
) -> None:
    """Write the member files and report.json, and the model_version row, together."""
    directory = models_dir / f"{ALGORITHM}__{report.version_tag}"
    hyperparameters = {
        **train.BASE_PARAMS,
        **report.params,
        "num_boost_round": train.NUM_BOOST_ROUND,
        "ensemble_seeds": list(ensemble.seeds),
        "uncertainty": "seed ensemble, sample standard deviation of the members",
    }
    try:
        shown = str(directory.relative_to(PROJECT_ROOT))
    except ValueError:
        shown = str(directory)
    with conn.transaction():
        row = conn.execute(
            "INSERT INTO qc.model_version (algorithm, version_tag, trained_on_workload_id, seed, "
            " feature_names, hyperparameters, metrics, artifact_path) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING model_version_id",
            (
                ALGORITHM,
                report.version_tag,
                train_data.workload_id,
                report.seed,
                Jsonb(list(ensemble.feature_names)),
                Jsonb(hyperparameters),
                Jsonb(report.as_dict()),
                shown,
            ),
        ).fetchone()
        assert row is not None
        report.model_version_id = row[0]
        ensemble.save(directory)  # refuses to overwrite an existing folder
        (directory / "report.json").write_text(
            json.dumps(
                {**report.as_dict(), "model_version_id": row[0]},
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    report.artifact_dir = shown


def run_split(
    conn: psycopg.Connection,
    train_workload: str,
    test_workload: str,
    *,
    seed: int = train.MASTER_SEED,
    threshold: float = metrics.GOOD_SPEEDUP,
    tag: str | None = None,
    dry_run: bool = False,
    features_dir: Path = FEATURES_DIR,
    models_dir: Path = MODELS_DIR,
) -> SplitReport:
    seeds = tuple(range(seed, seed + len(train.ENSEMBLE_SEEDS)))
    version_tag = tag or default_tag(train_workload, seed)
    if not dry_run:
        _check_free(conn, version_tag)  # fail before the work, not after
        folder = models_dir / f"{ALGORITHM}__{version_tag}"
        if folder.exists():
            raise ModelExists(
                f"the model folder {folder} exists already (probably from a run on another "
                "database). Pass a different --models-dir or --tag; nothing was trained or stored."
            )
    train_data = load_dataset(conn, train_workload, features_dir)
    test_data = load_dataset(conn, test_workload, features_dir)
    report, ensemble = evaluate_split(
        conn, train_data, test_data, seed, seeds, threshold, version_tag
    )
    if not dry_run:
        store_model(conn, report, ensemble, train_data, models_dir)
    return report
