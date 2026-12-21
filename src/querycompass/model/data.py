"""Read one workload as arrays: the feature table, the measured labels and the baseline scores.

Features come from the CSV written by `python -m querycompass.features`; labels come from
qc.experiment_label (status 'ok' only, median over repeated runs of the same pair). A feature row
without a label is dropped and counted, never guessed. Nothing here writes to the database.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psycopg

from querycompass.features.build import FEATURE_NAMES, KEY_COLUMNS
from querycompass.migrate import PROJECT_ROOT

FEATURES_DIR = PROJECT_ROOT / "data" / "features"

LABELS_SQL = """
SELECT l.query_id, l.candidate_id,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY l.speedup) AS speedup,
       q.template_name
FROM qc.experiment_label l
JOIN qc.query q USING (query_id)
WHERE q.workload_id = %s
GROUP BY l.query_id, l.candidate_id, q.template_name
"""

BASELINE_SCORES_SQL = """
SELECT b.query_id, b.candidate_id, b.score
FROM qc.baseline_score b
WHERE b.model_version_id = %s AND b.query_id IS NOT NULL
"""

LATEST_BASELINE_SQL = """
SELECT model_version_id FROM qc.model_version
WHERE algorithm = %s AND trained_on_workload_id = %s
ORDER BY trained_at DESC, model_version_id DESC LIMIT 1
"""


class DataError(ValueError):
    """The inputs cannot be used; the message says what to run."""


@dataclass
class Dataset:
    workload: str
    workload_id: int
    query_ids: np.ndarray  # int64, one per row
    candidate_ids: np.ndarray  # int64
    groups: (
        np.ndarray
    )  # template name (or "query:<id>" when there is none): the CV unit
    X: np.ndarray  # float64, NaN = missing, columns in FEATURE_NAMES order
    speedup: np.ndarray  # measured, > 0
    n_cols: np.ndarray  # index width, the tie-break of the ranking rule
    unlabelled: int = 0  # feature rows dropped because no 'ok' experiment exists
    unfeatured: int = 0  # labelled pairs with no feature row
    feature_names: tuple[str, ...] = FEATURE_NAMES  # the columns of X, in order

    def __len__(self) -> int:
        return len(self.speedup)

    @property
    def y(self) -> np.ndarray:
        """The training target: log of measured speedup (without / with)."""
        return np.log(self.speedup)

    @property
    def n_queries(self) -> int:
        return len(np.unique(self.query_ids))

    def subset(self, mask: np.ndarray) -> Dataset:
        return Dataset(
            self.workload,
            self.workload_id,
            self.query_ids[mask],
            self.candidate_ids[mask],
            self.groups[mask],
            self.X[mask],
            self.speedup[mask],
            self.n_cols[mask],
            feature_names=self.feature_names,
        )

    def without(self, dropped: tuple[str, ...]) -> Dataset:
        """The same rows with some feature columns removed (for ablations). The tie-break width
        n_cols is kept even if its feature is dropped."""
        unknown = set(dropped) - set(self.feature_names)
        if unknown:
            raise ValueError(f"unknown features: {sorted(unknown)}")
        keep = [i for i, n in enumerate(self.feature_names) if n not in dropped]
        return Dataset(
            self.workload,
            self.workload_id,
            self.query_ids,
            self.candidate_ids,
            self.groups,
            self.X[:, keep],
            self.speedup,
            self.n_cols,
            self.unlabelled,
            self.unfeatured,
            tuple(self.feature_names[i] for i in keep),
        )


def with_columns(data: Dataset, names: tuple[str, ...], values: np.ndarray) -> Dataset:
    """The same rows with extra feature columns appended (values: one row per pair)."""
    if values.shape != (len(data), len(names)):
        raise ValueError(
            f"expected shape {(len(data), len(names))}, got {values.shape}"
        )
    return Dataset(
        data.workload,
        data.workload_id,
        data.query_ids,
        data.candidate_ids,
        data.groups,
        np.hstack([data.X, values]),
        data.speedup,
        data.n_cols,
        data.unlabelled,
        data.unfeatured,
        (*data.feature_names, *names),
    )


def with_coverage(conn: psycopg.Connection, data: Dataset) -> Dataset:
    """Append the coverage features (features/coverage.py), computed from the SQL and catalog."""
    import sqlglot

    from querycompass.baselines.common import load_workload
    from querycompass.candidates.store import load_catalog
    from querycompass.features.coverage import (
        COVERAGE_FEATURES,
        coverage_features,
        read_columns,
    )

    workload = load_workload(conn, data.workload)
    catalog = load_catalog(conn, workload.schema)
    reads: dict[int, dict | None] = {}
    for query in workload.queries:
        try:
            reads[query.query_id] = read_columns(query.text, catalog)
        except sqlglot.errors.SqlglotError:  # an unreadable query keeps NaN features
            reads[query.query_id] = None
    columns = {c.candidate_id: (c.table, c.columns) for c in workload.candidates}
    values = np.array(
        [
            [
                coverage_features(reads.get(int(q)), *columns[int(c)])[name]
                for name in COVERAGE_FEATURES
            ]
            for q, c in zip(data.query_ids, data.candidate_ids, strict=True)
        ],
        dtype=np.float64,
    ).reshape(len(data), len(COVERAGE_FEATURES))
    conn.rollback()  # read only
    return with_columns(data, COVERAGE_FEATURES, values)


def features_path(workload: str, features_dir: Path = FEATURES_DIR) -> Path:
    return features_dir / f"{workload}.csv"


def read_feature_csv(path: Path) -> tuple[list[tuple[int, int]], np.ndarray]:
    """([(query_id, candidate_id)], matrix with NaN for empty cells)."""
    if not path.exists():
        raise DataError(
            f"{path} does not exist. Run: uv run python -m querycompass.features "
            f"--workload {path.stem}"
        )
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        expected = [*KEY_COLUMNS, *FEATURE_NAMES]
        if header != expected:
            raise DataError(
                f"{path} has a different column list than the code (features changed?). "
                f"Rebuild it with: uv run python -m querycompass.features --workload {path.stem}"
            )
        keys, rows = [], []
        for record in reader:
            keys.append((int(record[0]), int(record[1])))
            rows.append([float(v) if v != "" else np.nan for v in record[2:]])
    return keys, np.array(rows, dtype=np.float64).reshape(len(rows), len(FEATURE_NAMES))


def load_dataset(
    conn: psycopg.Connection, workload: str, features_dir: Path = FEATURES_DIR
) -> Dataset:
    row = conn.execute(
        "SELECT workload_id FROM qc.workload WHERE name = %s ORDER BY workload_id",
        (workload,),
    ).fetchone()
    if row is None:
        raise DataError(f"workload {workload!r} is not in qc.workload")
    workload_id = row[0]
    keys, matrix = read_feature_csv(features_path(workload, features_dir))
    labels = {
        (q, c): (float(s), t)
        for q, c, s, t in conn.execute(LABELS_SQL, (workload_id,)).fetchall()
    }
    keep = [i for i, key in enumerate(keys) if key in labels]
    kept = sorted(keep, key=lambda i: keys[i])
    if not kept:
        raise DataError(
            f"no labelled (query, candidate) pair in workload {workload!r}. "
            "Run: uv run python -m querycompass.labels"
        )
    pairs = [keys[i] for i in kept]
    X = matrix[kept]
    n_cols_at = FEATURE_NAMES.index("n_index_cols")
    return Dataset(
        workload=workload,
        workload_id=workload_id,
        query_ids=np.array([q for q, _ in pairs], dtype=np.int64),
        candidate_ids=np.array([c for _, c in pairs], dtype=np.int64),
        groups=np.array([labels[p][1] or f"query:{p[0]}" for p in pairs], dtype=object),
        X=X,
        speedup=np.array([labels[p][0] for p in pairs], dtype=np.float64),
        n_cols=X[:, n_cols_at].copy(),
        unlabelled=len(keys) - len(kept),
        unfeatured=len(set(labels) - set(keys)),
    )


def load_baseline_scores(
    conn: psycopg.Connection, algorithm: str, data: Dataset
) -> tuple[np.ndarray | None, str]:
    """Scores of the latest stored run of a baseline, one per row of data.

    Returns (scores, note). scores is None, with the reason in note, when the baseline has not been
    run on this workload or does not cover every pair.
    """
    row = conn.execute(LATEST_BASELINE_SQL, (algorithm, data.workload_id)).fetchone()
    if row is None:
        return None, f"{algorithm} has not been run on {data.workload}"
    stored = {
        (q, c): float(s)
        for q, c, s in conn.execute(BASELINE_SCORES_SQL, row).fetchall()
    }
    scores = np.array(
        [
            stored.get((int(q), int(c)), np.nan)
            for q, c in zip(data.query_ids, data.candidate_ids, strict=True)
        ]
    )
    missing = int(np.isnan(scores).sum())
    if missing:
        return None, f"{algorithm} has no score for {missing} of {len(scores)} pairs"
    return scores, ""
