"""The evaluation metrics of docs/evaluation_protocol.md section 6, for any method that scores pairs.

A method is just one number per (query, candidate) row: the model's predicted log-speedup, the
what-if cost reduction or the heuristic's column count. Higher means "build this first".

- Spearman: rank correlation between the scores and the measured speedup of one query's candidates
  (ties get the average rank), then the mean over queries. A query whose scores are all equal, or
  whose measured speedups are all equal, has no defined correlation and is left out (and counted).
- Precision@k: for each query, the share of its k best-ranked candidates whose measured speedup is
  above the threshold, then the mean over queries. Ties in the score are broken the same way the
  baselines break them: fewer index columns first, then the lower candidate_id.
- Chance level: a random ranking has an expected precision@k equal to the share of the query's
  candidates that are good, so that share is reported next to every precision.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

KS = (3, 5)
# A speedup counts as "good" above this. The protocol names no precision threshold; 1.10 mirrors its
# regression threshold (slower by more than 10%), so "good" means clearly outside timing noise.
GOOD_SPEEDUP = 1.10


def query_groups(query_ids: np.ndarray) -> list[np.ndarray]:
    """Row positions of each query, in increasing query_id order."""
    order = np.argsort(query_ids, kind="stable")
    sorted_ids = query_ids[order]
    cuts = np.flatnonzero(np.diff(sorted_ids)) + 1
    return np.split(order, cuts)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation with average ranks for ties; NaN when either side is constant."""
    if len(a) < 2:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def per_query_spearman(
    query_ids: np.ndarray, score: np.ndarray, speedup: np.ndarray
) -> tuple[float, int, int]:
    """(mean Spearman, queries used, queries left out)."""
    values = [spearman(score[g], speedup[g]) for g in query_groups(query_ids)]
    used = [v for v in values if not np.isnan(v)]
    mean = float(np.mean(used)) if used else float("nan")
    return mean, len(used), len(values) - len(used)


def best_first(
    score: np.ndarray, n_cols: np.ndarray, candidate_ids: np.ndarray
) -> np.ndarray:
    """Positions ordered best first: score high to low, then fewer columns, then lower id."""
    return np.lexsort((candidate_ids, n_cols, -score))


def precision_at_k(
    query_ids: np.ndarray,
    score: np.ndarray,
    n_cols: np.ndarray,
    candidate_ids: np.ndarray,
    speedup: np.ndarray,
    k: int,
    threshold: float = GOOD_SPEEDUP,
) -> tuple[float, float]:
    """(mean precision@k, mean chance level) over all queries.

    A query with fewer than k candidates is judged on the candidates it has.
    """
    hits, chance = [], []
    for g in query_groups(query_ids):
        order = g[best_first(score[g], n_cols[g], candidate_ids[g])]
        good = speedup[order] > threshold
        hits.append(good[:k].mean())
        chance.append(good.mean())
    return float(np.mean(hits)), float(np.mean(chance))


def evaluate(
    query_ids: np.ndarray,
    candidate_ids: np.ndarray,
    n_cols: np.ndarray,
    speedup: np.ndarray,
    score: np.ndarray,
    ks: tuple[int, ...] = KS,
    threshold: float = GOOD_SPEEDUP,
) -> dict:
    """All metrics of one method on one workload, as plain numbers for JSON."""
    mean_rho, used, left_out = per_query_spearman(query_ids, score, speedup)
    out: dict = {
        "spearman": mean_rho,
        "spearman_queries_used": used,
        "spearman_queries_left_out": left_out,
    }
    for k in ks:
        precision, chance = precision_at_k(
            query_ids, score, n_cols, candidate_ids, speedup, k, threshold
        )
        out[f"precision_at_{k}"] = precision
        out[f"chance_precision_at_{k}"] = chance
    return out


def uncertainty_summary(
    spread: np.ndarray, predicted: np.ndarray, log_speedup: np.ndarray
) -> dict:
    """Is the ensemble spread worth anything? Mean spread, and how it relates to the real error."""
    error = np.abs(predicted - log_speedup)
    return {
        "mean_spread": float(np.mean(spread)),
        "median_spread": float(np.median(spread)),
        "mean_abs_error": float(np.mean(error)),
        "rmse": float(np.sqrt(np.mean((predicted - log_speedup) ** 2))),
        "spearman_spread_vs_abs_error": spearman(spread, error),
    }
