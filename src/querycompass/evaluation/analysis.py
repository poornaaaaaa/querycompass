"""Where does one method lose to another? Per-query and per-template comparison with examples.

All numbers come from the held-out workload's pairs: the measured speedups (labels) and each
method's scores. Nothing is estimated here except the bootstrap interval, which resamples queries
(seed fixed) to say how much of a difference could be chance.
"""

from __future__ import annotations

import numpy as np

from querycompass.model import metrics

BOOTSTRAP_SAMPLES = 2000


def per_query_table(
    query_ids: np.ndarray,
    candidate_ids: np.ndarray,
    n_cols: np.ndarray,
    speedup: np.ndarray,
    templates: np.ndarray,
    scores: dict[str, np.ndarray],
    threshold: float = metrics.GOOD_SPEEDUP,
    k: int = 3,
) -> list[dict]:
    """One row per query: its Spearman, precision@k and the measured speedup of each method's top
    pick, next to the best measured speedup that was available."""
    rows = []
    for g in metrics.query_groups(query_ids):
        row = {
            "query_id": int(query_ids[g][0]),
            "template": str(templates[g][0]),
            "n_candidates": len(g),
            "best_speedup": float(speedup[g].max()),
            "n_good": int((speedup[g] > threshold).sum()),
        }
        for name, score in scores.items():
            order = g[metrics.best_first(score[g], n_cols[g], candidate_ids[g])]
            row[f"spearman_{name}"] = metrics.spearman(score[g], speedup[g])
            row[f"precision_at_{k}_{name}"] = float(
                (speedup[order[:k]] > threshold).mean()
            )
            row[f"top1_speedup_{name}"] = float(speedup[order[0]])
            row[f"top1_candidate_{name}"] = int(candidate_ids[order[0]])
        rows.append(row)
    return rows


def paired_bootstrap(
    a: list[float], b: list[float], seed: int = 42, samples: int = BOOTSTRAP_SAMPLES
) -> dict:
    """Mean of a - b over the queries where both are defined, with a 95% bootstrap interval."""
    pairs = [
        (x, y) for x, y in zip(a, b, strict=True) if not (np.isnan(x) or np.isnan(y))
    ]
    if not pairs:
        return {
            "n": 0,
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    diff = np.array([x - y for x, y in pairs])
    rng = np.random.RandomState(seed)
    means = [diff[rng.randint(0, len(diff), len(diff))].mean() for _ in range(samples)]
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "n": len(diff),
        "mean_diff": float(diff.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def by_template(rows: list[dict], methods: list[str]) -> list[dict]:
    """Mean Spearman, precision and top-pick speedup per template, for each method."""
    out = []
    for template in sorted({r["template"] for r in rows}):
        part = [r for r in rows if r["template"] == template]
        row: dict = {
            "template": template,
            "queries": len(part),
            "mean_best_speedup": float(np.mean([r["best_speedup"] for r in part])),
        }
        for name in methods:
            rho = [
                r[f"spearman_{name}"]
                for r in part
                if not np.isnan(r[f"spearman_{name}"])
            ]
            row[f"spearman_{name}"] = float(np.mean(rho)) if rho else float("nan")
            row[f"precision_at_3_{name}"] = float(
                np.mean([r[f"precision_at_3_{name}"] for r in part])
            )
            row[f"top1_speedup_{name}"] = float(
                np.mean([r[f"top1_speedup_{name}"] for r in part])
            )
        out.append(row)
    return out


def worst_cases(
    rows: list[dict],
    loser: str,
    winner: str,
    n: int = 8,
) -> list[dict]:
    """Queries where `loser` ranks worse than `winner`, the largest Spearman gap first."""
    gaps = []
    for r in rows:
        a, b = r[f"spearman_{winner}"], r[f"spearman_{loser}"]
        if not (np.isnan(a) or np.isnan(b)) and a > b:
            gaps.append((a - b, r))
    gaps.sort(key=lambda t: (-t[0], t[1]["query_id"]))
    return [{**r, "spearman_gap": gap} for gap, r in gaps[:n]]
