"""Confidence that a recommended index will not make queries slower.

For one (query, index) pair the model gives a predicted log-speedup (the ensemble mean) and an
ensemble spread. The spread alone is far too small to be an honest error bar (it measures how much
the 5 models disagree, not how wrong they are), so it is combined with the model's typical error:
the cross-validated RMSE of log-speedup on the TRAINING workload (model.train.cv_rmse), assuming a
normal error. Then

    P(pair is not slower than tolerance) = Phi( (mean + log(1 + tolerance)) / sqrt(spread^2 + rmse^2) )

and the confidence of an index is the plan-cost-weighted mean of that over the queries the index
applies to: the expected share of the index's workload that stays within tolerance. It is between 0
and 1, high when the model expects clear gains with little disagreement, and lower when many of the
index's queries are predicted to be unaffected or are uncertain. The normality assumption is a
modelling choice, not a measured fact; see docs/verifier.md.
"""

from __future__ import annotations

import math


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def pair_confidence(
    mean_log: float, spread: float, residual_sd: float, tolerance: float
) -> float:
    sd = math.hypot(spread, residual_sd)
    margin = mean_log + math.log1p(tolerance)
    if sd == 0:
        return 1.0 if margin > 0 else 0.0
    return normal_cdf(margin / sd)


def index_confidence(
    predicted: dict[int, tuple[float, float]],
    weights: dict[int, float],
    residual_sd: float,
    tolerance: float,
) -> float:
    """Cost-weighted mean pair confidence over the index's queries. NaN if it has none."""
    if not predicted:
        return math.nan
    total = sum(weights[q] for q in predicted)
    use = (lambda q: weights[q]) if total > 0 else (lambda q: 1.0)
    norm = sum(use(q) for q in predicted)
    return (
        sum(
            use(q) * pair_confidence(m, s, residual_sd, tolerance)
            for q, (m, s) in predicted.items()
        )
        / norm
    )


def predicted_speedup(
    predicted: dict[int, tuple[float, float]], weights: dict[int, float]
) -> float:
    """Cost-weighted geometric mean of the predicted speedups over the index's queries."""
    total = sum(weights[q] for q in predicted)
    use = (lambda q: weights[q]) if total > 0 else (lambda q: 1.0)
    norm = sum(use(q) for q in predicted)
    return math.exp(sum(use(q) * m for q, (m, _) in predicted.items()) / norm)
