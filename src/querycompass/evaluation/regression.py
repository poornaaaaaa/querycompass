"""Regression rate of a recommended set from measured single-index experiments.

An index "made a query slower" when some labelled pair (query, this index) has measured
speedup below 1 / threshold, that is, the query took more than `threshold` times as long with the
index (threshold 1.10 is the protocol's). `any` is the literal reading, any slowdown at all, which
timing noise (about 5% on tiny queries) can trigger on its own, so both are reported.
The measured set-level slowdown of queries is in endtoend.summarise.
"""

from __future__ import annotations

import numpy as np

SLOWER = 1.10


def index_regressions(
    candidate_ids: np.ndarray,
    speedup: np.ndarray,
    chosen: list[int],
    threshold: float = SLOWER,
) -> dict:
    worst = {}
    for candidate in chosen:
        values = speedup[candidate_ids == candidate]
        worst[candidate] = float(values.min()) if len(values) else float("nan")
    n = len(chosen)
    over = [c for c, w in worst.items() if w < 1.0 / threshold]
    any_ = [c for c, w in worst.items() if w < 1.0]
    return {
        "regressing_indexes_10pct": len(over),
        "regressing_indexes_any": len(any_),
        "regressing_index_share_10pct": len(over) / n if n else float("nan"),
        "regressing_index_share_any": len(any_) / n if n else float("nan"),
        "worst_single_index_speedup": min(worst.values()) if worst else float("nan"),
    }
