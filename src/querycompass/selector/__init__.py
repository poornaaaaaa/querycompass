"""Index-set selection under a storage budget.

Both selectors live in querycompass.evaluation.selection and are re-exported here:

  choose                    rank_fill, used for every SF 0.1 result and the frozen protocol: walk a
                            method's ranking best first and take each candidate with a positive
                            score that still fits. Overlapping indexes can both be picked.
  choose_with_interactions  interaction_greedy (added later, a secondary analysis): only the best
                            chosen index counts per (query, table), and the greedy takes the
                            candidate that adds the most saving to the set so far.

Pick one with --selector on scripts/evaluate.py and scripts/verify.py. The verifier also measures
the whole chosen set together on a clone, which catches interactions neither model sees.
"""

from querycompass.evaluation.selection import (
    INTERACTION,
    RANK_FILL,
    SELECTORS,
    choose,
    choose_with_interactions,
)

__all__ = [
    "INTERACTION",
    "RANK_FILL",
    "SELECTORS",
    "choose",
    "choose_with_interactions",
]
