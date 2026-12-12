# Error analysis: where the learned model loses, and what the verifier changes

**Development runs (TPC-H at SF 0.1).** The headline analysis of the final run (TPC-H at SF 1) is in [`../results_sf1/error_analysis.md`](../results_sf1/error_analysis.md). At SF 1 the learned model ranks worse than what-if in both directions, and the composite-index failure described in section 2 below shows up again, with its cause narrowed down.

Sources: `results.csv`, `paired_differences.csv`, `error_by_template.csv`, `error_examples.csv`, `pair_scores.csv`, `verifier_pred_vs_measured.csv` and `verifier_confidence_gate.csv` in this folder, plus the no-index timings in `data/evaluation/endtoend_raw.json`. Everything here is from the SF 0.1 development runs (TPC-H at scale factor 0.1, synthetic workload at row multiplier 1.0, 300 queries each, seed 42, 5 repeats). "A → B" means trained on A, tested on B. Spearman is per query over its candidates, averaged over queries.

## 1. Summary

- **The learned model does not beat what-if overall.** Trained on TPC-H and tested on synthetic, it ranks slightly better (Spearman +0.031, 95% interval +0.004 to +0.058) but has a slightly lower precision@3 (−0.007, interval −0.012 to −0.002). Trained on synthetic and tested on TPC-H, it ranks clearly worse (Spearman −0.107, interval −0.137 to −0.077), and its top pick per query is slower (speedup of the top pick −0.70, interval −1.61 to −0.01). End to end on TPC-H, what-if's index set is faster at both budgets (1.96 vs 1.60 at 10%, 2.40 vs 2.05 at 25%).
- **The losses are concentrated in a few templates** (section 2). The clearest one has a single cause: composites led by a low-cardinality grouping column.
- **The model's speedup sizes are poorly calibrated.** It overestimates every measured query when tested on synthetic and underestimates every one at the 10% budget on TPC-H (section 4).
- **The verifier removes the regressions** among the chosen indexes (section 5), at the cost of smaller sets and less speedup.

## 2. Where the model loses to what-if, by template

Templates where the two Spearman values differ by 0.1 or more (`error_by_template.csv`):

| Direction | Template | Queries | What-if | LightGBM | Difference |
|---|---|---:|---:|---:|---:|
| synthetic → TPC-H | `lineitem_shipdate_range` | 25 | 0.612 | 0.014 | −0.599 |
| synthetic → TPC-H | `orders_date_range` | 25 | 0.797 | 0.540 | −0.257 |
| synthetic → TPC-H | `q3_like` | 25 | 0.405 | 0.256 | −0.149 |
| synthetic → TPC-H | `customer_orders_join` | 25 | 0.755 | 0.623 | −0.132 |
| synthetic → TPC-H | `q6_like` | 25 | 0.960 | 0.840 | −0.120 |
| TPC-H → synthetic | `events_amount_range` | 30 | 0.983 | 0.883 | −0.100 |
| TPC-H → synthetic | `events_date_window` | 30 | 0.117 | 0.533 | **+0.417** |

Trained on synthetic, the model is worse than what-if on 9 of the 12 TPC-H templates, equal on 1 and better on 2 (`q12_like` +0.085, `customer_segment_nation` +0.011). Trained on TPC-H, it is better on 6 of the 10 synthetic templates and worse on 4.

### The clearest failure: `lineitem_shipdate_range`

The query is `SELECT l_returnflag, l_linestatus, count(*), sum(l_extendedprice) FROM lineitem WHERE l_shipdate >= D AND l_shipdate < D + INTERVAL 'n days' GROUP BY l_returnflag, l_linestatus ...`. It has seven candidates. Median over its 25 queries (`pair_scores.csv`):

| Candidate | Measured speedup | LightGBM predicted | Without what-if features | What-if benefit |
|---|---:|---:|---:|---:|
| `lineitem(l_shipdate)` | 8.27 | 5.46 | 9.21 | 8835 |
| `lineitem(l_linestatus, l_shipdate)` | 0.96 | 6.91 | 11.51 | 0 |
| `lineitem(l_returnflag, l_shipdate)` | 0.98 | 6.91 | 11.51 | 0 |
| `lineitem(l_returnflag, l_linestatus, l_shipdate)` | 0.97 | 5.05 | 10.45 | 0 |
| `lineitem(l_returnflag, l_linestatus)` | 0.98 | 1.43 | 1.10 | 0 |
| `lineitem(l_returnflag)` | 0.99 | 1.05 | 1.02 | 0 |
| `lineitem(l_linestatus)` | 0.99 | 1.05 | 1.02 | 0 |

Only `l_shipdate` alone helps. A B-tree led by `l_returnflag` or `l_linestatus` (2 or 3 distinct values) cannot serve the date range, so the planner does not use it. What-if sees this and gives those composites zero benefit. The model ranks two of them **above** the one index that works (ranks 1 and 2, against rank 3 for `l_shipdate` in each of the five examples in `error_examples.csv`). It predicts about 6.9x for indexes that measure about 0.96x. The model without what-if features is even more wrong (11.5x).

The likely reason: in the synthetic training workload, a composite that contains the filtered column usually helps, and the model learned "contains the range column" more than "leads with a column that can be searched". That is a feature gap: the features describe the leading column's selectivity, but not whether a range column is reachable after an equality-free prefix. A feature such as "the first column with a usable predicate is at position k" would target it. This is a hypothesis; it was not tested.

The consequence is visible in the top pick: for this template the model's first choice gives a mean speedup of 5.19, what-if's 8.95 (the best possible is 8.95).

### Where the model wins: `events_date_window`

Trained on TPC-H and tested on synthetic, this template is where what-if ranks worst (0.117) and the model best (0.533). The synthetic workload was built with skewed and correlated columns so that planner estimates go wrong. This is the one template where that shows up as a large learned win.

### Queries where nothing helps

`join_events_products` has Spearman 0.176 for what-if and 0.149 for the model, and precision@3 of 0.178 and 0.122. In the examples (queries 387 and 467) every candidate measures between 0.905 and 1.132. The per-query differences are mostly timing noise (section 6). Spearman over candidates that all measure about 1.0 says little about either method, and these queries pull both averages down.

## 3. Ranking metrics, all methods

| Train → test | Method | Spearman | P@3 | P@5 |
|---|---|---:|---:|---:|
| TPC-H → synthetic | LightGBM ensemble | 0.784 | 0.860 | 0.842 |
| TPC-H → synthetic | LightGBM, no what-if features | 0.709 | 0.838 | 0.834 |
| TPC-H → synthetic | what-if (HypoPG) | 0.753 | 0.867 | 0.845 |
| TPC-H → synthetic | column frequency | −0.077 | 0.800 | 0.820 |
| TPC-H → synthetic | chance | | 0.776 | 0.776 |
| synthetic → TPC-H | LightGBM ensemble | 0.732 | 0.733 | 0.683 |
| synthetic → TPC-H | LightGBM, no what-if features | 0.549 | 0.688 | 0.663 |
| synthetic → TPC-H | what-if (HypoPG) | 0.840 | 0.733 | 0.680 |
| synthetic → TPC-H | column frequency | 0.126 | 0.674 | 0.657 |
| synthetic → TPC-H | chance | | 0.643 | 0.643 |

Removing the what-if features costs the model 0.074 Spearman in one direction and 0.184 in the other (`paired_differences.csv`; both intervals exclude zero). The model leans on the what-if estimate, which is why it rarely does much better than what-if itself.

## 4. Size of the predicted speedups (verifier measurements)

On the clone, the verifier timed each affected query with the proposed set and compared the predicted with the measured speedup (`verifier_pred_vs_measured.csv`; error = |ln predicted − ln measured|, 0.69 is a factor of 2):

| Train → test | Budget | Queries | Share overestimated | Median error |
|---|---|---:|---:|---:|
| TPC-H → synthetic | 10% | 60 | 100% | 0.663 |
| TPC-H → synthetic | 25% | 60 | 100% | 0.691 |
| synthetic → TPC-H | 10% | 25 | 0% | 0.495 |
| synthetic → TPC-H | 25% | 75 | 38.7% | 0.214 |

Tested on synthetic, every prediction was too high, typically by a factor of about 2. The six largest misses all involve the same index (candidate 52), for example query 561, predicted 452x and measured 118x (4.96 ms → 0.042 ms). At sub-millisecond times a few microseconds change the measured ratio a lot, so very large speedups are hard to predict and hard to measure. Tested on TPC-H at 10%, every prediction was too low. The model's ranking can be right while its scale is wrong. Ranking only needs the order, but the selector's workload score multiplies by the predicted speedup, so a scale error moves budget between indexes.

## 5. The confidence gate and the verifier

### Gate sensitivity (`verifier_confidence_gate.csv`)

Among candidates the model expects to help, how many pass the gate at each threshold, and how many of those regress by more than 10% for some query in the labels:

| Train → test | Threshold | Pass | Pass but regress | Share |
|---|---:|---:|---:|---:|
| TPC-H → synthetic | 0.50 | 39 of 39 | 6 | 15.4% |
| TPC-H → synthetic | 0.70 | 33 | 4 | 12.1% |
| TPC-H → synthetic | **0.80** | 28 | 1 | 3.6% |
| TPC-H → synthetic | 0.90 | 24 | 0 | 0.0% |
| TPC-H → synthetic | 0.95 | 23 | 0 | 0.0% |
| synthetic → TPC-H | 0.50 | 42 of 42 | 14 | 33.3% |
| synthetic → TPC-H | 0.70 | 30 | 9 | 30.0% |
| synthetic → TPC-H | **0.80** | 23 | 4 | 17.4% |
| synthetic → TPC-H | 0.90 | 16 | 3 | 18.8% |
| synthetic → TPC-H | 0.95 | 14 | 3 | 21.4% |

The threshold 0.80 was fixed before the run. It was not chosen from this table, which is computed afterwards. On synthetic a stricter gate removes the regressing candidates. On TPC-H it does not: above 0.80 the regressing share stays at 17 to 21%, so high confidence does not mean safe there. That is why the clone measurement, not the confidence alone, is the last gate.

### Regression rate with and without the verifier (`results.csv`)

| Train → test | Budget | Without verifier: regressing indexes | Affected queries slower >10% | With verifier: regressing indexes | Affected queries slower >10% |
|---|---|---:|---:|---:|---:|
| TPC-H → synthetic | 10% | 1 of 3 | 1 of 120 | 0 of 1 | 0 of 60 |
| TPC-H → synthetic | 25% | 3 of 8 | 1 of 240 | 0 of 2 | 0 of 60 |
| synthetic → TPC-H | 10% | 4 of 8 | 2 of 250 | 0 of 1 | 0 of 25 |
| synthetic → TPC-H | 25% | 2 of 7 | 6 of 300 | 0 of 2 | 0 of 75 |

"Regressing index" means the index made some query more than 10% slower in the labels. With the verifier, no chosen index regresses and no affected query is more than 10% slower. Counted over the **whole** workload, the verified sets still show 4, 13, 4 and 12 queries more than 10% slower. None of those queries is affected by the chosen indexes, and the no-index control shows 1 (synthetic) and 11 (TPC-H) such queries with no index at all, so they are timing noise. The price: the verified sets have 1 or 2 indexes instead of 3 to 8. Their workload speedup is 1.21 / 1.22 instead of 1.23 / 1.43 on synthetic, and 1.00 / 1.17 instead of 1.60 / 2.05 on TPC-H.

## 6. Noise

From the no-index control (the same 300 queries timed twice, nothing built): the median per-query difference is 1.4% on synthetic and 2.6% on TPC-H, the 90th percentile 4.7% and 8.6%. 1 synthetic and 11 TPC-H queries crossed the 10% threshold with no change at all. The workload totals were 0.998 and 0.997. Any per-query "regression" or "speedup" within about ±10% on TPC-H is therefore not reliable on its own.

## 7. Caveats

- **Selector.** Every method uses the same plain rule (walk the ranking, take what fits the budget; `src/querycompass/evaluation/selection.py`). It does not model index interactions, so two overlapping indexes can both be taken. An interaction-aware greedy was added afterwards (`--selector interaction_greedy`, a secondary analysis). A dry run on these workloads picks different sets (for example 2 instead of 3 what-if indexes at 10% on synthetic), and it was measured at SF 1 only (`docs/results_sf1/interaction_greedy/`).
- **Fixed in advance.** The confidence threshold (0.80), the tolerance (10%), the regression threshold (10%) and the "good" threshold for precision (above 1.10) were not tuned on the test workloads.
- **Interference during timing.** For part of the timed evaluation run, a package installation (`uv add --dev playwright`) ran on the same machine. Timings from that window may be noisier than the control suggests. The run was not repeated.
- **Scale.** All of this is SF 0.1 on one laptop. The final SF 1 run may change any number here; this page must be regenerated from its files after that run.
- **Hypotheses are marked as such.** The explanation of the `lineitem_shipdate_range` failure is supported by the measured and predicted values above, but the proposed feature was not tried.
