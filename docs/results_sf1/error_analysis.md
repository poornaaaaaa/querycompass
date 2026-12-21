# Error analysis, final run (TPC-H at scale factor 1)

Sources: the result files in this folder (`results.csv`, `paired_differences.csv`, `error_by_template.csv`, `pair_scores.csv`, `verifier_*.csv`) and the no-index timings in `data/evaluation_sf1/endtoend_raw.json`, all from the database `querycompass_sf1`.

Setup: TPC-H templates on TPC-H at SF 1, and the synthetic schema at row multiplier 1.0 (the same multiplier as in development). 300 queries each, seed 42. Labels are the median of 5 runs. The end-to-end and verifier timings are the median of 11 runs. 10 of the 1,475 TPC-H label measurements hit the 60 s timeout; none did on synthetic. "A → B" means trained on A, tested on B. Spearman is per query over its candidates, averaged over queries. The development analysis (SF 0.1) is in [`../results/error_analysis.md`](../results/error_analysis.md).

## 1. Summary

**Read section 6b first:** at SF 1 the end-to-end timings for the TPC-H test workload turned out to be unstable (each query's no-index time varies by about 2x between measurements). The TPC-H end-to-end numbers below are reported as measured, but they are not reliable for comparing methods. The ranking results and the synthetic test workload are not affected in the same way.

- **At SF 1 the learned model ranks worse than what-if in both directions.**
  - TPC-H → synthetic: Spearman 0.734 vs 0.785. Difference −0.051, 95% interval −0.086 to −0.015.
  - Synthetic → TPC-H: Spearman 0.566 vs 0.616. Difference −0.050, interval −0.104 to +0.003, so this one is not clearly different from zero.
  - Precision@3 is lower in both directions, and both intervals exclude zero.
  - At SF 0.1 the model had been slightly better in the first direction; that small win did not hold at SF 1.
- **The what-if features carry most of the model's skill.** Without them the model is worse in both directions: Spearman −0.123 and −0.084, both intervals exclude zero.
- **One error pattern explains the largest template differences in both directions** (section 2): composite indexes whose leading column has no predicate in the query. They help a lot when the index covers every column the query reads, and not at all otherwise. Neither method can tell the two cases apart.
- **End to end:**
  - Testing on synthetic, the learned and what-if methods chose the same 3 indexes at 10% (both 1.25x). At 25% the learned set was faster than what-if (1.54x vs 1.27x), and the model without what-if features faster still (1.62x).
  - Testing on TPC-H, what-if was faster (1.81x vs 1.39x at 10%), and the unverified learned sets made many queries slower (section 5).
- **After the fact (21 Dec 2026): the coverage feature and a what-if correction model** (protocol dated notes; `model_variants.csv`). The variant ranks at 0.797 against what-if's 0.785 (TPC-H → synthetic, interval includes zero) and exactly like what-if on TPC-H, where cross-validation chose to keep what-if unchanged. Precision@3 is 0.004 below what-if in the first direction. It is a secondary result; the numbers above stay the frozen model's.
- **The verifier removed every measured query regression** from the shown sets. In two of the four cases it still showed an index that slowed some query by more than 10% when built alone.

## 2. The error that explains most template differences

Templates where the two methods' Spearman differs by 0.3 or more (`error_by_template.csv`):

| Direction | Template | What-if | LightGBM | Difference |
|---|---|---:|---:|---:|
| synthetic → TPC-H | `orders_date_range` | −0.034 | 0.980 | **+1.015** |
| TPC-H → synthetic | `events_date_window` | 0.083 | 0.417 | **+0.333** |
| synthetic → TPC-H | `q12_like` | 0.846 | 0.531 | −0.314 |
| synthetic → TPC-H | `lineitem_shipdate_range` | 0.616 | 0.190 | −0.426 |
| TPC-H → synthetic | `events_amount_range` | 0.983 | 0.533 | −0.450 |
| synthetic → TPC-H | `q14_like` | 0.871 | 0.140 | −0.731 |

Four of these templates have the same shape: a range on a date column, plus a column that is grouped or joined but has no predicate. Median over each template's queries (`pair_scores.csv`; "what-if" is the planner cost saved):

| Template | Query reads | Composite led by a column with no predicate | Measured | LightGBM | What-if | Date column alone: measured |
|---|---|---|---:|---:|---:|---:|
| `events_date_window` | status, created_at | `events(status, created_at)` | **9.97** | 1.65 | 0 | 4.09 |
| `orders_date_range` | o_orderpriority, o_orderdate | `orders(o_orderpriority, o_orderdate)` | **2.25** | 5.33 | 0 | 1.22 |
| `lineitem_shipdate_range` | also l_extendedprice | `lineitem(l_linestatus, l_shipdate)` | 1.18 | 5.93 | 0 | **3.51** |
| `lineitem_shipdate_range` | also l_extendedprice | `lineitem(l_returnflag, l_shipdate)` | 0.84 | 5.93 | 0 | **3.51** |
| `q14_like` | also l_extendedprice, l_discount, part | `lineitem(l_partkey, l_shipdate)` | 0.98 | 4.10 | 0 | **3.31** |

- **What-if** gives every one of these composites zero benefit: the planner does not use them in its hypothetical plan. That is right for the two lineitem templates and wrong for `events_date_window` and `orders_date_range`, where the composite is the best index measured. This is the main reason what-if ranks those two templates so badly.
- **The model** predicts a large speedup for all of these composites (1.65x to 5.93x). That happens to be right in `orders_date_range`, where the model ranks almost perfectly (0.980), and wrong in the two lineitem templates, where it ranks the composites above the date index that works.
- **The observed split.** The composite helps when the query reads no column outside the index (`events_date_window`, `orders_date_range`) and does not help when it does (the two lineitem templates need `l_extendedprice`). A likely explanation is an index-only scan: reading a narrow index from end to end is cheaper than reading the wide table. **This is a hypothesis.** It fits all five rows, but the plans of the built indexes were not inspected for it.
- **What it suggests.** No feature in `docs/features.md` says whether a candidate covers every column the query reads. `node_index_only_scan` describes the existing plan, not the candidate. Such a feature is the obvious next change; it was not tried.

`events_amount_range` is a different error: the size of the speedup. The model predicts 1,426x for `events(amount)` (measured 116x) and 281x for `events(device, amount)` (measured 350x), so it ranks them the wrong way round. At these sizes the queries take well under a millisecond with the index, which makes both prediction and measurement unsteady.

Template counts:
- **Trained on TPC-H, tested on synthetic:** the model ranks better than what-if on 2 of the 10 templates and worse on 8.
- **Trained on synthetic, tested on TPC-H:** better on 3 of the 12 templates, equal on 2, worse on 7.

## 3. Ranking metrics, all methods

| Train → test | Method | Spearman | P@3 | P@5 |
|---|---|---:|---:|---:|
| TPC-H → synthetic | LightGBM ensemble | 0.734 | 0.867 | 0.847 |
| TPC-H → synthetic | LightGBM, no what-if features | 0.611 | 0.782 | 0.791 |
| TPC-H → synthetic | what-if (HypoPG) | 0.785 | 0.872 | 0.855 |
| TPC-H → synthetic | column frequency | −0.072 | 0.813 | 0.832 |
| TPC-H → synthetic | chance | | 0.789 | |
| synthetic → TPC-H | LightGBM ensemble | 0.566 | 0.581 | 0.535 |
| synthetic → TPC-H | LightGBM, no what-if features | 0.482 | 0.555 | 0.526 |
| synthetic → TPC-H | what-if (HypoPG) | 0.616 | 0.606 | 0.539 |
| synthetic → TPC-H | column frequency | −0.123 | 0.506 | 0.520 |
| synthetic → TPC-H | chance | | 0.512 | |

Testing on TPC-H is harder at SF 1 than at SF 0.1: what-if drops from 0.840 to 0.616, and chance precision@3 from 0.643 to 0.512. At SF 1 fewer candidates per query measure above 1.10, so there are fewer good candidates to find.

## 4. Size of the predicted speedups (verifier measurements)

`verifier_pred_vs_measured.csv` (error = |ln predicted − ln measured|; 0.69 is a factor of 2):

| Train → test | Budget | Queries | Share overestimated | Median error |
|---|---|---:|---:|---:|
| TPC-H → synthetic | 10% | 60 | 78.3% | 0.469 |
| TPC-H → synthetic | 25% | 120 | 84.2% | 0.634 |
| synthetic → TPC-H | 10% | 25 | 0% | 0.369 |
| synthetic → TPC-H | 25% | 100 | 25.0% | 2.304 |

The pattern from SF 0.1 is the same: mostly too high when testing on synthetic, mostly too low when testing on TPC-H. The large error at 25% on TPC-H comes from lookups that become extremely fast:
- `lineitem(l_suppkey, l_shipmode)`: predicted 549x, measured about 10,000x (median over its 25 queries; a factor of about 19 too low).
- `lineitem(l_partkey, l_shipdate)`: off in both directions over its 50 queries.

The ranking can still be right when the size is this far off, but the selector adds up predicted savings, so a size error moves the budget between indexes.

## 5. The confidence gate and the verifier

### Gate sensitivity (`verifier_confidence_gate.csv`)

| Train → test | Threshold | Pass | Pass but regress | Share |
|---|---:|---:|---:|---:|
| TPC-H → synthetic | 0.50 | 39 of 39 | 9 | 23.1% |
| TPC-H → synthetic | 0.70 | 39 | 9 | 23.1% |
| TPC-H → synthetic | **0.80** | 33 | 4 | 12.1% |
| TPC-H → synthetic | 0.90 | 26 | 1 | 3.8% |
| TPC-H → synthetic | 0.95 | 24 | 0 | 0.0% |
| synthetic → TPC-H | 0.50 | 42 of 42 | 22 | 52.4% |
| synthetic → TPC-H | 0.70 | 22 | 7 | 31.8% |
| synthetic → TPC-H | **0.80** | 18 | 4 | 22.2% |
| synthetic → TPC-H | 0.90 | 13 | 3 | 23.1% |
| synthetic → TPC-H | 0.95 | 12 | 3 | 25.0% |

"Pass but regress" means the candidate makes some query more than 10% slower in the labels. As at SF 0.1, a stricter gate helps on synthetic but not on TPC-H: above 0.80 the regressing share stays at 22 to 25%. Confidence alone is not a safety guarantee there.

### Regressions with and without the verifier (`results.csv`)

| Train → test | Budget | Learned: regressing indexes | Learned: affected queries >10% slower | Verified: regressing indexes | Verified: affected queries >10% slower | Speedup learned / verified |
|---|---|---:|---:|---:|---:|---:|
| TPC-H → synthetic | 10% | 1 of 3 | 1 of 120 | 0 of 1 | 0 of 60 | 1.25 / 1.27 |
| TPC-H → synthetic | 25% | 2 of 6 | 0 of 210 | 1 of 5 | 0 of 120 | 1.54 / 1.27 |
| synthetic → TPC-H | 10% | 6 of 8 | 22 of 250 | 0 of 1 | 0 of 25 | 1.39 / 1.43 |
| synthetic → TPC-H | 25% | 4 of 7 | 52 of 275 | 1 of 3 | 0 of 100 | 1.32 / 1.26 |

- **Without the verifier**, testing on TPC-H, the learned sets made 22 and 52 of the affected queries more than 10% slower. That is far more than the no-index control's 8 queries out of 300 (section 6).
- **With the verifier**, no affected query is more than 10% slower in any of the four cases. At 10% the verified single index is even slightly faster than the full learned set.
- **Not every regressing index was removed.** In two cases the shown set still contains an index that regresses some query when built **alone**: `users(segment)` (worst single-index label 0.86x) and `lineitem(l_partkey, l_shipdate)` (worst 0.69x). On the clone they were measured **together with the rest of the set**, and no query was more than the 10% tolerance slower (worst ratios 0.997 and 1.087). Most likely the planner used another index of the set for the query that one index alone slows down. So the verifier's guarantee is about the set as shown. If a user built only part of that set, it would no longer hold.
- **The price is speedup at 25%:** 1.27 instead of 1.54 on synthetic, and 1.26 instead of 1.32 on TPC-H.
- **Other methods, for comparison:**
  - Column frequency at 10% on TPC-H made the workload slower overall: 0.68x, with 100 of 250 affected queries more than 10% slower.
  - What-if made no affected query more than 10% slower in either budget on TPC-H.

## 6. Noise

The no-index control timed the same 300 queries twice with nothing built:

| Test workload | Median change per query | 90th percentile | Queries more than 10% slower | Workload ratio |
|---|---:|---:|---:|---:|
| synthetic | 0.9% | 3.8% | 2 | 1.008 |
| TPC-H | 1.7% | 6.2% | 8 | 0.993 |

The verified sets' 7, 0, 7 and 2 queries more than 10% slower across the whole workload are all outside the affected queries, and are at the control's level.

## 6b. The TPC-H end-to-end timings at SF 1 are unstable

Found on 13 Dec 2026, when the secondary selector run (section 7) measured the same index set again. Every end-to-end set times all 300 queries once without and once with its indexes. A query's time **without** any index should therefore be about the same in every set, and the table checks exactly that:

| Run | Test workload | Median of (slowest / fastest no-index time) per query, across the sets | Workload no-index total, across the sets |
|---|---|---:|---:|
| SF 0.1 development | synthetic | 1.05 | 1,610 to 1,655 ms |
| SF 0.1 development | TPC-H | 1.10 | 4,830 to 5,175 ms |
| SF 1, this folder | synthetic | 1.09 | 3,173 to 3,354 ms |
| SF 1, this folder | **TPC-H** | **2.08** | **82,785 to 166,608 ms** |
| SF 1, interaction_greedy | synthetic | 1.05 | 3,096 to 3,165 ms |
| SF 1, interaction_greedy | **TPC-H** | **2.17** | **73,910 to 143,300 ms** |

(Source: the `without_ms` values in `data/evaluation*/endtoend_raw.json`.)

- **What it means.** At SF 1, a TPC-H query's no-index time typically differs by a factor of about 2 between measurements. The two halves of one set's comparison are close in time, which is why the no-index control still came out near 1.0. But identical sets do not reproduce: the what-if set at 10% on TPC-H measured **1.81x** here and **1.16x** in the secondary run, with exactly the same three indexes. Other identical sets did reproduce (what-if at 25% on TPC-H: 1.260 both times; the verified set at 10% on synthetic: 1.272 and 1.273).
- **Consequence.** The end-to-end numbers for the **TPC-H test workload** in section 5 and in the README are not reliable for comparing methods. That covers the workload speedups and the counts of affected queries more than 10% slower, with and without the verifier. The synthetic test workload is not affected. The ranking metrics (sections 2 to 4) come from the labels, which time each pair without and with the index back to back, five times. They are less exposed, but they were not checked for this.
- **Likely cause (a hypothesis).** The TPC-H tables take 1.47 GB, and PostgreSQL's own cache is 128 MB, so a "warm" run depends on the operating system's file cache inside the Docker VM. The VM has 8 GB, but when checked on 13 Dec only 412 MB was cached. Docker Desktop seems to hand idle memory back to macOS, which empties that cache, so some runs read from disk and others don't. The 21 MB synthetic schema always fits, and it is stable.
- **Not the cause on its own: Mac sleep.** The Mac slept briefly many times during the runs: 37 naps and about 1 minute in total during the main SF 1 evaluation, about 6 minutes during the 33-hour secondary evaluation. Four of the statement timeouts came right after a sleep began. That explains some failed queries, but not a factor of 2 across hundreds of queries.
- **What would fix it** (prepared on 14 Dec 2026 with `--prewarm` and a 3 GB `shared_buffers`, not yet run; see the protocol's dated notes):
  - keep the data in PostgreSQL's own cache (for example `shared_buffers` of 2 GB, plus `pg_prewarm` before every timed block), or check the buffer counts and repeat any block that read from disk;
  - prevent sleep during runs (`caffeinate -i` in front of each command);
  - then repeat the TPC-H-test evaluation and verifier runs.

## 7. Caveats

- **Selector.** These are rank-fill results (the frozen protocol). Note that what-if at 25% on TPC-H is slower than at 10% (1.26x vs 1.81x): with more budget, rank fill takes large composite indexes first and leaves out ones that helped. The interaction-aware selector was measured as a secondary analysis on 12 Dec: see `interaction_greedy/README.md` in this folder.
- **Unstable TPC-H timings at SF 1.** See section 6b. The end-to-end and verifier numbers for the TPC-H test workload cannot be used to compare methods.
- **Interference.** Two full `pytest` runs, about 50 s each, overlapped the timed verifier run on the same database server. The verifier timings from those minutes may be noisier than the control suggests. The run was not repeated.
- **Synthetic scale.** The synthetic workload uses the same row multiplier (1.0) at SF 1 as in development; only TPC-H changed scale.
- **Timeouts.** 10 TPC-H label pairs timed out at 60 s. They are not in the labels.
- **Hypotheses are marked.** The covering-index explanation in section 2 fits every row shown, but it was not checked against the plans.
