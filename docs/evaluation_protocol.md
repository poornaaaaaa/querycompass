# QueryCompass evaluation protocol (frozen 9 Dec 2026)

Status: **frozen on 9 Dec 2026** (see the note at the bottom). All open choices below were settled by taking the recommended option, marked **DECIDED**; the rejected option is kept in brackets so the reasoning stays visible. From now on the page changes only through a dated note at the bottom. Nothing here contains results; numbers come only from saved runs.

## 1. Environment
- PostgreSQL 17 in Docker (`postgres:17` image plus HypoPG). Exact version: PostgreSQL 17.12 (Debian 17.12-1.pgdg13+1, aarch64), with HypoPG 1.4.5; the full environment is in `docs/environment.md`.
- Extensions: `pg_stat_statements`, `hypopg`. Same container image for every run.
- Data scale: TPC-H SF 0.1 for development, SF 1 for final runs. All headline numbers use SF 1 only.
- Fixed server settings for all runs (recorded in `docs/environment.md`): `shared_buffers`, `work_mem`, `random_page_cost`, `max_parallel_workers_per_gather`.
- **DECIDED: parallel query is off** (`max_parallel_workers_per_gather = 0`): less timing noise and simpler plans. [Rejected: leave the default, which is more realistic but noisier.] Reported as a limitation.

## 2. Workloads
- **W1: TPC-H.** The 22 queries turned into parametrised templates, a few hundred queries in total, generated from a seed.
- **W2: synthetic skewed and correlated workload**, built to hurt the optimizer's independence assumption (skewed value frequencies, correlated columns), also generated from a seed.
- **DECIDED: W2 has its own schema and tables**, so the two workloads share no tables. [Rejected: reuse the TPC-H tables with skew added.] A cross-workload test is only honest if the test workload is a different database, not the training data under another name. Cost: more generator work in Week 2.

## 3. Label definition
One experiment is one (query, candidate index) pair. The index is built for real, never simulated.
- **Primary target:** speedup = median latency without the index ÷ median latency with the index. Above 1 helps, below 1 hurts. The model may predict log(speedup).
- **Secondary target:** shared buffer hits plus reads (`shared_blks_hit + shared_blks_read` from `EXPLAIN (ANALYZE, BUFFERS)`) with and without the index. It is far less noisy than time.
- Both targets and the raw timings are stored per experiment.

## 4. Timing method
- Warm cache: run the query once and discard it, then take the timed runs.
- One query at a time on an otherwise idle machine; the same query text and parameters with and without the index.
- Run `ANALYZE` after each index build, and check that the plan with the index really uses it (store the plan JSON).
- Statement timeout: 60 seconds (as logged by the label run; see `docs/environment.md`). A timeout is stored as a failed experiment, not dropped silently.
- **DECIDED: 5 timed repeats** at SF 0.1, so more experiments fit before the Day-12 deadline. 11 repeats are used only to re-check the final candidates at SF 1 (about twice the label time, steadier median).
- Timing is taken from `EXPLAIN (ANALYZE)` execution time, with the buffer counts from the same run. **Checked on 14 Dec 2026** against plain client-side timing on 20 labelled queries (dated notes): the two agree on the order of queries, and differ by a median of 4%.

## 5. Baselines
1. **HypoPG what-if:** create the hypothetical index, read the planner's estimated total cost with and without it, and rank candidates by estimated cost reduction.
2. **Column-frequency heuristic:** rank candidates by how often their columns appear in WHERE, JOIN and ORDER BY clauses across the workload. No cost model.
3. **Learned model:** LightGBM predicting the primary target from plan and catalog-statistics features (see `docs/features.md`; how to read the plans they come from is in `docs/explain_notes.md`).
4. **Learned model + verifier:** the model's recommendation after clone verification and confidence gating (Week 4).

## 6. Metrics
- **Spearman rank correlation** between predicted and measured benefit, computed per query over its candidates, then averaged.
- **Precision@k:** of the k candidates ranked highest, the share that really have measured speedup above the threshold. **DECIDED: k = 3**, because the selector will pick few indexes per workload. k = 5 is reported in an appendix.
- **End-to-end workload latency** with the selected index set under a storage budget, compared with no extra indexes. **DECIDED: storage budget is 10% of the database size**, because it forces real trade-offs. 25% is run as a sensitivity check.
- **Regression rate:** the share of recommended indexes, and of affected queries, that get slower than the threshold. **DECIDED: regression threshold is slower by more than 10%**, since 5% is inside the timing noise of a laptop. Measured noise (the no-index control: the same queries timed twice with no index built): the median per-query difference is 1.4% on the synthetic workload and 2.6% on TPC-H, the 90th percentile 4.7% and 8.6%; 1 of 300 synthetic and 11 of 300 TPC-H queries crossed the 10% threshold with no index at all. The threshold stays at 10%; regression counts on TPC-H should be read against those 11.
- **Write overhead:** time of a fixed batch of INSERT, UPDATE and DELETE statements on the indexed tables with and without the recommended set, plus the extra index size in MB.

## 7. Cross-workload split
- Train on W1 and test on W2, and train on W2 and test on W1. **Both directions are reported;** neither is hidden.
- Headline results use only these two cross-workload splits. In-workload results (random split inside one workload) go in an appendix and are labelled as not the headline.
- No query, candidate or label from the test workload is used for training, feature scaling or hyper-parameter choice. Hyper-parameters are tuned by cross-validation inside the training workload only.

## 8. Seeds and reproducibility
- One master seed, **42**, for workload generation, candidate sampling, model training and any shuffling. Every experiment record stores the seed it used.
- LightGBM runs with fixed `seed`, `deterministic=True` and a fixed thread count.
- Uncertainty uses an ensemble of 5 LightGBM models with seeds 42 to 46 (`ENSEMBLE_SEEDS` in `src/querycompass/model/train.py`).
- Any number in a report must be re-creatable from a seed, a commit and the stored experiment rows.

## 9. Known limits (to repeat in the report)
Single node, B-tree indexes only, read-heavy analytical queries, advisory recommendations only, timing noise from a laptop with Docker, and results that say nothing about other hardware or data. QueryCompass is not claimed as new; Ding 2019, Shi 2022 and RIB 2026 already exist.

## Dated notes

- **9 Dec 2026, frozen.** Frozen after the SF 0.1 development runs (evaluation and first verifier run). The four values left open (exact version, statement timeout, noise level, ensemble seeds) were filled in from those runs and the code; no DECIDED option was changed. Still open: the check in section 4 that `EXPLAIN (ANALYZE)` timing agrees with client-side timing was not done, and is reported as a limitation. The final SF 1 run uses this protocol unchanged, with 11 repeats for the final re-check as section 4 says.
- **9 Dec 2026, secondary selector added.** An interaction-aware selector (`interaction_greedy` in `src/querycompass/evaluation/selection.py`: only the best chosen index counts per query and table, greedy by added saving) was added after the SF 0.1 results had been seen. Headline results keep the frozen rank-fill selector. `interaction_greedy` results are run with `--selector interaction_greedy`, written to their own folder (`docs/results/interaction_greedy/` by default), and reported as a secondary analysis that was not fixed in advance.
- **11 Dec 2026, final run done.** The SF 1 run is in `docs/results_sf1/`, from the database `querycompass_sf1`. Labels were measured from 9 to 10 Dec with 5 repeats (the TPC-H labels took about 18 hours). The end-to-end evaluation and the verifier used 11 repeats. Deviations and incidents, reported as they happened:
  - Only TPC-H changed scale. The synthetic workload kept row multiplier 1.0, which this protocol did not fix either way.
  - 10 of the 1,475 TPC-H label pairs hit the 60 s timeout and are not in the labels.
  - Two full `pytest` runs, about 50 s each, overlapped part of the timed verifier run on the same server.
  - The verifier first wrote its rollback scripts into the SF 0.1 folder, because both databases number their recommendations from 1. The scripts were rebuilt from the stored rows and each run's `verifier_verdicts.csv`, and each database now has its own folder. The rebuild reproduced every remaining file byte for byte.
  - No threshold, tolerance, seed or metric was changed after seeing the SF 1 results.
- **13 Dec 2026, TPC-H timings at SF 1 found unstable.** The secondary selector run measured the same what-if set on TPC-H at 1.16x, where the main run had 1.81x. A check of every end-to-end set found that each TPC-H query's no-index time varies by about 2x between sets, in both SF 1 runs. Synthetic at SF 1, and both workloads at SF 0.1, vary by only 5 to 10%. The "warm cache" condition of section 4 therefore did not hold for TPC-H at SF 1. The likely reason is that the 1.47 GB of data does not stay cached in the Docker VM (128 MB `shared_buffers`; 412 MB of file cache when checked).
  - The Mac also slept briefly many times during the runs, which explains some statement timeouts.
  - The TPC-H end-to-end results are kept as measured but marked not reliable. A fix (larger `shared_buffers` with `pg_prewarm`, and `caffeinate`) would change a protocol setting and needs a decision before any re-run.
  - The secondary selector run also had 15 failed queries on TPC-H (statement timeouts, some right after a sleep) and one set disturbed during the verifier: an empty set with 156 of 300 queries more than 10% slower.
- **14 Dec 2026, cache fix prepared (not yet run).** Decided: the TPC-H-test end-to-end and verifier measurements at SF 1 are repeated with the data held in PostgreSQL's own cache. What changes, for the re-run only:
  - `shared_buffers` is set to 3 GB with `QC_SHARED_BUFFERS=3GB` (docker-compose.yml; the default stays 128 MB). 2 GB was considered and is too small: the TPC-H schema is 1,469 MB, and with the 25% budget's indexes about 1.84 GB, more than the 80% of `shared_buffers` that `src/querycompass/labels/prewarm.py` allows.
  - `scripts/evaluate.py` and `scripts/verify.py` take `--prewarm`. Before every timed pass (no-index and with-index, on the dev database and on the clone) the workload's schema is read into `shared_buffers` with `pg_prewarm`. Both scripts stop before timing anything if a schema with its largest budget does not fit.
  - The raw timing file now also keeps the shared blocks each query's median run read from disk (`without_read_blocks`, `with_read_blocks`), so the run itself shows whether the data stayed cached.
  - Every long command runs under `caffeinate -i`, so the Mac does not sleep.
  - The re-run is written to its own folders (`docs/results_sf1_prewarm/`, `data/evaluation_sf1_prewarm/`), so the 11 Dec results stay as they were. The labels are not re-measured. Repeats (11), timeout (60 s), seed (42), thresholds and selectors are unchanged.
- **14 Dec 2026, EXPLAIN timing checked against client timing (section 4, issue #4).** `scripts/timing_check.py` timed a seeded sample (seed 42) of 10 labelled queries per workload in `querycompass_sf1`, with no index built, in the label run's session settings. Each query had 5 rounds, and each round ran both methods in alternating order. Per query, the median of the client time (send the query and fetch every row) was divided by the median EXPLAIN `Execution Time`. Per query numbers are in `docs/results_sf1/timing_check.csv`.

  | Test workload | Queries | Median client / EXPLAIN | Range | Spearman, EXPLAIN vs client |
  |---|---:|---:|---:|---:|
  | TPC-H | 10 | 0.98 | 0.81 to 1.16 | 1.00 |
  | synthetic | 10 | 1.05 | 0.89 to 1.99 | 0.98 |
  | both | 20 | 1.04 | 0.81 to 1.99 | 1.00 |

  - **Result: agreement on order, small differences in size.** EXPLAIN ranks the 20 queries the same way the client does (Spearman 0.997). Planning time is at most 0.13 ms. Adding it changes a ratio by at most 1.5% (the 0.45 ms query 358), and by under 0.5% for every other query.
  - **Large TPC-H queries read higher under EXPLAIN.** The q3-like query 141 took 563 ms under EXPLAIN and 455 ms from the client; the q12-like query 58, 600 and 538 ms. A likely reason (not tested) is the cost of timing every row at every plan node. If an index cuts the rows a query processes, it may also cut this overhead, so EXPLAIN speedups could be a little larger than client speedups. That was not measured, because it needs indexes built.
  - **Very short queries read higher from the client.** The client adds about 0.3 ms per query (synthetic median), which matters only below a few ms: query 358 took 0.45 ms under EXPLAIN and 0.79 ms from the client.
  - **One unexplained case.** Synthetic query 517 took 11 ms under EXPLAIN and 21 ms from the client in the check, and the same again in two re-checks of 11 rounds. With JIT off it was unchanged. On a fresh connection, timed alone without EXPLAIN runs in between, the client took about 8 ms. The gap therefore appears only when the two methods alternate; the cause was not found.
- **21 Dec 2026, model variant fixed before it is run (secondary analysis).** The frozen model ranks below what-if at SF 1 (Spearman 0.734 vs 0.785 and 0.566 vs 0.616). One variant is added, chosen from the error analysis of those results (section 2 of `docs/results_sf1/error_analysis.md`), and written down here before it is trained or scored on either test workload. Because the idea came from seeing the test results, any gain is reported as a secondary, after-the-fact result, and the headline rows stay the frozen model.
  - **Primary variant `lightgbm_whatif_residual`:** two changes together.
    1. **Coverage features:** `covers_query_columns` (1 if the index holds every column the query reads from its table, else 0) and `covered_column_share` (the share of those columns in the index). They are computed from the SQL text and the catalog (`src/querycompass/features/coverage.py`). The 38 existing features are not rebuilt.
    2. **Correction of what-if:** the what-if estimate as a log speedup, `b = -log(1 - whatif_benefit_ratio)` (0 when missing), is the starting point. Within a query this ranks exactly like the stored what-if baseline. The ensemble (same learner, grid, seeds and template-wise folds as the frozen model) learns `log(measured speedup) - b`. The score is `b + λ × mean correction`, with λ from {0, 0.25, 0.5, 0.75, 1} and the grid cell chosen together by cross-validation inside the training workload only (best mean per-query Spearman; a tie goes to the smaller λ). With λ = 0 the variant ranks exactly like what-if.
  - **Diagnostics, ranking metrics only:** the frozen model with the coverage features, and the correction model without them, to show which change does what.
  - **Fixed in advance:** both directions, seed 42, the same metrics (per-query Spearman, precision@3 and @5 at 1.10) and the same paired intervals. No other setting is tried. If the variant still ranks below what-if, that is the result.
  - **End to end:** the variant joins the methods measured by `scripts/evaluate.py` in the `--prewarm` re-run. The verifier keeps verifying the frozen model.
- **21 Dec 2026, model variant result (ranking only).** Run once, as fixed above: `scripts/model_variants.py --dbname querycompass_sf1`, per-method numbers in `docs/results_sf1/model_variants.csv`. The frozen-model rows reproduce the headline exactly (Spearman 0.734 and 0.566).

  | Direction | Method | Spearman | vs what-if (95% interval) | P@3 | vs what-if (95% interval) | λ chosen |
  |---|---|---:|---:|---:|---:|---:|
  | TPC-H → synthetic | what-if | 0.785 | | 0.872 | | |
  | | frozen model | 0.734 | −0.051 (−0.086, −0.015) | 0.867 | −0.006 (−0.011, −0.001) | |
  | | **what-if correction (variant)** | **0.797** | +0.012 (−0.015, +0.043) | 0.868 | −0.004 (−0.010, 0.000) | 1.0 |
  | | diagnostic: frozen + coverage | 0.747 | −0.038 (−0.071, −0.003) | 0.867 | −0.006 | |
  | | diagnostic: correction, no coverage | 0.773 | −0.011 (−0.040, +0.019) | 0.860 | −0.012 | 0.75 |
  | synthetic → TPC-H | what-if | 0.616 | | 0.606 | | |
  | | frozen model | 0.566 | −0.050 (−0.104, +0.003) | 0.581 | −0.026 (−0.040, −0.011) | |
  | | **what-if correction (variant)** | **0.616** | 0.000 | 0.606 | 0.000 | 0.0 |
  | | diagnostic: frozen + coverage | 0.653 | +0.037 (−0.004, +0.076) | 0.601 | −0.006 | |
  | | diagnostic: correction, no coverage | 0.557 | −0.059 (−0.123, +0.005) | 0.539 | −0.067 | 0.25 |

  - The variant no longer ranks below what-if on Spearman in either direction. It is not clearly better either: the one gain (+0.012) has an interval that includes zero.
  - Trained on synthetic, cross-validation chose λ = 0, so on TPC-H the variant ranks exactly like what-if. It "matches" what-if there by falling back to it, not by learning anything that transfers.
  - On precision@3, trained on TPC-H, the variant is 0.004 below what-if (interval −0.010 to 0.000): a very small loss, reported as measured.
  - The two changes help together more than apart. The coverage features alone gave the best TPC-H Spearman (0.653), but that is a diagnostic; the variant fixed in advance is the one reported.
  - The headline rows stay the frozen model. These numbers are after-the-fact, because the change was chosen after seeing the SF 1 results.
