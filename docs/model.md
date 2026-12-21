# Model

Code: `src/querycompass/model/`. Run: `uv run python -m querycompass.model --workload-a <A> --workload-b <B>`.

## What it does
- **Target:** `log(speedup)`, speedup = median latency without the index / with it (`qc.experiment_label`). The log keeps a few 800x speedups from dominating.
- **Input:** the 38 features of `docs/features.md`, from `data/features/<workload>.csv`. Missing values stay missing (LightGBM handles them).
- **Learner:** LightGBM regression, 200 rounds, learning rate 0.05, `deterministic=True`, one thread, row and feature sampling at 0.8.
- **Hyper-parameters:** 4 cells (`num_leaves` 7 or 15, `min_data_in_leaf` 10 or 40), chosen by 5-fold cross-validation **inside the training workload**, folds holding out whole templates. Best mean per-query Spearman wins.

## Uncertainty: a 5-model seed ensemble (seeds 42 to 46), not quantile regression
- We rank candidates by the ensemble **mean**, which is steadier than one model; the **spread** (sample standard deviation over the 5 members) says how much the answer depends on the seed.
- Quantile regression would need separate models per quantile, whose predictions can cross, and its median is a different target from the mean the other methods are compared with.
- The spread measures model variance only, not label noise. It is therefore checked against the real error on the held-out workload (`uncertainty.spearman_spread_vs_abs_error` in the report) before any confidence gate in Week 4 relies on it.

## Protocol (docs/evaluation_protocol.md, sections 6 to 8)
- Train on A and test on B, then train on B and test on A. Both are reported. The same-workload case is refused by the code.
- The test workload is read only after training is finished. `tests/test_model.py` checks that rewriting its labels cannot change the saved model (and was shown to fail if the model trains on it).
- **Spearman:** per query over its candidates (average ranks for ties), then the mean over queries. Queries where it is undefined (all scores equal, or all measured speedups equal) are left out and counted.
- **Precision@k:** k = 3 (headline) and 5 (appendix). A candidate is *good* if its measured speedup is above **1.10**.
  - The protocol names no precision threshold. **I chose 1.10** to mirror the regression threshold (10%), so "good" is clearly outside timing noise. Change it with `--good-speedup`, or fix it in the protocol.
  - Each precision is printed next to its chance level (the share of candidates that are good), because a query where most candidates are good makes any ranking look strong.
- **Baselines** are scored from `qc.baseline_score` (latest run per workload) with the same functions and the same tie rule (fewer columns, then lower candidate id). A baseline that has not been run is reported as unavailable, never filled in.

## Where results go
- `qc.model_version`: one row per trained ensemble (`algorithm = lightgbm_ensemble`, `version_tag = train_<workload>_seed<seed>`, `trained_on_workload_id`, `feature_names`, `hyperparameters`, and `metrics`, the held-out evaluation).
- `data/models/lightgbm_ensemble__<tag>/`: the 5 model files and `report.json` (same numbers as `metrics`). For a database other than `querycompass` the folder is `data/models/<dbname>/lightgbm_ensemble__<tag>/`, so the SF 1 run does not collide with the SF 0.1 model.

Held-out results of the final run (TPC-H at SF 1), copied from `docs/results_sf1/results.csv` (ranking metrics do not depend on the budget):

| train | test | method | Spearman | P@3 | P@5 |
|---|---|---|---:|---:|---:|
| TPC-H | synthetic | LightGBM ensemble | 0.734 | 0.867 | 0.847 |
| TPC-H | synthetic | LightGBM, no what-if features | 0.611 | 0.782 | 0.791 |
| TPC-H | synthetic | what-if (HypoPG) | 0.785 | 0.872 | 0.855 |
| TPC-H | synthetic | heuristic (column frequency) | -0.072 | 0.813 | 0.832 |
| TPC-H | synthetic | chance | | 0.789 | 0.789 |
| synthetic | TPC-H | LightGBM ensemble | 0.566 | 0.581 | 0.535 |
| synthetic | TPC-H | LightGBM, no what-if features | 0.482 | 0.555 | 0.526 |
| synthetic | TPC-H | what-if (HypoPG) | 0.616 | 0.606 | 0.539 |
| synthetic | TPC-H | heuristic (column frequency) | -0.123 | 0.506 | 0.520 |
| synthetic | TPC-H | chance | | 0.512 | 0.512 |

At SF 1 the model ranks below what-if in both directions; the analysis is in `docs/results_sf1/error_analysis.md`.

For comparison, the SF 0.1 development runs (`docs/results/results.csv`):

| train | test | method | Spearman | P@3 | P@5 |
|---|---|---|---:|---:|---:|
| TPC-H | synthetic | LightGBM ensemble | 0.784 | 0.860 | 0.842 |
| TPC-H | synthetic | LightGBM, no what-if features | 0.709 | 0.838 | 0.834 |
| TPC-H | synthetic | what-if (HypoPG) | 0.753 | 0.867 | 0.845 |
| TPC-H | synthetic | heuristic (column frequency) | -0.077 | 0.800 | 0.820 |
| TPC-H | synthetic | chance | | 0.776 | 0.776 |
| synthetic | TPC-H | LightGBM ensemble | 0.732 | 0.733 | 0.683 |
| synthetic | TPC-H | LightGBM, no what-if features | 0.549 | 0.688 | 0.663 |
| synthetic | TPC-H | what-if (HypoPG) | 0.840 | 0.733 | 0.680 |
| synthetic | TPC-H | heuristic (column frequency) | 0.126 | 0.674 | 0.657 |
| synthetic | TPC-H | chance | | 0.643 | 0.643 |

## Limits to repeat in the report
- Cross-workload transfer is hard: some features are on an absolute scale (table rows, plan cost) that differs between workloads. The scale-free features (`scan_rows_frac`, `lead_distinct_frac`, `whatif_benefit_ratio`, selectivities) are what should transfer. Whether to drop the absolute ones must be decided by cross-validation on the training workload only, never on the test workload.
- Two workloads is a small sample of "workloads": results say nothing about other schemas, hardware or data sizes.
- Timing noise is about 5% on tiny queries, so labels close to 1.0 are not reliable and Spearman among useless candidates is partly noise.
- Per-query Spearman over only 3 to 10 candidates per query is itself noisy; report the number of queries used.

## Secondary variant: the what-if correction model (21 Dec 2026)

Code: `src/querycompass/model/residual.py` and `src/querycompass/features/coverage.py`; comparison script `scripts/model_variants.py`. Fixed in the protocol's dated notes before it was run, and reported as an after-the-fact result.
- **Coverage features:** `covers_query_columns` and `covered_column_share` say whether the index holds every column the query reads from its table. They are computed from the SQL text and appended to the 38 features, which are not rebuilt.
- **Starting point:** what-if's estimate as a log speedup, `b = -log(1 - whatif_benefit_ratio)`. Within a query this orders candidates exactly like the what-if baseline.
- **Target:** the correction `log(measured speedup) - b`. The score is `b + λ × correction`. λ in {0, 0.25, 0.5, 0.75, 1} and the grid cell are chosen together by template-wise cross-validation on the training workload only, and a tie goes to the smaller λ. If the corrections do not help on held-out training templates, λ = 0 and the model is what-if.
- **Result at SF 1** (`docs/results_sf1/model_variants.csv`): Spearman 0.797 against what-if's 0.785 when trained on TPC-H (interval −0.015 to +0.043), and equal to what-if (λ = 0) when trained on synthetic. This is level with what-if, not a proven gain.
- **Where it is used:** `scripts/evaluate.py` measures it end to end as `lightgbm_whatif_residual`. The verifier still verifies the frozen model.
