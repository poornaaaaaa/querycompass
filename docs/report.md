# QueryCompass: measuring a learned index advisor for PostgreSQL against the what-if baseline

Report draft, 9 Dec 2026. Results in this draft are from the **SF 0.1 development runs**. The final run at scale factor 1 replaces them; every place that depends on it is marked [FILL].

## Abstract

Index selection is a central physical-design task, yet open-source PostgreSQL advisors rely on the optimizer's own what-if cost estimates, which are unreliable when predicates are correlated or data is skewed. Learned estimators of index benefit exist (Ding et al. 2019; Shi et al. 2022; RIB 2026). This project does not propose a new one. It builds QueryCompass, a reproducible PostgreSQL-native advisor that compares a HypoPG what-if baseline, a column-frequency heuristic and a LightGBM ensemble trained on measured speedups, and that verifies recommendations on a database clone before showing them. It evaluates them only across workloads: trained on TPC-H and tested on a skewed synthetic schema, and the reverse.

In the development runs (SF 0.1, 300 queries per workload), the learned model ranked candidates slightly better than what-if in one direction (per-query Spearman 0.784 vs 0.753) and worse in the other (0.732 vs 0.840). End to end, what-if's index set was faster when testing on TPC-H. Confidence gating and clone verification removed every regressing index from the chosen sets, at the cost of smaller sets and less speedup. Final results at SF 1: [FILL].

## 1. Introduction

The problem statement, research questions, scope and non-goals are in `docs/project_plan.md` section 2 and are not repeated here. In short:

- **RQ1.** How often, and under what data characteristics, does the what-if estimate of index benefit disagree with the benefit measured by building the index?
- **RQ2.** Can a gradient-boosted model trained on plan and statistics features predict measured benefit better than what-if, on a workload it was not trained on?
- **RQ3.** Do confidence gating and verification on a clone reduce the regression rate of recommendations, and at what cost?

The contribution is a pipeline, an evaluation protocol and an honest measurement, not a new algorithm (section 2).

## 2. Related work

Draft; to be written from `docs/literature_notes.md` once its reading columns are filled. The structure follows `docs/project_plan.md` section 4.3: index selection as optimization (Kossmann et al. 2020), why what-if estimates fail (Leis et al. 2015), learned index benefit (Ding et al. 2019; Shi et al. 2022; RIB 2026), learning-based advisors (Zhou et al. 2024), industrial safety (Das et al. 2019), and evaluation methodology. The gap statement is drafted at the end of `docs/literature_notes.md`. [FILL: write after reading.]

## 3. System

Architecture: README, "Architecture". Schema: `docs/er_diagram.md` (normalized to 3NF; weak entities for snapshots and index columns; `experiment` as the associative entity between query and candidate).

1. **Workloads.** Seeded generators: TPC-H templates on the `public` schema, and a synthetic schema `synth` with skewed and correlated columns. 300 queries each, seed 42.
2. **Candidates.** B-tree candidates of one to three columns from the SQL text and the baseline plan (equality, then join, group, order, then range columns), with redundant prefixes and existing indexes removed (`src/querycompass/candidates/`).
3. **Baselines.** What-if: HypoPG hypothetical indexes and the planner's cost reduction. Heuristic: how many queries use the candidate's leading column.
4. **Labels.** Each candidate is built for real, every affected query is timed without and with it (warm cache, median of 5 runs, buffers recorded), and the index is dropped (`docs/evaluation_protocol.md` sections 3-4).
5. **Features and model.** 38 features from plans and `pg_stats` (`docs/features.md`); a LightGBM ensemble of 5 seeds predicting log speedup (`docs/model.md`).
6. **Selection.** One rule for every method: walk the ranking and take what fits a storage budget of 10% of the database (25% as a sensitivity check). Index interactions are not modelled. A secondary selector, `interaction_greedy`, counts only the best chosen index per query and table; it was added after the SF 0.1 results, so its numbers are a secondary analysis: [FILL].
7. **Verifier.** Indexes whose ensemble confidence is below 0.80 are held back. The rest are built on a clone made with `CREATE DATABASE … TEMPLATE`, the affected queries are timed, and any index that makes a query more than 10% slower is rejected. Every rollback script is run on the clone (`docs/verifier.md`).
8. **Dashboard.** A read-only Streamlit app over the `qc` schema (`docs/dashboard_brief.md`).

## 4. Method

`docs/evaluation_protocol.md`, frozen on 9 Dec 2026. Headline results use only the cross-workload split, in both directions. Metrics: per-query Spearman, precision@3 (good = measured speedup above 1.10), end-to-end workload speedup, regression rate (an index that makes a query more than 10% slower), and write overhead. Environment: `docs/environment.md`.

## 5. Results

The full tables are in the README "Results" section (generated from `docs/results/`). The analysis is in `docs/results/error_analysis.md`. Key numbers of the SF 0.1 runs:

| | Train TPC-H, test synthetic | Train synthetic, test TPC-H |
|---|---|---|
| Spearman: what-if / LightGBM / heuristic | 0.753 / 0.784 / −0.077 | 0.840 / 0.732 / 0.126 |
| LightGBM minus what-if, Spearman (95% interval) | +0.031 (+0.004 to +0.058) | −0.107 (−0.137 to −0.077) |
| Workload speedup at 10%: what-if / LightGBM / LightGBM + verifier | 1.23 / 1.23 / 1.21 | 1.96 / 1.60 / 1.00 |
| Regressing indexes at 10%: LightGBM / LightGBM + verifier | 1 of 3 / 0 of 1 | 4 of 8 / 0 of 1 |
| Noise control (no index): workload ratio | 0.998 | 0.997 |

**RQ1 (what-if against measured).** Partial answer from these runs: what-if ranks well on most templates. It fails where the synthetic schema's correlated columns mislead the planner (`events_date_window`, Spearman 0.117) and where no candidate helps. A systematic answer by data characteristic: [FILL from the SF 1 run].

**RQ2 (learned against what-if).** Not overall. The model wins slightly in one direction and loses in the other. Without the what-if features it is worse in both, so it depends on the what-if estimate. Its clearest failure is ranking composite indexes led by a low-cardinality grouping column above the single-column index that works (`error_analysis.md` section 2).

**RQ3 (verification).** Yes for regressions among the chosen indexes: with the verifier, no chosen index regressed in any of the four direction and budget cases. The cost is speedup, for example 1.00 instead of 1.60 at 10% when testing on TPC-H. The confidence gate alone is not enough: on TPC-H, 17 to 21% of candidates above the 0.80 threshold still regress.

## 6. Discussion

- The learned model's value here is modest, and it depends on the what-if feature it was meant to correct. The honest reading is that, on these two workloads, a careful what-if baseline plus measured verification gives most of the benefit.
- The verifier is the part that changes outcomes: it turns "the model thinks this helps" into "this was measured not to hurt the workload's queries". That is the same lesson as the Azure deployment (Das et al. 2019).
- Prediction scale matters even when ranking is right: overestimates of about 2x on the synthetic workload move budget between indexes, because the selector weighs predicted speedups.

## 7. Limitations

The README "Limitations" section and `docs/evaluation_protocol.md` section 9: two workloads, one laptop, B-tree only, the headline selector ignores index interactions (the interaction-aware one is secondary and not fixed in advance), timing noise (median 1.4-2.6% per query; 11 of 300 TPC-H queries moved more than 10% with no index), the EXPLAIN-versus-client timing check not done, and SF 0.1 only until the final run.

## 8. Conclusion

[FILL after the SF 1 run: one paragraph answering RQ1-RQ3 with the final numbers, including where the learned model does not help.]

## References

To be completed from `docs/literature_notes.md` (full bibliographic entries are in `docs/project_plan.md` section 4.2). Confirm the details of Wang et al. 2021 before citing.
