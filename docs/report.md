# QueryCompass: measuring a learned index advisor for PostgreSQL against the what-if baseline

Report draft, updated 11 Dec 2026 with the **final run** (TPC-H at scale factor 1, `docs/results_sf1/`). The SF 0.1 development runs (`docs/results/`) are mentioned only for comparison. Still open: related work (needs the literature notes) and the references. **Important:** the TPC-H end-to-end timings at SF 1 turned out to be unstable (section 5, "Measurement reliability"), so the TPC-H end-to-end numbers here are reported as measured but are not reliable for comparing methods.

## Abstract

Index selection is a central physical-design task, yet open-source PostgreSQL advisors rely on the optimizer's own what-if cost estimates, which are unreliable when predicates are correlated or data is skewed. Learned estimators of index benefit exist (Ding et al. 2019; Shi et al. 2022; RIB 2026). This project does not propose a new one. It builds QueryCompass, a reproducible PostgreSQL-native advisor that compares a HypoPG what-if baseline, a column-frequency heuristic and a LightGBM ensemble trained on measured speedups, and that verifies recommendations on a database clone before showing them. It evaluates them only across workloads: trained on TPC-H and tested on a skewed synthetic schema, and the reverse.

In the final run (TPC-H at scale factor 1, 300 queries per workload), the learned model ranked candidates worse than what-if in both directions (per-query Spearman 0.734 vs 0.785, and 0.566 vs 0.616). Its small advantage in one direction at scale factor 0.1 did not hold. Without what-if features it was worse still. End to end, what-if's index set was fastest when testing on TPC-H (1.81x workload speedup at a 10% storage budget). Unverified learned sets made up to 52 affected queries more than 10% slower. With confidence gating and clone verification, no affected query was more than 10% slower in any of the four direction and budget cases, at the cost of smaller sets and, at the larger budget, less speedup. The largest ranking errors of both methods come from one case: composite indexes whose leading column has no predicate.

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
6. **Selection.** One rule for every method: walk the ranking and take what fits a storage budget of 10% of the database (25% as a sensitivity check). Index interactions are not modelled, and more budget can give a slower set: what-if on TPC-H gives 1.81x at 10% but 1.26x at 25%. A secondary selector, `interaction_greedy`, counts only the best chosen index per query and table; it was added after the SF 0.1 results, so its numbers are a secondary analysis (`docs/results_sf1/interaction_greedy/README.md`). On the synthetic test workload it gave the same or a faster set than rank fill for every method, apart from one identical set whose two measurements differ by 4%. For example, the learned set at 25% gave 1.70x instead of 1.54x, and the verified set at 25% 1.57x instead of 1.27x. On TPC-H its numbers cannot be compared, for the reason in section 5.
7. **Verifier.** Indexes whose ensemble confidence is below 0.80 are held back. The rest are built on a clone made with `CREATE DATABASE … TEMPLATE`, the affected queries are timed, and any index that makes a query more than 10% slower is rejected. Every rollback script is run on the clone (`docs/verifier.md`).
8. **Dashboard.** A read-only Streamlit app over the `qc` schema (`docs/dashboard_brief.md`).

## 4. Method

`docs/evaluation_protocol.md`, frozen on 9 Dec 2026. Headline results use only the cross-workload split, in both directions. Metrics: per-query Spearman, precision@3 (good = measured speedup above 1.10), end-to-end workload speedup, regression rate (an index that makes a query more than 10% slower), and write overhead. Environment: `docs/environment.md`.

## 5. Results

The full tables are in the README "Results" section (generated from `docs/results_sf1/`). The analysis is in `docs/results_sf1/error_analysis.md`. Setup: TPC-H at SF 1, synthetic at row multiplier 1.0, labels the median of 5 runs, end-to-end and verifier timings the median of 11. Key numbers, with SF 0.1 in brackets:

| | Train TPC-H, test synthetic | Train synthetic, test TPC-H |
|---|---|---|
| Spearman: what-if / LightGBM / heuristic | 0.785 / 0.734 / −0.072 (0.753 / 0.784 / −0.077) | 0.616 / 0.566 / −0.123 (0.840 / 0.732 / 0.126) |
| LightGBM minus what-if, Spearman (95% interval) | −0.051 (−0.086 to −0.015) | −0.050 (−0.104 to +0.003) |
| LightGBM minus what-if, precision@3 (95% interval) | −0.006 (−0.011 to −0.001) | −0.026 (−0.040 to −0.011) |
| Workload speedup at 10%: what-if / LightGBM / LightGBM + verifier | 1.25 / 1.25 / 1.27 | 1.81 / 1.39 / 1.43 |
| Workload speedup at 25%: what-if / LightGBM / LightGBM + verifier | 1.27 / 1.54 / 1.27 | 1.26 / 1.32 / 1.26 |
| Affected queries >10% slower at 10% and 25%: LightGBM / LightGBM + verifier | 1, 0 / 0, 0 | 22, 52 / 0, 0 |
| Noise control (no index): workload ratio; queries >10% slower | 1.008; 2 of 300 | 0.993; 8 of 300 |

**Measurement reliability.** At SF 1, each TPC-H query's no-index time varies by about 2x between end-to-end sets (median ratio 2.08), against 1.05 to 1.10 for synthetic and for SF 0.1. The same what-if index set on TPC-H measured 1.81x in the main run and 1.16x in the secondary run. The likely cause is that the 1.47 GB of TPC-H data does not stay cached in the Docker VM; this is a hypothesis. So the TPC-H end-to-end rows of the table above, and the TPC-H parts of RQ3, are not reliable for comparing methods. The ranking results come from labels timed back to back and are less exposed, but they were not checked. The fix would be to keep the data in PostgreSQL's own cache, prevent sleep, and repeat the TPC-H-test runs. That has not been done (`docs/results_sf1/error_analysis.md`, section 6b).

**RQ1 (what-if against measured).** Counted over the labelled pairs:
- **Synthetic workload:** what-if predicts no benefit for 333 of 1,770 pairs, and 36 of those measure above 1.10x (22 of them in `events_date_window`). Of the 1,437 pairs it expects to help, only 1 measures below 0.90x.
- **TPC-H at SF 1:** what-if predicts no benefit for 706 of 1,465 pairs, and 112 of those measure above 1.10x (`lineitem_shipdate_range` 36, `orders_date_range` 27, `q3_like` 18). Of the 759 pairs it expects to help, 43 measure below 0.90x, 32 of them in `lineitem_suppkey_flag`.
- **So the main disagreement is missed benefit, not false benefit.** The largest missed cases are date-range queries where a composite led by a grouped column helps. When the query reads no other column, `events(status, created_at)` measures 9.97x while what-if gives 0. A likely reason is an index-only scan; that is a hypothesis.
- **Not answered:** the project did not measure disagreement as a function of skew, correlation or selectivity, so the "under what data characteristics" part is answered only at the level of templates.

**RQ2 (learned against what-if).** No. At SF 1 the model ranks worse in both directions: one Spearman interval excludes zero, and both precision@3 intervals do. Without the what-if features it is worse again (Spearman −0.123 and −0.084), so most of its skill comes from the what-if estimate it was meant to correct. The largest differences between the two are in the same kind of candidate, the composites whose leading column has no predicate:
- **What-if** always gives them 0.
- **The model** always gives them a large benefit.
- **Who is right depends on the template.** In `orders_date_range` the model is right (Spearman 0.980 against what-if's −0.034). In `q14_like` and `lineitem_shipdate_range` it is wrong (0.140 and 0.190 against 0.871 and 0.616).
- **Missing feature.** None of the features says whether a candidate covers every column the query reads.

**After the fact: a what-if correction model (secondary).** Following the error analysis, one variant was fixed in the protocol (dated note, 21 Dec 2026) before it was run. It adds two coverage features and learns a correction to the what-if estimate, scaled by a factor λ chosen by cross-validation on the training workload; λ = 0 reproduces what-if exactly. Results (`docs/results_sf1/model_variants.csv`):
- **Train TPC-H, test synthetic:** Spearman 0.797 against what-if's 0.785 (+0.012, interval −0.015 to +0.043); precision@3 0.868 against 0.872 (−0.004, interval −0.010 to 0.000).
- **Train synthetic, test TPC-H:** cross-validation chose λ = 0, so the variant ranks exactly like what-if (0.616).
- **Reading:** the variant is no longer below what-if on Spearman, and not clearly above it. On TPC-H it matches what-if by falling back to it. Because the change was chosen after seeing these test results, the numbers are optimistic, and the headline above stays the frozen model. Its end-to-end effect is measured in the `--prewarm` re-run: [FILL].

**RQ3 (verification).** Yes, for regressions of the queries the shown indexes affect:
- **With the verifier:** no affected query was more than 10% slower in any of the four cases.
- **Without it:** 22 and 52 such queries on TPC-H. Because of the unstable TPC-H timings, these TPC-H counts are not reliable; the synthetic cases are.
- **Cost:** speedup at 25% (1.27 instead of 1.54 on synthetic, 1.26 instead of 1.32 on TPC-H). At 10% the single verified index was slightly faster than the full learned set in both directions.
- **Two qualifications.** First, in two cases the shown set contains an index that slows some query when built alone; it passed because the set was measured together. Second, the confidence gate alone is not enough: on TPC-H, 22 to 25% of candidates above the 0.80 threshold regress in the labels.

## 6. Discussion

- The learned model did not beat the what-if baseline at the final scale, and it depends on the what-if feature it was meant to correct. On these two workloads, a careful what-if baseline plus measured verification gives most of the benefit.
- The scale change mattered: from SF 0.1 to SF 1, what-if's Spearman on TPC-H fell from 0.840 to 0.616, and the model's lead on synthetic turned into a deficit. Results at one scale did not predict the other, which is a reason to report both.
- Both methods fail on the same structural case, and they fail in opposite directions. Telling whether a composite index covers the query looks like the cheapest improvement for either method. Adding that feature and making the model correct what-if instead of replacing it brought the ranking level with what-if, not clearly above it (section 5).
- The verifier is the part that changes outcomes: it turns "the model thinks this helps" into "this was measured not to hurt the workload's queries". That is the same lesson as the Azure deployment (Das et al. 2019).
- Prediction size matters even when the ranking is right. On synthetic most predictions are too high (78 to 84% of the clone queries); on TPC-H at 25% some are a factor of about 19 too low. Size errors move budget between indexes, because the selector adds up predicted savings.

## 7. Limitations

The README "Limitations" section and `docs/evaluation_protocol.md` section 9: two workloads, one laptop, B-tree only, the headline selector ignores index interactions (the interaction-aware one is secondary and not fixed in advance), timing noise (at SF 1, median 0.9-1.7% per query; 8 of 300 TPC-H queries moved more than 10% with no index), EXPLAIN timing checked against client timing only on 20 queries without indexes (same order, Spearman 0.997; large TPC-H queries read up to about 20% higher under EXPLAIN; `docs/evaluation_protocol.md`, dated note of 14 Dec 2026), unstable TPC-H end-to-end timings at SF 1 (a query's no-index time varies by about 2x between sets), only TPC-H changed scale (the synthetic workload kept row multiplier 1.0), 10 TPC-H label pairs timed out at 60 s, and two `pytest` runs overlapped part of the timed SF 1 verifier run.

## 8. Conclusion

QueryCompass shows that a learned benefit model and the planner's what-if estimate can be compared reproducibly inside PostgreSQL, with measured labels and a cross-workload split.

- **RQ1.** In the final run, what-if's main error was missing benefit: 112 of the 706 TPC-H pairs it scored as useless measured above 1.10x, concentrated in date-range queries served by covering composite indexes.
- **RQ2.** The LightGBM model did not fix this. It ranked worse than what-if in both directions (Spearman 0.734 vs 0.785 and 0.566 vs 0.616), and it leaned on the what-if feature.
- **RQ3.** What did change outcomes was measurement. On the synthetic test workload, verifying the proposed set on a clone removed every measured regression of the affected queries, at the cost of some speedup at the larger budget. On TPC-H the same pattern was measured (52 of 275 affected queries slower without the verifier, none with it), but those timings are unstable at SF 1 and need to be repeated before they count.

The next step suggested by the error analysis is a feature, not a bigger model: whether a candidate index covers every column the query reads.

## References

To be completed from `docs/literature_notes.md` (full bibliographic entries are in `docs/project_plan.md` section 4.2). Confirm the details of Wang et al. 2021 before citing.
