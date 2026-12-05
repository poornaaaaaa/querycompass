# QueryCompass: project plan (problem statement, abstract, literature, 4-week timeline)

Prepared 1 Dec 2026. Status: planning. Items marked [FILL] depend on experiments and must not be written until measured.

---

## 1. Honest positioning (read this first)

The literature search shows that learned index-benefit estimation is an established research area, not an open gap:
- Ding et al. (SIGMOD 2019) already train a classifier to compare the cost of two plans of the same query under different index configurations, because optimizer estimates are often wrong.
- Shi, Cong, Li (PVLDB 2022) build an end-to-end learned index-benefit estimator.
- Chen et al. (SIGMOD 2026, RIB) study robustness to noisy labels.

So QueryCompass must NOT be claimed as a new algorithm or "first". The defensible contribution is:
1. An open, reproducible, PostgreSQL-native pipeline (HypoPG + pg_stat_statements) built as a relational system with a documented schema.
2. A cross-workload evaluation protocol (train on one workload, test on another) with measured, not estimated, labels.
3. A verification and confidence-gating stage so that a wrong prediction cannot silently reach production.
4. An honest report of where the learned model helps and where it does not.

---

## 2. Problem statement

Choosing which indexes to build is one of the highest-impact physical-design decisions in a relational database, and it is hard even for experienced administrators. Open-source PostgreSQL tooling typically evaluates candidate indexes with the optimizer's own what-if cost estimates (for example through HypoPG). These estimates depend on cardinality estimation, which is known to produce large errors on real data with correlated or skewed predicates (Leis et al., 2015). Industrial experience shows the consequence: in a significant fraction of cases, an index estimated to improve a query makes it worse once implemented (Ding et al., 2019). A recommendation that regresses production queries erodes trust and blocks automation.

Machine-learning approaches to index benefit estimation exist in the research literature, but they are rarely available as reproducible, PostgreSQL-native systems, they are often evaluated on the same workload they were trained on, and they seldom include a mechanism that prevents a wrong prediction from reaching production.

This project addresses that gap by building and evaluating QueryCompass, an index advisor for PostgreSQL that combines a what-if baseline, a learned benefit predictor and a measured verification step, and by testing it under a cross-workload protocol.

**Research questions**
- RQ1. How often, and under what data characteristics (skew, correlation, selectivity), does the optimizer's what-if estimate of index benefit disagree with the benefit measured by actually building the index?
- RQ2. Can a gradient-boosted model trained on plan and catalog-statistics features predict measured benefit better than the what-if baseline, including on a workload it was not trained on?
- RQ3. Does confidence gating plus verification on a database clone reduce the regression rate of recommendations, and at what overhead?

**Scope**
- Single-node PostgreSQL; B-tree indexes (single-column, composite, optional partial).
- Read-heavy analytical workloads (TPC-H plus a skewed, correlated synthetic workload).
- Recommendations are advisory; nothing is applied automatically.

**Non-goals**
- No reinforcement-learning advisor, no automatic production changes, no other index types, no distributed databases, no claim of beating published research systems.

**Contributions**
1. A documented relational schema and pipeline for workload capture, candidate generation, experiments and recommendations.
2. A measured-label dataset of query x index experiments with fixed protocol and seeds.
3. A benchmark comparing what-if, heuristic and learned approaches on regression rate, rank quality, and end-to-end latency.
4. An open-source implementation with tests and CI.

---

## 3. Abstract

Index selection is a central physical-design task in relational databases, yet most open-source PostgreSQL advisors rely on the query optimizer's own what-if cost estimates, which are known to be unreliable when predicates are correlated or data is skewed. Prior work shows that an index estimated to help can degrade a query once built, and that learned estimators can reduce such errors; however, reproducible, PostgreSQL-native implementations that are evaluated on unseen workloads and guarded against regressions are scarce. This project presents QueryCompass, an open-source index advisor for PostgreSQL that (1) captures workloads from pg_stat_statements and stores query, plan and experiment metadata in a normalized relational schema; (2) generates candidate B-tree indexes and scores them with a HypoPG what-if baseline; (3) trains a gradient-boosted model on plan and catalog-statistics features to predict measured speedup; and (4) verifies each recommendation on a database clone and reports a confidence estimate before it is shown to the user. We evaluate on TPC-H and a skewed, correlated synthetic workload using a cross-workload train/test protocol, comparing against the what-if baseline and a column-frequency heuristic on rank correlation between predicted and measured benefit, precision@k, end-to-end workload latency under a fixed storage budget, regression rate and write overhead. [FILL: headline result, stated as measured numbers, including cases where the learned model does not outperform the baseline.] The system, schema, benchmark scripts and labelled experiment data are released to support reproducibility.

**Keywords:** index selection, query optimization, what-if analysis, learned cost models, PostgreSQL, database tuning, reproducibility.

---

## 4. Literature review plan

### 4.1 How to collect the papers (Week 1, about 8 hours total)
1. Start with ONE survey: Wu, Zhou, Zhang, Li, "Automatic Index Tuning: A Survey" (IEEE TKDE; confirm volume and year on DBLP). It gives the taxonomy and the reference list to snowball from.
2. Get papers legally and free: PVLDB papers are open access at vldb.org/pvldb; most others have arXiv versions or author PDFs. Search Google Scholar and DBLP by exact title.
3. Snowball backwards from Ding 2019 and Zhou 2024 (their reference lists) and forwards using "Cited by" on Google Scholar.
4. Keep everything in Zotero (free) with tags: index-selection, estimation-errors, learned-benefit, RL-advisors, industry, benchmarks.
5. Reading budget: 6 papers deeply, 10 skimmed (abstract, figures, evaluation section). Do not read all 20 end to end.
6. For each paper fill one row: problem, method, data and benchmarks, baselines, metrics, limitation, relevance to QueryCompass.

### 4.2 Reading list (verified this session unless marked)

**A. Must read deeply**
1. Ding, Das, Marcus, Wu, Chaudhuri, Narasayya. "AI Meets AI: Leveraging Query Executions to Improve Index Recommendations." SIGMOD 2019, pp. 1241-1258. doi:10.1145/3299869.3324957. Closest prior work: ML classifier for comparing plan costs across index configurations. Read first.
2. Leis, Gubichev, Mirchev, Boncz, Kemper, Neumann. "How Good Are Query Optimizers, Really?" PVLDB 9(3):204-215, 2015. Introduces the Join Order Benchmark; evidence that cardinality estimation errors dominate. Motivates the whole project. (A 2025 retrospective exists: "Still Asking: How Good Are Query Optimizers, Really?", PVLDB 18(12):5531-5536.)
3. Shi, Cong, Li. "Learned Index Benefits: Machine Learning Based Index Performance Estimation." PVLDB 15(13):3950-3962, 2022. End-to-end learned benefit estimator with transfer learning.
4. Kossmann, Halfpap, Jankrift, Schlosser. "Magic mirror in my hand, which is the best in the land? An Experimental Evaluation of Index Selection Algorithms." PVLDB 13(11):2382-2395, 2020. Compares eight algorithms (Drop, AutoAdmin-style, DB2-style, Relaxation, CoPhy, Dexter, Extend, DTA-style) on TPC-H, TPC-DS and JOB; open-source evaluation platform (hyrise/index_selection_evaluation) that uses HypoPG on PostgreSQL. Your baseline reference.
5. Zhou, Lin, Zhou, Li. "Breaking It Down: An In-depth Study of Index Advisors." PVLDB 17(10):2405-2418, 2024. Decomposes advisors into building blocks, evaluates 17 methods; code at XMUDM/Index_EAB. Use for evaluation design and to temper expectations of learning-based advisors.
6. Das, Grbic, Ilic, Jovandic, Jovanovic, Narasayya, Radulovic, Stikic, Xu, Chaudhuri. "Automatically Indexing Millions of Databases in Microsoft Azure SQL Database." SIGMOD 2019. Industrial architecture including validating that implemented indexes do not hurt queries. Template for your verification stage.

**B. Skim**
7. Hilprecht, Binnig. "Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction." PVLDB 15(11):2361-2374, 2022. Cross-database generalization; informs your cross-workload split.
8. Chen, Wu, Jing, He, Zhang, Wang. "RIB: Robust Learning-based Index Benefit Estimation." PACMMOD (SIGMOD 2026) 4(1). Noisy labels and quantile prediction; relevant to timing noise and uncertainty.
9. Kossmann, Kastius, Schlosser. "SWIRL: Selection of Workload-aware Indexes using Reinforcement Learning." EDBT 2022. RL advisor baseline from the literature (not something you will build).
10. Wang, Wu, Narasayya, Chaudhuri. "Evaluating the Practical Effectiveness of LLM-Driven Index Tuning with Microsoft Database Tuning Advisor." arXiv:2603.09181 (2026). Notable for evaluating on actual execution time, not estimated cost.
11. Halfpap, Kossmann, Schlosser, Markl. "Looking Deeply into the Magic Mirror: An Interactive Analysis of Database Index Selection Approaches." PVLDB 17(12):4301-4304, 2024. Demo of the evaluation platform.
12. Wang et al. "Are We Ready For Learned Cardinality Estimation?" PVLDB 2021 (title confirmed; confirm authors and pages). Why cardinality estimation matters for your features.

**C. From memory; confirm details on DBLP/Scholar before citing**
13. Chaudhuri, Narasayya. "An Efficient Cost-Driven Index Selection Tool for Microsoft SQL Server." VLDB 1997 (AutoAdmin; what-if indexes).
14. Valentin, Zuliani, Zilio, Lohman, Skelley. "DB2 Advisor: An Optimizer Smart Enough to Recommend Its Own Indexes." ICDE 2000.
15. Kipf et al. "Learned Cardinalities: Estimating Correlated Joins with Deep Learning." CIDR 2019.
16. Marcus et al. "Bao: Making Learned Query Optimization Practical." SIGMOD 2021; Marcus, Papaemmanouil. "Plan-Structured Deep Neural Network Models for Query Performance Prediction." PVLDB 2019 (plan-feature encodings).
17. Lan, Bao, Peng. "An Index Advisor Using Deep Reinforcement Learning." CIKM 2020.
18. Perera et al. "DBA bandits: Self-driving index tuning under ad-hoc, analytical workloads with safety guarantees." ICDE 2021.
19. Van Aken et al. "Automatic Database Management System Tuning Through Large-scale Machine Learning" (OtterTune). SIGMOD 2017.
20. Chen, Guestrin. "XGBoost: A Scalable Tree Boosting System." KDD 2016; Ke et al. "LightGBM." NeurIPS 2017 (your model choice).

**D. Primary documentation (not papers, but cite them)**
PostgreSQL documentation: EXPLAIN, planner statistics and pg_stats, CREATE STATISTICS (extended statistics), pg_stat_statements; HypoPG project documentation; TPC-H specification.

### 4.3 Structure of the literature review chapter
1. Index selection as an optimization problem (AutoAdmin, DB2 Advisor, Extend, Relaxation, CoPhy, Dexter) and the Kossmann 2020 comparison.
2. Why what-if estimates fail: cardinality estimation and cost-model errors (Leis 2015; learned cardinality work).
3. Learning index benefit: classification of plan pairs (Ding 2019), end-to-end estimators (Shi 2022), robustness (RIB).
4. Learning-based advisors (RL, bandits) and what the 2024 in-depth study found about them.
5. Industrial deployment and safety (Azure auto-indexing): validation before and after applying.
6. Evaluation methodology: benchmarks (TPC-H, TPC-DS, JOB), actual vs estimated cost, cross-workload generalization.
7. Gap and positioning (see section 1).

---

## 5. Four-week timeline (Tue 1 Dec to Mon 28 Dec; 29-31 Dec = buffer)

Assumption: about 3 to 4 focused hours per day. The earlier 12-week plan is compressed by cutting scope (see cut lines). If your semester starts earlier, tell me and I will re-cut.

### Week 1 (1-7 Dec): Foundations, literature, evaluation protocol
| Days | Work | Done when |
|---|---|---|
| 1-2 | Install PostgreSQL (Docker) with pg_stat_statements and HypoPG; load TPC-H SF 0.1 for iteration (SF 1 for final runs). Learn to read EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON). | You can explain a plan node by node for 3 queries |
| 2-4 | Literature: survey, then papers 1-6 deeply, 7-12 skimmed; fill the notes table | Notes table has 12 rows; gap statement drafted |
| 4-5 | Write the evaluation protocol (one page): label definition, timing method, baselines, metrics, split, seeds, Postgres version | Protocol reviewed and frozen |
| 5-6 | Design the metadata schema + ER diagram (query, snapshot as weak entity, plan_capture, candidate_index, experiment as associative entity, model_version, recommendation); write migrations | Schema loads cleanly; ER diagram exported |
| 7 | Freeze problem statement and abstract (placeholders stay) | Documents committed to the repo |

Cut line if behind: drop papers 10-12; keep protocol and schema.

### Week 2 (8-14 Dec): Workload, candidates, baseline, label generation
| Days | Work | Done when |
|---|---|---|
| 8-9 | Collector: capture workload from pg_stat_statements; query fingerprinting; store plans | Workload table populated for TPC-H |
| 9-10 | Workload generator: parametrized query templates (a few hundred queries) for TPC-H, plus a second skewed and correlated synthetic workload | Two workloads reproducible from seeds |
| 10-11 | Candidate index generator (single and composite columns from predicates and joins; dedupe prefix-redundant candidates) | Candidates generated per query |
| 11-12 | HypoPG what-if baseline and a column-frequency heuristic baseline; benchmark harness | Baselines produce rankings |
| 12-14 | Label generation: build each candidate for real, run affected queries (warm cache, repeated, median), store experiments. Start by Day 12 and let it run in the background. | First complete label set stored |

This is the critical path. Everything in Weeks 3 and 4 depends on labels existing. Cut line: shrink the query set before cutting the second workload; cut JOB entirely.

### Week 3 (15-21 Dec): Features, model, evaluation
| Days | Work | Done when |
|---|---|---|
| 15-16 | Feature extraction from plan JSON and pg_stats (node types, estimated rows, table size, column cardinality, correlation, selectivity, leading-column match) | Feature table built; unit tests on frozen plan fixtures |
| 16-18 | Train gradient-boosted model (LightGBM or XGBoost); cross-workload split; calibration/uncertainty (ensemble or quantile) | Model trained; metrics computed on held-out workload |
| 18-19 | Recommendation selector under a storage budget (greedy with interaction handling) | Recommendations produced for each workload |
| 19-21 | Full evaluation: rank correlation, precision@k, end-to-end latency, regression rate, write overhead; ablations; error analysis of where the model loses | Results table and 3 to 4 figures |

Cut line: skip ablations beyond one feature-group removal; skip partial indexes.

### Week 4 (22-28 Dec): Verification, interface, repository, write-up
| Days | Work | Done when |
|---|---|---|
| 22-23 | Verifier: apply recommendation on a clone, measure, compare with prediction, gate on confidence, rollback script | Regression rate measured with and without verifier |
| 23-24 | Minimal UI (Streamlit or small FastAPI plus one page): workload table, plan diff for a recommended index, predicted vs verified benefit | Demo runs end to end |
| 25-26 | Repository quality: README with results first, architecture and ER diagrams, Docker Compose one-command start, tests, GitHub Actions CI on small scale factor, contribution guide, labelled issues | Fresh clone runs successfully |
| 27 | Report and viva prep: fill [FILL] in the abstract, limitations section, 2 to 3 interview stories | Report draft complete |
| 28 | Demo video (3 minutes) and final tag v0.1.0 | Release published |

Buffer 29-31 Dec: overruns, reproducing results from scratch on a clean machine.

### Definition of done for the month
- One command brings up the database, loads data and runs the benchmark.
- A results table shows what-if vs heuristic vs learned vs verified, with the regression rate for each.
- The report states plainly where the model does not help.

---

## 6. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Labels take longer than expected | Start by Day 12; use SF 0.1 for development; shrink query count, not protocol |
| Timing noise | Warm cache, repeated runs, median; store buffer counts as a second, noise-resistant target |
| Learned model does not beat what-if | Report it; analyze where it helps (correlated data); this is still a valid finding |
| Overfitting to one benchmark | Cross-workload split only; never report in-workload results as the headline |
| Index interactions | Evaluate sets, not just single indexes; verifier checks the final set |
| Scope creep | Anything not in the protocol goes to the roadmap, not the month |
| Ambition vs. DBMS knowledge (plans are Unit 2-3 material) | Days 1-2 of Week 1 are reserved for learning plans; ask for help early |

---

## 7. First decision (before Day 1)
Freeze the evaluation protocol: Postgres version, which two workloads, what a label is (measured latency, warm cache, number of repeats, median), the baselines you must beat, and the train/test split by workload. Every later choice depends on it.
