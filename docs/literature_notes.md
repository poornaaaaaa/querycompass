# Literature notes

Week 1, days 2-4 of the plan: "Notes table has 12 rows; gap statement drafted."

**Status: the table has its 12 rows, but the reading columns are not filled.** The bibliographic details and the "why it is on the list" column come from the reading list in `docs/project_plan.md` section 4.2 (verified when the plan was written; paper 12's authors and pages still need confirming). The other columns must come from your own reading, following section 4.1: papers 1-6 deeply, 7-12 skimmed (abstract, figures, evaluation). Replace every `[READ]` with a few words from the paper itself. Do not fill them from summaries, including this file, or from memory.

## Notes table

| # | Paper | Venue | Why it is on the list (from the plan) | Problem | Method | Data and benchmarks | Baselines | Metrics | Limitation | Relevance to QueryCompass |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Ding, Das, Marcus, Wu, Chaudhuri, Narasayya. *AI Meets AI: Leveraging Query Executions to Improve Index Recommendations* | SIGMOD 2019 | Closest prior work: an ML classifier that compares plan costs across index configurations | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Closest prior work; it is why QueryCompass is not claimed as new. Its regression finding motivates the verifier |
| 2 | Leis, Gubichev, Mirchev, Boncz, Kemper, Neumann. *How Good Are Query Optimizers, Really?* | PVLDB 9(3), 2015 | Join Order Benchmark; cardinality errors dominate optimizer mistakes | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Why what-if estimates can be wrong; motivates RQ1 and the skewed, correlated synthetic workload |
| 3 | Shi, Cong, Li. *Learned Index Benefits: Machine Learning Based Index Performance Estimation* | PVLDB 15(13), 2022 | End-to-end learned benefit estimator with transfer learning | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Prior learned benefit estimator; compare its transfer setting with the cross-workload split |
| 4 | Kossmann, Halfpap, Jankrift, Schlosser. *Magic mirror in my hand, which is the best in the land?* | PVLDB 13(11), 2020 | Compares eight index selection algorithms on TPC-H, TPC-DS and JOB with HypoPG on PostgreSQL | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Reference for the what-if baseline and for how selection algorithms are evaluated |
| 5 | Zhou, Lin, Zhou, Li. *Breaking It Down: An In-depth Study of Index Advisors* | PVLDB 17(10), 2024 | Decomposes advisors into building blocks; evaluates 17 methods | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Evaluation design; tempers expectations of learning-based advisors |
| 6 | Das, Grbic, Ilic, Jovandic, Jovanovic, Narasayya, Radulovic, Stikic, Xu, Chaudhuri. *Automatically Indexing Millions of Databases in Microsoft Azure SQL Database* | SIGMOD 2019 | Industrial architecture, including validating that implemented indexes do not hurt queries | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Template for the verification stage |
| 7 | Hilprecht, Binnig. *Zero-Shot Cost Models for Out-of-the-box Learned Cost Prediction* | PVLDB 15(11), 2022 | Cross-database generalization | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Informs the cross-workload split and the scale-free features |
| 8 | Chen, Wu, Jing, He, Zhang, Wang. *RIB: Robust Learning-based Index Benefit Estimation* | PACMMOD (SIGMOD 2026) 4(1) | Noisy labels and quantile prediction | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Relevant to timing noise in labels and to the uncertainty choice (ensemble rather than quantile) |
| 9 | Kossmann, Kastius, Schlosser. *SWIRL: Selection of Workload-aware Indexes using Reinforcement Learning* | EDBT 2022 | RL advisor from the literature (not built here) | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Context for the non-goal "no RL advisor" |
| 10 | Wang, Wu, Narasayya, Chaudhuri. *Evaluating the Practical Effectiveness of LLM-Driven Index Tuning with Microsoft Database Tuning Advisor* | arXiv:2603.09181, 2026 | Evaluates on actual execution time, not estimated cost | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Supports measuring real latency for labels and end-to-end results |
| 11 | Halfpap, Kossmann, Schlosser, Markl. *Looking Deeply into the Magic Mirror: An Interactive Analysis of Database Index Selection Approaches* | PVLDB 17(12), 2024 | Demo of the evaluation platform | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Companion to paper 4; ideas for presenting comparisons |
| 12 | Wang et al. *Are We Ready For Learned Cardinality Estimation?* | PVLDB 2021 (**confirm authors and pages**) | Why cardinality estimation matters for the features | [READ] | [READ] | [READ] | [READ] | [READ] | [READ] | Background for the selectivity features and their limits |

## Gap statement (draft)

Learned estimation of index benefit is an established research area. Ding et al. (2019) train a classifier on executed plans to decide which of two index configurations is cheaper, Shi et al. (2022) build an end-to-end learned benefit estimator, and RIB (2026) addresses noisy training labels. QueryCompass does not propose a new estimator. The gap it addresses is practical and methodological:

1. **Availability.** Open-source PostgreSQL advisors rely on the planner's own what-if estimates (HypoPG). Learned alternatives are rarely available as reproducible PostgreSQL-native systems whose data lives in a documented relational schema.
2. **Evaluation on unseen workloads.** Learned estimators are often evaluated on held-out queries of the workload they were trained on. QueryCompass reports only a cross-workload split, trained on one workload and tested on a different schema, in both directions. Its labels are measured latency, not estimated cost.
3. **Safety.** A wrong prediction can reach production as a regressing index (Ding et al. 2019; the Azure system validates indexes for this reason, Das et al. 2019). QueryCompass adds a confidence gate and verification on a database clone, and reports the regression rate with and without it.
4. **Honest reporting.** It states where the learned model does not beat the what-if baseline (`docs/results/error_analysis.md`).

Check this draft against your notes once the `[READ]` columns are filled: each claim about another paper must be supported by the row for that paper.
