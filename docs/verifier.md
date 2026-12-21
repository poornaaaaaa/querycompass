# Verifier

Code: `src/querycompass/verifier/` (the package, like `features/` and `model/`). Run: `uv run python scripts/verify.py --workload-a <A> --workload-b <B> --statement-timeout-s 60`. Recommendations stay advisory: indexes are only ever built on a clone.

## What happens to one recommended set
1. **Confidence gate.** Each index gets a confidence between 0 and 1. Below the threshold (default **0.80**) it is rejected; if nothing is left, no clone is made.
2. **Clone.** `CREATE DATABASE qc_clone_<random> TEMPLATE <source>`. PostgreSQL only copies a database nothing else is connected to, so the source must be idle; if another session is attached the verifier refuses and says how many (it never ends anyone's connection). Only databases it created (`qc_clone_` prefix) are dropped, always, also after an error.
3. **Measure on the clone only.** The affected queries (those some surviving index applies to) are timed without the set and then with it built (`ANALYZE` after the build), with the protocol's method: one discarded warm-up run, then 5 timed runs (11 with `--repeats 11`, as in the final run), median; parallel query off.
4. **Regression gate.** A query *regressed* if its median is more than the tolerance (default **10%**, the protocol's threshold) slower **and** every timed run with the set is slower than every run without it (so noise on tiny queries is not a regression). For each regressed query the indexes its plan used are rejected (all applicable ones if the plan used none, or the run timed out); the set is dropped and measured again without them, until no query regresses.
5. **Compare measured with predicted.** Per query (best predicted index vs measured speedup) and per set (cost-weighted predicted vs measured total speedup): mean absolute log error, share of queries where the direction (faster or slower) agrees, Spearman.
6. **Rollback check.** Every shown index's rollback script is run on the clone and the clone's index list must be what it was before.
7. **Drop the clone.**

An index is *shown* (`status = 'verified'`) only if it passed both gates; otherwise `rejected`, with the reason.

## Confidence
Per (query, index) pair: `P(not slower than tolerance) = Phi((mean + log(1+tol)) / sqrt(spread^2 + rmse^2))`, where `mean` is the ensemble's predicted log-speedup, `spread` the ensemble standard deviation, and `rmse` the cross-validated error of log-speedup **on the training workload** (`model.train.cv_rmse`, no test data). The index confidence is the plan-cost-weighted mean over the queries it applies to: the expected share of its workload that stays within tolerance.

- The ensemble spread alone is a poor error bar (it measures disagreement, not error), which is why the training-workload residual is added.
- The normal-error assumption is a modelling choice, not a measured fact. Whether the confidence is calibrated on the *held-out* workload is checked, not assumed: `docs/results/verifier_confidence_gate.csv` shows, for several thresholds, how many candidates pass and how many of those regress a query in the single-index labels.
- **The threshold 0.80 and tolerance 10% were fixed before looking at any held-out result and were not tuned.**

## What it stores
- `qc.recommendation`: per recommended index a `learned` row (`proposed`, with confidence) and a `learned_verified` row (`verified` or `rejected`, with the measured speedup). Score is the predicted speedup.
- `data/recommendations/<workload>/rollback_rec<id>.sql` for **every** recommendation row: `DROP INDEX CONCURRENTLY IF EXISTS "<schema>"."qc_rec_<candidate_id>";` plus a comment with the matching `CREATE INDEX CONCURRENTLY`. It must run outside a transaction block (psql `-f`).
- `docs/results/verifier_*.csv` and the `lightgbm_ensemble_verified` rows of `results.csv`.

## Limits
- The verifier measures the *workload's* queries. A query the workload does not contain can still regress; no tool can promise otherwise.
- Only affected queries are timed; `ANALYZE` after a build can change plans of other queries on the same table, which are not measured.
- A clone shares the machine's cache and settings, so its timings are comparable to the dev database but not to production.
- With 5 runs per query (11 in the final run) a real slowdown close to the tolerance can pass (the separation rule trades missed small regressions for fewer false alarms).
- Index interactions are handled only through the measured set (the whole surviving set is built together), not modelled by the verifier. With `--selector interaction_greedy` the proposed set itself comes from a selector that counts only the best chosen index per query and table.
