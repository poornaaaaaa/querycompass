# Secondary analysis: the interaction-aware selector at SF 1

Run on 11 to 12 Dec 2026 against `querycompass_sf1`, with `--selector interaction_greedy`, 11 repeats and seed 42. The headline results (rank-fill selector, the frozen protocol) are one folder up. This selector was added after the SF 0.1 results had been seen, so it is a secondary analysis that was not fixed in advance. The ranking metrics are the same as in the main run, because only the choice of sets changes.

## Read this first

- **Only the TPC-H → synthetic direction (test workload: synthetic) is usable.**
- **The synthetic → TPC-H direction (test workload: TPC-H) is not.**
  - At SF 1 the TPC-H end-to-end timings are unstable: a query's no-index time varies by about 2x between sets (see `../error_analysis.md`, section 6b). The what-if set at 10% is identical under both selectors, and it measured 1.16x here against 1.81x in the main run.
  - In this run, 15 TPC-H query timings failed (statement timeouts), some right after the Mac went to sleep.
  - One verifier measurement was disturbed. At 10% the verifier showed no index at all, so that set was the empty set. It still measured 156 of 300 queries more than 10% slower, where the no-index control had 4.
- **No recommendations were stored.** With this selector the verifier only writes these result files; `qc.recommendation` and the rollback scripts are untouched. This was checked: the latest recommendation row is still from 11 Dec, and no rollback script changed.

## Test workload synthetic: interaction_greedy against rank fill

From `results.csv` here and `../results.csv`:

| Method | Budget | Indexes (greedy / rank fill) | Workload speedup (greedy / rank fill) | Write overhead (greedy / rank fill) |
|---|---|---:|---:|---:|
| No index (control) | none | 0 / 0 | 0.99 / 1.01 | |
| What-if (HypoPG) | 10% | 2 / 3 | 1.28 / 1.25 | +29.1% / +35.5% |
| Column frequency | 10% | 3 / 7 | 1.24 / 1.24 | +25.7% / +35.7% |
| LightGBM ensemble | 10% | 3 / 3 | 1.26 / 1.25 | +26.4% / +35.5% |
| LightGBM, no what-if features | 10% | 6 / 7 | 1.25 / 1.21 | +37.7% / +36.2% |
| LightGBM + verifier | 10% | 1 / 1 (same set) | 1.27 / 1.27 | |
| What-if (HypoPG) | 25% | 4 / 6 | 1.29 / 1.27 | +57.4% / +63.8% |
| Column frequency | 25% | 5 / 11 | 1.60 / 1.47 | +49.9% / +74.1% |
| LightGBM ensemble | 25% | 8 / 6 | 1.70 / 1.54 | +65.1% / +67.8% |
| LightGBM, no what-if features | 25% | 6 / 6 (same set) | 1.55 / 1.62 | |
| LightGBM + verifier | 25% | 4 / 5 | 1.57 / 1.27 | +44.6% / +60.7% |

- **Speed.** The greedy set is as fast as or faster than the rank-fill set for every method. The gains at 10% are small, about the size of the 2% gap between the two no-index controls.
- **Larger gains at 25%:** column frequency 1.60x vs 1.47x, the learned model 1.70x vs 1.54x, and the verified learned set 1.57x vs 1.27x.
- **Two measurement checks.** The two identical sets measured 1.27 / 1.27 and 1.55 / 1.62, a difference of up to 4%.
- **Write overhead.** The greedy usually picks fewer indexes, so its write overhead is mostly lower.
- **Regressions.** No affected query was more than 10% slower in any greedy set, with one exception: the no-what-if set at 25% had 2 of 240. It is the same set as under rank fill, where it measured 0, so this is measurement noise.

The test-workload-TPC-H rows are in `results.csv` as measured; for the reasons above they are not compared here.
