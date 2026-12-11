# Interview stories

Three stories from building QueryCompass, each in situation, task, action, result form. Every detail is in the repository or its history, so you can show the evidence when asked.

## 1. My model did not beat the baseline, and I said so

**Situation.** I trained a LightGBM ensemble to predict the measured speedup of candidate indexes, and expected it to beat PostgreSQL's own what-if estimates (HypoPG).
**Task.** Evaluate it honestly: train on one workload, test on a different schema, in both directions.
**Action.** I fixed the protocol before the runs (thresholds, seeds, split), compared the methods with paired bootstrap intervals over the same queries, and broke the errors down by query template.
**Result.** At scale factor 0.1 the model was slightly better in one direction and worse in the other. In the final run at scale factor 1 it was worse in both (Spearman 0.734 vs 0.785 and 0.566 vs 0.616), so the small win did not survive a change of scale. The analysis found one structural cause: composite indexes whose leading column has no predicate. What-if always gave them zero, and the model always gave them a large benefit. They helped a lot when the index covered every column the query read (9.97x in one template) and not at all otherwise. I reported this in the README instead of hiding it, and the verification stage became the main safety argument: it removed every measured regression of the affected queries. Evidence: `docs/results_sf1/error_analysis.md`.

## 2. Proving "one command from a fresh clone" found a real bug

**Situation.** The repository needed a one-command setup (`make up`) and CI, and I had to prove it works from scratch.
**Task.** Make the command safe and test it without touching my own development database.
**Action.** I wrote a bootstrap that refuses to run on a database holding other data. I tested that refusal against my real database first, then cloned the repository into a temporary folder with its own Docker volume and port, and ran it with an empty package cache. Running the pipeline end to end on a throwaway database also exercised the collector.
**Result.** The fresh clone came up in one command, and CI passed on its first run with every database test required to run. The end-to-end test exposed a bug that the unit tests had missed: pg_stat_statements stores `DATE '1998-04-23'` as `DATE $1`, which PostgreSQL cannot plan, so 9 of 22 collected queries had no plan. I rewrote those placeholders as `CAST($1 AS date)` and added a test against a real server. Evidence: `scripts/bootstrap.py`, `src/querycompass/collector/core.py`.

## 3. A chart that drew nothing, caught by screenshots

**Situation.** The dashboard's predicted-versus-verified chart rendered its axes but no points, and the smoke tests did not notice, because they check that the chart exists, not what it draws.
**Task.** Find why, and make sure it cannot come back silently.
**Action.** I took Playwright screenshots of every page at 1440 px in several rounds and looked at them. The cause was that the colour field of the points did not match the values in the scale's domain, so Vega drew nothing and raised no error. I fixed the encoding and wrote a test that every encoded value is in its scale domain. I checked that the test fails on the old code.
**Result.** The points render, and the same check covers every chart. A related lesson from the same rounds: Streamlit's `st.html` strips SVG, which I only saw in screenshots, so the status marks and the confidence gate are drawn with HTML and CSS. Evidence: `tests/test_ui_charts.py`, `docs/dashboard_brief.md` section 10.
