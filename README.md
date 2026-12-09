# QueryCompass

An index advisor for PostgreSQL. It compares a HypoPG what-if baseline, a column-frequency heuristic and a LightGBM model that predicts measured speedup, then verifies recommendations on a database clone before showing them. Recommendations are advisory: nothing is applied outside a clone or the dev database.

Related work exists (Ding 2019, Shi 2022, RIB 2026); this project does not claim to be new or first. The plan is in `docs/project_plan.md`.

## Dashboard

A Streamlit app that reads the `qc` metadata schema and shows what the pipeline stored.

```
docker compose up -d                              # the database
uv run streamlit run src/querycompass/ui/app.py   # the dashboard, then open http://localhost:8501
```

The dashboard only reads: it uses a read-only connection (`default_transaction_read_only=on`) and every query is in `src/querycompass/ui/data.py`. To point it at another database set `QC_DBNAME` (default `querycompass`). The password comes from `.env`, like every other script.

| Page | What it shows | Data comes from |
|---|---|---|
| Workload | Query count, total time, slowest query, then one row per query (calls, mean latency, share of total time) with the formatted SQL and the latest plan summary of the selected row | `uv run python -m querycompass.collector` (snapshots and baseline plans) |
| Plan diff | One recommended index: its `CREATE INDEX` statement, size, estimated cost and measured latency before and after, and the plan before and after as node cards with the changed nodes highlighted | `uv run python -m querycompass.labels` (plans, measurements) and `scripts/verify.py` (recommendations) |
| Predicted vs verified | Each recommendation as Passed, Held back or Regressed, placed on the confidence scale against the verifier's threshold, plus predicted against verified speedup with the worst miss marked | `uv run python scripts/verify.py` |

A page whose data is missing says which step produces it. A workload with no snapshots shows no Workload table; the snapshots for the two stored workloads have not been collected yet.

![Predicted vs verified page](docs/screenshots/predicted-vs-verified.png)

This screenshot is from the real database after the first verifier run (a `lightgbm_ensemble` model trained on the other workload, verifier defaults: confidence threshold 0.80, tolerance 10%). **Retake it after the final run and before tagging v0.1.0:**
`uv run python scripts/ui_screenshots.py --source real --pages verified --height 1640 --out docs/screenshots`
then rename `verified.png` to `predicted-vs-verified.png`.

How the three statuses are derived (the database stores only `verified` or `rejected`): Passed is `verified`; Held back is `rejected` with no measured speedup (it never reached the clone); Regressed is `rejected` with a measured speedup (a query got more than the tolerance slower on the clone, even if the index helps overall). The threshold line is the verifier's default, imported from `querycompass.verifier.verify`; if the stored confidences do not match a confidence-only gate at that value the page says "Threshold unverified" and draws no line.

Design tokens (colours, type scale, spacing) are in `src/querycompass/ui/theme.py` and repeated in `.streamlit/config.toml`; a test keeps the two in step. The fonts, Instrument Sans and Spline Sans Mono, are self-hosted in `src/querycompass/ui/static/fonts/` with their SIL OFL licences.

Tests: `uv run pytest tests/test_ui_*.py`. To look at the pages in a browser against a throwaway database with a few invented rows (never the real `qc`): `uv run python scripts/ui_screenshots.py --source fixture --out /some/folder`.
