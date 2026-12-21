# QueryCompass metadata schema (`qc`)

All tables live in the PostgreSQL schema `qc`, so they never mix with the TPC-H tables in `public`. They are created by the numbered files in `db/migrations/`, applied with `uv run python -m querycompass.migrate`. The runner also keeps `qc.schema_migrations` (file name, checksum, time applied); it is bookkeeping and not part of the diagram.

## ER diagram

Solid lines are identifying relationships (a weak entity cannot exist without its owner). Dotted lines are ordinary foreign keys.

```mermaid
erDiagram
    workload ||--o{ query : "contains"
    workload ||--o{ candidate_index : "has candidates"
    workload ||..o{ model_version : "trained on"
    query ||--o{ snapshot : "weak entity"
    candidate_index ||--|{ candidate_index_column : "weak entity"
    query ||..o{ plan_capture : "has plans"
    candidate_index |o..o{ plan_capture : "plan with candidate"
    query ||..o{ experiment : "measured in"
    candidate_index ||..o{ experiment : "measured in"
    candidate_index ||..o{ recommendation : "recommended as"
    model_version |o..o{ recommendation : "made by"
    model_version ||..o{ baseline_score : "produced by"
    candidate_index ||..o{ baseline_score : "scored"
    query |o..o{ baseline_score : "ranked for"

    workload {
        integer workload_id PK
        text name UK
        text pg_schema
        numeric scale_factor UK
        integer generator_seed
        text description
        timestamptz created_at
    }
    query {
        bigint query_id PK
        integer workload_id FK
        text template_name
        bigint pg_queryid
        text query_text
        timestamptz created_at
    }
    snapshot {
        bigint query_id PK, FK
        integer snapshot_no PK
        timestamptz captured_at
        bigint calls
        double total_exec_time_ms
        bigint rows_returned
        bigint shared_blks_hit
        bigint shared_blks_read
    }
    candidate_index {
        integer candidate_id PK
        integer workload_id FK
        text table_name
        bigint size_bytes
        double build_time_ms
        timestamptz created_at
    }
    candidate_index_column {
        integer candidate_id PK, FK
        smallint position PK
        text column_name UK
    }
    plan_capture {
        bigint plan_id PK
        bigint query_id FK
        integer candidate_id FK "NULL for baseline"
        text plan_kind "baseline, hypothetical, built"
        boolean with_analyze
        jsonb plan_json
        timestamptz captured_at
    }
    experiment {
        bigint experiment_id PK
        bigint query_id FK
        integer candidate_id FK
        integer run_no
        text status "ok, timeout, error"
        smallint repeats
        integer seed
        double median_ms_without
        double median_ms_with
        bigint shared_hit_without
        bigint shared_read_without
        bigint shared_hit_with
        bigint shared_read_with
        timestamptz measured_at
    }
    model_version {
        integer model_version_id PK
        text algorithm UK
        text version_tag UK
        integer trained_on_workload_id FK
        integer seed
        jsonb feature_names
        jsonb hyperparameters
        jsonb metrics "held-out evaluation, learned models only"
        text artifact_path
        timestamptz trained_at
    }
    recommendation {
        bigint recommendation_id PK
        integer candidate_id FK
        text method "whatif, heuristic, learned, learned_verified"
        integer model_version_id FK "NULL unless learned"
        bigint storage_budget_bytes
        integer rank_no
        double score
        double confidence
        text status "proposed, verified, rejected"
        double verified_speedup
        timestamptz created_at
    }
    baseline_score {
        bigint baseline_score_id PK
        integer model_version_id FK "which baseline run"
        bigint query_id FK "NULL = whole-workload ranking"
        integer candidate_id FK
        integer rank_no
        double score
    }
```

Not drawn: the view `qc.experiment_label`, which computes `speedup = median_ms_without / median_ms_with` and the buffer totals from `experiment`.

## Two entities added to your list, and why

- **workload.** The cross-workload split needs to know which workload a query belongs to. Its name, scale factor, seed and PostgreSQL schema are facts about the workload, not about each query, so they get their own table instead of being repeated on thousands of query rows.
- **candidate_index_column.** An index has an ordered list of columns. A list stored in one cell breaks first normal form, so each column is one row with its position.

## Normalization in simple words (how to defend it)

Third normal form (3NF) in one sentence: every non-key column is a fact about the key, the whole key, and nothing but the key.

1. **1NF, one fact per cell.** No lists in cells. Index columns are rows in `candidate_index_column`, not an array. The two `jsonb` columns for plan JSON and model settings are kept on purpose as stored documents: the database never searches inside them, and the feature code reads them as a whole.
2. **2NF, the whole key.** Only tables with a composite key can break it. `snapshot` has key (`query_id`, `snapshot_no`) and every column describes that one reading of the counters, not the query alone. `candidate_index_column` has key (`candidate_id`, `position`) and `column_name` depends on both.
3. **3NF, nothing but the key.** Examples where I stopped a column from depending on another non-key column:
   - Workload settings are in `workload`, not on `query`: `query_id -> workload_id -> scale_factor` would be a chain, and the chain is removed by the separate table.
   - `recommendation` and `experiment` carry no `workload_id`. It is reachable through `candidate_id`, so a copy could disagree with the original.
   - `plan_capture` has no cost or row-count columns. They are inside `plan_json`, and copies could drift from it.
4. **No derived columns.** `mean_exec_time` (total / calls) and `speedup` (without / with) are not stored. Stored copies can become inconsistent; the view computes them on demand.
5. **The associative entity.** Query and candidate are many-to-many: one query is tested with many candidates and one candidate helps many queries. `experiment` is the table for that pair, and the measurements describe the pair, so they sit there and nowhere else. `run_no` allows repeating a pair (for example to estimate timing noise).
6. **Weak entities.** A snapshot is meaningless without its query, so its key includes `query_id` and it is deleted with the query. The same holds for `candidate_index_column`.
7. **The baseline plan is stored once.** `plan_capture` with `plan_kind = 'baseline'` has no candidate and is shared by every experiment of that query, so it is not copied into each of them.
8. **Baseline rankings are one table, not a copy of `recommendation`.** `baseline_score` holds the ranked list of one baseline run: one row per (run, query, candidate), plus workload-level rows with `query_id` NULL. The run is a `model_version` row (a baseline trains nothing, but it is still a versioned method, so it uses the same table as the learned model). `recommendation` could not hold this: it has no `query_id`, and its CHECK says only learned methods may have a `model_version_id`. Cross-workload checks must look at learned algorithms only, because a baseline row's `trained_on_workload_id` just means "the workload it was run on". The hypothetical plans are in `plan_capture`, not copied here.

## Honest limits (say these before the examiner does)

- **Two column pairs in `experiment`** (`..._without` and `..._with`). Strictly, with and without are a repeating group; a child table `experiment_measurement(experiment_id, index_state, ...)` would remove it. I kept the pairs because there are always exactly two states and the label view stays a plain division with no join.
- **Same-workload rule.** The query and the candidate of one `experiment`, `plan_capture` or `baseline_score` row must belong to the same workload. Since migration `010_same_workload.sql` the database enforces it with triggers (a copied `workload_id` column would break 3NF): such a row is rejected if its query and candidate come from different workloads, and a query or candidate cannot be moved to another workload while it is paired. The migration refuses to apply if stored rows already break the rule.
- **`storage_budget_bytes` repeats on every recommendation of one run.** It describes the run, not the single recommendation. If runs need their own attributes later, add a `recommendation_run` table.
- **`score` has a different meaning per method** (cost reduction, frequency, predicted speedup). It is only compared inside one method.
- **Constraints are checked by PostgreSQL only after the migrations run on a real server.** See the test notes in the project history for what has and has not been run.
