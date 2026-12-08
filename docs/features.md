# Features

One row per (query, candidate index) pair. `uv run python -m querycompass.features --workload <name>` writes `data/features/<workload>.csv` (the `qc_*` database is only read). The code is in `src/querycompass/features/`; `FEATURE_NAMES` in `build.py` is the column order.

**Where the numbers come from**
- **Plan**: `EXPLAIN (FORMAT JSON)` of the query *without* the candidate, planned fresh under the protocol's session (workload schema, `max_parallel_workers_per_gather = 0`). Estimates only; no `ANALYZE`, so no measured time can leak into a feature. The plans stored by the candidate step are not used, because they were planned with parallel query on and their scan rows are per worker.
- **Stats**: `pg_class` (`relpages`, `reltuples`) and `pg_stats` (`n_distinct`, `correlation`, `null_frac`, most common values, histogram), read after `ANALYZE`.
- **Query roles**: how the query uses each index column (equality, range, join, group, order), from `candidates.extract`.
- **What-if**: the stored HypoPG baseline (`qc.baseline_score`, algorithm `hypopg_whatif`).

**Missing values** are empty cells (NaN), never filled: no statistics, no predicate on the column, or no such index column (a 1-column index has no `col2_*`). LightGBM handles them natively.

| feature | source | why it should help |
|---|---|---|
| `plan_total_cost` | plan, root node | A costly query has more to gain, and its absolute scale tells the model how big the stakes are. |
| `plan_est_rows` | plan, root node | A query that returns few rows can use an index to skip the rest; one that returns many cannot. |
| `plan_n_nodes` | plan | A rough measure of query complexity: in a big plan the one scan an index helps is a small part of the work. |
| `node_seq_scan` | plan | A sequential scan is the thing an index replaces. |
| `node_index_scan` | plan | The query already uses some index, so less is left to improve. |
| `node_index_only_scan` | plan | The query is already answered from an index alone. |
| `node_bitmap_scan` | plan | The planner already combines index lookups for this query. |
| `node_nested_loop` | plan | A nested loop repeats its inner scan for each outer row, so an index on the inner side can help a lot. |
| `node_hash_join` | plan | A hash join reads both inputs fully once, so an index on a join column matters less. |
| `node_merge_join` | plan | A merge join needs sorted input, which an index can provide. |
| `node_sort` | plan | A sort at the top could be removed by an index with the right column order. |
| `node_aggregate` | plan | Grouping can use an ordered index scan, but an aggregate also hides how big the scan below it is. |
| `node_limit` | plan | With LIMIT the query may stop early, which an ordered index serves well. |
| `table_scan_count` | plan | A table read more than once gives an index more chances to pay off. 0 means the candidate's table is not scanned. |
| `scan_rows_est` | plan, first scan of the table | How many rows the planner expects the scan to return; the fewer, the more an index can skip. |
| `scan_rows_frac` | plan, `reltuples` | The planner's own selectivity of the whole scan filter. Scale-free, so it transfers between workloads. |
| `scan_is_seq` | plan | 1 if the table is read sequentially today, which is when an index can replace the read. |
| `scan_cost_share` | plan | The share of the plan's cost spent on this scan: an upper limit on how much any index on this table can save. |
| `table_rows` | `pg_class.reltuples` | A big table has more to gain from an index; a small table is cheap to scan anyway. |
| `table_pages` | `pg_class.relpages` | The disk size of the scan an index would avoid; it drives I/O cost. |
| `n_index_cols` | candidate | A wider index narrows more but is larger and costs more to maintain. |
| `col1_n_distinct` | `pg_stats` | A leading column with many distinct values picks out few rows. |
| `col2_n_distinct` | `pg_stats` | The same for the second column of a composite index. |
| `col3_n_distinct` | `pg_stats` | The same for the third column. |
| `col1_abs_correlation` | `pg_stats.correlation` | Near 1, table order follows the column, so an index scan reads few pages; near 0, each row is a random page. |
| `col2_abs_correlation` | `pg_stats.correlation` | The same for the second column. |
| `col3_abs_correlation` | `pg_stats.correlation` | The same for the third column. |
| `lead_null_frac` | `pg_stats.null_frac` | Nulls are rarely matched by predicates, so they shrink the useful part of the index. |
| `lead_distinct_frac` | `pg_stats`, `reltuples` | Distinct values as a share of the rows: how close the leading column is to a key. Scale-free. |
| `lead_pred_selectivity` | `pg_stats` + plan predicates | The share of rows the leading column's predicate keeps, i.e. how much of the table the index can skip. |
| `index_pred_selectivity` | `pg_stats` + plan predicates | The same for all index columns that have a predicate, multiplied as if independent (the planner's own assumption, wrong for correlated columns). |
| `n_index_cols_with_pred` | `pg_stats` + plan predicates | How many index columns the query actually filters on; the rest only add size. |
| `leading_is_eq` | query roles | A B-tree is searched from its first column; an equality there is the best case. |
| `leading_is_range` | query roles | A range on the leading column still uses the index, but stops later columns narrowing the search. |
| `leading_is_join` | query roles | A join column leading the index serves nested-loop lookups. |
| `prefix_eq_len` | query roles | The number of leading index columns that all have an equality: the part of the key the search can really use. |
| `whatif_benefit` | HypoPG baseline | The optimizer's own estimate of the cost saved; a strong starting point that the model learns to correct. |
| `whatif_benefit_ratio` | HypoPG baseline, plan | The same as a share of the query's cost; scale-free, so it holds across workloads. |

## Limits to repeat in the report

- Selectivity is estimated from the same statistics the planner uses, so where the planner is wrong (correlated or skewed columns) these features are wrong in the same way. That is the case the model is meant to learn from the what-if benefit and the correlation features.
- Column selectivities are multiplied as independent. Range estimates need a numeric or date column; text ranges are left empty.
- Only the first scan of a table is read; `scan_rows_est` is rows per execution, so the inner side of a nested loop counts one loop.
- Statistics change a little each time `ANALYZE` samples a big table (the label run runs `ANALYZE` after every index build), so build the table once, right after the labels, and keep that file.
- No feature uses a measured time or buffer count. Labels are joined on (`query_id`, `candidate_id`) later, in the model step.
