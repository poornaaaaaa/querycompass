-- 008: baseline_score.
-- The ranked output of a baseline (HypoPG what-if, column-frequency heuristic).
-- One row = "in this run, this candidate had this score and this rank".
--   query_id NOT NULL : the ranking for one query (only candidates that apply to that query).
--   query_id NULL     : the ranking for the whole workload.
-- Which baseline produced a row is model_version_id. A baseline trains nothing, but it is still a
-- "method version", so each run is one model_version row (algorithm = hypopg_whatif or
-- column_frequency, trained_on_workload_id = the workload it ranked, feature_names = [],
-- artifact_path = the results file). The cross-workload checks must therefore only look at
-- learned algorithms.
-- Why not qc.recommendation: it has no query_id, and its CHECK forbids a model_version_id for
-- the whatif and heuristic methods. Recommendations (what to build under a budget) are made later by
-- the selector from these scores.
-- score: whatif = estimated cost reduction (planner cost units, cost without minus cost with, so a
-- negative value means the planner thinks the index makes the query dearer);
-- heuristic = number of workload queries whose predicates use the candidate's leading column.
-- The hypothetical plans themselves are in plan_capture (plan_kind = 'hypothetical'); the costs
-- are not copied here.

CREATE TABLE qc.baseline_score (
    baseline_score_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_version_id  integer          NOT NULL REFERENCES qc.model_version (model_version_id) ON DELETE CASCADE,
    query_id          bigint           REFERENCES qc.query (query_id) ON DELETE CASCADE,
    candidate_id      integer          NOT NULL REFERENCES qc.candidate_index (candidate_id) ON DELETE CASCADE,
    rank_no           integer          NOT NULL CHECK (rank_no >= 1),
    score             double precision NOT NULL,
    -- NULLS NOT DISTINCT: two workload-level rows (query_id NULL) for the same candidate or the
    -- same rank count as duplicates.
    CONSTRAINT baseline_score_candidate_uq UNIQUE NULLS NOT DISTINCT (model_version_id, query_id, candidate_id),
    CONSTRAINT baseline_score_rank_uq UNIQUE NULLS NOT DISTINCT (model_version_id, query_id, rank_no)
);

CREATE INDEX baseline_score_candidate_ix ON qc.baseline_score (candidate_id);
CREATE INDEX baseline_score_query_ix ON qc.baseline_score (query_id);
