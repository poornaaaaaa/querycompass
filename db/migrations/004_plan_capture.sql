-- 004: plan_capture.
-- One stored EXPLAIN (FORMAT JSON) plan of a query.
--   baseline     : plan without the candidate (candidate_id is NULL)
--   hypothetical : plan with the candidate simulated by HypoPG
--   built        : plan with the candidate really built
-- Cost and row estimates are NOT copied into columns: they already live inside plan_json,
-- and the feature code reads them from there. The baseline plan is stored once per query
-- and shared by all candidates, instead of being copied into every experiment.

CREATE TABLE qc.plan_capture (
    plan_id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    query_id     bigint      NOT NULL REFERENCES qc.query (query_id) ON DELETE CASCADE,
    candidate_id integer     REFERENCES qc.candidate_index (candidate_id) ON DELETE CASCADE,
    plan_kind    text        NOT NULL CHECK (plan_kind IN ('baseline', 'hypothetical', 'built')),
    with_analyze boolean     NOT NULL,
    plan_json    jsonb       NOT NULL CHECK (jsonb_typeof(plan_json) = 'array'),
    captured_at  timestamptz NOT NULL DEFAULT now(),
    -- A baseline plan has no candidate; the other two kinds always have one.
    CONSTRAINT plan_capture_kind_matches_candidate
        CHECK ((plan_kind = 'baseline') = (candidate_id IS NULL)),
    -- NULLS NOT DISTINCT makes two baseline rows of the same query count as duplicates.
    CONSTRAINT plan_capture_once_uq
        UNIQUE NULLS NOT DISTINCT (query_id, candidate_id, plan_kind, with_analyze)
);

CREATE INDEX plan_capture_candidate_ix ON qc.plan_capture (candidate_id);
