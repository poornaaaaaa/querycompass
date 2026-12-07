-- 007: recommendation.
-- One advisory suggestion: "build this candidate", made by one method.
-- The workload is NOT repeated here: it is reached through candidate_id (no copied column).
-- Recommendations are advisory; nothing here applies an index.
--   score        : what the method predicts (estimated cost reduction, column frequency,
--                  or predicted speedup for the learned model); read it together with method.
--   confidence   : only for model-based methods, between 0 and 1.
--   verified_speedup : measured on a database clone by the verifier.

CREATE TABLE qc.recommendation (
    recommendation_id    bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    candidate_id         integer     NOT NULL REFERENCES qc.candidate_index (candidate_id) ON DELETE CASCADE,
    method               text        NOT NULL
        CHECK (method IN ('whatif', 'heuristic', 'learned', 'learned_verified')),
    model_version_id     integer     REFERENCES qc.model_version (model_version_id) ON DELETE RESTRICT,
    storage_budget_bytes bigint      NOT NULL CHECK (storage_budget_bytes > 0),
    rank_no              integer     NOT NULL CHECK (rank_no >= 1),
    score                double precision NOT NULL,
    confidence           double precision CHECK (confidence BETWEEN 0 AND 1),
    status               text        NOT NULL DEFAULT 'proposed'
        CHECK (status IN ('proposed', 'verified', 'rejected')),
    verified_speedup     double precision CHECK (verified_speedup > 0),
    created_at           timestamptz NOT NULL DEFAULT now(),
    -- Learned methods need the model that made them; the other methods have none.
    CONSTRAINT recommendation_model_matches_method
        CHECK ((method IN ('learned', 'learned_verified')) = (model_version_id IS NOT NULL)),
    CONSTRAINT recommendation_confidence_needs_model
        CHECK (confidence IS NULL OR model_version_id IS NOT NULL),
    CONSTRAINT recommendation_verified_has_speedup
        CHECK (status <> 'verified' OR verified_speedup IS NOT NULL),
    CONSTRAINT recommendation_once_uq
        UNIQUE NULLS NOT DISTINCT (candidate_id, method, model_version_id, storage_budget_bytes)
);
