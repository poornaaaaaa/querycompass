-- 005: experiment, the associative entity between query and candidate_index.
-- One experiment = one query measured without and with one really built candidate.
-- A query can be tested with many candidates and a candidate helps many queries (many-to-many),
-- so the pair gets its own table, and the measurements belong to the pair.
-- run_no lets the same pair be measured again (for example to estimate timing noise).
-- The label speedup is NOT stored: it is median_ms_without / median_ms_with, so it is
-- computed in the view qc.experiment_label.
-- A failed experiment (timeout or error) is kept, with its measurements left empty.
--
-- Rule not enforced here: the query and the candidate must belong to the same workload.
-- The label generator guarantees it and tests check it.

CREATE TABLE qc.experiment (
    experiment_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    query_id             bigint      NOT NULL REFERENCES qc.query (query_id) ON DELETE CASCADE,
    candidate_id         integer     NOT NULL REFERENCES qc.candidate_index (candidate_id) ON DELETE CASCADE,
    run_no               integer     NOT NULL DEFAULT 1 CHECK (run_no >= 1),
    status               text        NOT NULL CHECK (status IN ('ok', 'timeout', 'error')),
    repeats              smallint    NOT NULL CHECK (repeats >= 1),
    seed                 integer     NOT NULL,
    median_ms_without    double precision CHECK (median_ms_without > 0),
    median_ms_with       double precision CHECK (median_ms_with > 0),
    shared_hit_without   bigint CHECK (shared_hit_without >= 0),
    shared_read_without  bigint CHECK (shared_read_without >= 0),
    shared_hit_with      bigint CHECK (shared_hit_with >= 0),
    shared_read_with     bigint CHECK (shared_read_with >= 0),
    measured_at          timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT experiment_run_uq UNIQUE (query_id, candidate_id, run_no),
    CONSTRAINT experiment_ok_has_measurements CHECK (
        status <> 'ok' OR (
            median_ms_without IS NOT NULL AND median_ms_with IS NOT NULL
            AND shared_hit_without IS NOT NULL AND shared_read_without IS NOT NULL
            AND shared_hit_with IS NOT NULL AND shared_read_with IS NOT NULL
        )
    )
);

CREATE INDEX experiment_candidate_ix ON qc.experiment (candidate_id);

-- The two training targets from the evaluation protocol, computed from stored measurements.
CREATE VIEW qc.experiment_label AS
SELECT
    experiment_id,
    query_id,
    candidate_id,
    run_no,
    median_ms_without / median_ms_with                        AS speedup,
    shared_hit_without + shared_read_without                  AS buffers_without,
    shared_hit_with + shared_read_with                        AS buffers_with
FROM qc.experiment
WHERE status = 'ok';
