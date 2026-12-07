-- 003: candidate_index and its columns.
-- A candidate is a possible B-tree index on one table of one workload.
-- The ordered column list is a child table, not an array, so every value is atomic
-- (first normal form). size_bytes and build_time_ms stay empty until the index is built.

CREATE TABLE qc.candidate_index (
    candidate_id  integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    workload_id   integer     NOT NULL REFERENCES qc.workload (workload_id) ON DELETE CASCADE,
    table_name    text        NOT NULL CHECK (btrim(table_name) <> ''),
    size_bytes    bigint CHECK (size_bytes > 0),
    build_time_ms double precision CHECK (build_time_ms >= 0),
    created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX candidate_index_workload_ix ON qc.candidate_index (workload_id);

-- Weak entity of candidate_index: position 1 is the leading column of the index.
CREATE TABLE qc.candidate_index_column (
    candidate_id integer  NOT NULL REFERENCES qc.candidate_index (candidate_id) ON DELETE CASCADE,
    position     smallint NOT NULL CHECK (position >= 1),
    column_name  text     NOT NULL CHECK (btrim(column_name) <> ''),
    PRIMARY KEY (candidate_id, position),
    CONSTRAINT candidate_column_once_uq UNIQUE (candidate_id, column_name)
);
