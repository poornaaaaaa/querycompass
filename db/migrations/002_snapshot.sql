-- 002: snapshot, a weak entity of query.
-- A snapshot is one reading of the pg_stat_statements counters for one query.
-- It has no meaning without its query, so its key is (query_id, snapshot_no)
-- and deleting a query deletes its snapshots.
-- mean_exec_time is NOT stored: it is total_exec_time_ms / calls, so storing it would
-- repeat information (a derived column).

CREATE TABLE qc.snapshot (
    query_id           bigint           NOT NULL REFERENCES qc.query (query_id) ON DELETE CASCADE,
    snapshot_no        integer          NOT NULL CHECK (snapshot_no >= 1),
    captured_at        timestamptz      NOT NULL DEFAULT now(),
    calls              bigint           NOT NULL CHECK (calls >= 0),
    total_exec_time_ms double precision NOT NULL CHECK (total_exec_time_ms >= 0),
    rows_returned      bigint           NOT NULL CHECK (rows_returned >= 0),
    shared_blks_hit    bigint           NOT NULL CHECK (shared_blks_hit >= 0),
    shared_blks_read   bigint           NOT NULL CHECK (shared_blks_read >= 0),
    PRIMARY KEY (query_id, snapshot_no)
);
