-- 001: workload and query.
-- A workload is one reproducible set of queries on one dataset at one scale factor.
-- Its settings are stored once here, not repeated on every query row (third normal form).
-- The schema qc and the table qc.schema_migrations are created by the migration runner.

CREATE TABLE qc.workload (
    workload_id    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name           text          NOT NULL CHECK (btrim(name) <> ''),
    pg_schema      text          NOT NULL DEFAULT 'public' CHECK (btrim(pg_schema) <> ''),
    scale_factor   numeric(8, 3) NOT NULL CHECK (scale_factor > 0),
    generator_seed integer       NOT NULL,
    description    text,
    created_at     timestamptz   NOT NULL DEFAULT now(),
    CONSTRAINT workload_name_scale_uq UNIQUE (name, scale_factor)
);

-- One row is one concrete SQL statement of a workload.
CREATE TABLE qc.query (
    query_id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    workload_id   integer     NOT NULL REFERENCES qc.workload (workload_id) ON DELETE RESTRICT,
    template_name text,
    pg_queryid    bigint,
    query_text    text        NOT NULL CHECK (btrim(query_text) <> ''),
    created_at    timestamptz NOT NULL DEFAULT now()
);

-- The same statement cannot be stored twice in one workload.
-- md5() keeps the index small even for long queries; it is computed, not stored.
CREATE UNIQUE INDEX query_workload_text_uq ON qc.query (workload_id, md5(query_text));

-- pg_stat_statements ids are unique inside a workload when they are present.
CREATE UNIQUE INDEX query_workload_pgqueryid_uq
    ON qc.query (workload_id, pg_queryid)
    WHERE pg_queryid IS NOT NULL;
