-- 006: model_version.
-- One trained model. trained_on_workload_id records which workload it saw during training,
-- which is what the cross-workload evaluation needs to check. Evaluation results are not
-- stored here: numbers in reports come from saved result files.

CREATE TABLE qc.model_version (
    model_version_id    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    algorithm           text        NOT NULL CHECK (btrim(algorithm) <> ''),
    version_tag         text        NOT NULL CHECK (btrim(version_tag) <> ''),
    trained_on_workload_id integer  NOT NULL REFERENCES qc.workload (workload_id) ON DELETE RESTRICT,
    seed                integer     NOT NULL,
    feature_names       jsonb       NOT NULL CHECK (jsonb_typeof(feature_names) = 'array'),
    hyperparameters     jsonb       NOT NULL DEFAULT '{}'::jsonb CHECK (jsonb_typeof(hyperparameters) = 'object'),
    artifact_path       text        NOT NULL CHECK (btrim(artifact_path) <> ''),
    trained_at          timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT model_version_tag_uq UNIQUE (algorithm, version_tag)
);

CREATE INDEX model_version_workload_ix ON qc.model_version (trained_on_workload_id);
