-- 009: model_version.metrics.
-- The evaluation of a learned model on its held-out workload (Spearman, precision@k for the model
-- and both baselines, the uncertainty summary, the cross-validation choice) is stored next to the
-- model that produced it. This supersedes the note in 006 that results are not kept here: the same
-- numbers are also written to the results file at artifact_path, and a report may quote either.
-- Baseline rows (hypopg_whatif, column_frequency) leave it empty.

ALTER TABLE qc.model_version
    ADD COLUMN metrics jsonb NOT NULL DEFAULT '{}'::jsonb
    CHECK (jsonb_typeof(metrics) = 'object');
