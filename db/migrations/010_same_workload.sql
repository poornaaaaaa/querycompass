-- 010: the database enforces the same-workload rule.
-- A row that pairs a query with a candidate index (experiment, plan_capture, baseline_score)
-- must take both from the same workload. Until now only the code and tests guaranteed it.
--
-- A trigger is used instead of a copied workload_id column: a copy on these tables would be a
-- transitive dependency (candidate_id -> workload_id) and break 3NF (docs/er_diagram.md).
-- Two parts:
--   1. inserting or re-pointing a pair row checks both workloads;
--   2. moving a query or a candidate to another workload is refused if a pair row would then
--      mix workloads.
-- Rows with a NULL query_id or candidate_id (a baseline plan, a workload-level ranking) pair
-- nothing and are not checked. A missing query or candidate is left to the foreign keys.
-- Violations raise check_violation (SQLSTATE 23514).

-- Refuse to apply if stored rows already break the rule; then nothing changes.
DO $$
DECLARE
    bad bigint;
BEGIN
    SELECT count(*) INTO bad FROM (
        SELECT q.workload_id AS qw, c.workload_id AS cw
        FROM qc.experiment x
        JOIN qc.query q USING (query_id) JOIN qc.candidate_index c USING (candidate_id)
        UNION ALL
        SELECT q.workload_id, c.workload_id
        FROM qc.plan_capture x
        JOIN qc.query q USING (query_id) JOIN qc.candidate_index c USING (candidate_id)
        UNION ALL
        SELECT q.workload_id, c.workload_id
        FROM qc.baseline_score x
        JOIN qc.query q USING (query_id) JOIN qc.candidate_index c USING (candidate_id)
    ) pairs
    WHERE qw <> cw;
    IF bad > 0 THEN
        RAISE EXCEPTION '% stored rows pair a query and a candidate from different workloads', bad
            USING ERRCODE = 'check_violation';
    END IF;
END
$$;

CREATE FUNCTION qc.check_pair_same_workload() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    query_workload     integer;
    candidate_workload integer;
BEGIN
    IF NEW.query_id IS NULL OR NEW.candidate_id IS NULL THEN
        RETURN NEW;
    END IF;
    SELECT workload_id INTO query_workload FROM qc.query WHERE query_id = NEW.query_id;
    SELECT workload_id INTO candidate_workload
        FROM qc.candidate_index WHERE candidate_id = NEW.candidate_id;
    IF query_workload <> candidate_workload THEN
        RAISE EXCEPTION '%: query % is in workload %, candidate % in workload %',
            TG_TABLE_NAME, NEW.query_id, query_workload, NEW.candidate_id, candidate_workload
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END
$$;

CREATE TRIGGER experiment_same_workload
    BEFORE INSERT OR UPDATE OF query_id, candidate_id ON qc.experiment
    FOR EACH ROW EXECUTE FUNCTION qc.check_pair_same_workload();

CREATE TRIGGER plan_capture_same_workload
    BEFORE INSERT OR UPDATE OF query_id, candidate_id ON qc.plan_capture
    FOR EACH ROW EXECUTE FUNCTION qc.check_pair_same_workload();

CREATE TRIGGER baseline_score_same_workload
    BEFORE INSERT OR UPDATE OF query_id, candidate_id ON qc.baseline_score
    FOR EACH ROW EXECUTE FUNCTION qc.check_pair_same_workload();

CREATE FUNCTION qc.check_workload_move() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
    mixed boolean;
BEGIN
    IF TG_TABLE_NAME = 'query' THEN
        SELECT EXISTS (
            SELECT 1 FROM qc.experiment x JOIN qc.candidate_index c USING (candidate_id)
            WHERE x.query_id = NEW.query_id AND c.workload_id <> NEW.workload_id
            UNION ALL
            SELECT 1 FROM qc.plan_capture x JOIN qc.candidate_index c USING (candidate_id)
            WHERE x.query_id = NEW.query_id AND c.workload_id <> NEW.workload_id
            UNION ALL
            SELECT 1 FROM qc.baseline_score x JOIN qc.candidate_index c USING (candidate_id)
            WHERE x.query_id = NEW.query_id AND c.workload_id <> NEW.workload_id
        ) INTO mixed;
    ELSE
        SELECT EXISTS (
            SELECT 1 FROM qc.experiment x JOIN qc.query q USING (query_id)
            WHERE x.candidate_id = NEW.candidate_id AND q.workload_id <> NEW.workload_id
            UNION ALL
            SELECT 1 FROM qc.plan_capture x JOIN qc.query q USING (query_id)
            WHERE x.candidate_id = NEW.candidate_id AND q.workload_id <> NEW.workload_id
            UNION ALL
            SELECT 1 FROM qc.baseline_score x JOIN qc.query q USING (query_id)
            WHERE x.candidate_id = NEW.candidate_id AND q.workload_id <> NEW.workload_id
        ) INTO mixed;
    END IF;
    IF mixed THEN
        RAISE EXCEPTION '%: moving this row to workload % would pair it across workloads',
            TG_TABLE_NAME, NEW.workload_id
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END
$$;

CREATE TRIGGER query_workload_move
    BEFORE UPDATE OF workload_id ON qc.query
    FOR EACH ROW WHEN (OLD.workload_id IS DISTINCT FROM NEW.workload_id)
    EXECUTE FUNCTION qc.check_workload_move();

CREATE TRIGGER candidate_index_workload_move
    BEFORE UPDATE OF workload_id ON qc.candidate_index
    FOR EACH ROW WHEN (OLD.workload_id IS DISTINCT FROM NEW.workload_id)
    EXECUTE FUNCTION qc.check_workload_move();
