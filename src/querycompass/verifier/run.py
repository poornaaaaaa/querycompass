"""Run the verifier for one cross-workload direction and measure what it changes.

Order (the source database must be idle while it is cloned, so connections are opened and closed
around the clone, never held across it):
  1. connect, train the learned model on the other workload (evaluation.run.prepare_direction),
     read sizes and choose the learned method's index set for each storage budget; disconnect;
  2. per budget: verify the set on a clone (verify.verify_set); the clone is dropped afterwards;
  3. connect again: store the recommendations and rollback scripts, then BUILD the shown set on the
     real dev database and time the whole workload and the write batches, exactly as the other methods
     in results.csv are measured, so "learned" and "learned + verifier" can be compared.
The confidence threshold and tolerance are fixed in advance (verify.py) and are not tuned on the
held-out workload.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from querycompass.evaluation import endtoend, overhead, regression, selection
from querycompass.evaluation.run import (
    LEARNED,
    MB,
    Direction,
    choose_set,
    describe,
    prepare_direction,
)
from querycompass.evaluation.session import timing_session
from querycompass.features.build import FEATURE_NAMES
from querycompass.labels.run import Settings
from querycompass.migrate import connection_kwargs
from querycompass.model import metrics
from querycompass.model.data import FEATURES_DIR
from querycompass.verifier import confidence as conf
from querycompass.verifier import store
from querycompass.verifier.verify import (
    CONFIDENCE_THRESHOLD,
    TOLERANCE,
    Proposal,
    Verification,
    verify_set,
)

log = logging.getLogger(__name__)
VERIFIED = f"{LEARNED}_verified"  # the method name in results.csv: learned + verifier
COST_AT = FEATURE_NAMES.index("plan_total_cost")
SENSITIVITY = (0.5, 0.7, 0.8, 0.9, 0.95)


@dataclass
class Outcome:
    rows: list[dict] = field(
        default_factory=list
    )  # results.csv rows (method = VERIFIED)
    verdicts: list[dict] = field(default_factory=list)
    comparison: list[dict] = field(default_factory=list)
    summaries: list[dict] = field(default_factory=list)
    sensitivity: list[dict] = field(default_factory=list)
    stored: list[dict] = field(default_factory=list)


def build_proposals(d: Direction, candidate_ids: list[int]) -> list[Proposal]:
    """The learned model's predictions for every query a candidate applies to."""
    by_id = {c.candidate_id: c for c in d.workload.candidates}
    t = d.test
    out = []
    for cid in candidate_ids:
        rows = [i for i in range(len(t)) if int(t.candidate_ids[i]) == cid]
        out.append(
            Proposal(
                by_id[cid],
                {
                    int(t.query_ids[i]): (
                        float(d.scores[LEARNED][i]),
                        float(d.spread[i]),
                    )
                    for i in rows
                },
                {int(t.query_ids[i]): float(t.X[i, COST_AT]) for i in rows},
            )
        )
    return out


def confidence_table(
    d: Direction,
    tolerance: float = TOLERANCE,
    thresholds: tuple[float, ...] = SENSITIVITY,
) -> list[dict]:
    """How well does the confidence gate alone separate good indexes from regressing ones?

    Over every candidate the learned model expects to help (positive workload score): how many pass
    each threshold, and how many of those made some query more than `tolerance` slower in the
    single-index labels (evaluation only; the verifier never sees labels).
    """
    positive = [c for c, score in d.rankings[LEARNED] if score > 0]
    proposals = build_proposals(d, positive)
    confs = {
        p.candidate.candidate_id: conf.index_confidence(
            p.predicted, p.weights, d.cv_residual_sd, tolerance
        )
        for p in proposals
    }
    worst = {
        c: float(d.test.speedup[d.test.candidate_ids == c].min()) for c in positive
    }
    out = []
    for thr in thresholds:
        passing = [c for c in positive if confs[c] >= thr]
        bad = [c for c in passing if worst[c] < 1.0 / (1.0 + tolerance)]
        out.append(
            {
                "direction": d.label,
                "confidence_threshold": thr,
                "candidates_expected_to_help": len(positive),
                "pass_confidence_gate": len(passing),
                "pass_but_regress_10pct_in_labels": len(bad),
                "regress_share_among_passing": len(bad) / len(passing)
                if passing
                else float("nan"),
            }
        )
    return out


def verified_row(
    conn: psycopg.Connection,
    d: Direction,
    shown: list[int],
    verification: Verification,
    budget_pct: float,
    budget_bytes: float,
    sizes: dict[int, int],
    settings: Settings,
    good_speedup: float,
    batch_rows: int,
    selector: str = selection.RANK_FILL,
) -> dict:
    """One results.csv row for the shown set, measured for real like every other method."""
    by_id = {c.candidate_id: c for c in d.workload.candidates}
    chosen = [by_id[c] for c in shown]
    with timing_session(conn, d.workload, settings):
        m = endtoend.measure_set(conn, d.workload, chosen, settings)
        ov = overhead.measure_overhead(
            conn, d.workload.schema, chosen, settings.repeats, batch_rows
        )
    summary = verification.summary
    return {
        "direction": d.label,
        "train_workload": d.train_name,
        "test_workload": d.test_name,
        "method": VERIFIED,
        "selector": selector,
        "budget_pct": budget_pct,
        "budget_mb": budget_bytes / MB,
        "n_indexes": len(shown),
        "index_mb": sum(sizes[c] for c in shown) / MB,
        "chosen_indexes": describe(chosen),
        "good_speedup_threshold": good_speedup,
        "repeats": settings.repeats,
        "seed": settings.seed,
        "note": "learned set after the confidence gate and clone verification",
        **regression.index_regressions(d.test.candidate_ids, d.test.speedup, shown),
        **endtoend.summarise(m, d.workload.queries),
        **ov,
        "verifier_proposed": len(verification.verdicts),
        "verifier_rejected_confidence": verification.rejected_by_confidence,
        "verifier_rejected_measured": verification.rejected_by_measurement,
        "verifier_confidence_threshold": verification.confidence_threshold,
        "verifier_tolerance_pct": 100 * verification.tolerance,
        "verifier_rollback_checked": verification.rollback_checked,
        "verifier_mean_abs_log_error": summary.get("mean_abs_log_error"),
        "verifier_direction_agreement": summary.get("direction_agreement"),
    }


def verify_direction(
    dbname: str,
    train_name: str,
    test_name: str,
    budgets_pct: tuple[float, ...],
    settings: Settings,
    recommendations_dir: Path,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    tolerance: float = TOLERANCE,
    good_speedup: float = metrics.GOOD_SPEEDUP,
    batch_rows: int = 5000,
    features_dir: Path = FEATURES_DIR,
    dry_run: bool = False,
    selector: str = selection.RANK_FILL,
) -> Outcome:
    """Verify the learned method's sets for one direction. Recommendations (rows and rollback
    scripts) are stored only for the frozen rank_fill selector: qc.recommendation has one row per
    (candidate, method, model, budget), so a secondary selector would overwrite them."""
    out = Outcome()
    # 1. read and decide (connection closed before any clone is made)
    with psycopg.connect(**connection_kwargs(dbname)) as conn:
        d = prepare_direction(
            conn, train_name, test_name, features_dir, settings.seed, good_speedup
        )
        sizes = selection.candidate_sizes(conn, d.test.workload_id)
        db_bytes = selection.schema_bytes(conn, d.workload.schema)
        row = conn.execute(
            "SELECT model_version_id FROM qc.model_version WHERE algorithm = 'lightgbm_ensemble' "
            "AND trained_on_workload_id = %s ORDER BY trained_at DESC, model_version_id DESC LIMIT 1",
            (d.train_workload_id,),
        ).fetchone()
        conn.rollback()
    model_version_id = row[0] if row else None
    out.sensitivity = confidence_table(d, tolerance)
    plans = {
        pct: choose_set(d, LEARNED, sizes, db_bytes * pct / 100.0, selector)
        for pct in budgets_pct
    }
    if dry_run:
        for pct, chosen in plans.items():
            for p in build_proposals(d, chosen):
                c = conf.index_confidence(
                    p.predicted, p.weights, d.cv_residual_sd, tolerance
                )
                out.verdicts.append(
                    {"direction": d.label, "budget_pct": pct, "candidate": str(p.candidate),
                     "confidence": c, "passes_gate": c >= confidence_threshold}
                )  # fmt: skip
        return out
    if model_version_id is None:
        raise ValueError(
            f"no stored lightgbm_ensemble model was trained on {train_name}; run querycompass.model"
        )

    # 2. verify on clones (no connection to the source is held here)
    verifications = {}
    for pct, chosen in plans.items():
        proposals = build_proposals(d, chosen)
        log.info(
            "%s budget %s%%: verifying %d recommended indexes on a clone",
            d.label,
            pct,
            len(proposals),
        )
        verifications[pct] = (
            proposals,
            verify_set(
                proposals,
                d.workload,
                dbname,
                settings,
                d.cv_residual_sd,
                confidence_threshold,
                tolerance,
            ),
        )

    # 3. store, then measure the shown sets for real
    with psycopg.connect(**connection_kwargs(dbname)) as conn:
        for pct, (proposals, v) in verifications.items():
            budget_bytes = round(db_bytes * pct / 100.0)
            if selector == selection.RANK_FILL:
                out.stored += store.store_recommendations(
                    conn, model_version_id, budget_bytes, proposals, v, d.workload.schema,
                    recommendations_dir / d.test_name,
                )  # fmt: skip
                conn.commit()
            out.rows.append(
                verified_row(
                    conn,
                    d,
                    v.shown,
                    v,
                    pct,
                    db_bytes * pct / 100.0,
                    sizes,
                    settings,
                    good_speedup,
                    batch_rows,
                    selector,
                )
            )
            labelled_worst = {
                int(c): float(d.test.speedup[d.test.candidate_ids == c].min())
                for c in {p.candidate.candidate_id for p in proposals}
            }
            for verdict in v.verdicts:
                out.verdicts.append(
                    {
                        "direction": d.label, "budget_pct": pct, "candidate": verdict.label,
                        "confidence": verdict.confidence, "predicted_speedup": verdict.predicted_speedup,
                        "status": verdict.status, "reason": verdict.reason,
                        "affected_queries": verdict.affected_queries,
                        "measured_speedup": verdict.measured_speedup,
                        "worst_query_ratio_on_clone": verdict.worst_query_ratio,
                        "worst_single_index_label_speedup": labelled_worst[verdict.candidate_id],
                    }
                )  # fmt: skip
            out.comparison += [
                {"direction": d.label, "budget_pct": pct, **r} for r in v.comparison
            ]
            out.summaries.append(
                {
                    "direction": d.label, "budget_pct": pct, "rounds": v.rounds,
                    "rollback_checked": v.rollback_checked, "indexes_proposed": len(v.verdicts),
                    "indexes_shown": len(v.shown), **v.summary,
                }
            )  # fmt: skip
    return out
