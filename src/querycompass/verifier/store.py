"""Store the outcome in qc.recommendation and write one rollback script per recommendation.

Each recommended index becomes two rows, both advisory (nothing is applied):
  method 'learned'           status 'proposed': what the model recommended, with its confidence;
  method 'learned_verified'  status 'verified' (shown) or 'rejected', with the measured speedup.
Scores are the predicted speedup. Storing the same (index, method, model, budget) again replaces
the earlier row. Every row gets rollback_rec<recommendation_id>.sql in the output folder.
"""

from __future__ import annotations

import math
from pathlib import Path

import psycopg

from querycompass.verifier import rollback
from querycompass.verifier.verify import Proposal, Verification


def recommendations_dir_for(dbname: str, base: Path) -> Path:
    """base for the development database, base/<dbname> for any other one. Recommendation ids are
    numbered per database, so two databases writing rollback_rec<id>.sql to one folder would
    overwrite each other's scripts."""
    return base if dbname == "querycompass" else base / dbname


UPSERT = """
INSERT INTO qc.recommendation
  (candidate_id, method, model_version_id, storage_budget_bytes, rank_no, score, confidence,
   status, verified_speedup)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT ON CONSTRAINT recommendation_once_uq DO UPDATE SET
  rank_no = EXCLUDED.rank_no, score = EXCLUDED.score, confidence = EXCLUDED.confidence,
  status = EXCLUDED.status, verified_speedup = EXCLUDED.verified_speedup, created_at = now()
RETURNING recommendation_id
"""


def _clean(value: float | None) -> float | None:
    return (
        None
        if value is None or (isinstance(value, float) and math.isnan(value))
        else float(value)
    )


def store_recommendations(
    conn: psycopg.Connection,
    model_version_id: int,
    budget_bytes: int,
    proposals: list[Proposal],
    verification: Verification,
    schema: str,
    out_dir: Path,
) -> list[dict]:
    """Insert the rows and write the scripts. `proposals` are in rank order (best first)."""
    verdicts = {v.candidate_id: v for v in verification.verdicts}
    out = []
    with conn.transaction():
        for rank, proposal in enumerate(proposals, start=1):
            stored = proposal.candidate
            v = verdicts[stored.candidate_id]
            for method, status, verified in (
                ("learned", "proposed", None),
                ("learned_verified", v.status, v.measured_speedup),
            ):
                if status == "verified" and verified is None:
                    raise ValueError(
                        "a verified recommendation needs a measured speedup"
                    )
                row = conn.execute(
                    UPSERT,
                    (stored.candidate_id, method, model_version_id, budget_bytes, rank,
                     v.predicted_speedup, _clean(v.confidence), status, _clean(verified)),
                ).fetchone()  # fmt: skip
                rec_id = int(row[0])
                note = (
                    f"Status: {status}"
                    + (f" ({v.reason})" if v.reason else "")
                    + ". Never applied by QueryCompass."
                )
                text = rollback.rollback_script(conn, schema, stored, rec_id, note)
                path = rollback.write_script(out_dir, f"rollback_rec{rec_id}.sql", text)
                out.append(
                    {"recommendation_id": rec_id, "method": method, "candidate_id": stored.candidate_id,
                     "status": status, "script": str(path)}
                )  # fmt: skip
    return out
