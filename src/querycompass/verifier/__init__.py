"""Apply recommendations on a database clone, measure them and gate on confidence and regressions.

Entry point: querycompass.verifier.verify.verify_set. Recommendations stay advisory: indexes are only
ever built on the clone, which is dropped afterwards; the source database is read, never changed
(apart from storing the outcome in qc.recommendation when asked)."""
