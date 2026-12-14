"""Label generation: build each candidate for real, measure its affected queries, store experiments.

For one candidate (docs/evaluation_protocol.md sections 3 and 4):
  1. the no-index latency of each affected query is taken (measured once per query, see below);
  2. the index is built for real under the temporary name qc_label_<candidate_id>;
  3. ANALYZE refreshes the planner statistics of its table;
  4. each affected query is measured with measure.measure_query (warm-up run discarded, then the
     protocol's number of timed runs, median kept, with the shared buffer counts of that run);
  5. the index is dropped again, always, also if the run is interrupted;
  6. one qc.experiment row per (query, candidate) is stored, and the plan that was run with the
     index is kept in qc.plan_capture (plan_kind 'built') so it can be checked that the index
     was really used.

THE NO-INDEX LATENCY is stored in every experiment row (median_ms_without and the buffer counts),
because that is where the schema keeps it. It is measured again for every candidate, right before
that candidate's index is built, so the "without" and "with" numbers of a pair are taken minutes
apart and not hours apart. (A first version measured one baseline per query and shared it between
candidates. The first test run showed why that is wrong: the baselines measured while the machine
was still speeding up from idle were inflated, and every candidate of that query inherited the
error. Plans whose index was not used, and which read exactly the same buffers, still showed
"speedups" up to 2.3.) The ANALYZE plan of the first baseline of a query is kept in
qc.plan_capture (plan_kind 'baseline', with_analyze true).
BURN-IN: before the first measurement a run repeats one query for `burn_in_s` seconds and throws
the results away, so that the first real measurements are not taken while the CPU is still
ramping up. This is on top of the protocol's per-measurement warm-up run.

RESUMABLE: an experiment row is committed as soon as it is measured. A candidate is only built if
some of its (query, candidate, run_no) pairs have no row yet, so rerunning the same command skips
everything already stored and continues. A failed pair (timeout or error) also has a row, so it is
not retried. Indexes left behind by a killed run (named qc_label_*) are dropped at the start.

STATEMENT TIMEOUT applies to the timed queries. A query that hits it is stored as status
'timeout' with empty measurements, never dropped. Building the index and ANALYZE are not limited.

SETTINGS: the session sets max_parallel_workers_per_gather = 0 (protocol section 1, decided) and
the workload's schema as search path. The other fixed settings are only read and logged.

SAFETY: only indexes named qc_label_* are created or dropped, in the workload's schema, in the
database you connect to. Use the dev database or a clone.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import psycopg
from psycopg import sql
from psycopg.types.json import Jsonb

from querycompass.baselines.common import QueryInfo, StoredCandidate, load_workload
from querycompass.labels import measure
from querycompass.labels.measure import QueryNotMeasurable, Timing, measure_query

log = logging.getLogger("querycompass.labels")

INDEX_PREFIX = "qc_label_"
LOCK_KEY = 7101  # first half of the advisory lock; the second half is the workload id
SHOWN_SETTINGS = (
    "shared_buffers",
    "work_mem",
    "random_page_cost",
    "max_parallel_workers_per_gather",
    "jit",
)


@dataclass(frozen=True)
class Settings:
    repeats: (
        int  # 5 at SF 0.1, 11 only for the final SF 1 re-check (protocol section 4)
    )
    statement_timeout_s: (
        float  # protocol section 4 leaves this open, so there is no default
    )
    seed: int = 42
    run_no: int = 1
    burn_in_s: float = (
        2.0  # throw-away warm-up of the machine before measuring; 0 = none
    )
    prewarm: bool = False  # end-to-end and verifier passes only: load the schema into shared_buffers first


def timeout_ms(settings: Settings) -> str:
    """statement_timeout value in milliseconds, at least 1 (0 would mean no limit)."""
    return str(max(1, int(settings.statement_timeout_s * 1000)))


@dataclass
class Baseline:
    """The no-index measurement of one query, or why there is none."""

    status: str  # ok, timeout, error
    median_ms: float | None = None
    shared_hit: int | None = None
    shared_read: int | None = None


@dataclass
class LabelReport:
    workload: str
    candidates_total: int = 0  # with at least one pair still to do
    candidates_selected: int = 0  # after --limit
    pairs_pending: int = 0  # in the selected candidates
    pairs_skipped: int = 0  # already stored before this run
    candidates_done: int = 0
    stored: dict[str, int] = field(
        default_factory=lambda: {"ok": 0, "timeout": 0, "error": 0}
    )
    index_not_used: int = 0
    dry_run: bool = False


# ---------- pure helpers ----------


def pending_by_candidate(
    queries: Iterable[QueryInfo], done: set[tuple[int, int]]
) -> dict[int, list[QueryInfo]]:
    """{candidate_id: queries still to measure}, candidates in id order, queries in id order.

    A query is affected by every candidate that applies to it (baselines.common.applicable_candidates).
    """
    pending: dict[int, list[QueryInfo]] = {}
    for query in sorted(queries, key=lambda q: q.query_id):
        for candidate in query.applicable:
            if (query.query_id, candidate.candidate_id) not in done:
                pending.setdefault(candidate.candidate_id, []).append(query)
    return dict(sorted(pending.items()))


def index_name(candidate_id: int) -> str:
    return f"{INDEX_PREFIX}{candidate_id}"


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class Progress:
    """Counts finished pairs and estimates the time left from the average time per pair so far.

    The average includes building indexes and measuring baselines, so it already contains the
    overhead of this machine and workload. It is an estimate: later candidates may be slower.
    """

    def __init__(self, total_pairs: int, clock=time.monotonic) -> None:
        self.total = total_pairs
        self.done = 0
        self._clock = clock
        self._start = clock()

    def advance(self, pairs: int = 1) -> None:
        self.done += pairs

    @property
    def elapsed(self) -> float:
        return self._clock() - self._start

    def remaining(self) -> float | None:
        if self.done == 0:
            return None
        return self.elapsed / self.done * (self.total - self.done)

    def line(self) -> str:
        left = self.remaining()
        eta = "estimating" if left is None else format_duration(left)
        return (
            f"{self.done}/{self.total} experiments, elapsed {format_duration(self.elapsed)}, "
            f"estimated time remaining {eta}"
        )


# ---------- database helpers ----------


def load_done_pairs(
    conn: psycopg.Connection, workload_id: int, run_no: int
) -> set[tuple[int, int]]:
    rows = conn.execute(
        "SELECT e.query_id, e.candidate_id FROM qc.experiment e "
        "JOIN qc.candidate_index c ON c.candidate_id = e.candidate_id "
        "WHERE c.workload_id = %s AND e.run_no = %s",
        (workload_id, run_no),
    ).fetchall()
    return {(q, c) for q, c in rows}


def _set(conn: psycopg.Connection, name: str, value: str) -> None:
    conn.execute("SELECT set_config(%s, %s, false)", (name, value))


def _qualified(conn: psycopg.Connection, schema: str, name: str) -> str:
    return sql.Identifier(schema, name).as_string(conn)


def drop_leftover_indexes(conn: psycopg.Connection, schema: str) -> list[str]:
    """Drop qc_label_* indexes left by a killed run. Touches no other index."""
    names = [
        r[0]
        for r in conn.execute(
            "SELECT indexname FROM pg_indexes WHERE schemaname = %s AND indexname LIKE %s",
            (schema, INDEX_PREFIX.replace("_", r"\_") + "%"),
        ).fetchall()
    ]
    for name in names:
        conn.execute(
            sql.SQL("DROP INDEX IF EXISTS {}").format(sql.Identifier(schema, name))
        )
    return names


def build_index(
    conn: psycopg.Connection, schema: str, stored: StoredCandidate
) -> tuple[float, int]:
    """CREATE INDEX for real, then ANALYZE its table. Returns (build ms, index size in bytes)."""
    name = index_name(stored.candidate_id)
    columns = sql.SQL(", ").join(sql.Identifier(c) for c in stored.columns)
    create = sql.SQL("CREATE INDEX {} ON {} ({})").format(
        sql.Identifier(name), sql.Identifier(schema, stored.table), columns
    )
    _set(conn, "statement_timeout", "0")  # building is not a timed query
    start = time.perf_counter()
    conn.execute(create)
    build_ms = (time.perf_counter() - start) * 1000
    conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(schema, stored.table)))
    size = conn.execute(
        "SELECT pg_relation_size(%s::regclass)", (_qualified(conn, schema, name),)
    ).fetchone()
    assert size is not None
    return build_ms, size[0]


def drop_index(conn: psycopg.Connection, schema: str, candidate_id: int) -> None:
    conn.execute(
        sql.SQL("DROP INDEX IF EXISTS {}").format(
            sql.Identifier(schema, index_name(candidate_id))
        )
    )


def store_experiment(
    conn: psycopg.Connection,
    settings: Settings,
    query_id: int,
    candidate_id: int,
    status: str,
    without: Baseline | None = None,
    with_index: Timing | None = None,
) -> None:
    ok = status == "ok" and without is not None and with_index is not None
    with conn.transaction():
        conn.execute(
            "INSERT INTO qc.experiment (query_id, candidate_id, run_no, status, repeats, seed, "
            " median_ms_without, median_ms_with, shared_hit_without, shared_read_without, "
            " shared_hit_with, shared_read_with) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (query_id, candidate_id, run_no) DO NOTHING",
            (
                query_id,
                candidate_id,
                settings.run_no,
                status,
                settings.repeats,
                settings.seed,
                without.median_ms if ok else None,  # type: ignore[union-attr]
                with_index.median_ms if ok else None,  # type: ignore[union-attr]
                without.shared_hit if ok else None,  # type: ignore[union-attr]
                without.shared_read if ok else None,  # type: ignore[union-attr]
                with_index.shared_hit if ok else None,  # type: ignore[union-attr]
                with_index.shared_read if ok else None,  # type: ignore[union-attr]
            ),
        )
        if ok:
            conn.execute(
                "INSERT INTO qc.plan_capture "
                "(query_id, candidate_id, plan_kind, with_analyze, plan_json) "
                "VALUES (%s, %s, 'built', true, %s) "
                "ON CONFLICT ON CONSTRAINT plan_capture_once_uq DO UPDATE SET "
                " plan_json = EXCLUDED.plan_json, captured_at = now()",
                (query_id, candidate_id, Jsonb(with_index.plan)),  # type: ignore[union-attr]
            )


def burn_in(
    conn: psycopg.Connection, text: str, seconds: float, clock=time.monotonic
) -> int:
    """Run one query repeatedly for `seconds` and discard the results. Returns the runs done."""
    if seconds <= 0:
        return 0
    end = clock() + seconds
    runs = 0
    while clock() < end:
        try:
            measure.explain_analyze(conn, text)
        except (psycopg.Error, QueryNotMeasurable):
            break  # the real measurement will report the problem
        runs += 1
    return runs


def measure_baseline(
    conn: psycopg.Connection, query: QueryInfo, settings: Settings
) -> Baseline:
    """Measure a query without any label index (call before the candidate is built)."""
    _set(conn, "statement_timeout", timeout_ms(settings))
    try:
        timing = measure_query(conn, query.text, settings.repeats)
    except psycopg.errors.QueryCanceled:
        return Baseline("timeout")
    except (psycopg.Error, ValueError) as exc:
        log.warning(
            "query %s: no-index measurement failed: %s", query.query_id, str(exc)[:80]
        )
        return Baseline("error")
    conn.execute(
        "INSERT INTO qc.plan_capture "
        "(query_id, candidate_id, plan_kind, with_analyze, plan_json) "
        "VALUES (%s, NULL, 'baseline', true, %s) ON CONFLICT DO NOTHING",
        (query.query_id, Jsonb(timing.plan)),
    )
    return Baseline("ok", timing.median_ms, timing.shared_hit, timing.shared_read)


# ---------- one candidate ----------


def process_candidate(
    conn: psycopg.Connection,
    schema: str,
    stored: StoredCandidate,
    queries: list[QueryInfo],
    settings: Settings,
    report: LabelReport,
    progress: Progress,
) -> None:
    def record(query: QueryInfo, status: str, **kw) -> None:
        store_experiment(
            conn, settings, query.query_id, stored.candidate_id, status, **kw
        )
        report.stored[status] += 1
        progress.advance()

    usable: list[tuple[QueryInfo, Baseline]] = []
    for query in queries:  # step 1: before any index exists
        baseline = measure_baseline(conn, query, settings)
        if baseline.status == "ok":
            usable.append((query, baseline))
        else:
            record(query, baseline.status)
    if not usable:
        return

    name = index_name(stored.candidate_id)
    drop_index(
        conn, schema, stored.candidate_id
    )  # a stale one of the same name, if any
    try:
        try:
            build_ms, size = build_index(conn, schema, stored)
        except psycopg.Error as exc:
            log.warning(
                "candidate %s: build failed: %s", stored.candidate, str(exc)[:80]
            )
            for query, _ in usable:
                record(query, "error")
            return
        conn.execute(
            "UPDATE qc.candidate_index SET size_bytes = %s, build_time_ms = %s "
            "WHERE candidate_id = %s",
            (size or None, build_ms, stored.candidate_id),
        )
        _set(conn, "statement_timeout", timeout_ms(settings))
        for query, baseline in usable:
            try:
                timing = measure_query(conn, query.text, settings.repeats)
            except psycopg.errors.QueryCanceled:
                record(query, "timeout")
                continue
            except (psycopg.Error, QueryNotMeasurable) as exc:
                log.warning("query %s with %s: %s", query.query_id, name, str(exc)[:80])
                record(query, "error")
                continue
            if not measure.plan_uses_index(timing.plan, name):
                report.index_not_used += 1
            record(query, "ok", without=baseline, with_index=timing)
    finally:
        try:
            drop_index(conn, schema, stored.candidate_id)
        except psycopg.Error as exc:  # e.g. the connection broke on Ctrl-C
            log.error(
                "could not drop %s (%s); the next run drops it at start-up",
                name,
                str(exc)[:60],
            )


# ---------- the whole run ----------


def run_labels(
    conn: psycopg.Connection,
    workload_name: str,
    settings: Settings,
    limit: int | None = None,
    dry_run: bool = False,
) -> LabelReport:
    """Generate labels for a workload. With dry_run nothing is built, measured or written."""
    workload = load_workload(conn, workload_name)
    done = load_done_pairs(conn, workload.workload_id, settings.run_no)
    pending = pending_by_candidate(workload.queries, done)
    selected = list(pending)[:limit] if limit is not None else list(pending)
    total_pairs = sum(len(pending[c]) for c in selected)
    report = LabelReport(
        workload_name,
        candidates_total=len(pending),
        candidates_selected=len(selected),
        pairs_pending=total_pairs,
        pairs_skipped=len(done),
        dry_run=dry_run,
    )
    if dry_run or not selected:
        conn.rollback()
        return report

    by_id = {c.candidate_id: c for c in workload.candidates}
    conn.rollback()  # end the read transaction before switching to autocommit
    previous_autocommit = conn.autocommit
    conn.autocommit = True
    locked = conn.execute(
        "SELECT pg_try_advisory_lock(%s, %s)", (LOCK_KEY, workload.workload_id)
    ).fetchone()
    if not locked or not locked[0]:
        conn.autocommit = previous_autocommit
        raise RuntimeError("another label run is already working on this workload")
    try:
        _set(conn, "max_parallel_workers_per_gather", "0")
        _set(
            conn,
            "search_path",
            sql.SQL("{}, public")
            .format(sql.Identifier(workload.schema))
            .as_string(conn),
        )
        settings_seen = {
            name: conn.execute(f"SHOW {name}").fetchone()[0]  # type: ignore[index]
            for name in SHOWN_SETTINGS
        }
        log.info("server settings: %s", settings_seen)
        for name in drop_leftover_indexes(conn, workload.schema):
            log.warning("dropped leftover index %s from an earlier run", name)
        log.info(
            "workload %s: %d candidates to do (%d selected), %d experiments pending, "
            "%d already stored; repeats=%d, statement timeout=%gs",
            workload_name,
            report.candidates_total,
            report.candidates_selected,
            total_pairs,
            report.pairs_skipped,
            settings.repeats,
            settings.statement_timeout_s,
        )
        _set(conn, "statement_timeout", timeout_ms(settings))
        first_query = pending[selected[0]][0]
        done_runs = burn_in(conn, first_query.text, settings.burn_in_s)
        if done_runs:
            log.info(
                "burn-in: %d throw-away runs in %gs", done_runs, settings.burn_in_s
            )
        progress = Progress(total_pairs)
        for position, candidate_id in enumerate(selected, start=1):
            stored = by_id[candidate_id]
            log.info(
                "[%d/%d] candidate %d %s: building and measuring %d queries",
                position,
                len(selected),
                candidate_id,
                stored.candidate,
                len(pending[candidate_id]),
            )
            process_candidate(
                conn,
                workload.schema,
                stored,
                pending[candidate_id],
                settings,
                report,
                progress,
            )
            report.candidates_done += 1
            log.info("[%d/%d] done. %s", position, len(selected), progress.line())
    finally:
        try:
            for name in (
                "statement_timeout",
                "search_path",
                "max_parallel_workers_per_gather",
            ):
                conn.execute(sql.SQL("RESET {}").format(sql.Identifier(name)))
            conn.execute(
                "SELECT pg_advisory_unlock(%s, %s)", (LOCK_KEY, workload.workload_id)
            )
        except psycopg.Error as exc:  # a closed connection releases the lock by itself
            log.error("could not reset the session settings: %s", str(exc)[:60])
        conn.autocommit = previous_autocommit
    return report
