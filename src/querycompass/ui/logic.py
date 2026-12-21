"""Dashboard logic that needs no Streamlit and no database: plan trees, changed nodes, statuses.

Everything here is a pure function over plain values, so tests can use frozen inputs.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import sqlglot

PASSED, HELD_BACK, REGRESSED = "passed", "held_back", "regressed"
STATUS_LABELS = {PASSED: "Passed", HELD_BACK: "Held back", REGRESSED: "Regressed"}


@dataclass(frozen=True)
class PlanNode:
    """One node of an EXPLAIN (FORMAT JSON) plan, flattened in display order."""

    depth: int
    node_type: str
    relation: str | None
    index_name: str | None
    rows: float
    cost: float
    actual_ms: float | None
    relations: tuple[str, ...]  # every table under this node, sorted

    @property
    def is_scan(self) -> bool:
        return self.relation is not None

    @property
    def signature(self) -> tuple:
        """What makes a node 'the same' in the before and after plan."""
        if self.is_scan:
            return (self.node_type, self.relation, self.index_name)
        return (self.node_type, self.relations)


def _subtree_relations(plan: Mapping) -> tuple[str, ...]:
    found = {plan["Relation Name"]} if plan.get("Relation Name") else set()
    for child in plan.get("Plans", []):
        found.update(_subtree_relations(child))
    return tuple(sorted(found))


def _flatten(plan: Mapping, depth: int, out: list[PlanNode]) -> None:
    actual = plan.get("Actual Total Time")
    out.append(
        PlanNode(
            depth=depth,
            node_type=str(plan["Node Type"]),
            relation=plan.get("Relation Name"),
            index_name=plan.get("Index Name"),
            rows=float(plan.get("Plan Rows", 0)),
            cost=float(plan.get("Total Cost", 0.0)),
            actual_ms=None
            if actual is None
            else float(actual) * float(plan.get("Actual Loops", 1)),
            relations=_subtree_relations(plan),
        )
    )
    for child in plan.get("Plans", []):
        _flatten(child, depth + 1, out)


def parse_plan(plan_json: object) -> list[PlanNode]:
    """Flatten the stored plan_json (a list holding one {"Plan": ...} object) into nodes."""
    if not isinstance(plan_json, list) or not plan_json or "Plan" not in plan_json[0]:
        raise ValueError("plan_json must be a list whose first item has a 'Plan' key")
    nodes: list[PlanNode] = []
    _flatten(plan_json[0]["Plan"], 0, nodes)
    return nodes


def mark_changes(
    before: list[PlanNode], after: list[PlanNode]
) -> tuple[set[int], set[int]]:
    """Positions of the nodes that exist in only one of the two plans.

    A scan is the same if node type, table and index name match; any other node is the same if
    its type and the set of tables under it match. Matching is one to one, so two Seq Scans of
    the same table need two partners.
    """
    unmatched_in_after = Counter(n.signature for n in before)
    changed_after = set()
    for i, node in enumerate(after):
        if unmatched_in_after[node.signature] > 0:
            unmatched_in_after[node.signature] -= 1
        else:
            changed_after.add(i)
    unmatched_in_before = Counter(n.signature for n in after)
    changed_before = set()
    for i, node in enumerate(before):
        if unmatched_in_before[node.signature] > 0:
            unmatched_in_before[node.signature] -= 1
        else:
            changed_before.add(i)
    return changed_before, changed_after


def root_cost(nodes: list[PlanNode]) -> float:
    """Estimated total cost of a plan (its root node)."""
    return nodes[0].cost if nodes else 0.0


def summarise_plan(nodes: list[PlanNode]) -> dict:
    """A few facts about a plan for the workload detail panel."""
    scans = Counter(n.node_type for n in nodes if n.is_scan)
    return {
        "root": nodes[0].node_type,
        "cost": nodes[0].cost,
        "rows": nodes[0].rows,
        "nodes": len(nodes),
        "tables": nodes[0].relations,
        "scans": dict(scans),
        "actual_ms": nodes[0].actual_ms,
    }


def create_index_sql(table: str, columns: Iterable[str]) -> str:
    """The statement a recommendation stands for (shown, never run)."""
    cols = ", ".join(columns)
    return f"CREATE INDEX ON {table} ({cols});"


def derive_status(status: str, verified_speedup: float | None) -> str:
    """Chip for a learned_verified row, from what the verifier stores.

    verified                           -> Passed
    rejected, nothing measured          -> Held back (confidence gate: it never reached the clone)
    rejected, a speedup was measured    -> Regressed (it was built on the clone and a query got slower)
    """
    if status == "verified":
        return PASSED
    if status == "rejected":
        return HELD_BACK if verified_speedup is None else REGRESSED
    raise ValueError(f"a learned_verified row cannot have status {status!r}")


def threshold_is_consistent(rows: Iterable[Mapping], threshold: float) -> bool:
    """Check that the confidence gate alone explains the held-back rows.

    Rows that reached the clone (Passed, Regressed) need confidence >= threshold and held-back rows
    need confidence < threshold. If any row breaks this, the threshold used for the run was not the
    one shown, and the page must say so instead of drawing the line.
    """
    for row in rows:
        confidence = row["confidence"]
        if confidence is None or (
            isinstance(confidence, float) and math.isnan(confidence)
        ):
            return False
        reached_clone = row["chip"] in (PASSED, REGRESSED)
        if reached_clone != (confidence >= threshold):
            return False
    return True


def worst_miss(rows: Iterable[Mapping]) -> Mapping | None:
    """The measured row whose predicted and verified speedups differ most (ratio, either way)."""
    best, best_gap = None, -1.0
    for row in rows:
        predicted, verified = row["predicted"], row["verified"]
        if predicted is None or verified is None or predicted <= 0 or verified <= 0:
            continue
        gap = abs(math.log(predicted / verified))
        if gap > best_gap:
            best, best_gap = row, gap
    return best


def stack_offsets(positions: list[float], width: float = 0.03) -> list[int]:
    """Vertical slot (0, 1, 2, ...) for each dot so dots with nearly equal x do not overlap."""
    slots: list[int] = []
    placed: list[tuple[float, int]] = []
    for x in positions:
        taken = {slot for px, slot in placed if abs(px - x) < width}
        slot = 0
        while slot in taken:
            slot += 1
        placed.append((x, slot))
        slots.append(slot)
    return slots


def format_sql(text: str) -> str:
    """Pretty-print SQL for the detail panel; if it cannot be parsed, show it unchanged."""
    try:
        return sqlglot.transpile(text, read="postgres", write="postgres", pretty=True)[
            0
        ]
    except sqlglot.errors.SqlglotError:
        return text.strip()


WORKLOAD_NAME_RE = re.compile(r"^(tpch_templates|synthetic_skew)_seed(\d+)$")
WORKLOAD_KINDS = {"tpch_templates": "TPC-H", "synthetic_skew": "Synthetic"}


def workload_label(name: str) -> str:
    """Readable name for the generated workloads ('TPC-H, seed 42'); any other name is unchanged."""
    match = WORKLOAD_NAME_RE.match(name)
    if match is None:
        return name
    return f"{WORKLOAD_KINDS[match.group(1)]}, seed {match.group(2)}"
