"""Read the literal predicates on one table from the scan nodes of an EXPLAIN (FORMAT JSON) plan.

The plan is used, not the SQL text, because PostgreSQL has already worked out the constants:
DATE '1993-01-01' + INTERVAL '1 year' is printed as '1994-01-01 00:00:00'::timestamp, and IN lists
as = ANY ('{a,b}'::type[]). The conditions of the FIRST scan node of the table are read (Filter,
Index Cond, Recheck Cond); the other scans of a self-join are ignored.

A predicate is (column, operator, literal texts). Only conditions of the form column <op> constant
count. Left out: column compared with another column (joins and same-row comparisons), OR, NOT,
LIKE, and functions of a column.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from querycompass.candidates.extract import as_column

CONDITION_KEYS = ("Filter", "Index Cond", "Recheck Cond")
_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "=": "="}
_OPS = {exp.EQ: "=", exp.LT: "<", exp.LTE: "<=", exp.GT: ">", exp.GTE: ">="}


@dataclass(frozen=True)
class Predicate:
    column: str
    op: str  # '=', 'in', '<', '<=', '>', '>='
    values: tuple[str, ...]  # one literal, or several for 'in'


def literal_text(node: exp.Expression | None) -> str | None:
    """The text of a constant, looking through parentheses, casts and a minus sign."""
    while isinstance(node, (exp.Paren, exp.Cast, exp.TryCast)):
        node = node.this
    if isinstance(node, exp.Neg):
        inner = literal_text(node.this)
        return None if inner is None else "-" + inner
    if isinstance(node, exp.Literal):
        return str(node.this)
    return None


def parse_pg_array(text: str) -> list[str]:
    """'{RAIL,"REG AIR"}' -> ['RAIL', 'REG AIR']."""
    body = text.strip()
    if not (body.startswith("{") and body.endswith("}")):
        return [body]
    body = body[1:-1]
    items: list[str] = []
    current: list[str] = []
    quoted = escaped = False
    for char in body:
        if escaped:
            current.append(char)
            escaped = False
        elif char == "\\" and quoted:
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "," and not quoted:
            items.append("".join(current))
            current = []
        else:
            current.append(char)
    if body or current:
        items.append("".join(current))
    return items


def _column_name(
    node: exp.Expression | None, columns: set[str], names: set[str]
) -> str | None:
    column = as_column(node)
    if column is None:
        return None
    qualifier = column.table.lower()
    name = column.name.lower()
    if qualifier and qualifier not in names:
        return None
    return name if name in columns else None


def _visit(
    node: exp.Expression | None,
    columns: set[str],
    names: set[str],
    out: list[Predicate],
) -> None:
    while isinstance(node, exp.Paren):
        node = node.this
    if node is None or isinstance(node, (exp.Not, exp.Or)):
        return
    if isinstance(node, exp.And):
        _visit(node.this, columns, names, out)
        _visit(node.expression, columns, names, out)
        return
    if isinstance(node, exp.Between):
        name = _column_name(node.this, columns, names)
        low, high = (
            literal_text(node.args.get("low")),
            literal_text(node.args.get("high")),
        )
        if name and low is not None and high is not None:
            out.append(Predicate(name, ">=", (low,)))
            out.append(Predicate(name, "<=", (high,)))
        return
    if isinstance(node, exp.In):
        name = _column_name(node.this, columns, names)
        values = [literal_text(e) for e in node.expressions]
        if name and values and all(v is not None for v in values):
            out.append(Predicate(name, "in", tuple(v for v in values if v is not None)))
        return
    operator = _OPS.get(type(node))
    if operator is None:
        return
    left, right = node.this, node.expression
    name = _column_name(left, columns, names)
    if name is not None:
        if isinstance(right, exp.Any) and operator == "=":
            array = literal_text(right.this)
            if array is not None:
                out.append(Predicate(name, "in", tuple(parse_pg_array(array))))
            return
        value = literal_text(right)
        if value is not None:
            out.append(Predicate(name, operator, (value,)))
        return
    name = _column_name(right, columns, names)
    value = literal_text(left)
    if name is not None and value is not None:  # constant on the left: 5 < col
        out.append(Predicate(name, _FLIP[operator], (value,)))


def parse_condition(text: str, columns: set[str], names: set[str]) -> list[Predicate]:
    """Predicates found in one condition string. Unparseable text gives no predicates."""
    try:
        tree = sqlglot.parse_one(text, read="postgres")
    except sqlglot.errors.SqlglotError:
        return []
    out: list[Predicate] = []
    _visit(tree, columns, names, out)
    return out


def first_scan(plan: list, table: str) -> dict | None:
    """The first node (depth first) that scans the table, or None."""

    def walk(node: dict):
        yield node
        for child in node.get("Plans") or []:
            yield from walk(child)

    for node in walk(plan[0]["Plan"]):
        if str(node.get("Relation Name", "")).lower() == table.lower():
            return node
    return None


def scan_predicates(plan: list, table: str, columns: set[str]) -> list[Predicate]:
    """The literal predicates on the table's columns at its first scan node, without repeats."""
    node = first_scan(plan, table)
    if node is None:
        return []
    names = {table.lower(), str(node.get("Alias", "")).lower()} - {""}
    found: list[Predicate] = []
    for key in CONDITION_KEYS:
        if node.get(key):
            for predicate in parse_condition(node[key], columns, names):
                if predicate not in found:
                    found.append(predicate)
    return found
