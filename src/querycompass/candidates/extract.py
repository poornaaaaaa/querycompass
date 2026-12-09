"""Find which columns a query uses in WHERE, JOIN, GROUP BY and ORDER BY.

Two sources are read with the same parser (sqlglot, PostgreSQL dialect) and merged:
  - the SQL text, which says what the query asks for;
  - the baseline plan (EXPLAIN FORMAT JSON), where the Filter, Index Cond, Hash Cond,
    Merge Cond, Join Filter, Sort Key and Group Key strings say which table each condition
    really ended up on, and which columns the planner sorts or groups by.
The union is returned. If the SQL cannot be parsed the plan alone is used, and if there is
no plan the SQL alone is used; a warning says so.

Each use has a role:
  eq     column = value, column IN (...), column = ANY (...)
  range  column < > <= >= BETWEEN, or LIKE with a fixed prefix
  join   column = column of another table
  group  bare column in GROUP BY
  order  bare column in ORDER BY
Conditions an ordinary B-tree on the column cannot serve are ignored: <>, NOT, functions of
a column (extract(year from d)), column compared with another column of the same table, and
LIKE with a leading wildcard, and NOT LIKE (PostgreSQL prints it as !~~). A cast around a bare column is looked through, because
PostgreSQL adds casts such as ::text or ::bpchar when it prints plans. Columns that cannot be
matched to exactly one table in the catalog are skipped, never guessed. A sub-select can
refer to the tables of the SELECTs around it (a correlated subquery): a name is looked up in
the innermost SELECT first, then outwards, as SQL does.
Plan conditions are split at their top-level ANDs and each part is parsed on its own, so one
part the parser cannot read does not hide the others. A subplan reference such as
(SubPlan 1), (hashed SubPlan 2) or (InitPlan 1).col1 is a value computed by the plan, so it
is read as a constant.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

# Catalog: bare table name -> its column names, all lower case.
Catalog = Mapping[str, frozenset[str]]
Resolver = Callable[[exp.Column], "tuple[str, str] | None"]

ROLES = ("eq", "join", "group", "order", "range")


@dataclass(frozen=True)
class ColumnUse:
    table: str
    column: str
    role: str


@dataclass(frozen=True)
class Extraction:
    uses: tuple[ColumnUse, ...]
    warnings: tuple[str, ...]


class _Uses:
    """Ordered, de-duplicated collection of column uses."""

    def __init__(self) -> None:
        self._items: dict[ColumnUse, None] = {}

    def add(self, resolved: tuple[str, str] | None, role: str) -> None:
        if resolved is not None:
            self._items.setdefault(ColumnUse(resolved[0], resolved[1], role), None)

    def items(self) -> list[ColumnUse]:
        return list(self._items)


# ---------- helpers on parsed expressions ----------


def as_column(node: exp.Expression | None) -> exp.Column | None:
    """The bare column inside parentheses and casts, or None if it is anything else."""
    while isinstance(node, (exp.Paren, exp.Cast, exp.TryCast)):
        node = node.this
    return node if isinstance(node, exp.Column) else None


def has_column(node: exp.Expression | None) -> bool:
    """True if the expression mentions a column outside of any sub-select."""
    if node is None:
        return False
    if isinstance(node, exp.Column):
        return True
    if isinstance(node, (exp.Subquery, exp.Select)):
        return False
    return any(has_column(child) for child in node.iter_expressions())


def _like_prefix_is_fixed(node: exp.Like) -> bool:
    pattern = node.expression
    while isinstance(pattern, (exp.Paren, exp.Cast)):
        pattern = pattern.this
    if not isinstance(pattern, exp.Literal) or not pattern.is_string:
        return False
    text = pattern.this
    return bool(text) and text[0] not in "%_"


def visit_predicate(node: exp.Expression | None, resolve: Resolver, out: _Uses) -> None:
    """Record the indexable column uses of one boolean condition."""
    while isinstance(node, exp.Paren):
        node = node.this
    if node is None or isinstance(node, exp.Not):
        return
    if isinstance(node, exp.Any) and isinstance(node.this, (exp.Paren, exp.EQ)):
        visit_predicate(node.this, resolve, out)  # ANY (col = (hashed SubPlan 1).col1)
        return
    if isinstance(node, (exp.And, exp.Or)):
        visit_predicate(node.this, resolve, out)
        visit_predicate(node.expression, resolve, out)
        return
    if isinstance(node, exp.Between):
        column = as_column(node.this)
        if (
            column is not None
            and not has_column(node.args.get("low"))
            and not has_column(node.args.get("high"))
        ):
            out.add(resolve(column), "range")
        return
    if isinstance(node, exp.In):
        column = as_column(node.this)
        if column is not None and not any(has_column(e) for e in node.expressions):
            out.add(resolve(column), "eq")
        return
    if isinstance(node, exp.Like):
        column = as_column(node.this)
        if (
            column is not None
            and not node.args.get("negate")
            and _like_prefix_is_fixed(node)
        ):
            out.add(resolve(column), "range")
        return
    if isinstance(node, (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
        is_equality = isinstance(node, exp.EQ)
        left, right = as_column(node.this), as_column(node.expression)
        if left is not None and right is not None:
            if is_equality:  # column = column: a join if the tables differ
                a, b = resolve(left), resolve(right)
                if a is not None and b is not None and a[0] != b[0]:
                    out.add(a, "join")
                    out.add(b, "join")
            return
        role = "eq" if is_equality else "range"
        if left is not None and not has_column(node.expression):
            out.add(resolve(left), role)
        elif right is not None and not has_column(node.this):
            out.add(resolve(right), role)


# ---------- SQL side ----------


def _scope_of(select: exp.Select) -> tuple[dict[str, str], list[str]]:
    """Tables in this SELECT's FROM and JOINs: ({alias or name: table}, [tables])."""
    sources: list[exp.Expression] = []
    from_ = select.args.get("from_") or select.args.get("from")
    if from_ is not None:
        sources.append(from_.this)
    for join in select.args.get("joins") or []:
        sources.append(join.this)
    aliases: dict[str, str] = {}
    tables: list[str] = []
    for source in sources:
        if isinstance(source, exp.Table):
            table = source.name.lower()
            aliases[(source.alias or source.name).lower()] = table
            tables.append(table)
    return aliases, tables


Scope = tuple[dict[str, str], list[str]]


def _sql_resolver(
    aliases: dict[str, str],
    tables: list[str],
    catalog: Catalog,
    outer: list[Scope] | None = None,
) -> Resolver:
    """Resolve a column in this scope, then in the enclosing scopes (innermost first)."""
    scopes: list[Scope] = [(aliases, tables), *(outer or [])]

    def resolve(column: exp.Column) -> tuple[str, str] | None:
        name = column.name.lower()
        qualifier = column.table.lower()
        for scope_aliases, scope_tables in scopes:
            if qualifier:
                table = scope_aliases.get(qualifier)
                if table is None:
                    continue  # the alias belongs to an outer SELECT
                return (table, name) if name in catalog.get(table, ()) else None
            owners = {t for t in scope_tables if name in catalog.get(t, ())}
            if len(owners) == 1:
                return next(iter(owners)), name
            if owners:  # ambiguous in the innermost scope that has it: never guess
                return None
        return None

    return resolve


def _enclosing_scopes(select: exp.Select) -> list[Scope]:
    """Scopes of the SELECTs around a sub-select, innermost first."""
    scopes = []
    node = select.parent
    while node is not None:
        if isinstance(node, exp.Select):
            scopes.append(_scope_of(node))
        node = node.parent
    return scopes


def extract_from_sql(sql: str, catalog: Catalog) -> list[ColumnUse]:
    """Column uses found in the SQL text. Raises sqlglot errors if it cannot be parsed."""
    tree = sqlglot.parse_one(sql, read="postgres")
    out = _Uses()
    for select in tree.find_all(exp.Select):  # the query and every sub-select
        aliases, tables = _scope_of(select)
        resolve = _sql_resolver(aliases, tables, catalog, _enclosing_scopes(select))
        where = select.args.get("where")
        if where is not None:
            visit_predicate(where.this, resolve, out)
        for join in select.args.get("joins") or []:
            visit_predicate(join.args.get("on"), resolve, out)
        group = select.args.get("group")
        if group is not None:
            for expression in group.expressions:
                column = as_column(expression)
                if column is not None:
                    out.add(resolve(column), "group")
        order = select.args.get("order")
        if order is not None:
            for ordered in order.expressions:
                column = as_column(ordered.this)
                if column is not None:
                    out.add(resolve(column), "order")
    return out.items()


# ---------- plan side ----------

_DIRECTION = re.compile(
    r"\s+(?:ASC|DESC)\b|\s+NULLS\s+(?:FIRST|LAST)\s*$", re.IGNORECASE
)
_CONDITION_KEYS = (
    "Filter",
    "Index Cond",
    "Recheck Cond",
    "Hash Cond",
    "Merge Cond",
    "Join Filter",
)


def _walk(node: dict):
    yield node
    for child in node.get("Plans") or []:
        yield from _walk(child)


_SUBPLAN = re.compile(
    r"\((?:hashed\s+)?(?:SubPlan|InitPlan)\s+\d+\)(?:\.col\d+)?", re.IGNORECASE
)


def _conjuncts(text: str) -> list[str]:
    """Split a condition at its top-level ANDs, ignoring parentheses and quoted strings.

    PostgreSQL wraps a whole condition in one pair of parentheses, so those are removed first.
    """
    text = text.strip()
    while text.startswith("(") and _closing_paren(text, 0) == len(text) - 1:
        text = text[1:-1].strip()
    parts, depth, start, i, quoted = [], 0, 0, 0, False
    while i < len(text):
        ch = text[i]
        if ch == "'":
            quoted = not quoted
        elif not quoted:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif depth == 0 and text[i : i + 5].upper() == " AND ":
                parts.append(text[start:i])
                start = i + 5
                i += 5
                continue
        i += 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def _closing_paren(text: str, start: int) -> int:
    """Index of the parenthesis that closes text[start], or -1."""
    depth, quoted = 0, False
    for i in range(start, len(text)):
        ch = text[i]
        if ch == "'":
            quoted = not quoted
        elif not quoted and ch == "(":
            depth += 1
        elif not quoted and ch == ")":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _plan_conditions(text: str, warnings: list[str]) -> list[exp.Expression]:
    """The parsed top-level parts of one plan condition; unreadable parts are warned about."""
    parsed = []
    for part in _conjuncts(_SUBPLAN.sub("NULL", text)):
        expression = _parse_expression(part, warnings)
        if expression is not None:
            parsed.append(expression)
    return parsed


def _parse_expression(text: str, warnings: list[str]) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(text, read="postgres")
    except sqlglot.errors.SqlglotError:
        warnings.append(f"could not parse plan expression: {text[:80]}")
        return None


def extract_from_plan(
    plan: object, catalog: Catalog, warnings: list[str]
) -> list[ColumnUse]:
    """Column uses found in an EXPLAIN (FORMAT JSON) plan. Problems are added to warnings."""
    if not (
        isinstance(plan, list)
        and plan
        and isinstance(plan[0], dict)
        and "Plan" in plan[0]
    ):
        warnings.append("plan has no 'Plan' node")
        return []
    nodes = list(_walk(plan[0]["Plan"]))
    aliases: dict[str, str] = {}
    plan_tables: list[str] = []
    for node in nodes:
        relation = node.get("Relation Name")
        if relation:
            table = relation.lower()
            aliases[(node.get("Alias") or relation).lower()] = table
            if table not in plan_tables:
                plan_tables.append(table)

    out = _Uses()
    for node in nodes:
        relation = node.get("Relation Name")
        scan_tables = [relation.lower()] if relation else plan_tables
        resolve = _sql_resolver(aliases, scan_tables, catalog)
        for key in _CONDITION_KEYS:
            text = node.get(key)
            if text:
                for condition in _plan_conditions(text, warnings):
                    visit_predicate(condition, resolve, out)
        for key, role in (("Group Key", "group"), ("Sort Key", "order")):
            for text in node.get(key) or []:
                parsed = _parse_expression(_DIRECTION.sub("", text).strip(), warnings)
                column = as_column(parsed)
                if column is not None:
                    out.add(resolve(column), role)
    return out.items()


# ---------- both together ----------


def extract_column_uses(sql: str, plan: object | None, catalog: Catalog) -> Extraction:
    """Union of the uses found in the SQL and in the plan, with warnings for anything skipped."""
    warnings: list[str] = []
    merged: dict[ColumnUse, None] = {}
    try:
        for use in extract_from_sql(sql, catalog):
            merged.setdefault(use, None)
    except sqlglot.errors.SqlglotError as exc:
        warnings.append(
            f"SQL could not be parsed, using the plan only: {str(exc)[:80]}"
        )
    if plan is None:
        warnings.append("no plan stored, using the SQL only")
    else:
        for use in extract_from_plan(plan, catalog, warnings):
            merged.setdefault(use, None)
    return Extraction(tuple(merged), tuple(warnings))
