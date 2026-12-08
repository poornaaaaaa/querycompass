"""Estimate the selectivity of predicates on one column from pg_stats, the way the planner does.

Selectivity = the fraction of the table's rows that satisfy the predicate (0 to 1).

EQUALITY   value in the most-common-values list: its stored frequency.
           otherwise: the share of rows not covered by the common values, spread evenly over the
           remaining distinct values, never more than the rarest common value.
           IN (a, b, ...): the sum over the values, at most 1.
RANGE      P(column < v) = frequency of the common values below v
                           + (fraction of the histogram below v) * (share of rows in the histogram),
           where the histogram fraction counts whole bins and interpolates linearly inside the
           bin that holds v. A range is P(upper) - P(lower).
Ranges work for numbers and for dates/timestamps. For other types (text) a range is not estimated
and None is returned: a missing value is better than a wrong one.

Independence is NOT assumed here: this module only looks at one column. The caller multiplies
columns together (which is the planner's own independence assumption, stated in docs/features.md).
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

from querycompass.features.predicates import Predicate
from querycompass.features.stats import ColumnStats

_EPOCH = datetime(1970, 1, 1)


def _float(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _days(text: str) -> float | None:
    """A date or timestamp in ISO text as days since 1970-01-01 (fractions are the time of day)."""
    try:
        moment = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    if moment.tzinfo is not None:
        moment = moment.astimezone().replace(tzinfo=None)
    return (moment - _EPOCH).total_seconds() / 86400.0


def kind_of(column: ColumnStats) -> str | None:
    """'num', 'date' or 'text', judged from the stored common values and histogram bounds."""
    sample = [value for value, _ in column.mcv] + list(column.histogram)
    if not sample:
        return None
    if all(_float(v) is not None for v in sample):
        return "num"
    if all(_days(v) is not None for v in sample):
        return "date"
    return "text"


def to_number(kind: str | None, text: str) -> float | None:
    if kind == "num":
        return _float(text)
    if kind == "date":
        return _days(text)
    return None


def _same(kind: str | None, a: str, b: str) -> bool:
    if kind == "num":
        x, y = _float(a), _float(b)
        return x is not None and y is not None and x == y
    return a.rstrip() == b.rstrip()  # char(n) values come padded with blanks


def eq_selectivity(column: ColumnStats, rows: float, value: str) -> float:
    kind = kind_of(column)
    for common, frequency in column.mcv:
        if _same(kind, common, value):
            return frequency
    common_total = sum(f for _, f in column.mcv)
    other_distinct = max(column.distinct(rows) - len(column.mcv), 1.0)
    estimate = max(0.0, 1.0 - common_total - column.null_frac) / other_distinct
    if column.mcv:
        estimate = min(estimate, min(f for _, f in column.mcv))
    return estimate


def in_selectivity(column: ColumnStats, rows: float, values: Iterable[str]) -> float:
    seen: list[str] = []
    for value in values:
        if value not in seen:
            seen.append(value)
    return min(1.0, sum(eq_selectivity(column, rows, v) for v in seen))


def _histogram_fraction_below(bounds: list[float], v: float) -> float:
    bins = len(bounds) - 1
    if bins < 1:
        return 0.0
    if v <= bounds[0]:
        return 0.0
    if v >= bounds[-1]:
        return 1.0
    for i in range(bins):
        low, high = bounds[i], bounds[i + 1]
        if low <= v < high:
            inside = (v - low) / (high - low) if high > low else 0.0
            return (i + inside) / bins
    return 1.0


def _mass_below(column: ColumnStats, kind: str, v: float, inclusive: bool) -> float:
    """P(column < v), or P(column <= v) when inclusive."""
    common_below = 0.0
    for text, frequency in column.mcv:
        x = to_number(kind, text)
        if x is not None and (x < v or (inclusive and x == v)):
            common_below += frequency
    common_total = sum(f for _, f in column.mcv)
    histogram_share = max(0.0, 1.0 - column.null_frac - common_total)
    bounds = [
        b for b in (to_number(kind, t) for t in column.histogram) if b is not None
    ]
    return common_below + histogram_share * _histogram_fraction_below(bounds, v)


def range_selectivity(
    column: ColumnStats,
    low: str | None = None,
    high: str | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = False,
) -> float | None:
    """P(low <(=) column <(=) high). None if the column type or a bound cannot be handled."""
    kind = kind_of(column)
    if kind not in ("num", "date"):
        return None
    lower = 0.0
    if low is not None:
        x = to_number(kind, low)
        if x is None:
            return None
        lower = _mass_below(column, kind, x, inclusive=not low_inclusive)
    upper = 1.0 - column.null_frac
    if high is not None:
        x = to_number(kind, high)
        if x is None:
            return None
        upper = _mass_below(column, kind, x, inclusive=high_inclusive)
    return min(1.0, max(0.0, upper - lower))


def column_selectivity(
    column: ColumnStats, rows: float, predicates: Iterable[Predicate]
) -> float | None:
    """Selectivity of all the predicates on ONE column (they are combined as one condition).

    An equality or IN predicate decides (the first one is used). Otherwise the range bounds are
    intersected: the highest lower bound and the lowest upper bound win. None means no predicate
    on the column could be estimated.
    """
    predicates = list(predicates)
    equal = [p for p in predicates if p.op in ("=", "in")]
    if equal:
        return in_selectivity(column, rows, equal[0].values)
    kind = kind_of(column)
    low = high = None  # (number, text, inclusive)
    for p in predicates:
        number = to_number(kind, p.values[0])
        if number is None:
            return None
        bound = (number, p.values[0], p.op in (">=", "<="))
        lower_bound = p.op in (">", ">=")
        upper_bound = p.op in ("<", "<=")
        if lower_bound and (
            low is None or number > low[0] or (number == low[0] and not bound[2])
        ):
            low = bound
        elif upper_bound and (
            high is None or number < high[0] or (number == high[0] and not bound[2])
        ):
            high = bound
    if low is None and high is None:
        return None
    return range_selectivity(
        column,
        low=None if low is None else low[1],
        high=None if high is None else high[1],
        low_inclusive=True if low is None else low[2],
        high_inclusive=False if high is None else high[2],
    )
