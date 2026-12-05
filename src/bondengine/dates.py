"""Pure calendar arithmetic. No business-day logic lives here (see calendar.py)."""

from __future__ import annotations

from datetime import date

__all__ = ["is_leap", "days_in_month", "is_month_end", "add_months", "contains_feb29"]

_DIM = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and is_leap(year):
        return 29
    return _DIM[month - 1]


def is_month_end(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(anchor: date, months: int, eom: bool = False) -> date:
    """Shift ``anchor`` by ``months`` calendar months.

    Day-of-month is clamped to the target month's length. With ``eom=True`` and an
    anchor that is itself a month end, the result is always a month end.

    Callers that build a coupon grid MUST always offset from the same anchor
    (``add_months(maturity, -k * step)``) rather than iterating month by month:
    iterating drifts (31 Mar -> 30 Sep -> 30 Mar ...), offsetting does not.
    """
    y, m0 = divmod(anchor.month - 1 + months, 12)
    year, month = anchor.year + y, m0 + 1
    dim = days_in_month(year, month)
    if eom and is_month_end(anchor):
        return date(year, month, dim)
    return date(year, month, min(anchor.day, dim))


def contains_feb29(start: date, end: date) -> bool:
    """True if a 29 February lies in the half-open interval (start, end]."""
    for year in range(start.year, end.year + 1):
        if is_leap(year):
            d = date(year, 2, 29)
            if start < d <= end:
                return True
    return False
