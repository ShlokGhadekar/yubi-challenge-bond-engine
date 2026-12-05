"""Day-count conventions, computed as exact rationals.

Every fraction is built from integer day counts and returned as a
:class:`fractions.Fraction`. Floats are produced only at the boundary of the
numerical kernel, so the same inputs feed both the float64 engine and the
arbitrary-precision reference pricer (``reference.py``) with no drift.

References: ISDA 2006 Definitions s4.16, ICMA Rule 251, SIFMA (SIA) 30/360.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from fractions import Fraction

from .dates import add_months, contains_feb29, days_in_month, is_leap

__all__ = ["DayCount", "day_measure", "year_fraction", "period_fraction", "grid_date"]


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    # Actual/Actual AFB: 366 denominator if a 29 Feb falls inside the period.
    # This is the rule SEBI prescribes for Indian corporate bonds (2016 circular on
    # uniform day-count): interest for a period containing 29 Feb uses 366 days.
    ACT_ACT_AFB = "ACT/ACT AFB"
    THIRTY_360_BB = "30/360"  # ISDA 4.16(f) Bond Basis
    THIRTY_360_US = "30/360 US"  # SIFMA, with end-of-February rules
    THIRTY_E_360 = "30E/360"  # ISDA 4.16(g) Eurobond basis

    @property
    def is_thirty_360(self) -> bool:
        return self in (DayCount.THIRTY_360_BB, DayCount.THIRTY_360_US, DayCount.THIRTY_E_360)

    @property
    def needs_period(self) -> bool:
        return self is DayCount.ACT_ACT_ICMA


def _is_last_feb(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def _days_30_360(dc: DayCount, d1: date, d2: date) -> int:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if dc is DayCount.THIRTY_E_360:
        dd1, dd2 = min(dd1, 30), min(dd2, 30)
    elif dc is DayCount.THIRTY_360_BB:
        dd1 = min(dd1, 30)
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    elif dc is DayCount.THIRTY_360_US:
        if _is_last_feb(d1) and _is_last_feb(d2):
            dd2 = 30
        if _is_last_feb(d1):
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    else:  # pragma: no cover - guarded by callers
        raise ValueError(dc)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def day_measure(dc: DayCount, d1: date, d2: date) -> int:
    """Number of 'days' between dates under the convention's day-counting rule."""
    if dc.is_thirty_360:
        return _days_30_360(dc, d1, d2)
    return (d2 - d1).days


def grid_date(anchor: date, index: int, months: int, eom: bool) -> date:
    """The ``index``-th coupon date counted backwards from ``anchor`` (index 0 = anchor)."""
    return add_months(anchor, -index * months, eom)


def period_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    anchor: date,
    end_index: int,
    months: int,
    eom: bool,
) -> Fraction:
    """Length of [d1, d2] measured in coupon periods (ICMA notional-period method).

    ``[d1, d2]`` must lie inside the coupon period ending on
    ``grid_date(anchor, end_index)``. Irregular (stub) periods are split along
    the notional grid; each piece is measured against its own notional period.
    A regular period therefore measures exactly ``Fraction(1)``.
    """
    if d2 < d1:
        raise ValueError(f"period_fraction: d2 {d2} before d1 {d1}")
    total = Fraction(0)
    j = end_index
    pe = grid_date(anchor, j, months, eom)
    if d2 > pe:
        raise ValueError(f"period_fraction: {d2} beyond period end {pe}")
    for _ in range(10_000):
        ps = grid_date(anchor, j + 1, months, eom)
        lo, hi = max(d1, ps), min(d2, pe)
        if hi > lo:
            denom = day_measure(dc, ps, pe)
            if denom <= 0:
                raise ValueError(f"degenerate notional period {ps}..{pe}")
            total += Fraction(day_measure(dc, lo, hi), denom)
        if ps <= d1:
            return total
        j, pe = j + 1, ps
    raise ValueError("period_fraction: stub longer than 10000 notional periods")


def _act_act_isda(d1: date, d2: date) -> Fraction:
    if d1.year == d2.year:
        return Fraction((d2 - d1).days, 366 if is_leap(d1.year) else 365)
    total = Fraction((date(d1.year + 1, 1, 1) - d1).days, 366 if is_leap(d1.year) else 365)
    total += d2.year - d1.year - 1
    total += Fraction((d2 - date(d2.year, 1, 1)).days, 366 if is_leap(d2.year) else 365)
    return total


def _act_act_afb(d1: date, d2: date) -> Fraction:
    whole = 0
    end = d2
    while True:
        prev = add_months(d2, -12 * (whole + 1))
        if prev < d1:
            break
        whole += 1
        end = prev
    denom = 366 if contains_feb29(d1, end) else 365
    return whole + Fraction((end - d1).days, denom)


def year_fraction(
    dc: DayCount,
    d1: date,
    d2: date,
    *,
    anchor: date | None = None,
    end_index: int | None = None,
    months: int | None = None,
    eom: bool = False,
) -> Fraction:
    """Exact year fraction for ``d1 <= d2``.

    ACT/ACT ICMA needs the coupon grid (``anchor``, ``end_index``, ``months``).
    """
    if d2 < d1:
        raise ValueError(f"year_fraction: d2 {d2} before d1 {d1}")
    if dc is DayCount.ACT_360:
        return Fraction((d2 - d1).days, 360)
    if dc is DayCount.ACT_365F:
        return Fraction((d2 - d1).days, 365)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc is DayCount.ACT_ACT_AFB:
        return _act_act_afb(d1, d2)
    if dc.is_thirty_360:
        return Fraction(_days_30_360(dc, d1, d2), 360)
    if dc is DayCount.ACT_ACT_ICMA:
        if anchor is None or end_index is None or not months:
            raise ValueError("ACT/ACT ICMA requires the coupon grid (anchor, end_index, months)")
        pf = period_fraction(dc, d1, d2, anchor=anchor, end_index=end_index, months=months, eom=eom)
        return pf * Fraction(months, 12)
    raise ValueError(f"unsupported day count {dc}")  # pragma: no cover
