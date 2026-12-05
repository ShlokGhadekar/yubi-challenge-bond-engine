"""Coupon schedule and cash-flow generation (exact arithmetic).

Schedules are rolled *backwards from maturity* on a fixed grid
``grid_date(maturity, k)``, which is the market convention and guarantees that
any irregularity (stub) sits at the front where the term sheet defines it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from functools import lru_cache

from .calendar import HolidayCalendar
from .daycount import grid_date, period_fraction, year_fraction
from .instrument import Bond, CouponBasis, TermSheetError

__all__ = ["CashFlow", "build_cashflows"]


@dataclass(frozen=True)
class CashFlow:
    index: int
    accrual_start: date
    accrual_end: date  # unadjusted coupon date (accrual & STREET discounting use this)
    payment_date: date  # business-day adjusted (cash actually moves; XIRR uses this)
    grid_index: int  # accrual_end == grid_date(maturity, grid_index)
    regular: bool
    period_length: Fraction  # measured in coupon periods; exactly 1 when regular
    outstanding: Fraction  # principal outstanding during the period, per 100 original face
    coupon: Fraction  # per 100 original face
    principal: Fraction  # per 100 original face (includes redemption premium at maturity)
    amount: Fraction  # coupon + principal
    amount_f: float  # float(amount), cached for the kernel
    principal_f: float


def _coupon_ends(bond: Bond) -> list[tuple[int, date]]:
    """(grid_index, unadjusted coupon date) pairs, ascending."""
    m = bond.months
    if bond.frequency == 0:
        return [(0, bond.maturity_date)]
    ends: list[tuple[int, date]] = []
    for k in range(100_000):
        d = grid_date(bond.maturity_date, k, m, bond.eom)
        if d <= bond.issue_date:
            break
        if bond.first_coupon_date is not None and d < bond.first_coupon_date:
            break
        ends.append((k, d))
    else:  # pragma: no cover
        raise TermSheetError(f"{bond.bond_id}: schedule exceeds 100000 periods")
    if bond.first_coupon_date is not None and ends[-1][1] != bond.first_coupon_date:
        raise TermSheetError(
            f"{bond.bond_id}: first_coupon_date {bond.first_coupon_date} is not on the "
            f"maturity roll (nearest grid date {ends[-1][1]})"
        )
    ends.reverse()
    return ends


@lru_cache(maxsize=65_536)
def build_cashflows(bond: Bond, calendar: HolidayCalendar) -> tuple[CashFlow, ...]:
    m = bond.months
    rate = Fraction(bond.coupon_rate)
    freq = Fraction(bond.compounding)
    ends = _coupon_ends(bond)
    amort = {d: Fraction(a) for d, a in bond.amortization}
    end_dates = {d for _, d in ends}
    stray = sorted(set(amort) - end_dates)
    if stray:
        raise TermSheetError(f"{bond.bond_id}: amortization dates {stray} are not coupon dates")

    flows: list[CashFlow] = []
    outstanding = Fraction(100)
    start = bond.issue_date
    last_pay: date | None = None
    for n, (gi, end) in enumerate(ends):
        notional_start = grid_date(bond.maturity_date, gi + 1, m, bond.eom)
        regular = notional_start == start
        # A regular period is one notional period by definition: skip the measurement.
        plen = Fraction(1) if regular else period_fraction(
            bond.day_count, start, end, anchor=bond.maturity_date, end_index=gi, months=m, eom=bond.eom
        )
        if plen < 0:
            raise TermSheetError(f"{bond.bond_id}: negative accrual period {start}..{end}")
        # plen == 0 is legitimate: e.g. a 30 Dec -> 31 Dec stub measures 0 days under 30E/360.
        if bond.frequency == 0:
            coupon = Fraction(0)
        elif bond.effective_coupon_basis is CouponBasis.REGULAR:
            coupon = outstanding * rate * plen / freq
        else:
            yf = year_fraction(
                bond.day_count, start, end, anchor=bond.maturity_date, end_index=gi, months=m, eom=bond.eom
            )
            coupon = outstanding * rate * yf
        is_last = n == len(ends) - 1
        if is_last:
            principal = outstanding * Fraction(bond.redemption) / 100
            pay = calendar.adjust(end, bond.effective_redemption_bdc)
        else:
            principal = amort.get(end, Fraction(0))
            pay = calendar.adjust(end, bond.business_day_convention)
        if last_pay is not None and pay <= last_pay:
            raise TermSheetError(
                f"{bond.bond_id}: business-day adjustment collapses payments on {last_pay} and {pay}"
            )
        flows.append(
            CashFlow(
                index=n,
                accrual_start=start,
                accrual_end=end,
                payment_date=pay,
                grid_index=gi,
                regular=regular,
                period_length=plen,
                outstanding=outstanding,
                coupon=coupon,
                principal=principal,
                amount=coupon + principal,
                amount_f=float(coupon + principal),
                principal_f=float(principal),
            )
        )
        if not is_last:
            outstanding -= principal
        start, last_pay = end, pay
    return tuple(flows)
