"""Settlement analytics: accrued interest, price <-> yield, risk measures.

The kernel prices ``P(y) = sum_k a_k * DF(y, t_k)`` with

* ``m > 0``:  ``DF = (1 + y/m) ** -t``   (t in compounding periods)
* ``m == 0``: ``DF = exp(-y t)``          (t in years)

and returns P, dP/dy and d2P/dy2 analytically, so Newton steps and the risk
measures (duration, convexity, DV01, elasticity) share one code path.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache

from .calendar import HolidayCalendar
from .daycount import period_fraction, year_fraction
from .instrument import Bond, CouponBasis, YieldConvention
from .schedule import build_cashflows

__all__ = [
    "SettlementError",
    "NoSolutionError",
    "SettlementView",
    "Analytics",
    "settlement_view",
    "kernel",
    "solve_yield",
    "yield_bounds",
    "analytics_from_yield",
    "analytics_from_clean",
    "PRICE_TOL",
    "PRICE_TOL_REL",
    "MAX_ITER",
]

PRICE_TOL = 1e-11  # absolute, per 100 face (z-spread solver)
# Yield solver stops when |P(y) - target| <= PRICE_TOL_REL * target. A relative
# test stays meaningful for deep-discount prices where an absolute 1e-11 would
# accept a wide band of yields.
PRICE_TOL_REL = 1e-13
MAX_ITER = 100
Y_MAX = 100.0  # 10,000% p.a. -- anything beyond is a data error, not a market


class SettlementError(ValueError):
    """Settlement date is outside the bond's tradable life."""


class NoSolutionError(ValueError):
    """No yield in the admissible domain reproduces the quoted price."""


@dataclass(frozen=True)
class SettlementView:
    """Everything the numeric kernel needs for one (bond, settlement) pair.

    Stored compactly and exactly: STREET times are ``w + k`` (``w`` an exact
    rational period fraction, ``k`` integer offsets), XIRR/continuous times are
    ``days / 365``. Exact :class:`Fraction` sequences are materialised only on
    demand (reference pricer, audits); the float kernel reads the float views.
    """

    bond: Bond
    settle: date
    period_index: int
    accrued: Fraction  # per 100 outstanding (negative inside an ex-coupon window)
    ex_coupon: bool
    m: int  # compounding periods per year, 0 = continuous
    street: bool
    w: Fraction  # periods from settlement to the next coupon date (STREET)
    offsets: tuple[int, ...]  # coupon-period offset of each remaining flow
    days: tuple[int, ...]  # calendar days from settlement to each payment date
    amounts: tuple[Fraction, ...]  # per 100 outstanding, exact
    amounts_float: tuple[float, ...]
    next_coupon_date: date
    outstanding: Fraction  # per 100 original face

    @property
    def times(self) -> tuple[Fraction, ...]:
        """Kernel time units, exact: periods (STREET) or ACT/365 years."""
        if self.street:
            return tuple(self.w + k for k in self.offsets)
        return self.years

    @property
    def years(self) -> tuple[Fraction, ...]:
        return tuple(Fraction(d, 365) for d in self.days)

    def times_f(self) -> list[float]:
        if self.street:
            wf = float(self.w)
            return [wf + k for k in self.offsets]
        return [d / 365 for d in self.days]

    def years_f(self) -> list[float]:
        return [d / 365 for d in self.days]

    def amounts_f(self) -> list[float]:
        return list(self.amounts_float)


def settlement_view(bond: Bond, settle: date, calendar: HolidayCalendar) -> SettlementView:
    if settle < bond.issue_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settle} before issue {bond.issue_date}")
    flows = build_cashflows(bond, calendar)
    if settle >= bond.maturity_date or settle >= flows[-1].payment_date:
        raise SettlementError(f"{bond.bond_id}: settlement {settle} on/after maturity")

    i = bisect_right(_accrual_ends(bond, calendar), settle)
    cur = flows[i]
    gkw = dict(anchor=bond.maturity_date, end_index=cur.grid_index, months=bond.months, eom=bond.eom)
    if bond.frequency == 0:
        accrued = Fraction(0)
    elif bond.effective_coupon_basis is CouponBasis.REGULAR:
        elapsed = period_fraction(bond.day_count, cur.accrual_start, settle, **gkw)
        accrued = cur.coupon * elapsed / cur.period_length if cur.period_length else Fraction(0)
    else:
        yf = year_fraction(bond.day_count, cur.accrual_start, settle, **gkw)
        accrued = cur.outstanding * Fraction(bond.coupon_rate) * yf

    in_ex_window = bond.ex_coupon_days > 0 and settle >= cur.accrual_end - timedelta(days=bond.ex_coupon_days)
    already_paid = cur.payment_date <= settle  # PRECEDING-type roll paid before settlement
    ex_coupon = bond.frequency != 0 and (in_ex_window or already_paid)
    outstanding = cur.outstanding
    if ex_coupon:
        accrued -= cur.coupon

    street = bond.yield_convention is YieldConvention.STREET
    w = Fraction(0)
    if street:
        m = bond.compounding
        w = period_fraction(bond.day_count, settle, cur.accrual_end, **gkw)
    elif bond.yield_convention is YieldConvention.XIRR:
        m = 1
    else:
        m = 0

    offsets: list[int] = []
    days: list[int] = []
    amounts: list[Fraction] = []
    amounts_float: list[float] = []
    for j in range(i, len(flows)):
        cf = flows[j]
        amt, amt_f = cf.amount, cf.amount_f
        if j == i:
            if already_paid:
                outstanding -= cf.principal
                continue
            if ex_coupon:
                amt, amt_f = cf.principal, cf.principal_f
        if amt == 0:
            continue
        offsets.append(j - i)
        days.append((cf.payment_date - settle).days)
        amounts.append(amt)
        amounts_float.append(amt_f)
    if not amounts or outstanding <= 0:
        raise SettlementError(f"{bond.bond_id}: no cash flows remain after {settle}")

    if outstanding != 100:
        scale = Fraction(100) / outstanding
        accrued *= scale
        amounts = [a * scale for a in amounts]
        amounts_float = [float(a) for a in amounts]
    return SettlementView(
        bond=bond,
        settle=settle,
        period_index=i,
        accrued=accrued,
        ex_coupon=ex_coupon,
        m=m,
        street=street,
        w=w,
        offsets=tuple(offsets),
        days=tuple(days),
        amounts=tuple(amounts),
        amounts_float=tuple(amounts_float),
        next_coupon_date=cur.accrual_end,
        outstanding=outstanding,
    )


@lru_cache(maxsize=65_536)
def _accrual_ends(bond: Bond, calendar: HolidayCalendar) -> tuple[date, ...]:
    return tuple(cf.accrual_end for cf in build_cashflows(bond, calendar))


# --------------------------------------------------------------------------- kernel


Y_MIN = -0.5  # -50% p.a.: below this a quote is a data error, not a market


def yield_bounds(m: int) -> float:
    """Lowest admissible yield (exclusive). -50% also keeps 1 + y/m well above 0 for m >= 1."""
    return Y_MIN


def kernel(times: Sequence[float], amounts: Sequence[float], m: int, y: float) -> tuple[float, float, float]:
    """Return (P, dP/dy, d2P/dy2)."""
    p = d1 = d2 = 0.0
    if m > 0:
        base = 1.0 + y / m
        if base <= 0.0:
            raise ValueError(f"yield {y} outside domain for compounding {m}")
        lb = math.log(base)
        inv = 1.0 / (m * base)
        for t, a in zip(times, amounts):
            pv = a * math.exp(-t * lb)
            g = -t * inv
            p += pv
            d1 += pv * g
            d2 += pv * (g * g + t * inv * inv)
    else:
        for t, a in zip(times, amounts):
            pv = a * math.exp(-y * t)
            p += pv
            d1 -= pv * t
            d2 += pv * t * t
    return p, d1, d2


def _approx_yield(times: Sequence[float], amounts: Sequence[float], m: int, target: float) -> float:
    """Closed-form starting point: total-return-per-year approximation."""
    horizon_years = max(times[-1] / m if m > 0 else times[-1], 1e-6)
    total = sum(amounts)
    return (total / target) ** (1.0 / horizon_years) - 1.0 if target > 0 else 0.05


def solve_yield(
    times: Sequence[float], amounts: Sequence[float], m: int, target_dirty: float
) -> tuple[float, int]:
    """Safeguarded Newton: Newton steps inside a maintained bracket, bisection fallback.

    P(y) is strictly decreasing and convex on the domain, so the root is unique
    when it exists. Returns (yield, iterations).
    """
    if not math.isfinite(target_dirty) or target_dirty <= 0:
        raise NoSolutionError(f"dirty price {target_dirty} must be positive and finite")
    lo = yield_bounds(m)
    p_lo = kernel(times, amounts, m, lo)[0]
    if p_lo < target_dirty:
        raise NoSolutionError(f"price {target_dirty:.6f} implies yield below {lo:.2%}")
    hi = 1.0
    while kernel(times, amounts, m, hi)[0] > target_dirty:
        hi *= 2.0
        if hi > Y_MAX:
            raise NoSolutionError(f"price {target_dirty:.6f} implies yield above {Y_MAX:.0%}")

    y = min(max(_approx_yield(times, amounts, m, target_dirty), lo), hi)
    for it in range(1, MAX_ITER + 1):
        p, dp, _ = kernel(times, amounts, m, y)
        f = p - target_dirty
        if abs(f) <= PRICE_TOL_REL * target_dirty:
            return y, it
        if f > 0:
            lo = y  # price too high -> yield must rise
        else:
            hi = y
        step_ok = dp < 0.0
        y_new = y - f / dp if step_ok else 0.5 * (lo + hi)
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if hi - lo <= 1e-15 * max(1.0, abs(y)):
            return y_new, it
        y = y_new
    raise NoSolutionError(f"yield solver did not converge in {MAX_ITER} iterations")


# --------------------------------------------------------------------------- analytics


@dataclass(frozen=True)
class Analytics:
    bond_id: str
    settle: date
    yield_: float
    clean: float
    dirty: float
    accrued: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float  # price change per 100 for a 1bp fall in yield
    yield_elasticity: float  # (dP/P)/(dy/y) = -ModDur * y
    ex_coupon: bool
    next_coupon_date: date
    iterations: int = 0


def _analytics(view: SettlementView, y: float, iterations: int) -> Analytics:
    t, a = view.times_f(), view.amounts_f()
    p, d1, d2 = kernel(t, a, view.m, y)
    mod = -d1 / p
    mac = mod * (1.0 + y / view.m) if view.m > 0 else mod
    accrued = float(view.accrued)
    return Analytics(
        bond_id=view.bond.bond_id,
        settle=view.settle,
        yield_=y,
        clean=p - accrued,
        dirty=p,
        accrued=accrued,
        macaulay_duration=mac,
        modified_duration=mod,
        convexity=d2 / p,
        dv01=-d1 * 1e-4,
        yield_elasticity=d1 * y / p,
        ex_coupon=view.ex_coupon,
        next_coupon_date=view.next_coupon_date,
        iterations=iterations,
    )


def analytics_from_yield(bond: Bond, settle: date, y: float, calendar: HolidayCalendar) -> Analytics:
    view = settlement_view(bond, settle, calendar)
    if not math.isfinite(y) or y <= yield_bounds(view.m) or y > Y_MAX:
        raise NoSolutionError(f"yield {y} outside admissible domain")
    return _analytics(view, y, 0)


def analytics_from_clean(bond: Bond, settle: date, clean: float, calendar: HolidayCalendar) -> Analytics:
    if not math.isfinite(clean) or clean <= 0:
        raise NoSolutionError(f"clean price {clean} must be positive and finite")
    view = settlement_view(bond, settle, calendar)
    dirty = clean + float(view.accrued)
    y, its = solve_yield(view.times_f(), view.amounts_f(), view.m, dirty)
    return _analytics(view, y, its)
