"""Seeded synthetic bond universe for out-of-sample tests and benchmarks.

Covers every day count, frequency (incl. zero coupons), yield convention,
long/short front stubs, end-of-month rolls, amortisers, ex-coupon windows and
negative-to-distressed yields. Nothing here is consulted by the engine itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from .calendar import WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from .dates import add_months, days_in_month
from .daycount import DayCount, grid_date
from .instrument import Bond, YieldConvention
from .pricing import SettlementError

__all__ = ["SyntheticCase", "random_bond", "random_universe"]

_DAYCOUNTS = list(DayCount)
_BDCS = list(BusinessDayConvention)


@dataclass(frozen=True)
class SyntheticCase:
    bond: Bond
    settle: date
    true_yield: float


def random_bond(rng: np.random.Generator, idx: int) -> Bond:
    freq = int(rng.choice([0, 1, 2, 4, 12], p=[0.08, 0.25, 0.45, 0.17, 0.05]))
    issue = date(2012, 1, 1) + timedelta(days=int(rng.integers(0, 4000)))
    months = int(rng.integers(3, 480))
    maturity = add_months(issue, months)
    if rng.random() < 0.25:  # month-end maturities exercise EOM rolls
        maturity = date(maturity.year, maturity.month, days_in_month(maturity.year, maturity.month))
    elif rng.random() < 0.5:
        maturity += timedelta(days=int(rng.integers(1, 27)))
    coupon = Decimal(0) if freq == 0 else Decimal(int(rng.integers(0, 1600))) / Decimal(10_000)
    dc = _DAYCOUNTS[int(rng.integers(len(_DAYCOUNTS)))]
    yc = [YieldConvention.STREET, YieldConvention.XIRR, YieldConvention.CONTINUOUS][
        int(rng.choice(3, p=[0.6, 0.3, 0.1]))
    ]
    eom = bool(rng.random() < 0.8)
    first_coupon = None
    amort: tuple[tuple[date, Decimal], ...] = ()
    if freq:
        step = 12 // freq
        ends = []
        k = 0
        while (d := grid_date(maturity, k, step, eom)) > issue:
            ends.append(d)
            k += 1
        ends.reverse()
        if len(ends) >= 3 and rng.random() < 0.15:
            first_coupon = ends[1]  # long front stub
            ends = ends[1:]
        if len(ends) >= 4 and rng.random() < 0.12:
            picks = sorted(rng.choice(len(ends) - 2, size=2, replace=False) + 1)
            amort = ((ends[picks[0]], Decimal("10")), (ends[picks[1]], Decimal("25")))
    return Bond(
        bond_id=f"SYN{idx:07d}",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=freq,
        day_count=dc,
        business_day_convention=_BDCS[int(rng.integers(len(_BDCS)))],
        eom=eom,
        first_coupon_date=first_coupon,
        ex_coupon_days=int(rng.choice([0, 0, 0, 7, 15])) if freq else 0,
        redemption=Decimal(100) if rng.random() < 0.9 else Decimal("101.5"),
        amortization=amort,
        yield_convention=yc,
    )


def random_universe(
    n_bonds: int,
    settles_per_bond: int,
    seed: int,
    calendar: HolidayCalendar = WEEKENDS_ONLY,
) -> list[SyntheticCase]:
    rng = np.random.default_rng(seed)
    out: list[SyntheticCase] = []
    for i in range(n_bonds):
        bond = random_bond(rng, i)
        life = (bond.maturity_date - bond.issue_date).days
        for _ in range(settles_per_bond):
            settle = bond.issue_date + timedelta(days=int(rng.integers(0, max(life - 1, 1))))
            y = float(rng.uniform(-0.01, 0.20)) if rng.random() < 0.97 else float(rng.uniform(0.2, 1.5))
            out.append(SyntheticCase(bond, settle, y))
    # validate settle dates lazily: callers skip SettlementError rows
    return out


def is_tradable(case: SyntheticCase, calendar: HolidayCalendar = WEEKENDS_ONLY) -> bool:
    from .pricing import settlement_view

    try:
        settlement_view(case.bond, case.settle, calendar)
        return True
    except SettlementError:
        return False
