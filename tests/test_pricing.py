"""Pricing: external parity, financial invariants, edge cases."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest
from conftest import synthetic_cases
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.calendar import WEEKENDS_ONLY, BusinessDayConvention as BDC
from bondengine.daycount import DayCount
from bondengine.instrument import Bond, CouponBasis, YieldConvention
from bondengine.pricing import (
    NoSolutionError,
    SettlementError,
    analytics_from_clean,
    analytics_from_yield,
    kernel,
    settlement_view,
    solve_yield,
)
from bondengine.schedule import build_cashflows

D = date
CAL = WEEKENDS_ONLY


def bond(**kw) -> Bond:
    base = dict(
        bond_id="B",
        issue_date=D(2020, 1, 15),
        maturity_date=D(2030, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.THIRTY_360_US,
        business_day_convention=BDC.UNADJUSTED,
    )
    base.update(kw)
    return Bond(**base)


# ------------------------------------------------------------ external parity


def test_excel_price_documentation_example():
    # Microsoft Excel PRICE() documented example: 94.63436162
    b = bond(issue_date=D(2007, 11, 15), maturity_date=D(2017, 11, 15), coupon_rate=Decimal("0.0575"))
    a = analytics_from_yield(b, D(2008, 2, 15), 0.065, CAL)
    assert a.clean == pytest.approx(94.63436162, abs=5e-9)


def test_excel_yield_documentation_example():
    # Microsoft Excel YIELD() documented example: price 95.04287 -> 6.5% (price is rounded to 5dp)
    b = bond(issue_date=D(2006, 11, 15), maturity_date=D(2016, 11, 15), coupon_rate=Decimal("0.0575"))
    a = analytics_from_clean(b, D(2008, 2, 15), 95.04287, CAL)
    assert a.yield_ == pytest.approx(0.065, abs=1e-6)


def test_excel_xirr_documentation_example():
    # Microsoft Excel XIRR() documented example: 0.373362535
    t0 = D(2008, 1, 1)
    flows = [(D(2008, 3, 1), 2750), (D(2008, 10, 30), 4250), (D(2009, 2, 15), 3250), (D(2009, 4, 1), 2750)]
    times = [(d - t0).days / 365 for d, _ in flows]
    y, _ = solve_yield(times, [a for _, a in flows], 1, 10_000.0)
    assert y == pytest.approx(0.373362535, abs=1e-8)  # Excel iterates to ~1e-8


def test_textbook_ten_year_bond_on_coupon_date():
    # 10y 6% semi-annual at 8%: 3 * a(20, 4%) + 100 * 1.04^-20
    b = bond(issue_date=D(2020, 1, 15), maturity_date=D(2030, 1, 15))
    a = analytics_from_yield(b, D(2020, 1, 15), 0.08, CAL)
    expected = 3 * (1 - 1.04**-20) / 0.04 + 100 * 1.04**-20
    assert a.clean == pytest.approx(expected, abs=1e-10)
    assert a.accrued == 0


# ------------------------------------------------------------ invariants (property-based)


@given(synthetic_cases())
def test_yield_price_yield_round_trip(case):
    a = analytics_from_yield(case.bond, case.settle, case.true_yield, CAL)
    assume(a.dirty > 1e-6)
    back = analytics_from_clean(case.bond, case.settle, a.clean, CAL)
    assert back.yield_ == pytest.approx(case.true_yield, abs=1e-9)
    assert back.dirty == pytest.approx(a.dirty, rel=1e-12)


@given(synthetic_cases(), st.floats(min_value=20, max_value=180))
def test_price_yield_price_round_trip(case, clean):
    try:
        a = analytics_from_clean(case.bond, case.settle, clean, CAL)
    except NoSolutionError:
        return  # price outside the admissible yield domain is a valid rejection
    again = analytics_from_yield(case.bond, case.settle, a.yield_, CAL)
    assert again.clean == pytest.approx(clean, abs=1e-9)


@given(synthetic_cases())
def test_price_strictly_decreasing_and_convex_in_yield(case):
    view = settlement_view(case.bond, case.settle, CAL)
    t, amt = view.times_f(), view.amounts_f()
    ys = [-0.01 + 0.03 * i for i in range(8)]
    ps = [kernel(t, amt, view.m, y)[0] for y in ys]
    assert all(p1 > p2 for p1, p2 in zip(ps, ps[1:]))
    assert all(ps[i - 1] - 2 * ps[i] + ps[i + 1] > -1e-9 for i in range(1, len(ps) - 1))


@given(synthetic_cases())
def test_accrued_interest_bounds_and_identity(case):
    view = settlement_view(case.bond, case.settle, CAL)
    a = analytics_from_yield(case.bond, case.settle, case.true_yield, CAL)
    assert a.dirty == pytest.approx(a.clean + a.accrued, abs=1e-12)
    cur = build_cashflows(case.bond, CAL)[view.period_index]
    coupon_per_100 = float(cur.coupon * 100 / view.outstanding)
    if view.ex_coupon:
        assert -coupon_per_100 - 1e-12 <= a.accrued <= 1e-12
    else:
        assert -1e-12 <= a.accrued <= coupon_per_100 + 1e-12


@given(synthetic_cases())
def test_analytic_risk_matches_finite_difference(case):
    b, s, y = case.bond, case.settle, case.true_yield
    h = 1e-5
    a = analytics_from_yield(b, s, y, CAL)
    up = analytics_from_yield(b, s, y + h, CAL).dirty
    dn = analytics_from_yield(b, s, y - h, CAL).dirty
    fd_mod = -(up - dn) / (2 * h * a.dirty)
    fd_conv = (up - 2 * a.dirty + dn) / (h * h * a.dirty)
    assert a.modified_duration == pytest.approx(fd_mod, rel=1e-6, abs=1e-8)
    assert a.convexity == pytest.approx(fd_conv, rel=1e-3, abs=1e-3)
    assert a.dv01 == pytest.approx(a.modified_duration * a.dirty * 1e-4, rel=1e-12)
    assert a.yield_elasticity == pytest.approx(-a.modified_duration * y, rel=1e-12, abs=1e-15)
    view = settlement_view(b, s, CAL)
    horizon = view.times_f()[-1] / (view.m or 1)
    assert 0 <= a.macaulay_duration <= horizon + 1e-12


@given(synthetic_cases())
def test_par_bond_prices_at_par_on_coupon_date(case):
    b = case.bond
    assume(b.frequency > 0 and b.coupon_rate > 0)
    b = replace(b, yield_convention=YieldConvention.STREET, ex_coupon_days=0, redemption=Decimal(100),
                coupon_basis=CouponBasis.REGULAR, business_day_convention=BDC.UNADJUSTED, redemption_bdc=None)
    flows = build_cashflows(b, CAL)
    regular_after = [cf for cf in flows[1:] if cf.regular]
    assume(regular_after)
    settle = regular_after[len(regular_after) // 2].accrual_start
    a = analytics_from_yield(b, settle, float(b.coupon_rate), CAL)
    assert a.accrued == 0
    assert a.clean == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_macaulay_equals_time_to_maturity():
    z = bond(frequency=0, coupon_rate=Decimal(0), day_count=DayCount.ACT_365F,
             yield_convention=YieldConvention.XIRR, maturity_date=D(2031, 7, 1))
    s = D(2026, 12, 7)
    a = analytics_from_yield(z, s, 0.07, CAL)
    assert a.macaulay_duration == pytest.approx((D(2031, 7, 1) - s).days / 365, rel=1e-14)


# ------------------------------------------------------------ conventions & edge cases


def test_sebi_afb_coupon_is_exact_in_leap_year_but_act365f_is_not():
    afb = bond(day_count=DayCount.ACT_ACT_AFB, frequency=1, issue_date=D(2024, 12, 20),
               maturity_date=D(2029, 12, 20), coupon_rate=Decimal("0.0875"))
    f365 = replace(afb, day_count=DayCount.ACT_365F)
    leap = lambda b: next(cf for cf in build_cashflows(b, CAL) if cf.accrual_end == D(2028, 12, 20))
    assert leap(afb).coupon == Decimal("8.75")
    assert float(leap(f365).coupon) == pytest.approx(8.75 * 366 / 365)


def test_ex_coupon_window_gives_negative_accrued_and_drops_coupon():
    b = bond(frequency=1, day_count=DayCount.ACT_ACT_AFB, ex_coupon_days=15,
             issue_date=D(2024, 12, 20), maturity_date=D(2029, 12, 20), coupon_rate=Decimal("0.0875"),
             yield_convention=YieldConvention.XIRR)
    inside = settlement_view(b, D(2026, 12, 7), CAL)
    outside = settlement_view(b, D(2026, 12, 4), CAL)
    assert inside.ex_coupon and not outside.ex_coupon
    assert inside.accrued < 0 < outside.accrued
    assert len(inside.amounts) == len(outside.amounts) - 1


def test_amortising_bond_quoted_per_100_outstanding():
    b = bond(frequency=4, day_count=DayCount.ACT_365F, issue_date=D(2023, 9, 30), maturity_date=D(2028, 9, 30),
             coupon_rate=Decimal("0.094"), amortization=((D(2026, 9, 30), Decimal(25)), (D(2027, 9, 30), Decimal(25))))
    v = settlement_view(b, D(2026, 12, 7), CAL)
    assert v.outstanding == 75
    assert float(sum(v.amounts)) > 100  # principal back to 100 per 100 outstanding, plus coupons
    principal_back = sum(float(cf.principal) for cf in build_cashflows(b, CAL) if cf.accrual_end > D(2026, 12, 7))
    assert principal_back == pytest.approx(75.0)


def test_negative_yield_supported():
    b = bond(frequency=1, coupon_rate=Decimal(0), day_count=DayCount.ACT_ACT_ICMA)
    a = analytics_from_clean(b, D(2026, 12, 7), 100.95, CAL)
    assert a.yield_ < 0


def test_distressed_price_solves_to_high_yield():
    a = analytics_from_clean(bond(coupon_rate=Decimal("0.12")), D(2028, 6, 1), 30.0, CAL)
    assert 1.0 < a.yield_ < 100


@pytest.mark.parametrize("settle", [D(2019, 12, 31), D(2030, 1, 15), D(2031, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(SettlementError):
        settlement_view(bond(), settle, CAL)


@pytest.mark.parametrize("clean", [0.0, -1.0, -1e-30, float("nan"), float("inf"), 1e9])
def test_unsolvable_prices_raise_cleanly(clean):
    with pytest.raises(NoSolutionError):
        analytics_from_clean(bond(), D(2026, 12, 7), clean, CAL)


@pytest.mark.parametrize("y", [-0.99, -0.5, float("nan"), 1e6])
def test_inadmissible_yields_rejected(y):
    with pytest.raises(NoSolutionError):
        analytics_from_yield(bond(), D(2026, 12, 7), y, CAL)


def test_settlement_one_day_before_maturity():
    a = analytics_from_clean(bond(), D(2030, 1, 14), 99.99, CAL)
    assert math.isfinite(a.yield_) and a.modified_duration < 0.01


def test_preceding_roll_paid_before_settlement_is_excluded():
    # Coupon 15 Mar 2026 (Sun) rolled PRECEDING to Fri 13 Mar; settling Sat 14 Mar must not receive it.
    b = bond(issue_date=D(2025, 3, 15), maturity_date=D(2030, 3, 15), business_day_convention=BDC.PRECEDING)
    v = settlement_view(b, D(2026, 3, 14), CAL)
    assert v.ex_coupon and v.accrued < 0
