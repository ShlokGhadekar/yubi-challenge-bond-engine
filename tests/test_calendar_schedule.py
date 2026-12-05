"""Calendars, schedules and cash-flow invariants."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import pytest
from conftest import synthetic_cases
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendar import WEEKENDS_ONLY, BusinessDayConvention as BDC, HolidayCalendar
from bondengine.daycount import DayCount
from bondengine.instrument import Bond, CouponBasis, TermSheetError
from bondengine.schedule import build_cashflows

D = date
CAL = HolidayCalendar("T", frozenset({D(2026, 12, 25), D(2026, 12, 31), D(2027, 1, 1)}))


@given(st.dates(min_value=D(2000, 1, 1), max_value=D(2080, 1, 1)), st.sampled_from(list(BDC)))
def test_adjusted_dates_are_business_days(d, bdc):
    adj = CAL.adjust(d, bdc)
    if bdc is BDC.UNADJUSTED:
        assert adj == d
        return
    assert CAL.is_business_day(adj)
    assert abs((adj - d).days) <= 7
    if bdc is BDC.FOLLOWING:
        assert adj >= d
    if bdc is BDC.PRECEDING:
        assert adj <= d
    if bdc in (BDC.MODIFIED_FOLLOWING, BDC.MODIFIED_PRECEDING):
        assert adj.month == d.month


def test_modified_following_rolls_back_at_month_end():
    # Thu 31 Dec 2026 is a holiday; following = Mon 4 Jan 2027 (next month) -> roll back to Wed 30 Dec.
    assert CAL.adjust(D(2026, 12, 31), BDC.FOLLOWING) == D(2027, 1, 4)
    assert CAL.adjust(D(2026, 12, 31), BDC.MODIFIED_FOLLOWING) == D(2026, 12, 30)


def test_add_business_days_skips_holidays():
    assert CAL.add_business_days(D(2026, 12, 24), 1) == D(2026, 12, 28)
    assert CAL.add_business_days(D(2026, 12, 24), 0) == D(2026, 12, 24)


def test_degenerate_calendar_rejected():
    with pytest.raises(ValueError):
        HolidayCalendar("ALL", weekend=frozenset(range(7)))


@given(synthetic_cases())
def test_schedule_invariants(case):
    bond = case.bond
    flows = build_cashflows(bond, WEEKENDS_ONLY)
    assert flows[0].accrual_start == bond.issue_date
    assert flows[-1].accrual_end == bond.maturity_date
    for a, b in zip(flows, flows[1:]):
        assert a.accrual_end == b.accrual_start  # contiguous, no gaps / overlaps
        assert a.payment_date < b.payment_date  # strictly increasing payments
        assert b.outstanding <= a.outstanding  # principal only ever amortises
    for cf in flows:
        assert cf.accrual_start < cf.accrual_end
        assert cf.outstanding > 0
        assert cf.coupon >= 0 and cf.principal >= 0
        bdc = bond.effective_redemption_bdc if cf is flows[-1] else bond.business_day_convention
        if bdc is not BDC.UNADJUSTED:
            assert WEEKENDS_ONLY.is_business_day(cf.payment_date)
        if cf.regular:
            assert cf.period_length == 1
            if bond.frequency and bond.effective_coupon_basis is CouponBasis.REGULAR:
                assert cf.coupon == cf.outstanding * Fraction(bond.coupon_rate) / bond.frequency
    # total principal repaid is exactly the face (adjusted for the redemption premium)
    amort = sum((Fraction(a) for _, a in bond.amortization), Fraction(0))
    expected = amort + (100 - amort) * Fraction(bond.redemption) / 100
    assert sum(cf.principal for cf in flows) == expected


def _bond(**kw):
    base = dict(
        bond_id="T",
        issue_date=D(2025, 3, 31),
        maturity_date=D(2030, 3, 31),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCount.THIRTY_360_BB,
        business_day_convention=BDC.UNADJUSTED,
    )
    base.update(kw)
    return Bond(**base)


def test_no_day_drift_without_eom():
    flows = build_cashflows(_bond(eom=False), WEEKENDS_ONLY)
    assert {(cf.accrual_end.month, cf.accrual_end.day) for cf in flows} == {(3, 31), (9, 30)}
    assert all(cf.regular for cf in flows)


def test_eom_roll_feb_aug():
    b = _bond(issue_date=D(2021, 8, 31), maturity_date=D(2031, 2, 28), day_count=DayCount.THIRTY_360_US)
    ends = [cf.accrual_end for cf in build_cashflows(b, WEEKENDS_ONLY)]
    assert D(2024, 2, 29) in ends and D(2024, 8, 31) in ends
    assert all(cf.coupon == 3 for cf in build_cashflows(b, WEEKENDS_ONLY))


def test_short_front_stub_coupon_prorated():
    b = _bond(issue_date=D(2025, 6, 20), maturity_date=D(2030, 3, 15), frequency=1,
              day_count=DayCount.THIRTY_E_360, coupon_rate=Decimal("0.031"))
    first = build_cashflows(b, WEEKENDS_ONLY)[0]
    assert not first.regular
    assert first.coupon == Fraction(31, 10) * Fraction(265, 360)


def test_first_coupon_off_the_roll_is_rejected():
    with pytest.raises(TermSheetError, match="not on the maturity roll"):
        build_cashflows(_bond(first_coupon_date=D(2025, 9, 17)), WEEKENDS_ONLY)


def test_amortisation_date_must_be_coupon_date():
    with pytest.raises(TermSheetError, match="not coupon dates"):
        build_cashflows(_bond(amortization=((D(2027, 1, 15), Decimal(10)),)), WEEKENDS_ONLY)


@pytest.mark.parametrize(
    "kw,msg",
    [
        (dict(maturity_date=D(2020, 1, 1)), "maturity_date"),
        (dict(frequency=3), "frequency"),
        (dict(coupon_rate=Decimal("-0.01")), "coupon_rate"),
        (dict(coupon_rate=Decimal("NaN")), "coupon_rate"),
        (dict(frequency=0), "zero-coupon"),
        (dict(face=Decimal(0)), "face"),
        (dict(amortization=((D(2027, 3, 31), Decimal(60)), (D(2028, 3, 31), Decimal(40)))), "final principal"),
        (dict(first_coupon_date=D(2031, 1, 1)), "first_coupon_date"),
        (dict(settlement_days=-1), "settlement_days"),
    ],
)
def test_invalid_term_sheets_rejected(kw, msg):
    with pytest.raises(TermSheetError, match=msg):
        _bond(**kw)


def test_holiday_collision_detected():
    # Monthly coupons, PRECEDING, with a fortnight of holidays: two payments would land on one day.
    hols = frozenset(D(2026, 1, 1) + timedelta(days=i) for i in range(45))
    cal = HolidayCalendar("BLOCK", hols)
    b = _bond(frequency=12, business_day_convention=BDC.PRECEDING, eom=False)
    with pytest.raises(TermSheetError, match="collapses"):
        build_cashflows(b, cal)
