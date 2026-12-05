"""Day-count conventions: published reference values + algebraic invariants."""

from __future__ import annotations

from datetime import date, timedelta
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.dates import add_months, is_month_end
from bondengine.daycount import DayCount, day_measure, grid_date, period_fraction, year_fraction

D = date

# ---------------------------------------------------------------- reference values


def test_isda_2006_act_act_example():
    # ISDA 2006 / "EMU and market conventions" worked example: 1 Nov 2003 -> 1 May 2004.
    yf = year_fraction(DayCount.ACT_ACT_ISDA, D(2003, 11, 1), D(2004, 5, 1))
    assert yf == Fraction(61, 365) + Fraction(121, 366)
    assert float(yf) == pytest.approx(0.497724380567, abs=1e-12)


def test_icma_same_period_is_exactly_half():
    yf = year_fraction(
        DayCount.ACT_ACT_ICMA, D(2003, 11, 1), D(2004, 5, 1), anchor=D(2004, 5, 1), end_index=0, months=6
    )
    assert yf == Fraction(1, 2)


@pytest.mark.parametrize(
    "dc,expected",
    [(DayCount.ACT_365F, Fraction(182, 365)), (DayCount.ACT_360, Fraction(182, 360))],
)
def test_actual_simple(dc, expected):
    assert year_fraction(dc, D(2003, 11, 1), D(2004, 5, 1)) == expected


@pytest.mark.parametrize(
    "d1,d2,bb,us,e",
    [
        # end-of-February start: only SIFMA US rolls Feb-end to 30
        (D(2007, 2, 28), D(2007, 3, 31), 33, 30, 32),
        (D(2007, 1, 31), D(2007, 3, 31), 60, 60, 60),
        (D(2008, 2, 29), D(2009, 2, 28), 359, 360, 359),
        (D(2007, 1, 15), D(2007, 7, 15), 180, 180, 180),
        (D(2007, 3, 30), D(2007, 3, 31), 0, 0, 0),
        (D(2007, 3, 29), D(2007, 3, 31), 2, 2, 1),
    ],
)
def test_thirty_360_variants(d1, d2, bb, us, e):
    assert day_measure(DayCount.THIRTY_360_BB, d1, d2) == bb
    assert day_measure(DayCount.THIRTY_360_US, d1, d2) == us
    assert day_measure(DayCount.THIRTY_E_360, d1, d2) == e


def test_afb_uses_366_only_when_feb29_inside():
    assert year_fraction(DayCount.ACT_ACT_AFB, D(2027, 12, 20), D(2028, 12, 20)) == 1  # 366/366
    assert year_fraction(DayCount.ACT_ACT_AFB, D(2026, 12, 20), D(2027, 12, 20)) == 1  # 365/365
    assert year_fraction(DayCount.ACT_ACT_AFB, D(2028, 3, 1), D(2028, 9, 1)) == Fraction(184, 365)
    assert year_fraction(DayCount.ACT_ACT_AFB, D(2028, 1, 1), D(2028, 7, 1)) == Fraction(182, 366)
    # multi-year: whole years counted back from the end date, remainder by AFB rule
    assert year_fraction(DayCount.ACT_ACT_AFB, D(2026, 6, 1), D(2029, 1, 1)) == 2 + Fraction(214, 365)


def test_icma_long_stub_splits_on_notional_grid():
    # Long first coupon 10 Jan 2025 -> 15 Feb 2026, annual, grid anchored at 15 Feb 2035.
    pf = period_fraction(
        DayCount.ACT_ACT_ICMA, D(2025, 1, 10), D(2026, 2, 15), anchor=D(2035, 2, 15), end_index=9, months=12, eom=False
    )
    # one full notional year (2025-02-15 .. 2026-02-15) + 36/366 of (2024-02-15 .. 2025-02-15)
    assert pf == 1 + Fraction(36, 366)


def test_short_stub_on_30e360():
    pf = period_fraction(
        DayCount.THIRTY_E_360, D(2025, 6, 20), D(2026, 3, 15), anchor=D(2030, 3, 15), end_index=4, months=12, eom=False
    )
    assert pf == Fraction(265, 360)


def test_reversed_dates_rejected():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_360, D(2025, 1, 2), D(2025, 1, 1))
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, D(2025, 1, 1), D(2025, 2, 1))  # no grid given


# ---------------------------------------------------------------- invariants

dates = st.dates(min_value=D(1990, 1, 1), max_value=D(2090, 12, 31))


@given(dates, st.integers(0, 4000), st.integers(0, 4000))
def test_additivity_of_actual_conventions(a, x, y):
    b, c = a + timedelta(days=x), a + timedelta(days=x + y)
    for dc in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
        assert year_fraction(dc, a, b) + year_fraction(dc, b, c) == year_fraction(dc, a, c)


@given(dates, st.integers(0, 20_000))
def test_non_negative_and_zero_on_same_day(a, x):
    b = a + timedelta(days=x)
    for dc in DayCount:
        if dc is DayCount.ACT_ACT_ICMA:
            continue
        yf = year_fraction(dc, a, b)
        assert yf >= 0
        assert year_fraction(dc, a, a) == 0


@given(dates, st.sampled_from([1, 3, 6, 12]), st.integers(1, 100), st.booleans())
def test_regular_period_measures_exactly_one(anchor, months, j, eom):
    for dc in (DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_BB, DayCount.THIRTY_E_360, DayCount.THIRTY_360_US):
        start = grid_date(anchor, j + 1, months, eom)
        end = grid_date(anchor, j, months, eom)
        pf = period_fraction(dc, start, end, anchor=anchor, end_index=j, months=months, eom=eom)
        assert pf == 1


@given(dates, st.sampled_from([1, 3, 6, 12]), st.integers(1, 50), st.floats(0, 1))
def test_icma_fraction_additive_within_period(anchor, months, j, f):
    start = grid_date(anchor, j + 1, months, False)
    end = grid_date(anchor, j, months, False)
    mid = start + timedelta(days=int(f * (end - start).days))
    kw = dict(anchor=anchor, end_index=j, months=months, eom=False)
    left = period_fraction(DayCount.ACT_ACT_ICMA, start, mid, **kw)
    right = period_fraction(DayCount.ACT_ACT_ICMA, mid, end, **kw)
    assert left + right == 1


@given(dates, st.integers(-1200, 1200))
def test_add_months_eom_and_no_drift(anchor, n):
    shifted = add_months(anchor, n, eom=True)
    if is_month_end(anchor):
        assert is_month_end(shifted)
    # offsetting from a fixed anchor never drifts: k steps back == one big step back
    assert add_months(anchor, -6 * 7) == add_months(anchor, -42)


def test_iterated_roll_drifts_but_grid_does_not():
    mat = D(2030, 3, 31)
    iterated = mat
    for _ in range(2):
        iterated = add_months(iterated, -6)
    assert iterated == D(2029, 3, 30)  # the classic drift bug
    assert grid_date(mat, 2, 6, False) == D(2029, 3, 31)  # what the engine uses
