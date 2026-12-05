"""Numerical parity: vectorised == scalar, float64 ~= 50-digit reference, curve/z-spread."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from conftest import synthetic_cases
from hypothesis import given
from hypothesis import strategies as st

from bondengine.batch import compile_views, price_batch, solve_batch
from bondengine.calendar import WEEKENDS_ONLY
from bondengine.curve import ZeroCurve, curve_price, z_spread
from bondengine.daycount import DayCount
from bondengine.instrument import Bond, YieldConvention
from bondengine.pricing import SettlementError, kernel, settlement_view, solve_yield
from bondengine.reference import reference_dirty_price, settlement_amount
from bondengine.synth import random_universe

CAL = WEEKENDS_ONLY


@pytest.fixture(scope="module")
def universe():
    views, ys = [], []
    for c in random_universe(1500, 2, seed=7):
        try:
            views.append(settlement_view(c.bond, c.settle, CAL))
            ys.append(c.true_yield)
        except SettlementError:
            pass
    return views, np.asarray(ys)


def test_vectorised_prices_match_scalar(universe):
    views, ys = universe
    p, d1, d2 = price_batch(compile_views(views), ys)
    for i, v in enumerate(views):
        sp, sd1, sd2 = kernel(v.times_f(), v.amounts_f(), v.m, float(ys[i]))
        assert p[i] == pytest.approx(sp, rel=1e-13, abs=1e-13)
        assert d1[i] == pytest.approx(sd1, rel=1e-12, abs=1e-12)
        assert d2[i] == pytest.approx(sd2, rel=1e-11, abs=1e-11)


def test_vectorised_solver_matches_scalar_and_recovers_truth(universe):
    views, ys = universe
    batch = compile_views(views)
    p = price_batch(batch, ys)[0]
    y_hat, iters, ok = solve_batch(batch, p)
    assert ok.all()
    assert np.max(np.abs(y_hat - ys)) < 1e-9
    assert iters.max() <= 100
    for i in range(0, len(views), 7):
        v = views[i]
        ys_, _ = solve_yield(v.times_f(), v.amounts_f(), v.m, float(p[i]))
        assert ys_ == pytest.approx(y_hat[i], abs=1e-12)


def test_bad_rows_isolated_from_good_rows(universe):
    views, ys = universe
    batch = compile_views(views[:50])
    p = price_batch(batch, ys[:50])[0]
    poisoned = p.copy()
    poisoned[[3, 17, 29]] = [np.nan, -1.0, 1e15]
    y_hat, _, ok = solve_batch(batch, poisoned)
    assert not ok[[3, 17, 29]].any() and np.isnan(y_hat[[3, 17, 29]]).all()
    good = np.setdiff1d(np.arange(50), [3, 17, 29])
    assert ok[good].all()
    assert np.max(np.abs(y_hat[good] - ys[:50][good])) < 1e-9


def test_batch_results_invariant_under_row_permutation(universe):
    views, ys = universe
    n = 400
    batch = compile_views(views[:n])
    p = price_batch(batch, ys[:n])[0]
    y1, _, _ = solve_batch(batch, p)
    perm = np.random.default_rng(3).permutation(n)
    batch2 = compile_views([views[i] for i in perm])
    y2, _, _ = solve_batch(batch2, p[perm])
    assert np.array_equal(y1[perm], y2)  # bit-for-bit


@given(synthetic_cases())
def test_float_kernel_within_1e10_of_50_digit_reference(case):
    v = settlement_view(case.bond, case.settle, CAL)
    fp = kernel(v.times_f(), v.amounts_f(), v.m, case.true_yield)[0]
    ref = reference_dirty_price(v, case.true_yield)
    assert abs(Decimal(fp) - ref) <= Decimal("1e-10") * max(Decimal(1), abs(ref) / 100)


def test_settlement_amount_rounds_half_even_once():
    assert settlement_amount(Decimal("100.125"), Decimal("1000")) == Decimal("1001.25")
    assert settlement_amount(Decimal("100.0005"), Decimal("1000")) == Decimal("1000.00")  # tie -> even
    assert settlement_amount(Decimal("100.0015"), Decimal("1000")) == Decimal("1000.02")  # tie -> even
    assert settlement_amount(Decimal("100.00051"), Decimal("1000")) == Decimal("1000.01")


# ------------------------------------------------------------ curve & z-spread


def test_flat_curve_z_spread_equals_continuous_yield_minus_rate():
    b = Bond("Z", date(2024, 1, 1), date(2034, 1, 1), Decimal("0.07"), 2, DayCount.ACT_365F,
             yield_convention=YieldConvention.CONTINUOUS)
    v = settlement_view(b, date(2026, 12, 7), CAL)
    y = 0.0731
    dirty = kernel(v.times_f(), v.amounts_f(), 0, y)[0]
    curve = ZeroCurve((1.0, 30.0), (0.061, 0.061))
    assert z_spread(v, curve, dirty) == pytest.approx(y - 0.061, abs=1e-12)
    assert curve_price(v, curve) > dirty


@given(st.lists(st.floats(-0.02, 0.15), min_size=2, max_size=12), st.floats(0.01, 60))
def test_curve_discount_factors_positive(rates, t):
    tenors = tuple(float(i + 1) for i in range(len(rates)))
    c = ZeroCurve(tenors, tuple(rates))
    assert c.df(t) > 0 and math.isfinite(c.zero(t))


@pytest.mark.parametrize(
    "tenors,rates",
    [((), ()), ((1.0, 1.0), (0.05, 0.05)), ((-1.0, 2.0), (0.05, 0.05)), ((1.0,), (float("nan"),)), ((1.0,), (2.0,))],
)
def test_bad_curves_rejected(tenors, rates):
    with pytest.raises(ValueError):
        ZeroCurve(tenors, rates)
