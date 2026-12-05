"""Book-building allocation invariants and demand elasticity."""

from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.demand import Allotment, Bid, BookError, clear_book, demand_curve, elasticity_fit

bid_strategy = st.lists(
    st.tuples(st.integers(700, 900), st.integers(1, 200)), min_size=1, max_size=40
).map(
    lambda xs: [Bid(f"B{i:03d}", f"I{i % 7}", Decimal(bps) / 10_000, lots, i) for i, (bps, lots) in enumerate(xs)]
)


@given(bid_strategy, st.integers(1, 3000), st.one_of(st.none(), st.integers(700, 900)))
def test_allocation_invariants(bids, issue, cap_bps):
    cap = Decimal(cap_bps) / 10_000 if cap_bps is not None else None
    res = clear_book(bids, issue, max_yield=cap)
    alloc = {a.bid_id: a for a in res.allocations}
    eligible = [b for b in bids if cap is None or b.yield_ <= cap]
    demand = sum(b.lots for b in eligible)

    # 1. never over-allot, and fill completely whenever demand allows
    assert res.allotted_lots == sum(a.allotted_lots for a in res.allocations)
    assert res.allotted_lots == min(issue, demand)
    # 2. no bid receives more than it asked for; integer lots only; one allocation per bid
    assert len(alloc) == len(bids)
    for b in bids:
        a = alloc[b.bid_id]
        assert 0 <= a.allotted_lots <= b.lots
        if cap is not None and b.yield_ > cap:
            assert a.allotted_lots == 0
    if res.cutoff_yield is None:
        assert res.allotted_lots == 0
        return
    # 3. price priority: strictly better than cut-off -> full; worse -> nothing
    for b in eligible:
        a = alloc[b.bid_id]
        if b.yield_ < res.cutoff_yield:
            assert a.allotted_lots == b.lots
        elif b.yield_ > res.cutoff_yield:
            assert a.allotted_lots == 0
        elif a.allotted_lots:
            assert a.allotted_yield == res.cutoff_yield
    # 4. pro-rata fairness at the margin: within one lot of the exact share
    marginal = [b for b in eligible if b.yield_ == res.cutoff_yield]
    inside = sum(b.lots for b in eligible if b.yield_ < res.cutoff_yield)
    remaining = res.allotted_lots - inside
    total_m = sum(b.lots for b in marginal)
    for b in marginal:
        exact = Fraction(b.lots * remaining, total_m)
        assert abs(alloc[b.bid_id].allotted_lots - exact) < 1


@given(bid_strategy, st.integers(1, 3000), st.randoms(use_true_random=False))
def test_allocation_independent_of_submission_order(bids, issue, rnd):
    shuffled = bids[:]
    rnd.shuffle(shuffled)
    assert clear_book(bids, issue) == clear_book(shuffled, issue)


def test_multiple_yield_allotment_uses_own_bid_yield():
    bids = [Bid("A", "x", Decimal("0.0800"), 50, 1), Bid("B", "y", Decimal("0.0810"), 100, 2)]
    res = clear_book(bids, 100, allotment=Allotment.MULTIPLE)
    got = {a.bid_id: (a.allotted_lots, a.allotted_yield) for a in res.allocations}
    assert got == {"A": (50, Decimal("0.0800")), "B": (50, Decimal("0.0810"))}


def test_largest_remainder_tie_break_is_deterministic():
    bids = [Bid(f"B{i}", "x", Decimal("0.08"), 1, i) for i in range(3)]
    res = clear_book(bids, 2)
    assert [a.allotted_lots for a in res.allocations] == [1, 1, 0]  # earliest arrivals win ties


@pytest.mark.parametrize(
    "bids",
    [
        [Bid("A", "x", Decimal("0.08"), 1, 1), Bid("A", "y", Decimal("0.08"), 1, 2)],
        [Bid("A", "x", Decimal("0.08"), 0, 1)],
        [Bid("A", "x", Decimal("0.08005"), 1, 1)],
        [Bid("A", "x", Decimal("NaN"), 1, 1)],
        [Bid("A", "x", Decimal("2"), 1, 1)],
    ],
)
def test_malformed_books_rejected(bids):
    with pytest.raises(BookError):
        clear_book(bids, 10)


def test_elasticity_negative_for_downward_sloping_demand():
    # More lots are demanded at higher yields (= lower prices): Q falls as P rises.
    bids = [Bid(f"B{i}", "x", Decimal(780 + 5 * i) / 10_000, 10 + 3 * i, i) for i in range(12)]

    def price(y: float) -> float:  # 5-year annual 8% bond
        return sum(8 / (1 + y) ** k for k in range(1, 6)) + 100 / (1 + y) ** 5

    rep = elasticity_fit(bids, price)
    assert rep.constant_elasticity is not None and rep.constant_elasticity < 0
    assert all(e < 0 for e in rep.arc)
    assert 0 <= rep.r_squared <= 1
    assert [q for _, _, q in rep.points] == sorted(q for _, _, q in rep.points)
    assert demand_curve(bids)[-1][1] == sum(b.lots for b in bids)
