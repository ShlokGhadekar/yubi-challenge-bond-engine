"""Price elasticity of demand and book-building (primary-issue clearing).

Model: investors submit bids ``(yield, amount)`` on an electronic book (as on
an EBP). A bid at yield ``y_b`` takes the bond at any cut-off ``y* >= y_b``.
Converting each cut-off yield to a clean price with the pricing engine gives a
demand curve ``Q(P)``, from which we measure:

* arc elasticity between consecutive price levels ``(dQ/Q_mid)/(dP/P_mid)``
* a constant-elasticity fit ``ln Q = a + e ln P`` (OLS, with R^2)

Clearing finds the lowest cut-off yield whose cumulative demand covers the
issue size; bids below the cut-off fill in full, bids *at* the cut-off share
the remainder pro rata in whole lots by largest remainder (deterministic tie
break). All quantities are integers (lots), so allocation is exact.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

__all__ = [
    "Bid",
    "Allotment",
    "Allocation",
    "ClearingResult",
    "BookError",
    "demand_curve",
    "elasticity_fit",
    "clear_book",
]

YIELD_TICK = Decimal("0.0001")  # 1 bp; bids are on the bp grid like EBP bids


class BookError(ValueError):
    pass


class Allotment(str, Enum):
    UNIFORM = "UNIFORM"  # every allottee gets the cut-off yield
    MULTIPLE = "MULTIPLE"  # every allottee gets its own bid yield


@dataclass(frozen=True)
class Bid:
    bid_id: str
    investor: str
    yield_: Decimal  # decimal fraction, on the 1bp grid
    lots: int
    seq: int  # arrival sequence; final tie-break


@dataclass(frozen=True)
class Allocation:
    bid_id: str
    investor: str
    bid_yield: Decimal
    bid_lots: int
    allotted_lots: int
    allotted_yield: Decimal | None


@dataclass(frozen=True)
class ClearingResult:
    issue_lots: int
    cutoff_yield: Decimal | None
    allotted_lots: int
    subscription_ratio: float
    allocations: tuple[Allocation, ...]
    fully_subscribed: bool


def validate_bids(bids: Sequence[Bid]) -> None:
    seen: set[str] = set()
    for b in bids:
        if b.bid_id in seen:
            raise BookError(f"duplicate bid_id {b.bid_id}")
        seen.add(b.bid_id)
        if b.lots <= 0:
            raise BookError(f"bid {b.bid_id}: lots must be positive")
        if not b.yield_.is_finite() or b.yield_ <= Decimal("-0.5") or b.yield_ > 1:
            raise BookError(f"bid {b.bid_id}: yield {b.yield_} outside (-50%, 100%]")
        if b.yield_ % YIELD_TICK != 0:
            raise BookError(f"bid {b.bid_id}: yield {b.yield_} not on the 1bp grid")


def demand_curve(bids: Sequence[Bid]) -> list[tuple[Decimal, int]]:
    """Cumulative lots demanded at each distinct cut-off yield, ascending in yield."""
    validate_bids(bids)
    levels: dict[Decimal, int] = {}
    for b in bids:
        levels[b.yield_] = levels.get(b.yield_, 0) + b.lots
    out: list[tuple[Decimal, int]] = []
    cum = 0
    for y in sorted(levels):
        cum += levels[y]
        out.append((y, cum))
    return out


@dataclass(frozen=True)
class ElasticityReport:
    points: tuple[tuple[float, float, int], ...]  # (yield, clean price, cumulative lots)
    arc: tuple[float, ...]
    constant_elasticity: float | None
    r_squared: float | None


def elasticity_fit(
    bids: Sequence[Bid], price_of_yield: Callable[[float], float]
) -> ElasticityReport:
    curve = demand_curve(bids)
    pts = [(float(y), price_of_yield(float(y)), q) for y, q in curve]
    arc: list[float] = []
    for (_, p0, q0), (_, p1, q1) in zip(pts, pts[1:]):
        dp, dq = p1 - p0, q1 - q0
        if dp == 0:
            continue
        arc.append((dq / ((q0 + q1) / 2)) / (dp / ((p0 + p1) / 2)))
    e = r2 = None
    if len(pts) >= 3:
        xs = [math.log(p) for _, p, _ in pts]
        ys = [math.log(q) for _, _, q in pts]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        if sxx > 0:
            sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
            e = sxy / sxx
            a = my - e * mx
            ss_res = sum((y - (a + e * x)) ** 2 for x, y in zip(xs, ys))
            ss_tot = sum((y - my) ** 2 for y in ys)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return ElasticityReport(tuple(pts), tuple(arc), e, r2)


def clear_book(
    bids: Sequence[Bid],
    issue_lots: int,
    *,
    max_yield: Decimal | None = None,
    allotment: Allotment = Allotment.UNIFORM,
) -> ClearingResult:
    """Clear an issue of ``issue_lots`` lots against ``bids``.

    ``max_yield`` is the issuer's reserve: bids above it are rejected outright,
    and the issue may be under-subscribed.
    """
    if issue_lots <= 0:
        raise BookError("issue_lots must be positive")
    validate_bids(bids)
    eligible = [b for b in bids if max_yield is None or b.yield_ <= max_yield]
    total = sum(b.lots for b in eligible)
    alloc: dict[str, int] = {b.bid_id: 0 for b in bids}
    cutoff: Decimal | None = None

    if total <= issue_lots:
        for b in eligible:
            alloc[b.bid_id] = b.lots
        cutoff = max((b.yield_ for b in eligible), default=None)
    else:
        cum = 0
        for y, q in demand_curve(eligible):
            if q >= issue_lots:
                cutoff = y
                break
            cum = q
        assert cutoff is not None
        for b in eligible:
            if b.yield_ < cutoff:
                alloc[b.bid_id] = b.lots
        remaining = issue_lots - cum
        marginal = sorted((b for b in eligible if b.yield_ == cutoff), key=lambda b: (b.seq, b.bid_id))
        marginal_total = sum(b.lots for b in marginal)
        # Largest-remainder (Hamilton) pro-rata in integer lots.
        base = {b.bid_id: (b.lots * remaining) // marginal_total for b in marginal}
        rem = {b.bid_id: (b.lots * remaining) % marginal_total for b in marginal}
        leftover = remaining - sum(base.values())
        order = sorted(marginal, key=lambda b: (-rem[b.bid_id], b.seq, b.bid_id))
        for b in order[:leftover]:
            base[b.bid_id] += 1
        alloc.update(base)

    allocations = []
    for b in sorted(bids, key=lambda b: (b.yield_, b.seq, b.bid_id)):
        lots = alloc[b.bid_id]
        if lots:
            ay = cutoff if allotment is Allotment.UNIFORM else b.yield_
        else:
            ay = None
        allocations.append(Allocation(b.bid_id, b.investor, b.yield_, b.lots, lots, ay))
    allotted = sum(alloc.values())
    return ClearingResult(
        issue_lots=issue_lots,
        cutoff_yield=cutoff,
        allotted_lots=allotted,
        subscription_ratio=total / issue_lots,
        allocations=tuple(allocations),
        fully_subscribed=allotted == issue_lots,
    )
