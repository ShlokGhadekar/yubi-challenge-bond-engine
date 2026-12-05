"""Orchestration: quotes -> settlement views -> vectorised analytics -> results."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date

import numpy as np

from .batch import compile_views, price_batch, solve_batch
from .calendar import HolidayCalendar
from .curve import ZeroCurve, curve_price, z_spread
from .instrument import Bond, TermSheetError
from .marketdata import Quote, QuoteType, Rejection
from .pricing import NoSolutionError, SettlementError, SettlementView, settlement_view, yield_bounds

__all__ = ["PricingRow", "price_quotes"]


@dataclass(frozen=True)
class PricingRow:
    quote_id: str
    bond_id: str
    trade_date: str
    settle_date: str
    quote_type: str
    input_value: float
    yield_pct: float
    clean: float
    dirty: float
    accrued: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float
    ex_coupon: bool
    next_coupon_date: str
    solver_iterations: int
    curve_dirty: float | None
    z_spread_bps: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def _resolve_settle(q: Quote, bond: Bond, cal: HolidayCalendar) -> date:
    if q.settle_date is not None:
        return q.settle_date
    return cal.add_business_days(q.trade_date, bond.settlement_days)


def price_quotes(
    quotes: Sequence[Quote],
    bonds: dict[str, Bond],
    calendars: dict[str, HolidayCalendar],
    curves: dict[str, ZeroCurve] | None = None,
) -> tuple[list[PricingRow], list[Rejection]]:
    rejections: list[Rejection] = []
    live: list[tuple[Quote, SettlementView]] = []
    for q in quotes:
        bond = bonds[q.bond_id]
        cal = calendars.get(bond.calendar)
        if cal is None:
            rejections.append(Rejection("quote", q.quote_id, f"unknown calendar {bond.calendar!r}"))
            continue
        try:
            view = settlement_view(bond, _resolve_settle(q, bond, cal), cal)
        except (SettlementError, TermSheetError, ValueError) as e:
            rejections.append(Rejection("quote", q.quote_id, str(e)))
            continue
        if q.quote_type is QuoteType.YIELD and q.value <= yield_bounds(view.m):
            rejections.append(Rejection("quote", q.quote_id, "yield below admissible domain"))
            continue
        live.append((q, view))
    if not live:
        return [], rejections

    batch = compile_views([v for _, v in live])
    is_px = np.array([q.quote_type is QuoteType.CLEAN_PRICE for q, _ in live])
    vals = np.array([q.value for q, _ in live])
    y = np.where(is_px, np.nan, vals)
    iters = np.zeros(len(live), dtype=np.int64)
    ok = np.ones(len(live), dtype=bool)
    if is_px.any():
        sub = np.flatnonzero(is_px)
        dirty_target = vals[sub] + batch.accrued[sub]
        sub_batch = compile_views([live[i][1] for i in sub])
        ys, its, oks = solve_batch(sub_batch, dirty_target)
        y[sub], iters[sub], ok[sub] = ys, its, oks

    y_eval = np.where(ok, y, 0.0)
    p, d1, d2 = price_batch(batch, y_eval)
    rows: list[PricingRow] = []
    for r, (q, view) in enumerate(live):
        if not ok[r] or not math.isfinite(p[r]) or p[r] <= 0:
            rejections.append(Rejection("quote", q.quote_id, "no admissible yield reproduces the price"))
            continue
        yr = float(y[r])
        mod = float(-d1[r] / p[r])
        mac = mod * (1.0 + yr / view.m) if view.m > 0 else mod
        cdirty = zs = None
        curve = (curves or {}).get(view.bond.currency)
        if curve is not None:
            cdirty = curve_price(view, curve)
            try:
                zs = z_spread(view, curve, float(p[r])) * 1e4
            except NoSolutionError:
                zs = None
        rows.append(
            PricingRow(
                quote_id=q.quote_id,
                bond_id=q.bond_id,
                trade_date=q.trade_date.isoformat(),
                settle_date=view.settle.isoformat(),
                quote_type=q.quote_type.value,
                input_value=q.value * (100.0 if q.quote_type is QuoteType.YIELD else 1.0),
                yield_pct=yr * 100.0,
                clean=float(p[r] - batch.accrued[r]),
                dirty=float(p[r]),
                accrued=float(batch.accrued[r]),
                macaulay_duration=mac,
                modified_duration=mod,
                convexity=float(d2[r] / p[r]),
                dv01=float(-d1[r] * 1e-4),
                yield_elasticity=float(d1[r] * yr / p[r]),
                ex_coupon=view.ex_coupon,
                next_coupon_date=view.next_coupon_date.isoformat(),
                solver_iterations=int(iters[r]),
                curve_dirty=cdirty,
                z_spread_bps=zs,
            )
        )
    rows.sort(key=lambda r: r.quote_id)
    rejections.sort(key=lambda r: (r.source, r.record_id))
    return rows, rejections
