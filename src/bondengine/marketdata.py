"""Market-data ingestion with row-level validation.

Bad rows never abort a run: each is turned into a :class:`Rejection` with a
machine-readable reason, and the remaining rows are priced.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any

from .calendar import BusinessDayConvention, HolidayCalendar, WEEKENDS_ONLY
from .curve import ZeroCurve, curve_from_points
from .daycount import DayCount
from .demand import Allotment, Bid
from .instrument import Bond, CouponBasis, TermSheetError, YieldConvention
from .schedule import build_cashflows

__all__ = [
    "QuoteType",
    "Quote",
    "Rejection",
    "Limits",
    "parse_bond",
    "load_termsheets",
    "load_calendars",
    "load_curves",
    "load_quotes",
    "load_book",
]


class QuoteType(str, Enum):
    CLEAN_PRICE = "CLEAN_PRICE"
    YIELD = "YIELD"


@dataclass(frozen=True)
class Quote:
    quote_id: str
    bond_id: str
    trade_date: date
    settle_date: date | None
    quote_type: QuoteType
    value: float  # clean price per 100, or yield as a decimal fraction


@dataclass(frozen=True)
class Rejection:
    source: str
    record_id: str
    reason: str


@dataclass(frozen=True)
class Limits:
    min_price: float = 1e-6
    max_price: float = 500.0
    min_yield: float = -0.5
    max_yield: float = 1.0


def _d(s: Any) -> date:
    return date.fromisoformat(str(s).strip())


def _dec(s: Any) -> Decimal:
    if isinstance(s, float):
        raise TermSheetError(f"numeric field {s!r} must be a string to keep it exact")
    try:
        return Decimal(str(s).strip())
    except InvalidOperation as e:
        raise TermSheetError(f"not a decimal: {s!r}") from e


def parse_bond(rec: dict[str, Any]) -> Bond:
    try:
        return Bond(
            bond_id=str(rec["bond_id"]),
            issue_date=_d(rec["issue_date"]),
            maturity_date=_d(rec["maturity_date"]),
            coupon_rate=_dec(rec.get("coupon_rate", "0")),
            frequency=int(rec["frequency"]),
            day_count=DayCount(rec["day_count"]),
            face=_dec(rec.get("face", "100")),
            currency=str(rec.get("currency", "INR")),
            calendar=str(rec.get("calendar", "WEEKENDS")),
            business_day_convention=BusinessDayConvention(rec.get("business_day_convention", "FOLLOWING")),
            redemption_bdc=(
                BusinessDayConvention(rec["redemption_bdc"]) if rec.get("redemption_bdc") else None
            ),
            eom=bool(rec.get("eom", True)),
            first_coupon_date=_d(rec["first_coupon_date"]) if rec.get("first_coupon_date") else None,
            settlement_days=int(rec.get("settlement_days", 1)),
            ex_coupon_days=int(rec.get("ex_coupon_days", 0)),
            redemption=_dec(rec.get("redemption", "100")),
            amortization=tuple((_d(d), _dec(a)) for d, a in rec.get("amortization", [])),
            yield_convention=YieldConvention(rec.get("yield_convention", "STREET")),
            coupon_basis=CouponBasis(rec["coupon_basis"]) if rec.get("coupon_basis") else None,
            metadata=tuple(sorted((str(k), str(v)) for k, v in rec.get("metadata", {}).items())),
        )
    except TermSheetError:
        raise
    except (KeyError, ValueError, TypeError) as e:
        raise TermSheetError(f"{rec.get('bond_id', '<unknown>')}: {type(e).__name__}: {e}") from e


def load_termsheets(
    path: Path, calendars: dict[str, HolidayCalendar] | None = None
) -> tuple[dict[str, Bond], list[Rejection]]:
    """Parse and validate term sheets.

    With ``calendars`` given, each bond's full cash-flow schedule is also built
    up front, so schedule-level defects (first coupon off the maturity roll,
    amortisation on a non-coupon date, holiday collisions, unknown calendar)
    are rejected at load time rather than on the first quote.
    """
    bonds: dict[str, Bond] = {}
    rejections: list[Rejection] = []
    for rec in json.loads(path.read_text()):
        rid = str(rec.get("bond_id", "<unknown>"))
        try:
            bond = parse_bond(rec)
            if calendars is not None:
                cal = calendars.get(bond.calendar)
                if cal is None:
                    raise TermSheetError(f"{bond.bond_id}: unknown calendar {bond.calendar!r}")
                build_cashflows(bond, cal)
        except TermSheetError as e:
            rejections.append(Rejection("termsheet", rid, str(e)))
            continue
        if bond.bond_id in bonds:
            rejections.append(Rejection("termsheet", rid, "duplicate bond_id"))
            continue
        bonds[bond.bond_id] = bond
    return bonds, rejections


def load_calendars(path: Path | None) -> dict[str, HolidayCalendar]:
    cals = {WEEKENDS_ONLY.name: WEEKENDS_ONLY}
    if path is None or not path.exists():
        return cals
    for rec in json.loads(path.read_text()):
        hols = {_d(h) for h in rec.get("holidays", [])}
        y0, y1 = rec.get("years", [2000, 2080])
        for mmdd in rec.get("fixed_annual", []):
            mm, dd = (int(x) for x in mmdd.split("-"))
            hols.update(date(y, mm, dd) for y in range(y0, y1 + 1))
        cals[rec["name"]] = HolidayCalendar(
            rec["name"], frozenset(hols), frozenset(rec.get("weekend", [5, 6]))
        )
    return cals


def load_curves(path: Path | None) -> dict[str, ZeroCurve]:
    """Zero curves keyed by currency: ``{"INR": {"points": [[t, r], ...]}, ...}``."""
    if path is None or not path.exists():
        return {}
    return {
        ccy: curve_from_points([(float(t), float(r)) for t, r in rec["points"]])
        for ccy, rec in json.loads(path.read_text()).items()
    }


def load_quotes(
    path: Path, bonds: dict[str, Bond], limits: Limits = Limits()
) -> tuple[list[Quote], list[Rejection]]:
    quotes: list[Quote] = []
    rej: list[Rejection] = []
    seen: set[str] = set()
    with path.open(newline="") as fh:
        for n, row in enumerate(csv.DictReader(fh), start=2):
            qid = (row.get("quote_id") or "").strip() or f"<line {n}>"

            def bad(reason: str) -> None:
                rej.append(Rejection("quote", qid, reason))

            if qid in seen:
                bad("duplicate quote_id")
                continue
            seen.add(qid)
            bid = (row.get("bond_id") or "").strip()
            if bid not in bonds:
                bad(f"unknown bond_id {bid!r}")
                continue
            try:
                qtype = QuoteType((row.get("quote_type") or "").strip().upper())
            except ValueError:
                bad(f"unknown quote_type {row.get('quote_type')!r}")
                continue
            try:
                trade = _d(row["trade_date"])
                settle = _d(row["settle_date"]) if (row.get("settle_date") or "").strip() else None
                value = float(row["value"])
            except (KeyError, ValueError, TypeError) as e:
                bad(f"malformed field: {e}")
                continue
            if not math.isfinite(value):
                bad("non-finite value")
                continue
            if qtype is QuoteType.CLEAN_PRICE and not (limits.min_price <= value <= limits.max_price):
                bad(f"clean price {value} outside [{limits.min_price}, {limits.max_price}]")
                continue
            if qtype is QuoteType.YIELD:
                value /= 100.0  # CSV carries yields in percent
                if not (limits.min_yield < value <= limits.max_yield):
                    bad(f"yield {value:.4%} outside ({limits.min_yield:.0%}, {limits.max_yield:.0%}]")
                    continue
            if settle is not None and settle < trade:
                bad("settle_date before trade_date")
                continue
            quotes.append(Quote(qid, bid, trade, settle, qtype, value))
    return quotes, rej


@dataclass(frozen=True)
class Book:
    bond_id: str
    issue_lots: int
    lot_face: Decimal
    settle_date: date
    max_yield: Decimal | None
    allotment: Allotment
    bids: tuple[Bid, ...]


def load_book(config_path: Path, bids_path: Path) -> Book:
    cfg = json.loads(config_path.read_text())
    bids: list[Bid] = []
    with bids_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            bids.append(
                Bid(
                    bid_id=row["bid_id"].strip(),
                    investor=row["investor"].strip(),
                    yield_=Decimal(row["yield_pct"].strip()) / 100,
                    lots=int(row["lots"]),
                    seq=int(row["seq"]),
                )
            )
    return Book(
        bond_id=cfg["bond_id"],
        issue_lots=int(cfg["issue_lots"]),
        lot_face=Decimal(str(cfg["lot_face"])),
        settle_date=_d(cfg["settle_date"]),
        max_yield=Decimal(str(cfg["max_yield_pct"])) / 100 if cfg.get("max_yield_pct") else None,
        allotment=Allotment(cfg.get("allotment", "UNIFORM")),
        bids=tuple(bids),
    )
