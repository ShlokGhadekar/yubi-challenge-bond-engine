"""Term sheet model and validation.

Monetary and rate terms are held as :class:`decimal.Decimal` parsed from the
term-sheet *strings*, so ``7.25%`` is exactly 0.0725 and not the nearest binary
float. They are converted to floats only inside the discounting kernel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import Enum

from .calendar import BusinessDayConvention
from .daycount import DayCount

__all__ = ["Bond", "YieldConvention", "CouponBasis", "TermSheetError"]

ALLOWED_FREQUENCIES = (0, 1, 2, 4, 12)


class TermSheetError(ValueError):
    """Raised when a term sheet is internally inconsistent."""


class YieldConvention(str, Enum):
    # ICMA / street: compounded at coupon frequency, fractional first period.
    STREET = "STREET"
    # Annual compounding on actual payment dates, ACT/365 exponents (Excel XIRR).
    # Mandated by SEBI for YTM disclosure on Indian corporate bonds.
    XIRR = "XIRR"
    # Continuous compounding, ACT/365F times. Consistent with zero curves.
    CONTINUOUS = "CONTINUOUS"


class CouponBasis(str, Enum):
    # Regular periods pay exactly rate/frequency; day count only used for stubs/accrual.
    REGULAR = "REGULAR"
    # Every coupon = rate x year_fraction(start, end) (actual-day coupons).
    ACTUAL = "ACTUAL"


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    frequency: int
    day_count: DayCount
    face: Decimal = Decimal(100)
    currency: str = "INR"
    calendar: str = "WEEKENDS"
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    redemption_bdc: BusinessDayConvention | None = None
    eom: bool = True
    first_coupon_date: date | None = None
    settlement_days: int = 1
    ex_coupon_days: int = 0
    redemption: Decimal = Decimal(100)  # % of outstanding paid at maturity
    amortization: tuple[tuple[date, Decimal], ...] = ()  # (date, % of original face)
    yield_convention: YieldConvention = YieldConvention.STREET
    coupon_basis: CouponBasis | None = None
    metadata: tuple[tuple[str, str], ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        errs: list[str] = []
        if not self.bond_id:
            errs.append("bond_id is empty")
        if self.frequency not in ALLOWED_FREQUENCIES:
            errs.append(f"frequency {self.frequency} not in {ALLOWED_FREQUENCIES}")
        if self.maturity_date <= self.issue_date:
            errs.append("maturity_date must be after issue_date")
        if not self.coupon_rate.is_finite() or self.coupon_rate < 0 or self.coupon_rate > 1:
            errs.append(f"coupon_rate {self.coupon_rate} outside [0, 1]")
        if self.frequency == 0 and self.coupon_rate != 0:
            errs.append("zero-coupon bond (frequency 0) must have coupon_rate 0")
        if not self.face.is_finite() or self.face <= 0:
            errs.append("face must be positive")
        if not self.redemption.is_finite() or self.redemption <= 0:
            errs.append("redemption must be positive")
        if self.settlement_days < 0 or self.settlement_days > 30:
            errs.append("settlement_days outside [0, 30]")
        if self.ex_coupon_days < 0 or self.ex_coupon_days > 60:
            errs.append("ex_coupon_days outside [0, 60]")
        if self.first_coupon_date is not None:
            if self.frequency == 0:
                errs.append("zero-coupon bond cannot have first_coupon_date")
            elif not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                errs.append("first_coupon_date must be in (issue_date, maturity_date]")
        total_amort = Decimal(0)
        prev: date | None = None
        for d, amt in self.amortization:
            if not amt.is_finite() or amt <= 0:
                errs.append(f"amortization amount on {d} must be positive")
            if not (self.issue_date < d < self.maturity_date):
                errs.append(f"amortization date {d} must be strictly inside the bond's life")
            if prev is not None and d <= prev:
                errs.append("amortization dates must be strictly increasing")
            prev = d
            total_amort += amt
        if total_amort >= 100:
            errs.append("amortization must leave a positive final principal (sum < 100)")
        if self.amortization and self.frequency == 0:
            errs.append("zero-coupon bonds cannot amortize")
        if errs:
            raise TermSheetError(f"{self.bond_id or '<unnamed>'}: " + "; ".join(errs))

    @property
    def compounding(self) -> int:
        """Periods per year used by STREET yields (zero coupons compound annually)."""
        return self.frequency if self.frequency else 1

    @property
    def months(self) -> int:
        return 12 // self.compounding

    @property
    def effective_coupon_basis(self) -> CouponBasis:
        if self.coupon_basis is not None:
            return self.coupon_basis
        if self.day_count.is_thirty_360 or self.day_count is DayCount.ACT_ACT_ICMA:
            return CouponBasis.REGULAR
        return CouponBasis.ACTUAL

    @property
    def effective_redemption_bdc(self) -> BusinessDayConvention:
        return self.redemption_bdc or self.business_day_convention
