"""Deterministic, high-throughput fixed-income pricing engine."""

from .calendar import BusinessDayConvention, HolidayCalendar, WEEKENDS_ONLY
from .daycount import DayCount, year_fraction
from .instrument import Bond, CouponBasis, TermSheetError, YieldConvention
from .pricing import (
    Analytics,
    NoSolutionError,
    SettlementError,
    analytics_from_clean,
    analytics_from_yield,
    settlement_view,
)

__version__ = "1.0.0"

__all__ = [
    "Analytics",
    "Bond",
    "BusinessDayConvention",
    "CouponBasis",
    "DayCount",
    "HolidayCalendar",
    "NoSolutionError",
    "SettlementError",
    "TermSheetError",
    "WEEKENDS_ONLY",
    "YieldConvention",
    "analytics_from_clean",
    "analytics_from_yield",
    "settlement_view",
    "year_fraction",
]
