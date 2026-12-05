"""Business-day calendars and date-roll conventions.

Holidays are *data* (loaded from market-data JSON), never hardcoded here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum

__all__ = ["BusinessDayConvention", "HolidayCalendar", "WEEKENDS_ONLY"]

_MAX_SCAN = 366  # a calendar with no business day in a year is a data error


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})  # Monday=0 ... Sunday=6

    def __post_init__(self) -> None:
        if len(self.weekend) >= 7:
            raise ValueError(f"calendar {self.name}: every weekday is a weekend day")

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def _scan(self, d: date, step: int) -> date:
        for _ in range(_MAX_SCAN):
            if self.is_business_day(d):
                return d
            d += timedelta(days=step)
        raise ValueError(f"calendar {self.name}: no business day within {_MAX_SCAN} days")

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._scan(d, 1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._scan(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_FOLLOWING:
            nd = self._scan(d, 1)
            return nd if nd.month == d.month else self._scan(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING:
            nd = self._scan(d, -1)
            return nd if nd.month == d.month else self._scan(d, 1)
        raise ValueError(bdc)  # pragma: no cover

    def add_business_days(self, d: date, n: int) -> date:
        if n < 0:
            raise ValueError("add_business_days: n must be >= 0")
        for _ in range(n):
            d = self._scan(d + timedelta(days=1), 1)
        return d


WEEKENDS_ONLY = HolidayCalendar("WEEKENDS")
