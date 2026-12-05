"""Zero curve and Z-spread.

Interpolation is linear in ``r(t) * t`` (i.e. in log discount factor), which is
piecewise-flat instantaneous forwards: discount factors are positive and, for
non-negative forwards, monotone. Extrapolation holds the end zero rates flat.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from .pricing import MAX_ITER, PRICE_TOL, NoSolutionError, SettlementView

__all__ = ["ZeroCurve", "curve_price", "z_spread"]


@dataclass(frozen=True)
class ZeroCurve:
    tenors: tuple[float, ...]  # years, strictly increasing, > 0
    zero_rates: tuple[float, ...]  # continuously compounded

    def __post_init__(self) -> None:
        if len(self.tenors) < 1 or len(self.tenors) != len(self.zero_rates):
            raise ValueError("curve needs >= 1 point and equal-length tenors / rates")
        if any(not math.isfinite(x) for x in self.tenors + self.zero_rates):
            raise ValueError("curve contains non-finite values")
        if self.tenors[0] <= 0 or any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise ValueError("curve tenors must be positive and strictly increasing")
        if any(abs(r) > 1.0 for r in self.zero_rates):
            raise ValueError("curve zero rates outside [-100%, 100%]")

    def zero(self, t: float) -> float:
        ts, rs = self.tenors, self.zero_rates
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        i = bisect_right(ts, t)
        t0, t1, r0, r1 = ts[i - 1], ts[i], rs[i - 1], rs[i]
        rt = r0 * t0 + (r1 * t1 - r0 * t0) * (t - t0) / (t1 - t0)
        return rt / t

    def df(self, t: float) -> float:
        return math.exp(-self.zero(t) * t)


def _pv(view: SettlementView, curve: ZeroCurve, s: float) -> tuple[float, float]:
    p = dp = 0.0
    for t, a in zip(view.years_f(), view.amounts_float):
        pv = a * curve.df(t) * math.exp(-s * t)
        p += pv
        dp -= pv * t
    return p, dp


def curve_price(view: SettlementView, curve: ZeroCurve) -> float:
    """Theoretical dirty price per 100 off the curve (zero spread)."""
    return _pv(view, curve, 0.0)[0]


def z_spread(view: SettlementView, curve: ZeroCurve, dirty: float) -> float:
    """Constant continuously-compounded spread over the curve that reprices ``dirty``."""
    if not math.isfinite(dirty) or dirty <= 0:
        raise NoSolutionError("dirty price must be positive")
    lo, hi = -0.95, 50.0
    if _pv(view, curve, lo)[0] < dirty or _pv(view, curve, hi)[0] > dirty:
        raise NoSolutionError("z-spread outside [-95%, 5000%]")
    s = 0.0
    for _ in range(MAX_ITER):
        p, dp = _pv(view, curve, s)
        f = p - dirty
        if abs(f) <= PRICE_TOL:
            return s
        if f > 0:
            lo = s
        else:
            hi = s
        s_new = s - f / dp if dp < 0 else 0.5 * (lo + hi)
        if not (lo < s_new < hi):
            s_new = 0.5 * (lo + hi)
        if hi - lo < 1e-15:
            return s_new
        s = s_new
    raise NoSolutionError("z-spread solver did not converge")


def curve_from_points(points: Sequence[tuple[float, float]]) -> ZeroCurve:
    pts = sorted(points)
    return ZeroCurve(tuple(p[0] for p in pts), tuple(p[1] for p in pts))
