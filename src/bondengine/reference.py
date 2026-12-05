"""Arbitrary-precision reference pricer (50 significant digits).

Independent of the float64 kernel: it consumes the *exact* rational times and
amounts from :class:`SettlementView` and evaluates the discount factors with
``decimal`` (correctly-rounded ``**``/``exp``/``ln``). Used by the test-suite to
bound the float engine's numerical error, and available at runtime for audit.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction

from .pricing import SettlementView

__all__ = ["reference_dirty_price", "settlement_amount"]

PRECISION = 50


def _dec(x: Fraction) -> Decimal:
    return Decimal(x.numerator) / Decimal(x.denominator)


def reference_dirty_price(view: SettlementView, y: float | Decimal) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        yd = Decimal(y)  # exact binary value of a float input
        total = Decimal(0)
        if view.m > 0:
            base = 1 + yd / view.m
            for t, a in zip(view.times, view.amounts):
                total += _dec(a) * (base ** (-_dec(t)))
        else:
            for t, a in zip(view.times, view.amounts):
                total += _dec(a) * (-yd * _dec(t)).exp()
        return +total


def settlement_amount(dirty_per_100: float | Decimal, face_amount: Decimal, *, quantum: str = "0.01") -> Decimal:
    """Cash consideration for ``face_amount`` of the bond, rounded half-even to ``quantum``.

    Rounding happens exactly once, at the money boundary.
    """
    with localcontext() as ctx:
        ctx.prec = PRECISION
        raw = Decimal(dirty_per_100) * face_amount / 100
        return raw.quantize(Decimal(quantum), rounding="ROUND_HALF_EVEN")
