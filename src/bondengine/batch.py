"""Vectorised batch engine.

Data layout
-----------
Heterogeneous bonds have very different cash-flow counts (a 3-month CP has 1,
a 40-year monthly amortiser has 480). Padding everything to the longest row
would waste >90% of the matrix, so rows are **bucketed** by
``(compounding family, next power-of-two cash-flow count)``. Each bucket is a
dense ``(n_b, K_b)`` float64 block (padding <= 2x), and within a bucket the
kernel has a single branch (discrete or continuous compounding), so every cell
costs exactly one ``exp``.

Solver
------
Newton on every row of a bucket simultaneously, each row keeping its own
bracket, with bisection fallback when a step leaves the bracket -- the same
algorithm as the scalar ``pricing.solve_yield``. Converged rows are dropped
from the working set every iteration, so the long tail costs only its own rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from .calendar import HolidayCalendar
from .instrument import Bond
from .pricing import MAX_ITER, PRICE_TOL_REL, Y_MAX, Y_MIN, SettlementView, settlement_view

__all__ = ["Batch", "Bucket", "compile_views", "compile_batch", "price_batch", "solve_batch"]


@dataclass
class Bucket:
    rows: np.ndarray  # (n_b,) indices into the batch
    times: np.ndarray  # (n_b, K_b)
    amounts: np.ndarray  # (n_b, K_b), zero padded
    m: np.ndarray  # (n_b,) compounding; all > 0, or all == 0 (continuous)
    continuous: bool


@dataclass
class Batch:
    buckets: list[Bucket]
    m: np.ndarray  # (N,)
    accrued: np.ndarray  # (N,)
    views: list[SettlementView]

    def __len__(self) -> int:
        return self.m.shape[0]

    @property
    def cells(self) -> int:
        return int(sum(b.times.size for b in self.buckets))


def _width(n: int) -> int:
    return max(4, 1 << (n - 1).bit_length())


def compile_views(views: Sequence[SettlementView]) -> Batch:
    n = len(views)
    m = np.empty(n)
    accrued = np.empty(n)
    groups: dict[tuple[bool, int], list[int]] = {}
    for r, v in enumerate(views):
        m[r] = v.m
        accrued[r] = float(v.accrued)
        groups.setdefault((v.m == 0, _width(len(v.amounts))), []).append(r)
    buckets: list[Bucket] = []
    for (cont, k), rows in sorted(groups.items()):
        t = np.zeros((len(rows), k))
        a = np.zeros((len(rows), k))
        for i, r in enumerate(rows):
            L = len(views[r].amounts)
            t[i, :L] = views[r].times_f()
            a[i, :L] = views[r].amounts_f()
        idx = np.asarray(rows, dtype=np.int64)
        buckets.append(Bucket(idx, t, a, m[idx], cont))
    return Batch(buckets, m, accrued, list(views))


def compile_batch(items: Sequence[tuple[Bond, date]], calendars: dict[str, HolidayCalendar]) -> Batch:
    return compile_views([settlement_view(b, s, calendars[b.calendar]) for b, s in items])


def _kernel(
    t: np.ndarray, a: np.ndarray, m: np.ndarray, cont: bool, y: np.ndarray, order: int = 2
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(P, dP/dy, d2P/dy2) for one bucket slice. One exp per cell."""
    if cont:
        pv = a * np.exp(-y[:, None] * t)
        s1 = (pv * t).sum(axis=1)
        p = pv.sum(axis=1)
        d2 = (pv * t * t).sum(axis=1) if order >= 2 else None
        return p, -s1, d2
    base = 1.0 + y / m
    inv = 1.0 / (m * base)
    pv = a * np.exp(-t * np.log(base)[:, None])
    p = pv.sum(axis=1)
    pt = pv * t
    s1 = pt.sum(axis=1)
    d2 = (inv * inv) * (pt * (t + 1.0)).sum(axis=1) if order >= 2 else None
    return p, -inv * s1, d2


def price_batch(batch: Batch, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised kernel over every bucket: returns (P, dP/dy, d2P/dy2) per row."""
    n = len(batch)
    p, d1, d2 = np.empty(n), np.empty(n), np.empty(n)
    y = np.asarray(y, dtype=float)
    for b in batch.buckets:
        bp, bd1, bd2 = _kernel(b.times, b.amounts, b.m, b.continuous, y[b.rows])
        p[b.rows], d1[b.rows], d2[b.rows] = bp, bd1, bd2
    return p, d1, d2


def _solve_bucket(b: Bucket, dirty: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = b.rows.shape[0]
    t, a, m, cont = b.times, b.amounts, b.m, b.continuous
    lo = np.full(n, Y_MIN)
    ok = np.isfinite(dirty) & (dirty > 0)
    ok &= _kernel(t, a, m, cont, lo, order=1)[0] >= dirty
    hi = np.ones(n)
    p_hi = _kernel(t, a, m, cont, hi, order=1)[0]
    need = np.flatnonzero(ok & (p_hi > dirty))
    while need.size:  # doubling 1 -> 2 -> ... ; same cap as the scalar solver
        hi[need] *= 2.0
        over = hi[need] > Y_MAX
        ok[need[over]] = False
        need = need[~over]
        if need.size:
            p_need = _kernel(t[need], a[need], m[need], cont, hi[need], order=1)[0]
            need = need[p_need > dirty[need]]

    # starting point: identical closed form to pricing._approx_yield
    nflows = (a > 0).sum(axis=1)
    t_last = t[np.arange(n), np.maximum(nflows - 1, 0)]
    horizon = np.maximum(t_last if cont else t_last / m, 1e-6)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y = (a.sum(axis=1) / dirty) ** (1.0 / horizon) - 1.0
    y = np.clip(np.nan_to_num(y, nan=0.05, posinf=0.05, neginf=0.05), lo, hi)

    iters = np.zeros(n, dtype=np.int64)
    act = np.flatnonzero(ok)
    for it in range(1, MAX_ITER + 1):
        if act.size == 0:
            break
        ya, target = y[act], dirty[act]
        p, dp, _ = _kernel(t[act], a[act], m[act], cont, ya, order=1)
        f = p - target
        done = np.abs(f) <= PRICE_TOL_REL * target
        lo_a = np.where(f > 0, ya, lo[act])
        hi_a = np.where(f > 0, hi[act], ya)
        with np.errstate(divide="ignore", invalid="ignore"):
            y_new = np.where(dp < 0, ya - f / dp, 0.5 * (lo_a + hi_a))
        bad = ~((lo_a < y_new) & (y_new < hi_a))
        y_new = np.where(bad, 0.5 * (lo_a + hi_a), y_new)
        narrow = ~done & (hi_a - lo_a <= 1e-15 * np.maximum(1.0, np.abs(ya)))
        lo[act], hi[act] = lo_a, hi_a
        y[act] = np.where(done, ya, y_new)
        iters[act[done | narrow]] = it
        act = act[~(done | narrow)]
    ok[act] = False  # did not converge within MAX_ITER
    return np.where(ok, y, np.nan), iters, ok


def solve_batch(batch: Batch, dirty: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve yields for every row. Returns (yield, iterations, ok).

    Rows whose price is non-positive or implies a yield outside the admissible
    domain come back with ``ok=False`` and ``yield=nan`` -- they never poison
    the rest of the batch.
    """
    n = len(batch)
    dirty = np.asarray(dirty, dtype=float)
    y, iters, ok = np.full(n, np.nan), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    for b in batch.buckets:
        by, bi, bo = _solve_bucket(b, dirty[b.rows])
        y[b.rows], iters[b.rows], ok[b.rows] = by, bi, bo
    return y, iters, ok
