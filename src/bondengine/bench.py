"""Throughput / latency / accuracy benchmark on a seeded synthetic universe."""

from __future__ import annotations

import os
import platform
import statistics
import sys
import time

import numpy as np

from .batch import compile_views, price_batch, solve_batch
from .calendar import WEEKENDS_ONLY
from .instrument import TermSheetError
from .pricing import SettlementError, kernel, settlement_view, solve_yield
from .reference import reference_dirty_price
from .schedule import build_cashflows
from .synth import random_universe

__all__ = ["run_benchmark"]


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs), q))


def _timed(fn, repeats: int) -> tuple[list[float], object]:
    out = None
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return ts, out


def run_benchmark(
    n_bonds: int = 20_000,
    settles_per_bond: int = 5,
    seed: int = 20261206,
    scalar_sample: int = 5_000,
    reference_sample: int = 300,
    repeats: int = 5,
) -> dict:
    cal = WEEKENDS_ONLY
    cases = random_universe(n_bonds, settles_per_bond, seed)

    # Cold path: exact schedule generation, once per bond (cached thereafter).
    t0 = time.perf_counter()
    unique = {c.bond for c in cases}
    sched_fail = 0
    for b in unique:
        try:
            build_cashflows(b, cal)
        except TermSheetError:
            sched_fail += 1
    t_sched = time.perf_counter() - t0

    # Warm path: per-quote settlement analytics against cached schedules.
    t0 = time.perf_counter()
    views, ys = [], []
    skipped = 0
    for c in cases:
        try:
            views.append(settlement_view(c.bond, c.settle, cal))
            ys.append(c.true_yield)
        except (SettlementError, TermSheetError):
            skipped += 1
    t_views = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = compile_views(views)
    t_pack = time.perf_counter() - t0
    n = len(views)
    y_true = np.asarray(ys)

    price_times, (p, _, _) = _timed(lambda: price_batch(batch, y_true), repeats)
    solve_times, (y_hat, iters, ok) = _timed(lambda: solve_batch(batch, p), repeats)
    recovered = ok & np.isfinite(y_hat)
    y_err = np.abs(y_hat[recovered] - y_true[recovered])
    p_back = price_batch(batch, np.where(recovered, y_hat, 0.0))[0]
    p_err = np.abs(p_back[recovered] - p[recovered])

    # scalar path: per-call latency on a sample (pre-converted float inputs)
    rng = np.random.default_rng(seed + 1)
    idx = rng.choice(n, size=min(scalar_sample, n), replace=False)
    lat, max_par_y, max_par_p = [], 0.0, 0.0
    scalar_inputs = [(views[i].times_f(), views[i].amounts_f(), views[i].m, float(p[i]), i) for i in idx]
    for t, a, m, target, i in scalar_inputs:
        t1 = time.perf_counter()
        y_s, _ = solve_yield(t, a, m, target)
        lat.append(time.perf_counter() - t1)
        if recovered[i]:
            max_par_y = max(max_par_y, abs(y_s - y_hat[i]))
            max_par_p = max(max_par_p, abs(kernel(t, a, m, y_s)[0] - p[i]))

    ref_idx = idx[: min(reference_sample, len(idx))]
    ref_err = 0.0
    for i in ref_idx:
        ref = float(reference_dirty_price(views[i], float(y_true[i])))
        ref_err = max(ref_err, abs(ref - float(p[i])))

    solve_med = statistics.median(solve_times)
    price_med = statistics.median(price_times)
    scalar_tput = 1.0 / statistics.mean(lat)
    return {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "seed": seed,
        },
        "universe": {
            "bonds": n_bonds,
            "settlements_per_bond": settles_per_bond,
            "tradable_rows": n,
            "skipped_rows": skipped,
            "buckets": len(batch.buckets),
            "max_cashflows_per_row": max(len(v.amounts) for v in views),
            "matrix_cells": batch.cells,
            "padding_overhead": batch.cells / sum(len(v.amounts) for v in views) - 1.0,
        },
        "compile": {
            "schedules_built": len(unique),
            "schedule_build_s": t_sched,
            "schedules_per_s": len(unique) / t_sched,
            "settlement_views_s": t_views,
            "views_per_s": n / t_views,
            "pack_matrix_s": t_pack,
        },
        "vectorised_price_from_yield": {
            "median_s": price_med,
            "min_s": min(price_times),
            "rows_per_s": n / price_med,
            "repeats": repeats,
        },
        "vectorised_yield_from_price": {
            "median_s": solve_med,
            "min_s": min(solve_times),
            "rows_per_s": n / solve_med,
            "converged_fraction": float(recovered.mean()),
            "iterations_mean": float(iters[recovered].mean()),
            "iterations_p99": float(np.percentile(iters[recovered], 99)),
            "iterations_max": int(iters[recovered].max()),
        },
        "scalar_yield_from_price": {
            "sample": len(lat),
            "latency_us_p50": _pct(lat, 50) * 1e6,
            "latency_us_p90": _pct(lat, 90) * 1e6,
            "latency_us_p99": _pct(lat, 99) * 1e6,
            "latency_us_max": max(lat) * 1e6,
            "rows_per_s": scalar_tput,
        },
        "speedup_vectorised_vs_scalar_solve": (n / solve_med) / scalar_tput,
        "accuracy": {
            "round_trip_max_abs_yield_err": float(y_err.max()) if y_err.size else None,
            "round_trip_max_abs_price_err_per_100": float(p_err.max()) if p_err.size else None,
            "scalar_vs_vector_max_abs_yield_diff": max_par_y,
            "scalar_vs_vector_max_abs_price_diff_per_100": max_par_p,
            "float64_vs_50digit_reference_max_abs_price_err_per_100": ref_err,
            "reference_sample": len(ref_idx),
        },
    }
