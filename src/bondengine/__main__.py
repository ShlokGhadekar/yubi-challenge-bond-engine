"""CLI: ``python -m bondengine {run,bench,price}``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .app import run_pipeline
from .bench import run_benchmark


def _print_run(res: dict) -> None:
    rows, rej, book, bench, man = res["rows"], res["rejections"], res["book"], res["bench"], res["manifest"]
    print(f"\n== Pricing: {len(rows)} quotes priced, {len(rej)} rejected ==")
    hdr = f"{'quote':<8}{'bond':<24}{'settle':<12}{'yield%':>10}{'clean':>11}{'accrued':>9}{'ModDur':>8}{'DV01':>8}{'Z(bp)':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        zs = f"{r.z_spread_bps:8.1f}" if r.z_spread_bps is not None else f"{'-':>8}"
        print(
            f"{r.quote_id:<8}{r.bond_id:<24}{r.settle_date:<12}{r.yield_pct:>10.4f}{r.clean:>11.5f}"
            f"{r.accrued:>9.4f}{r.modified_duration:>8.3f}{r.dv01:>8.4f}{zs}"
        )
    if rej:
        print("\nRejected (by design -- adversarial rows in the sample):")
        for rj in rej:
            print(f"  [{rj.source}] {rj.record_id}: {rj.reason}")
    if book:
        print(f"\n== Book-build: {book['bond_id']} ==")
        print(
            f"  issue {book['issue_lots']} lots | cut-off {book['cutoff_yield_pct']}% | "
            f"allotted {book['allotted_lots']} | subscribed {book['subscription_ratio']:.2f}x | "
            f"proceeds {book['issuer_proceeds']}"
        )
        el = book["elasticity"]
        if el["constant_elasticity_fit"] is not None:
            print(
                f"  price elasticity of demand (ln Q ~ ln P): {el['constant_elasticity_fit']:.2f} "
                f"(R^2 {el['r_squared']:.3f})"
            )
    if bench:
        v, s, a = bench["vectorised_yield_from_price"], bench["scalar_yield_from_price"], bench["accuracy"]
        print(f"\n== Benchmark ({bench['universe']['tradable_rows']:,} synthetic rows) ==")
        print(f"  vectorised price-from-yield : {bench['vectorised_price_from_yield']['rows_per_s']:,.0f} rows/s")
        print(f"  vectorised yield-from-price : {v['rows_per_s']:,.0f} rows/s "
              f"(mean {v['iterations_mean']:.2f} / max {v['iterations_max']} Newton iters)")
        print(f"  scalar yield-from-price     : p50 {s['latency_us_p50']:.1f}us  p99 {s['latency_us_p99']:.1f}us")
        print(f"  speed-up (vector vs scalar) : {bench['speedup_vectorised_vs_scalar_solve']:.1f}x")
        print(f"  max round-trip yield error  : {a['round_trip_max_abs_yield_err']:.2e}")
        print(f"  max float64 vs 50-digit ref : {a['float64_vs_50digit_reference_max_abs_price_err_per_100']:.2e} per 100")
    print(f"\npricing_hash {man['pricing_hash'][:16]}  wall time {man['wall_time_s']}s  -> artefacts in out/")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondengine")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="price sample data, clear the book, benchmark")
    r.add_argument("--data", type=Path, default=Path("data/sample"))
    r.add_argument("--out", type=Path, default=Path("out"))
    r.add_argument("--bench-bonds", type=int, default=20_000)
    r.add_argument("--bench-settles", type=int, default=5)
    r.add_argument("--seed", type=int, default=20261206)
    b = sub.add_parser("bench", help="benchmark only")
    b.add_argument("--bonds", type=int, default=20_000)
    b.add_argument("--settles", type=int, default=5)
    b.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args(argv)

    if args.cmd == "run":
        res = run_pipeline(
            args.data, args.out, bench_bonds=args.bench_bonds, bench_settles=args.bench_settles, seed=args.seed
        )
        _print_run(res)
        return 0
    if args.cmd == "bench":
        print(json.dumps(run_benchmark(args.bonds, args.settles, args.seed), indent=2))
        return 0
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
