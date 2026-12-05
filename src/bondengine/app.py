"""End-to-end run: load sample data, price, clear the book, benchmark, write artefacts."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path

from .bench import run_benchmark
from .demand import clear_book, elasticity_fit
from .engine import PricingRow, price_quotes
from .marketdata import Rejection, load_book, load_calendars, load_curves, load_quotes, load_termsheets
from .pricing import analytics_from_yield
from .reference import settlement_amount

__all__ = ["run_pipeline", "canonical_hash"]


def _canon(x):
    if isinstance(x, float):
        return f"{x:.10f}"
    if isinstance(x, Decimal):
        return str(x)
    if isinstance(x, dict):
        return {k: _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return x


def canonical_hash(obj) -> str:
    """SHA-256 of a canonical JSON rendering (floats fixed to 10 dp, keys sorted)."""
    return hashlib.sha256(json.dumps(_canon(obj), sort_keys=True).encode()).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def price_dataset(data: Path) -> tuple[list[PricingRow], list[Rejection], dict | None]:
    cals = load_calendars(data / "calendars.json")
    bonds, rej_ts = load_termsheets(data / "termsheets.json", cals)
    curves = load_curves(data / "curves.json")
    quotes, rej_q = load_quotes(data / "quotes.csv", bonds)
    rows, rej_p = price_quotes(quotes, bonds, cals, curves)
    book = None
    if (data / "book.json").exists() and (data / "bids.csv").exists():
        book = _book_report(data, bonds, cals)
    rejections = sorted(rej_ts + rej_q + rej_p, key=lambda r: (r.source, r.record_id, r.reason))
    return rows, rejections, book


def _book_report(data: Path, bonds, cals) -> dict:
    book = load_book(data / "book.json", data / "bids.csv")
    bond = bonds[book.bond_id]
    cal = cals[bond.calendar]

    def clean_at(y: float) -> float:
        return analytics_from_yield(bond, book.settle_date, y, cal).clean

    res = clear_book(book.bids, book.issue_lots, max_yield=book.max_yield, allotment=book.allotment)
    el = elasticity_fit(book.bids, clean_at)
    proceeds = None
    if res.cutoff_yield is not None:
        a = analytics_from_yield(bond, book.settle_date, float(res.cutoff_yield), cal)
        proceeds = settlement_amount(a.dirty, book.lot_face * res.allotted_lots)
    return {
        "bond_id": book.bond_id,
        "issue_lots": book.issue_lots,
        "lot_face": str(book.lot_face),
        "allotment": book.allotment.value,
        "max_yield_pct": str(book.max_yield * 100) if book.max_yield is not None else None,
        "cutoff_yield_pct": str(res.cutoff_yield * 100) if res.cutoff_yield is not None else None,
        "allotted_lots": res.allotted_lots,
        "subscription_ratio": res.subscription_ratio,
        "fully_subscribed": res.fully_subscribed,
        "issuer_proceeds": str(proceeds) if proceeds is not None else None,
        "elasticity": {
            "constant_elasticity_fit": el.constant_elasticity,
            "r_squared": el.r_squared,
            "arc_elasticities": list(el.arc),
            "demand_curve": [
                {"yield_pct": y * 100, "clean_price": p, "cumulative_lots": q} for y, p, q in el.points
            ],
        },
        "allocations": [
            {
                "bid_id": a.bid_id,
                "investor": a.investor,
                "bid_yield_pct": str(a.bid_yield * 100),
                "bid_lots": a.bid_lots,
                "allotted_lots": a.allotted_lots,
                "allotted_yield_pct": str(a.allotted_yield * 100) if a.allotted_yield is not None else None,
            }
            for a in res.allocations
        ],
    }


def run_pipeline(data: Path, out: Path, *, bench_bonds: int, bench_settles: int, seed: int) -> dict:
    t_start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    rows, rejections, book = price_dataset(data)

    with (out / "pricing.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(PricingRow.__dataclass_fields__))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in r.as_dict().items()})
    with (out / "rejections.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["source", "record_id", "reason"])
        w.writeheader()
        for rj in rejections:
            w.writerow(asdict(rj))
    if book is not None:
        (out / "bookbuild.json").write_text(json.dumps(book, indent=2))

    bench = None
    if bench_bonds > 0:
        bench = run_benchmark(n_bonds=bench_bonds, settles_per_bond=bench_settles, seed=seed)
        (out / "benchmark.json").write_text(json.dumps(bench, indent=2))

    inputs = sorted(p for p in data.iterdir() if p.is_file())
    manifest = {
        "inputs_sha256": {p.name: _sha_file(p) for p in inputs},
        "pricing_hash": canonical_hash([r.as_dict() for r in rows]),
        "rejections_hash": canonical_hash([asdict(r) for r in rejections]),
        "bookbuild_hash": canonical_hash(book) if book is not None else None,
        "priced": len(rows),
        "rejected": len(rejections),
        "wall_time_s": round(time.perf_counter() - t_start, 3),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"rows": rows, "rejections": rejections, "book": book, "bench": bench, "manifest": manifest}
