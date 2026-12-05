"""End-to-end: adversarial market data, fuzzed inputs, determinism."""

from __future__ import annotations

import csv
import random
import shutil
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.app import canonical_hash, price_dataset, run_pipeline
from bondengine.marketdata import load_quotes, load_termsheets

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def test_sample_dataset_prices_good_rows_and_rejects_bad_ones():
    rows, rejections, book = price_dataset(SAMPLE)
    priced = {r.quote_id for r in rows}
    rejected = {(r.source, r.record_id) for r in rejections}
    assert {f"Q{i:03d}" for i in range(1, 16)} <= priced
    assert not any(q.startswith("X") for q in priced)
    for qid in ("X001", "X002", "X003", "X004", "X005", "X006", "X007", "X008", "X009", "X010"):
        assert ("quote", qid) in rejected, qid
    assert ("quote", "Q001") in rejected  # the duplicate row, not the original
    for bid in ("BAD-MATURITY", "BAD-STUB", "BAD-FLOAT-COUPON", "BAD-FREQ"):
        assert ("termsheet", bid) in rejected, bid
    assert book is not None and book["fully_subscribed"]
    assert sum(a["allotted_lots"] for a in book["allocations"]) == book["issue_lots"]


def test_yield_and_price_quotes_agree_on_same_bond():
    rows, _, _ = price_dataset(SAMPLE)
    q1, q2 = (next(r for r in rows if r.quote_id == q) for q in ("Q001", "Q002"))
    assert q1.accrued == q2.accrued
    assert (q1.yield_pct - q2.yield_pct) * (q1.clean - q2.clean) < 0  # lower yield <=> higher price


def test_pipeline_is_deterministic_and_order_independent(tmp_path):
    data2 = tmp_path / "shuffled"
    shutil.copytree(SAMPLE, data2)
    with (SAMPLE / "quotes.csv").open() as fh:
        header, *lines = fh.read().splitlines()
    # Keep the first occurrence of the duplicated id first so 'which row is the duplicate' is unchanged.
    first_q001 = lines.index(next(line for line in lines if line.startswith("Q001,")))
    head, rest = lines[: first_q001 + 1], lines[first_q001 + 1 :]
    random.Random(11).shuffle(rest)
    (data2 / "quotes.csv").write_text("\n".join([header, *head, *rest]) + "\n")

    a = run_pipeline(SAMPLE, tmp_path / "a", bench_bonds=0, bench_settles=0, seed=1)["manifest"]
    b = run_pipeline(SAMPLE, tmp_path / "b", bench_bonds=0, bench_settles=0, seed=1)["manifest"]
    c = run_pipeline(data2, tmp_path / "c", bench_bonds=0, bench_settles=0, seed=1)["manifest"]
    assert a["pricing_hash"] == b["pricing_hash"] == c["pricing_hash"]
    assert a["rejections_hash"] == b["rejections_hash"] == c["rejections_hash"]
    assert a["bookbuild_hash"] == b["bookbuild_hash"]
    assert (tmp_path / "a" / "pricing.csv").read_bytes() == (tmp_path / "b" / "pricing.csv").read_bytes()


def test_canonical_hash_sensitive_to_value_changes():
    assert canonical_hash({"a": 1.0}) != canonical_hash({"a": 1.0 + 1e-9})
    assert canonical_hash({"a": 1.0, "b": 2}) == canonical_hash({"b": 2, "a": 1.0})


cell = st.one_of(
    st.text(max_size=12),
    st.sampled_from(["", "nan", "inf", "-0", "1e308", "2026-02-30", "2026-12-04", "CLEAN_PRICE", "YIELD"]),
    st.floats(allow_nan=True, allow_infinity=True).map(str),
)


@settings(max_examples=60)
@given(st.lists(st.lists(cell, min_size=6, max_size=6), max_size=25))
def test_fuzzed_quote_files_never_crash_the_engine(tmp_path_factory, rows):
    bonds, _ = load_termsheets(SAMPLE / "termsheets.json")
    p = tmp_path_factory.mktemp("fuzz") / "quotes.csv"
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quote_id", "bond_id", "trade_date", "settle_date", "quote_type", "value"])
        for r in rows:
            r[1] = random.Random(len(r[0])).choice(sorted(bonds) + [r[1]])
            w.writerow(r)
    quotes, rej = load_quotes(p, bonds)
    assert len(quotes) + len(rej) == len(rows)
    from bondengine.calendar import WEEKENDS_ONLY
    from bondengine.engine import price_quotes
    from bondengine.marketdata import load_calendars

    priced, rej2 = price_quotes(quotes, bonds, load_calendars(SAMPLE / "calendars.json"))
    assert len(priced) + len(rej2) == len(quotes)
    assert WEEKENDS_ONLY.name == "WEEKENDS"
