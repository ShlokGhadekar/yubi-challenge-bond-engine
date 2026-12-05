# Yubi Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income pricing engine. It takes term sheets, market
quotes, holiday calendars and zero curves, and produces clean/dirty prices, yields, accrued
interest, duration, convexity, DV01, Z-spread and price elasticity. It also includes a
book-building module that clears a primary issue and estimates the price elasticity of
investor demand.

## Run it (one command)

```bash
make run          # docker build (pinned) -> pytest invariant suite -> pricing run -> 100k-row benchmark
```

If Docker isn't available, this runs the same flow in a hash-verified virtualenv:

```bash
make run-local    # ~30 s end-to-end on an Apple M2, including venv creation
```

Other targets: `make test`, `make explore` (2,000 fresh Hypothesis examples per property),
`make bench`.

Outputs go to `out/`: `pricing.csv`, `rejections.csv`, `bookbuild.json`, `benchmark.json`,
and `manifest.json` (SHA-256 of every input file plus canonical hashes of every output).

## Execution flow

```
termsheets.json ─► parse + validate (Decimal) ─► build exact schedule (Fraction, cached per bond)
calendars.json  ─┘                                         │
quotes.csv ─► row-level validation ─► settlement view (accrued, ex-coupon, times, amounts)
                       │ rejections.csv                    │
                                              bucketed float64 matrices (by family × 2^k flows)
                                                           │
                         vectorised safeguarded Newton (price→yield)  /  vectorised kernel (yield→price)
                                                           │
curves.json ─► Z-spread / curve price            P, dP/dy, d²P/dy² ─► duration, convexity, DV01, elasticity
book.json + bids.csv ─► demand curve ─► uniform/multiple-yield clearing ─► integer-lot allocation
```

## Module map (`src/bondengine/`)

| Module | Responsibility |
|---|---|
| `dates.py`, `calendar.py` | Month arithmetic (EOM-aware, drift-free), business-day calendars, FOLLOWING / MODIFIED_FOLLOWING / PRECEDING / MODIFIED_PRECEDING / UNADJUSTED |
| `daycount.py` | ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA (notional-period stubs), ACT/ACT AFB (SEBI leap rule), 30/360 Bond Basis, 30/360 US (SIFMA), 30E/360, all as **exact rationals** |
| `instrument.py` | `Bond` term sheet: Decimal coupon/face/redemption, frequency 0/1/2/4/12, stubs, amortisation, ex-coupon days, settlement lag, yield convention |
| `schedule.py` | Backward roll from maturity, short and long front stubs, amortisation, redemption premium, payment-date adjustment, collision detection |
| `pricing.py` | Settlement view, accrued interest, analytic kernel (P, P′, P″), safeguarded Newton solver, risk measures |
| `batch.py` | Bucketed vectorised kernel and solver (NumPy) |
| `reference.py` | 50-digit `decimal` reference pricer, plus half-even settlement-amount rounding |
| `curve.py` | Zero curve (linear in log-DF), curve price, Z-spread |
| `demand.py` | Demand curve, arc and constant-elasticity fit, book clearing with largest-remainder pro-rata |
| `marketdata.py` | JSON/CSV ingestion; each bad row becomes a `Rejection` and the run continues |
| `engine.py`, `app.py` | Orchestration, artefact writing, canonical output hashing |
| `synth.py`, `bench.py` | Seeded out-of-sample universe and benchmark |

## Yield conventions

* `STREET`: compounded at coupon frequency, with a fractional first period on the unadjusted
  schedule. This is the ICMA / US street / Indian G-sec convention. Excel `PRICE`/`YIELD`
  parity is tested.
* `XIRR`: annual compounding on actual payment dates with ACT/365 exponents. This is how SEBI
  prescribes YTM for Indian corporate bonds. Excel `XIRR` parity is tested.
* `CONTINUOUS`: continuous compounding with ACT/365F times, consistent with zero curves.

## Input formats (see `data/sample/`)

* `termsheets.json`: numeric terms must be **strings** (`"0.0718"`). A JSON float is rejected
  because it has already lost exactness.
* `quotes.csv`: `quote_id,bond_id,trade_date,settle_date,quote_type,value`. `quote_type` is
  `CLEAN_PRICE` (per 100) or `YIELD` (percent). If `settle_date` is blank, it defaults to the
  trade date plus the bond's settlement lag in business days.
* `calendars.json`, `curves.json` (keyed by currency), `book.json`, `bids.csv`.

The sample deliberately mixes valid and adversarial rows: unknown bond, negative or NaN
price, duplicate ID, settlement after maturity, a 5000% yield, a malformed date, an off-roll
first coupon, a float coupon, and an unsolvable price.

## Tests (`tests/`, 99 tests, about 3 s)

* **External parity:** Excel `PRICE`, `YIELD` and `XIRR` documented examples; the ISDA 2006
  ACT/ACT example; a textbook bond value.
* **Invariants (Hypothesis, run over the full convention space):** price↔yield round trips;
  strict monotonicity and convexity; 0 ≤ AI ≤ coupon (and ≤ 0 when ex-coupon);
  `dirty = clean + AI`; par at coupon date; analytic duration and convexity equal to finite
  differences; schedule contiguity and conservation of principal; day-count additivity;
  regular period = exactly 1.
* **Numerical parity:** vectorised = scalar to 1e-12 in yield; float64 within 1e-10 of the
  50-digit reference; batch results bit-identical under row permutation.
* **Allocation invariants:** never over-allot, price priority, within one lot of the exact
  pro-rata share, independent of submission order.
* **Adversarial and fuzz:** poisoned rows are isolated inside a batch; random garbage CSVs
  never crash the engine; the end-to-end output hash is identical across reruns and shuffled
  input.
