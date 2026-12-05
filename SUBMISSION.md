**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Shlok Lobhas Ghadekar
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE0557
**GitHub Repository Link:** https://github.com/ShlokGhadekar/yubi-challenge-bond-engine
**Target Commit Hash:** e3c23fc3a661755dcb599f798ca807feb2cb26b8

## 1. Problem Definition
The engine turns term sheets and quotes into exact, reproducible settlement analytics: accrued interest, price↔yield, duration, convexity, DV01, Z-spread and elasticity. It covers every cash-moving convention (day counts, stubs, month-end rolls, holidays, ex-coupon, amortisation) at production throughput.

## 2. Solution Approach with Use Case
1. Load term sheets. Schedules are built at load time, so off-roll coupons and holiday collisions are rejected before trading.
2. Quotes (clean price or yield) are validated row by row. Bad rows go to `rejections.csv`; the run continues.
3. Each quote returns yield/price, AI, risk measures and a Z-spread against its currency curve.
4. A new issue's bid book is cleared into integer-lot allotments, and the demand elasticity is reported.

**Trade-offs:** exact rationals for term-sheet math, but float64 for discounting, because the 50-digit reference shows float error below 1e-12 per 100. Vectorised NumPy over a compiled core: reproducible build, 0.7M solves/s single-threaded.

## 3. User Interface
A CLI (`python -m bondengine run|bench`) that prints a report and writes CSV/JSON artefacts plus a SHA-256 manifest.

## 4. System Architecture & Technical Approach
- **Formulation:** `P(y)=Σaₖ·DF`, with `DF=(1+y/m)^(−t)` or `e^(−yt)`. STREET uses `t=w+k` periods, where `w` is the ICMA notional-period fraction. XIRR (the SEBI convention) uses `t=days/365` on adjusted pay dates. One kernel returns P, P′ and P″ analytically, giving ModDur=−P′/P, Convexity=P″/P and elasticity=P′y/P.
- **Exactness:** day counts return `Fraction`, and coupons go Decimal→Fraction. Schedules are offset from a fixed maturity anchor rather than rolled iteratively, so dates never drift.
- **Solver:** safeguarded Newton inside a maintained bracket, with bisection as the fallback. P is strictly decreasing and convex, so the root is unique. Convergence is a relative price tolerance of 1e-13.
- **Batch layout:** rows are bucketed by (compounding family, next power of two of the flow count). Padding is 43%, versus over 90% with naive padding, and converged rows leave the working set.
- **Demand:** bids become `Q(P)` via the pricer, with arc elasticity and an OLS fit of ln Q on ln P. Clearing uses the lowest covering yield, with Hamilton pro-rata at the margin.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed:**
- `dirty=clean+AI`, with 0≤AI≤coupon (AI≤0 when ex-coupon).
- Price is strictly decreasing and convex in yield, and equals par on a coupon date when y=c.
- Principal is conserved.
- Allotment never exceeds the issue or any bid, and price priority holds.
- Outputs are bit-identical under input permutation.
- Pure functions, so work shards safely across processes.

**Edge cases tested:** long and short stubs, zero-length 30E/360 stubs, Feb-29 AFB coupons, EOM Feb/Aug, PRECEDING rolls paid before settlement, settlement one day before maturity, negative yields, an 89%-yield distressed bond, 50-year maturities, poisoned batch rows, fuzzed CSVs, and malformed books.

## 6. Empirical Benchmarks
Apple M2, single thread, Python 3.13.1, NumPy 2.2.1. 99,998 seeded rows across all conventions, with yields drawn from U(−1%,20%) plus 3% from U(20%,150%). Timings are the median of 5 runs.

| Metric | Result |
|---|---|
| Vectorised yield→price | 5.43M rows/s |
| Vectorised price→yield | 698k rows/s (4.5 mean, 8 p99 iterations) |
| Scalar solve latency | p50 12µs, p99 154µs |
| Vectorised speed-up | 15.0× |
| Round-trip yield error | 1.2e-11 |
| float64 vs 50-digit reference | 5.8e-13 per 100 |
| Settlement views (cached) | 45k/s |
| Cold exact schedules | 2.4k bonds/s |
| Excel PRICE example | matches to 1e-9 |

## 7. Trade-Off Analysis & Scalability Limits
- **10× bottleneck:** cold schedule building (Python `Fraction`) would take about 7 minutes for 1M bonds. Remedy: persist schedules at term-sheet ingestion, since they are static, and shard by bond or port the generator to Rust.
- **Memory:** about 57 MB of matrices per 100k rows. Remedy: stream 64k-row blocks across cores.
- **Out of scope:** floaters, embedded options, US Treasury final-period simple yield.

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Anthropic, Claude Opus 5.5). Each defect below was caught by tests or the benchmark.
1. **Absolute solver tolerance.** The solver stopped at |ΔP|<1e-11, and the benchmark showed a 0.69 round-trip yield error: for deep-discount bonds, a whole band of yields reprices within 1e-11. Switching to a relative tolerance brought the error down to 1.2e-11.
2. **Over-strict guard.** The code rejected zero-length periods, but a 30 Dec→31 Dec stub legitimately measures 0 under 30E/360. The guard was removed.
3. **Unsorted loader rejections.** Shuffling the input changed the output hash. The permutation test caught it.
4. **Yield floor at −95%.** This let a 1e12 garbage price "solve". The floor is now −50%.
