**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Aritra Pradhan
**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE11127
**GitHub Repository Link:** https://github.com/AR2706/yubi-challenge-
**Target Commit Hash:** 19192cd09630cf19dc72171a385532cf83d8606c

## 1. Problem Definition
Fixed-income desks require deterministic valuation across heterogeneous bonds (fixed, zero-coupon, step-up, floating, amortizing), exact day-count and holiday rules, reliable YTM inversion, analytical Greeks, and demand-elasticity market clearing—without rounding drift or solver divergence.

## 2. Solution Approach with Usecase
1. Submit JSON term sheets, market quotes (yield, clean/dirty price, or zero curve), or portfolio batches via CLI (`src/cli.py`) or FastAPI (`/price`, `/batch`, `/elasticity`).
2. `Pydantic v2` (`frozen=True`, `extra="forbid"`) enforces date ordering, coupon rules, amortization bounds (`<=1.0`), and yield domains.
3. Single-bond/audit calls use a 34-digit `Decimal` kernel; portfolios compile into Compressed Sparse Row (CSR) `NumPy` arrays for vectorized pricing, batched YTM solving, and shock grids.
4. Issuance desks query `/elasticity` for clearing price $P^*$, yield $y^*$, and spread impact under supply shocks.

**Decision Trade-off:** Splitting an exact `Decimal` audit plane from a `float64` CSR execution plane delivers regulatory accounting precision alongside 327k+ bonds/sec throughput.

## 3. User Interface Design
* **CLI (`make docker-run` / `make run`):** Outputs `pandas` valuation tables, Decimal-vs-CSR parity check, clearing metrics, and latency percentiles.
* **REST API (`uvicorn src.api.app:app`):** `GET /health`, `POST /price`, `POST /batch` (`vectorized`/`audit`), `POST /elasticity` returning JSON (`HTTP 422` on domain errors).

## 4. System Architecture & Technical Approach
* **Conventions & Schedule:** `ACT/360`, `ACT/365F`, `30/360 US` (NASD Feb EOM), `30E/360`, `ACT/ACT ISDA` (leap splitting), `ACT/ACT ICMA` (quasi-coupon stubs); `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`, `UNADJUSTED` with holiday calendars.
* **Valuation & Greeks:** $df_i(y)=(1+y/m)^{-m t_i}$ (or $e^{-y t_i}$), $D_{\text{mod}}=-\frac{1}{P}\frac{dP}{dy}$, $C=\frac{1}{P}\frac{d^2P}{dy^2}$, $\text{DV01}=D_{\text{mod}}\cdot P \cdot 10^{-4}$. `FLOATING` projects current index+spread, so reported duration reflects spread duration; rate reset duration equals time to next reset.
* **Safeguarded `RTSAFE` Solver:** Auto-expands `[lo, hi]` brackets and combines Newton-Raphson with bisection fallback whenever Newton exits `(lo, hi)` or converges slower than bisection.
* **CSR Layout:** Contiguous 1D `cf_values`, `year_fracs`, and `bond_offsets` eliminate zero-padding waste and evaluate PV plus `(N × S)` shock grids via `np.add.reduceat`.
* **Price Elasticity:** Isoelastic $Q(P)=Q_0(P/P_0)^{-\varepsilon}$ and logistic spread-elastic $Q(s)=Q_{\max}/(1+e^{-k(s-s_0)})$ multi-tranche books solved via bracketed bisection.

## 5. Invariants, Concurrency & Edge Conditions
* **Invariants:** Clean + Accrued = Dirty (`<1e-24`); Price $\leftrightarrow$ YTM round-trip (`<1e-9`); price-yield monotonicity; positive convexity; Decimal-vs-CSR parity (`1.279e-13 < 1e-8`); amortization conservation ($\sum \text{principal}=\text{face}$); par identity (`YTM == coupon` on coupon dates $\Rightarrow$ `100`) across all rolls/frequencies; `QuantLib 1.44` cross-validation on 300 fuzzed bonds (`<1e-9`).
* **Concurrency:** Immutable models, thread-local `decimal.localcontext()`, bounded `ThreadPoolExecutor(4)` offloading.
* **Edge Cases:** `Feb 29` leap years, EOM `31st` rolls, short/long stubs, yields `-4%` to `+85%`, infeasible capped demand, post-maturity settlement, malformed payloads.

## 6. Empirical Benchmarks & Performance Metrics
* **Container Environment:** `python:3.13.1-slim-bookworm` (`requirements.lock`, `NumPy 2.2.0`, `Pandas 2.2.3`, `QuantLib 1.44`, `PYTHONHASHSEED=0`, `seed=42`).
* **Baseline Workload:** $N=10,000$ heterogeneous bonds (10% zero-coupon, 90% fixed across 4 frequencies, 6 day-counts, 4–24y tenors, `464,854` CFs, `200` benchmark repeats).
* **Observed Container Results (`docker run` ~`20s`):**
  * Schedule Compile: `8,434.65 ms`
  * Vectorized Pricing: `p50=32.157 ms`, `p95=57.015 ms`, `p99=79.296 ms` (`310,972 bonds/s`)
  * Batched `RTSAFE` YTM: `352.36 ms` (`28,380 bonds/s`)
  * 11-Scenario Stress Grid (`110,000` valuations): `155.88 ms` (`705,654 valuations/s`, streamed L3-resident 1D passes)
  * Verification Suite: `57/57` tests passing (`6.27s` in Docker; `9.66s` on Windows 11 host).

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-offs:** CSR removes zero-padding waste on mixed tenors (`1Y`–`25Y`) at the cost of one-time schedule compilation; Python+NumPy keeps inner loops in C while preserving domain clarity.
* **10× Bottleneck (`100k` bonds / `4.65M` CFs):** Vectorized pricing stays sub-second (`~0.31s`), while single-threaded Python `Decimal` schedule compilation (`~104s`) dominates.
* **Remediation:** Cache CSR schedules by term-sheet hash, vectorize regular schedule generation in NumPy/Cython, and shard compilation across multiprocessing workers.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Antigravity AI (Gemini model); Claude (Anthropic) for pre-submission review.
* **Diagnosed AI Bugs & Fixes:**
  1. *False Early Exit in `solve_ytm_decimal`:* `Hypothesis` falsified Price $\leftrightarrow$ YTM parity (`years=7, ytm=0`). Initial `RTSAFE` evaluated midpoint `y` before narrowing `[lo, hi]`, causing bisection to exit prematurely. Fixed by updating `lo`/`hi` before the loop.
  2. *$O(P^2)$ ICMA Bottleneck:* `cProfile` exposed repeated backward walks in `compute_discount_times` (`44.95s` compile). Replaced with an $O(P)$ accumulator and fast month-length lookup (`~10.4s`).
  3. *Rolled Payment Dates in Yield Clock:* Review caught discount time measured to adjusted `payment_date`, pricing a 6% `30/360` par bond at `99.9964` instead of `100`. Fixed by timing to unadjusted `accrual_end` (street convention) while keying inclusion on `payment_date`; verified via 36-case par matrix and `QuantLib` cross-check.
