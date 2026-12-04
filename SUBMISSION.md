**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Aritra Pradhan
**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE11127
**GitHub Repository Link:** https://github.com/AR2706/yubi-challenge-
**Target Commit Hash:** a3425227430275c0fde09b3e27ef387c1beddac3

## 1. Problem Definition
Fixed-income platforms require deterministic valuation across heterogeneous bonds (fixed, zero-coupon, step-up, floating, amortizing), exact day-count and holiday conventions, reliable YTM inversion, analytical risk Greeks, and demand-elasticity market clearing—without rounding drift or solver divergence.

## 2. Solution Approach with Usecase
1. Submit a JSON term sheet, market quote (yield, clean/dirty price, or zero curve), or batch portfolio via CLI (`src/cli.py`) or FastAPI (`/price`, `/batch`, `/elasticity`).
2. `Pydantic v2` (`frozen=True`, `extra="forbid"`) enforces date ordering, coupon rules, amortization bounds (`<=1.0`), and yield domains.
3. Single-bond and audit calls use a 34-digit `Decimal` kernel; large portfolios compile into Compressed Sparse Row (CSR) `NumPy` arrays for vectorized valuation, batched YTM solving, and shock grids.
4. Primary-issuance desks query `/elasticity` to obtain clearing price $P^*$, clearing yield $y^*$, and spread impact under supply shocks.

**Decision Trade-off:** Splitting an exact `Decimal` audit plane from a `float64` CSR execution plane delivers both accounting precision and 180k+ bonds/sec throughput.

## 3. User Interface Design
* **CLI (`make run`):** Outputs `pandas` valuation tables (`clean_px`, `dirty_px`, `accrued`, `ytm_%`, `mod_dur`, `convexity`, `dv01`), Decimal-vs-CSR parity check, clearing metrics, and scale benchmarks.
* **REST API (`uvicorn src.api.app:app`):** `GET /health`, `POST /price`, `POST /batch` (`vectorized`/`audit`), and `POST /elasticity` returning JSON (`HTTP 422` on domain errors).

## 4. System Architecture & Technical Approach
* **Conventions & Schedule:** `ACT/360`, `ACT/365F`, `30/360 US` (NASD Feb EOM), `30E/360`, `ACT/ACT ISDA` (leap splitting), `ACT/ACT ICMA` (quasi-coupon stubs); `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`, `UNADJUSTED` with holiday calendars.
* **Valuation & Greeks:** $df_i(y)=(1+y/m)^{-m t_i}$ (or $e^{-y t_i}$), $D_{\text{mod}}=-\frac{1}{P}\frac{dP}{dy}$, $C=\frac{1}{P}\frac{d^2P}{dy^2}$, $\text{DV01}=D_{\text{mod}}\cdot P \cdot 10^{-4}$.
* **Safeguarded `RTSAFE` Solver:** Auto-expands `[lo, hi]` brackets and combines Newton-Raphson with bisection fallback whenever Newton exits `(lo, hi)` or converges slower than bisection.
* **CSR Representation:** Contiguous 1D `cf_values`, `year_fracs`, and `bond_offsets` arrays eliminate 2D padding waste and evaluate PV plus `(N × S)` shock grids via `np.add.reduceat`.
* **Price Elasticity:** Isoelastic $Q(P)=Q_0(P/P_0)^{-\varepsilon}$ and logistic spread-elastic $Q(s)=Q_{\max}/(1+e^{-k(s-s_0)})$ multi-tranche books solved via bracketed bisection.

## 5. Invariants, Concurrency & Edge Conditions
* **Invariants:** Clean + Accrued = Dirty (`<1e-24`); Price $\leftrightarrow$ YTM round-trip (`<1e-9`); price-yield monotonicity; positive convexity; Decimal-vs-CSR parity (`1.279e-13 < 1e-8`); amortization conservation ($\sum \text{principal}=\text{face}$).
* **Concurrency:** Immutable models, thread-local `decimal.localcontext()`, and bounded `ThreadPoolExecutor(4)` offloading keep `/health` non-blocking.
* **Edge Cases:** `Feb 29` leap years, EOM `31st` rolls, short/long stubs, yields from `-4%` to `+85%`, infeasible capped demand, post-maturity settlement, and malformed payloads.

## 6. Empirical Benchmarks & Performance Metrics
* **Environment:** Windows 11, Python `3.13.14`, `NumPy 2.2.0`, `Pandas 2.2.3`, `PYTHONHASHSEED=0`, `seed=42`.
* **Baseline Workload:** $N=10,000$ heterogeneous bonds (10% zero-coupon, 90% fixed across 4 frequencies, 6 day-counts, 4–24y tenors, `464,854` cash flows).
* **Observed Results:**
  * Schedule Compile: `6,844.49 ms`
  * Vectorized Pricing: `p50=53.241 ms`, `p95=55.165 ms`, `p99=55.725 ms` (`187,826 bonds/s`)
  * Batched `RTSAFE` YTM: `508.88 ms` (`19,651 bonds/s`)
  * 11-Scenario Stress Grid (`110,000` valuations): `401.95 ms` (`273,669 valuations/s`)
  * Verification Suite: `20/20` tests passing (`3.66s`).

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-offs:** CSR removes zero-padding overhead on mixed tenors (`1Y`–`25Y`) at the cost of one-time schedule compilation; Python+NumPy keeps math vectorized in C while maintaining readable domain logic.
* **10× Bottleneck (`100k` bonds / `4.65M` CFs):** Vectorized pricing stays sub-second (`~0.55s`), whereas single-threaded Python `Decimal` schedule compilation (`~68s`) dominates.
* **Remediation:** Cache CSR schedules by term-sheet hash, vectorize regular schedule generation in NumPy/Cython, and shard compilation across multiprocessing workers.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Used:** Antigravity AI coding assistant (Gemini model).
* **Diagnosed AI Bugs & Fixes:**
  1. *False Early Exit in `solve_ytm_decimal`:* `Hypothesis` falsified Price $\leftrightarrow$ YTM parity (`years=7, ytm=0, coupon=12.59%`). The initial `RTSAFE` draft computed `y = 0.5*(lo+hi)` (`0.0759`) before updating `[lo, hi]`; when iteration 0 chose bisection, `y_next == y` exited prematurely at `7.59%`. Fixed by updating `lo`/`hi` with initial `f(y)` before the loop.
  2. *$O(P^2)$ ICMA Bottleneck:* `cProfile` exposed repeated backward quasi-period walks in `compute_discount_times` (`44.95s` compile). Replaced with an $O(P)$ incremental accumulator and fast month-length lookup (`6.84s`, `6.57×` faster).
