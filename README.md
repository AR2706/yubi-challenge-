# High-Precision Bond Pricing Engine (Yubi Challenge — Problem 1)

A deterministic bond pricing and auction-clearing engine built in Python. It handles real fixed-income term sheets, day-count and holiday-roll conventions, yield-to-maturity inversion, risk sensitivities, vectorized portfolio valuation, and demand elasticity.

## Quick Start

Everything runs in one command inside a pinned Docker container (`~35s` container run, well under 3 minutes):

```bash
make docker-run
```

Without `make`:

```bash
docker build -t yubi-bond-pricing:latest . && docker run --rm yubi-bond-pricing:latest
```

If you prefer running directly in Python:

```bash
make run
```

Or step-by-step on Windows without `make`:

```powershell
pip install --no-cache-dir --no-deps -r requirements.lock
python -m pytest -q
python -m src.cli --sample data/sample_bonds.json --benchmark-size 10000 --seed 42
```

To launch the HTTP API for interactive testing (`http://127.0.0.1:8000/docs`):

```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

## Architectural Execution Flow

The main design choice is splitting single-bond accounting from bulk portfolio math while validating all inputs once at the boundary with `Pydantic v2`:

```text
JSON / API Request
  └─▶ Pydantic v2 Validation (term_sheet.py)
        └─▶ Schedule & Day-Count Engine (day_count.py, schedule.py)
              ├─▶ Audit Path: 34-digit Decimal + RTSAFE YTM (engine.py)
              ├─▶ Batch Path: CSR NumPy + 1D Shock Streaming (batch.py)
              └─▶ Demand Clearing: Isoelastic / Logistic Tranches (elasticity.py)
                    └─▶ CLI Report (cli.py) / FastAPI JSON (app.py)
```

1. **Boundary & Schedule (`src/models/`, `src/conventions/`):**
   * `term_sheet.py`: Validates dates, coupon types (`FIXED`, `ZERO`, `STEP_UP`, `FLOATING`), stub rules, and amortization schedules.
   * `day_count.py`: Implements `ACT/360`, `ACT/365F`, `30/360 US`, `30E/360`, `ACT/ACT ISDA`, `ACT/ACT ICMA`, and ISDA business-day adjustments (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`).
   * `schedule.py`: Generates cash-flow periods with front/back short and long stubs, end-of-month date preservation, step-up coupons, and sinking-fund principal repayments.

2. **Two Execution Paths (`src/pricing/`):**
   * **Audit path (`engine.py`):** Runs in 34-digit `Decimal` precision (`ROUND_HALF_EVEN`) for exact single-bond valuation, zero-curve discounting, accrued interest, Macaulay/Modified Duration, Convexity, DV01, and a safeguarded Newton + bisection (`RTSAFE`) YTM solver.
   * **Batch path (`batch.py`):** Compiles mixed-maturity portfolios into flat Compressed Sparse Row (`CSR`) NumPy arrays so there is no zero-padding overhead. Uses `np.add.reduceat`, masked vectorized YTM solving, and L3-cache-friendly 1D passes for multi-scenario yield shocks.
   * **Elasticity & Clearing (`elasticity.py`):** Models isoelastic and logistic spread-elastic demand across investor tranches and solves for the market-clearing price and yield when supply or order size shifts.

3. **Runtime & Tests (`src/api/`, `src/cli.py`, `tests/`):**
   * `app.py`: FastAPI endpoints (`/health`, `/price`, `/batch`, `/elasticity`) using a bounded thread pool so large batch jobs do not block health checks.
   * `cli.py`: Runs `data/sample_bonds.json`, checks Decimal-vs-CSR parity, solves the sample auction scenario, and benchmarks 10,000 heterogeneous bonds (`464,854` cash flows).

## Tests

Run the full suite:

```bash
python -m pytest -v
```

All 57 tests cover leap-year and February month-end day counts, stub schedules, Hypothesis round-trip invariants (`Price <-> YTM < 1e-9`), Decimal-vs-CSR parity (`< 1e-12`), par-at-par checks across all rolling conventions and frequencies, cross-validation of 300 random bonds against `QuantLib 1.44` (`< 1e-9`), demand monotonicity, extreme yields, and malformed API payloads.
