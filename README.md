# Yubi Engineering Challenge — Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income valuation, yield-to-maturity inversion, analytical risk Greeks, and microeconomic price-elasticity market-clearing engine.

---

## Architecture Overview

The engine separates **exact financial accounting** from **cache-friendly vectorized portfolio execution** behind strict `Pydantic v2` boundary validation:

```
Request / JSON ──► Pydantic v2 TermSheet & MarketQuote (strict invariants)
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
 Plane A: Decimal Audit Engine    Plane B: CSR NumPy Batch Engine
 • 34-digit ROUND_HALF_EVEN       • Zero-padding Compressed Sparse Row
 • Exact dates, stubs, EOM, hols  • Contiguous float64 cf & tenor arrays
 • Safeguarded RTSAFE YTM solver  • np.add.reduceat + masked RTSAFE
 • Zero-curve & single-bond API   • 2D yield-shock stress grids
        │                               │
        └───────────────┬───────────────┘
                        ▼
        Microeconomic Elasticity & Clearing Solver
        • Isoelastic Q(P) & Logistic Spread Q(s)
        • Multi-tranche book aggregation & P*, y* clearing
```

### Repository Structure
* `src/models/term_sheet.py` — Immutable Pydantic v2 schemas (`BondTermSheet`, `MarketQuote`, `DemandElasticitySpec`, API payloads)
* `src/conventions/day_count.py` — `ACT/360`, `ACT/365F`, `30/360 US`, `30E/360`, `ACT/ACT ISDA`, `ACT/ACT ICMA`, and ISDA business-day roll rules
* `src/conventions/schedule.py` — Schedule generator supporting frequencies (`0, 1, 2, 4, 12`), front/back short/long stubs, EOM rules, step-up coupons, and principal amortization
* `src/pricing/engine.py` — 34-digit `Decimal` cash-flow discounting, accrued interest, safeguarded `RTSAFE` YTM solver, Macaulay/Modified Duration, Convexity, and DV01
* `src/pricing/elasticity.py` — Isoelastic & logistic spread-elastic demand curves and multi-tranche auction clearing solver
* `src/pricing/batch.py` — Zero-padding CSR NumPy compiler, vectorized `RTSAFE` YTM solver, 2D shock-grid engine, and scale benchmarker
* `src/api/app.py` — FastAPI service (`/health`, `/price`, `/batch`, `/elasticity`) with bounded thread-pool offloading
* `src/cli.py` — Deterministic end-to-end sample, parity, elasticity, and 10,000-bond benchmark runner
* `tests/` — Automated unit, Hypothesis property-based invariant, parity, and adversarial stress tests

---

## One-Command Execution (`< 3 minutes`)

### Primary One-Command Container Run
```bash
make docker-run        # builds the pinned container, runs the full test suite, then the end-to-end CLI
```

### Option A: Local Python (`make run`)
```bash
make run               # installs the fully pinned requirements.lock, runs tests, then the CLI
```
Or directly on Windows / without `make`:
```powershell
pip install --no-cache-dir --no-deps -r requirements.lock
python -m pytest -q
python -m src.cli --sample data/sample_bonds.json --benchmark-size 10000 --seed 42
```

### Option B: Reproducible Docker Container (`docker run`)
```bash
docker build -t yubi-bond-pricing:latest .
docker run --rm yubi-bond-pricing:latest
```

### Live FastAPI Server (Technical Defense Demo)
```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```
Endpoints:
* `GET /health` — Service liveness probe
* `POST /price` — Single-bond 34-digit `Decimal` audit valuation
* `POST /batch` — Vectorized CSR portfolio valuation & shock grid (`mode="vectorized"`) or exact audit (`mode="audit"`)
* `POST /elasticity` — Demand-curve evaluation and market-clearing price/yield discovery

---

## Verification Suite
```bash
python -m pytest -v
```
Covers day-count leap/EOM edge cases, schedule stub/amortization conservation, Hypothesis property tests (Price ↔ YTM round-trip `< 1e-9`, monotonicity, positive convexity), Decimal-vs-CSR parity (`< 1e-8`), par identity across 4 frequencies × 3 business-day rolls × 3 day counts, **independent cross-validation against QuantLib 1.44 on 300 fuzzed bonds (`< 1e-9`)**, demand monotonicity, extreme yields (`-4%` to `+85%`), and FastAPI adversarial payloads.
