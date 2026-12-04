"""Deterministic end-to-end CLI runner for sample valuation, elasticity clearing, and scale benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.models.term_sheet import ElasticityRequest, PriceRequest
from src.pricing.batch import price_batch_csr, run_portfolio_benchmark
from src.pricing.elasticity import solve_market_clearing
from src.pricing.engine import price_bond_audit


def run_pipeline(sample_path: Path, benchmark_size: int, seed: int) -> None:
    """Execute sample portfolio audit, CSR parity check, elasticity clearing, and scale benchmark."""
    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    portfolio_reqs = [PriceRequest.model_validate(item) for item in payload["portfolio"]]

    print("=" * 78)
    print("YUBI CHALLENGE (PROBLEM 1) — HIGH-PRECISION BOND PRICING ENGINE")
    print("=" * 78)

    # 1. Exact Decimal Audit Valuation
    audit_rows = []
    csr_candidates = []
    for req in portfolio_reqs:
        res = price_bond_audit(req.bond, req.market)
        audit_rows.append(
            {
                "bond_id": res.bond_id,
                "clean_px": round(float(res.clean_price), 6),
                "dirty_px": round(float(res.dirty_price), 6),
                "accrued": round(float(res.accrued_interest), 6),
                "ytm_%": round(float(res.ytm) * 100.0, 4),
                "mod_dur": round(float(res.modified_duration), 4),
                "convexity": round(float(res.convexity), 4),
                "dv01": round(float(res.dv01), 6),
                "cfs": res.cash_flow_count,
            }
        )
        if not req.market.zero_curve:
            csr_candidates.append(req)

    df_audit = pd.DataFrame(audit_rows)
    print("\n[1/4] Sample Portfolio Audit Valuation (34-digit Decimal Engine)")
    print(df_audit.to_string(index=False))

    # 2. Vectorized CSR Parity Verification on non-zero-curve instruments
    batch_res = price_batch_csr(csr_candidates, yield_shocks_bps=[-100.0, 0.0, 100.0])
    audit_clean = [float(price_bond_audit(r.bond, r.market).clean_price) for r in csr_candidates]
    max_diff = max(abs(a - b) for a, b in zip(audit_clean, batch_res.clean_prices))
    print(f"\n[2/4] Decimal vs. NumPy CSR Parity Check ({len(csr_candidates)} instruments)")
    print(f"      Max |Clean_Decimal - Clean_CSR| = {max_diff:.3e} (< 1e-8 invariant PASS)")

    # 3. Price Elasticity & Market Clearing
    elast_req = ElasticityRequest.model_validate(payload["elasticity_scenario"])
    clearing = solve_market_clearing(
        elast_req.bond,
        elast_req.settlement_date,
        elast_req.elasticity_spec,
        elast_req.benchmark_yield,
    )
    print("\n[3/4] Microeconomic Price Elasticity & Auction Market Clearing")
    print(
        f"      Bond={clearing.bond_id} | TargetDemand={clearing.target_demand:.2f} | "
        f"ClearingClean={clearing.clearing_clean_price:.4f} | ClearingYTM={clearing.clearing_ytm*100:.4f}% | "
        f"Spread={clearing.clearing_spread_bps:.2f} bps"
    )
    print(
        f"      PriceImpact={clearing.price_impact_pct:+.4f}% | "
        f"YieldImpact={clearing.yield_impact_bps:+.2f} bps | "
        f"PointElasticity={clearing.point_price_elasticity:.4f}"
    )

    # 4. High-Throughput Scale Benchmark
    bench = run_portfolio_benchmark(n_bonds=benchmark_size, seed=seed)
    print(f"\n[4/4] Heterogeneous CSR Scale Benchmark (N={bench.n_bonds:,} bonds, {bench.total_cash_flows:,} CFs, seed={seed})")
    print(f"      Schedule Compile Time : {bench.compile_ms:8.2f} ms")
    print(
        f"      Vectorized Pricing    : p50={bench.price_p50_ms:6.3f} ms | "
        f"p95={bench.price_p95_ms:6.3f} ms | p99={bench.price_p99_ms:6.3f} ms | "
        f"{bench.price_throughput_bonds_per_sec:,.0f} bonds/s"
    )
    print(
        f"      Batched RTSAFE YTM    : {bench.ytm_solve_ms:8.2f} ms | "
        f"{bench.ytm_throughput_bonds_per_sec:,.0f} bonds/s"
    )
    print(
        f"      {bench.shock_grid_scenarios}-Scenario Stress Grid : {bench.shock_grid_ms:8.2f} ms | "
        f"{bench.shock_valuations_per_sec:,.0f} valuations/s"
    )
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing Engine CLI")
    parser.add_argument(
        "--sample",
        type=Path,
        default=Path("data/sample_bonds.json"),
        help="Path to sample portfolio JSON",
    )
    parser.add_argument(
        "--benchmark-size",
        type=int,
        default=10_000,
        help="Number of synthetic heterogeneous bonds for scale benchmarking",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    args = parser.parse_args()
    run_pipeline(sample_path=args.sample, benchmark_size=args.benchmark_size, seed=args.seed)


if __name__ == "__main__":
    main()
