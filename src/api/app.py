"""FastAPI HTTP service for single-bond audit pricing, CSR batch valuation, and demand clearing."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src import __version__
from src.models.term_sheet import (
    BatchValuationRequest,
    ElasticityRequest,
    PriceRequest,
)
from src.pricing.batch import price_batch_csr
from src.pricing.elasticity import solve_market_clearing
from src.pricing.engine import price_bond_audit

_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="yubi-pricing")

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version=__version__,
    description="Deterministic Decimal audit + CSR NumPy vectorized bond pricing and elasticity engine.",
)


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError) -> JSONResponse:
    """Translate domain validation/root-finding errors into structured HTTP 422 responses."""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "version": __version__}


@app.post("/price")
async def price_single(payload: PriceRequest) -> dict[str, Any]:
    """Price a single bond using 34-digit Decimal audit precision."""
    result = price_bond_audit(payload.bond, payload.market)
    data = asdict(result)
    return {k: (str(v) if not isinstance(v, (str, int)) else v) for k, v in data.items()}


@app.post("/batch")
async def price_batch(payload: BatchValuationRequest) -> dict[str, Any]:
    """Price a portfolio in either vectorized CSR NumPy mode or exact Decimal audit mode."""
    loop = asyncio.get_running_loop()

    if payload.mode == "audit":
        if len(payload.items) > 1000:
            raise HTTPException(
                status_code=422,
                detail="Audit mode supports at most 1,000 bonds per request; use vectorized mode for larger batches.",
            )

        def _run_audit() -> list[dict[str, Any]]:
            out = []
            for item in payload.items:
                res = asdict(price_bond_audit(item.bond, item.market))
                out.append({k: (str(v) if not isinstance(v, (str, int)) else v) for k, v in res.items()})
            return out

        results = await loop.run_in_executor(_EXECUTOR, _run_audit)
        return {"mode": "audit", "count": len(results), "results": results}

    def _run_vectorized() -> dict[str, Any]:
        batch = price_batch_csr(payload.items, yield_shocks_bps=payload.yield_shocks_bps)
        return {
            "mode": "vectorized",
            "count": len(batch.bond_ids),
            "elapsed_ms": round(batch.elapsed_ms, 4),
            "shock_scenarios_bps": batch.shock_scenarios_bps.tolist(),
            "results": [
                {
                    "bond_id": batch.bond_ids[i],
                    "dirty_price": float(batch.dirty_prices[i]),
                    "clean_price": float(batch.clean_prices[i]),
                    "accrued_interest": float(batch.accrued_interests[i]),
                    "ytm": float(batch.ytms[i]),
                    "macaulay_duration": float(batch.macaulay_durations[i]),
                    "modified_duration": float(batch.modified_durations[i]),
                    "convexity": float(batch.convexities[i]),
                    "dv01": float(batch.dv01s[i]),
                    "shocked_clean_prices": batch.shocked_clean_prices[i].tolist(),
                }
                for i in range(len(batch.bond_ids))
            ],
        }

    return await loop.run_in_executor(_EXECUTOR, _run_vectorized)


@app.post("/elasticity")
async def elasticity_clearing(payload: ElasticityRequest) -> dict[str, Any]:
    """Solve for market-clearing price/yield under demand elasticity and supply shocks."""
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        _EXECUTOR,
        solve_market_clearing,
        payload.bond,
        payload.settlement_date,
        payload.elasticity_spec,
        payload.benchmark_yield,
    )
    return {
        "bond_id": result.bond_id,
        "reference_clean_price": result.reference_clean_price,
        "reference_ytm": result.reference_ytm,
        "target_demand": result.target_demand,
        "clearing_clean_price": result.clearing_clean_price,
        "clearing_dirty_price": result.clearing_dirty_price,
        "clearing_ytm": result.clearing_ytm,
        "clearing_spread_bps": result.clearing_spread_bps,
        "price_impact_pct": result.price_impact_pct,
        "yield_impact_bps": result.yield_impact_bps,
        "point_price_elasticity": result.point_price_elasticity,
        "demand_curve": [asdict(pt) for pt in result.demand_curve],
    }
