"""Microeconomic price elasticity of demand and market-clearing price/yield solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from src.conventions.schedule import generate_schedule
from src.models.term_sheet import (
    BondTermSheet,
    DemandElasticitySpec,
    ElasticityModelType,
    MarketQuote,
)
from src.pricing.engine import (
    compute_accrued_interest,
    compute_discount_times,
    price_bond_audit,
    solve_ytm_decimal,
)


@dataclass(frozen=True, slots=True)
class DemandPoint:
    """Single point on the demand-response curve."""

    clean_price: float
    dirty_price: float
    implied_ytm: float
    spread_bps: float
    aggregate_demand: float


@dataclass(frozen=True, slots=True)
class ElasticityClearingResult:
    """Market-clearing solution and sensitivity analytics under demand/supply shocks."""

    bond_id: str
    reference_clean_price: float
    reference_ytm: float
    target_demand: float
    clearing_clean_price: float
    clearing_dirty_price: float
    clearing_ytm: float
    clearing_spread_bps: float
    price_impact_pct: float
    yield_impact_bps: float
    point_price_elasticity: float
    demand_curve: list[DemandPoint]


def _tranche_demand_isoelastic(
    price: float,
    ref_price: float,
    base_demand: float,
    elasticity: float,
    max_cap: float | None,
) -> float:
    raw = base_demand * ((price / ref_price) ** (-elasticity))
    return min(max_cap, raw) if max_cap is not None else raw


def _tranche_demand_logistic_spread(
    spread: float,
    max_cap: float,
    slope: float,
    mid_spread: float,
) -> float:
    arg = max(-60.0, min(60.0, slope * (spread - mid_spread)))
    return max_cap / (1.0 + math.exp(-arg))


def evaluate_aggregate_demand(
    clean_price: float,
    implied_ytm: float,
    benchmark_yield: float,
    spec: DemandElasticitySpec,
) -> float:
    """Compute downward-sloping aggregate demand Q(P) across single curve or investor tranches."""
    if clean_price <= 0.0:
        raise ValueError("clean_price must be strictly positive.")

    spread = implied_ytm - benchmark_yield
    if spec.tranches:
        total = 0.0
        for tr in spec.tranches:
            if spec.model_type == ElasticityModelType.ISOELASTIC:
                total += _tranche_demand_isoelastic(
                    price=clean_price,
                    ref_price=spec.reference_price,
                    base_demand=tr.base_demand,
                    elasticity=tr.elasticity,
                    max_cap=tr.max_capacity,
                )
            else:
                cap = tr.max_capacity if tr.max_capacity is not None else (2.0 * tr.base_demand)
                total += _tranche_demand_logistic_spread(
                    spread=spread,
                    max_cap=cap,
                    slope=tr.spread_slope,
                    mid_spread=tr.mid_spread,
                )
        return total

    if spec.model_type == ElasticityModelType.ISOELASTIC:
        return _tranche_demand_isoelastic(
            price=clean_price,
            ref_price=spec.reference_price,
            base_demand=spec.reference_demand,
            elasticity=spec.price_elasticity,
            max_cap=spec.max_demand_capacity,
        )

    max_cap = (
        spec.max_demand_capacity
        if spec.max_demand_capacity is not None
        else (2.0 * spec.reference_demand)
    )
    return _tranche_demand_logistic_spread(
        spread=spread,
        max_cap=max_cap,
        slope=spec.spread_slope,
        mid_spread=spec.reference_spread,
    )


def solve_market_clearing(
    term_sheet: BondTermSheet,
    settlement_date: date,
    spec: DemandElasticitySpec,
    benchmark_yield: Decimal = Decimal("0.04"),
) -> ElasticityClearingResult:
    """Solve deterministically for market-clearing clean price P* and implied yield y*."""
    schedule = generate_schedule(term_sheet)
    cash_flows = compute_discount_times(term_sheet, schedule, settlement_date)
    accrued_val = compute_accrued_interest(term_sheet, schedule, settlement_date)
    base_val = price_bond_audit(
        term_sheet,
        MarketQuote(settlement_date=settlement_date, clean_price=Decimal(str(spec.reference_price))),
    )
    rem_principal = float(base_val.remaining_principal)
    accrued_pct = float(accrued_val) / rem_principal * 100.0
    comp_freq = 2 if term_sheet.frequency == 0 else term_sheet.frequency
    bench_f = float(benchmark_yield)

    base_supply = spec.target_supply if spec.target_supply is not None else spec.reference_demand
    target_q = base_supply + spec.order_shock
    if target_q <= 0.0:
        raise ValueError("Effective target demand (target_supply + order_shock) must be > 0.")

    if not spec.tranches and spec.max_demand_capacity is not None and target_q > spec.max_demand_capacity:
        raise ValueError(
            f"Target demand {target_q:.4f} exceeds maximum achievable book capacity ({spec.max_demand_capacity:.4f})."
        )
    if spec.tranches and all(t.max_capacity is not None for t in spec.tranches):
        total_cap = sum(t.max_capacity for t in spec.tranches if t.max_capacity is not None)
        if target_q > total_cap:
            raise ValueError(
                f"Target demand {target_q:.4f} exceeds maximum achievable book capacity ({total_cap:.4f})."
            )

    def _ytm_at_clean(p_clean: float) -> float:
        dirty_val = Decimal(str(rem_principal * (p_clean + accrued_pct) / 100.0))
        y_dec = solve_ytm_decimal(
            cash_flows,
            dirty_val,
            comp_freq,
            initial_guess=base_val.ytm,
            tol=Decimal("1e-11"),
        )
        return float(y_dec)

    def _demand_at_clean(p_clean: float) -> tuple[float, float]:
        y_val = _ytm_at_clean(p_clean)
        q_val = evaluate_aggregate_demand(p_clean, y_val, bench_f, spec)
        return q_val, y_val

    # Bracket [p_lo, p_hi] with Q(p_lo) >= target_q >= Q(p_hi)
    p_lo = max(1.0, spec.reference_price * 0.5)
    p_hi = spec.reference_price * 1.5
    last_q_lo = 0.0

    for _ in range(30):
        try:
            q_lo, _ = _demand_at_clean(p_lo)
        except ValueError as exc:
            raise ValueError(
                f"Target demand {target_q:.4f} exceeds maximum achievable book capacity ({last_q_lo:.4f})."
            ) from exc
        last_q_lo = q_lo
        if q_lo >= target_q:
            break
        p_lo = max(0.05, p_lo * 0.5)
    else:
        raise ValueError(
            f"Target demand {target_q:.4f} exceeds maximum achievable book capacity ({last_q_lo:.4f})."
        )

    for _ in range(30):
        q_hi, _ = _demand_at_clean(p_hi)
        if q_hi <= target_q:
            break
        p_hi = min(1000.0, p_hi * 1.5)
    else:
        raise ValueError(
            f"Target demand {target_q:.4f} falls below minimum book demand at P={p_hi:.2f} ({q_hi:.4f})."
        )

    # Safeguarded bisection for guaranteed monotone convergence across capped/piecewise curves
    p_star = 0.5 * (p_lo + p_hi)
    y_star = _ytm_at_clean(p_star)
    for _ in range(70):
        p_mid = 0.5 * (p_lo + p_hi)
        q_mid, y_mid = _demand_at_clean(p_mid)
        p_star, y_star = p_mid, y_mid
        if abs(q_mid - target_q) <= 1e-9 * max(1.0, target_q) or abs(p_hi - p_lo) <= 1e-9:
            break
        if q_mid > target_q:
            p_lo = p_mid
        else:
            p_hi = p_mid

    # Finite-difference empirical point price elasticity -(dQ/Q)/(dP/P)
    eps_step = max(1e-4, p_star * 1e-4)
    q_up, _ = _demand_at_clean(p_star + eps_step)
    q_dn, _ = _demand_at_clean(max(0.01, p_star - eps_step))
    q_center, _ = _demand_at_clean(p_star)
    point_elasticity = -((q_up - q_dn) / max(1e-12, q_center)) / ((2.0 * eps_step) / p_star)

    # Build 7-point diagnostic demand schedule around clearing price
    multipliers = [0.94, 0.97, 0.99, 1.0, 1.01, 1.03, 1.06]
    curve: list[DemandPoint] = []
    for mult in multipliers:
        p_c = max(0.5, p_star * mult)
        q_c, y_c = _demand_at_clean(p_c)
        curve.append(
            DemandPoint(
                clean_price=p_c,
                dirty_price=p_c + accrued_pct,
                implied_ytm=y_c,
                spread_bps=(y_c - bench_f) * 10_000.0,
                aggregate_demand=q_c,
            )
        )

    ref_ytm_f = float(base_val.ytm)
    return ElasticityClearingResult(
        bond_id=term_sheet.bond_id,
        reference_clean_price=spec.reference_price,
        reference_ytm=ref_ytm_f,
        target_demand=target_q,
        clearing_clean_price=p_star,
        clearing_dirty_price=p_star + accrued_pct,
        clearing_ytm=y_star,
        clearing_spread_bps=(y_star - bench_f) * 10_000.0,
        price_impact_pct=((p_star - spec.reference_price) / spec.reference_price) * 100.0,
        yield_impact_bps=(y_star - ref_ytm_f) * 10_000.0,
        point_price_elasticity=point_elasticity,
        demand_curve=curve,
    )
