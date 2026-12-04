"""Price elasticity monotonicity, market-clearing, extreme yield, and batch stress tests."""

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from src.models.term_sheet import (
    BondTermSheet,
    CouponType,
    DayCountConvention,
    DemandElasticitySpec,
    ElasticityModelType,
    InvestorTranche,
    MarketQuote,
)
from src.pricing.batch import _generate_synthetic_portfolio, price_batch_csr
from src.pricing.elasticity import evaluate_aggregate_demand, solve_market_clearing
from src.pricing.engine import price_bond_audit


def _sample_bond() -> BondTermSheet:
    return BondTermSheet(
        bond_id="ELAST-10Y",
        face_value=Decimal("1000"),
        issue_date=date(2024, 1, 15),
        maturity_date=date(2034, 1, 15),
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal("0.065"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )


def test_demand_monotonicity_isoelastic_and_logistic() -> None:
    """Higher price (lower yield/spread) strictly lowers investor demand."""
    iso_spec = DemandElasticitySpec(
        model_type=ElasticityModelType.ISOELASTIC,
        reference_price=100.0,
        reference_demand=500.0,
        price_elasticity=3.0,
    )
    q_low_p = evaluate_aggregate_demand(95.0, 0.072, 0.04, iso_spec)
    q_mid_p = evaluate_aggregate_demand(100.0, 0.065, 0.04, iso_spec)
    q_high_p = evaluate_aggregate_demand(105.0, 0.058, 0.04, iso_spec)
    assert q_low_p > q_mid_p > q_high_p

    log_spec = DemandElasticitySpec(
        model_type=ElasticityModelType.LOGISTIC_SPREAD,
        reference_price=100.0,
        reference_demand=500.0,
        spread_slope=80.0,
        reference_spread=0.025,
    )
    l_low_p = evaluate_aggregate_demand(95.0, 0.072, 0.04, log_spec)
    l_mid_p = evaluate_aggregate_demand(100.0, 0.065, 0.04, log_spec)
    l_high_p = evaluate_aggregate_demand(105.0, 0.058, 0.04, log_spec)
    assert l_low_p > l_mid_p > l_high_p


def test_market_clearing_supply_shock_and_multi_tranche() -> None:
    """Positive issuance shock pushes clearing price down and yield up; tranche caps bind cleanly."""
    bond = _sample_bond()
    settlement = date(2026, 3, 2)

    base_spec = DemandElasticitySpec(
        model_type=ElasticityModelType.ISOELASTIC,
        reference_price=101.0,
        reference_demand=1000.0,
        price_elasticity=2.8,
        target_supply=1000.0,
        order_shock=0.0,
    )
    shock_up = DemandElasticitySpec(
        model_type=ElasticityModelType.ISOELASTIC,
        reference_price=101.0,
        reference_demand=1000.0,
        price_elasticity=2.8,
        target_supply=1000.0,
        order_shock=250.0,
    )
    shock_dn = DemandElasticitySpec(
        model_type=ElasticityModelType.ISOELASTIC,
        reference_price=101.0,
        reference_demand=1000.0,
        price_elasticity=2.8,
        target_supply=1000.0,
        order_shock=-200.0,
    )

    res_base = solve_market_clearing(bond, settlement, base_spec)
    res_up = solve_market_clearing(bond, settlement, shock_up)
    res_dn = solve_market_clearing(bond, settlement, shock_dn)

    assert abs(res_base.clearing_clean_price - 101.0) < 1e-6
    assert res_up.clearing_clean_price < res_base.clearing_clean_price < res_dn.clearing_clean_price
    assert res_up.clearing_ytm > res_base.clearing_ytm > res_dn.clearing_ytm
    assert abs(res_up.point_price_elasticity - 2.8) < 1e-3

    # Multi-tranche capped logistic auction book
    tranche_spec = DemandElasticitySpec(
        model_type=ElasticityModelType.LOGISTIC_SPREAD,
        reference_price=100.0,
        reference_demand=600.0,
        target_supply=750.0,
        tranches=(
            InvestorTranche(
                tranche_id="PENSION",
                base_demand=300.0,
                elasticity=2.0,
                max_capacity=600.0,
                spread_slope=100.0,
                mid_spread=0.02,
            ),
            InvestorTranche(
                tranche_id="HEDGE_FUND",
                base_demand=300.0,
                elasticity=4.5,
                max_capacity=500.0,
                spread_slope=140.0,
                mid_spread=0.03,
            ),
        ),
    )
    res_tranche = solve_market_clearing(bond, settlement, tranche_spec, benchmark_yield=Decimal("0.04"))
    q_check = evaluate_aggregate_demand(
        res_tranche.clearing_clean_price,
        res_tranche.clearing_ytm,
        0.04,
        tranche_spec,
    )
    assert abs(q_check - 750.0) < 1e-5


def test_adversarial_edge_yields_and_infeasible_bounds() -> None:
    """Engine survives extreme near-zero/negative/distressed yields and rejects infeasible inputs."""
    bond = _sample_bond()
    settlement = date(2026, 3, 2)

    for extreme_y in [Decimal("-0.04"), Decimal("0.000001"), Decimal("0.85")]:
        val = price_bond_audit(bond, MarketQuote(settlement_date=settlement, yield_to_maturity=extreme_y))
        inv = price_bond_audit(bond, MarketQuote(settlement_date=settlement, dirty_price=val.dirty_price))
        assert abs(inv.ytm - extreme_y) < Decimal("1e-9")

    # Settlement on maturity date must fail explicitly
    with pytest.raises(ValueError, match="strictly before maturity_date"):
        price_bond_audit(
            bond,
            MarketQuote(settlement_date=bond.maturity_date, yield_to_maturity=Decimal("0.05")),
        )

    # Supply exceeding total capped auction book must fail explicitly
    capped_spec = DemandElasticitySpec(
        model_type=ElasticityModelType.ISOELASTIC,
        reference_price=100.0,
        reference_demand=100.0,
        price_elasticity=2.0,
        max_demand_capacity=120.0,
        target_supply=150.0,
    )
    with pytest.raises(ValueError, match="exceeds maximum achievable book capacity"):
        solve_market_clearing(bond, settlement, capped_spec)


def test_batch_throughput_and_stress_grid_finite() -> None:
    """2,000-bond heterogeneous portfolio + 5-shock grid completes cleanly with finite outputs."""
    reqs = _generate_synthetic_portfolio(n_bonds=2000, seed=123)
    res = price_batch_csr(reqs, yield_shocks_bps=[-200.0, -50.0, 0.0, 50.0, 200.0])

    assert len(res.bond_ids) == 2000
    assert res.shocked_clean_prices.shape == (2000, 5)
    assert np.all(np.isfinite(res.clean_prices))
    assert np.all(np.isfinite(res.ytms))
    assert np.all(res.clean_prices > 0.0)
    assert np.all(res.modified_durations > 0.0)
    # Verify monotonic shock ordering across entire 2,000-bond book: -200bps > 0bps > +200bps
    assert np.all(res.shocked_clean_prices[:, 0] > res.shocked_clean_prices[:, 2])
    assert np.all(res.shocked_clean_prices[:, 2] > res.shocked_clean_prices[:, 4])


def test_fastapi_endpoints_and_adversarial_payloads() -> None:
    """FastAPI endpoints serve valid responses and reject malformed/infeasible inputs cleanly."""
    from fastapi.testclient import TestClient
    from src.api.app import app

    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"

    bond_payload = {
        "bond_id": "API-5Y",
        "face_value": "1000",
        "issue_date": "2024-01-15",
        "maturity_date": "2029-01-15",
        "coupon_type": "FIXED",
        "coupon_rate": "0.06",
        "frequency": 2,
        "day_count": "ACT/ACT ICMA",
    }
    price_resp = client.post(
        "/price",
        json={
            "bond": bond_payload,
            "market": {"settlement_date": "2026-04-15", "yield_to_maturity": "0.055"},
        },
    )
    assert price_resp.status_code == 200
    assert float(price_resp.json()["clean_price"]) > 100.0

    batch_resp = client.post(
        "/batch",
        json={
            "mode": "vectorized",
            "yield_shocks_bps": [-50.0, 0.0, 50.0],
            "items": [
                {
                    "bond": bond_payload,
                    "market": {"settlement_date": "2026-04-15", "yield_to_maturity": "0.055"},
                }
            ],
        },
    )
    assert batch_resp.status_code == 200
    assert batch_resp.json()["count"] == 1

    elast_resp = client.post(
        "/elasticity",
        json={
            "bond": bond_payload,
            "settlement_date": "2026-04-15",
            "benchmark_yield": "0.04",
            "elasticity_spec": {
                "model_type": "ISOELASTIC",
                "reference_price": 101.0,
                "reference_demand": 500.0,
                "price_elasticity": 2.5,
                "order_shock": 50.0,
            },
        },
    )
    assert elast_resp.status_code == 200
    assert elast_resp.json()["clearing_clean_price"] < 101.0

    # Adversarial extra field + post-maturity settlement
    bad_extra = client.post("/price", json={"bond": {**bond_payload, "unknown": 1}, "market": {"settlement_date": "2026-04-15", "yield_to_maturity": "0.05"}})
    assert bad_extra.status_code == 422

    bad_settle = client.post(
        "/price",
        json={"bond": bond_payload, "market": {"settlement_date": "2030-01-01", "yield_to_maturity": "0.05"}},
    )
    assert bad_settle.status_code == 422

