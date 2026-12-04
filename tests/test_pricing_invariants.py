"""Empirical financial invariants and Decimal-vs-CSR parity tests."""

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from src.models.term_sheet import (
    AmortizationEntry,
    BondTermSheet,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    MarketQuote,
    PriceRequest,
    StepRateEntry,
    ZeroCurvePoint,
)
from src.pricing.batch import price_batch_csr
from src.pricing.engine import price_bond_audit


def test_par_bond_identity_on_coupon_date() -> None:
    """On a coupon date with YTM == coupon_rate, clean == dirty == 100 and accrued == 0."""
    ts = BondTermSheet(
        bond_id="PAR-5Y",
        face_value=Decimal("1000"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_bond_audit(
        ts,
        MarketQuote(settlement_date=date(2026, 1, 15), yield_to_maturity=Decimal("0.06")),
    )
    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")
    assert abs(res.dirty_price - Decimal("100")) < Decimal("1e-12")


def test_clean_plus_accrued_equals_dirty_and_zero_coupon_parity() -> None:
    """Zero-coupon Macaulay duration equals remaining time t, and clean + accrued == dirty."""
    ts = BondTermSheet(
        bond_id="ZCB-5Y",
        face_value=Decimal("1000"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_type=CouponType.ZERO,
        coupon_rate=Decimal("0"),
        frequency=0,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    settlement = date(2026, 1, 1)
    ytm = Decimal("0.05")
    res = price_bond_audit(ts, MarketQuote(settlement_date=settlement, yield_to_maturity=ytm))

    t_expected = Decimal((date(2030, 1, 1) - settlement).days) / Decimal(365)
    p_expected = Decimal("100") * ((Decimal("1") + ytm / Decimal("2")) ** (-Decimal("2") * t_expected))
    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - res.dirty_price) < Decimal("1e-28")
    assert abs(res.dirty_price - p_expected) < Decimal("1e-10")
    assert abs(res.macaulay_duration - t_expected) < Decimal("1e-12")


def test_zero_curve_flat_parity_and_taylor_greeks() -> None:
    """Flat zero curve + spread matches continuous flat YTM, and Greeks match finite differences."""
    ts = BondTermSheet(
        bond_id="CURVE-BOND",
        face_value=Decimal("1000"),
        issue_date=date(2024, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal("0.055"),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    settlement = date(2026, 3, 10)
    flat_r = Decimal("0.042")
    spread = Decimal("0.013")

    res_curve = price_bond_audit(
        ts,
        MarketQuote(
            settlement_date=settlement,
            zero_curve=(
                ZeroCurvePoint(tenor_years=Decimal("1"), zero_rate=flat_r),
                ZeroCurvePoint(tenor_years=Decimal("10"), zero_rate=flat_r),
            ),
            benchmark_spread=spread,
            compounding_frequency=0,
        ),
    )
    res_flat = price_bond_audit(
        ts,
        MarketQuote(
            settlement_date=settlement,
            yield_to_maturity=flat_r + spread,
            compounding_frequency=0,
        ),
    )
    assert abs(res_curve.dirty_price - res_flat.dirty_price) < Decimal("1e-11")
    assert abs(res_curve.ytm - (flat_r + spread)) < Decimal("1e-11")

    # Finite-difference verification of Modified Duration and Convexity
    dy = Decimal("0.0001")
    p_up = price_bond_audit(
        ts, MarketQuote(settlement_date=settlement, yield_to_maturity=flat_r + spread + dy, compounding_frequency=0)
    ).dirty_price
    p_dn = price_bond_audit(
        ts, MarketQuote(settlement_date=settlement, yield_to_maturity=flat_r + spread - dy, compounding_frequency=0)
    ).dirty_price
    fd_mod_dur = -(p_up - p_dn) / (Decimal("2") * dy * res_flat.dirty_price)
    fd_conv = (p_up - Decimal("2") * res_flat.dirty_price + p_dn) / (dy * dy * res_flat.dirty_price)
    assert abs(fd_mod_dur - res_flat.modified_duration) < Decimal("1e-5")
    assert abs(fd_conv - res_flat.convexity) < Decimal("1e-3")


@settings(max_examples=40, deadline=None)
@given(
    years=st.integers(min_value=1, max_value=20),
    freq=st.sampled_from([1, 2, 4, 12]),
    coupon_bps=st.integers(min_value=0, max_value=1400),
    ytm_bps=st.integers(min_value=-350, max_value=3000),
    settle_offset=st.integers(min_value=1, max_value=300),
    day_count=st.sampled_from(list(DayCountConvention)),
)
def test_price_ytm_roundtrip_and_monotonicity_property(
    years: int,
    freq: int,
    coupon_bps: int,
    ytm_bps: int,
    settle_offset: int,
    day_count: DayCountConvention,
) -> None:
    """Price -> YTM -> Price round-trip, strict monotonicity, and positive convexity hold universally."""
    issue = date(2024, 1, 15)
    maturity = date(2024 + years, 1, 15)
    settlement = issue + timedelta(days=settle_offset)
    ytm = Decimal(ytm_bps) / Decimal("10000")

    ts = BondTermSheet(
        bond_id="PROP-BOND",
        face_value=Decimal("1000"),
        issue_date=issue,
        maturity_date=maturity,
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal(coupon_bps) / Decimal("10000"),
        frequency=freq,
        day_count=day_count,
    )
    val_from_y = price_bond_audit(ts, MarketQuote(settlement_date=settlement, yield_to_maturity=ytm))
    val_from_p = price_bond_audit(
        ts, MarketQuote(settlement_date=settlement, clean_price=val_from_y.clean_price)
    )

    assert abs(val_from_p.ytm - ytm) < Decimal("1e-9")
    assert abs(val_from_p.dirty_price - val_from_y.dirty_price) < Decimal("1e-9")
    assert val_from_y.modified_duration > Decimal("0")
    assert val_from_y.convexity > Decimal("0")

    # Monotonicity check at ytm + 100 bps
    val_hi = price_bond_audit(
        ts, MarketQuote(settlement_date=settlement, yield_to_maturity=ytm + Decimal("0.01"))
    )
    assert val_from_y.dirty_price > val_hi.dirty_price


def test_decimal_audit_vs_csr_numpy_batch_parity() -> None:
    """Plane B vectorized CSR engine matches Plane A Decimal audit engine across mixed structures."""
    settlement = date(2026, 4, 1)
    requests = [
        PriceRequest(
            bond=BondTermSheet(
                bond_id="B1-FIXED",
                issue_date=date(2024, 1, 15),
                maturity_date=date(2030, 1, 15),
                coupon_type=CouponType.FIXED,
                coupon_rate=Decimal("0.065"),
                frequency=2,
                day_count=DayCountConvention.ACT_ACT_ICMA,
            ),
            market=MarketQuote(settlement_date=settlement, yield_to_maturity=Decimal("0.058")),
        ),
        PriceRequest(
            bond=BondTermSheet(
                bond_id="B2-ZERO",
                issue_date=date(2024, 1, 1),
                maturity_date=date(2032, 1, 1),
                coupon_type=CouponType.ZERO,
                coupon_rate=Decimal("0"),
                frequency=0,
                day_count=DayCountConvention.ACT_365F,
            ),
            market=MarketQuote(settlement_date=settlement, clean_price=Decimal("68.5")),
        ),
        PriceRequest(
            bond=BondTermSheet(
                bond_id="B3-STEP-AMORT",
                face_value=Decimal("10000"),
                issue_date=date(2024, 7, 1),
                maturity_date=date(2028, 7, 1),
                coupon_type=CouponType.STEP_UP,
                coupon_rate=Decimal("0.05"),
                frequency=4,
                day_count=DayCountConvention.ACT_360,
                step_schedule=(
                    StepRateEntry(effective_date=date(2024, 7, 1), rate=Decimal("0.05")),
                    StepRateEntry(effective_date=date(2026, 7, 1), rate=Decimal("0.075")),
                ),
                amortization_schedule=(
                    AmortizationEntry(payment_date=date(2027, 7, 1), principal_fraction=Decimal("0.4")),
                ),
            ),
            market=MarketQuote(settlement_date=settlement, clean_price=Decimal("101.25")),
        ),
    ]

    batch_res = price_batch_csr(requests, yield_shocks_bps=[0.0, 50.0])
    for idx, req in enumerate(requests):
        audit_res = price_bond_audit(req.bond, req.market)
        assert abs(batch_res.clean_prices[idx] - float(audit_res.clean_price)) < 1e-8
        assert abs(batch_res.dirty_prices[idx] - float(audit_res.dirty_price)) < 1e-8
        assert abs(batch_res.ytms[idx] - float(audit_res.ytm)) < 1e-9
        assert abs(batch_res.modified_durations[idx] - float(audit_res.modified_duration)) < 1e-8
        assert abs(batch_res.convexities[idx] - float(audit_res.convexity)) < 1e-7
        assert abs(batch_res.dv01s[idx] - float(audit_res.dv01)) < 1e-9
        assert abs(batch_res.shocked_clean_prices[idx, 0] - batch_res.clean_prices[idx]) < 1e-9
