"""Regression + independent-reference tests for the street-convention yield model."""

from __future__ import annotations

import random
from datetime import date
from decimal import Decimal

import pytest

from src.models.term_sheet import (
    BondTermSheet,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    MarketQuote,
)
from src.pricing.engine import price_bond_audit


@pytest.mark.parametrize(
    "day_count",
    [DayCountConvention.THIRTY_360_US, DayCountConvention.THIRTY_E_360, DayCountConvention.ACT_ACT_ICMA],
)
@pytest.mark.parametrize(
    "bdc",
    [
        BusinessDayConvention.UNADJUSTED,
        BusinessDayConvention.FOLLOWING,
        BusinessDayConvention.MODIFIED_FOLLOWING,
    ],
)
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_identity_every_convention(
    day_count: DayCountConvention,
    bdc: BusinessDayConvention,
    freq: int,
) -> None:
    """YTM == coupon on a coupon date must give exactly par under every roll rule and frequency.

    Restricted to day counts whose regular-period accrual equals 1/m (ACT/360 coupons scale by
    actual days / 360 rather than 1/m, so par-at-par is not an algebraic identity there).
    """
    ts = BondTermSheet(
        bond_id="PAR",
        face_value=Decimal("100"),
        issue_date=date(2020, 1, 15),
        maturity_date=date(2030, 1, 15),
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal("0.06"),
        frequency=freq,
        day_count=day_count,
        business_day_convention=bdc,
    )
    res = price_bond_audit(
        ts, MarketQuote(settlement_date=date(2021, 1, 15), yield_to_maturity=Decimal("0.06"))
    )
    assert abs(res.clean_price - Decimal("100")) < Decimal("1e-20")


def test_cross_validation_against_quantlib() -> None:
    """Fuzz 300 random fixed-rate bonds against QuantLib's independent implementation."""
    ql = pytest.importorskip("QuantLib")
    rng = random.Random(7)
    checked = 0
    for _ in range(300):
        dc = rng.choice(["30/360 US", "30E/360", "ACT/ACT ICMA"])
        m = rng.choice([1, 2, 4, 12])
        yrs = rng.randint(2, 20)
        iss = date(rng.randint(2018, 2024), rng.randint(1, 12), rng.choice([1, 10, 15, 20, 25]))
        mat = date(iss.year + yrs, iss.month, iss.day)
        cpn = round(rng.uniform(0.01, 0.12), 4)
        y = round(rng.uniform(0.005, 0.15), 4)
        sd = date(iss.year + rng.randint(0, yrs - 1), rng.randint(1, 12), rng.randint(1, 28))
        if not (iss < sd < mat):
            continue
        ts = BondTermSheet(
            bond_id="Q",
            face_value=Decimal("100"),
            issue_date=iss,
            maturity_date=mat,
            coupon_type=CouponType.FIXED,
            coupon_rate=Decimal(str(cpn)),
            frequency=m,
            day_count=DayCountConvention(dc),
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        ours = price_bond_audit(
            ts, MarketQuote(settlement_date=sd, yield_to_maturity=Decimal(str(y)))
        )

        def qd(d: date) -> ql.Date:
            return ql.Date(d.day, d.month, d.year)

        sch = ql.Schedule(
            qd(iss),
            qd(mat),
            ql.Period(12 // m, ql.Months),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        qdc = {
            "30/360 US": ql.Thirty360(ql.Thirty360.USA),
            "30E/360": ql.Thirty360(ql.Thirty360.European),
            "ACT/ACT ICMA": ql.ActualActual(ql.ActualActual.ISMA, sch),
        }[dc]
        bond = ql.FixedRateBond(0, 100.0, sch, [cpn], qdc)
        fq = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}[m]
        ref = ql.BondFunctions.cleanPrice(bond, ql.InterestRate(y, qdc, ql.Compounded, fq), qd(sd))
        assert abs(float(ours.clean_price) - ref) < 1e-9, (dc, m, iss, sd, cpn, y)
        assert abs(float(ours.accrued_interest) - bond.accruedAmount(qd(sd))) < 1e-9
        checked += 1
    assert checked > 200
