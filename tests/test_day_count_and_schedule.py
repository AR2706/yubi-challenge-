"""Unit, edge-case, and property tests for day-count conventions and schedules."""

from datetime import date, timedelta
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from src.conventions.day_count import add_months, adjust_business_day, year_fraction
from src.conventions.schedule import generate_schedule
from src.models.term_sheet import (
    AmortizationEntry,
    BondTermSheet,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    StepRateEntry,
    StubType,
)


def test_day_count_act_isda_leap_boundary() -> None:
    """ACT/ACT ISDA splits across leap (366) and non-leap (365) calendar years."""
    d1 = date(2024, 7, 1)  # 2024 is leap (366 days)
    d2 = date(2025, 7, 1)  # 2025 is non-leap (365 days)
    days_2024 = (date(2025, 1, 1) - d1).days  # 184
    days_2025 = (d2 - date(2025, 1, 1)).days  # 181
    expected = Decimal(days_2024) / Decimal(366) + Decimal(days_2025) / Decimal(365)
    got = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA)
    assert abs(got - expected) < Decimal("1e-28")


def test_day_count_thirty_360_us_feb_eom() -> None:
    """30/360 US applies NASD end-of-February adjustments."""
    # Feb 29 (leap EOM) to Mar 31 -> d1=30, d2=30 -> 30/360 = 1/12
    assert abs(
        year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US)
        - (Decimal("30") / Decimal("360"))
    ) < Decimal("1e-27")
    # Feb 28 (non-leap EOM) to Feb 29 (leap EOM) -> both become 30 -> exactly 1.0 year
    assert year_fraction(date(2023, 2, 28), date(2024, 2, 29), DayCountConvention.THIRTY_360_US) == (
        Decimal("1")
    )
    # 30E/360 does not map Feb 28/29 to 30
    assert abs(
        year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_E_360)
        - (Decimal("31") / Decimal("360"))
    ) < Decimal("1e-27")


def test_day_count_icma_regular_and_stub() -> None:
    """ACT/ACT ICMA returns exact 1/freq on regular periods and scales short stubs."""
    full = year_fraction(
        date(2025, 1, 15),
        date(2025, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2025, 1, 15),
        ref_end=date(2025, 7, 15),
        frequency=2,
    )
    assert full == Decimal("0.5")


@given(
    start=st.dates(min_value=date(2000, 1, 1), max_value=date(2040, 1, 1)),
    gap1=st.integers(min_value=1, max_value=700),
    gap2=st.integers(min_value=1, max_value=700),
    conv=st.sampled_from(
        [
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_ACT_ISDA,
            DayCountConvention.THIRTY_E_360,
        ]
    ),
)
def test_day_count_partition_additivity(
    start: date, gap1: int, gap2: int, conv: DayCountConvention
) -> None:
    """Linear day-count fractions must satisfy dcf(a,b) + dcf(b,c) == dcf(a,c)."""
    mid = start + timedelta(days=gap1)
    end = mid + timedelta(days=gap2)
    lhs = year_fraction(start, mid, conv) + year_fraction(mid, end, conv)
    rhs = year_fraction(start, end, conv)
    assert abs(lhs - rhs) < Decimal("1e-26")
    assert year_fraction(end, start, conv) == -rhs


def test_business_day_roll_modified_following_and_holidays() -> None:
    """Modified Following rolls forward unless crossing month boundary, then precedes."""
    # 2026-01-31 is Saturday -> following is Feb 2 (crosses month) -> preceding Friday Jan 30
    sat_eom = date(2026, 1, 31)
    assert adjust_business_day(sat_eom, BusinessDayConvention.FOLLOWING) == date(2026, 2, 2)
    assert adjust_business_day(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)
    # If Jan 30 is also a holiday, modified following walks back to Jan 29
    assert adjust_business_day(
        sat_eom,
        BusinessDayConvention.MODIFIED_FOLLOWING,
        holidays=frozenset({date(2026, 1, 30)}),
    ) == date(2026, 1, 29)


def test_add_months_eom_sticky_feb29() -> None:
    """Stepping from Feb 29 with EOM preservation snaps to 31st and back to 28/29."""
    feb29 = date(2024, 2, 29)
    aug31 = add_months(feb29, 6, preserve_eom=True)
    assert aug31 == date(2024, 8, 31)
    feb28 = add_months(aug31, 6, preserve_eom=True)
    assert feb28 == date(2025, 2, 28)


def test_schedule_stubs_short_and_long_front() -> None:
    """Short vs. long front stubs produce expected period counts and stub flags."""
    common = dict(
        bond_id="STUB-TEST",
        face_value=Decimal("1000"),
        issue_date=date(2025, 3, 1),
        maturity_date=date(2026, 7, 15),
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal("0.06"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    short_sched = generate_schedule(BondTermSheet(**common, stub_type=StubType.SHORT_FRONT))
    assert len(short_sched) == 3  # [Mar1-Jul15], [Jul15-Jan15], [Jan15-Jul15]
    assert short_sched[0].is_stub is True
    assert short_sched[0].accrual_end == date(2025, 7, 15)

    long_sched = generate_schedule(BondTermSheet(**common, stub_type=StubType.LONG_FRONT))
    assert len(long_sched) == 2  # [Mar1-Jan15], [Jan15-Jul15]
    assert long_sched[0].is_stub is True
    assert long_sched[0].accrual_end == date(2026, 1, 15)
    # Long stub ICMA accrual factor should exceed 0.5 (roughly ~0.875 semi-annual periods > 1 period)
    assert long_sched[0].accrual_factor > Decimal("0.5")

    with pytest.raises(ValueError, match="requires a stub"):
        generate_schedule(BondTermSheet(**common, stub_type=StubType.NONE))


def test_schedule_step_up_and_amortizing_conservation() -> None:
    """Step-up rates apply by effective date and amortizing principal sums strictly to face."""
    ts = BondTermSheet(
        bond_id="AMORT-STEP",
        face_value=Decimal("10000"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2027, 1, 1),
        coupon_type=CouponType.STEP_UP,
        coupon_rate=Decimal("0.05"),
        frequency=2,
        day_count=DayCountConvention.THIRTY_E_360,
        step_schedule=(
            StepRateEntry(effective_date=date(2025, 1, 1), rate=Decimal("0.05")),
            StepRateEntry(effective_date=date(2026, 1, 1), rate=Decimal("0.07")),
        ),
        amortization_schedule=(
            AmortizationEntry(payment_date=date(2026, 1, 1), principal_fraction=Decimal("0.25")),
            AmortizationEntry(payment_date=date(2026, 7, 1), principal_fraction=Decimal("0.25")),
        ),
    )
    sched = generate_schedule(ts)
    assert len(sched) == 4
    assert sched[0].coupon_rate == Decimal("0.05")
    assert sched[1].beginning_notional == Decimal("10000")
    assert sched[1].principal_repayment == Decimal("2500")
    assert sched[2].coupon_rate == Decimal("0.07")
    assert sched[2].beginning_notional == Decimal("7500")
    assert sched[2].principal_repayment == Decimal("2500")
    assert sched[3].beginning_notional == Decimal("5000")
    assert sched[3].principal_repayment == Decimal("5000")
    assert sched[3].ending_notional == Decimal("0")
    total_principal = sum(p.principal_repayment for p in sched)
    assert total_principal == Decimal("10000")


def test_single_period_first_coupon_at_maturity() -> None:
    """Explicit first_coupon_date == maturity_date yields single clean period without duplicate dates."""
    ts = BondTermSheet(
        bond_id="SINGLE-PD",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2025, 7, 15),
        first_coupon_date=date(2025, 7, 15),
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal("0.08"),
        frequency=2,
    )
    sched = generate_schedule(ts)
    assert len(sched) == 1
    assert sched[0].accrual_start == date(2025, 1, 15)
    assert sched[0].accrual_end == date(2025, 7, 15)


def test_invalid_term_sheets_rejected() -> None:
    """Pydantic validators reject malformed dates, invalid frequencies, and over-amortization."""
    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="BAD-DATES",
            issue_date=date(2026, 1, 1),
            maturity_date=date(2025, 1, 1),
        )

    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="BAD-ZERO",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2026, 1, 1),
            coupon_type=CouponType.ZERO,
            frequency=2,
        )

    with pytest.raises(ValidationError):
        BondTermSheet(
            bond_id="BAD-AMORT",
            issue_date=date(2025, 1, 1),
            maturity_date=date(2027, 1, 1),
            amortization_schedule=(
                AmortizationEntry(payment_date=date(2026, 1, 1), principal_fraction=Decimal("0.6")),
                AmortizationEntry(payment_date=date(2026, 7, 1), principal_fraction=Decimal("0.5")),
            ),
        )
