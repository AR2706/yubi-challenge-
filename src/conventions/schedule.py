"""Deterministic cash-flow schedule generator supporting stubs, EOM, step-up, and amortization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from src.conventions.day_count import (
    add_months,
    adjust_business_day,
    icma_multi_period_fraction,
    is_end_of_month,
    year_fraction,
)
from src.models.term_sheet import (
    BondTermSheet,
    CouponType,
    DayCountConvention,
    StubType,
)

_FIN_PREC = 34


@dataclass(frozen=True, slots=True)
class CashFlowPeriod:
    """Immutable audit record for a single bond coupon / principal cash-flow event."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_rate: Decimal
    accrual_factor: Decimal
    beginning_notional: Decimal
    coupon_amount: Decimal
    principal_repayment: Decimal
    redemption_premium: Decimal
    total_cash_flow: Decimal
    ending_notional: Decimal
    is_stub: bool = False


def _build_regular_backward(
    start: date,
    end: date,
    step_months: int,
    preserve_eom: bool,
    long_stub: bool,
    require_exact: bool,
) -> list[date]:
    """Generate unadjusted schedule dates stepping backward from `end` to `start`."""
    if start == end:
        return [start]
    dates = [end]
    k = 1
    while True:
        prev_d = add_months(end, -k * step_months, preserve_eom=preserve_eom)
        if prev_d <= start:
            break
        dates.append(prev_d)
        k += 1
    dates.reverse()

    aligned = add_months(end, -k * step_months, preserve_eom=preserve_eom) == start
    if require_exact and not aligned:
        raise ValueError(
            f"Schedule from {start} to {end} with {step_months}-month step requires a stub."
        )

    if aligned:
        return [start, *dates]

    if long_stub and len(dates) >= 2:
        # Merge [start, dates[0]] and [dates[0], dates[1]] into [start, dates[1]]
        return [start, *dates[1:]]
    return [start, *dates]


def _build_regular_forward(
    start: date,
    end: date,
    step_months: int,
    preserve_eom: bool,
    long_stub: bool,
) -> list[date]:
    """Generate unadjusted schedule dates stepping forward from `start` to `end`."""
    dates = [start]
    k = 1
    while True:
        next_d = add_months(start, k * step_months, preserve_eom=preserve_eom)
        if next_d >= end:
            break
        dates.append(next_d)
        k += 1

    aligned = add_months(start, k * step_months, preserve_eom=preserve_eom) == end
    if aligned:
        return [*dates, end]

    if long_stub and len(dates) >= 2:
        return [*dates[:-1], end]
    return [*dates, end]


def _generate_unadjusted_dates(term_sheet: BondTermSheet) -> tuple[list[date], bool, bool]:
    """Return unadjusted coupon accrual boundary dates plus (front_stub_flag, back_stub_flag)."""
    start = term_sheet.effective_dated_date
    end = term_sheet.maturity_date
    step_months = 12 // term_sheet.frequency
    preserve_eom = term_sheet.end_of_month and (
        is_end_of_month(end)
        if term_sheet.stub_type not in (StubType.SHORT_BACK, StubType.LONG_BACK)
        else is_end_of_month(start)
    )

    # Explicit first and/or penultimate coupon anchors override generic stub placement
    if term_sheet.first_coupon_date is not None or term_sheet.penultimate_coupon_date is not None:
        inner_start = term_sheet.first_coupon_date or start
        inner_end = term_sheet.penultimate_coupon_date or end
        interior = _build_regular_backward(
            start=inner_start,
            end=inner_end,
            step_months=step_months,
            preserve_eom=term_sheet.end_of_month and is_end_of_month(inner_end),
            long_stub=False,
            require_exact=False,
        )
        dates = list(interior)
        front_stub = False
        back_stub = False
        if term_sheet.first_coupon_date is not None and term_sheet.first_coupon_date > start:
            dates = [start, *dates]
            expected_prev = add_months(
                dates[1], -step_months, preserve_eom=term_sheet.end_of_month and is_end_of_month(dates[1])
            )
            front_stub = expected_prev != start
        if term_sheet.penultimate_coupon_date is not None and term_sheet.penultimate_coupon_date < end:
            dates = [*dates, end]
            expected_next = add_months(
                dates[-2], step_months, preserve_eom=term_sheet.end_of_month and is_end_of_month(dates[-2])
            )
            back_stub = expected_next != end
        return dates, front_stub, back_stub

    stub = term_sheet.stub_type
    if stub in (StubType.NONE, StubType.SHORT_FRONT, StubType.LONG_FRONT):
        dates = _build_regular_backward(
            start=start,
            end=end,
            step_months=step_months,
            preserve_eom=preserve_eom,
            long_stub=(stub == StubType.LONG_FRONT),
            require_exact=(stub == StubType.NONE),
        )
        has_front_stub = len(dates) >= 2 and (
            add_months(dates[1], -step_months, preserve_eom=preserve_eom) != dates[0]
        )
        return dates, has_front_stub, False

    dates = _build_regular_forward(
        start=start,
        end=end,
        step_months=step_months,
        preserve_eom=preserve_eom,
        long_stub=(stub == StubType.LONG_BACK),
    )
    has_back_stub = len(dates) >= 2 and (
        add_months(dates[-2], step_months, preserve_eom=preserve_eom) != dates[-1]
    )
    return dates, False, has_back_stub


def _resolve_coupon_rate(term_sheet: BondTermSheet, accrual_start: date) -> Decimal:
    """Resolve effective annual coupon rate for an accrual period."""
    if term_sheet.coupon_type == CouponType.FIXED:
        return term_sheet.coupon_rate
    if term_sheet.coupon_type == CouponType.FLOATING:
        return term_sheet.reference_rate + term_sheet.floating_spread
    if term_sheet.coupon_type == CouponType.STEP_UP:
        active_rate = term_sheet.coupon_rate
        for entry in term_sheet.step_schedule:
            if entry.effective_date <= accrual_start:
                active_rate = entry.rate
            else:
                break
        return active_rate
    return Decimal("0")


def _period_accrual_factor(
    accrual_start: date,
    accrual_end: date,
    term_sheet: BondTermSheet,
    is_front_stub: bool,
    is_back_stub: bool,
) -> Decimal:
    """Compute period accrual fraction, applying ICMA quasi-coupon rules on stubs."""
    if term_sheet.day_count != DayCountConvention.ACT_ACT_ICMA:
        return year_fraction(accrual_start, accrual_end, term_sheet.day_count)

    freq = term_sheet.frequency
    if not is_front_stub and not is_back_stub:
        return year_fraction(
            accrual_start,
            accrual_end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=accrual_start,
            ref_end=accrual_end,
            frequency=freq,
        )

    return icma_multi_period_fraction(
        start=accrual_start,
        end=accrual_end,
        frequency=freq,
        anchor_end=is_front_stub,
        preserve_eom=term_sheet.end_of_month,
    )


def generate_schedule(term_sheet: BondTermSheet) -> list[CashFlowPeriod]:
    """Generate deterministic audit-grade cash-flow schedule for any valid BondTermSheet."""
    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN

        start = term_sheet.effective_dated_date
        face = term_sheet.face_value
        redemption_factor = term_sheet.redemption_price / Decimal("100")

        if term_sheet.coupon_type == CouponType.ZERO:
            pay_date = adjust_business_day(
                term_sheet.maturity_date,
                term_sheet.business_day_convention,
                term_sheet.holidays,
            )
            redemption_amount = face * redemption_factor
            premium = redemption_amount - face
            return [
                CashFlowPeriod(
                    period_index=1,
                    accrual_start=start,
                    accrual_end=term_sheet.maturity_date,
                    payment_date=pay_date,
                    coupon_rate=Decimal("0"),
                    accrual_factor=year_fraction(
                        start, term_sheet.maturity_date, term_sheet.day_count
                    ),
                    beginning_notional=face,
                    coupon_amount=Decimal("0"),
                    principal_repayment=face,
                    redemption_premium=premium,
                    total_cash_flow=redemption_amount,
                    ending_notional=Decimal("0"),
                    is_stub=False,
                )
            ]

        dates, has_front_stub, has_back_stub = _generate_unadjusted_dates(term_sheet)
        n_periods = len(dates) - 1

        amort_entries = list(term_sheet.amortization_schedule)
        amort_idx = 0
        remaining_notional = face
        periods: list[CashFlowPeriod] = []

        for idx in range(n_periods):
            acc_start = dates[idx]
            acc_end = dates[idx + 1]
            is_first = idx == 0
            is_last = idx == n_periods - 1
            is_stub = (is_first and has_front_stub) or (is_last and has_back_stub)

            pay_date = adjust_business_day(
                acc_end,
                term_sheet.business_day_convention,
                term_sheet.holidays,
            )
            c_rate = _resolve_coupon_rate(term_sheet, acc_start)
            acc_factor = _period_accrual_factor(
                acc_start,
                acc_end,
                term_sheet,
                is_front_stub=(is_first and has_front_stub),
                is_back_stub=(is_last and has_back_stub),
            )

            beg_notional = remaining_notional
            coupon_amt = beg_notional * c_rate * acc_factor

            principal_repay = Decimal("0")
            while amort_idx < len(amort_entries) and amort_entries[amort_idx].payment_date <= acc_end:
                principal_repay += face * amort_entries[amort_idx].principal_fraction
                amort_idx += 1

            if is_last:
                # Repay all remaining principal on maturity regardless of rounding
                principal_repay = beg_notional
                end_notional = Decimal("0")
                redemption_prem = principal_repay * (redemption_factor - Decimal("1"))
            else:
                if principal_repay > beg_notional:
                    principal_repay = beg_notional
                end_notional = beg_notional - principal_repay
                redemption_prem = Decimal("0")

            remaining_notional = end_notional
            total_cf = coupon_amt + principal_repay + redemption_prem

            periods.append(
                CashFlowPeriod(
                    period_index=idx + 1,
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=pay_date,
                    coupon_rate=c_rate,
                    accrual_factor=acc_factor,
                    beginning_notional=beg_notional,
                    coupon_amount=coupon_amt,
                    principal_repayment=principal_repay,
                    redemption_premium=redemption_prem,
                    total_cash_flow=total_cf,
                    ending_notional=end_notional,
                    is_stub=is_stub,
                )
            )

        return periods
