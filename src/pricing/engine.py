"""Exact Decimal audit pricing engine, safeguarded RTSAFE YTM solver, and analytical Greeks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from src.conventions.day_count import icma_multi_period_fraction, year_fraction
from src.conventions.schedule import CashFlowPeriod, generate_schedule
from src.models.term_sheet import (
    BondTermSheet,
    CouponType,
    DayCountConvention,
    MarketQuote,
    ZeroCurvePoint,
)

_FIN_PREC = 34
_TEN_THOUSAND = Decimal("10000")
_HUNDRED = Decimal("100")


@dataclass(frozen=True, slots=True)
class ValuationResult:
    """Audit-grade bond valuation, implied yield, and risk sensitivity metrics."""

    bond_id: str
    settlement_date: date
    remaining_principal: Decimal
    dirty_value: Decimal
    clean_value: Decimal
    accrued_interest_value: Decimal
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    cash_flow_count: int


def _effective_compounding(term_sheet: BondTermSheet, market: MarketQuote) -> int:
    """Resolve compounding frequency (0 = continuous, else 1/2/4/12)."""
    if market.compounding_frequency is not None:
        return market.compounding_frequency
    if term_sheet.coupon_type == CouponType.ZERO:
        return 2
    return term_sheet.frequency


def _remaining_principal_at(
    schedule: list[CashFlowPeriod], settlement_date: date, original_face: Decimal
) -> Decimal:
    """Return outstanding principal as of settlement_date."""
    for period in schedule:
        if period.payment_date > settlement_date:
            return period.beginning_notional
    return Decimal("0")


def compute_accrued_interest(
    term_sheet: BondTermSheet,
    schedule: list[CashFlowPeriod],
    settlement_date: date,
) -> Decimal:
    """Compute exact accrued interest in currency units as of settlement_date."""
    if term_sheet.coupon_type == CouponType.ZERO:
        return Decimal("0")
    start = term_sheet.effective_dated_date
    if settlement_date <= start or settlement_date >= term_sheet.maturity_date:
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN

        for period in schedule:
            if period.accrual_start <= settlement_date < period.accrual_end:
                if term_sheet.day_count == DayCountConvention.ACT_ACT_ICMA:
                    if period.is_stub:
                        frac = icma_multi_period_fraction(
                            start=period.accrual_start,
                            end=settlement_date,
                            frequency=term_sheet.frequency,
                            anchor_end=True,
                            preserve_eom=term_sheet.end_of_month,
                        )
                    else:
                        frac = year_fraction(
                            period.accrual_start,
                            settlement_date,
                            DayCountConvention.ACT_ACT_ICMA,
                            ref_start=period.accrual_start,
                            ref_end=period.accrual_end,
                            frequency=term_sheet.frequency,
                        )
                else:
                    frac = year_fraction(
                        period.accrual_start,
                        settlement_date,
                        term_sheet.day_count,
                    )
                return period.beginning_notional * period.coupon_rate * frac

    return Decimal("0")


def compute_discount_times(
    term_sheet: BondTermSheet,
    schedule: list[CashFlowPeriod],
    settlement_date: date,
) -> list[tuple[Decimal, Decimal]]:
    """Return list of (time_in_years, total_cash_flow) for all cash flows strictly after settlement."""
    if settlement_date >= term_sheet.maturity_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) must be strictly before maturity_date ({term_sheet.maturity_date})."
        )
    if settlement_date < term_sheet.issue_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) cannot precede issue_date ({term_sheet.issue_date})."
        )

    out: list[tuple[Decimal, Decimal]] = []
    freq = term_sheet.frequency if term_sheet.frequency > 0 else 2
    is_icma = term_sheet.day_count == DayCountConvention.ACT_ACT_ICMA
    icma_accum: Decimal | None = None

    for period in schedule:
        # Inclusion keys on actual payment_date: a flow rolled past settlement belongs to the buyer.
        if period.payment_date > settlement_date:
            if is_icma:
                if icma_accum is None:
                    icma_accum = icma_multi_period_fraction(
                        start=settlement_date,
                        end=period.accrual_end,
                        frequency=freq,
                        anchor_end=True,
                        preserve_eom=term_sheet.end_of_month,
                    )
                else:
                    icma_accum += period.accrual_factor
                t_yrs = icma_accum
            else:
                # Street convention measures discount time to the unadjusted coupon date;
                # business-day rolls shift cash settlement, not the yield clock.
                t_yrs = year_fraction(
                    settlement_date,
                    period.accrual_end,
                    term_sheet.day_count,
                )
            if t_yrs <= Decimal("0"):
                t_yrs = Decimal("1e-9")
            out.append((t_yrs, period.total_cash_flow))

    if not out:
        raise ValueError("No future cash flows remain after settlement_date.")
    return out


def pv_and_derivatives_decimal(
    cash_flows: list[tuple[Decimal, Decimal]],
    ytm: Decimal,
    compounding_freq: int,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Compute (PV, dPV/dy, d2PV/dy2, Macaulay_numerator) in 34-digit Decimal precision."""
    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN

        pv = Decimal("0")
        dpv = Decimal("0")
        d2pv = Decimal("0")
        mac_num = Decimal("0")

        if compounding_freq == 0:
            for t, cf in cash_flows:
                df = (-ytm * t).exp()
                pv_i = cf * df
                pv += pv_i
                mac_num += t * pv_i
                dpv -= t * pv_i
                d2pv += t * t * pv_i
            return pv, dpv, d2pv, mac_num

        m = Decimal(compounding_freq)
        base = Decimal("1") + (ytm / m)
        if base <= Decimal("0"):
            raise ValueError(f"Yield {ytm} violates periodic compounding domain (1 + y/m <= 0).")
        ln_base = base.ln()
        inv_base = Decimal("1") / base
        inv_base_sq = inv_base * inv_base
        inv_m = Decimal("1") / m

        for t, cf in cash_flows:
            df = (-m * t * ln_base).exp()
            pv_i = cf * df
            pv += pv_i
            mac_num += t * pv_i
            dpv -= t * inv_base * pv_i
            d2pv += t * (t + inv_m) * inv_base_sq * pv_i

        return pv, dpv, d2pv, mac_num


def _interpolate_zero_rate(curve: tuple[ZeroCurvePoint, ...], tenor: Decimal) -> Decimal:
    """Piecewise-linear zero-rate interpolation with flat wing extrapolation."""
    if tenor <= curve[0].tenor_years:
        return curve[0].zero_rate
    if tenor >= curve[-1].tenor_years:
        return curve[-1].zero_rate
    for idx in range(len(curve) - 1):
        p0, p1 = curve[idx], curve[idx + 1]
        if p0.tenor_years <= tenor <= p1.tenor_years:
            w = (tenor - p0.tenor_years) / (p1.tenor_years - p0.tenor_years)
            return p0.zero_rate + w * (p1.zero_rate - p0.zero_rate)
    return curve[-1].zero_rate


def _pv_from_zero_curve(
    cash_flows: list[tuple[Decimal, Decimal]],
    curve: tuple[ZeroCurvePoint, ...],
    spread: Decimal,
    compounding_freq: int,
) -> Decimal:
    """Discount each cash flow using curve zero-rate + benchmark spread."""
    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN

        total_pv = Decimal("0")
        for t, cf in cash_flows:
            r = _interpolate_zero_rate(curve, t) + spread
            if compounding_freq == 0:
                df = (-r * t).exp()
            else:
                m = Decimal(compounding_freq)
                base = Decimal("1") + (r / m)
                if base <= Decimal("0"):
                    raise ValueError(f"Curve rate+spread {r} leaves compounding domain.")
                df = (-m * t * base.ln()).exp()
            total_pv += cf * df
        return total_pv


def solve_ytm_decimal(
    cash_flows: list[tuple[Decimal, Decimal]],
    target_dirty_value: Decimal,
    compounding_freq: int,
    initial_guess: Decimal = Decimal("0.05"),
    tol: Decimal = Decimal("1e-13"),
    max_iter: int = 100,
) -> Decimal:
    """Safeguarded RTSAFE (Newton-Raphson + bisection fallback) YTM solver in Decimal."""
    if target_dirty_value <= Decimal("0"):
        raise ValueError("Target dirty value must be strictly positive for YTM solving.")

    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN

        min_yield = Decimal("-5.0") if compounding_freq == 0 else (Decimal(-compounding_freq) + Decimal("1e-4"))
        max_yield = Decimal("10.0")

        def _f_and_df(y: Decimal) -> tuple[Decimal, Decimal]:
            pv, dpv, _, _ = pv_and_derivatives_decimal(cash_flows, y, compounding_freq)
            return pv - target_dirty_value, dpv

        lo = max(min_yield, initial_guess - Decimal("0.05"))
        hi = min(max_yield, initial_guess + Decimal("0.05"))
        f_lo, _ = _f_and_df(lo)
        f_hi, _ = _f_and_df(hi)

        # Dynamically expand bracket until f(lo) and f(hi) have opposite signs
        step = Decimal("0.10")
        for _ in range(40):
            if f_lo == Decimal("0"):
                return lo
            if f_hi == Decimal("0"):
                return hi
            if f_lo * f_hi < Decimal("0"):
                break
            if f_lo < Decimal("0"):
                # Need higher PV -> lower yield
                lo = max(min_yield, (lo - step) if lo > Decimal("-0.5") else (lo + min_yield) / Decimal("2"))
                f_lo, _ = _f_and_df(lo)
            if f_hi > Decimal("0"):
                # Need lower PV -> higher yield
                hi = min(max_yield, hi + step)
                f_hi, _ = _f_and_df(hi)
            step *= Decimal("2")
        else:
            raise ValueError("Unable to bracket YTM root within valid yield domain.")

        # Ensure lo corresponds to f_lo > 0 and hi to f_hi < 0
        if f_lo < Decimal("0"):
            lo, hi = hi, lo
            f_lo, f_hi = f_hi, f_lo

        y = Decimal("0.5") * (lo + hi)
        dx_old = abs(hi - lo)
        dx = dx_old
        f_val, df_val = _f_and_df(y)
        if f_val > Decimal("0"):
            lo = y
        else:
            hi = y

        for _ in range(max_iter):
            if abs(f_val) <= tol * max(Decimal("1"), target_dirty_value):
                return y

            # Safeguarded Newton step test: must remain strictly inside (lo, hi) and shrink faster than bisection
            use_bisect = df_val == Decimal("0")
            if not use_bisect:
                dx_cand = f_val / df_val
                y_cand = y - dx_cand
                if y_cand <= lo or y_cand >= hi or abs(Decimal("2") * f_val) > abs(dx_old * df_val):
                    use_bisect = True

            if use_bisect:
                dx_old = dx
                y_next = Decimal("0.5") * (lo + hi)
                dx = abs(hi - lo) * Decimal("0.5")
            else:
                dx_old = dx
                dx = dx_cand
                y_next = y_cand

            if abs(dx) <= tol:
                return y_next
            y = y_next

            f_val, df_val = _f_and_df(y)
            if f_val > Decimal("0"):
                lo = y
            else:
                hi = y

        return y


def price_bond_audit(term_sheet: BondTermSheet, market: MarketQuote) -> ValuationResult:
    """Perform exact Decimal valuation, YTM inversion, and analytical risk Greeks."""
    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN

        schedule = generate_schedule(term_sheet)
        settlement = market.settlement_date
        cash_flows = compute_discount_times(term_sheet, schedule, settlement)
        remaining_principal = _remaining_principal_at(schedule, settlement, term_sheet.face_value)
        accrued_val = compute_accrued_interest(term_sheet, schedule, settlement)
        comp_freq = _effective_compounding(term_sheet, market)

        if market.yield_to_maturity is not None:
            ytm = market.yield_to_maturity + market.benchmark_spread
            dirty_val, dpv, d2pv, mac_num = pv_and_derivatives_decimal(
                cash_flows, ytm, comp_freq
            )
        elif market.zero_curve:
            dirty_val = _pv_from_zero_curve(
                cash_flows, market.zero_curve, market.benchmark_spread, comp_freq
            )
            ytm = solve_ytm_decimal(
                cash_flows,
                dirty_val,
                comp_freq,
                initial_guess=market.zero_curve[0].zero_rate + market.benchmark_spread,
            )
            _, dpv, d2pv, mac_num = pv_and_derivatives_decimal(cash_flows, ytm, comp_freq)
        elif market.dirty_price is not None:
            dirty_val = remaining_principal * (market.dirty_price / _HUNDRED)
            guess = term_sheet.coupon_rate if term_sheet.coupon_rate > Decimal("0") else Decimal("0.05")
            ytm = solve_ytm_decimal(cash_flows, dirty_val, comp_freq, initial_guess=guess)
            _, dpv, d2pv, mac_num = pv_and_derivatives_decimal(cash_flows, ytm, comp_freq)
        elif market.clean_price is not None:
            clean_val = remaining_principal * (market.clean_price / _HUNDRED)
            dirty_val = clean_val + accrued_val
            guess = term_sheet.coupon_rate if term_sheet.coupon_rate > Decimal("0") else Decimal("0.05")
            ytm = solve_ytm_decimal(cash_flows, dirty_val, comp_freq, initial_guess=guess)
            _, dpv, d2pv, mac_num = pv_and_derivatives_decimal(cash_flows, ytm, comp_freq)
        else:
            raise ValueError("Unsupported MarketQuote valuation configuration.")

        clean_val = dirty_val - accrued_val
        scale = _HUNDRED / remaining_principal

        dirty_price = dirty_val * scale
        clean_price = clean_val * scale
        accrued_price = accrued_val * scale

        mac_dur = mac_num / dirty_val
        mod_dur = -dpv / dirty_val
        convexity = d2pv / dirty_val
        dv01 = mod_dur * dirty_price / _TEN_THOUSAND

        return ValuationResult(
            bond_id=term_sheet.bond_id,
            settlement_date=settlement,
            remaining_principal=remaining_principal,
            dirty_value=dirty_val,
            clean_value=clean_val,
            accrued_interest_value=accrued_val,
            dirty_price=dirty_price,
            clean_price=clean_price,
            accrued_interest=accrued_price,
            ytm=ytm,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            convexity=convexity,
            dv01=dv01,
            cash_flow_count=len(cash_flows),
        )
