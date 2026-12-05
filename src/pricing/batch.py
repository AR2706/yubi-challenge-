"""Contiguous CSR NumPy vectorized portfolio valuation, YTM solver, and stress-grid engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from src.conventions.schedule import generate_schedule
from src.models.term_sheet import (
    BondTermSheet,
    CouponType,
    DayCountConvention,
    MarketQuote,
    PriceRequest,
)
from src.pricing.engine import (
    _effective_compounding,
    _remaining_principal_at,
    compute_accrued_interest,
    compute_discount_times,
)


@dataclass(frozen=True, slots=True)
class CompiledPortfolioCSR:
    """Zero-padding Compressed Sparse Row representation of a heterogeneous bond portfolio."""

    bond_ids: tuple[str, ...]
    n_bonds: int
    cf_values: np.ndarray
    year_fracs: np.ndarray
    bond_offsets: np.ndarray
    cf_counts: np.ndarray
    comp_freqs: np.ndarray
    accrued_values: np.ndarray
    remaining_principals: np.ndarray
    input_yields: np.ndarray
    target_dirty_values: np.ndarray


@dataclass(frozen=True, slots=True)
class BatchValuationResult:
    """Vectorized portfolio valuation & stress-grid output."""

    bond_ids: tuple[str, ...]
    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interests: np.ndarray
    ytms: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray
    shock_scenarios_bps: np.ndarray
    shocked_clean_prices: np.ndarray
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class BatchBenchmarkReport:
    """Deterministic throughput and tail-latency telemetry for scale evaluation."""

    n_bonds: int
    total_cash_flows: int
    compile_ms: float
    price_p50_ms: float
    price_p95_ms: float
    price_p99_ms: float
    price_throughput_bonds_per_sec: float
    ytm_solve_ms: float
    ytm_throughput_bonds_per_sec: float
    shock_grid_scenarios: int
    shock_grid_ms: float
    shock_valuations_per_sec: float


def compile_portfolio_csr(requests: list[PriceRequest]) -> CompiledPortfolioCSR:
    """Compile heterogeneous TermSheet + MarketQuote items into contiguous CSR float64 arrays."""
    n_bonds = len(requests)
    if n_bonds == 0:
        raise ValueError("Portfolio must contain at least one bond.")

    bond_ids: list[str] = []
    cf_chunks: list[float] = []
    t_chunks: list[float] = []
    offsets = np.empty(n_bonds, dtype=np.int64)
    counts = np.empty(n_bonds, dtype=np.int64)
    comp_freqs = np.empty(n_bonds, dtype=np.float64)
    accrued_vals = np.empty(n_bonds, dtype=np.float64)
    rem_principals = np.empty(n_bonds, dtype=np.float64)
    input_yields = np.full(n_bonds, np.nan, dtype=np.float64)
    target_dirty_vals = np.full(n_bonds, np.nan, dtype=np.float64)

    cursor = 0
    for idx, req in enumerate(requests):
        ts = req.bond
        mkt = req.market
        schedule = generate_schedule(ts)
        cf_pairs = compute_discount_times(ts, schedule, mkt.settlement_date)
        rem_prin = float(_remaining_principal_at(schedule, mkt.settlement_date, ts.face_value))
        accrued = float(compute_accrued_interest(ts, schedule, mkt.settlement_date))
        comp_f = float(_effective_compounding(ts, mkt))

        offsets[idx] = cursor
        counts[idx] = len(cf_pairs)
        cursor += len(cf_pairs)
        for t_dec, cf_dec in cf_pairs:
            t_chunks.append(float(t_dec))
            cf_chunks.append(float(cf_dec))

        bond_ids.append(ts.bond_id)
        comp_freqs[idx] = comp_f
        accrued_vals[idx] = accrued
        rem_principals[idx] = rem_prin

        if mkt.yield_to_maturity is not None:
            input_yields[idx] = float(mkt.yield_to_maturity + mkt.benchmark_spread)
        elif mkt.dirty_price is not None:
            target_dirty_vals[idx] = rem_prin * float(mkt.dirty_price) / 100.0
        elif mkt.clean_price is not None:
            target_dirty_vals[idx] = rem_prin * float(mkt.clean_price) / 100.0 + accrued
        else:
            raise ValueError(
                f"Vectorized CSR batch does not support zero_curve on bond '{ts.bond_id}'; use audit mode."
            )

    return CompiledPortfolioCSR(
        bond_ids=tuple(bond_ids),
        n_bonds=n_bonds,
        cf_values=np.asarray(cf_chunks, dtype=np.float64),
        year_fracs=np.asarray(t_chunks, dtype=np.float64),
        bond_offsets=offsets,
        cf_counts=counts,
        comp_freqs=comp_freqs,
        accrued_values=accrued_vals,
        remaining_principals=rem_principals,
        input_yields=input_yields,
        target_dirty_values=target_dirty_vals,
    )


def _eval_pv_derivs_csr(
    csr: CompiledPortfolioCSR,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate vectorized PV, dPV/dy, d2PV/dy2, and Macaulay numerator across all bonds."""
    y_cf = np.repeat(yields, csr.cf_counts)
    m_cf = np.repeat(csr.comp_freqs, csr.cf_counts)
    t_cf = csr.year_fracs

    is_cont = m_cf == 0.0
    safe_m = np.where(is_cont, 1.0, m_cf)
    base = np.where(is_cont, 1.0, np.maximum(1e-12, 1.0 + y_cf / safe_m))

    df = np.where(
        is_cont,
        np.exp(-y_cf * t_cf),
        np.exp(-safe_m * t_cf * np.log(base)),
    )
    pv_cf = csr.cf_values * df
    mac_cf = t_cf * pv_cf
    dpv_cf = np.where(is_cont, -t_cf * pv_cf, -(t_cf / base) * pv_cf)
    d2pv_cf = np.where(
        is_cont,
        (t_cf * t_cf) * pv_cf,
        (t_cf * (t_cf + 1.0 / safe_m) / (base * base)) * pv_cf,
    )

    pv = np.add.reduceat(pv_cf, csr.bond_offsets)
    dpv = np.add.reduceat(dpv_cf, csr.bond_offsets)
    d2pv = np.add.reduceat(d2pv_cf, csr.bond_offsets)
    mac_num = np.add.reduceat(mac_cf, csr.bond_offsets)
    return pv, dpv, d2pv, mac_num


def solve_ytm_batch_csr(
    csr: CompiledPortfolioCSR,
    target_dirty_values: np.ndarray,
    tol: float = 1e-11,
    max_iter: int = 80,
) -> np.ndarray:
    """Branchless masked vectorized RTSAFE (Newton + bisection) YTM solver across all bonds."""
    n = csr.n_bonds
    min_y = np.where(csr.comp_freqs == 0.0, -5.0, -csr.comp_freqs + 1e-4)
    max_y = np.full(n, 10.0, dtype=np.float64)

    lo = np.maximum(min_y, np.full(n, -0.02, dtype=np.float64))
    hi = np.full(n, 0.15, dtype=np.float64)

    # Expand brackets geometrically where f(lo) and f(hi) do not yet straddle 0
    step = np.full(n, 0.10, dtype=np.float64)
    for _ in range(30):
        pv_lo, _, _, _ = _eval_pv_derivs_csr(csr, lo)
        pv_hi, _, _, _ = _eval_pv_derivs_csr(csr, hi)
        f_lo = pv_lo - target_dirty_values
        f_hi = pv_hi - target_dirty_values
        need_lo = f_lo < 0.0
        need_hi = f_hi > 0.0
        if not (need_lo.any() or need_hi.any()):
            break
        lo = np.where(need_lo, np.maximum(min_y, 0.5 * (lo + min_y) - step * 0.5), lo)
        hi = np.where(need_hi, np.minimum(max_y, hi + step), hi)
        step *= 2.0

    y = 0.5 * (lo + hi)
    dx_old = np.abs(hi - lo)
    dx = dx_old.copy()
    active = np.ones(n, dtype=bool)
    scale_tol = tol * np.maximum(1.0, target_dirty_values)

    for _ in range(max_iter):
        pv, dpv, _, _ = _eval_pv_derivs_csr(csr, y)
        f = pv - target_dirty_values
        converged = np.abs(f) <= scale_tol
        active &= ~converged
        if not active.any():
            break

        lo = np.where(active & (f > 0.0), y, lo)
        hi = np.where(active & (f < 0.0), y, hi)

        y_bisect = 0.5 * (lo + hi)
        y_newton = y - np.divide(f, dpv, out=np.zeros_like(f), where=dpv != 0.0)
        out_of_range = (dpv == 0.0) | (y_newton <= lo) | (y_newton >= hi)
        too_slow = np.abs(2.0 * f) > np.abs(dx_old * dpv)
        use_bisect = out_of_range | too_slow

        y_next = np.where(use_bisect, y_bisect, y_newton)
        step_size = np.abs(y_next - y)

        dx_old = np.where(active, dx, dx_old)
        dx = np.where(active, np.where(use_bisect, 0.5 * (hi - lo), step_size), dx)
        y = np.where(active, y_next, y)
        active &= step_size > tol

    return y


def run_shock_grid_csr(
    csr: CompiledPortfolioCSR,
    base_yields: np.ndarray,
    shocks_bps: np.ndarray,
) -> np.ndarray:
    """Compute (n_bonds, n_shocks) clean prices via L3-cache-resident 1D passes per scenario."""
    n_shocks = len(shocks_bps)
    if n_shocks == 0:
        return np.empty((csr.n_bonds, 0), dtype=np.float64)

    base_y_cf = np.repeat(base_yields, csr.cf_counts)
    m_cf = np.repeat(csr.comp_freqs, csr.cf_counts)
    t_cf = csr.year_fracs
    is_cont = m_cf == 0.0
    has_cont = bool(is_cont.any())
    all_cont = bool(is_cont.all())
    safe_m = np.where(is_cont, 1.0, m_cf)
    mt_cf = safe_m * t_cf
    scale = 100.0 / csr.remaining_principals

    out = np.empty((csr.n_bonds, n_shocks), dtype=np.float64)
    for j, s_bps in enumerate(shocks_bps):
        y_cf = base_y_cf + (float(s_bps) / 10_000.0)
        if not has_cont:
            log_df = -mt_cf * np.log(np.maximum(1e-12, 1.0 + y_cf / safe_m))
        elif all_cont:
            log_df = -y_cf * t_cf
        else:
            log_df = np.where(
                is_cont,
                -y_cf * t_cf,
                -mt_cf * np.log(np.maximum(1e-12, 1.0 + y_cf / safe_m)),
            )
        pv_cf = csr.cf_values * np.exp(log_df)
        dirty_vals = np.add.reduceat(pv_cf, csr.bond_offsets)
        out[:, j] = (dirty_vals - csr.accrued_values) * scale
    return out


def price_batch_csr(
    requests: list[PriceRequest],
    yield_shocks_bps: list[float] | None = None,
) -> BatchValuationResult:
    """Compile and evaluate a heterogeneous portfolio via vectorized CSR NumPy kernels."""
    t0 = time.perf_counter()
    csr = compile_portfolio_csr(requests)

    need_ytm = np.isnan(csr.input_yields)
    yields = csr.input_yields.copy()
    if need_ytm.any():
        # Solve across portfolio (or slice) cleanly using target_dirty_values where provided
        targets = np.where(need_ytm, csr.target_dirty_values, csr.remaining_principals)
        solved = solve_ytm_batch_csr(csr, targets)
        yields = np.where(need_ytm, solved, yields)

    dirty_vals, dpv, d2pv, mac_num = _eval_pv_derivs_csr(csr, yields)
    clean_vals = dirty_vals - csr.accrued_values

    scale = 100.0 / csr.remaining_principals
    dirty_prices = dirty_vals * scale
    clean_prices = clean_vals * scale
    accrued_prices = csr.accrued_values * scale

    mac_dur = mac_num / dirty_vals
    mod_dur = -dpv / dirty_vals
    convexities = d2pv / dirty_vals
    dv01s = mod_dur * dirty_prices / 10_000.0

    shocks = np.asarray(
        yield_shocks_bps if yield_shocks_bps is not None else [-100.0, -25.0, 0.0, 25.0, 100.0],
        dtype=np.float64,
    )
    shocked_clean = run_shock_grid_csr(csr, yields, shocks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return BatchValuationResult(
        bond_ids=csr.bond_ids,
        dirty_prices=dirty_prices,
        clean_prices=clean_prices,
        accrued_interests=accrued_prices,
        ytms=yields,
        macaulay_durations=mac_dur,
        modified_durations=mod_dur,
        convexities=convexities,
        dv01s=dv01s,
        shock_scenarios_bps=shocks,
        shocked_clean_prices=shocked_clean,
        elapsed_ms=elapsed_ms,
    )


def _generate_synthetic_portfolio(n_bonds: int, seed: int = 42) -> list[PriceRequest]:
    """Generate deterministic out-of-sample heterogeneous bond portfolio for benchmarking."""
    rng = np.random.default_rng(seed)
    base_issue = date(2023, 1, 15)
    settlement = date(2026, 3, 2)
    freqs = (1, 2, 4, 12)
    convs = (
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_ACT_ICMA,
    )

    requests: list[PriceRequest] = []
    for i in range(n_bonds):
        is_zero = (i % 10) == 0
        tenor_years = int(rng.integers(4, 25))
        maturity = base_issue + timedelta(days=365 * tenor_years + int(rng.integers(0, 60)))
        freq = 0 if is_zero else freqs[int(rng.integers(0, len(freqs)))]
        coupon = Decimal("0") if is_zero else Decimal(f"{rng.uniform(0.02, 0.11):.4f}")
        ytm = Decimal(f"{rng.uniform(0.015, 0.12):.4f}")
        dc = convs[int(rng.integers(0, len(convs)))]

        ts = BondTermSheet(
            bond_id=f"SYN-{i:05d}",
            face_value=Decimal("1000"),
            issue_date=base_issue,
            maturity_date=maturity,
            coupon_type=CouponType.ZERO if is_zero else CouponType.FIXED,
            coupon_rate=coupon,
            frequency=freq,
            day_count=dc,
        )
        mkt = MarketQuote(settlement_date=settlement, yield_to_maturity=ytm)
        requests.append(PriceRequest(bond=ts, market=mkt))
    return requests


def run_portfolio_benchmark(
    n_bonds: int = 10_000,
    seed: int = 42,
    repeats: int = 200,
) -> BatchBenchmarkReport:
    """Measure CSR compilation, pricing tail latencies, YTM solver, and stress-grid throughput."""
    requests = _generate_synthetic_portfolio(n_bonds=n_bonds, seed=seed)

    t_comp0 = time.perf_counter()
    csr = compile_portfolio_csr(requests)
    compile_ms = (time.perf_counter() - t_comp0) * 1000.0

    base_yields = csr.input_yields.copy()
    # Warm-up pass
    pv_ref, _, _, _ = _eval_pv_derivs_csr(csr, base_yields)

    price_latencies: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        _eval_pv_derivs_csr(csr, base_yields)
        price_latencies.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(price_latencies, dtype=np.float64)
    p50 = float(np.percentile(lat_arr, 50))
    p95 = float(np.percentile(lat_arr, 95))
    p99 = float(np.percentile(lat_arr, 99))

    t_ytm0 = time.perf_counter()
    _ = solve_ytm_batch_csr(csr, pv_ref)
    ytm_ms = (time.perf_counter() - t_ytm0) * 1000.0

    shocks = np.linspace(-200.0, 200.0, 11, dtype=np.float64)
    t_grid0 = time.perf_counter()
    _ = run_shock_grid_csr(csr, base_yields, shocks)
    grid_ms = (time.perf_counter() - t_grid0) * 1000.0

    return BatchBenchmarkReport(
        n_bonds=n_bonds,
        total_cash_flows=int(csr.cf_values.size),
        compile_ms=compile_ms,
        price_p50_ms=p50,
        price_p95_ms=p95,
        price_p99_ms=p99,
        price_throughput_bonds_per_sec=n_bonds / max(1e-9, p50 / 1000.0),
        ytm_solve_ms=ytm_ms,
        ytm_throughput_bonds_per_sec=n_bonds / max(1e-9, ytm_ms / 1000.0),
        shock_grid_scenarios=int(shocks.size),
        shock_grid_ms=grid_ms,
        shock_valuations_per_sec=(n_bonds * shocks.size) / max(1e-9, grid_ms / 1000.0),
    )
