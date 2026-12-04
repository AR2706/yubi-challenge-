"""Strict Pydantic v2 schemas for bond term sheets, market data, and demand curves."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DayCountConvention(str, Enum):
    """Supported market day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment rules."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class StubType(str, Enum):
    """Coupon schedule stub placement conventions."""

    NONE = "NONE"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class CouponType(str, Enum):
    """Supported coupon structure types."""

    FIXED = "FIXED"
    ZERO = "ZERO"
    STEP_UP = "STEP_UP"
    FLOATING = "FLOATING"


class StepRateEntry(BaseModel):
    """Effective-dated annualized coupon rate for step-up schedules."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_date: date
    rate: Decimal

    @field_validator("rate")
    @classmethod
    def validate_rate(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value < Decimal("-0.05") or value > Decimal("2.0"):
            raise ValueError("Step coupon rate must be finite and within [-0.05, 2.0].")
        return value


class AmortizationEntry(BaseModel):
    """Principal amortization repayment as a fraction of original face value."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payment_date: date
    principal_fraction: Decimal

    @field_validator("principal_fraction")
    @classmethod
    def validate_fraction(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= Decimal("0") or value > Decimal("1"):
            raise ValueError("Amortization principal_fraction must be in (0, 1].")
        return value


class BondTermSheet(BaseModel):
    """Immutable, strictly validated fixed-income bond term sheet."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond_id: str = Field(..., min_length=1, max_length=128)
    face_value: Decimal = Decimal("1000")
    issue_date: date
    dated_date: date | None = None
    maturity_date: date
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    coupon_type: CouponType = CouponType.FIXED
    coupon_rate: Decimal = Decimal("0")
    frequency: Literal[0, 1, 2, 4, 12] = 2
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.SHORT_FRONT
    end_of_month: bool = True
    redemption_price: Decimal = Decimal("100")
    step_schedule: tuple[StepRateEntry, ...] = ()
    floating_spread: Decimal = Decimal("0")
    reference_rate: Decimal = Decimal("0")
    amortization_schedule: tuple[AmortizationEntry, ...] = ()
    holidays: frozenset[date] = frozenset()

    @field_validator("day_count", mode="before")
    @classmethod
    def normalize_day_count(cls, value: object) -> object:
        if isinstance(value, str):
            aliases = {
                "30/360 BOND BASIS": DayCountConvention.THIRTY_E_360.value,
                "30/360_BOND_BASIS": DayCountConvention.THIRTY_E_360.value,
                "30/360": DayCountConvention.THIRTY_360_US.value,
                "ACT/ACT": DayCountConvention.ACT_ACT_ISDA.value,
            }
            upper = value.strip().upper()
            if upper in aliases:
                return aliases[upper]
        return value

    @field_validator("face_value", "redemption_price")
    @classmethod
    def validate_positive_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= Decimal("0"):
            raise ValueError("Value must be finite and strictly positive.")
        return value

    @field_validator("coupon_rate", "floating_spread", "reference_rate")
    @classmethod
    def validate_rate_bounds(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value < Decimal("-0.25") or value > Decimal("2.0"):
            raise ValueError("Rate/spread must be finite and within [-0.25, 2.0].")
        return value

    @property
    def effective_dated_date(self) -> date:
        """Accrual start date, defaulting to issue_date when dated_date is omitted."""
        return self.dated_date if self.dated_date is not None else self.issue_date

    @model_validator(mode="after")
    def validate_term_sheet_invariants(self) -> BondTermSheet:
        start = self.effective_dated_date
        if start < self.issue_date:
            raise ValueError("dated_date cannot precede issue_date.")
        if self.maturity_date <= start:
            raise ValueError("maturity_date must be strictly after effective dated_date.")

        if self.coupon_type == CouponType.ZERO:
            if self.frequency != 0:
                raise ValueError("Zero-coupon bonds must have frequency=0.")
            if self.coupon_rate != Decimal("0"):
                raise ValueError("Zero-coupon bonds must have coupon_rate=0.")
            if self.step_schedule:
                raise ValueError("Zero-coupon bonds cannot carry a step_schedule.")
        elif self.frequency == 0:
            raise ValueError("Coupon-bearing bonds must have frequency in {1, 2, 4, 12}.")

        if self.coupon_type == CouponType.STEP_UP and not self.step_schedule:
            raise ValueError("STEP_UP bonds require a non-empty step_schedule.")

        if self.step_schedule:
            dates = [entry.effective_date for entry in self.step_schedule]
            if dates != sorted(dates) or len(set(dates)) != len(dates):
                raise ValueError("step_schedule effective_date values must be strictly increasing.")

        if self.first_coupon_date is not None:
            if not (start < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (dated_date, maturity_date].")

        if self.penultimate_coupon_date is not None:
            lower = self.first_coupon_date if self.first_coupon_date is not None else start
            if not (lower <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError(
                    "penultimate_coupon_date must lie in [first_coupon_date/dated_date, maturity_date)."
                )

        if self.amortization_schedule:
            amort_dates = [entry.payment_date for entry in self.amortization_schedule]
            if amort_dates != sorted(amort_dates) or len(set(amort_dates)) != len(amort_dates):
                raise ValueError("amortization_schedule dates must be strictly increasing.")
            if amort_dates[0] <= start or amort_dates[-1] > self.maturity_date:
                raise ValueError("amortization_schedule dates must lie in (dated_date, maturity_date].")
            total_amort = sum((e.principal_fraction for e in self.amortization_schedule), Decimal("0"))
            if total_amort > Decimal("1"):
                raise ValueError("Total amortization principal_fraction cannot exceed 1.0.")

        return self


class ZeroCurvePoint(BaseModel):
    """Single point on a continuously/periodically compounded zero-rate curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenor_years: Decimal
    zero_rate: Decimal

    @field_validator("tenor_years")
    @classmethod
    def validate_tenor(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= Decimal("0"):
            raise ValueError("tenor_years must be finite and > 0.")
        return value

    @field_validator("zero_rate")
    @classmethod
    def validate_zero_rate(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= Decimal("-0.99") or value > Decimal("5.0"):
            raise ValueError("zero_rate must be finite and within (-0.99, 5.0].")
        return value


class MarketQuote(BaseModel):
    """Market data input for valuation or YTM inversion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    settlement_date: date
    yield_to_maturity: Decimal | None = None
    clean_price: Decimal | None = None
    dirty_price: Decimal | None = None
    zero_curve: tuple[ZeroCurvePoint, ...] = ()
    benchmark_spread: Decimal = Decimal("0")
    compounding_frequency: Literal[0, 1, 2, 4, 12] | None = None

    @field_validator("yield_to_maturity")
    @classmethod
    def validate_ytm(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and (
            not value.is_finite() or value <= Decimal("-0.99") or value > Decimal("5.0")
        ):
            raise ValueError("yield_to_maturity must be finite and within (-0.99, 5.0].")
        return value

    @field_validator("clean_price", "dirty_price")
    @classmethod
    def validate_price(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and (not value.is_finite() or value <= Decimal("0")):
            raise ValueError("Price quote must be finite and strictly positive.")
        return value

    @field_validator("benchmark_spread")
    @classmethod
    def validate_spread(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value < Decimal("-1.0") or value > Decimal("5.0"):
            raise ValueError("benchmark_spread must be finite and within [-1.0, 5.0].")
        return value

    @model_validator(mode="after")
    def validate_quote_modes(self) -> MarketQuote:
        provided = sum(
            x is not None
            for x in (self.yield_to_maturity, self.clean_price, self.dirty_price)
        ) + (1 if self.zero_curve else 0)
        if provided == 0:
            raise ValueError(
                "MarketQuote must provide one of yield_to_maturity, clean_price, dirty_price, or zero_curve."
            )
        if provided > 1:
            raise ValueError(
                "MarketQuote must specify exactly one valuation driver (yield, clean_price, dirty_price, or zero_curve)."
            )
        if self.zero_curve:
            tenors = [pt.tenor_years for pt in self.zero_curve]
            if tenors != sorted(tenors) or len(set(tenors)) != len(tenors):
                raise ValueError("zero_curve tenors must be strictly increasing.")
        return self


class ElasticityModelType(str, Enum):
    """Microeconomic demand function specifications."""

    ISOELASTIC = "ISOELASTIC"
    LOGISTIC_SPREAD = "LOGISTIC_SPREAD"


class InvestorTranche(BaseModel):
    """Single investor segment contributing to aggregate auction/book demand."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tranche_id: str = Field(..., min_length=1, max_length=64)
    base_demand: float = Field(..., ge=0.0)
    elasticity: float = Field(..., gt=0.0, le=100.0)
    max_capacity: float | None = Field(default=None, gt=0.0)
    spread_slope: float = Field(default=50.0, gt=0.0, le=5000.0)
    mid_spread: float = Field(default=0.0, ge=-1.0, le=5.0)


class DemandElasticitySpec(BaseModel):
    """Parameters linking bond price/spread changes to order demand and market clearing."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    model_type: ElasticityModelType = ElasticityModelType.ISOELASTIC
    reference_price: float = Field(..., gt=0.0)
    reference_demand: float = Field(..., gt=0.0)
    price_elasticity: float = Field(default=2.5, gt=0.0, le=100.0)
    max_demand_capacity: float | None = Field(default=None, gt=0.0)
    spread_slope: float = Field(default=60.0, gt=0.0, le=5000.0)
    reference_spread: float = Field(default=0.01, ge=-1.0, le=5.0)
    tranches: tuple[InvestorTranche, ...] = ()
    target_supply: float | None = Field(default=None, gt=0.0)
    order_shock: float = Field(default=0.0)

    @model_validator(mode="after")
    def validate_capacity(self) -> DemandElasticitySpec:
        if self.max_demand_capacity is not None and self.reference_demand > self.max_demand_capacity:
            raise ValueError("reference_demand cannot exceed max_demand_capacity.")
        return self


class PriceRequest(BaseModel):
    """Single-bond pricing API payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond: BondTermSheet
    market: MarketQuote


class BatchValuationRequest(BaseModel):
    """High-throughput batch portfolio valuation API payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[PriceRequest] = Field(..., min_length=1, max_length=50_000)
    yield_shocks_bps: list[float] = Field(default_factory=lambda: [-100.0, -25.0, 0.0, 25.0, 100.0])
    mode: Literal["vectorized", "audit"] = "vectorized"

    @field_validator("yield_shocks_bps")
    @classmethod
    def validate_shocks(cls, value: list[float]) -> list[float]:
        if len(value) > 101:
            raise ValueError("At most 101 yield shock scenarios permitted per request.")
        for shock in value:
            if abs(shock) > 5000.0:
                raise ValueError("Yield shock scenarios must lie within [-5000, +5000] bps.")
        return value


class ElasticityRequest(BaseModel):
    """Price elasticity & auction market-clearing API payload."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bond: BondTermSheet
    settlement_date: date
    elasticity_spec: DemandElasticitySpec
    benchmark_yield: Decimal = Decimal("0.04")
