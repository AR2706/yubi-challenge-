"""High-precision day-count fraction calculators and business-day calendars."""

from __future__ import annotations

from collections.abc import Collection
from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from src.models.term_sheet import BusinessDayConvention, DayCountConvention

_FIN_PREC = 34
_DAYS_IN_MONTH = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian calendar year is a leap year."""
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def _days_in_month(year: int, month: int) -> int:
    """Fast branch-minimal month length lookup avoiding calendar.IntEnum overhead."""
    if month == 2 and is_leap_year(year):
        return 29
    return _DAYS_IN_MONTH[month]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the final calendar day of its month."""
    return d.day == _days_in_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Shift a date by `months` (positive or negative) with optional EOM preservation."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    last_day = _days_in_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = last_day
    else:
        target_day = min(d.day, last_day)
    return date(target_year, target_month, target_day)


def is_business_day(d: date, holidays: Collection[date] = ()) -> bool:
    """Return True when `d` is Monday-Friday and not in `holidays`."""
    return d.weekday() < 5 and d not in holidays


def adjust_business_day(
    d: date,
    convention: BusinessDayConvention,
    holidays: Collection[date] = (),
) -> date:
    """Roll `d` onto a valid business day per ISDA business-day conventions."""
    if convention == BusinessDayConvention.UNADJUSTED or is_business_day(d, holidays):
        return d

    def _step(start: date, delta: int) -> date:
        cur = start
        for _ in range(366):
            cur = cur + timedelta(days=delta)
            if is_business_day(cur, holidays):
                return cur
        raise ValueError("Unable to locate a business day within 366 days; check holiday calendar.")

    if convention == BusinessDayConvention.FOLLOWING:
        return _step(d, 1)

    if convention == BusinessDayConvention.PRECEDING:
        return _step(d, -1)

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        rolled = _step(d, 1)
        if rolled.month != d.month:
            return _step(d, -1)
        return rolled

    if convention == BusinessDayConvention.MODIFIED_PRECEDING:
        rolled = _step(d, -1)
        if rolled.month != d.month:
            return _step(d, 1)
        return rolled

    raise ValueError(f"Unsupported business-day convention: {convention}")


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> Decimal:
    """Compute exact year fraction between `start` and `end` under `convention`."""
    if end == start:
        return Decimal("0")
    if end < start:
        return -year_fraction(
            end,
            start,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
        )

    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN

        if convention == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)

        if convention == DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)

        if convention == DayCountConvention.THIRTY_360_US:
            d1, m1, y1 = start.day, start.month, start.year
            d2, m2, y2 = end.day, end.month, end.year
            if m1 == 2 and is_end_of_month(start):
                if m2 == 2 and is_end_of_month(end):
                    d2 = 30
                d1 = 30
            elif d1 == 31:
                d1 = 30
            if d2 == 31 and d1 == 30:
                d2 = 30
            numerator = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            return Decimal(numerator) / Decimal(360)

        if convention == DayCountConvention.THIRTY_E_360:
            d1 = 30 if start.day == 31 else start.day
            d2 = 30 if end.day == 31 else end.day
            numerator = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
            return Decimal(numerator) / Decimal(360)

        if convention == DayCountConvention.ACT_ACT_ISDA:
            if start.year == end.year:
                denom = 366 if is_leap_year(start.year) else 365
                return Decimal((end - start).days) / Decimal(denom)
            total = Decimal("0")
            for yr in range(start.year, end.year + 1):
                seg_start = start if yr == start.year else date(yr, 1, 1)
                seg_end = end if yr == end.year else date(yr + 1, 1, 1)
                denom = 366 if is_leap_year(yr) else 365
                total += Decimal((seg_end - seg_start).days) / Decimal(denom)
            return total

        if convention == DayCountConvention.ACT_ACT_ICMA:
            freq = frequency if frequency and frequency > 0 else 2
            if ref_start is not None and ref_end is not None:
                if ref_end <= ref_start:
                    raise ValueError("ref_end must be strictly after ref_start for ACT/ACT ICMA.")
                return Decimal((end - start).days) / (
                    Decimal(freq) * Decimal((ref_end - ref_start).days)
                )
            # Standalone fallback when no coupon period anchor is given: quasi-period from start
            step_months = 12 // freq
            quasi_end = add_months(start, step_months, preserve_eom=True)
            if end <= quasi_end:
                return Decimal((end - start).days) / (
                    Decimal(freq) * Decimal((quasi_end - start).days)
                )
            return icma_multi_period_fraction(
                start=start,
                end=end,
                frequency=freq,
                anchor_end=False,
                preserve_eom=True,
            )

    raise ValueError(f"Unsupported day-count convention: {convention}")


def icma_multi_period_fraction(
    start: date,
    end: date,
    frequency: int,
    anchor_end: bool = True,
    preserve_eom: bool = True,
) -> Decimal:
    """Compute ACT/ACT ICMA year fraction across irregular/long stubs using quasi-coupon periods."""
    if end <= start:
        return Decimal("0")
    step_months = 12 // frequency
    with localcontext() as ctx:
        ctx.prec = _FIN_PREC
        ctx.rounding = ROUND_HALF_EVEN
        total = Decimal("0")
        if anchor_end:
            cur_end = end
            k = 1
            while cur_end > start:
                q_start = add_months(end, -k * step_months, preserve_eom=preserve_eom)
                seg_start = max(start, q_start)
                total += Decimal((cur_end - seg_start).days) / (
                    Decimal(frequency) * Decimal((cur_end - q_start).days)
                )
                cur_end = q_start
                k += 1
        else:
            cur_start = start
            k = 1
            while cur_start < end:
                q_end = add_months(start, k * step_months, preserve_eom=preserve_eom)
                seg_end = min(end, q_end)
                total += Decimal((seg_end - cur_start).days) / (
                    Decimal(frequency) * Decimal((q_end - cur_start).days)
                )
                cur_start = q_end
                k += 1
        return total
