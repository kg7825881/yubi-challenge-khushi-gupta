"""Day-count conventions and coupon schedule generation.

All functions are pure and deterministic. Dates are ``datetime.date``.
Conventions follow ISDA 2006 definitions; ACT/ACT (ISDA) splits a period at
year boundaries, which matches SEBI's 2016 circular for Indian corporate bonds
(366-day denominator for the portion falling in a leap year).
"""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT"
    THIRTY_360 = "30/360"


def _is_leap(y: int) -> bool:
    return calendar.isleap(y)


def year_fraction(d1: date, d2: date, conv: DayCount | str) -> float:
    """Year fraction between d1 and d2 under ``conv``. Antisymmetric: yf(a,b) = -yf(b,a)."""
    conv = DayCount(conv)
    if d2 < d1:
        return -year_fraction(d2, d1, conv)
    if conv is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if conv is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if conv is DayCount.THIRTY_360:
        # 30/360 US (Bond Basis), ISDA 2006 4.16(f)
        dd1, dd2 = d1.day, d2.day
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
        days = 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)
        return days / 360.0
    if conv is DayCount.ACT_ACT_ISDA:
        if d1.year == d2.year:
            return (d2 - d1).days / (366.0 if _is_leap(d1.year) else 365.0)
        start_next = date(d1.year + 1, 1, 1)
        end_year = date(d2.year, 1, 1)
        yf = (start_next - d1).days / (366.0 if _is_leap(d1.year) else 365.0)
        yf += d2.year - d1.year - 1
        yf += (d2 - end_year).days / (366.0 if _is_leap(d2.year) else 365.0)
        return yf
    raise ValueError(f"unsupported day count {conv}")  # pragma: no cover


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift by calendar months, clamping the day; with ``eom`` month-ends stay month-ends."""
    m = d.month - 1 + months
    y = d.year + m // 12
    m = m % 12 + 1
    last = calendar.monthrange(y, m)[1]
    if eom and d.day == calendar.monthrange(d.year, d.month)[1]:
        return date(y, m, last)
    return date(y, m, min(d.day, last))


def coupon_schedule(issue: date, maturity: date, freq: int) -> list[date]:
    """Coupon dates generated backward from maturity (short front stub), excluding ``issue``.

    ``freq`` = coupons per year (1, 2, 4, 12) or 0 for a zero-coupon bond.
    Returns dates strictly after ``issue``, ascending, last element == maturity.
    """
    if maturity <= issue:
        raise ValueError("maturity must be after issue")
    if freq == 0:
        return [maturity]
    if 12 % freq != 0:
        raise ValueError(f"unsupported frequency {freq}")
    step = 12 // freq
    eom = maturity.day == calendar.monthrange(maturity.year, maturity.month)[1]
    dates = [maturity]
    k = 1
    while True:
        d = add_months(maturity, -step * k, eom=eom)
        if d <= issue:
            break
        dates.append(d)
        k += 1
    return sorted(dates)


def previous_coupon(issue: date, schedule: list[date], settle: date) -> date:
    """Last coupon date on/before settle (or issue if none)."""
    prev = issue
    for d in schedule:
        if d <= settle:
            prev = d
        else:
            break
    return prev
