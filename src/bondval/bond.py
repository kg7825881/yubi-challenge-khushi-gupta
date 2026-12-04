"""Fixed-rate bond term sheet, cash flows, accrued interest and yield math.

Street-convention yield: dirty = sum_k CF_k / (1 + y/f)^(w + k), where w is the
fraction of the current (notional) coupon period remaining. Zero-coupon bonds
use annual compounding on ACT/365F time.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property

import numpy as np
from scipy.optimize import brentq

from .conventions import DayCount, add_months, coupon_schedule, previous_coupon, year_fraction

RATING_SCALE: tuple[str, ...] = (
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "B",
)
RATING_NUM = {r: i for i, r in enumerate(RATING_SCALE)}


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issuer: str
    sector: str
    rating: str
    coupon: float              # annual rate, decimal (0.0825 = 8.25%)
    freq: int                  # coupons/year; 0 = zero coupon
    issue: date
    maturity: date
    day_count: DayCount = DayCount.ACT_ACT_ISDA
    face: float = 100.0
    issue_size_cr: float = 500.0   # INR crore
    defaulted: bool = False

    def __post_init__(self) -> None:
        if self.maturity <= self.issue:
            raise ValueError(f"{self.bond_id}: maturity must be after issue")
        if self.rating not in RATING_NUM:
            raise ValueError(f"{self.bond_id}: unknown rating {self.rating}")
        if self.freq not in (0, 1, 2, 4, 12):
            raise ValueError(f"{self.bond_id}: unsupported frequency {self.freq}")
        if self.coupon < 0 or (self.freq == 0 and self.coupon != 0):
            raise ValueError(f"{self.bond_id}: invalid coupon/frequency combination")

    @cached_property
    def schedule(self) -> list[date]:
        return coupon_schedule(self.issue, self.maturity, self.freq)

    @property
    def rating_num(self) -> int:
        return RATING_NUM[self.rating]

    # ---- coupon-period helpers -------------------------------------------------
    def _coupon_amount(self, prev: date, nxt: date) -> float:
        if self.freq == 0:
            return 0.0
        if prev == self.issue and nxt == self.schedule[0]:
            regular_start = add_months(nxt, -12 // self.freq)
            if regular_start != self.issue:  # irregular (stub) first period
                return self.face * self.coupon * year_fraction(prev, nxt, self.day_count)
        return self.face * self.coupon / self.freq

    def cashflows(self, settle: date) -> tuple[list[date], np.ndarray]:
        """Future cash flows strictly after ``settle`` (coupon + redemption)."""
        if settle >= self.maturity:
            return [], np.zeros(0)
        dates: list[date] = []
        amts: list[float] = []
        prev = self.issue
        for d in self.schedule:
            if d > settle:
                dates.append(d)
                amts.append(self._coupon_amount(prev, d))
            prev = d
        amts[-1] += self.face
        return dates, np.asarray(amts, dtype=float)

    def accrued(self, settle: date) -> float:
        if self.freq == 0 or settle <= self.issue or settle >= self.maturity:
            return 0.0
        prev = previous_coupon(self.issue, self.schedule, settle)
        nxt = next(d for d in self.schedule if d > settle)
        full = year_fraction(prev, nxt, self.day_count)
        part = year_fraction(prev, settle, self.day_count)
        return self._coupon_amount(prev, nxt) * part / full

    def _period_exponents(self, settle: date, dates: list[date]) -> np.ndarray:
        if self.freq == 0:
            return np.array([year_fraction(settle, d, DayCount.ACT_365F) for d in dates])
        nxt = dates[0]
        notional_prev = add_months(nxt, -12 // self.freq)
        w = year_fraction(settle, nxt, self.day_count) / year_fraction(notional_prev, nxt, self.day_count)
        return w + np.arange(len(dates), dtype=float)

    # ---- yield <-> price ---------------------------------------------------------
    def dirty_from_yield(self, y: float, settle: date) -> float:
        dates, cf = self.cashflows(settle)
        if not dates:
            return 0.0
        f = self.freq if self.freq else 1
        e = self._period_exponents(settle, dates)
        nz = cf != 0.0          # zero flows (0% coupons) must not create 0 * inf = NaN at extreme yields
        with np.errstate(over="ignore", divide="ignore"):
            return float(np.sum(cf[nz] / (1.0 + y / f) ** e[nz]))

    def clean_from_yield(self, y: float, settle: date) -> float:
        return self.dirty_from_yield(y, settle) - self.accrued(settle)

    def yield_from_clean(self, clean: float, settle: date) -> float:
        """Invert clean price to yield. Unique because price is strictly decreasing in y."""
        if clean <= 0:
            raise ValueError("clean price must be positive")
        target = clean + self.accrued(settle)
        f = self.freq if self.freq else 1
        lo, hi = -0.95 * f, 5.0
        g = lambda y: self.dirty_from_yield(y, settle) - target  # noqa: E731
        if g(lo) < 0 or g(hi) > 0:
            raise ValueError("price outside solvable yield range")
        return float(brentq(g, lo, hi, xtol=1e-14, rtol=1e-15, maxiter=200))

    def modified_duration(self, y: float, settle: date) -> float:
        dates, cf = self.cashflows(settle)
        f = self.freq if self.freq else 1
        e = self._period_exponents(settle, dates)
        disc = (1.0 + y / f) ** e
        p = np.sum(cf / disc)
        dp = np.sum(-cf * e / f / (disc * (1.0 + y / f)))
        return float(-dp / p)

    def time_to_maturity(self, settle: date) -> float:
        return year_fraction(settle, self.maturity, DayCount.ACT_365F)
