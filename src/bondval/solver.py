"""Vectorized Z-spread <-> price over a batch of (bond, settle, curve) rows.

dirty(s) = sum_k CF_k * exp(-(z(t_k) + s) * t_k)

dirty(s) is strictly decreasing and convex in s for positive cash flows, so a
safeguarded Newton iteration (Newton step, fallback to bisection inside a
maintained bracket) converges for every row, in parallel, in ~5-8 iterations.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .bond import Bond
from .conventions import DayCount, year_fraction
from .curve import NSSCurve

S_LO, S_HI = -0.05, 2.0   # spread bracket, decimal (-500bp .. +20000bp)


@dataclass
class CashflowBatch:
    cf: np.ndarray       # N x K cash flows (0-padded)
    t: np.ndarray        # N x K times in years (padded with 0)
    accrued: np.ndarray  # N

    @classmethod
    def build(cls, bonds: list[Bond], settles: list[date]) -> "CashflowBatch":
        rows = []
        cache: dict[tuple[str, date], tuple] = {}
        for b, s in zip(bonds, settles):
            key = (b.bond_id, s)
            if key not in cache:
                ds, amts = b.cashflows(s)
                ts = np.array([year_fraction(s, d, DayCount.ACT_365F) for d in ds])
                cache[key] = (amts, ts, b.accrued(s))
            rows.append(cache[key])
        k = max((len(r[0]) for r in rows), default=1) or 1
        n = len(rows)
        cf = np.zeros((n, k))
        t = np.zeros((n, k))
        acc = np.zeros(n)
        for i, (a, ts, ac) in enumerate(rows):
            cf[i, : len(a)] = a
            t[i, : len(ts)] = ts
            acc[i] = ac
        return cls(cf, t, acc)

    def zero_rates(self, curves: list[NSSCurve]) -> np.ndarray:
        z = np.zeros_like(self.t)
        # group rows sharing the same curve object -> one vector evaluation each
        groups: dict[int, list[int]] = {}
        for i, c in enumerate(curves):
            groups.setdefault(id(c), []).append(i)
        for idx in groups.values():
            z[idx] = curves[idx[0]].zero(self.t[idx])
        return z


def dirty_from_spread(batch: CashflowBatch, z: np.ndarray, s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=float)[:, None]
    return (batch.cf * np.exp(-(z + s) * batch.t)).sum(axis=1)


def spread_from_dirty(batch: CashflowBatch, z: np.ndarray, dirty: np.ndarray,
                      tol: float = 1e-12, max_iter: int = 60) -> np.ndarray:
    """Solve for the Z-spread of every row. Rows with no solution in the bracket return NaN."""
    dirty = np.asarray(dirty, dtype=float)
    n = len(dirty)
    lo = np.full(n, S_LO)
    hi = np.full(n, S_HI)
    p_lo = dirty_from_spread(batch, z, lo)
    p_hi = dirty_from_spread(batch, z, hi)
    solvable = (p_lo >= dirty) & (p_hi <= dirty) & (dirty > 0)
    s = np.full(n, 0.01)
    for _ in range(max_iter):
        disc = batch.cf * np.exp(-(z + s[:, None]) * batch.t)
        f = disc.sum(axis=1) - dirty
        df = -(disc * batch.t).sum(axis=1)
        # maintain bracket: f decreasing in s
        hi = np.where(f < 0, s, hi)
        lo = np.where(f > 0, s, lo)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.where(df != 0, f / df, 0.0)
        s_new = s - step
        out = (s_new <= lo) | (s_new >= hi) | ~np.isfinite(s_new)
        s_new = np.where(out, 0.5 * (lo + hi), s_new)
        done = np.abs(s_new - s) < tol
        s = s_new
        if np.all(done | ~solvable):
            break
    return np.where(solvable, s, np.nan)
