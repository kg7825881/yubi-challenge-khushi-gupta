"""Nelson-Siegel-Svensson (NSS) zero curve.

CCIL publishes the Indian G-sec zero-coupon yield curve with the NSS family, so
the risk-free leg uses the same functional form. Rates are continuously
compounded decimals; time in ACT/365F years.

Fitting is *separable*: for a fixed (tau1, tau2) the zero rate is linear in the
four betas, so we solve OLS for every (tau1, tau2) on a grid and keep the best.
This is deterministic, has no local-minimum/initial-guess sensitivity, and can
fit hundreds of days in one batched matrix product because the pseudo-inverse
of each design matrix is shared across days.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TAU_GRID = np.geomspace(0.25, 12.0, 24)


def _loadings(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    t = np.maximum(np.asarray(t, dtype=float), 1e-8)
    x1, x2 = t / tau1, t / tau2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return np.stack([np.ones_like(t), f1, f2, f3], axis=-1)


@dataclass(frozen=True)
class NSSCurve:
    b0: float
    b1: float
    b2: float
    b3: float
    tau1: float
    tau2: float

    @property
    def params(self) -> np.ndarray:
        return np.array([self.b0, self.b1, self.b2, self.b3, self.tau1, self.tau2])

    def zero(self, t) -> np.ndarray:
        return _loadings(t, self.tau1, self.tau2) @ np.array([self.b0, self.b1, self.b2, self.b3])

    def discount(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)


def fit_nss_many(tenors: np.ndarray, zeros: np.ndarray) -> list[NSSCurve]:
    """Fit one NSS curve per row of ``zeros`` (days x tenors). NaNs are not allowed."""
    tenors = np.asarray(tenors, dtype=float)
    Y = np.atleast_2d(np.asarray(zeros, dtype=float))
    if np.isnan(Y).any():
        raise ValueError("zero-rate matrix contains NaN")
    if len(tenors) < 6:
        raise ValueError("need at least 6 tenor points for a 6-parameter NSS fit")
    best_sse = np.full(Y.shape[0], np.inf)
    best = np.zeros((Y.shape[0], 6))
    for i, t1 in enumerate(TAU_GRID):
        for t2 in TAU_GRID[i + 1:]:
            if t2 < 1.5 * t1:  # keep the two humps distinguishable (identifiability)
                continue
            X = _loadings(tenors, t1, t2)
            pinv = np.linalg.pinv(X)
            B = Y @ pinv.T                      # days x 4
            sse = ((Y - B @ X.T) ** 2).sum(axis=1)
            better = sse < best_sse
            best_sse[better] = sse[better]
            best[better, :4] = B[better]
            best[better, 4] = t1
            best[better, 5] = t2
    return [NSSCurve(*row) for row in best]


def fit_nss(tenors, zeros) -> NSSCurve:
    return fit_nss_many(tenors, np.asarray(zeros, dtype=float)[None, :])[0]
