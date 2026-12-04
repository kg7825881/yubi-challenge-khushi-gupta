"""Conformalized Quantile Regression (CQR), Mondrian by liquidity class, plus
Adaptive Conformal Inference (ACI) for drift.

Guarantee (Romano, Patterson & Candes 2019): for calibration scores
E_i = max(lo(x_i) - y_i, y_i - hi(x_i)) and exchangeable test point,
    P(y in [lo(x) - Q, hi(x) + Q]) >= 1 - alpha,
with Q the ceil((n+1)(1-alpha))-th smallest E_i. Mondrian (per-class) CQR gives
this *within each liquidity class*, so cold bonds are not under-covered while
hot bonds over-cover. Upper bound on coverage: 1 - alpha + 1/(n+1).

Intervals for several alphas share the same base (lo, hi), and Q(alpha) is
monotone in alpha, so intervals are nested by construction.

ACI (Gibbs & Candes 2021) handles non-exchangeable drift (regime shifts):
    alpha_{t+1} = alpha_t + gamma * (alpha - err_t)
which guarantees long-run average miscoverage -> alpha for any data sequence.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

MIN_CLASS_N = 30


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-valid quantile. Returns +inf if n is too small for level 1-alpha."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if alpha <= 0:
        return math.inf
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return math.inf
    if k < 1:
        return -math.inf
    return float(s[k - 1])


def cqr_scores(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.maximum(lo - y, y - hi)


def _parents(key: str) -> list[str]:
    """'COLD|IG_LOW_HY' -> ['COLD|IG_LOW_HY', 'COLD', '_pooled']"""
    parts = key.split("|")
    return ["|".join(parts[:i]) for i in range(len(parts), 0, -1)] + ["_pooled"]


@dataclass
class MondrianCQR:
    """Split-conformal with per-group calibration and hierarchical fallback.

    Group keys are '|'-separated (e.g. 'COLD|IG_LOW_HY'); a group with fewer
    than MIN_CLASS_N calibration scores falls back to its parent ('COLD'),
    then to the pooled set. Scores may be raw or sigma-normalized CQR scores.
    """
    scores: dict[str, np.ndarray] = field(default_factory=dict)

    def fit(self, y, lo, hi, groups) -> "MondrianCQR":
        return self.fit_scores(cqr_scores(np.asarray(y), np.asarray(lo), np.asarray(hi)), groups)

    def fit_scores(self, scores, groups) -> "MondrianCQR":
        scores, groups = np.asarray(scores, float), np.asarray(groups).astype(str)
        acc: dict[str, list[np.ndarray]] = {}
        for g in np.unique(groups):
            for k in _parents(g):
                acc.setdefault(k, []).append(scores[groups == g])
        self.scores = {k: np.concatenate(v) for k, v in acc.items()}
        return self

    def resolve(self, g: str) -> str:
        for k in _parents(g):
            if len(self.scores.get(k, ())) >= MIN_CLASS_N:
                return k
        return "_pooled"

    def margin(self, g: str, alpha: float) -> float:
        return conformal_quantile(self.scores[self.resolve(g)], alpha)

    @property
    def pooled(self) -> np.ndarray:
        return self.scores["_pooled"]


@dataclass
class OnlineACI:
    """Rolling-window conformal + ACI level adaptation, one state per Mondrian group.

    Used in production replay: after each day's trades print, their scores enter
    the window of their group (and its parents) and that group's alpha_t is
    nudged toward the target miscoverage.
    """
    alpha: float
    gamma: float = 0.01
    window: int = 1500
    alpha_t: dict[str, float] = field(default_factory=dict)
    buf: dict[str, deque] = field(default_factory=dict)

    def seed(self, cqr: MondrianCQR) -> "OnlineACI":
        for k, s in cqr.scores.items():
            self.buf[k] = deque(s[-self.window:], maxlen=self.window)
        return self

    def _resolve(self, g: str) -> str:
        for k in _parents(g):
            if len(self.buf.get(k, ())) >= MIN_CLASS_N:
                return k
        return "_pooled"

    def margin(self, g: str) -> float:
        b = self.buf[self._resolve(g)]
        a = self.alpha_t.get(g, self.alpha)
        # alpha_t <= 1/(n+1) means "infinite interval"; cap at the window max
        # (largest score seen) so the output stays finite.
        if a <= 1.0 / (len(b) + 1):
            return float(max(b))
        return conformal_quantile(np.fromiter(b, float), min(a, 1.0))

    def observe(self, g: str, scores: np.ndarray, margin_used: float) -> None:
        scores = np.asarray(scores, float)
        if len(scores) == 0:
            return
        err = float(np.mean(scores > margin_used))
        a = self.alpha_t.get(g, self.alpha)
        self.alpha_t[g] = float(np.clip(a + self.gamma * (self.alpha - err), -0.5, 0.999))
        for k in _parents(g):
            self.buf.setdefault(k, deque(maxlen=self.window)).extend(scores.tolist())
