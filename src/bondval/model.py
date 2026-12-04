"""Spread model: monotone gradient-boosted quantile regressors on the residual
target (spread - market offset), with locally-adaptive Mondrian CQR on top.

* Monotone constraints encode credit economics the model may never violate:
  a worse rating, a wider issuer signal or a wider bond signal can only widen
  the predicted spread (holding everything else fixed).
* A cross-fitted difficulty model sigma(x) ~ E|y - median(x)| normalizes the
  conformal scores (Lei et al. 2018, "locally weighted" conformal), so the
  interval width scales with how hard a bond is to price (low ratings, stale
  issuers), not just with the quantile models' guess.
* Mondrian groups = liquidity class x rating band, with hierarchical fallback.

Why the point model uses squared error (on a winsorized target) and not the
median/quantile loss: scikit-learn re-fits leaf values *after* growing each tree
for the quantile and absolute-error losses, which silently voids monotonic
constraints (verified empirically: 85-100% of probe rows violate). Only
squared_error honours them, so it is the only loss allowed where we promise
monotonicity. The 5%/95% bound models carry no monotonic promise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .conformal import MondrianCQR, cqr_scores
from .features import FEATURES, MONOTONE, mask_history

Q_LO, Q_HI = 0.05, 0.95
ALPHAS = (0.20, 0.10, 0.05)     # -> 80/90/95% intervals
SIGMA_FLOOR = 3.0               # bp
_SIGMA_MONO = {"rating_num": 1, "iss_std": 1, "bond_std": 1, "iss_days": 1}


def rating_band(rating_num) -> np.ndarray:
    r = np.asarray(rating_num)
    return np.where(r <= 2, "IG_HIGH", np.where(r <= 6, "IG_MID", "IG_LOW_HY"))


def group_keys(df: pd.DataFrame) -> np.ndarray:
    return np.char.add(np.char.add(df.liq_class.to_numpy().astype(str), "|"), rating_band(df.rating_num))


def _gbm(loss: str, quantile: float | None, seed: int, mono: dict = MONOTONE,
         max_iter: int = 150) -> HistGradientBoostingRegressor:
    kw = dict(loss=loss, max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
              l2_regularization=1.0, early_stopping=False, random_state=seed,
              monotonic_cst=[mono.get(f, 0) for f in FEATURES],
              categorical_features=[FEATURES.index("sector_code")])
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


@dataclass
class SpreadModel:
    seed: int = 0
    median: HistGradientBoostingRegressor | None = None
    lo: HistGradientBoostingRegressor | None = None
    hi: HistGradientBoostingRegressor | None = None
    sigma: HistGradientBoostingRegressor | None = None
    cqr: MondrianCQR = field(default_factory=MondrianCQR)

    def fit(self, train: pd.DataFrame, calib: pd.DataFrame, p0: float | None = None,
            train_cap: int = 12, calib_cap: int = 4) -> "SpreadModel":
        """Fit quantile GBMs + sigma on train (+ masked cold-start copies); calibrate CQR on calib (+ copies)."""
        if p0 is not None:
            train = self.augment(train, p0, train_cap)
            calib = self.augment(calib, p0, calib_cap)
        X, y = train[FEATURES].to_numpy(), train.target.to_numpy()
        lo_w, hi_w = np.percentile(y, [1, 99])
        self.winsor = (float(lo_w), float(hi_w))
        self.median = _gbm("squared_error", None, self.seed).fit(X, np.clip(y, lo_w, hi_w))
        self.lo = _gbm("quantile", Q_LO, self.seed, mono={}).fit(X, y)
        self.hi = _gbm("quantile", Q_HI, self.seed, mono={}).fit(X, y)
        # cross-fitted absolute residuals -> honest difficulty target
        fold = np.random.default_rng(self.seed + 1).random(len(y)) < 0.5
        oof = np.empty(len(y))
        for k in (True, False):
            m = _gbm("squared_error", None, self.seed, max_iter=80).fit(X[fold == k], np.clip(y[fold == k], lo_w, hi_w))
            oof[fold != k] = np.abs(y[fold != k] - m.predict(X[fold != k]))
        self.sigma = _gbm("squared_error", None, self.seed, mono=_SIGMA_MONO, max_iter=80).fit(X, oof)
        self.cqr = MondrianCQR().fit_scores(self.scores(calib), group_keys(calib))
        return self

    def augment(self, df: pd.DataFrame, p0: float, cap: int) -> pd.DataFrame:
        """Append counterfactual cold-start copies, at most ``cap`` per bond ('bond' mask)
        and per issuer ('issuer' mask).

        The cap matters: trades cluster on a few liquid names, so uncapped copies
        would be dominated by a handful of issuers and *understate* issuer-to-issuer
        dispersion - exactly the uncertainty a cold bond carries. Capping makes the
        copies representative of the population of issuers rather than of trades.
        """
        rng = np.random.default_rng(self.seed)
        shuffled = df.iloc[rng.permutation(len(df))]
        parts = [df]
        for level, key in (("bond", "bond_id"), ("issuer", "issuer")):
            parts.append(mask_history(shuffled.groupby(key, sort=False).head(cap), level, p0))
        return pd.concat(parts, ignore_index=True)

    def raw(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Uncalibrated (lo, hi, median, sigma) in absolute spread bp; quantile crossing repaired."""
        X, off = df[FEATURES].to_numpy(), df.offset.to_numpy()
        a = self.lo.predict(X) + off
        b = self.hi.predict(X) + off
        m = self.median.predict(X) + off
        s = np.maximum(self.sigma.predict(X), SIGMA_FLOOR)
        return np.minimum(a, b), np.maximum(a, b), m, s

    def scores(self, df: pd.DataFrame) -> np.ndarray:
        lo, hi, _, s = self.raw(df)
        return cqr_scores(df.spread_bp.to_numpy(), lo, hi) / s

    def predict(self, df: pd.DataFrame, alphas=ALPHAS, margins: dict | None = None) -> pd.DataFrame:
        """Point + calibrated intervals: [lo - Q*sigma, hi + Q*sigma], Q from the row's Mondrian group.

        ``margins`` optionally maps alpha -> per-row Q array (used by the online ACI replay).
        """
        lo, hi, med, sig = self.raw(df)
        out = pd.DataFrame({"spread_bp": med, "sigma_bp": sig}, index=df.index)
        groups = group_keys(df)
        for a in sorted(alphas, reverse=True):
            q = margins[a] if margins is not None else np.array([self.cqr.margin(g, a) for g in groups])
            lvl = int(round((1 - a) * 100))
            # point estimate always inside its interval (only ever widens -> validity preserved)
            out[f"lo{lvl}"] = np.minimum(lo - q * sig, med)
            out[f"hi{lvl}"] = np.maximum(hi + q * sig, med)
        levels = sorted(int(round((1 - a) * 100)) for a in alphas)
        for small, big in zip(levels, levels[1:]):   # nesting, robust to float ties
            out[f"lo{big}"] = np.minimum(out[f"lo{big}"], out[f"lo{small}"])
            out[f"hi{big}"] = np.maximum(out[f"hi{big}"], out[f"hi{small}"])
        return out
