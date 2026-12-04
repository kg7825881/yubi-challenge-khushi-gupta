"""Point-in-time feature construction (strictly no look-ahead).

The market is replayed day by day. Features for any (bond, day d) are computed
from state built using trades on days < d only; the state is then updated
with day d's trades. Training rows (each trade) and valuation queries share the
same code path, so what the model learned on is exactly what it sees live.

Decomposition of a bond's spread (bp):

    spread = L[rating](t) + SD[sector](t) + issuer_level(t) + bond_basis + eps
             '----- offset (market context) ----'  '-- Kalman filtered --'

* L: per-notch EWMA of traded spreads, made monotone across the rating scale
  with weighted isotonic regression (PAV) and extrapolated for empty notches.
* SD: sector deviation EWMA of (spread - L[rating]); propagates sector stress
  to bonds that have not traded yet.
* issuer_level: local-level Kalman filter on the residual, shared across all of
  an issuer's bonds; its variance grows with time since the last trade, which
  is how staleness becomes uncertainty.
* bond_basis: slow Kalman filter for the bond-specific basis vs. its issuer.
Observation noise R(size) = r0^2 + r1^2 / size_cr: small (retail) prints are
noisier than block trades. Hyperparameters are chosen by maximizing the
one-step-ahead Gaussian innovation log-likelihood on the training window.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .bond import RATING_NUM, RATING_SCALE, Bond
from .conventions import DayCount, year_fraction
from .data import MarketData

N_NOTCH = len(RATING_SCALE)
DAYS_CAP = 730.0
FEATURES = ["rating_num", "sector_code", "tenor", "coupon", "freq", "log_size", "age",
            "iss_mean", "iss_std", "iss_days", "bond_mean", "bond_std", "bond_days",
            "bond_activity", "iss_activity", "mkt_level", "sector_dev", "last_resid"]
MONOTONE = {"rating_num": 1, "iss_mean": 1, "bond_mean": 1, "last_resid": 1}
LIQ_CLASSES = ("HOT", "WARM", "COLD")


@dataclass(frozen=True)
class KFParams:
    q_iss: float = 4.0     # bp^2 / calendar day
    q_bond: float = 0.25
    r0: float = 10.0       # bp
    r1: float = 25.0       # bp * sqrt(crore)
    p0: float = 2500.0     # prior variance of an unseen issuer's residual (bp^2)
    huber_k: float = 4.0   # innovations clipped to +-k standard deviations

    def obs_var(self, size_cr: float) -> float:
        return self.r0 ** 2 + self.r1 ** 2 / max(size_cr, 1e-3)


# ---------------------------------------------------------------------------
# Pass A: market context (rating curve L and sector deviations SD), per day
# ---------------------------------------------------------------------------
class MarketContext:
    def __init__(self, sectors: list[str], alpha_level: float = 0.08, alpha_sector: float = 0.05):
        self.sectors = sectors
        self.sec_idx = {s: i for i, s in enumerate(sectors)}
        self.a_l, self.a_s = alpha_level, alpha_sector
        self.level = np.full(N_NOTCH, np.nan)
        self.count = np.zeros(N_NOTCH)
        self.sd = np.zeros(len(sectors))
        self._iso = IsotonicRegression(increasing=True)

    def curve(self) -> np.ndarray:
        """Monotone (non-decreasing in notch) rating curve, with empty notches filled."""
        obs = np.isfinite(self.level)
        if not obs.any():
            return np.full(N_NOTCH, 150.0)
        x = np.nonzero(obs)[0]
        y = np.log(np.maximum(self.level[obs], 1.0))
        if len(x) >= 2:
            slope, icpt = np.polyfit(x, y, 1, w=np.sqrt(self.count[obs]))
            slope = max(slope, 0.0)
        else:
            slope, icpt = 0.15, y[0] - 0.15 * x[0]
        full = np.where(obs, np.log(np.maximum(np.nan_to_num(self.level, nan=1.0), 1.0)),
                        icpt + slope * np.arange(N_NOTCH))
        w = np.where(obs, 1.0 + self.count, 0.5)
        return np.exp(self._iso.fit_transform(np.arange(N_NOTCH), full, sample_weight=w))

    def update(self, notches: np.ndarray, sectors: list[str], spreads: np.ndarray) -> None:
        if len(spreads) == 0:
            return
        for r in np.unique(notches):
            m = notches == r
            n = int(m.sum())
            mean = float(np.median(spreads[m]))
            if np.isnan(self.level[r]):
                self.level[r] = mean
            else:
                a = 1 - (1 - self.a_l) ** min(n, 10)
                self.level[r] = (1 - a) * self.level[r] + a * mean
            self.count[r] = min(self.count[r] + n, 1e6)
        L = self.curve()
        resid = spreads - L[notches]
        sidx = np.array([self.sec_idx[s] for s in sectors])
        for k in np.unique(sidx):
            m = sidx == k
            a = 1 - (1 - self.a_s) ** min(int(m.sum()), 10)
            self.sd[k] = (1 - a) * self.sd[k] + a * float(np.median(resid[m]))


# ---------------------------------------------------------------------------
# Pass B: hierarchical Kalman state per issuer / bond
# ---------------------------------------------------------------------------
@dataclass
class _KF:
    mean: float
    var: float
    last: int          # ordinal day of last update
    activity: float = 0.0

    def predict(self, day: int, q: float) -> tuple[float, float, float]:
        dt = max(day - self.last, 0)
        return self.mean, self.var + q * dt, float(dt)

    def update(self, day: int, q: float, y: float, r: float, huber_k: float = 4.0) -> None:
        m, p, dt = self.predict(day, q)
        s = p + r
        k = p / s
        # Huberized innovation: a fat-finger print moves the state at most k*sqrt(S)*gain
        e = float(np.clip(y - m, -huber_k * math.sqrt(s), huber_k * math.sqrt(s)))
        self.mean = m + k * e
        self.var = (1 - k) * p
        self.activity = self.activity * math.exp(-dt / 90.0) + 1.0
        self.last = day


def _static(b: Bond, d: date, rating: str, sector_code: int) -> list[float]:
    return [RATING_NUM[rating], sector_code, year_fraction(d, b.maturity, DayCount.ACT_365F), b.coupon * 100,
            b.freq, math.log(b.issue_size_cr), max(year_fraction(b.issue, d, DayCount.ACT_365F), 0.0)]


def liquidity_class(bond_days: np.ndarray, iss_days: np.ndarray) -> np.ndarray:
    return np.where(bond_days <= 30, "HOT", np.where((bond_days <= 180) | (iss_days <= 30), "WARM", "COLD"))


def mask_history(df: pd.DataFrame, level: str, p0: float) -> pd.DataFrame:
    """Counterfactual cold-start copy: pretend the bond (level='bond') or the bond
    *and* its issuer (level='issuer') had never traded before the row's date.

    Real cold bonds are, by definition, almost absent from trade-based training
    and calibration sets. Masking turns every trade into a labelled cold-start
    example, so the model learns to price from market context alone and the
    WARM/COLD conformal classes get enough calibration scores.
    """
    m = df.copy()
    m["bond_mean"], m["bond_std"], m["bond_days"], m["bond_activity"] = 0.0, math.sqrt(p0 / 4), DAYS_CAP, 0.0
    m["last_resid"] = 0.0
    if level == "issuer":
        m["iss_mean"], m["iss_std"], m["iss_days"], m["iss_activity"] = 0.0, math.sqrt(p0), DAYS_CAP, 0.0
    m["liq_class"] = liquidity_class(m.bond_days.to_numpy(), m.iss_days.to_numpy())
    m["masked"] = level
    return m


class FeatureEngine:
    """Replays the market once and emits training rows + any requested query rows."""

    def __init__(self, md: MarketData):
        self.md = md
        self.sectors = sorted({b.sector for b in md.bonds.values()})
        self.sec_code = {s: i for i, s in enumerate(self.sectors)}

    # -- pass A ---------------------------------------------------------------------
    def _context_path(self, days: list[date]) -> tuple[np.ndarray, np.ndarray]:
        tr = self.md.trades
        by_day = dict(tuple(tr.groupby("trade_date", sort=True)))
        ctx = MarketContext(self.sectors)
        Ls, SDs = [], []
        for d in days:
            Ls.append(ctx.curve())
            SDs.append(ctx.sd.copy())
            g = by_day.get(d)
            if g is not None:
                ctx.update(g.rating.map(RATING_NUM).to_numpy(), list(g.bond_id.map(lambda x: self.md.bonds[x].sector)),
                           g.spread_bp.to_numpy())
        return np.array(Ls), np.array(SDs)

    # -- KF hyperparameter selection ----------------------------------------------------
    def fit_kf(self, resid: np.ndarray, until: date | None = None, exhaustive: bool = False) -> KFParams:
        tr = self.md.trades
        mask = np.ones(len(tr), bool) if until is None else (tr.trade_date < until).to_numpy()
        iss = tr.bond_id.map(lambda x: self.md.bonds[x].issuer).to_numpy()[mask]
        bid = tr.bond_id.to_numpy()[mask]
        day = np.array([d.toordinal() for d in tr.trade_date])[mask]
        size = tr.size_cr.to_numpy()[mask]
        y = resid[mask]
        p0 = float(np.var(y)) if len(y) > 1 else 2500.0
        cache: dict[tuple, float] = {}

        def loglik(prm: KFParams) -> float:
            key = (prm.q_iss, prm.q_bond, prm.r0, prm.r1)
            if key in cache:
                return cache[key]
            q_i, q_b = prm.q_iss, prm.q_bond
            ik: dict[str, _KF] = {}
            bk: dict[str, _KF] = {}
            ll = 0.0
            for i in range(len(y)):
                a = ik.get(iss[i]) or _KF(0.0, p0, day[i])
                b = bk.get(bid[i]) or _KF(0.0, p0 / 4, day[i])
                ma, pa, _ = a.predict(day[i], q_i)
                mb, pb, _ = b.predict(day[i], q_b)
                r = prm.obs_var(size[i])
                s2 = pa + pb + r
                e = y[i] - ma - mb
                ll += -0.5 * (math.log(2 * math.pi * s2) + e * e / s2)
                a.update(day[i], q_i, y[i] - mb, r + pb)
                b.update(day[i], q_b, y[i] - a.mean, r)
                ik[iss[i]], bk[bid[i]] = a, b
            cache[key] = ll
            return ll

        # Coordinate ascent over a log-spaced grid (two sweeps, cached): ~15 likelihood
        # evaluations instead of 72 for the exhaustive grid; tests check it matches.
        grid = {"q_iss": (2.0, 8.0, 32.0, 128.0), "q_bond": (0.05, 0.5),
                "r0": (5.0, 10.0, 20.0), "r1": (10.0, 25.0, 50.0)}
        best = KFParams(q_iss=8.0, q_bond=0.5, r0=10.0, r1=25.0, p0=p0)   # start on the grid
        best_ll = loglik(best)
        if exhaustive:   # reference implementation, used by the tests
            for combo in itertools.product(*grid.values()):
                cand = replace(best, **dict(zip(grid, combo)))
                if (ll := loglik(cand)) > best_ll:
                    best, best_ll = cand, ll
            self.kf_loglik = best_ll
            return best
        for _ in range(2):
            for name, values in grid.items():
                for v in values:
                    cand = replace(best, **{name: v})
                    ll = loglik(cand)
                    if ll > best_ll:
                        best, best_ll = cand, ll
        self.kf_loglik = best_ll
        return best

    # -- full replay ------------------------------------------------------------------------
    def build(self, queries: dict[date, list[str]] | None = None, kf: KFParams | None = None,
              kf_fit_until: date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (train_rows, query_rows). Query rows for day d see only trades < d."""
        md = self.md
        tr = md.trades
        queries = queries or {}
        days = sorted(set(tr.trade_date) | set(queries))
        L, SD = self._context_path(days)
        dix = {d: i for i, d in enumerate(days)}
        t_notch = tr.rating.map(RATING_NUM).to_numpy()
        t_sec = tr.bond_id.map(lambda x: self.sec_code[md.bonds[x].sector]).to_numpy()
        t_di = tr.trade_date.map(dix).to_numpy()
        offset = L[t_di, t_notch] + SD[t_di, t_sec]
        resid = tr.spread_bp.to_numpy() - offset
        if kf is None:
            kf = self.fit_kf(resid, until=kf_fit_until)
        self.kf = kf
        p0 = kf.p0   # estimated on the KF fitting window only - never from future trades

        ik: dict[str, _KF] = {}
        bk: dict[str, _KF] = {}
        last_print: dict[str, float] = {}     # bond -> last raw traded spread (bp)
        by_day = {d: idx for d, idx in tr.groupby("trade_date", sort=True).indices.items()}

        def snapshot(b: Bond, d: date, di: int) -> list[float]:
            day = d.toordinal()
            rating = md.rating_on(b, d)
            a = ik.get(b.issuer)
            c = bk.get(b.bond_id)
            ma, pa, da = a.predict(day, kf.q_iss) if a else (0.0, p0, DAYS_CAP)
            mb, pb, db = c.predict(day, kf.q_bond) if c else (0.0, p0 / 4, DAYS_CAP)
            notch = RATING_NUM[rating]
            sc = self.sec_code[b.sector]
            row = _static(b, d, rating, sc)
            row += [ma, math.sqrt(pa), min(da, DAYS_CAP), mb, math.sqrt(pb), min(db, DAYS_CAP),
                    c.activity * math.exp(-db / 90) if c else 0.0,
                    a.activity * math.exp(-da / 90) if a else 0.0,
                    math.log(L[di].mean()), SD[di, sc]]
            lp = last_print.get(b.bond_id)
            row += [0.0 if lp is None else lp - (L[di, notch] + SD[di, sc])]
            row += [L[di, notch] + SD[di, sc]]
            return row

        train_rows, query_rows, q_meta = [], [], []
        size = tr.size_cr.to_numpy()
        bid = tr.bond_id.to_numpy()
        for di, d in enumerate(days):
            for b_id in queries.get(d, []):
                query_rows.append(snapshot(md.bonds[b_id], d, di))
                q_meta.append((d, b_id))
            idx = by_day.get(d)
            if idx is None:
                continue
            for i in idx:
                train_rows.append(snapshot(md.bonds[bid[i]], d, di))
            day = d.toordinal()
            for i in idx:  # update after all of today's features are taken
                b = md.bonds[bid[i]]
                a = ik.get(b.issuer) or _KF(0.0, p0, day)
                c = bk.get(b.bond_id) or _KF(0.0, p0 / 4, day)
                r = kf.obs_var(size[i])
                _, pb, _ = c.predict(day, kf.q_bond)
                a.update(day, kf.q_iss, resid[i] - c.mean, r + pb)
                c.update(day, kf.q_bond, resid[i] - a.mean, r)
                ik[b.issuer], bk[b.bond_id] = a, c
                last_print[b.bond_id] = float(tr.spread_bp.iat[i])

        cols = FEATURES + ["offset"]
        train = pd.DataFrame(train_rows, columns=cols)
        train.insert(0, "trade_date", tr.trade_date.to_numpy())
        train.insert(1, "bond_id", bid)
        train.insert(2, "issuer", [md.bonds[b].issuer for b in bid])
        train["spread_bp"] = tr.spread_bp.to_numpy()
        train["size_cr"] = size
        train["target"] = train.spread_bp - train.offset
        query = pd.DataFrame(query_rows, columns=cols)
        query.insert(0, "date", [m[0] for m in q_meta])
        query.insert(1, "bond_id", [m[1] for m in q_meta])
        query.insert(2, "issuer", [md.bonds[m[1]].issuer for m in q_meta])
        for df in (train, query):
            df["liq_class"] = liquidity_class(df.bond_days.to_numpy(), df.iss_days.to_numpy())
            df["masked"] = "none"
        self.p0 = p0
        return train, query
