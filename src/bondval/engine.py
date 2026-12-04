"""Valuation engine: the public API.

    engine = ValuationEngine().fit(market_data, as_of=date(2024, 11, 29))
    table  = engine.value()            # every live bond, as of ``as_of``

Every output row carries a point estimate (spread, clean/dirty price, yield),
nested 80/90/95% intervals in both spread and price space, a liquidity class,
an additive explanation of the spread, three traded comparables and flags.

Spread -> price is strictly decreasing, so a spread interval maps exactly to
a price interval (upper spread -> lower price) with identical coverage.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .data import MarketData
from .features import FeatureEngine
from .model import ALPHAS, SpreadModel
from .solver import CashflowBatch, dirty_from_spread

LEVELS = sorted(int(round((1 - a) * 100)) for a in ALPHAS)   # [80, 90, 95]
DEFAULT_RECOVERY = (40.0, 20.0, 60.0)    # point, lo, hi clean price for defaulted paper (policy input)


@dataclass
class ValuationEngine:
    calib_frac: float = 0.2
    seed: int = 0
    model: SpreadModel = field(default_factory=SpreadModel)

    def fit(self, md: MarketData, as_of: date, bond_ids: list[str] | None = None) -> "ValuationEngine":
        """Train on trades strictly before ``as_of``; most recent ``calib_frac`` of days calibrate CQR."""
        self.md, self.as_of = md, as_of
        hist = md.trades[md.trades.trade_date < as_of]
        if len(hist) < 200:
            raise ValueError(f"need >=200 trades before {as_of}, have {len(hist)}")
        md_hist = MarketData(bonds=md.bonds, trades=hist, curve_dates=md.curve_dates, curves=md.curves,
                             rating_actions=md.rating_actions, defaults=md.defaults)
        days = sorted(set(hist.trade_date))
        cut = days[int((1 - self.calib_frac) * len(days))]
        self.universe = self._universe(bond_ids)
        fe = FeatureEngine(md_hist)
        train, query = fe.build(queries={as_of: [b for b, st in self.universe.items() if st == "OK"]},
                                kf_fit_until=cut)
        self.kf = fe.kf
        self.model = SpreadModel(seed=self.seed).fit(train[train.trade_date < cut], train[train.trade_date >= cut], p0=fe.p0)
        self.query = query
        self._last = hist.groupby("bond_id").agg(last_date=("trade_date", "max"), last_spread=("spread_bp", "last"))
        return self

    def _universe(self, bond_ids: list[str] | None) -> dict[str, str]:
        out = {}
        for bid in bond_ids or sorted(self.md.bonds):
            b = self.md.bonds.get(bid)
            if b is None:
                out[bid] = "UNKNOWN_BOND"
            elif b.issue >= self.as_of:
                out[bid] = "NOT_ISSUED"
            elif b.maturity <= self.as_of:
                out[bid] = "MATURED"
            elif self.md.is_defaulted(b, self.as_of):
                out[bid] = "DEFAULTED"
            else:
                out[bid] = "OK"
        return out

    # ------------------------------------------------------------------------------------
    def value(self) -> pd.DataFrame:
        q = self.query.reset_index(drop=True)
        pred = self.model.predict(q)
        bonds = [self.md.bonds[b] for b in q.bond_id]
        curve = self.md.curve_on(self.as_of)
        batch = CashflowBatch.build(bonds, [self.as_of] * len(bonds))
        z = batch.zero_rates([curve] * len(bonds))

        def clean(s_bp: np.ndarray) -> np.ndarray:
            return dirty_from_spread(batch, z, np.asarray(s_bp) / 1e4) - batch.accrued

        out = pd.DataFrame({
            "bond_id": q.bond_id, "as_of": self.as_of, "status": "OK",
            "issuer": [b.issuer for b in bonds], "sector": [b.sector for b in bonds],
            "rating": [self.md.rating_on(b, self.as_of) for b in bonds],
            "tenor_y": q.tenor.round(3), "liq_class": q.liq_class,
            "fair_spread_bp": pred.spread_bp.round(2),
        })
        out["clean_price"] = clean(pred.spread_bp).round(4)
        out["accrued"] = batch.accrued.round(6)
        out["dirty_price"] = (out.clean_price + out.accrued).round(4)
        out["ytm_pct"] = [round(100 * b.yield_from_clean(p, self.as_of), 4) if p > 0 else np.nan
                          for b, p in zip(bonds, out.clean_price)]
        for L in LEVELS:
            out[f"spread_lo{L}"] = pred[f"lo{L}"].round(2)
            out[f"spread_hi{L}"] = pred[f"hi{L}"].round(2)
            out[f"price_lo{L}"] = clean(pred[f"hi{L}"]).round(4)   # higher spread -> lower price
            out[f"price_hi{L}"] = clean(pred[f"lo{L}"]).round(4)
        w90 = out.spread_hi90 - out.spread_lo90     # spread width: comparable across durations
        out["confidence"] = np.select([w90 < 60.0, w90 < 120.0], ["HIGH", "MEDIUM"], "LOW")
        # additive explanation of the point spread (bp)
        out["expl_market_rating_sector"] = q.offset.round(2)
        out["expl_model_residual"] = (pred.spread_bp - q.offset).round(2)
        out["issuer_signal_bp"] = q.iss_mean.round(2)
        out["days_since_bond_trade"] = q.bond_days.round(0)
        out["comparables"] = self._comparables(q)
        rest = [dict(bond_id=b, as_of=self.as_of, status=st) for b, st in self.universe.items() if st != "OK"]
        extra = pd.DataFrame(rest)
        if len(extra):
            dflt = extra.status == "DEFAULTED"
            extra.loc[dflt, "clean_price"] = DEFAULT_RECOVERY[0]
            for L in LEVELS:
                extra.loc[dflt, f"price_lo{L}"] = DEFAULT_RECOVERY[1]
                extra.loc[dflt, f"price_hi{L}"] = DEFAULT_RECOVERY[2]
            extra.loc[dflt, "confidence"] = "LOW"
            out = pd.concat([out, extra], ignore_index=True)
        return out

    def _comparables(self, q: pd.DataFrame, k: int = 3) -> list[str]:
        """k nearest recently-traded bonds (<=30d) in a credit/tenor/sector metric space."""
        cand = q[q.bond_days <= 30].reset_index(drop=True)
        if len(cand) == 0:
            return [""] * len(q)

        def emb(df: pd.DataFrame) -> np.ndarray:
            sec = np.eye(int(q.sector_code.max()) + 1)[df.sector_code.astype(int)] * 1.5
            return np.column_stack([df.rating_num * 3.0, 3 * np.log1p(df.tenor), 0.5 * df.log_size, sec])

        nn = NearestNeighbors(n_neighbors=min(k + 1, len(cand))).fit(emb(cand))
        _, idx = nn.kneighbors(emb(q))
        res = []
        for row, ids in zip(q.bond_id, idx):
            picks = [cand.bond_id[i] for i in ids if cand.bond_id[i] != row][:k]
            res.append(";".join(f"{p}@{self._last.last_spread.get(p, math.nan):.0f}bp" for p in picks))
        return res
