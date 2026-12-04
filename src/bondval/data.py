"""Input schema, validation and loading.

Required CSVs in a data directory (see README "Data contract"):
  bonds.csv          bond_id, issuer, sector, rating, coupon, freq, issue, maturity,
                     day_count, issue_size_cr        (rating = rating at sample start)
  trades.csv         trade_date, bond_id, clean_price, size_cr
  gsec.csv           date, <tenor_1>, <tenor_2>, ...  continuously-compounded zero rates
Optional:
  rating_actions.csv date, issuer, rating             (effective from that date)
  defaults.csv       date, issuer
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .bond import RATING_NUM, Bond
from .curve import NSSCurve, fit_nss_many
from .solver import CashflowBatch, spread_from_dirty


class DataError(ValueError):
    pass


def _to_date(col: pd.Series) -> pd.Series:
    return pd.to_datetime(col, errors="raise").dt.date


@dataclass
class MarketData:
    bonds: dict[str, Bond]
    trades: pd.DataFrame                      # + spread_bp, rating
    curve_dates: list[date]
    curves: list[NSSCurve]
    rating_actions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["date", "issuer", "rating"]))
    defaults: dict[str, date] = field(default_factory=dict)
    rejected_trades: int = 0

    def curve_on(self, d: date) -> NSSCurve:
        """Latest curve published on or before ``d`` (no look-ahead)."""
        i = bisect.bisect_right(self.curve_dates, d) - 1
        if i < 0:
            raise DataError(f"no G-sec curve on or before {d}")
        return self.curves[i]

    def rating_on(self, bond: Bond, d: date) -> str:
        acts = self._acts.get(bond.issuer)
        if not acts:
            return bond.rating
        i = bisect.bisect_right(acts[0], d) - 1
        return bond.rating if i < 0 else acts[1][i]

    def is_defaulted(self, bond: Bond, d: date) -> bool:
        dd = self.defaults.get(bond.issuer)
        return dd is not None and dd <= d

    def __post_init__(self) -> None:
        self._acts: dict[str, tuple[list[date], list[str]]] = {}
        for iss, g in self.rating_actions.sort_values("date", kind="stable").groupby("issuer"):
            self._acts[iss] = (list(g["date"]), list(g["rating"]))


def load(data_dir: str | Path) -> MarketData:
    p = Path(data_dir)
    for f in ("bonds.csv", "trades.csv", "gsec.csv"):
        if not (p / f).exists():
            raise DataError(f"missing required file {p / f}")
    bdf = pd.read_csv(p / "bonds.csv")
    need = {"bond_id", "issuer", "sector", "rating", "coupon", "freq", "issue", "maturity", "day_count", "issue_size_cr"}
    if missing := need - set(bdf.columns):
        raise DataError(f"bonds.csv missing columns {sorted(missing)}")
    if bdf.bond_id.duplicated().any():
        raise DataError("bonds.csv has duplicate bond_id")
    bdf["issue"] = _to_date(bdf["issue"])
    bdf["maturity"] = _to_date(bdf["maturity"])
    bonds = {}
    for r in bdf.itertuples(index=False):
        bonds[r.bond_id] = Bond(bond_id=r.bond_id, issuer=r.issuer, sector=r.sector, rating=r.rating,
                                coupon=float(r.coupon), freq=int(r.freq), issue=r.issue, maturity=r.maturity,
                                day_count=r.day_count, issue_size_cr=float(r.issue_size_cr))

    g = pd.read_csv(p / "gsec.csv")
    g["date"] = _to_date(g["date"])
    g = g.sort_values("date").reset_index(drop=True)
    tenors = np.array([float(c) for c in g.columns[1:]])
    curves = fit_nss_many(tenors, g.iloc[:, 1:].to_numpy(dtype=float))

    ra = pd.DataFrame(columns=["date", "issuer", "rating"])
    if (p / "rating_actions.csv").exists():
        ra = pd.read_csv(p / "rating_actions.csv")
        if len(ra):
            ra["date"] = _to_date(ra["date"])
            if bad := set(ra.rating) - set(RATING_NUM):
                raise DataError(f"unknown ratings in rating_actions.csv: {bad}")
    defaults = {}
    if (p / "defaults.csv").exists():
        dfl = pd.read_csv(p / "defaults.csv")
        if len(dfl):
            dfl["date"] = _to_date(dfl["date"])
            defaults = dict(zip(dfl.issuer, dfl.date))

    tr = pd.read_csv(p / "trades.csv")
    tr["trade_date"] = _to_date(tr["trade_date"])
    md = MarketData(bonds=bonds, trades=tr, curve_dates=list(g["date"]), curves=curves,
                    rating_actions=ra, defaults=defaults)
    md.trades = attach_spreads(md, tr)
    return md


def attach_spreads(md: MarketData, tr: pd.DataFrame) -> pd.DataFrame:
    """Convert each trade's clean price into a Z-spread (bp) over that day's curve.

    Trades are rejected (not silently fixed) if the bond is unknown, the trade
    is outside the bond's life, after an issuer default, has a non-positive
    price/size, or has no solvable spread.
    """
    tr = tr.copy()
    known = tr.bond_id.isin(md.bonds.keys())
    tr = tr[known & (tr.clean_price > 0) & (tr.size_cr > 0)]
    keep = []
    for r in tr.itertuples():
        b = md.bonds[r.bond_id]
        ok = b.issue < r.trade_date < b.maturity and not md.is_defaulted(b, r.trade_date)
        ok = ok and r.trade_date >= md.curve_dates[0]
        keep.append(ok)
    tr = tr[np.array(keep, dtype=bool)] if len(tr) else tr
    bl = [md.bonds[b] for b in tr.bond_id]
    dl = list(tr.trade_date)
    batch = CashflowBatch.build(bl, dl)
    z = batch.zero_rates([md.curve_on(d) for d in dl])
    s = spread_from_dirty(batch, z, tr.clean_price.to_numpy() + batch.accrued)
    tr["spread_bp"] = s * 1e4
    tr["rating"] = [md.rating_on(b, d) for b, d in zip(bl, dl)]
    # canonical order (date, bond, price, size): results never depend on input file order
    out = tr[np.isfinite(tr.spread_bp)].sort_values(["trade_date", "bond_id", "clean_price", "size_cr"], kind="stable").reset_index(drop=True)
    md.rejected_trades = int(len(known) - len(out))
    return out
